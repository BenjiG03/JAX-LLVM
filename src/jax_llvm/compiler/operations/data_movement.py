"""Constants and operations that rearrange, select or update elements."""

from __future__ import annotations

from collections.abc import Sequence

from ...constants import constant
from ...element_types import INT32, INT64, ElementType
from .. import mlir_reader as reader
from ..batch_layout import READ_OFTEN
from ..ir_builder import UNROLL_LIMIT, FunctionBuilder, Index
from ..registry import lowers
from ..tensors import (
    SIMPLE_OPERATION_TIME,
    ComplexValue,
    Element,
    LazyTensor,
    LinearIndex,
    PiecewiseTensor,
    Tensor,
    UniformTensor,
    broadcast_view,
    element_count,
    range_view,
    reverse_view,
    slice_view,
    transpose_view,
)
from .elementwise import convert

RANDOM_ACCESS_TIME = constant(
    "data_movement.random_access_time", 0.5, (0.01, 100), "ns for reading an element from any place"
)
# Tensors with more parts are joined in memory, and so are those with short rows,
# because processors compute the ends of divided loops element by element.
MAXIMUM_PARTS = constant(
    "data_movement.maximum_parts", 4, (1, 32), "tensors that are concatenated without storing the result"
)
SHORTEST_DIVIDED_LOOP = constant(
    "data_movement.shortest_divided_loop", 32, (1, 1024), "elements of rows that may consist of several pieces"
)


@lowers("stablehlo.constant")
def lower_constant(lowering, entry) -> None:
    _, element_type = reader.tensor_type(entry.results[0])
    lowering.bind_results(entry, [lowering.constant_tensor(reader.constant_value(entry.operation), element_type)])


@lowers("stablehlo.get_dimension_size")
def lower_dimension_size(lowering, entry) -> None:
    shape, _ = reader.tensor_type(entry.operands[0])
    size = shape[reader.integer_attribute(entry.operation, "dimension")]
    lowering.bind_results(entry, [lowering.uniform((), INT32, lowering.constant_element(size, INT32))])


@lowers("stablehlo.iota")
def lower_iota(lowering, entry) -> None:
    shape, element_type = reader.tensor_type(entry.results[0])
    axis = reader.integer_attribute(entry.operation, "iota_dimension")

    def compute(builder: FunctionBuilder, indices) -> Element:
        index = indices.index if isinstance(indices, LinearIndex) else indices[axis]
        return index_to_element(builder, index, element_type)

    is_linear = shape[axis] == element_count(shape)
    result = LazyTensor(shape, element_type, [], compute, aligned=True, is_cheap=True, is_linear=is_linear)
    lowering.bind_results(entry, [result])


def index_to_element(builder: FunctionBuilder, index: Index, element_type: ElementType) -> Element:
    if element_type.is_complex:
        return ComplexValue(index_to_element(builder, index, element_type.real), builder.constant(0, element_type.real))
    if isinstance(index, int):
        return builder.constant(index, element_type)
    return convert(builder, index, INT64, element_type)


# -- views --------------------------------------------------------------------------


@lowers("stablehlo.broadcast_in_dim")
def lower_broadcast(lowering, entry) -> None:
    (value,) = entry.operands
    shape, _ = reader.tensor_type(entry.results[0])
    dimensions = reader.integer_list(reader.attribute_text(entry.operation, "broadcast_dimensions"))
    repeats_elements = element_count(shape) > lowering.tensor(value).size
    operand = lowering.random_access(value) if repeats_elements else lowering.fusable(value, with_seams=True)[0]
    lowering.bind_results(entry, [broadcast_view(operand, shape, dimensions)])


@lowers("stablehlo.reshape")
def lower_reshape(lowering, entry) -> None:
    (value,) = entry.operands
    shape, _ = reader.tensor_type(entry.results[0])
    lowering.bind_results(entry, [lowering.reshaped(lowering.fusable(value, with_seams=True)[0], shape)])


@lowers("stablehlo.transpose")
def lower_transpose(lowering, entry) -> None:
    permutation = reader.integer_list(reader.attribute_text(entry.operation, "permutation"))
    (operand,) = lowering.fusable(*entry.operands, with_seams=True)
    result = transpose_view(operand, permutation)
    lowering.bind_results(entry, [lowering.copy(result) if READ_OFTEN in entry.operation.attributes else result])


@lowers("stablehlo.reverse")
def lower_reverse(lowering, entry) -> None:
    dimensions = reader.integer_list(reader.attribute_text(entry.operation, "dimensions"))
    (operand,) = lowering.fusable(*entry.operands)
    lowering.bind_results(entry, [reverse_view(lowering.builder, operand, dimensions)])


@lowers("stablehlo.slice")
def lower_slice(lowering, entry) -> None:
    operation = entry.operation
    starts = reader.integer_list(reader.attribute_text(operation, "start_indices"))
    strides = reader.integer_list(reader.attribute_text(operation, "strides"))
    shape, _ = reader.tensor_type(operation.results[0])
    (operand,) = lowering.fusable(*operation.operands, with_seams=all(stride == 1 for stride in strides))
    if element_count(shape) == 0:
        starts = [0] * len(starts)
    lowering.bind_results(entry, [slice_view(lowering.builder, operand, starts, shape, strides)])


@lowers("stablehlo.dynamic_slice")
def lower_dynamic_slice(lowering, entry) -> None:
    operation = entry.operation
    shape, _ = reader.tensor_type(operation.results[0])
    starts = clamped_starts(lowering, operation.operands[1:], reader.tensor_type(operation.operands[0])[0], shape)
    (operand,) = lowering.fusable(operation.operands[0])
    lowering.bind_results(entry, [slice_view(lowering.builder, operand, starts, shape, [1] * len(shape))])


def clamped_starts(lowering, values: Sequence, shape: Sequence[int], window: Sequence[int]) -> list[Index]:
    """Start indices moved such that the window lies within the tensor."""
    return [
        lowering.builder.index_clamp(lowering.index_value(value), 0, size - window_size) if size != window_size else 0
        for value, size, window_size in zip(values, shape, window)
    ]


# -- assembling tensors ------------------------------------------------------------------


def _is_concatenation_deferred(operation) -> bool:
    shape, _ = reader.tensor_type(operation.results[0])
    axis = reader.integer_attribute(operation, "dimension")
    return len(operation.operands) <= MAXIMUM_PARTS.value and _is_divisible(shape, [axis])


@lowers("stablehlo.concatenate", time=SIMPLE_OPERATION_TIME, deferred=_is_concatenation_deferred)
def lower_concatenate(lowering, entry) -> None:
    operation = entry.operation
    shape, element_type = reader.tensor_type(operation.results[0])
    axis = reader.integer_attribute(operation, "dimension")
    operands = [operand for operand in lowering.fusable(*operation.operands, with_seams=True) if operand.shape[axis]]
    if element_count(shape) and _can_stay_apart(operands, shape, axis):
        lowering.bind_results(entry, [PiecewiseTensor(shape, element_type, operands, axis)])
        return
    result = lowering.allocate(shape, element_type)
    parts = []
    start = 0
    for operand in operands:
        parts.append((operand, range_view(lowering.builder, result, axis, start, operand.shape[axis])))
        start += operand.shape[axis]
    lowering.assign(parts)
    lowering.bind_results(entry, [result])


def _can_stay_apart(parts: Sequence[Tensor], shape: Sequence[int], axis: int) -> bool:
    """Whether it is better to read elements from the parts of a tensor than to join them."""
    return (
        len(parts) <= MAXIMUM_PARTS.value
        and all(part.is_cheap and not part.has_seams for part in parts)
        and _is_divisible(shape, [axis])
    )


def _is_divisible(shape: Sequence[int], dimensions: Sequence[int]) -> bool:
    """Whether loops may be divided into parts for different ranges of these dimensions."""
    innermost = max((dimension for dimension, size in enumerate(shape) if size > 1), default=0)
    return innermost not in dimensions or not UNROLL_LIMIT.value < shape[innermost] < SHORTEST_DIVIDED_LOOP.value


def _is_pad_deferred(operation) -> bool:
    low, high, gaps = (
        reader.integer_list(reader.attribute_text(operation, name))
        for name in ("edge_padding_low", "edge_padding_high", "interior_padding")
    )
    shape, _ = reader.tensor_type(operation.results[0])
    return not any(gaps) and _is_divisible(shape, [axis for axis in range(len(shape)) if low[axis] or high[axis]])


@lowers("stablehlo.pad", time=SIMPLE_OPERATION_TIME, deferred=_is_pad_deferred)
def lower_pad(lowering, entry) -> None:
    operation = entry.operation
    shape, _ = reader.tensor_type(operation.results[0])
    low = reader.integer_list(reader.attribute_text(operation, "edge_padding_low"))
    gaps = reader.integer_list(reader.attribute_text(operation, "interior_padding"))
    (operand,) = lowering.fusable(operation.operands[0])
    padding = lowering.scalar(operation.operands[1])
    lowering.bind_results(entry, [padded(lowering, operand, shape, low, [gap + 1 for gap in gaps], padding)])


def padded(
    lowering, tensor: Tensor, shape: Sequence[int], low: Sequence[int], steps: Sequence[int], padding: Element
) -> Tensor:
    """Element ``i`` of the tensor goes to ``low + i * steps``; those that are outside of the new shape are omitted."""
    first, last, starts = [], [], []
    for size, padded_size, start, step in zip(tensor.shape, shape, low, steps):
        first.append(max(0, -(start // step)) if start < 0 else 0)
        last.append(min(size - 1, (padded_size - 1 - start) // step))
        starts.append(start + first[-1] * step)
    everywhere = lowering.uniform(shape, tensor.element_type, padding)
    kept_shape = [max(0, last_index - first_index + 1) for first_index, last_index in zip(first, last)]
    if element_count(kept_shape) == 0:
        return everywhere
    kept = slice_view(lowering.builder, tensor, first, kept_shape, [1] * len(shape))
    if all(step == 1 for step in steps):
        surrounded = _surrounded(kept, starts, everywhere)
        padded_dimensions = [axis for axis, size in enumerate(kept_shape) if size != shape[axis]]
        return surrounded if _is_divisible(shape, padded_dimensions) else lowering.copy(surrounded)
    result = lowering.allocate(shape, tensor.element_type)
    lowering.evaluate([(everywhere, result)])
    lowering.evaluate([(kept, slice_view(lowering.builder, result, starts, kept_shape, steps))])
    return result


def _surrounded(tensor: Tensor, starts: Sequence[int], padding: UniformTensor) -> Tensor:
    """``padding``, whose elements from ``starts`` on are replaced by those of a smaller tensor."""
    for axis in reversed(range(tensor.rank)):
        before, total_size = starts[axis], padding.shape[axis]
        after = total_size - before - tensor.shape[axis]
        *borders, shape = ((*tensor.shape[:axis], n, *tensor.shape[axis + 1 :]) for n in (before, after, total_size))
        first, last = (UniformTensor(border, padding.scalar) for border in borders)
        parts = [part for part in (first, tensor, last) if part.shape[axis]]
        if len(parts) > 1:
            tensor = PiecewiseTensor(shape, tensor.element_type, parts, axis)
    return tensor


@lowers(
    "stablehlo.dynamic_update_slice",
    time=lambda operation: SIMPLE_OPERATION_TIME.value * reader.size_of(operation.operands[1]),
)
def lower_dynamic_update_slice(lowering, entry) -> None:
    operation = entry.operation
    operand, update = operation.operands[:2]
    shape, _ = reader.tensor_type(operand)
    window, _ = reader.tensor_type(update)
    starts = clamped_starts(lowering, operation.operands[2:], shape, window)
    if window == shape:  # everything is replaced
        lowering.bind_results(entry, [lowering.scope.environment[update]])
        return
    target = lowering.updatable(entry, operand)
    view = slice_view(lowering.builder, target, starts, window, [1] * len(shape))
    lowering.assign([(lowering.fusable(update, with_seams=True)[0], view)])
    lowering.bind_results(entry, [target])


# -- gather -----------------------------------------------------------------------------------


class IndexVectors:
    """The ``start_indices`` of a gather or scatter operation."""

    def __init__(self, lowering, tensor: Tensor, vector_dimension: int):
        self.lowering = lowering
        self.tensor = tensor
        self.vector_dimension = vector_dimension
        self.has_vector_dimension = vector_dimension < self.tensor.rank

    def component(self, builder: FunctionBuilder, batch_indices: Sequence[Index], component: int) -> Index:
        indices = list(batch_indices)
        if self.has_vector_dimension:
            indices.insert(self.vector_dimension, component)
        return self.lowering.to_index(self.tensor.element(builder, indices), self.tensor.element_type)

    def batch_position(self, dimension: int) -> int:
        """Position of a tensor dimension among the batch dimensions."""
        return dimension if dimension < self.vector_dimension else dimension - 1


@lowers("stablehlo.gather", time=RANDOM_ACCESS_TIME, deferred=True)
def lower_gather(lowering, entry) -> None:
    operation, builder = entry.operation, lowering.builder
    shape, element_type = reader.tensor_type(operation.results[0])
    numbers = reader.dimension_numbers(operation, "dimension_numbers")
    offset_dimensions = numbers.get("offset_dims", [])
    collapsed = numbers.get("collapsed_slice_dims", [])
    operand_batching = numbers.get("operand_batching_dims", [])
    indices_batching = numbers.get("start_indices_batching_dims", [])
    start_index_map = numbers.get("start_index_map", [])
    slice_sizes = reader.integer_list(reader.attribute_text(operation, "slice_sizes"))
    vectors = IndexVectors(lowering, lowering.random_access(operation.operands[1]), numbers.get("index_vector_dim", 0))
    operand = lowering.random_access(operation.operands[0])
    batch_dimensions = [dimension for dimension in range(len(shape)) if dimension not in offset_dimensions]
    window_dimensions = [d for d in range(operand.rank) if d not in collapsed and d not in operand_batching]

    def window_start(builder: FunctionBuilder, batch_indices: Sequence[Index]) -> list[Index]:
        starts: list[Index] = [0] * operand.rank
        for component, dimension in enumerate(start_index_map):
            limit = operand.shape[dimension] - slice_sizes[dimension]
            if limit > 0:
                starts[dimension] = builder.index_clamp(vectors.component(builder, batch_indices, component), 0, limit)
        for dimension, indices_dimension in zip(operand_batching, indices_batching):
            starts[dimension] = batch_indices[vectors.batch_position(indices_dimension)]
        return starts

    if not batch_dimensions and element_count(shape):  # a single window is a view
        window = slice_view(builder, operand, window_start(builder, []), slice_sizes, [1] * operand.rank)
        lowering.bind_results(entry, [lowering.reshaped(window, shape)])
        return

    def compute(builder: FunctionBuilder, indices) -> Element:
        position = window_start(builder, [indices[dimension] for dimension in batch_dimensions])
        for output_dimension, dimension in zip(offset_dimensions, window_dimensions):
            position[dimension] = builder.index_add(position[dimension], indices[output_dimension])
        return operand.element(builder, position)

    result = LazyTensor(
        shape,
        element_type,
        [operand, vectors.tensor],
        compute,
        aligned=False,
        time_per_element=RANDOM_ACCESS_TIME.value,
    )
    lowering.bind_results(entry, [result])
