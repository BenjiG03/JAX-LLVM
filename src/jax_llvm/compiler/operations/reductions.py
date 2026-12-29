"""Reductions."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from contextlib import nullcontext

from ...constants import constant
from ...element_types import IDENTITY_ELEMENTS, ElementType
from .. import mlir_reader as reader
from ..ir_builder import ELEMENTS_FOR_SIMD, UNROLL_LIMIT, FunctionBuilder, Index
from ..parallel import CHEAP_PARTIAL_RESULTS, ELEMENTS_PER_CHUNK_UNIT, Division, evaluation_time
from ..registry import lowers
from ..tensors import (
    SIMPLE_OPERATION_TIME,
    BufferTensor,
    Element,
    LazyTensor,
    LinearIndex,
    Tensor,
    element_count,
    load_element,
    select,
    store_element,
)
from .elementwise import accumulation_type, convert, converted, elementwise, emit_elementwise

ROW_PARTS = constant(
    "reductions.row_parts", 4, (1, 16), "parts of a row that reducers of several operations work on at the same time"
)
ROWS_AT_ONCE = constant("reductions.rows_at_once", 4, (1, 16), "rows that are added to a row in memory at once")
LONG_ROW = constant("reductions.long_row", 256, (8, 100_000), "elements from which on this is worthwhile")
LONG_ROW_OF_FUNCTIONS = constant(
    "reductions.long_row_of_functions", 64, (2, 100_000), "the same if several operations combine two elements"
)


class Accumulator:
    """Mutable scalars that are combined with further elements."""

    def __init__(self, lowering, combine: Callable, element_types: Sequence[ElementType], operation_name: str = ""):
        """``combine`` maps the accumulated elements followed by as many new ones to the new state.

        If it consists of a single operation, whose name is given, elements may be combined in any order.
        """
        self.lowering = lowering
        self.element_types = element_types
        self.slots = [lowering.scalar_slot(element_type) for element_type in element_types]
        self.operation_name = operation_name
        self._combine = combine

    def set(self, elements: Sequence[Element]) -> None:
        for slot, element_type, element in zip(self.slots, self.element_types, elements):
            store_element(self.lowering.builder, element_type, element, slot)

    def get(self) -> list[Element]:
        return [
            load_element(self.lowering.builder, element_type, slot)
            for slot, element_type in zip(self.slots, self.element_types)
        ]

    def combine(self, elements: Sequence[Element]) -> None:
        builder = self.lowering.builder
        if self.operation_name in ("stablehlo.maximum", "stablehlo.minimum"):
            # LLVM would replace max(x, c ? y : -inf) by c ? max(x, y) : x and not recognize the reduction any more.
            elements = [builder.opaque(element) for element in elements]
        with builder.extra_float_flags("reassoc") if self.operation_name else nullcontext():
            self.set(self._combine([*self.get(), *elements]))


class Reducer:
    """An associative operation that combines tuples of elements."""

    def __init__(self, lowering, combine: Callable, element_types: Sequence[ElementType], operation_name: str = ""):
        """``operation_name`` is known if the reducer consists of a single operation."""
        self.lowering = lowering
        self.combine = combine
        self.element_types = list(element_types)
        self.operation_name = operation_name
        self.time_per_element = SIMPLE_OPERATION_TIME.value

    @classmethod
    def of_region(cls, lowering, entry, region: int, element_types: Sequence[ElementType]) -> Reducer:
        """The types of the elements that the reducer combines may be wider than ``element_types``."""
        block = entry.nested_blocks[region]
        operations = block.operations
        is_single = len(operations) == 2 and set(operations[0].used_values) == set(block.arguments)
        name = reader.operation_name(operations[0].operation) if is_single else ""
        if name in ("stablehlo.add", "stablehlo.multiply"):
            return cls.of_operation(lowering, name, accumulation_type(element_types[0]))
        result = cls(lowering, lambda elements: lowering.scalar_region(entry, region, elements), element_types, name)
        result.time_per_element *= len(operations)
        return result

    @classmethod
    def of_operation(cls, lowering, name: str, element_type: ElementType) -> Reducer:
        def combine(elements: Sequence[Element]) -> list[Element]:
            return [emit_elementwise(lowering.builder, name, elements, [element_type] * 2, element_type)]

        return cls(lowering, combine, [element_type], name)

    def initial_elements(self, values: Sequence) -> list[Element]:
        """What reductions begin with, given as scalars of the program."""
        return [
            convert(self.lowering.builder, self.lowering.scalar(value), reader.tensor_type(value)[1], element_type)
            for value, element_type in zip(values, self.element_types)
        ]

    def accumulator(self) -> Accumulator:
        return Accumulator(self.lowering, self.combine, self.element_types, self.operation_name)

    def identity(self, initial: Sequence[Element]) -> Sequence[Element]:
        """Initial values for all partial results except for one.

        JAX requires the initial value of a reduction to be an identity element
        anyway; reducers with a single operation work without this property.
        """
        if self.operation_name not in IDENTITY_ELEMENTS:
            return initial
        value_of_type = IDENTITY_ELEMENTS[self.operation_name]
        return [self.lowering.constant_element(value_of_type(t), t) for t in self.element_types]


def all_converted(tensors: Sequence[Tensor], element_types: Sequence[ElementType]) -> list[Tensor]:
    return [converted(tensor, element_type) for tensor, element_type in zip(tensors, element_types)]


def has_few_terms(shape: Sequence[int], reduced: Sequence[int]) -> bool:
    """Whether each result depends on a few elements only, and SIMD instructions can compute neighboring results."""
    if not shape or len(shape) - 1 in reduced or shape[-1] < ELEMENTS_FOR_SIMD.value:
        return False
    return element_count([shape[dimension] for dimension in reduced]) <= UNROLL_LIMIT.value


def reduce_on_demand(tensor: Tensor, initial: Element, reduced: Sequence[int], reducer: Reducer) -> LazyTensor:
    """Combine a few elements when a result is needed, which can be part of a loop for other operations."""
    kept = [dimension for dimension in range(tensor.rank) if dimension not in reduced]
    positions = list(itertools.product(*(range(tensor.shape[dimension]) for dimension in reduced)))

    def compute(builder: FunctionBuilder, indices: list) -> Element:
        place, result = dict(zip(kept, indices)), initial
        for position in positions:
            place.update(zip(reduced, position))
            element = tensor.element(builder, [place[dimension] for dimension in range(tensor.rank)])
            with builder.extra_float_flags("reassoc"):  # the order of a reduction is unspecified
                (result,) = reducer.combine([result, element])
        return result

    time = len(positions) * reducer.time_per_element + (len(positions) - 1) * evaluation_time([tensor])
    shape = [tensor.shape[dimension] for dimension in kept]
    return LazyTensor(shape, reducer.element_types[0], [tensor], compute, aligned=False, time_per_element=time)


def reduce_tensors(
    lowering, inputs: Sequence[Tensor], initial: Sequence[Element], reduced: Sequence[int], reducer: Reducer
) -> list[BufferTensor]:
    """Combine the elements along the dimensions ``reduced``."""
    shape = inputs[0].shape
    kept = [dimension for dimension in range(len(shape)) if dimension not in reduced]
    output_shape = [shape[dimension] for dimension in kept]
    results = [lowering.allocate(output_shape, element_type) for element_type in reducer.element_types]
    parallel, output_count = lowering.parallel, element_count(output_shape)
    if output_count == 0:
        return results
    time = element_count(shape) * (evaluation_time(inputs) + reducer.time_per_element)
    chunk_count = parallel.chunk_count(time)
    # Loops over neighboring results should not become too short.
    has_short_rows = (
        bool(kept)
        and any(dimension < kept[-1] for dimension in reduced)
        and Division(output_shape, chunk_count).chunk_shape[-1] < min(output_shape[-1], ELEMENTS_PER_CHUNK_UNIT.value)
    )
    if not reduced or (parallel.has_enough_iterations(output_count, time) and not has_short_rows):

        def reduce_part(output_starts: list, output_sizes: list) -> None:
            starts, sizes = [0] * len(shape), list(shape)
            for dimension, start, size in zip(kept, output_starts, output_sizes):
                starts[dimension], sizes[dimension] = start, size
            reduce_range(lowering, inputs, initial, reduced, reducer, results, starts, sizes)

        parallel.for_ranges(output_shape, reduce_part, time)
        return results

    # There are too few results to distribute them: compute partial results from parts of the input.
    if output_count > CHEAP_PARTIAL_RESULTS.value:
        chunk_count = min(chunk_count, parallel.thread_count)
    longest = max(reduced, key=shape.__getitem__)
    division = Division([shape[longest]], chunk_count)
    partial_shape = [division.chunk_count, *output_shape]
    partial_results = [lowering.allocate(partial_shape, element_type) for element_type in reducer.element_types]
    for tensor in partial_results:
        tensor.retain()

    def reduce_chunk(chunk: Index) -> None:
        builder = lowering.builder
        starts: list[Index] = [0] * len(shape)
        sizes: list[Index] = [*shape]
        (starts[longest],), (sizes[longest],) = division.ranges(builder, chunk)
        targets = [part_of_first_dimension(builder, tensor, chunk) for tensor in partial_results]
        is_first = builder.icmp("eq", chunk, 0)
        first_elements = [select(builder, is_first, *pair) for pair in zip(initial, reducer.identity(initial))]
        reduce_range(lowering, inputs, first_elements, reduced, reducer, targets, starts, sizes)

    parallel.for_chunks(division.chunk_count, reduce_chunk, time)
    accumulator = reducer.accumulator()

    def combine_parts(position: list) -> None:
        def elements(part: Index) -> list[Element]:
            return [tensor.element(lowering.builder, [part, *position]) for tensor in partial_results]

        accumulator.set(elements(0))
        lowering.builder.loop(
            division.chunk_count - 1, lambda index: accumulator.combine(elements(lowering.builder.index_add(index, 1)))
        )
        for result, element in zip(results, accumulator.get()):
            result.store(lowering.builder, element, position)

    lowering.builder.loop_nest(output_shape, combine_parts)
    for tensor in partial_results:
        tensor.release()
    return results


def part_of_first_dimension(builder: FunctionBuilder, tensor: BufferTensor, index: Index) -> BufferTensor:
    """The subtensor at an index of the first dimension."""
    offset = builder.index_add(tensor.offset, builder.index_multiply(index, tensor.strides[0]))
    return BufferTensor(tensor.storage, tensor.shape[1:], tensor.element_type, offset, tensor.strides[1:])


def combine_partial_results(lowering, result: BufferTensor, partial_results: BufferTensor, operation: str) -> None:
    """Combine every element of an array with those of several other arrays, by means of an associative operation."""
    element_type, (count, *shape) = result.element_type, partial_results.shape

    def combine_range(starts: list[Index], sizes: list[Index]) -> None:
        builder = lowering.builder

        def combine_part(part: Index) -> None:
            partial_result = part_of_first_dimension(builder, partial_results, part)

            def combine(position: list) -> None:
                elements = [result.element(builder, position), partial_result.element(builder, position)]
                combined = emit_elementwise(builder, operation, elements, [element_type] * 2, element_type)
                result.store(builder, combined, position)

            builder.loop_nest(sizes, combine, starts)

        builder.loop(count, combine_part, unroll=False)

    time = partial_results.size * (SIMPLE_OPERATION_TIME.value + 2 * partial_results.time_per_element)
    lowering.parallel.for_ranges(shape, combine_range, time)


def reduce_range(
    lowering,
    inputs: Sequence[Tensor],
    initial: Sequence[Element],
    reduced: Sequence[int],
    reducer: Reducer,
    results: Sequence[BufferTensor],
    starts: Sequence[Index],
    sizes: Sequence[Index],
) -> None:
    """Reduce the part of the inputs that begins at ``starts``.

    Trailing reduced dimensions form the innermost loops and accumulate in
    registers; other reduced dimensions accumulate into the output array.
    """
    builder, rank = lowering.builder, len(sizes)
    kept = [dimension for dimension in range(rank) if dimension not in reduced]
    inner_rank = 0
    while inner_rank < rank and rank - 1 - inner_rank in reduced:
        inner_rank += 1
    outer_rank = rank - inner_rank
    accumulator = reducer.accumulator()
    accumulates_in_memory = any(dimension < outer_rank for dimension in reduced)
    if accumulates_in_memory:
        row_length = element_count(inputs[0].shape[max(reduced) + 1 :])
        if inner_rank == 0 and row_length >= (LONG_ROW if reducer.operation_name else LONG_ROW_OF_FUNCTIONS).value:
            reduce_long_rows(lowering, inputs, initial, reduced, reducer, results, starts, sizes)
            return
        initialize_results(builder, results, initial, [starts[d] for d in kept], [sizes[d] for d in kept])

    def reduce_inner_dimensions(outer_indices: list) -> None:
        output_indices = [outer_indices[dimension] for dimension in kept]
        if accumulates_in_memory:
            accumulator.set([result.element(builder, output_indices) for result in results])
        else:
            accumulator.set(initial)

        def elements(indices) -> list[Element]:
            return [tensor.element(builder, indices) for tensor in inputs]

        # Everything but the first dimension is covered completely, so the range is contiguous.
        is_contiguous = list(sizes[1:]) == list(inputs[0].shape[1:])
        if inner_rank == 0:
            accumulator.combine(elements(outer_indices))
        elif outer_rank == 0 and is_contiguous and all(tensor.is_linear for tensor in inputs):
            row_size = element_count(inputs[0].shape[1:])
            first, size = (builder.index_multiply(index, row_size) for index in (starts[0], sizes[0]))
            reduce_row(builder, reducer, accumulator, first, size, lambda index: elements(LinearIndex(index)))
        else:

            def reduce_inner_row(indices: list) -> None:
                position = outer_indices + indices
                reduce_row(
                    builder, reducer, accumulator, starts[-1], sizes[-1], lambda index: elements([*position, index])
                )

            builder.loop_nest(sizes[outer_rank:-1], reduce_inner_row, starts[outer_rank:-1])
        for result, element in zip(results, accumulator.get()):
            result.store(builder, element, output_indices)

    builder.loop_nest(sizes[:outer_rank], reduce_inner_dimensions, starts[:outer_rank])


def initialize_results(
    builder: FunctionBuilder,
    results: Sequence[BufferTensor],
    initial: Sequence[Element],
    starts: Sequence[Index],
    sizes: Sequence[Index],
) -> None:
    def initialize(position: list) -> None:
        for result, element in zip(results, initial):
            result.store(builder, element, position)

    builder.loop_nest(sizes, initialize, starts)


def reduce_long_rows(
    lowering,
    inputs: Sequence[Tensor],
    initial: Sequence[Element],
    reduced: Sequence[int],
    reducer: Reducer,
    results: Sequence[BufferTensor],
    starts: Sequence[Index],
    sizes: Sequence[Index],
) -> None:
    """Like ``reduce_range`` for arrays whose last dimensions are not reduced.

    Combining several rows at once saves most of the accesses to the results.
    """
    builder, axis = lowering.builder, max(reduced)
    start, size = starts[axis], sizes[axis]
    accumulator = reducer.accumulator()

    def output_position(outer: list, inner: list) -> list:
        return [index for dimension, index in enumerate(outer) if dimension not in reduced] + inner

    def combine_blocks(outer: list, first_row: Index, count: Index, row_count: int, is_first: bool = False) -> None:
        """Combine ``count`` times as many rows as ``row_count`` with the results."""

        def combine(indices: list) -> None:
            block, *inner = indices
            position = output_position(outer, inner)
            accumulator.set(initial if is_first else [result.element(builder, position) for result in results])
            row = builder.index_add(first_row, builder.index_multiply(block, row_count))
            for number in range(row_count):
                place = [*outer, builder.index_add(row, number), *inner]
                accumulator.combine([tensor.element(builder, place) for tensor in inputs])
            for result, element in zip(results, accumulator.get()):
                result.store(builder, element, position)

        builder.loop_nest([count, *sizes[axis + 1 :]], combine, [0, *starts[axis + 1 :]])

    if len(reduced) > 1 or not isinstance(size, int) or size == 0:
        output_starts, output_sizes = (output_position(list(v[:axis]), list(v[axis + 1 :])) for v in (starts, sizes))
        initialize_results(builder, results, initial, output_starts, output_sizes)
        block_count = builder.index_divide(size, ROWS_AT_ONCE.value)
        rows_in_blocks = builder.index_multiply(block_count, ROWS_AT_ONCE.value)

        def reduce_rows(outer: list) -> None:
            combine_blocks(outer, start, block_count, ROWS_AT_ONCE.value)
            rest = builder.index_subtract(size, rows_in_blocks)
            combine_blocks(outer, builder.index_add(start, rows_in_blocks), rest, 1)

    else:
        first_count = size % ROWS_AT_ONCE.value or ROWS_AT_ONCE.value

        def reduce_rows(outer: list) -> None:
            combine_blocks(outer, start, 1, first_count, is_first=True)
            block_count = (size - first_count) // ROWS_AT_ONCE.value
            combine_blocks(outer, builder.index_add(start, first_count), block_count, ROWS_AT_ONCE.value)

    builder.loop_nest(sizes[:axis], reduce_rows, starts[:axis])


def reduce_row(
    builder: FunctionBuilder,
    reducer: Reducer,
    accumulator: Accumulator,
    start: Index,
    size: Index,
    elements: Callable[[Index], Sequence[Element]],
) -> None:
    """Combine an accumulator with ``elements(index)`` for successive indices."""

    def combine_with(target: Accumulator, first: Index) -> Callable[[Index], None]:
        return lambda index: target.combine(elements(builder.index_add(index, first)))

    if reducer.operation_name or (isinstance(size, int) and size < 2 * ROW_PARTS.value):
        builder.loop(size, combine_with(accumulator, start))
        return
    # LLVM can neither reorder nor vectorize a complicated reducer.  Working on several parts of the row at the
    # same time makes this possible, and processors need not wait for one element after the other.
    part_size = builder.index_divide(size, ROW_PARTS.value)
    part_starts = [
        builder.index_add(start, builder.index_multiply(part_size, part)) for part in range(ROW_PARTS.value + 1)
    ]

    def reduce_parts() -> None:
        accumulators = [reducer.accumulator() for _ in range(ROW_PARTS.value)]
        for part, first in zip(accumulators, part_starts):
            part.set(elements(first))
        combine_all = [
            combine_with(part, builder.index_add(first, 1)) for part, first in zip(accumulators, part_starts)
        ]
        builder.loop(builder.index_subtract(part_size, 1), lambda index: [combine(index) for combine in combine_all])
        for part in accumulators:
            accumulator.combine(part.get())

    if isinstance(size, int):
        reduce_parts()
    else:
        builder.when(builder.icmp("sgt", part_size, 0), reduce_parts)
    rest = builder.index_subtract(builder.index_add(start, size), part_starts[-1])
    builder.loop(rest, combine_with(accumulator, part_starts[-1]))


@lowers("stablehlo.reduce", time=lambda operation: SIMPLE_OPERATION_TIME.value * reader.size_of(operation.operands[0]))
def lower_reduce(lowering, entry) -> None:
    operation = entry.operation
    count = len(operation.results)
    element_types = [reader.tensor_type(result)[1] for result in operation.results]
    reducer = Reducer.of_region(lowering, entry, 0, element_types)
    inputs = all_converted(lowering.fusable(*operation.operands[:count]), reducer.element_types)
    initial = reducer.initial_elements(operation.operands[count:])
    reduced = reader.integer_list(reader.attribute_text(operation, "dimensions"))
    results: Sequence[Tensor]
    if count == 1 and reducer.operation_name and has_few_terms(inputs[0].shape, reduced):
        results = [reduce_on_demand(inputs[0], initial[0], reduced, reducer)]
    else:
        results = reduce_tensors(lowering, inputs, initial, reduced, reducer)
    lowering.bind_results(entry, all_converted(results, element_types))


@lowers("stablehlo.map", time=SIMPLE_OPERATION_TIME)
def lower_map(lowering, entry) -> None:
    shape, element_type = reader.tensor_type(entry.results[0])

    def compute(builder: FunctionBuilder, *elements: Element) -> Element:
        return lowering.scalar_region(entry, 0, elements)[0]

    time = SIMPLE_OPERATION_TIME.value * len(entry.nested_blocks[0].operations)
    operands = entry.operands
    lowering.bind_results(entry, [elementwise(lowering, compute, operands, shape, element_type, time)])
