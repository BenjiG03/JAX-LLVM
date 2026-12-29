"""Convolutions with any number of dimensions, in any memory layout; see ``convolution_methods``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from ...constants import constant
from ...element_types import ElementType
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Index, Value
from ..parallel import Division
from ..registry import lowers
from ..tensors import (
    BufferTensor,
    Element,
    LazyTensor,
    Tensor,
    load_element,
    range_view,
    row_major_strides,
    slice_view,
    store_element,
    transpose_view,
)
from . import matrix_kernel
from .convolution_methods import (
    FIRST_POSITION,
    GROUP,
    OUTPUT,
    Convolution,
    Method,
    best_method,
    dependences_on,
    in_order,
)
from .data_movement import padded
from .elementwise import accumulation_type, converted, emit_elementwise
from .matrix_kernel import Blocks, best_block_size

SCALAR_PRODUCT_TIME = constant(
    "convolutions.scalar_product_time", 1.0, (0.01, 100), "ns for a product of numbers without SIMD instructions"
)
FAST_CACHE_SHARE = constant(
    "convolutions.fast_cache_share", 0.25, (0, 1), "of a tile that the fastest cache can hold together with other data"
)
SHORTEST_PASS = constant(
    "convolutions.shortest_pass", 64, (1, 4096), "steps of the sums that are computed without interruption at least"
)


def _estimated_times(operation) -> tuple[float, float, float]:
    """Durations of the preparation of the input and of the weights, and of all products."""
    convolution, arrays = Convolution.of(operation), [*operation.operands, *operation.results]
    shapes, element_types = zip(*map(reader.tensor_type, arrays))
    element_type, element_count = accumulation_type(element_types[-1]), math.prod(convolution.place_shape)
    if element_count == 0 or not _fits_registers(element_type):
        return 0.0, 0.0, SCALAR_PRODUCT_TIME.value * element_count * math.prod(convolution.step_shape)
    convolution = convolution if convolution.parts() else convolution.with_filled_gaps()
    method = best_method(convolution, [row_major_strides(shape) for shape in shapes], element_type.byte_size)
    return method.input_time, method.weight_time, method.product_time


def _fits_registers(element_type: ElementType) -> bool:
    return element_type.is_float or element_type.is_integer


@lowers(
    "stablehlo.convolution",
    time=lambda operation: sum(_estimated_times(operation)),
    preparation_times=lambda operation: _estimated_times(operation)[:2],
)
def lower_convolution(lowering, entry) -> None:
    convolution, (shape, result_type) = Convolution.of(entry.operation), reader.tensor_type(entry.results[0])
    element_type = accumulation_type(result_type)
    tensor, weights = (
        lowering.materialize(converted(lowering.tensor(value), element_type)) for value in entry.operation.operands
    )
    result = lowering.allocate(shape, element_type)
    if result.size > 0:
        evaluate_convolution(lowering, convolution, tensor, weights, result)
    lowering.bind_results(entry, [converted(result, result_type)])


def evaluate_convolution(
    lowering, convolution: Convolution, tensor: BufferTensor, weights: BufferTensor, result: BufferTensor
) -> None:
    has_registers = _fits_registers(result.element_type)
    zero = lowering.constant_element(0, result.element_type)

    def with_zeros(tensor: Tensor, shape: Sequence[int], before: Sequence[int], steps: Sequence[int]) -> Tensor:
        return padded(lowering, tensor, shape, before, steps, zero)

    if not convolution.parts():
        steps = in_order(convolution.input_order, [1, 1, *convolution.window.base_dilations])
        convolution = convolution.with_filled_gaps()
        tensor = lowering.materialize(with_zeros(tensor, convolution.input_shape, [0] * tensor.rank, steps))
    strides = tensor.strides, weights.strides, result.strides
    method = best_method(convolution, strides, result.element_type.byte_size) if has_registers else None
    prepared: Tensor = tensor
    if method is None or method.has_padded_input:
        convolution, before = convolution.with_complete_windows()
        if convolution.input_shape != list(tensor.shape):
            prepared = with_zeros(tensor, convolution.input_shape, before, [1] * tensor.rank)
    if method is not None and (method.has_padded_input or method.has_rearranged_input):
        dimension, step = convolution.input_steps()[method.lanes]
        if step != 0:
            prepared = _with_neighboring_elements(lowering, prepared, dimension)
    tensor = lowering.materialize(prepared)
    gaps = convolution.window.base_dilations
    for part in convolution.parts():
        position_counts, sizes = part.convolution.place_shape[FIRST_POSITION:], part.convolution.window.sizes
        if 0 in position_counts:
            continue
        views = _views(
            lowering.builder,
            part.convolution,
            tensor,
            _spatial_slice(lowering.builder, weights, convolution.weight_order, part.first_weights, sizes, gaps),
            _spatial_slice(
                lowering.builder, result, convolution.result_order, part.first_positions, position_counts, gaps
            ),
        )
        # The windows at some positions may lie between the elements of the input, so that nothing has to be added.
        if method is None or part.convolution.product_count == 0:
            _compute_elements(lowering, *views)
        else:
            _compute_blocks(lowering, part.convolution, method, *views)


def _with_neighboring_elements(lowering, tensor: Tensor, dimension: int) -> BufferTensor:
    """The same tensor, but the elements along a dimension are neighbors in memory."""
    order = [other for other in range(tensor.rank) if other != dimension] + [dimension]
    copy = lowering.copy(transpose_view(tensor, order))
    return transpose_view(copy, [order.index(position) for position in range(tensor.rank)])


def _spatial_slice(
    builder: FunctionBuilder,
    tensor: BufferTensor,
    order: Sequence[int],
    starts: Sequence[int],
    sizes: Sequence[int],
    steps: Sequence[int],
) -> BufferTensor:
    all_starts = in_order(order, [0, 0, *(start if size else 0 for start, size in zip(starts, sizes))])
    shape = in_order(order, [tensor.shape[order[0]], tensor.shape[order[1]], *sizes])
    return slice_view(builder, tensor, all_starts, shape, in_order(order, [1, 1, *steps]))


# -- arrays with the dimensions of places and steps ---------------------------------------------


def _views(
    builder: FunctionBuilder,
    convolution: Convolution,
    tensor: BufferTensor,
    weights: BufferTensor,
    result: BufferTensor,
) -> tuple[BufferTensor, BufferTensor, BufferTensor]:
    """The elements of input and weights that contribute to each place in each step, and the places themselves."""

    def view(array: BufferTensor, steps: list[tuple[int, int]], first_indices: Mapping[int, int]) -> BufferTensor:
        starts = [first_indices.get(dimension, 0) for dimension in range(array.rank)]
        offset = builder.linear_index(starts, array.strides, array.offset)
        shape = [*convolution.place_shape, *convolution.step_shape][: len(steps)]
        strides = [array.strides[dimension] * step for dimension, step in steps]
        return BufferTensor(array.storage, shape, array.element_type, offset, strides, array.writable)

    window = convolution.window
    first_elements = {dimension: -low for dimension, (low, _) in zip(convolution.input_order[2:], window.padding)}
    first_weights = {
        dimension: size - 1
        for dimension, size, is_reversed in zip(convolution.weight_order[2:], window.sizes, convolution.is_reversed)
        if is_reversed
    }
    return (
        view(tensor, convolution.input_steps(), first_elements),
        view(weights, convolution.weight_steps(), first_weights),
        view(result, convolution.result_steps(), {}),
    )


def _compute_elements(lowering, windows: BufferTensor, weights: BufferTensor, places: BufferTensor) -> None:
    """One element after the other, for types that do not fit into registers."""
    builder, element_type, rank = lowering.builder, places.element_type, places.rank
    types, step_shape = [element_type] * 2, windows.shape[rank:]

    def compute_element(place: list) -> None:
        accumulator = lowering.scalar_slot(element_type, lowering.constant_element(0, element_type))

        def add_product(step: list) -> None:
            factors = [array.element(builder, [*place, *step]) for array in (windows, weights)]
            product = emit_elementwise(builder, "stablehlo.multiply", factors, types, element_type)
            total = load_element(builder, element_type, accumulator)
            total = emit_elementwise(builder, "stablehlo.add", [total, product], types, element_type)
            store_element(builder, element_type, total, accumulator)

        builder.loop_nest(step_shape, add_product)
        places.store(builder, load_element(builder, element_type, accumulator), place)

    lowering.parallel.loop_nest(
        places.shape, compute_element, SCALAR_PRODUCT_TIME.value * max(1, math.prod(step_shape))
    )


# -- blocks -------------------------------------------------------------------------------------


def _compute_blocks(
    lowering,
    convolution: Convolution,
    method: Method,
    windows: BufferTensor,
    weights: BufferTensor,
    places: BufferTensor,
) -> None:
    """Compute a convolution without gaps.

    If the columns are positions of the window, those at which it is only partly filled are computed separately.
    """
    column_count = places.shape[method.columns]
    first, end = convolution.incomplete_dimensions().get(method.columns, (0, column_count))
    for start, stop in ((first, end), (0, first), (end, column_count)):
        if start < stop:
            arrays = [
                range_view(lowering.builder, array, method.columns, start, stop - start)
                for array in (windows, weights, places)
            ]
            is_border = (start, stop) != (first, end)
            BlockLoops(lowering, convolution, method, arrays, first_column=start, is_border=is_border).compute()


class BlockLoops:
    """Loops over all blocks of some neighboring columns of a convolution."""

    def __init__(
        self,
        lowering,
        convolution: Convolution,
        method: Method,
        arrays: Sequence[BufferTensor],
        first_column: int,
        is_border: bool,
    ):
        self.lowering, self.builder, self.convolution, self.method = lowering, lowering.builder, convolution, method
        self.windows, self.weights, self.places = arrays
        self.first_column, self.is_border = first_column, is_border
        self.incomplete = convolution.incomplete_dimensions()
        rows, columns, element_bytes = method.rows, method.columns, self.places.element_type.byte_size
        # The loops over the steps follow the memory layout of the input.
        steps = range(self.places.rank, self.windows.rank)
        self.step_order = sorted(steps, key=lambda step: (step == method.lanes, -self.windows.strides[step]))
        self.step_shape = [self.windows.shape[step] for step in self.step_order]
        self.added_lanes, lanes = 1, 1 if is_border else matrix_kernel.lane_count(element_bytes)
        if method.lanes != columns:
            self.added_lanes, lanes = _power_of_two(min(lanes, self.step_shape[-1])), 1
        dependences = dependences_on(rows, columns, self.windows.strides, self.weights.strides)
        step_count = math.prod(self.step_shape[:-1]) * math.ceil(self.step_shape[-1] / self.added_lanes)
        sizes = self.places.shape[rows], self.places.shape[columns], step_count
        self.size = best_block_size(sizes[0], 1 if is_border else sizes[1], step_count, lanes, dependences)
        lengths = {rows: self.size.rows, columns: self.size.columns}
        self.blocks = [Blocks(count, lengths.get(dimension, 1)) for dimension, count in enumerate(self.places.shape)]
        self.time = self.places.size / (sizes[0] * sizes[1]) * self.size.time(*sizes, dependences)
        self.passes = self._division_into_passes()
        self.weights_in_order = self._weights_in_order() if method.has_rearranged_weights else None

    def compute(self) -> None:
        order = self._loop_order()

        def compute_range(starts: list, counts: list) -> None:
            def compute_pass(number: Index) -> None:
                def compute_block(block: list) -> None:
                    self._compute_block(number, in_order(order, block))

                self.builder.loop_nest(counts, compute_block, starts, unroll=False)

            self.builder.loop(self.passes.chunk_count, compute_pass, unroll=False)

        self.lowering.parallel.for_ranges(
            [self.blocks[dimension].count for dimension in order], compute_range, self.time
        )

    def _division_into_passes(self) -> Division:
        """What the blocks of a pass need stays in the caches, where they find it when they need it again."""
        batch, groups, outputs, *_ = self.places.shape
        shape, count_per_step = self.step_shape, 1
        if self.added_lanes > 1:
            *shape, count_per_step = shape
        bytes_per_step = count_per_step * self.places.element_type.byte_size
        remaining = min(
            int(FAST_CACHE_SHARE.value * self.lowering.tile_bytes) // (self.size.columns * bytes_per_step),
            self.lowering.cache_bytes // (groups * max(batch, outputs) * bytes_per_step),
        )
        remaining = max(remaining, math.ceil(SHORTEST_PASS.value / count_per_step))
        lengths: list[int] = []
        for size in reversed(shape):
            lengths.insert(0, max(1, min(size, remaining)))
            remaining = max(1, remaining // max(1, size))
        return Division.into_blocks(shape, lengths)

    def _loop_order(self) -> list[int]:
        """Dimensions of the places from the outermost loop to the innermost one.

        The elements in registers are neighbors in one of the arrays.  Loops that only change the other one are inside,
        and those that change both follow the memory layout.
        """
        columns = self.method.columns
        array = self.windows if self.windows.strides[columns] != 0 else self.weights
        return sorted(
            range(self.places.rank),
            key=lambda dimension: (array.strides[dimension] == 0, -self.windows.strides[dimension]),
        )

    def _weights_in_order(self) -> BufferTensor:
        """A copy of the weights that each block reads from the beginning to the end.

        It has the same dimensions, but the columns are replaced by blocks, and an additional dimension at the end
        contains the columns of a block.  If the lanes are added, these blocks have a single column.
        """
        columns, rank = self.method.columns, self.places.rank
        blocks = self.blocks[columns] if self.added_lanes == 1 else Blocks(self.places.shape[columns], 1)

        def weight(builder: FunctionBuilder, indices: list) -> Element:
            group, output, *steps, column = indices
            place: list[Index] = [0] * rank
            place[GROUP], place[OUTPUT] = group, output
            place[columns] = builder.index_add(blocks.start(builder, place[columns]), column)
            first_step = [step - rank for step in self.step_order]
            return self.weights.element(builder, [*place, *in_order(first_step, steps)])

        shape = list(self.places.shape)
        shape[columns] = blocks.count
        kept = [GROUP, OUTPUT, *self.step_order]
        copied_shape = [shape[GROUP], shape[OUTPUT], *self.step_shape, blocks.length]
        lazy = LazyTensor(copied_shape, self.weights.element_type, [self.weights], weight, aligned=False)
        copy = self.lowering.copy(lazy)
        strides = [0] * self.windows.rank + [1]
        for dimension, stride in zip(kept, copy.strides):
            strides[dimension] = stride
        full_shape = [*shape, *self.windows.shape[rank:], blocks.length]
        return BufferTensor(copy.storage, full_shape, copy.element_type, copy.offset, strides, writable=False)

    # -- a single block ---------------------------------------------------------------------

    def _compute_block(self, number: Index, block: list[Index]) -> None:
        """Add the products of one pass to some rows and columns of the result."""
        builder, columns = self.builder, self.method.columns
        starts = [blocks.start(builder, index) for blocks, index in zip(self.blocks, block)]
        factors = [self._part_for_block(self.windows, starts), self._part_for_block(self.weights, starts)]
        if self.weights_in_order is not None:
            column_stride = self.weights_in_order.strides[-1 if self.added_lanes == 1 else columns]
            indices = block if self.added_lanes == 1 else starts
            factors[1] = self._part_for_block(self.weights_in_order, indices, column_stride)
        first_steps, step_counts = self._steps(number, starts)
        sums = matrix_kernel.sums_of_products(
            builder, self.size, factors, lambda add: self._for_steps(first_steps, step_counts, add), self.added_lanes
        )
        self._store(sums, number, block, self._part_for_block(self.places, starts))

    def _part_for_block(
        self, array: BufferTensor, starts: list[Index], column_stride: int | None = None
    ) -> BufferTensor:
        """An array with the dimensions row and column, and those of the steps in the order of the loops."""
        rows, columns = self.method.rows, self.method.columns
        steps = self.step_order if array.rank > self.places.rank else []
        strides = [array.strides[dimension] for dimension in (rows, columns, *steps)]
        if column_stride is not None:
            strides[1] = column_stride
        shape = [self.size.rows, self.size.columns, *self.step_shape][: len(strides)]
        offset = self.builder.linear_index(starts, array.strides, array.offset)
        return BufferTensor(array.storage, shape, array.element_type, offset, strides, array.writable)

    def _steps(self, number: Index, place: list[Index]) -> tuple[list[Index], list[Index]]:
        """First steps and their numbers: those of a pass for which the windows lie within the input."""
        first_steps, counts = self.passes.ranges(self.builder, number)
        for dimension in self.incomplete:
            step = self.step_order.index(self.places.rank + 1 + dimension - FIRST_POSITION)
            position = place[dimension]
            if dimension == self.method.columns:
                if not self.is_border:
                    continue
                position = self.builder.index_add(position, self.first_column)
            spatial_dimension = dimension - FIRST_POSITION
            first, count = self.convolution.window.covered_offsets(self.builder, spatial_dimension, position)
            first_steps[step], counts[step] = self._intersection((first_steps[step], counts[step]), (first, count))
        return first_steps, counts

    def _intersection(self, *ranges: tuple[Index, Index]) -> tuple[Index, Index]:
        """First index and size of what two ranges have in common; the size is not positive if this is nothing."""
        builder, ends = self.builder, [self.builder.index_add(first, count) for first, count in ranges]
        first = builder.index_max(*(first for first, _ in ranges))
        return first, builder.index_subtract(builder.index_min(*ends), first)

    def _for_steps(self, first_steps: list[Index], counts: list[Index], add: Callable[..., None]) -> None:
        builder, lanes = self.builder, self.added_lanes
        if lanes == 1:
            builder.loop_nest(counts, add, first_steps)
            return
        size = self.step_shape[-1]

        def add_registers(outer: list) -> None:
            builder.loop(size // lanes, lambda register: add([*outer, builder.index_multiply(register, lanes)]))
            if size % lanes != 0:  # the last register contains some elements again, which must not be added twice
                add([*outer, size - lanes], first_lane=lanes - size % lanes)

        builder.loop_nest(counts, add_registers, first_steps)

    def _store(self, sums: dict, number: Index, block: list[Index], result: BufferTensor) -> None:
        """Add sums to the results of the previous passes, but only those that no other block computes as well."""
        builder, element_type = self.builder, result.element_type
        blocks = [(self.blocks[dimension], block[dimension]) for dimension in (self.method.rows, self.method.columns)]

        def add(total: Value, place: Sequence[Index]) -> None:
            address = result.address(builder, list(place))
            if self.passes.chunk_count > 1:
                previous = builder.load(total.type, address, element_type.byte_size)
                zero = Value(total.type, "zeroinitializer")
                previous = builder.select(builder.icmp("eq", number, 0), zero, previous)
                total = builder.binary("fadd" if element_type.is_float else "add", previous, total)
            builder.store(total, address, element_type.byte_size)

        def store_registers() -> None:
            for place, total in sums.items():
                add(total, place)

        def store_elements() -> None:
            totals = self.lowering.allocate([self.size.rows, self.size.columns], element_type)
            totals.storage.pin()
            matrix_kernel.store_registers(builder, sums, totals)
            overlaps = [size.overlap(builder, index) for size, index in blocks]
            counts = [builder.index_subtract(size.length, overlap) for (size, _), overlap in zip(blocks, overlaps)]
            builder.loop_nest(counts, lambda place: add(totals.element(builder, place), place), overlaps)
            totals.storage.unpin()

        has_neighbors = self.size.lanes == 1 or result.strides[1] == 1
        if has_neighbors and not any(size.can_overlap for size, _ in blocks):
            store_registers()
        elif has_neighbors:
            overlaps = [size.overlap(builder, index) for size, index in blocks]
            builder.when(builder.icmp("eq", builder.index_add(*overlaps), 0), store_registers, store_elements)
        else:
            store_elements()


def _power_of_two(number: int) -> int:
    """The largest one that does not exceed the number."""
    return 1 << max(0, number.bit_length() - 1)
