"""Sliding windows: pooling and cumulative reductions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from ...constants import constant
from ...element_types import INT64
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Index, Value
from ..parallel import Division, evaluation_time
from ..registry import lowers
from ..tensors import (
    BufferTensor,
    Element,
    Tensor,
    element_count,
    load_element,
    store_element,
)
from .reductions import Accumulator, Reducer, all_converted, part_of_first_dimension, reduce_range

REDUCE_WINDOW_TIME = constant("windows.reduce_window_time", 0.5, (0.01, 100), "ns for each element of the result")
SELECT_AND_SCATTER_TIME = constant(
    "windows.select_and_scatter_time", 0.5, (0.01, 100), "ns for each element of the result"
)


@dataclass(frozen=True)
class Window:
    """Positions of a (strided, dilated, padded) window over a tensor."""

    input_shape: Sequence[int]
    sizes: Sequence[int]
    strides: Sequence[int]
    base_dilations: Sequence[int]  # gaps between the elements of the input
    dilations: Sequence[int]  # gaps between the elements of the window
    padding: Sequence[tuple[int, int]]

    @classmethod
    def of_operation(cls, operation, input_shape: Sequence[int]) -> Window:
        rank = len(input_shape)

        def attribute(name: str) -> list[int]:
            return reader.integer_list(reader.attribute_text(operation, name)) or [1] * rank

        return cls(
            input_shape,
            attribute("window_dimensions"),
            attribute("window_strides"),
            attribute("base_dilations"),
            attribute("window_dilations"),
            reader.padding_pairs(operation, "padding", rank),
        )

    def interior(self, dimension: int, position_count: int) -> tuple[int, int]:
        """Range of the positions along a dimension at which the window lies completely within the tensor."""
        stride, (low, _) = self.strides[dimension], self.padding[dimension]
        extent = (self.sizes[dimension] - 1) * self.dilations[dimension]
        first = max(0, -(-low // stride))
        end = (self.input_shape[dimension] - 1 - extent + low) // stride + 1
        return min(first, position_count), max(min(first, position_count), min(end, position_count))

    def cumulative_axis(self) -> tuple[int, bool] | None:
        """(axis, is_reversed) if the windows describe a running reduction along one axis."""
        axes = [axis for axis, size in enumerate(self.sizes) if size != 1]
        steps = [*self.strides, *self.base_dilations, *self.dilations]
        if len(axes) != 1 or any(step != 1 for step in steps):
            return None
        (axis,) = axes
        size = self.input_shape[axis]
        if self.sizes[axis] != size or any(p != (0, 0) for other, p in enumerate(self.padding) if other != axis):
            return None
        return {(size - 1, 0): (axis, False), (0, size - 1): (axis, True)}.get(self.padding[axis])

    def visit(self, builder: FunctionBuilder, position: Sequence[Index], body: Callable[[list, list], None]) -> None:
        """Call ``body(input_indices, offsets)`` for all elements covered by the window at ``position``."""
        rank = len(self.sizes)
        indices: list[Index] = [0] * rank
        offsets: list[Index] = [0] * rank

        def visit_dimension(dimension: int, visit_inner: Callable[[], None]) -> None:
            origin, dilation = self._origin(builder, dimension, position[dimension]), self.dilations[dimension]
            first, count = self.covered_offsets(builder, dimension, position[dimension])

            def visit_offset(step: Index) -> None:
                offset = builder.index_add(step, first)
                index = builder.index_add(origin, builder.index_multiply(offset, dilation))
                offsets[dimension], indices[dimension] = offset, index
                if self.base_dilations[dimension] == 1:
                    visit_inner()
                else:
                    self._visit_dilated(builder, dimension, indices, visit_inner)

            builder.loop(count, visit_offset)

        def visit_element() -> None:
            body(list(indices), list(offsets))

        visit: Callable[[], None] = visit_element
        for dimension in reversed(range(rank)):
            visit = partial(visit_dimension, dimension, visit)
        visit()

    def _origin(self, builder: FunctionBuilder, dimension: int, position: Index) -> Index:
        """The index of the input at which the window begins; it can be negative."""
        return builder.index_subtract(
            builder.index_multiply(position, self.strides[dimension]), self.padding[dimension][0]
        )

    def covered_offsets(self, builder: FunctionBuilder, dimension: int, position: Index) -> tuple[Index, Index]:
        """First offset and number of offsets that lie inside of the input."""
        size, dilation = self.sizes[dimension], self.dilations[dimension]
        low, high = self.padding[dimension]
        if self.base_dilations[dimension] != 1 or (low <= 0 and high <= 0):
            return 0, size
        origin = self._origin(builder, dimension, position)

        def divide(numerator: Index) -> Index:  # rounds towards zero, numerator is not negative
            if isinstance(numerator, int):
                return numerator // dilation
            return numerator if dilation == 1 else builder.binary("udiv", numerator, Value("i64", str(dilation)))

        limit = size * dilation
        first = divide(builder.index_clamp(builder.index_subtract(dilation - 1, origin), 0, limit))
        remaining = builder.index_subtract(self.input_shape[dimension] - 1 + dilation, origin)
        end = divide(builder.index_clamp(remaining, 0, limit))
        return first, builder.index_subtract(end, first)

    def _visit_dilated(
        self, builder: FunctionBuilder, dimension: int, indices: list, visit_inner: Callable[[], None]
    ) -> None:
        """Input elements are ``base_dilation`` apart; the window may fall in between."""
        dilation = self.base_dilations[dimension]
        index = indices[dimension]
        if isinstance(index, int):
            if index >= 0 and index % dilation == 0 and index // dilation < self.input_shape[dimension]:
                indices[dimension] = index // dilation
                visit_inner()
            return
        divisor = Value("i64", str(dilation))
        quotient = builder.binary("sdiv", index, divisor)
        is_multiple = builder.icmp("eq", builder.binary("srem", index, divisor), 0)
        is_inside = builder.icmp("ult", quotient, self.input_shape[dimension])
        indices[dimension] = quotient
        builder.when(builder.binary("and", is_multiple, is_inside), visit_inner)


@lowers("stablehlo.reduce_window", time=REDUCE_WINDOW_TIME)
def lower_reduce_window(lowering, entry) -> None:
    operation, builder = entry.operation, lowering.builder
    count = len(operation.results)
    window = Window.of_operation(operation, reader.tensor_type(operation.operands[0])[0])
    output_shape, _ = reader.tensor_type(operation.results[0])
    element_types = [reader.tensor_type(result)[1] for result in operation.results]
    reducer = Reducer.of_region(lowering, entry, 0, element_types)
    initial = reducer.initial_elements(operation.operands[count:])
    cumulative = window.cumulative_axis()
    inputs = all_converted([lowering.random_access(v) for v in operation.operands[:count]], reducer.element_types)
    inputs = [lowering.quickly_readable(tensor) for tensor in inputs]
    results = [lowering.allocate(output_shape, element_type) for element_type in reducer.element_types]
    time_per_element = evaluation_time(inputs) + reducer.time_per_element
    if cumulative:
        RunningReduction(lowering, inputs, initial, reducer, results, *cumulative).compute(time_per_element)
        lowering.bind_results(entry, all_converted(results, element_types))
        return

    def reduce_window_at(position: list) -> None:
        accumulator = reducer.accumulator()
        accumulator.set(initial)
        window.visit(
            builder,
            position,
            lambda indices, _: accumulator.combine([tensor.element(builder, indices) for tensor in inputs]),
        )
        for result, element in zip(results, accumulator.get()):
            result.store(builder, element, position)

    lowering.parallel.loop_nest(output_shape, reduce_window_at, element_count(window.sizes) * time_per_element)
    lowering.bind_results(entry, all_converted(results, element_types))


class RunningReduction:
    """Cumulative sums and the like along one axis, in linear time."""

    def __init__(
        self,
        lowering,
        inputs: Sequence[Tensor],
        initial: Sequence[Element],
        reducer: Reducer,
        results: Sequence[BufferTensor],
        axis: int,
        is_reversed: bool,
    ):
        self.lowering, self.reducer = lowering, reducer
        self.inputs, self.initial, self.results = inputs, initial, results
        self.axis, self.is_reversed = axis, is_reversed
        self.shape = inputs[0].shape
        self.other_shape = [*self.shape[:axis], *self.shape[axis + 1 :]]

    def compute(self, time_per_element: float) -> None:
        parallel, time = self.lowering.parallel, element_count(self.shape) * time_per_element

        def compute_lanes(starts: list, sizes: list) -> None:
            self._compute_part(0, self.shape[self.axis], starts, sizes, lambda _: self.initial)

        if time == 0:
            return
        if parallel.has_enough_iterations(element_count(self.other_shape), time):
            parallel.for_ranges(self.other_shape, compute_lanes, time)
        else:
            self._compute_in_two_passes(time)

    def _compute_part(
        self, first: Index, length: Index, starts: list, sizes: list, initial_at: Callable[[list], Sequence[Element]]
    ) -> None:
        """A range of the axis and of all other dimensions; ``initial_at`` returns what has been accumulated before."""
        builder, axis = self.lowering.builder, self.axis
        accumulator = Accumulator(self.lowering, self.reducer.combine, self.reducer.element_types)  # keeps the order
        last = builder.index_add(builder.index_add(first, length), -1)
        is_innermost = element_count(self.shape[axis + 1 :]) == 1

        def visit_outer(outer: list) -> None:
            if is_innermost:
                accumulator.set(initial_at([*outer, *[0] * (len(self.shape) - axis - 1)]))

            def visit_step(step: Index) -> None:
                index = builder.index_subtract(last, step) if self.is_reversed else builder.index_add(first, step)

                def visit_inner(inner: list) -> None:
                    indices = [*outer, index, *inner]
                    elements = [tensor.element(builder, indices) for tensor in self.inputs]
                    if not is_innermost:
                        if isinstance(step, int) and step == 0:
                            accumulator.set(initial_at([*outer, *inner]))
                        else:
                            previous = [*outer, builder.index_add(index, 1 if self.is_reversed else -1), *inner]
                            accumulator.set([result.element(builder, previous) for result in self.results])
                    accumulator.combine(elements)
                    for result, element in zip(self.results, accumulator.get()):
                        result.store(builder, element, indices)

                builder.loop_nest(sizes[axis:], visit_inner, starts[axis:])

            if is_innermost:
                builder.loop(length, visit_step)
            else:  # the first step starts from the initial value
                visit_step(0)
                builder.loop(builder.index_add(length, -1), lambda step: visit_step(builder.index_add(step, 1)))

        builder.loop_nest(sizes[:axis], visit_outer, starts[:axis])

    def _compute_in_two_passes(self, time: float) -> None:
        """Reduce parts of the axis at first, in order to know what each part of the running reduction begins with."""
        lowering, reducer, builder = self.lowering, self.reducer, self.lowering.builder
        division = Division([self.shape[self.axis]], lowering.parallel.chunk_count(time))
        totals = [lowering.allocate([division.chunk_count, *self.other_shape], t) for t in reducer.element_types]
        for tensor in totals:
            tensor.retain()

        def reduce_chunk(chunk: Index) -> None:
            starts: list[Index] = [0] * len(self.shape)
            sizes: list[Index] = [*self.shape]
            (starts[self.axis],), (sizes[self.axis],) = division.ranges(lowering.builder, chunk)
            targets = [part_of_first_dimension(lowering.builder, tensor, chunk) for tensor in totals]
            identity = reducer.identity(self.initial)
            reduce_range(lowering, self.inputs, identity, [self.axis], reducer, targets, starts, sizes)

        lowering.parallel.for_chunks(division.chunk_count, reduce_chunk, time)
        accumulator = reducer.accumulator()

        def accumulate_totals(position: list) -> None:
            accumulator.set(self.initial)

            def visit(step: Index) -> None:
                chunk = builder.index_subtract(division.chunk_count - 1, step) if self.is_reversed else step
                before = accumulator.get()
                accumulator.combine([tensor.element(builder, [chunk, *position]) for tensor in totals])
                for tensor, element in zip(totals, before):
                    tensor.store(builder, element, [chunk, *position])

            builder.loop(division.chunk_count, visit)

        builder.loop_nest(self.other_shape, accumulate_totals)

        def compute_chunk(chunk: Value) -> None:
            (first,), (length,) = division.ranges(lowering.builder, chunk)

            def initial_at(position: list) -> list[Element]:
                return [tensor.element(lowering.builder, [chunk, *position]) for tensor in totals]

            self._compute_part(first, length, [0] * len(self.other_shape), self.other_shape, initial_at)

        lowering.parallel.for_chunks(division.chunk_count, compute_chunk, time)
        for tensor in totals:
            tensor.release()


@lowers("stablehlo.select_and_scatter", time=SELECT_AND_SCATTER_TIME)
def lower_select_and_scatter(lowering, entry) -> None:
    """Gradient of max/min pooling: route every source element to the selected input position."""
    operation, builder = entry.operation, lowering.builder
    operand = lowering.random_access(operation.operands[0])
    (source,) = lowering.fusable(operation.operands[1])
    initial = lowering.scalar(operation.operands[2])
    window = Window.of_operation(operation, operand.shape)
    element_type = operand.element_type
    result = lowering.allocate(operand.shape, element_type)
    lowering.evaluate([(lowering.uniform(operand.shape, element_type, initial), result)])
    best_value = lowering.scalar_slot(element_type)
    best_position = [lowering.scalar_slot(INT64) for _ in operand.shape]
    found = lowering.scalar_slot(INT64)

    def scatter_source(position: list) -> None:
        builder.store(Value("i64", "0"), found, 8)

        def consider(indices: list, _) -> None:
            candidate = operand.element(builder, indices)

            def remember() -> None:
                store_element(builder, element_type, candidate, best_value)
                for slot, index in zip(best_position, indices):
                    builder.store(builder.index_as_value(index), slot, 8)
                builder.store(Value("i64", "1"), found, 8)

            is_first = builder.icmp("eq", builder.load("i64", found, 8), 0)
            best = load_element(builder, element_type, best_value)
            keep_best = lowering.scalar_region(entry, 0, [best, candidate])[0]
            replace = builder.binary("xor", keep_best, Value("i1", "true"))
            builder.when(builder.binary("or", is_first, replace), remember)

        store_element(builder, element_type, initial, best_value)
        window.visit(builder, position, consider)

        def scatter() -> None:
            target = [builder.load("i64", slot, 8) for slot in best_position]
            elements = [source.element(builder, position), result.element(builder, target)]
            result.store(builder, lowering.scalar_region(entry, 1, elements)[0], target)

        builder.when(builder.icmp("ne", builder.load("i64", found, 8), 0), scatter)

    builder.loop_nest(source.shape, scatter_source)
    lowering.bind_results(entry, [result])
