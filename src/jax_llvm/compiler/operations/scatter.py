"""Updates of selected elements, such as ``array.at[indices].add(updates)``.

Every index vector tells where in the array a window of updates belongs.  Often
the window is a single element.  Several index vectors can refer to the same
element, whose updates have to be performed one after the other.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from ...constants import constant, size_constant
from ...element_types import IDENTITY_ELEMENTS, INT32, INT64
from .. import mlir_reader as reader
from ..ir_builder import Index, Value
from ..parallel import evaluation_time
from ..registry import lowers
from ..tensors import SIMPLE_OPERATION_TIME, BufferTensor, Tensor, element_count
from .data_movement import IndexVectors, index_to_element
from .reductions import combine_partial_results, part_of_first_dimension

# Estimated durations in nanoseconds
INDEX_TIME = constant(
    "scatter.index_time",
    0.4,
    (0.01, 100),
    "ns for reading a number of an index vector and comparing it with the bounds",
)
SORTING_TIME = constant(
    "scatter.sorting_time",
    0.5,
    (0.01, 100),
    "ns for storing the number of an index vector, in addition to reading it twice",
)
# Updates and indices that take longer than this are computed beforehand with SIMD instructions, except for updates of
# wide windows.
SLOW_UPDATE_TIME = constant(
    "scatter.slow_update_time", 1.0, (0.01, 1000), "ns from which on updates and indices are computed beforehand"
)
WIDE_WINDOW = constant(
    "scatter.wide_window", 8, (1, 1024), "elements from which on updates of windows need not be computed beforehand"
)
UPDATE_TIME = constant("scatter.update_time", 0.2, (0.01, 100), "ns for an element, in addition to accessing it")
LONG_DIMENSION = constant(
    "scatter.long_dimension", 4, (1, 1000), "elements for each chunk that a dimension needs to be divided"
)
# How long it takes to read and write an element at any place of an array that fits into one of the caches
ACCESS_TIMES = [
    (
        size_constant(f"scatter.{cache}_cache_bytes", limit, limits, f"of arrays that fit into the {cache} cache"),
        constant(f"scatter.{cache}_cache_time", time, (0.01, 1000), "ns for reading and writing an element there"),
    )
    for cache, limit, limits, time in (
        ("first", 64 << 10, (8 << 10, 1 << 20), 0.4),
        ("second", 1 << 20, (64 << 10, 64 << 20), 0.7),
        ("shared", 32 << 20, (1 << 20, 4 << 30), 1.8),
    )
]
MAIN_MEMORY_ACCESS_TIME = constant(
    "scatter.main_memory_time", 5.0, (0.01, 1000), "ns for the same if an array does not fit into the caches"
)


def _access_time(byte_size: int) -> float:
    """Average duration of reading and writing an element of an array of this size in any order."""
    return next((time.value for limit, time in ACCESS_TIMES if byte_size <= limit.value), MAIN_MEMORY_ACCESS_TIME.value)


def _time_of_updates(array_bytes: int, window_size: int) -> float:
    """Average duration per element of a window, whose elements are assumed to be neighbors."""
    return UPDATE_TIME.value + _access_time(array_bytes) / window_size


def _scatter_time(operation) -> float:
    shape, element_type = reader.tensor_type(operation.operands[0])
    index_count, index_size = _index_shape(operation)
    update_count = reader.size_of(operation.operands[-1])
    window_size = max(1, update_count // max(1, index_count))
    update_time = _time_of_updates(element_count(shape) * element_type.byte_size, window_size)
    return len(operation.results) * (index_count * index_size * INDEX_TIME.value + update_count * update_time)


def _index_shape(operation) -> tuple[int, int]:
    """The number of index vectors and their length."""
    numbers = reader.dimension_numbers(operation, "scatter_dimension_numbers")
    size = len(numbers.get("scatter_dims_to_operand_dims", []))
    return reader.size_of(operation.operands[len(operation.results)]) // max(1, size), size


@lowers("stablehlo.scatter", time=_scatter_time)
def lower_scatter(lowering, entry) -> None:
    scatter = Scatter(lowering, entry)
    if element_count(scatter.update_shape):
        scatter.perform()
    lowering.bind_results(entry, scatter.results)


class Scatter:
    """Generates loops over the updates.

    The dimensions of ``updates`` are either those of the windows or those of
    the array of index vectors.  Outer loops select an index vector, inner loops
    an element of its window.  If a window comprises whole slices of the array,
    such as all rows of a matrix, loops over the slices come first.
    """

    def __init__(self, lowering, entry):
        operation = entry.operation
        self.lowering, self.entry = lowering, entry
        count, operands = len(operation.results), list(operation.operands)
        numbers = reader.dimension_numbers(operation, "scatter_dimension_numbers")
        self.shape, element_type = reader.tensor_type(operands[0])
        self.update_shape, _ = reader.tensor_type(operands[-1])
        self.index_map = numbers.get("scatter_dims_to_operand_dims", [])
        window_dimensions = numbers.get("update_window_dims", [])
        index_dimensions = [d for d in range(len(self.update_shape)) if d not in window_dimensions]
        self.index_dimensions = index_dimensions
        batching = numbers.get("input_batching_dims", [])
        missing = [*batching, *numbers.get("inserted_window_dims", [])]  # dimensions that windows do not have
        remaining = iter(window_dimensions)
        # Dimension of the array -> corresponding dimension of the updates
        self.dimensions = {d: next(remaining) for d in range(len(self.shape)) if d not in missing}
        self.window_sizes = [
            self.update_shape[self.dimensions[d]] if d in self.dimensions else 1 for d in range(len(self.shape))
        ]
        self.results = [lowering.updatable(entry, value) for value in operands[:count]]
        (index_tensor,) = self._quickly_computed([operands[count]])
        self.vectors = IndexVectors(lowering, index_tensor, numbers.get("index_vector_dim", 0))
        batch_positions = map(self.vectors.batch_position, numbers.get("scatter_indices_batching_dims", []))
        batch_dimensions = {d: index_dimensions[position] for d, position in zip(batching, batch_positions)}

        free = []  # dimensions of whole slices
        if element_count([self.update_shape[d] for d in index_dimensions]) > 1:
            for dimension in range(len(self.shape)):
                if dimension not in self.dimensions or dimension in self.index_map:
                    break
                free.append(self.dimensions[dimension])
        independent = [*free, *batch_dimensions.values()]
        self.dimensions |= batch_dimensions
        self.dimension_of_update = {update_dimension: d for d, update_dimension in self.dimensions.items()}
        if reader.boolean_attribute(operation, "unique_indices"):
            independent += [d for d in index_dimensions if d not in independent]
        self.outer = [*independent, *(d for d in index_dimensions if d not in independent)]
        self.inner = [d for d in range(len(self.update_shape)) if d not in self.outer]
        self.outer_shape = [self.update_shape[d] for d in self.outer]
        self.inner_shape = [self.update_shape[d] for d in self.inner]
        self.independent_rank = len(independent)  # number of outer dimensions without conflicts

        self.index_time = INDEX_TIME.value * len(self.index_map)
        has_wide_windows = bool(self.inner_shape) and self.inner_shape[-1] >= WIDE_WINDOW.value
        updates = operands[count + 1 :]
        self.updates = lowering.fusable(*updates) if has_wide_windows else self._quickly_computed(updates)
        array_bytes = element_count(self.shape) * element_type.byte_size
        window_size = max(1, element_count(self.inner_shape))
        self.time_per_update = evaluation_time(self.updates) + count * _time_of_updates(array_bytes, window_size)
        self.window_time = self.time_per_update * window_size
        window_count, parallel = element_count(self.outer_shape), lowering.parallel
        self.time = window_count * (self.index_time + self.window_time)
        self.chunk_count = min(parallel.chunk_count(self.time), parallel.thread_count, max(1, window_count))

    def _quickly_computed(self, values: Sequence) -> list[Tensor]:
        """Operands whose elements are needed one by one; they are stored if computing them takes long."""
        return [
            self.lowering.materialize(tensor) if evaluation_time([tensor]) > SLOW_UPDATE_TIME.value else tensor
            for tensor in self.lowering.fusable(*values)
        ]

    # -- code for some of the updates -------------------------------------------------------

    def _update_windows(self, results: Sequence[BufferTensor], starts: Sequence[Index], sizes: Sequence[Index]) -> None:
        self.lowering.builder.loop_nest(sizes, lambda outer: self.update_window(results, outer), starts)

    def update_window(self, results: Sequence[BufferTensor], outer: Sequence[Index]) -> None:
        """Perform the updates that belong to certain indices of the outer dimensions."""
        builder = self.lowering.builder
        starts, is_inside = self.window_position(outer)
        if is_inside.name == "false":
            return

        def update_element(inner: list) -> None:
            indices = [index for _, index in sorted(zip([*self.outer, *self.inner], [*outer, *inner]))]
            position = list(starts)
            for update_dimension, index in zip(self.inner, inner):
                dimension = self.dimension_of_update[update_dimension]
                position[dimension] = builder.index_add(position[dimension], index)
            current = [result.element(builder, position) for result in results]
            updates = [tensor.element(builder, indices) for tensor in self.updates]
            for result, element in zip(results, self.lowering.scalar_region(self.entry, 0, [*current, *updates])):
                result.store(builder, element, position)

        update = lambda: self.lowering.parallel.loop_nest(self.inner_shape, update_element, self.time_per_update)
        if is_inside.name == "true":
            update()
        else:
            builder.when(is_inside, update)

    def window_position(self, outer: Sequence[Index]) -> tuple[list[Index], Value]:
        """Where a window begins, and whether it lies inside of the array; otherwise it is ignored."""
        builder, update_indices = self.lowering.builder, dict(zip(self.outer, outer))
        starts: list[Index] = [0] * len(self.shape)
        for dimension, update_dimension in self.dimensions.items():
            starts[dimension] = update_indices.get(update_dimension, 0)
        index_position, is_inside = [update_indices[d] for d in self.index_dimensions], Value("i1", "true")
        for component, dimension in enumerate(self.index_map):
            limit = self.shape[dimension] - self.window_sizes[dimension]
            start = self.vectors.component(builder, index_position, component)
            starts[dimension] = start
            if limit < 0 or (isinstance(start, int) and not 0 <= start <= limit):
                return starts, Value("i1", "false")
            if not isinstance(start, int):  # as unsigned numbers, negative indices are large
                condition = builder.icmp("ule", start, limit)
                is_inside = condition if is_inside.name == "true" else builder.binary("and", is_inside, condition)
        return starts, is_inside

    # -- distribution over the threads -------------------------------------------------------

    def perform(self) -> None:
        """Perform all updates in the fastest way."""
        parallel, count = self.lowering.parallel, element_count(self.outer_shape)
        sequential = lambda: self._update_windows(self.results, [0] * len(self.outer), self.outer_shape)
        if parallel.chunk_count(self.time) == 1 or parallel.chunk_count(self.window_time) >= count:
            sequential()  # apart from loops over the elements of a window
            return
        if parallel.has_enough_iterations(element_count(self.outer_shape[: self.independent_rank]), self.time):
            self._update_independent_windows()
            return
        candidates = [
            (self._time_with_copies(), self._update_copies),
            (self._time_with_sorting(), self._update_parts),
        ]
        time, method = min(candidates, key=lambda candidate: candidate[0])
        if math.isfinite(time) and time < parallel.time_limit(self.time):
            method()
        else:
            sequential()

    def _update_independent_windows(self) -> None:
        """Different threads take care of windows that do not overlap."""

        def update_range(starts: list[Index], sizes: list[Index]) -> None:
            remaining = self.outer_shape[len(starts) :]
            self._update_windows(self.results, [*starts, *[0] * len(remaining)], [*sizes, *remaining])

        self.lowering.parallel.for_ranges(self.outer_shape[: self.independent_rank], update_range, self.time)

    def _update_range(self, results: Sequence[BufferTensor], first: Index, size: Index) -> None:
        """Perform the updates for a range of index vectors, which are numbered in the order of the loops."""

        def update_window(offset: Index) -> None:
            self.update_window(results, self.outer_indices(self.lowering.builder.index_add(first, offset)))

        self.lowering.builder.loop(size, update_window, unroll=False)

    def outer_indices(self, number: Index) -> list[Index]:
        builder, indices = self.lowering.builder, []
        for position, size in reversed(list(enumerate(self.outer_shape))):
            if element_count(self.outer_shape[:position]) == 1:
                indices.append(number)
                number = 0
            else:
                number = builder.index_as_value(number)
                indices.append(builder.binary("urem", number, Value("i64", str(size))))
                number = builder.binary("udiv", number, Value("i64", str(size)))
        return indices[::-1]

    def chunk(self, chunk: Index) -> tuple[Index, Index]:
        """First number and count of the index vectors for a thread."""
        builder, count = self.lowering.builder, element_count(self.outer_shape)
        chunk_size = -(-count // self.chunk_count)
        first = builder.index_clamp(builder.index_multiply(chunk, chunk_size), 0, count)
        return first, builder.index_clamp(builder.index_subtract(count, first), 0, chunk_size)

    # Every thread updates a copy of the array.  In the end, the copies are combined.

    def _time_with_copies(self) -> float:
        if len(self.results) != 1 or reader.combining_operation(self.entry.operation) is None:
            return math.inf
        if self.results[0].storage.shared_by is not None:  # combining the copies modifies all elements
            return math.inf
        # Every thread has to initialize its copy, and to combine a part of all copies.
        time_per_element = 2 * SIMPLE_OPERATION_TIME.value + 3 * self.results[0].time_per_element
        return self.time / self.chunk_count + 2 * element_count(self.shape) * time_per_element

    def _update_copies(self) -> None:
        lowering, (result,), chunk_count = self.lowering, self.results, self.chunk_count
        operation, element_type = reader.combining_operation(self.entry.operation), result.element_type
        assert operation is not None
        copies = lowering.allocate([chunk_count, *self.shape], element_type)
        copies.storage.pin()

        def update_copy(chunk: Index) -> None:
            identity = lowering.constant_element(IDENTITY_ELEMENTS[operation](element_type), element_type)
            copy = part_of_first_dimension(lowering.builder, copies, chunk)
            lowering.evaluate([(lowering.uniform(self.shape, element_type, identity), copy)])
            self._update_range([copy], *self.chunk(chunk))

        lowering.parallel.for_chunks(chunk_count, update_copy, self.time)
        combine_partial_results(lowering, result, copies, operation)
        copies.storage.unpin()

    # Every thread updates another part of the array, in the original order.

    @property
    def divided_dimension(self) -> int | None:
        """The dimension of the array that is divided among the threads."""
        dimensions = [d for d in sorted(self.index_map) if self.window_sizes[d] == 1]
        is_long = lambda dimension: self.shape[dimension] >= LONG_DIMENSION.value * self.chunk_count
        return next(filter(is_long, dimensions), max(dimensions, key=lambda d: self.shape[d], default=None))

    def _time_with_sorting(self) -> float:
        if self.divided_dimension is None:
            return math.inf
        sorting_time = element_count(self.outer_shape) * (self.index_time + SORTING_TIME.value)
        return (self.time + sorting_time) / self.chunk_count

    def _update_parts(self) -> None:
        dimension, parallel = self.divided_dimension, self.lowering.parallel
        assert dimension is not None
        windows = SortedWindows(self, dimension)
        parallel.for_chunks(self.chunk_count, windows.count, self.time)
        windows.reserve_memory()
        parallel.for_chunks(self.chunk_count, windows.sort, self.time)
        parallel.for_chunks(self.chunk_count, windows.update_part, self.time)
        windows.release()


class SortedWindows:
    """A counting sort of the index vectors by the part of the array that they refer to."""

    def __init__(self, scatter: Scatter, dimension: int):
        self.scatter, self.lowering, self.part_count = scatter, scatter.lowering, scatter.chunk_count
        self.dimension = dimension
        self.part_size = -(-scatter.shape[dimension] // self.part_count)
        window_count, allocate = element_count(scatter.outer_shape), self.lowering.allocate
        self.numbers = allocate([window_count], INT32 if window_count < 2**31 else INT64)
        # How many windows of a chunk belong to each part, and later where to store the number of the next one.
        # Threads should not write to the same cache lines.
        self.counts = allocate([self.part_count, max(self.part_count, 16)], INT64)
        for array in (self.numbers, self.counts):
            array.storage.pin()

    def release(self) -> None:
        for array in (self.numbers, self.counts):
            array.storage.unpin()

    def _integer(self, array: BufferTensor, *indices: Index) -> Index:
        return self.lowering.to_index(array.element(self.lowering.builder, list(indices)), array.element_type)

    def _for_windows(self, chunk: Index, action: Callable[[Index, Index], None]) -> None:
        """Call ``action(number, part)`` for the windows of a chunk that lie inside of the array."""
        scatter, builder = self.scatter, self.lowering.builder
        first, size = scatter.chunk(chunk)

        def visit(offset: Index) -> None:
            number = builder.index_add(first, offset)
            starts, is_inside = scatter.window_position(scatter.outer_indices(number))

            def visit_window() -> None:
                start = builder.index_as_value(starts[self.dimension])
                action(number, builder.binary("udiv", start, Value("i64", str(self.part_size))))

            builder.when(is_inside, visit_window)

        builder.loop(size, visit, unroll=False)

    def count(self, chunk: Index) -> None:
        builder, zero = self.lowering.builder, self.lowering.constant_element(0, INT64)
        builder.loop(self.part_count, lambda part: self.counts.store(builder, zero, [chunk, part]))

        def increase(number: Index, part: Index) -> None:
            self.counts.store(builder, builder.index_add(self._integer(self.counts, chunk, part), 1), [chunk, part])

        self._for_windows(chunk, increase)

    def reserve_memory(self) -> None:
        """Replace the counts by positions, such that all windows of a part are neighbors in the original order."""
        builder = self.lowering.builder
        total = self.lowering.scalar_slot(INT64, self.lowering.constant_element(0, INT64))

        def reserve(part: Index, chunk: Index) -> None:
            size, position = self._integer(self.counts, chunk, part), builder.load("i64", total, 8)
            self.counts.store(builder, position, [chunk, part])
            builder.store(builder.index_add(position, size), total, 8)

        builder.loop_nest([self.part_count] * 2, lambda indices: reserve(*indices))

    def sort(self, chunk: Index) -> None:
        builder = self.lowering.builder

        def append(number: Index, part: Index) -> None:
            position = self._integer(self.counts, chunk, part)
            self.numbers.store(builder, index_to_element(builder, number, self.numbers.element_type), [position])
            self.counts.store(builder, builder.index_add(position, 1), [chunk, part])

        self._for_windows(chunk, append)

    def update_part(self, part: Index) -> None:
        scatter, builder = self.scatter, self.lowering.builder
        # Now the last row tells where the numbers for each part end, and those for the next one begin.
        is_first, zero = builder.icmp("eq", part, 0), Value("i64", "0")
        part_before = builder.select(is_first, zero, builder.index_subtract(part, 1))
        first = builder.select(is_first, zero, self._integer(self.counts, self.part_count - 1, part_before))
        size = builder.index_subtract(self._integer(self.counts, self.part_count - 1, part), first)

        def update_window(offset: Index) -> None:
            number = self._integer(self.numbers, builder.index_add(first, offset))
            scatter.update_window(scatter.results, scatter.outer_indices(number))

        builder.loop(size, update_window, unroll=False)
