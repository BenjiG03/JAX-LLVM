"""Sorting.

Runs of a few elements are sorted first, then neighboring runs are merged in
pairs until a single one is left.  Processors cannot predict the results of the
comparisons, so none of the branches depends on them.  Without these branches,
every step of a merge has to wait for the comparison of the previous step.
Therefore several independent merges are interleaved.  Long runs are divided at
suitable positions for this, which also allows several threads to merge them.

If only the first elements of the sorted array are needed, most of the others
are skipped, because a comparison with the last one of these suffices.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from ...constants import constant
from ...element_types import BOOL, INT64
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Index, Value
from ..registry import lowers
from ..tensors import (
    BufferTensor,
    Element,
    LazyTensor,
    Storage,
    Tensor,
    element_count,
    load_element,
    slice_view,
    store_element,
)
from .data_movement import index_to_element
from .elementwise import compare

RUN_LENGTH = constant(
    "sorting.run_length",
    8,
    (2, 32),
    "elements that are sorted by comparing all pairs of them",
    maximum=64,
    is_power_of_two=True,
)
SMALLEST_PIECE = constant(
    "sorting.smallest_piece",
    16,
    (1, 1024),
    "elements that are merged without interruption at least",
    is_power_of_two=True,
)
LARGEST_PIECE = constant(
    "sorting.largest_piece",
    1024,
    (16, 65536),
    "elements that are merged without interruption at most",
    is_power_of_two=True,
)
PIECES_AT_ONCE = constant("sorting.pieces_at_once", 4, (1, 16), "merges that are interleaved")
LARGEST_BLOCK = constant(
    "sorting.largest_block",
    2**14,
    (64, 2**24),
    "elements that a thread sorts on its own, so that they stay in its cache",
)
SKIPPED_ELEMENTS = constant(
    "sorting.skipped_elements", 16, (1, 256), "elements that top_k skips at once if none of them is needed"
)
SORTING_TIME = constant("sorting.sorting_time", 2.5, (0.05, 100), "ns for each element and merge")
SCANNING_TIME = constant("sorting.scanning_time", 0.5, (0.01, 100), "ns for each element that is probably skipped")

Columns = Sequence[BufferTensor]  # arrays of equal length that are sorted together
NewColumns = Callable[[Columns, int], Columns]


def _sorting_time(length: int) -> float:
    """Estimated duration of sorting an array in nanoseconds."""
    return SORTING_TIME.value * length * (1 + _merge_count(length, 1))


def _selection_time(length: int, count: int) -> float:
    """Estimated duration of finding the first elements of an array; it depends on their original order."""
    candidate_count = _candidate_count(count)
    if length < candidate_count:
        return math.inf
    return SCANNING_TIME.value * length + (1 + math.log(length / count)) * _sorting_time(candidate_count)


def _candidate_count(count: int) -> int:
    """Size of an array for the first elements that are known so far, and others that may replace them."""
    return 2 * count + SKIPPED_ELEMENTS.value


def _parts_for_selection(length: int, count: int, thread_count: int) -> int:
    """From how many parts of an array to select elements before sorting; 0 if it takes less time to sort everything."""

    def duration(part_count: int) -> float:
        if part_count == 0:
            return _sorting_time(length) / thread_count
        time = _selection_time(length // part_count, count)
        return time + (_sorting_time(part_count * count) / thread_count if part_count > 1 else 0)

    return min(0, 1, thread_count, key=duration)


def _time_of_sort(operation) -> float:
    shape, _ = reader.tensor_type(operation.operands[0])
    length = shape[reader.integer_attribute(operation, "dimension", -1)]
    return element_count(shape) / max(1, length) * len(operation.operands) * _sorting_time(length)


def _time_of_top_k(operation) -> float:
    *batch_shape, length = reader.tensor_type(operation.operands[0])[0]
    count = max(1, reader.tensor_type(operation.results[0])[0][-1])
    return element_count(batch_shape) * min(_sorting_time(length), _selection_time(length, count))


@lowers("stablehlo.sort", time=_time_of_sort)
def lower_sort(lowering, entry) -> None:
    operation = entry.operation
    axis = reader.integer_attribute(operation, "dimension", -1)
    operands = lowering.fusable(*operation.operands)

    def is_less(lhs: Sequence[Element], rhs: Sequence[Element]) -> Value:
        arguments = [element for pair in zip(lhs, rhs) for element in pair]
        return lowering.scalar_region(entry, 0, arguments)[0]

    lowering.bind_results(entry, sorted_along(lowering, operands, axis, is_less))


@lowers("chlo.top_k", time=_time_of_top_k)
def lower_top_k(lowering, entry) -> None:
    """The k largest elements of the last dimension in descending order, and their positions."""
    operation, builder = entry.operation, lowering.builder
    (operand,) = lowering.fusable(*operation.operands)
    count = reader.tensor_type(operation.results[0])[0][-1]
    index_type = reader.tensor_type(operation.results[1])[1]
    positions = LazyTensor(
        operand.shape,
        index_type,
        [],
        lambda element_builder, indices: index_to_element(element_builder, indices[-1], index_type),
        aligned=True,
        is_cheap=True,
    )

    def is_greater(lhs: Sequence[Element], rhs: Sequence[Element]) -> Value:
        return compare(builder, lhs[0], rhs[0], operand.element_type, "GT", total_order=operand.element_type.is_float)

    lowering.bind_results(entry, sorted_along(lowering, [operand, positions], -1, is_greater, count))


def sorted_along(
    lowering, operands: Sequence[Tensor], axis: int, is_less: Callable, count: int | None = None
) -> list[BufferTensor]:
    """Sort all operands along ``axis``, comparing tuples of their elements; returns the first ``count`` of them."""
    builder: FunctionBuilder = lowering.builder
    shape = operands[0].shape
    axis %= len(shape)
    length = shape[axis]
    count = length if count is None else count
    result_shape = [count if dimension == axis else size for dimension, size in enumerate(shape)]
    results = [lowering.allocate(result_shape, operand.element_type) for operand in operands]
    if element_count(result_shape) == 0:
        return results
    outer_shape = [1 if dimension == axis else size for dimension, size in enumerate(shape)]
    lane_shape = [count if dimension == axis else 1 for dimension in range(len(shape))]
    # Many lanes are distributed as a whole, whereas several threads work on each of a few long ones.
    lane_count = element_count(outer_shape)
    time_per_lane = len(operands) * min(_sorting_time(length), _selection_time(length, count))
    distributes_lanes = lowering.parallel.has_enough_iterations(lane_count, lane_count * time_per_lane)
    parallel_time = 0 if distributes_lanes else time_per_lane
    uses_threads = lowering.parallel.chunk_count(parallel_time) > 1
    part_count = _parts_for_selection(length, count, lowering.parallel.thread_count if uses_threads else 1)

    def sort_lane(position: list) -> None:
        def read(index: Index) -> list[Element]:
            indices = [index if dimension == axis else other for dimension, other in enumerate(position)]
            return [operand.element(builder, indices) for operand in operands]

        steps = [1] * len(shape)
        lanes = [
            BufferTensor(view.storage, [count], view.element_type, view.offset, [view.strides[axis]])
            for view in (slice_view(builder, result, position, lane_shape, steps) for result in results)
        ]
        with _temporary_columns(lowering) as new_columns:
            if part_count > 0:
                columns = Selection(lowering, lanes, is_less, new_columns).select(
                    read, length, part_count, parallel_time
                )
            else:
                is_result = count == length and all(lane.strides[0] == 1 for lane in lanes)
                columns = lanes if is_result else new_columns(lanes, length)
                MergeSort(lowering, length, is_less).sort(read, columns, new_columns(lanes, length), parallel_time)
            if columns is not lanes:
                _copy(builder, columns, lanes, count)

    if distributes_lanes:
        lowering.parallel.loop_nest(outer_shape, sort_lane, time_per_lane, unroll=False)
    else:
        builder.loop_nest(outer_shape, sort_lane, unroll=False)
    return results


@contextmanager
def _temporary_columns(lowering) -> Iterator[NewColumns]:
    """Provides a function that allocates columns with the types of others."""
    storages: list[Storage] = []

    def new_columns(others: Columns, length: int) -> Columns:
        columns = []
        for column in others:
            storages.append(lowering.scratch(length * column.element_type.byte_size))
            columns.append(BufferTensor(storages[-1], [length], column.element_type))
        return columns

    yield new_columns
    for storage in storages:
        storage.unpin()


def _copy(builder: FunctionBuilder, source: Columns, target: Columns, count: int, start: Index = 0) -> None:
    """Copy the first ``count`` elements to the positions of ``target`` from ``start`` on."""

    def copy_element(index: Index) -> None:
        _write(builder, target, _read(builder, source, index), builder.index_add(start, index))

    builder.loop(count, copy_element)


def _read(builder: FunctionBuilder, columns: Columns, index: Index) -> list[Element]:
    return [column.element(builder, [index]) for column in columns]


def _write(builder: FunctionBuilder, columns: Columns, elements: Sequence[Element], index: Index) -> None:
    for column, element in zip(columns, elements):
        column.store(builder, element, [index])


def _merge_count(length: int, run_length: int) -> int:
    """How often sorted runs have to be merged until a single one is left."""
    return (math.ceil(length / run_length) - 1).bit_length()


@dataclass(frozen=True)
class Merge:
    """The state of merging two neighboring runs, from some position on."""

    next_right: Value  # memory with the position of the next element of the right run
    # The next elements of both runs have positions with this sum plus the number of elements that have been merged.
    sum_of_positions: Index
    middle: Index  # end of the left run and beginning of the right one
    last: Index  # position of the last element of both runs


class MergeSort:
    """Stable sorting of tuples, whose elements are stored in several columns."""

    def __init__(self, lowering, length: int, is_less: Callable):
        self.lowering = lowering
        self.builder: FunctionBuilder = lowering.builder
        self.length = length
        self.is_less = is_less
        low, high = SMALLEST_PIECE.value, LARGEST_PIECE.value
        self.longest_piece = min(high, max(low, 1 << (length // (2 * PIECES_AT_ONCE.value)).bit_length() >> 1))

    def sort(self, read: Callable[[Index], list[Element]], result: Columns, spare: Columns, time: float) -> None:
        """Store the elements that ``read(index)`` returns in ascending order.

        ``time`` is the estimated duration if several threads may work on them, and 0 otherwise.
        """
        builder, parallel, length = self.builder, self.lowering.parallel, self.length
        merge_count = _merge_count(length, RUN_LENGTH.value)
        # Every merge moves the elements to the other columns, and the last one should store them in ``result``.
        columns = (result, spare) if merge_count % 2 == 0 else (spare, result)
        blocks = max(parallel.chunk_count(time), math.ceil(length / LARGEST_BLOCK.value))
        merges_per_block = min(merge_count, _merge_count(math.ceil(length / blocks), RUN_LENGTH.value))
        block_length = RUN_LENGTH.value << merges_per_block
        self._sort_run(read, columns[0], length - length % RUN_LENGTH.value, length % RUN_LENGTH.value)

        def sort_block(position: list) -> None:
            start, end = self._part(position[0], block_length)

            def sort_run(run: Index) -> None:
                first = builder.index_add(start, builder.index_multiply(run, RUN_LENGTH.value))
                self._sort_run(read, columns[0], first, RUN_LENGTH.value)

            def merge(source: Columns, target: Columns, width: Index) -> None:
                self._merge_part(source, target, width, start, end)

            builder.loop(
                builder.index_divide(builder.index_subtract(end, start), RUN_LENGTH.value), sort_run, unroll=False
            )
            self._merge_repeatedly(columns, RUN_LENGTH.value, merges_per_block, merge)

        block_count, time_per_merge = math.ceil(length / block_length), time / (1 + merge_count)
        time_per_block = time_per_merge * (1 + merges_per_block) / block_count
        parallel.loop_nest([block_count], sort_block, time_per_block, unroll=False)
        part_length = PIECES_AT_ONCE.value * self.longest_piece
        part_count = math.ceil(length / part_length)

        def merge_blocks(source: Columns, target: Columns, width: Index) -> None:
            def merge_part(position: list) -> None:
                self._merge_part(source, target, width, *self._part(position[0], part_length))

            parallel.loop_nest([part_count], merge_part, time_per_merge / part_count, unroll=False)

        if merges_per_block % 2 == 1:
            columns = columns[::-1]
        self._merge_repeatedly(columns, block_length, merge_count - merges_per_block, merge_blocks)

    def _part(self, number: Index, part_length: int) -> tuple[Index, Index]:
        """The first position of a part and the one after the last."""
        start = self.builder.index_multiply(number, part_length)
        return start, self.builder.index_min(self.builder.index_add(start, part_length), self.length)

    def _sort_run(self, read: Callable, target: Columns, start: Index, count: int) -> None:
        """Sort a few elements by counting how many others come before each of them."""
        builder = self.builder
        elements = [read(builder.index_add(start, offset)) for offset in range(count)]
        ranks: list[Index] = list(range(count))
        for later in range(count):
            for earlier in range(later):
                is_before = builder.cast("zext", self.is_less(elements[later], elements[earlier]), "i64")
                ranks[earlier] = builder.index_add(ranks[earlier], is_before)
                ranks[later] = builder.index_subtract(ranks[later], is_before)
        for rank, element in zip(ranks, elements):
            _write(builder, target, element, builder.index_add(start, rank))

    def _merge_repeatedly(
        self, columns: tuple[Columns, Columns], width: int, count: int, merge: Callable[[Columns, Columns, Index], None]
    ) -> None:
        """Merge runs of ``width`` elements, then the resulting ones of twice this length and so on.

        The elements move from the first columns to the second ones, then back again.
        """
        source, target = columns
        if count % 2 == 1:
            merge(source, target, width)
            source, target, width = target, source, 2 * width

        def merge_twice(step: Index) -> None:
            if isinstance(step, int):
                first_width: Index = width << 2 * step
            else:
                shift = self.builder.index_as_value(self.builder.index_multiply(step, 2))
                first_width = self.builder.binary("shl", Value("i64", str(width)), shift)
            merge(source, target, first_width)
            merge(target, source, self.builder.index_multiply(first_width, 2))

        self.builder.loop(count // 2, merge_twice, unroll=False)

    def _merge_part(self, source: Columns, target: Columns, width: Index, start: Index, end: Index) -> None:
        """Merge pairs of runs with ``width`` elements each, and store the elements ``start`` to ``end`` of the result.

        The part consists of pieces with equal lengths, except for the last one.
        """
        builder = self.builder
        piece_length = builder.index_min(builder.index_multiply(width, 2), self.longest_piece)
        group_length = builder.index_multiply(piece_length, PIECES_AT_ONCE.value)
        group_count = builder.index_divide(builder.index_subtract(end, start), group_length)
        first_single = builder.index_add(start, builder.index_multiply(group_count, group_length))
        single_length = builder.index_subtract(end, first_single)
        rounded_length = builder.index_subtract(builder.index_add(single_length, piece_length), 1)

        def merge_group(group: Index) -> None:
            first = builder.index_add(start, builder.index_multiply(group, group_length))
            offsets = [builder.index_multiply(piece_length, number) for number in range(PIECES_AT_ONCE.value)]
            starts = [builder.index_add(first, offset) for offset in offsets]
            self._merge_pieces(source, target, width, starts, piece_length)

        def merge_single(number: Index) -> None:
            first = builder.index_add(first_single, builder.index_multiply(number, piece_length))
            length = builder.index_min(piece_length, builder.index_subtract(end, first))
            self._merge_pieces(source, target, width, [first], length)

        builder.loop(group_count, merge_group, unroll=False)
        builder.loop(builder.index_divide(rounded_length, piece_length), merge_single, unroll=False)

    def _merge_pieces(
        self, source: Columns, target: Columns, width: Index, starts: Sequence[Index], length: Index
    ) -> None:
        """Compute ``length`` elements from each of several positions on."""
        builder = self.builder
        merges = [self._begin_merge(source, width, start) for start in starts]

        def merge_next(offset: Index) -> None:
            for start, merge in zip(starts, merges):
                right = builder.load("i64", merge.next_right, 8)
                left = builder.index_subtract(builder.index_add(merge.sum_of_positions, offset), right)
                # If the right run has ended already, its last element is read again, which has no effect.
                right_elements = _read(builder, source, builder.index_min(right, merge.last))
                is_left_empty = builder.icmp("sge", left, merge.middle)
                is_less = self.is_less(right_elements, _read(builder, source, left))
                is_right_first = builder.binary("or", is_left_empty, is_less)
                takes_right = builder.binary("and", builder.icmp("sle", right, merge.last), is_right_first)
                chosen = _read(builder, source, builder.index_select(takes_right, right, left))
                _write(builder, target, chosen, builder.index_add(start, offset))
                step = builder.cast("zext", takes_right, "i64")
                builder.store(builder.index_as_value(builder.index_add(right, step)), merge.next_right, 8)

        builder.loop(length, merge_next, unroll=False)

    def _begin_merge(self, source: Columns, width: Index, start: Index) -> Merge:
        """Find out which elements of a pair of runs come before the position ``start`` of the result."""
        builder = self.builder
        double_width = builder.index_multiply(width, 2)
        first = builder.index_multiply(builder.index_divide(start, double_width), double_width)
        middle = builder.index_min(builder.index_add(first, width), self.length)
        end = builder.index_min(builder.index_add(first, double_width), self.length)
        count = builder.index_subtract(start, first)
        # The number of those that belong to the left run is between ``low`` and ``high``.
        low, high = (
            self.lowering.scalar_slot(INT64, builder.index_as_value(limit))
            for limit in (
                builder.index_max(0, builder.index_subtract(count, builder.index_subtract(end, middle))),
                builder.index_min(count, builder.index_subtract(middle, first)),
            )
        )

        def is_uncertain() -> Value:
            return builder.icmp("slt", builder.load("i64", low, 8), builder.load("i64", high, 8))

        def halve() -> None:
            smallest, largest = (builder.load("i64", limit, 8) for limit in (low, high))
            candidate = builder.index_divide(builder.index_add(smallest, largest), 2)
            left = _read(builder, source, builder.index_add(first, candidate))
            last_right = builder.index_subtract(builder.index_add(middle, count), builder.index_add(candidate, 1))
            is_enough = self.is_less(_read(builder, source, last_right), left)
            next_low = builder.index_select(is_enough, smallest, builder.index_add(candidate, 1))
            next_high = builder.index_select(is_enough, candidate, largest)
            builder.store(builder.index_as_value(next_low), low, 8)
            builder.store(builder.index_as_value(next_high), high, 8)

        builder.while_loop(is_uncertain, halve)
        right = builder.index_subtract(builder.index_add(middle, count), builder.load("i64", low, 8))
        next_right = self.lowering.scalar_slot(INT64, builder.index_as_value(right))
        sum_of_positions = builder.index_add(builder.index_add(first, middle), count)
        return Merge(next_right, sum_of_positions, middle, builder.index_subtract(end, 1))


class Selection:
    """Finds the elements that would be the first ones after sorting."""

    def __init__(self, lowering, result: Columns, is_less: Callable, new_columns: NewColumns):
        """``result`` only determines the types and the number of the elements."""
        self.lowering = lowering
        self.builder: FunctionBuilder = lowering.builder
        self.types, self.count = result, result[0].shape[0]
        self.is_less, self.new_columns = is_less, new_columns
        self.candidate_count = _candidate_count(self.count)

    def select(
        self, read: Callable[[Index], list[Element]], length: int, part_count: int, parallel_time: float
    ) -> Columns:
        """Columns that begin with the wanted elements of those that ``read(index)`` returns.

        If there are several parts, different threads work on them for ``parallel_time`` altogether.
        """
        builder, count = self.builder, self.count
        if part_count == 1:
            return self._scan(read, 0, length)
        part_length, total = length // part_count, part_count * count
        selected = self.new_columns(self.types, total)

        def scan_part(part: Index) -> None:
            start = builder.index_multiply(part, part_length)
            is_last = builder.icmp("eq", part, part_count - 1)
            end = builder.index_select(is_last, length, builder.index_add(start, part_length))
            with _temporary_columns(self.lowering) as new_columns:
                columns = Selection(self.lowering, self.types, self.is_less, new_columns)._scan(read, start, end)
                _copy(builder, columns, selected, count, builder.index_multiply(part, count))

        self.lowering.parallel.for_chunks(part_count, scan_part, parallel_time)
        spare = self.new_columns(self.types, total)
        sorter = MergeSort(self.lowering, total, self.is_less)
        sorter.sort(lambda index: _read(builder, selected, index), selected, spare, _sorting_time(total))
        return selected

    def _scan(self, read: Callable[[Index], list[Element]], start: Index, end: Index) -> Columns:
        """Select elements of a range, which must not be shorter than the array for the candidates.

        This array always begins with the first ``count`` elements so far, in order.  Every other element that comes
        before the last one of these is appended until the array is full and has to be sorted again.
        """
        builder, capacity = self.builder, self.candidate_count
        candidates, spare = (self.new_columns(self.types, capacity) for _ in range(2))
        sorter = MergeSort(self.lowering, capacity, self.is_less)
        builder.loop(capacity, lambda index: _write(builder, candidates, read(builder.index_add(start, index)), index))
        first_unread = builder.index_add(start, capacity)
        used = self.lowering.scalar_slot(INT64, Value("i64", str(capacity)))
        block_count = builder.index_divide(
            builder.index_add(builder.index_subtract(end, first_unread), SKIPPED_ELEMENTS.value - 1),
            SKIPPED_ELEMENTS.value,
        )

        def sort_candidates() -> None:
            filled, last = builder.load("i64", used, 8), _read(builder, candidates, self.count - 1)
            # Copies of ``last`` replace unused elements.  They come after the original, so they are never selected.
            builder.loop(
                builder.index_subtract(capacity, filled),
                lambda index: _write(builder, candidates, last, builder.index_add(filled, index)),
            )
            sorter.sort(lambda index: _read(builder, candidates, index), candidates, spare, 0)
            builder.store(Value("i64", str(self.count)), used, 8)

        def scan_block(block: Index) -> None:
            first = builder.index_add(first_unread, builder.index_multiply(block, SKIPPED_ELEMENTS.value))
            block_size = builder.index_min(builder.index_subtract(end, first), SKIPPED_ELEMENTS.value)
            last = _read(builder, candidates, self.count - 1)
            is_any_needed = self.lowering.scalar_slot(BOOL, Value("i1", "0"))

            def compare_with_last(index: Index) -> None:
                is_needed = self.is_less(read(builder.index_add(first, index)), last)
                is_needed = builder.binary("or", load_element(builder, BOOL, is_any_needed), is_needed)
                store_element(builder, BOOL, is_needed, is_any_needed)

            def add_candidate(index: Index) -> None:
                position, elements = builder.load("i64", used, 8), read(builder.index_add(first, index))
                _write(builder, candidates, elements, position)
                step = builder.cast("zext", self.is_less(elements, last), "i64")
                builder.store(builder.index_as_value(builder.index_add(position, step)), used, 8)

            builder.loop(block_size, compare_with_last)
            is_needed = load_element(builder, BOOL, is_any_needed)
            builder.when(is_needed, lambda: builder.loop(block_size, add_candidate))

        def sort_or_scan(block: Index) -> None:
            is_end = builder.icmp("eq", block, block_count)
            is_full = builder.icmp("sgt", builder.load("i64", used, 8), capacity - SKIPPED_ELEMENTS.value)
            builder.when(builder.binary("or", is_end, is_full), sort_candidates)
            builder.when(builder.icmp("ne", block, block_count), lambda: scan_block(block))

        builder.loop(builder.index_add(block_count, 1), sort_or_scan, unroll=False)
        return candidates
