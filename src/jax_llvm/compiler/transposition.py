"""Copies arrays to memory where the elements are in another order.

A simple loop would use a single element of each cache line of the source, and
go on with the next line.  When it needs the same line again, others may have
taken its place.  This happens soon if the distance between the elements is a
large power of two, because all of these lines compete for the same few places.
Therefore small blocks are copied, whose rows and columns are exchanged in SIMD
registers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

from ..constants import constant, size_constant
from .ir_builder import FunctionBuilder, Index, Value
from .tensors import (
    BufferTensor,
    RearrangedTensor,
    Tensor,
    aligned_graph,
    element_count,
    range_view,
    resolved,
    row_major_strides,
    slice_view,
    transpose_view,
)

REGISTER_BYTES = size_constant(
    "transposition.register_bytes",
    32,
    (16, 64),
    "of the registers that contain the rows of a block",
    maximum=64,
    is_power_of_two=True,
)
SMALLEST_REGISTER_BYTES = 8
MAXIMUM_LANES = constant(
    "transposition.maximum_lanes", 16, (4, 32), "rows and columns of a block", maximum=32, is_power_of_two=True
)
LARGEST_LANE_BYTES = 8  # larger elements occupy several lanes
SMALLEST_COPY = constant(
    "transposition.smallest_copy", 64, (1, 10_000), "elements from which on an array is transposed in blocks"
)
STRIP_BYTES = size_constant(
    "transposition.strip_bytes",
    8 << 10,
    (256, 1 << 20),
    "of the rows that are copied together, a small part of the fastest cache",
)
LINE_BYTES = size_constant(
    "transposition.line_bytes", 128, (64, 512), "that are loaded together, a pair of cache lines", minimum=64
)


def transposed(builder: FunctionBuilder, registers: Sequence[Value], lanes_per_element: int = 1) -> list[Value]:
    """Register ``i`` of the result contains element ``i`` of each register; there are as many of them as elements."""
    rows, count = list(registers), len(registers)
    distance = count // 2
    while distance:  # exchange blocks of this size above and below the diagonal
        for first in (number for number in range(count) if number & distance == 0):
            pair = rows[first], rows[first + distance]
            for number, offset in ((first, 0), (first + distance, distance)):
                elements = [(e - distance + count if e & distance else e) + offset for e in range(count)]
                lanes = [e * lanes_per_element + lane for e in elements for lane in range(lanes_per_element)]
                rows[number] = builder.shuffle(*pair, lanes)
        distance //= 2
    return rows


class Dimension(NamedTuple):
    size: int
    strides: tuple[int, int]  # of the source and the destination
    number: int  # among the dimensions of the arrays, for combined ones that of the fastest


@dataclass(frozen=True)
class Blocks:
    """How to divide an array into blocks with ``lanes`` rows and columns."""

    dimensions: list[Dimension]  # beginning with the slowest one of the destination; some may have been combined
    rows: int  # position of the dimension whose elements are neighbors in the source
    columns: int  # position of the dimension whose elements are neighbors in the destination
    unit: int  # number of elements that are neighbors in both arrays, which are moved together
    lanes: int

    @classmethod
    def find(
        cls, shape: Sequence[int], source_strides: Sequence[int], destination_strides: Sequence[int], byte_size: int
    ) -> Blocks | None:
        """None if the elements have the same neighbors in both arrays, or the dimensions are too short."""
        strides = zip(source_strides, destination_strides)
        dimensions = _simplified([*map(Dimension, shape, strides, range(len(shape)))])
        if not dimensions:
            return None
        unit = dimensions[-1].size if dimensions[-1].strides == (1, 1) else 1
        columns = len(dimensions) - (1 if unit == 1 else 2)
        rows = next((position for position, d in enumerate(dimensions[:columns]) if d.strides[0] == unit), None)
        source_step, destination_step = dimensions[columns].strides
        if rows is None or destination_step != unit or source_step == 0:  # all elements of a row may be equal
            return None
        lanes = _lanes(dimensions[rows].size, dimensions[columns].size, unit * byte_size)
        return cls(dimensions, rows, columns, unit, lanes) if lanes else None


def _simplified(dimensions: Sequence[Dimension]) -> list[Dimension]:
    result: list[Dimension] = []
    for inner in sorted(dimensions, key=lambda dimension: dimension.strides[1], reverse=True):
        if inner.size == 1:
            continue
        if result and result[-1].strides == tuple(inner.size * stride for stride in inner.strides):
            result[-1] = inner._replace(size=result[-1].size * inner.size)
        else:
            result.append(inner)
    return result


def _lanes(row_count: int, column_count: int, unit_bytes: int) -> int:
    """Rows and columns of a block, whose units consist of this many bytes; 0 if registers are of no use."""
    if unit_bytes not in (1, 2, 4, 8, 16):
        return 0
    lanes = min(MAXIMUM_LANES.value, REGISTER_BYTES.value // unit_bytes)
    while lanes > min(row_count, column_count):
        lanes //= 2
    return lanes if lanes * unit_bytes >= SMALLEST_REGISTER_BYTES and (lanes >= 4 or unit_bytes == 16) else 0


def should_be_copied(tensor: RearrangedTensor) -> bool:
    """Whether a loop over all elements is faster if they are copied before."""
    if tensor.size < SMALLEST_COPY.value or _blocks_in_usual_order(tensor) is None:
        return False
    # The operand may be computed from arrays whose elements are in the right order already.
    arrays = [array for array in aligned_graph(tensor.operands) if isinstance(array, BufferTensor)]
    return any(_blocks_in_usual_order(transpose_view(array, tensor.permutation)) for array in arrays)


def is_rearranged(tensor: BufferTensor) -> bool:
    """Whether the elements of an array have an unusual order, so that a loop over all of them would be slow."""
    return tensor.size >= SMALLEST_COPY.value and _blocks_in_usual_order(tensor) is not None


def _blocks_in_usual_order(tensor: RearrangedTensor | BufferTensor) -> Blocks | None:
    strides = row_major_strides(tensor.shape)
    return Blocks.find(tensor.shape, tensor.strides, strides, tensor.element_type.byte_size)


def in_order_of_destination(source: Tensor, destination: BufferTensor) -> tuple[Tensor, BufferTensor]:
    """Exchange dimensions of both arrays if all operands of the source are stored in the same order as its result."""
    if not is_rearranged(destination):
        return source, destination
    order = sorted(range(destination.rank), key=lambda dimension: -destination.strides[dimension])
    permuted = resolved(transpose_view(source, order))
    if isinstance(permuted, BufferTensor):
        is_better = not is_rearranged(permuted)
    else:
        is_better = not (isinstance(permuted, RearrangedTensor) and should_be_copied(permuted))
    return (permuted, transpose_view(destination, order)) if is_better else (source, destination)


def copy_in_blocks(lowering, source: BufferTensor, destination: BufferTensor) -> bool:
    """Copy an array whose elements have other neighbors in the destination, or return False without doing anything."""
    builder, byte_size = lowering.builder, source.element_type.byte_size
    blocks = Blocks.find(source.shape, source.strides, destination.strides, byte_size)
    if blocks is None:
        return False
    dimensions, rows, columns, unit, lanes = blocks.dimensions, blocks.rows, blocks.columns, blocks.unit, blocks.lanes
    shape = [dimension.size for dimension in dimensions]
    source, destination = (
        BufferTensor(tensor.storage, shape, tensor.element_type, tensor.offset, [d.strides[number] for d in dimensions])
        for number, tensor in enumerate((source, destination))
    )
    row_count, column_count = shape[rows], shape[columns]
    # A row of the source that belongs to a block should fill a cache line, so that no line is needed twice.
    block_rows = 2 * lanes if row_count >= 2 * lanes else lanes
    block_counts = [*shape[: columns + 1], *([1] if unit > 1 else [])]
    block_counts[rows], block_counts[columns] = row_count // block_rows, column_count // lanes
    lane_bytes = min(unit * byte_size, LARGEST_LANE_BYTES)
    lanes_per_unit = unit * byte_size // lane_bytes
    register = f"<{lanes * lanes_per_unit} x i{8 * lane_bytes}>"
    alignment = source.element_type.component_bytes

    def copy_block(block: list[Index], first_column: Index) -> None:
        first_row = builder.index_multiply(block[rows], block_rows)

        def address(tensor: BufferTensor, row: int, column: int) -> Value:
            position = list(block)
            position[rows] = builder.index_add(first_row, row)
            position[columns] = builder.index_add(first_column, column)
            return tensor.address(builder, position)

        for row in range(0, block_rows, lanes):
            registers = [builder.load(register, address(source, row, column), alignment) for column in range(lanes)]
            for number, value in enumerate(transposed(builder, registers, lanes_per_unit)):
                builder.store(value, address(destination, row + number, 0), alignment)

    def copy_columns(block: list[Index]) -> None:
        copy_block(block, builder.index_multiply(block[columns], lanes))
        if column_count % lanes:
            # Another block contains the rest.  It overlaps with the last one, so the same thread has to copy it.
            is_last = builder.icmp("eq", block[columns], block_counts[columns] - 1)
            builder.when(is_last, lambda: copy_block(block, column_count - lanes))

    time = (source.time_per_element + destination.time_per_element) * block_rows * lanes * unit
    lowering.parallel.loop_nest(block_counts, copy_columns, time, unroll=False)
    copied, rest = block_counts[rows] * block_rows, row_count % block_rows
    if rest:
        lowering.evaluate([tuple(range_view(builder, array, rows, copied, rest) for array in (source, destination))])
    return True


def loop_over_strips(
    lowering,
    shape: Sequence[int],
    body: Callable[[list, Sequence[BufferTensor]], None],
    operands: Sequence[tuple[RearrangedTensor, BufferTensor]],
    destinations: Sequence[BufferTensor],
    time: float,
    boundaries: Mapping[int, Sequence[int]],
) -> None:
    """Run ``body(indices, destinations)`` for all elements of an array, one group of neighboring rows after the other.

    Before each group, the same rows of all ``operands`` are copied, which are
    pairs of deferred arrays and views of the memory where their elements are.
    Rows of destinations with another order are computed in temporary memory.
    """
    rearranged = [destination for destination in destinations if is_rearranged(destination)]
    dimension, row_count = _strips(shape, [*(view for _, view in operands), *rearranged])
    outer_shape, row_shape = shape[:dimension], shape[dimension + 1 :]
    strip_count, rest = divmod(shape[dimension], row_count)
    builder, parallel = lowering.builder, lowering.parallel

    def compute(outer: Sequence[Index], first_row: Index, count: int) -> None:
        starts, sizes = [*outer, first_row, *[0] * len(row_shape)], [*[1] * dimension, count, *row_shape]
        with (
            _copied(lowering, operands, starts, sizes),
            _in_usual_order(lowering, destinations, starts, sizes) as targets,
        ):
            builder.loop_nest(sizes, lambda indices: body(indices, targets), starts, boundaries)

    def compute_strip(numbers: list[Index]) -> None:
        compute(numbers[:-1], builder.index_multiply(numbers[-1], row_count), row_count)

    row_time = time * element_count(row_shape)
    parallel.loop_nest([*outer_shape, strip_count], compute_strip, row_time * row_count, unroll=False)
    if rest:
        last_rows = partial(compute, first_row=strip_count * row_count, count=rest)
        parallel.loop_nest(outer_shape, last_rows, row_time * rest, unroll=False)


def _strips(shape: Sequence[int], rearranged: Sequence[BufferTensor]) -> tuple[int, int]:
    """The dimension along which to divide an array, and the number of rows in each part."""
    blocks = [(found, array) for array in rearranged if (found := _blocks_in_usual_order(array))]
    # Rows that are neighbors in memory should be copied together, at least as many as belong to a line.
    last_dimension = min(found.dimensions[found.rows].number for found, _ in blocks)
    line_rows = max(LINE_BYTES.value // (found.unit * array.element_type.byte_size) for found, array in blocks)
    element_bytes = sum(array.element_type.byte_size for array in rearranged)
    for dimension in range(last_dimension + 1):
        fewest_rows = min(line_rows, shape[dimension]) if dimension == last_dimension else 1
        row_bytes = element_bytes * element_count(shape[dimension + 1 :])
        if fewest_rows * row_bytes <= STRIP_BYTES.value:
            break
    row_count = max(fewest_rows, STRIP_BYTES.value // row_bytes)
    if shape[dimension] < 2 * row_count:
        return dimension, shape[dimension]
    # If possible, no shorter strip remains at the end.
    counts = range(row_count, 2 * row_count)
    return dimension, next((count for count in counts if shape[dimension] % count == 0), row_count)


@contextmanager
def _copied(
    lowering, operands: Sequence[tuple[RearrangedTensor, BufferTensor]], starts: Sequence[Index], sizes: Sequence[int]
) -> Iterator[None]:
    """Let some arrays read their elements from copies, which only contain a part of them."""
    builder, copies = lowering.builder, {}
    for tensor, view in operands:
        key = id(view.storage), view.offset, view.strides
        if key not in copies:
            copies[key] = lowering.copy(slice_view(builder, view, starts, sizes, [1] * view.rank))
            copies[key].retain()
        tensor.buffer = _with_original_indices(builder, copies[key], starts, tensor.shape)
    yield
    for tensor, _ in operands:
        tensor.buffer = None
    for copy in copies.values():
        copy.release()


@contextmanager
def _in_usual_order(
    lowering, destinations: Sequence[BufferTensor], starts: Sequence[Index], sizes: Sequence[int]
) -> Iterator[list[BufferTensor]]:
    """Replace destinations with another order by temporary memory for a part of their elements."""
    builder, targets, parts = lowering.builder, list(destinations), []
    for position, destination in enumerate(destinations):
        if is_rearranged(destination):
            part = lowering.allocate(sizes, destination.element_type)
            part.retain()
            parts.append((part, slice_view(builder, destination, starts, sizes, [1] * destination.rank)))
            targets[position] = _with_original_indices(builder, part, starts, destination.shape)
    yield targets
    for part, destination in parts:
        lowering.evaluate([(part, destination)])
        part.release()


def _with_original_indices(
    builder: FunctionBuilder, part: BufferTensor, starts: Sequence[Index], shape: Sequence[int]
) -> BufferTensor:
    """An array of which only a part, beginning at some indices, exists in memory."""
    distances = [builder.index_multiply(start, -1) for start in starts]
    offset = builder.linear_index(distances, part.strides, part.offset)
    return BufferTensor(part.storage, shape, part.element_type, offset, part.strides)
