"""Sums of products with explicit SIMD instructions, for example the elements of a product of matrices.

LLVM vectorizes the innermost of several loops, so it would compute one row of
the result after the other.  This does not keep a processor busy: it can begin
two additions in every cycle, but the next one for the same sum has to wait
until the previous one is complete.  Therefore blocks with several rows are
computed at the same time here, and their sums stay in registers until then.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ...constants import cached_for_values, constant, size_constant
from ...element_types import ElementType
from ...processor import vector_register_bytes, vector_register_count
from ..ir_builder import FunctionBuilder, Index, Value
from ..parallel import CACHE_LINE_BYTES
from ..tensors import BufferTensor, slice_view

# Properties of common processors, which are used to find the best size of the blocks
INSTRUCTIONS_PER_CYCLE = constant(
    "matrix_kernel.instructions_per_cycle",
    2,
    (1, 8),
    "additions with multiplication, and also loads, that begin in a cycle",
)
CYCLES_PER_ADDITION = constant(
    "matrix_kernel.cycles_per_addition",
    4,
    (1, 16),
    "cycles until the result of an addition with multiplication is available",
)
REPETITION_COST = constant(
    "matrix_kernel.repetition_cost",
    0.4,
    (0, 4),
    "instructions for loading a number into all lanes, in addition to the usual one",
)
CYCLES_PER_SURPLUS_SUM = constant(
    "matrix_kernel.cycles_per_surplus_sum", 2.0, (0, 16), "cycles for each sum that exceeds what keeps a processor busy"
)
CYCLES_PER_NANOSECOND = constant(
    "matrix_kernel.cycles_per_nanosecond", 4.0, (0.5, 10), "cycles per ns, the clock rate in GHz"
)
LARGEST_ROW_COUNT = constant("matrix_kernel.largest_row_count", 12, (1, 32), "rows of a block of the result")
LARGEST_REGISTER_COUNT = constant(
    "matrix_kernel.largest_register_count", 4, (1, 16), "registers for each row of a block"
)

# Common sizes of the first two caches.  Addresses compete for the same few places in them if their distance is a
# multiple of the size divided by the number of these places.
FIRST_CACHE_BYTES = size_constant(
    "matrix_kernel.first_cache_bytes", 32 << 10, (8 << 10, 1 << 20), "of the L1 cache of a processor core"
)
SECOND_CACHE_BYTES = size_constant(
    "matrix_kernel.second_cache_bytes", 512 << 10, (64 << 10, 64 << 20), "of the L2 cache of a processor core"
)
CACHE_PLACES = constant(
    "matrix_kernel.cache_places",
    8,
    (1, 64),
    "places in a cache for addresses that compete with each other (its associativity)",
)
ONE_THREAD_CACHE_SHARE = constant(
    "matrix_kernel.one_thread_cache_share", 0.5, (0, 1), "of the L2 cache that a factor may use if there is one thread"
)
FEW_BLOCKS = constant(
    "matrix_kernel.few_blocks",
    3,
    (1, 100),
    "times that a factor may be read from slower memory before it is rearranged",
)

# Whether each of two factors depends on the row and on the column of the result
Dependences = tuple[tuple[bool, bool], tuple[bool, bool]]
MATRIX_PRODUCT: Dependences = (True, False), (False, True)


def busy_sum_count() -> int:
    """How many sums keep a processor busy."""
    return INSTRUCTIONS_PER_CYCLE.value * CYCLES_PER_ADDITION.value


@dataclass(frozen=True)
class BlockSize:
    """How many elements of the result are computed at the same time."""

    rows: int
    registers_per_row: int
    lanes: int  # number of columns in a register

    @property
    def columns(self) -> int:
        return self.registers_per_row * self.lanes

    @property
    def sum_count(self) -> int:
        return self.rows * self.registers_per_row

    def load_count(self, depends_on_row: bool, depends_on_column: bool) -> int:
        """How many registers with elements of a factor are needed for each step of the sums."""
        return (self.rows if depends_on_row else 1) * (self.registers_per_row if depends_on_column else 1)

    def register_count(self, dependences: Dependences) -> int:
        """Registers for the sums, and for elements of the factors, unless they can be used directly from memory.

        This is possible if they are not needed again in the same step, and do not have to be repeated in all lanes.
        """
        count = self.sum_count
        for depends_on_row, depends_on_column in dependences:
            if not depends_on_column:
                count += 1
            elif self.load_count(depends_on_row, depends_on_column) < self.sum_count:
                count += self.registers_per_row
        return count

    def time(self, rows: int, columns: int, step_count: int, dependences: Dependences) -> float:
        """Estimated duration of the computation of ``rows * columns`` sums in nanoseconds."""
        load_cost = sum(
            self.load_count(depends_on_row, depends_on_column) * (1 if depends_on_column else 1 + REPETITION_COST.value)
            for depends_on_row, depends_on_column in dependences
        )
        instructions = max(self.sum_count, load_cost)
        cycles_per_step = max(instructions / INSTRUCTIONS_PER_CYCLE.value, CYCLES_PER_ADDITION.value)
        completion = self.sum_count + CYCLES_PER_SURPLUS_SUM.value * max(0, self.sum_count - busy_sum_count())
        block_count = math.ceil(rows / self.rows) * math.ceil(columns / self.columns)
        return block_count * (step_count * cycles_per_step + completion) / CYCLES_PER_NANOSECOND.value


@dataclass(frozen=True)
class Blocks:
    """Blocks of rows or columns; the last one overlaps the previous one if the size is not a multiple of the length."""

    size: int
    length: int

    @property
    def count(self) -> int:
        return math.ceil(self.size / self.length)

    @property
    def can_overlap(self) -> bool:
        return self.size % self.length != 0

    @property
    def separable_count(self) -> int:
        """Number of blocks that different threads can compute.  One that overlaps belongs to the last of them."""
        return self.size // self.length

    def including_overlapping_one(self, builder: FunctionBuilder, first: Index, count: Index) -> Index:
        """The number of blocks that a thread has to compute instead of ``count`` separable ones."""
        if not self.can_overlap:
            return count
        end = builder.index_add(first, count)
        if isinstance(end, int):
            return builder.index_add(count, int(end == self.separable_count))
        is_last = builder.icmp("eq", end, self.separable_count)
        return builder.index_select(is_last, builder.index_add(count, 1), count)

    def start(self, builder: FunctionBuilder, block: Index) -> Index:
        start = builder.index_multiply(block, self.length)
        return builder.index_min(start, self.size - self.length) if self.can_overlap else start

    def overlap(self, builder: FunctionBuilder, block: Index) -> Index:
        """How many elements at the beginning of a block belong to the previous one as well."""
        return builder.index_subtract(builder.index_multiply(block, self.length), self.start(builder, block))


@cached_for_values
def best_block_size(
    rows: int,
    columns: int,
    step_count: int,
    lanes: int,
    dependences: Dependences = MATRIX_PRODUCT,
    largest_row_count: int | None = None,
) -> BlockSize:
    """The fastest way to divide a result into blocks; ``lanes`` is the largest possible number of them."""
    columns = max(1, columns)
    largest_row_count = LARGEST_ROW_COUNT.value if largest_row_count is None else largest_row_count
    while lanes > columns:
        lanes //= 2
    enough_registers = max(LARGEST_REGISTER_COUNT.value, busy_sum_count() // max(1, rows))
    sizes = [
        BlockSize(block_rows, registers, lanes)
        for registers in range(1, min(columns // lanes, enough_registers) + 1)
        for block_rows in range(1, min(rows, largest_row_count) + 1)
    ]
    possible = [size for size in sizes if size.register_count(dependences) <= vector_register_count()]
    return min(possible, key=lambda size: size.time(rows, columns, step_count, dependences))


def product_time(
    rows: int, columns: int, step_count: int, lanes: int, dependences: Dependences = MATRIX_PRODUCT
) -> float:
    """Estimated duration in nanoseconds."""
    return best_block_size(rows, columns, step_count, lanes, dependences).time(rows, columns, step_count, dependences)


def lane_count(element_bytes: int) -> int:
    """The number of elements in a register."""
    return vector_register_bytes() // element_bytes


def _usable_places(cache_bytes: int, distance: int) -> int:
    """How many cache lines at the same distance (in bytes) from each other can be in a cache at the same time."""
    return cache_bytes // math.gcd(distance, cache_bytes // CACHE_PLACES.value)


def exceeds_cache(
    rows: int, columns: int, step_count: int, element_bytes: int, distances: Sequence[int], has_one_thread: bool
) -> bool:
    """Whether the kernel would have to load the same elements from slower memory again and again.

    Libraries avoid this by rearranging both factors.  ``distances`` are the numbers of elements between those for
    successive steps in both factors.
    """
    size = best_block_size(rows, columns, step_count, lane_count(element_bytes))
    row_blocks, column_blocks = math.ceil(rows / size.rows), math.ceil(columns / size.columns)
    # Several threads need only parts of the factors.
    cache_share = ONE_THREAD_CACHE_SHARE.value if has_one_thread else 1
    for distance, use_count in zip(distances, (column_blocks, row_blocks)):
        place_count = cache_share * _usable_places(SECOND_CACHE_BYTES.value, distance * element_bytes)
        if use_count > 1 and step_count > place_count:
            return True
    if has_one_thread and distances[0] * element_bytes >= CACHE_LINE_BYTES:
        # A block needs only parts of the loaded cache lines, at least one of each factor for every step.  Several
        # threads are limited by the main memory instead, so that rearranging the factors does not help them.
        loaded_bytes = 2 * step_count * CACHE_LINE_BYTES
        if loaded_bytes > FIRST_CACHE_BYTES.value and min(row_blocks, column_blocks) > FEW_BLOCKS.value:
            return True
    smaller_factor_bytes = min(rows, columns) * step_count * element_bytes
    return (
        smaller_factor_bytes > cache_share * SECOND_CACHE_BYTES.value
        and max(row_blocks, column_blocks) > FEW_BLOCKS.value
    )


def multiply(lowering, lhs: BufferTensor, rhs: BufferTensor, result: BufferTensor) -> None:
    """``result = lhs @ rhs`` for real matrices; the rows of ``rhs`` and ``result`` have to be contiguous."""
    builder: FunctionBuilder = lowering.builder
    (rows, inner), (_, columns) = lhs.shape, rhs.shape
    element_bytes = result.element_type.byte_size
    largest_row_count = min(
        LARGEST_ROW_COUNT.value, _usable_places(FIRST_CACHE_BYTES.value, lhs.strides[0] * element_bytes)
    )
    size = best_block_size(rows, columns, inner, lane_count(element_bytes), MATRIX_PRODUCT, largest_row_count)
    blocks = Blocks(rows, size.rows), Blocks(columns, size.columns)
    # Both factors as arrays with the dimensions row, column and inner index
    index_space = rows, columns, inner
    factors = [
        BufferTensor(factor.storage, index_space, factor.element_type, factor.offset, strides, writable=False)
        for factor, strides in (
            (lhs, (lhs.strides[0], 0, lhs.strides[1])),
            (rhs, (0, rhs.strides[1], rhs.strides[0])),
        )
    ]

    def compute(block: Sequence[Index]) -> None:
        start = [blocks[dimension].start(builder, block[dimension]) for dimension in range(2)]
        shape = [size.rows, size.columns]
        parts = [slice_view(builder, factor, [*start, 0], [*shape, inner], [1, 1, 1]) for factor in factors]
        sums = sums_of_products(builder, size, parts, lambda add: builder.loop(inner, lambda index: add([index])))
        store_registers(builder, sums, slice_view(builder, result, start, shape, [1, 1]))

    # The inner loop reads one of the factors again and again.  The smaller one is more likely to stay in the cache.
    order = (0, 1) if rows >= columns else (1, 0)

    def compute_range(starts: list, counts: list) -> None:
        counts = [
            blocks[dimension].including_overlapping_one(builder, first, count)
            for dimension, first, count in zip(order, starts, counts)
        ]

        def compute_inner_loop(outer: Index) -> None:
            def compute_block(inner: Index) -> None:
                position = [builder.index_add(first, index) for first, index in zip(starts, (outer, inner))]
                compute([position[order[0]], position[order[1]]])

            builder.loop(counts[1], compute_block, unroll=False)

        with builder.without_unrolling():  # LLVM would keep elements for the next block, and run out of registers.
            builder.loop(counts[0], compute_inner_loop, unroll=False)

    time = size.time(rows, columns, inner, MATRIX_PRODUCT)
    lowering.parallel.for_ranges([blocks[dimension].separable_count for dimension in order], compute_range, time)


def sums_of_products(
    builder: FunctionBuilder,
    size: BlockSize,
    factors: Sequence[BufferTensor],
    for_all_steps: Callable[[Callable[..., None]], None],
    added_lanes: int = 1,
) -> dict[tuple[int, int], Value]:
    """Compute the elements of a block: registers by the number of their row and first column.

    The first dimensions of both factors are the rows and columns of the block, and the others those of the steps.
    ``for_all_steps(add)`` generates the loops, which call ``add(step)``.  Usually, the elements in a register belong to
    neighboring columns.  If there are ``added_lanes`` instead, they belong to neighboring steps along the last
    dimension.
    ``add(step, first_lane)`` ignores those before ``first_lane``.
    """
    element_type, lanes = factors[0].element_type, size.lanes * added_lanes
    lane_dimension = 1 if added_lanes == 1 else -1
    register_type = f"<{lanes} x {element_type.llvm}>" if lanes > 1 else element_type.llvm
    register_bytes, zero = lanes * element_type.byte_size, Value(register_type, "zeroinitializer")
    multiplication, addition = ("fmul", "fadd") if element_type.is_float else ("mul", "add")
    places = [(row, column) for row in range(size.rows) for column in range(0, size.columns, size.lanes)]
    sums = {place: builder.variable(register_bytes) for place in places}

    def load(factor: BufferTensor, indices: list, first_lane: int) -> Value:
        address = factor.address(builder, indices)
        if lanes == 1 or factor.strides[lane_dimension] == 0:
            return builder.repeat(builder.load(element_type.llvm, address, element_type.byte_size), lanes)
        assert factor.strides[lane_dimension] == 1
        register = builder.load(register_type, address, element_type.byte_size)
        if first_lane == 0:
            return register
        kept = ", ".join(f"i1 {str(lane >= first_lane).lower()}" for lane in range(lanes))
        return builder.select(Value(f"<{lanes} x i1>", f"<{kept}>"), register, zero)

    def add_products(step: list, first_lane: int = 0) -> None:
        registers: dict[tuple[int, int, int], Value] = {}

        def register_of(number: int, row: int, column: int) -> Value:
            factor = factors[number]
            key = number, row if factor.strides[0] else 0, column if factor.strides[1] else 0
            if key not in registers:
                registers[key] = load(factor, [*key[1:], *step], first_lane)
            return registers[key]

        for place, total in sums.items():
            product = builder.binary(multiplication, register_of(0, *place), register_of(1, *place))
            previous = builder.load(register_type, total, register_bytes)
            builder.store(builder.binary(addition, previous, product), total, register_bytes)

    for total in sums.values():
        builder.store(zero, total, register_bytes)
    with builder.without_unrolling():  # LLVM would load elements for the next step early, and run out of registers.
        for_all_steps(add_products)
    totals = {place: builder.load(register_type, total, register_bytes) for place, total in sums.items()}
    if added_lanes == 1:
        return totals
    return {place: _sum_of_lanes(builder, total, element_type, lanes) for place, total in totals.items()}


def _sum_of_lanes(builder: FunctionBuilder, register: Value, element_type: ElementType, lanes: int) -> Value:
    suffix = f"v{lanes}{'f' if element_type.is_float else 'i'}{element_type.bit_width}"
    if element_type.is_float:
        arguments = [Value(element_type.llvm, "zeroinitializer"), register]
        return builder.call(element_type.llvm, f"llvm.vector.reduce.fadd.{suffix}", arguments, flags="reassoc")
    return builder.call(element_type.llvm, f"llvm.vector.reduce.add.{suffix}", [register])


def store_registers(builder: FunctionBuilder, registers: dict[tuple[int, int], Value], result: BufferTensor) -> None:
    """Write a block to memory, in which the columns of a register have to be neighbors."""
    for place, register in registers.items():
        builder.store(register, result.address(builder, list(place)), result.element_type.byte_size)
