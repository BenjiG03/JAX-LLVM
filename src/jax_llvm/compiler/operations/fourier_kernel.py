"""Fast Fourier transforms of single vectors, and of several ones at the same time.

Every number in the algorithm for several vectors stands for a SIMD register
with one element of each of them.  This is the mixed-radix Stockham algorithm
for products of small primes.

A single vector would not fill the registers, and several long ones would not
fit into the cache.  Therefore the elements of such a vector are regarded as a
matrix, whose columns and rows are transformed in this way.  Vectors of any
other length are transformed with Bluestein's algorithm, which turns the
transform into a convolution.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ...constants import constant, size_constant
from ...element_types import ElementType
from ...processor import vector_register_bytes
from ..ir_builder import FunctionBuilder, Index, Value
from ..tensors import ComplexValue, select
from ..transposition import transposed
from .elementwise import complex_multiply

SMALLEST_BLOCK_BYTES = size_constant(
    "fourier_kernel.smallest_block_bytes",
    32,
    (16, 64),
    "for one number of each vector that is transformed at the same time",
    maximum=64,
    is_power_of_two=True,
)
MAXIMUM_RADIX = constant(
    "fourier_kernel.maximum_radix",
    31,
    (5, 127),
    "elements whose transform is computed directly",
    minimum=5,
    maximum=127,
)
SMALL_TABLE = constant(
    "fourier_kernel.small_table", 256, (16, 65536), "roots of unity that are not computed from two smaller tables"
)
TIME_PER_FACTOR = constant(
    "fourier_kernel.time_per_factor", 0.05, (0.001, 10), "ns for each element and unit of a factor of the length"
)
MAXIMUM_ARRAYS = constant("fourier_kernel.maximum_arrays", 4, (1, 32), "arrays that are filled at the same time")
FAST_CACHE_SHARE = constant(
    "fourier_kernel.fast_cache_share", 0.25, (0, 1), "of a tile that arrays may use without being slowed down"
)
CRITICAL_DISTANCE = size_constant(
    "fourier_kernel.critical_distance",
    1024,
    (64, 64 << 10),
    "whose multiples are distances of rows that displace each other from the cache",
)

Load = Callable[[Index], ComplexValue]
Store = Callable[[Index, ComplexValue], None]


def unit_roots(numerators: np.ndarray, denominator: int) -> np.ndarray:
    """The numbers ``exp(2j * pi * numerators / denominator)``.

    Integers reduce the angles to an eighth of the circle, as rounding errors of
    larger ones would contribute a great part of the error of a transform.
    """
    quarters, remainders = np.divmod(4 * (numerators % denominator), denominator)
    is_reflected = 2 * remainders > denominator
    angles = np.where(is_reflected, denominator - remainders, remainders) * (np.pi / 2) / denominator
    cosines, sines = np.cos(angles), np.sin(angles)
    roots = np.where(is_reflected, sines + 1j * cosines, cosines + 1j * sines)
    return roots * np.array([1, 1j, -1, -1j])[quarters]


def prime_factors(number: int) -> list[int]:
    """Factors in ascending order; pairs of 2 are merged into 4, which needs fewer operations."""
    factors, divisor = [], 2
    while number > 1:
        while number % divisor == 0:
            factors.append(divisor)
            number //= divisor
        divisor += 1
        if divisor * divisor > number > 1:
            factors.append(number)
            break
    twos = factors.count(2)
    return [4] * (twos // 2) + [2] * (twos % 2) + [factor for factor in factors if factor != 2]


def has_small_factors(length: int) -> bool:
    return max(prime_factors(length), default=1) <= MAXIMUM_RADIX.value


def _stockham_time(length: int) -> float:
    return length * sum(prime_factors(length)) * TIME_PER_FACTOR.value


@functools.cache
def convolution_length(length: int) -> int:
    """How many elements Bluestein's algorithm needs, which are almost twice as many as those of the vector."""
    powers = [[base**exponent for exponent in range(64) if base**exponent < 4 * length] for base in (2, 3, 5)]
    products = (a * b * c for a, b, c in itertools.product(*powers))
    return min((product for product in products if 2 * length - 1 <= product < 4 * length), key=_stockham_time)


def transform_time(length: int) -> float:
    """Estimated duration for one complex vector in nanoseconds."""
    return _stockham_time(length) if has_small_factors(length) else 2 * _stockham_time(convolution_length(length))


# -- arrays and constants -------------------------------------------------------------------


@dataclass(frozen=True)
class LaneArray:
    """Complex numbers of several vectors: ``[index][real or imaginary part][vector]``."""

    builder: FunctionBuilder
    pointer: Value
    component: ElementType
    lanes: int

    @property
    def register(self) -> str:
        return self.component.llvm if self.lanes == 1 else f"<{self.lanes} x {self.component.llvm}>"

    def pointer_to(self, index: Index, position: Index = 0) -> Value:
        """Address of one of the ``2 * lanes`` real numbers for an index."""
        offset = self.builder.index_add(self.builder.index_multiply(index, 2 * self.lanes), position)
        return self.builder.element_pointer(self.pointer, self.component.llvm, offset)

    def load(self, index: Index) -> ComplexValue:
        pointers = [self.pointer_to(index, part * self.lanes) for part in (0, 1)]
        real, imag = (self.builder.load(self.register, p, self.lanes * self.component.byte_size) for p in pointers)
        return ComplexValue(real, imag)

    def store(self, index: Index, value: ComplexValue) -> None:
        for part, register in enumerate((value.real, value.imag)):
            pointer = self.pointer_to(index, part * self.lanes)
            self.builder.store(register, pointer, self.lanes * self.component.byte_size)

    def load_lane(self, index: Index, lane: Index) -> ComplexValue:
        """An element of one of the vectors."""
        pointers = [self.pointer_to(index, position) for position in (lane, self.builder.index_add(lane, self.lanes))]
        real, imag = (self.builder.load(self.component.llvm, p, self.component.byte_size) for p in pointers)
        return ComplexValue(real, imag)

    def store_lane(self, index: Index, lane: Index, value: ComplexValue) -> None:
        for position, part in ((lane, value.real), (self.builder.index_add(lane, self.lanes), value.imag)):
            self.builder.store(part, self.pointer_to(index, position), self.component.byte_size)

    def part(self, first: Index) -> LaneArray:
        """The array without the numbers before an index."""
        return LaneArray(self.builder, self.pointer_to(first), self.component, self.lanes)


@dataclass(frozen=True)
class VectorBlock:
    """Some vectors in several arrays; the last one may have more lanes than are used."""

    arrays: Sequence[LaneArray]
    count: int

    def _for_arrays(self, body: Callable[[LaneArray, int, int], None]) -> None:
        """Call ``body`` with every array, its first vector and the number of its vectors."""
        lanes = self.arrays[0].lanes
        for number, array in enumerate(self.arrays):
            body(array, number * lanes, min(lanes, self.count - number * lanes))

    def fill(self, length: int, element: Callable[[Index, Index], ComplexValue]) -> None:
        """Store ``element(index, vector)`` for all indices and vectors."""
        builder = self.arrays[0].builder

        def fill_array(index: Index, array: LaneArray, first: int, count: int) -> None:
            if count < array.lanes:
                array.store(index, zero_registers(builder, array.component, array.lanes))
            builder.loop(
                count,
                lambda lane: array.store_lane(index, lane, element(index, builder.index_add(lane, first))),
                unroll=False,
            )

        builder.loop(length, lambda index: self._for_arrays(functools.partial(fill_array, index)))

    def read(self, length: int, store: Callable[[Index, Index, ComplexValue], None]) -> None:
        """Call ``store(index, vector, element)`` for all indices and vectors."""
        builder = self.arrays[0].builder

        def read_array(index: Index, array: LaneArray, first: int, count: int) -> None:
            builder.loop(
                count,
                lambda lane: store(index, builder.index_add(lane, first), array.load_lane(index, lane)),
                unroll=False,
            )

        builder.loop(length, lambda index: self._for_arrays(functools.partial(read_array, index)))

    def fill_from_rows(self, length: int, rows: Sequence[Value]) -> None:
        """Like ``fill`` for vectors whose elements are next to each other in memory, beginning at these addresses."""

        def fill_array(array: LaneArray, first: int, count: int) -> None:
            builder, component = array.builder, array.component
            padding = [zero_registers(builder, component, array.lanes).real] * (array.lanes - count)

            def copy(position: Index) -> None:
                pointers = [
                    builder.element_pointer(row, component.llvm, position) for row in rows[first : first + count]
                ]
                registers = [builder.load(array.register, pointer, component.byte_size) for pointer in pointers]
                for pointer, value in zip(
                    _register_pointers(array, position), transposed(builder, registers + padding)
                ):
                    builder.store(value, pointer, array.lanes * component.byte_size)

            _for_squares(array, length, copy)

        self._for_arrays(fill_array)

    def copy_to_rows(self, length: int, rows: Sequence[Value], scale: Value | None) -> None:
        """The reverse of ``fill_from_rows``, where all numbers may be multiplied by a factor."""

        def read_array(array: LaneArray, first: int, count: int) -> None:
            builder, component = array.builder, array.component
            factor = None if scale is None else builder.repeat(scale, array.lanes)

            def copy(position: Index) -> None:
                alignment = array.lanes * component.byte_size
                registers = [builder.load(array.register, p, alignment) for p in _register_pointers(array, position)]
                if factor is not None:
                    registers = [builder.binary("fmul", register, factor) for register in registers]
                for row, value in zip(rows[first : first + count], transposed(builder, registers)):
                    builder.store(value, builder.element_pointer(row, component.llvm, position), component.byte_size)

            _for_squares(array, length, copy)

        self._for_arrays(read_array)

    def transformed(self, lowering, spare: Sequence[LaneArray], length: int, is_inverse: bool) -> VectorBlock:
        """The block after a transform, for which the memory of this and other arrays is used."""
        return VectorBlock(
            [transform_lanes(lowering, *arrays, length, is_inverse) for arrays in zip(self.arrays, spare)], self.count
        )


def _for_squares(array: LaneArray, length: int, body: Callable[[Index], None]) -> None:
    """Call ``body`` with the position of every ``lanes``-th real number in vectors with ``length`` complex ones."""
    count, lanes, builder = 2 * length, array.lanes, array.builder
    builder.loop(count // lanes, lambda block: body(builder.index_multiply(block, lanes)))
    if count % lanes:
        body(count - lanes)  # treats some of them again


def _register_pointers(array: LaneArray, position: Index) -> list[Value]:
    """Addresses of the registers with the real numbers at a position of the vectors and at the following ones."""
    builder = array.builder
    offsets = [
        builder.index_multiply(builder.index_add(position, number), array.lanes) for number in range(array.lanes)
    ]
    return [builder.element_pointer(array.pointer, array.component.llvm, offset) for offset in offsets]


def register_lanes(component: ElementType) -> int:
    return max(SMALLEST_BLOCK_BYTES.value, vector_register_bytes()) // component.byte_size


def constant_array(builder: FunctionBuilder, numbers: np.ndarray, component: ElementType) -> LaneArray:
    """Constants with the shape ``[index][vector]``, or a single vector."""
    numbers = numbers.reshape(len(numbers), -1)
    parts = np.stack([numbers.real, numbers.imag], axis=1).astype(component.dtype)
    return LaneArray(builder, builder.module.constant_data(parts), component, numbers.shape[1])


@contextmanager
def scratch_arrays(lowering, component: ElementType, lanes: int, length: int, count: int) -> Iterator[list[LaneArray]]:
    """Temporary memory for some vectors of the same length."""
    storages = [lowering.scratch(2 * component.byte_size * lanes * length) for _ in range(count)]
    yield [LaneArray(lowering.builder, storage.pointer, component, lanes) for storage in storages]
    for storage in storages:
        storage.unpin()


def arrays_per_block(lowering, array_bytes: int, distance: int) -> int:
    """How many arrays should be filled at the same time from rows with some ``distance`` in bytes.

    This hides latencies while they fit into the fastest cache.  Rows that compete for the same places in the cache
    are removed from it before they are read again, so as much as possible should be read at once.
    """
    is_critical = distance % CRITICAL_DISTANCE.value == 0
    limit = lowering.cache_bytes if is_critical else FAST_CACHE_SHARE.value * lowering.tile_bytes
    count = 1
    while count < MAXIMUM_ARRAYS.value and 2 * (2 * count) * array_bytes <= limit:  # each of them needs a spare one
        count *= 2
    return count


class UnitRoots:
    """The numbers ``exp(2j * pi * exponent / length)`` for a range of exponents, some neighbors in every register.

    Many of them are products of the elements of two tables, because a single one would be as large as the vectors.
    """

    def __init__(self, builder: FunctionBuilder, exponents: range, length: int, component: ElementType, lanes: int = 1):
        assert len(exponents) % lanes == 0
        self.builder, self.lanes, self.count = builder, lanes, len(exponents) // lanes
        self.block_bits = self.count.bit_length()
        first, step = exponents.start, exponents.step
        self.coarse: LaneArray | None = None
        if len(exponents) > SMALL_TABLE.value:
            self.block_bits = (self.block_bits + 1) // 2
            blocks = np.arange(math.ceil(self.count / 2**self.block_bits))
            self.coarse = constant_array(
                builder, unit_roots(first + step * lanes * (blocks << self.block_bits), length), component
            )
            first = 0
        table = first + step * np.arange(min(self.count, 2**self.block_bits) * lanes)
        self.fine = constant_array(builder, unit_roots(table, length).reshape(-1, lanes), component)

    def _product(self, block: Index, rest: Index) -> ComplexValue:
        assert self.coarse is not None
        coarse = repeated(self.builder, self.coarse.load(block), self.lanes)
        return complex_multiply(self.builder, coarse, self.fine.load(rest))

    def load(self, index: Index) -> ComplexValue:
        """One of the registers."""
        if self.coarse is None:
            return self.fine.load(index)
        builder, index = self.builder, self.builder.index_as_value(index)
        block = builder.binary("lshr", index, Value("i64", str(self.block_bits)))
        return self._product(block, builder.binary("and", index, Value("i64", str(2**self.block_bits - 1))))

    def for_all(self, parallel, body: Callable[[Index, ComplexValue], None], time: float) -> None:
        """Call ``body(index, register)`` for all registers, which takes some ``time``."""
        builder, block_size = self.builder, 2**self.block_bits
        if self.coarse is None:
            builder.loop(self.count, lambda index: body(index, self.fine.load(index)))
            return

        def visit_block(position: list) -> None:
            (block,) = position
            first = builder.index_multiply(block, block_size)
            size = builder.index_min(block_size, builder.index_subtract(self.count, first))
            builder.loop(size, lambda index: body(builder.index_add(first, index), self._product(block, index)))

        block_count = math.ceil(self.count / block_size)
        parallel.loop_nest([block_count], visit_block, time / block_count, unroll=False)


def for_size_of_block(
    builder: FunctionBuilder, block: Index, size: int, block_size: int, body: Callable[[int], None]
) -> None:
    """Call ``body`` with the size of a block, which is smaller for the last one if ``size`` is not a multiple."""
    rest = size % block_size
    if rest == 0 or size < block_size:
        body(rest or block_size)
    else:
        is_last = builder.icmp("eq", builder.index_as_value(block), size // block_size)
        builder.when(is_last, lambda: body(rest), lambda: body(block_size))


# -- transforms of a single vector ------------------------------------------------------------


def transform_vector(lowering, length: int, is_inverse: bool, component: ElementType, load: Load, store: Store) -> None:
    """``load`` and ``store`` generate code that accesses an element."""

    def transform(length: int, is_inverse: bool, load: Load, store: Store) -> None:
        DividedTransform(lowering, length, is_inverse, component, load, store).evaluate()

    if has_small_factors(length):
        transform(length, is_inverse, load, store)
    else:
        transform_by_convolution(lowering, length, is_inverse, component, 1, load, store, transform)


def transform_by_convolution(
    lowering,
    length: int,
    is_inverse: bool,
    component: ElementType,
    lanes: int,
    load: Load,
    store: Store,
    transform: Callable[[int, bool, Load, Store], None],
) -> None:
    """Bluestein's algorithm: 2jk = j² + k² - (k - j)² turns the sum over j into a convolution.

    ``transform(length, is_inverse, load, store)`` treats a length with small prime factors.
    """
    builder, size, squares = lowering.builder, convolution_length(length), np.arange(length) ** 2
    chirp = unit_roots(squares if is_inverse else -squares, 2 * length)
    kernel = np.zeros(size, complex)
    kernel[:length] = chirp.conj()
    kernel[size - length + 1 :] = chirp[:0:-1].conj()
    chirp_table = constant_array(builder, chirp, component)
    kernel_table = constant_array(builder, np.fft.fft(kernel) / size, component)

    def product(value: ComplexValue, table: LaneArray, index: Index) -> ComplexValue:
        return complex_multiply(builder, value, repeated(builder, table.load(index), lanes))

    def is_within(index: Index) -> Value:
        return builder.icmp("slt", builder.index_as_value(index), length)

    def load_product(index: Index) -> ComplexValue:
        position = builder.index_min(index, length - 1)
        value = product(load(position), chirp_table, position)
        value = select(builder, is_within(index), value, zero_registers(builder, component, lanes))
        assert isinstance(value, ComplexValue)
        return value

    def store_product(index: Index, value: ComplexValue) -> None:
        builder.when(is_within(index), lambda: store(index, product(value, chirp_table, index)))

    with scratch_arrays(lowering, component, lanes, size, 1) as (spectrum,):
        transform(
            size, False, load_product, lambda index, value: spectrum.store(index, product(value, kernel_table, index))
        )
        transform(size, True, spectrum.load, store_product)


@functools.cache
def matrix_shape(length: int, lanes: int) -> tuple[int, int]:
    """The numbers of rows and columns for which blocks of ``lanes`` rows or columns take the least time."""

    def time(shape: tuple[int, int]) -> tuple[float, int]:
        (rows, columns), times = shape, [_stockham_time(size) for size in shape]
        return math.ceil(columns / lanes) * times[0] + math.ceil(rows / lanes) * times[1], max(shape)

    divisors = [divisor for divisor in range(1, math.isqrt(length) + 1) if length % divisor == 0]
    shapes = [(divisor, length // divisor) for divisor in divisors]
    return min([*shapes, *(shape[::-1] for shape in shapes)], key=time)


class DividedTransform:
    """Transforms a vector whose elements are regarded as those of a matrix, row by row.

    First, the columns are transformed, and multiplied by roots of unity.  After that, the rows are transformed.  The
    elements of this matrix, column by column, are the result.
    """

    def __init__(self, lowering, length: int, is_inverse: bool, component: ElementType, load: Load, store: Store):
        self.lowering, self.builder, self.component = lowering, lowering.builder, component
        self.length, self.is_inverse, self.load, self.store = length, is_inverse, load, store
        self.lanes = register_lanes(component)
        self.rows, self.columns = matrix_shape(length, self.lanes)
        sign = 1 if is_inverse else -1
        self.roots = UnitRoots(self.builder, range(0, sign * length, sign), length, component)
        exponents = sign * np.multiply.outer(np.arange(self.rows), np.arange(self.lanes))
        self.lane_roots = constant_array(self.builder, unit_roots(exponents, length), component)

    def evaluate(self) -> None:
        time, row_blocks = transform_time(self.length) / 2, math.ceil(self.rows / self.lanes)
        # Every register contains the elements of several rows in the same column.
        with scratch_arrays(self.lowering, self.component, self.lanes, row_blocks * self.columns, 1) as (matrix,):
            self._for_blocks(self.columns, self.rows, functools.partial(self._transform_columns, matrix), time)
            self._for_blocks(self.rows, self.columns, functools.partial(self._transform_rows, matrix), time)

    def _for_blocks(self, size: int, length: int, body: Callable[[Index, int], None], time: float) -> None:
        """Call ``body`` with the first one and the number of some rows or columns, which have this ``length``."""
        builder, number_bytes = self.builder, 2 * self.component.byte_size
        array_count = arrays_per_block(self.lowering, number_bytes * self.lanes * length, number_bytes * size)
        block_size = array_count * self.lanes

        def visit(position: list) -> None:
            first = builder.index_multiply(position[0], block_size)
            for_size_of_block(builder, position[0], size, block_size, functools.partial(body, first))

        block_count = math.ceil(size / block_size)
        self.lowering.parallel.loop_nest([block_count], visit, time / block_count, unroll=False)

    def _transform_columns(self, matrix: LaneArray, first: Index, count: int) -> None:
        builder, lanes = self.builder, self.lanes

        def element(row: Index, column: Index) -> ComplexValue:
            first_of_row = builder.index_add(builder.index_multiply(row, self.columns), first)
            return self.load(builder.index_add(first_of_row, column))

        array_count = math.ceil(count / lanes)
        with scratch_arrays(self.lowering, self.component, lanes, self.rows, 2 * array_count) as arrays:
            columns = VectorBlock(arrays[:array_count], count)
            columns.fill(self.rows, element)
            columns = columns.transformed(self.lowering, arrays[array_count:], self.rows, self.is_inverse)
            for number, array in enumerate(columns.arrays):
                first_column = builder.index_add(first, number * lanes)
                self._transpose(array, matrix, first_column, min(lanes, count - number * lanes))

    def _transpose(self, array: LaneArray, matrix: LaneArray, first_column: Index, column_count: int) -> None:
        """Copy some columns to the matrix, multiplied by roots of unity."""
        builder, lanes = self.builder, self.lanes

        def copy_rows(row_block: Index, row_count: int) -> None:
            registers = [zero_registers(builder, self.component, lanes)] * lanes
            for number in range(row_count):
                row = builder.index_add(builder.index_multiply(row_block, lanes), number)
                root = repeated(builder, self.roots.load(builder.index_multiply(row, first_column)), lanes)
                root = complex_multiply(builder, root, self.lane_roots.load(row))
                registers[number] = complex_multiply(builder, array.load(row), root)
            reals = transposed(builder, [register.real for register in registers])
            imags = transposed(builder, [register.imag for register in registers])
            target = matrix.part(builder.index_add(builder.index_multiply(row_block, self.columns), first_column))
            for column in range(column_count):
                target.store(column, ComplexValue(reals[column], imags[column]))

        builder.loop(self.rows // lanes, lambda row_block: copy_rows(row_block, lanes), unroll=False)
        if self.rows % lanes:
            copy_rows(self.rows // lanes, self.rows % lanes)

    def _transform_rows(self, matrix: LaneArray, first: Index, count: int) -> None:
        builder, lanes, columns = self.builder, self.lanes, self.columns

        def store(column: Index, row: Index, value: ComplexValue) -> None:
            first_of_column = builder.index_add(builder.index_multiply(column, self.rows), first)
            self.store(builder.index_add(first_of_column, row), value)

        array_count = math.ceil(count / lanes)
        row_block = builder.index_divide(first, lanes)
        arrays = [
            matrix.part(builder.index_multiply(builder.index_add(row_block, n), columns)) for n in range(array_count)
        ]
        with scratch_arrays(self.lowering, self.component, lanes, columns, array_count) as spare:
            VectorBlock(arrays, count).transformed(self.lowering, spare, columns, self.is_inverse).read(columns, store)


# -- transforms of some vectors at the same time --------------------------------------------


def transform_lanes(lowering, source: LaneArray, spare: LaneArray, length: int, is_inverse: bool) -> LaneArray:
    """Transform the vectors in an array.  Both arrays may be overwritten.  Returns the one that holds the result."""
    if has_small_factors(length):
        return _call_stockham(lowering, source, spare, length, is_inverse)

    def transform(length: int, is_inverse: bool, load: Load, store: Store) -> None:
        with scratch_arrays(lowering, source.component, source.lanes, length, 2) as (numbers, spare):
            builder.loop(length, lambda index: numbers.store(index, load(index)))
            result = _call_stockham(lowering, numbers, spare, length, is_inverse)
            builder.loop(length, lambda index: store(index, result.load(index)))

    builder = lowering.builder
    transform_by_convolution(
        lowering, length, is_inverse, source.component, source.lanes, source.load, source.store, transform
    )
    return source


def _call_stockham(lowering, source: LaneArray, spare: LaneArray, length: int, is_inverse: bool) -> LaneArray:
    """All transforms of the same length share a function."""
    factors = prime_factors(length)
    if not factors:
        return source
    module, component, lanes = lowering.module, source.component, source.lanes
    direction = "inverse" if is_inverse else "forward"
    name = f"fourier_{direction}_{length}_{component.mlir_name}_{lanes}"
    if name not in module.functions:
        builder = FunctionBuilder(module, lowering.builder.float_flags)
        first, second = (LaneArray(builder, Value("ptr", name), component, lanes) for name in ("%source", "%spare"))
        _stockham(builder, first, second, length, sign=1 if is_inverse else -1)
        builder.emit_void("ret void")
        parameters = [f"ptr noalias {array.pointer.name}" for array in (first, second)]
        builder.finish(name, parameters, attributes="nounwind noinline")
    lowering.builder.emit_void(f"call void @{name}({source.pointer}, {spare.pointer})")
    return source if len(factors) % 2 == 0 else spare


def _stockham(builder: FunctionBuilder, source: LaneArray, target: LaneArray, length: int, sign: int) -> None:
    roots = constant_array(builder, unit_roots(sign * np.arange(length), length), source.component)
    groups, stride = length, 1
    for radix in prime_factors(length):
        groups //= radix
        _butterflies(builder, source, target, roots, radix, groups, stride, sign)
        source, target = target, source
        stride *= radix


def _butterflies(
    builder: FunctionBuilder,
    source: LaneArray,
    target: LaneArray,
    roots: LaneArray,
    radix: int,
    groups: int,
    stride: int,
    sign: int,
) -> None:
    """One stage: ``groups * stride`` transforms of length ``radix`` followed by twiddle factors."""

    def visit_group(group: Index) -> None:
        # Twiddle factors only depend on the group, not on the innermost index.
        twiddles = [
            repeated(builder, roots.load(builder.index_multiply(group, output * stride)), source.lanes)
            if output and groups > 1
            else None
            for output in range(radix)
        ]

        def transform_elements(offset: Index) -> None:
            inputs = [
                source.load(
                    builder.index_add(offset, builder.index_multiply(builder.index_add(group, k * groups), stride))
                )
                for k in range(radix)
            ]
            for output, value in enumerate(small_transform(builder, inputs, source.component, sign)):
                if (twiddle := twiddles[output]) is not None:
                    value = complex_multiply(builder, value, twiddle)
                block = builder.index_add(builder.index_multiply(group, radix), output)
                target.store(builder.index_add(offset, builder.index_multiply(block, stride)), value)

        builder.loop(stride, transform_elements, unroll=False)

    # Butterflies one after the other would be a long piece of code, for which LLVM uses the registers less well.
    builder.loop(groups, visit_group, unroll=False)


# -- arithmetic with registers -----------------------------------------------------------------


def zero_registers(builder: FunctionBuilder, component: ElementType, lanes: int) -> ComplexValue:
    zero = builder.repeat(builder.constant(0, component), lanes)
    return ComplexValue(zero, zero)


def repeated(builder: FunctionBuilder, number: ComplexValue, lanes: int) -> ComplexValue:
    return ComplexValue(builder.repeat(number.real, lanes), builder.repeat(number.imag, lanes))


def add(builder: FunctionBuilder, lhs: ComplexValue, rhs: ComplexValue) -> ComplexValue:
    return ComplexValue(builder.binary("fadd", lhs.real, rhs.real), builder.binary("fadd", lhs.imag, rhs.imag))


def subtract(builder: FunctionBuilder, lhs: ComplexValue, rhs: ComplexValue) -> ComplexValue:
    return ComplexValue(builder.binary("fsub", lhs.real, rhs.real), builder.binary("fsub", lhs.imag, rhs.imag))


def scaled(builder: FunctionBuilder, value: ComplexValue, factor: float, component: ElementType) -> ComplexValue:
    constant = builder.constant(factor, component)
    if constant.type != value.real.type:
        constant = Value(value.real.type, f"splat ({constant})")
    return ComplexValue(builder.binary("fmul", value.real, constant), builder.binary("fmul", value.imag, constant))


def negated(builder: FunctionBuilder, value: Value) -> Value:
    return builder.negate(value)


def times_i(builder: FunctionBuilder, value: ComplexValue) -> ComplexValue:
    return ComplexValue(negated(builder, value.imag), value.real)


def conjugate(builder: FunctionBuilder, value: ComplexValue) -> ComplexValue:
    return ComplexValue(value.real, negated(builder, value.imag))


def load_neighbors(
    builder: FunctionBuilder, pointer: Value, component: ElementType, count: int, is_reversed: bool = False
) -> ComplexValue:
    """Complex numbers that are next to each other in memory, perhaps in reverse order."""
    numbers = builder.load(f"<{2 * count} x {component.llvm}>", pointer, component.byte_size)
    order = range(count)[::-1] if is_reversed else range(count)
    real, imag = (builder.shuffle(numbers, numbers, [2 * lane + part for lane in order]) for part in (0, 1))
    return ComplexValue(real, imag)


def store_neighbors(
    builder: FunctionBuilder,
    value: ComplexValue,
    pointer: Value,
    component: ElementType,
    count: int,
    is_reversed: bool = False,
) -> None:
    order = range(count)[::-1] if is_reversed else range(count)
    lanes = [lane + part * count for lane in order for part in (0, 1)]
    builder.store(builder.shuffle(value.real, value.imag, lanes), pointer, component.byte_size)


def small_transform(
    builder: FunctionBuilder, inputs: Sequence[ComplexValue], component: ElementType, sign: int
) -> list[ComplexValue]:
    """Discrete Fourier transform of a few registers."""
    radix = len(inputs)
    if radix == 2:
        return [add(builder, *inputs), subtract(builder, *inputs)]
    if radix == 4:
        even, odd = ([add(builder, *pair), subtract(builder, *pair)] for pair in (inputs[::2], inputs[1::2]))
        rotated = times_i(builder, odd[1])
        third, first = add(builder, even[1], rotated), subtract(builder, even[1], rotated)
        if sign > 0:
            first, third = third, first
        return [add(builder, even[0], odd[0]), first, subtract(builder, even[0], odd[0]), third]
    # Odd radix: combine inputs k and radix - k, whose coefficients are complex conjugates.
    half, roots = range(1, (radix + 1) // 2), unit_roots(np.arange(radix), radix)
    sums = {k: add(builder, inputs[k], inputs[radix - k]) for k in half}
    differences = {k: subtract(builder, inputs[k], inputs[radix - k]) for k in half}
    total = functools.partial(functools.reduce, functools.partial(add, builder))
    outputs = [total([inputs[0], *sums.values()])] * radix
    for output in half:
        root_of = {k: complex(roots[output * k % radix]) for k in half}
        cosine_part = total([inputs[0], *(scaled(builder, sums[k], root_of[k].real, component) for k in half)])
        sine_part = total([scaled(builder, differences[k], sign * root_of[k].imag, component) for k in half])
        rotated = times_i(builder, sine_part)
        outputs[output] = add(builder, cosine_part, rotated)
        outputs[radix - output] = subtract(builder, cosine_part, rotated)
    return outputs
