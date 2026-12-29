"""Matrix products."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ...constants import constant
from ...element_types import ElementType
from .. import mlir_reader as reader
from ..batch_layout import REARRANGING_TIME, rearranging_time
from ..ir_builder import ELEMENTS_FOR_SIMD, UNROLL_LIMIT, FunctionBuilder, Index
from ..parallel import Division, evaluation_time
from ..registry import lowers
from ..tensors import (
    MEMORY_TIME_PER_BYTE,
    SIMPLE_OPERATION_TIME,
    BufferTensor,
    Element,
    InterleavedTensor,
    LazyTensor,
    Tensor,
    aligned_graph,
    element_count,
    reshape_view,
    transpose_view,
)
from . import matrix_kernel
from .blas import BLAS_PREFIXES, call_fortran
from .elementwise import accumulation_type, converted, emit_elementwise
from .reductions import Reducer, reduce_on_demand, reduce_tensors
from .triangular_systems import TriangularMatrix, solve_triangular, transposed

# Products of complex matrices with at least this many multiplications are delegated to BLAS.
BLAS_THRESHOLD = constant(
    "linear_algebra.blas_threshold",
    48**3,
    (1000, 100_000_000),
    "multiplications from which on BLAS computes products of complex matrices",
)
TRIANGULAR_SOLVE_TIME = constant(
    "linear_algebra.triangular_solve_time", 0.5, (0.01, 100), "ns for each element of the unknowns"
)
BLAS_TIME_PER_BYTE = constant(
    "linear_algebra.blas_time_per_byte", 0.004, (0.0001, 1), "ns for each multiplication and byte of the elements"
)
# BLAS rearranges both factors before it multiplies them, which takes as long as some additional rows and columns.  The
# kernel is not as fast for a few rows or columns, and computes some of them twice, as if there were some more of them.
BLAS_PREPARATION = constant(
    "linear_algebra.blas_preparation",
    10,
    (1, 1000),
    "rows and columns that take as long as BLAS needs to rearrange the factors",
)
KERNEL_PREPARATION = constant("linear_algebra.kernel_preparation", 1, (1, 1000), "the same for our own matrix products")
# Below this many multiplications the loop order does not matter.
SMALL_PRODUCT = constant(
    "linear_algebra.small_product",
    64,
    (1, 10_000),
    "multiplications up to which the order of the loops does not matter",
)
ROWS_FOR_COPY = constant(
    "linear_algebra.rows_for_copy", 4, (1, 256), "rows from which on the right factor of a product is rearranged"
)
# A larger right factor should not be read again for every row of the result.
SMALL_FACTOR = constant(
    "linear_algebra.small_factor",
    2048,
    (16, 1_000_000),
    "elements of a right factor that may be read again for every row of the result",
)


@dataclass(frozen=True)
class ProductSizes:
    """The numbers of elements in a product of two matrices, or in each of several products."""

    rows: int
    columns: int
    inner: int

    @classmethod
    def of(cls, operation) -> ProductSizes:
        lhs, rhs = reader.factor_dimensions(operation)
        lhs_shape, rhs_shape = (reader.tensor_type(factor)[0] for factor in operation.operands)
        rows, inner = (element_count([lhs_shape[d] for d in dimensions]) for dimensions in (lhs.free, lhs.contracted))
        return cls(rows, element_count([rhs_shape[d] for d in rhs.free]), inner)

    @property
    def transposed(self) -> ProductSizes:
        return ProductSizes(self.columns, self.rows, self.inner)

    @property
    def multiplication_count(self) -> int:
        return self.rows * self.columns * self.inner

    @property
    def is_matrix_product(self) -> bool:
        """Whether there are several rows and columns, and enough numbers to rearrange them."""
        return min(self.rows, self.columns) > 1 and self.multiplication_count > SMALL_PRODUCT.value

    def uses_blas(self, element_type: ElementType, distances: Sequence[int] = (), has_one_thread: bool = True) -> bool:
        """``distances`` are those of successive summands in both factors; by default, rows are stored one by one."""
        if not self.is_matrix_product or element_type.mlir_name not in BLAS_PREFIXES:
            return False
        if element_type.is_complex:
            return self.multiplication_count >= BLAS_THRESHOLD.value
        distances = distances or (1, self.columns)
        return matrix_kernel.exceeds_cache(
            self.rows, self.columns, self.inner, element_type.byte_size, distances, has_one_thread
        )

    def uses_kernel(self, element_type: ElementType) -> bool:
        """Whether the kernel is suitable for a product that BLAS is not used for."""
        return self.is_matrix_product and element_type.is_float

    def time(self, element_type: ElementType) -> float:
        """Estimated duration in nanoseconds."""
        if self.uses_blas(element_type):
            return _blas_time(self.multiplication_count, element_type)
        if self.uses_kernel(element_type):
            lanes = matrix_kernel.lane_count(element_type.byte_size)
            return matrix_kernel.product_time(self.rows, self.columns, self.inner, lanes)
        return self.multiplication_count * 2 * SIMPLE_OPERATION_TIME.value


def _blas_time(multiplication_count: float, element_type: ElementType) -> float:
    if element_type.is_complex:
        return 4 * _blas_time(multiplication_count, element_type.real)
    return BLAS_TIME_PER_BYTE.value * element_type.byte_size * multiplication_count


def _preparation_times(operation) -> list[float]:
    """Durations of the work for each factor that is necessary again for every part if the other factor is divided."""
    element_type, sizes = accumulation_type(reader.tensor_type(operation.results[0])[1]), ProductSizes.of(operation)
    uses_blas = sizes.uses_blas(element_type)
    if not (uses_blas or sizes.uses_kernel(element_type)):
        return []
    preparation = BLAS_PREPARATION.value if uses_blas else KERNEL_PREPARATION.value
    times = [_blas_time(preparation * reader.size_of(factor), element_type) for factor in operation.operands]
    return times if uses_blas else list(map(operator.add, times, _loading_times(operation)))


def _loading_times(operation) -> list[float]:
    """Durations of the kernel's work for each factor that does not depend on the other one."""
    sizes = map(reader.byte_size, operation.operands)
    times = [MEMORY_TIME_PER_BYTE.value * size * (size > matrix_kernel.FIRST_CACHE_BYTES.value) for size in sizes]
    return [times[0], times[1] + rearranging_time(operation)]


def _product_time(operation) -> float:
    element_type, sizes = accumulation_type(reader.tensor_type(operation.results[0])[1]), ProductSizes.of(operation)
    product_count = reader.size_of(operation.results[0]) / max(1, sizes.rows * sizes.columns)
    preparation_time = 0.0
    if sizes.uses_blas(element_type):
        preparation_time = sum(_preparation_times(operation))
    elif sizes.uses_kernel(element_type):
        preparation_time = sum(_loading_times(operation))
    return product_count * sizes.time(element_type) + preparation_time


@lowers("stablehlo.dot_general", time=_product_time, preparation_times=_preparation_times)
def lower_dot_general(lowering, entry) -> None:
    operation = entry.operation
    lhs_dimensions, rhs_dimensions = reader.factor_dimensions(operation)
    sizes = ProductSizes.of(operation)
    lhs_value, rhs_value = operation.operands
    _, result_type = reader.tensor_type(operation.results[0])
    element_type = accumulation_type(result_type)  # may be wider than that of the factors
    # A factor whose elements are used only once may be fused into the product.
    if sizes.rows == sizes.columns == 1:
        lhs, rhs = (converted(factor, element_type) for factor in lowering.fusable(lhs_value, rhs_value))
    else:
        lhs, rhs = (
            converted(lowering.fusable(value)[0], element_type)
            if is_used_once
            else lowering.quickly_readable(converted(lowering.random_access(value), element_type))
            for value, is_used_once in ((lhs_value, sizes.columns == 1), (rhs_value, sizes.rows == 1))
        )
    product = MatrixProduct(
        lowering,
        transpose_view(lhs, [*lhs_dimensions.batch, *lhs_dimensions.free, *lhs_dimensions.contracted]),
        transpose_view(rhs, [*rhs_dimensions.batch, *rhs_dimensions.contracted, *rhs_dimensions.free]),
        len(lhs_dimensions.batch),
        len(lhs_dimensions.contracted),
    )
    lowering.bind_results(entry, [converted(product.evaluate(), result_type)])


def _matrix_at(builder: FunctionBuilder, tensor: BufferTensor, start: list, shape: Sequence[int]) -> BufferTensor:
    """The part of an array along its last two dimensions that begins at some indices."""
    position = tensor.position(builder, start)
    return BufferTensor(tensor.storage, shape, tensor.element_type, position, tensor.strides[-2:])


@lowers("stablehlo.triangular_solve", time=TRIANGULAR_SOLVE_TIME)
def lower_triangular_solve(lowering, entry) -> None:
    """One system after the other; JAX only asks for this in half precision, where LAPACK is of no use."""
    operation, builder = entry.operation, lowering.builder
    elements = lowering.materialize(lowering.tensor(operation.operands[0]))
    result = lowering.copy(lowering.tensor(operation.operands[1]))
    is_left, is_lower, has_unit_diagonal = (
        reader.boolean_attribute(operation, name) for name in ("left_side", "lower", "unit_diagonal")
    )
    is_transposed = reader.enum_attribute(operation, "transpose_a") != "NO_TRANSPOSE"
    matrix, batch_rank = TriangularMatrix(elements, is_lower, has_unit_diagonal=has_unit_diagonal), result.rank - 2
    if is_transposed == is_left:  # x a = b is the same as transpose(a) transpose(x) = transpose(b)
        matrix = matrix.transposed(batch_rank)
    solution = result if is_left else transposed(result, batch_rank)
    *batch_shape, size, system_count = solution.shape

    def solve(indices: list) -> None:
        *batch, system = indices
        coefficients = _matrix_at(builder, matrix.elements, [*batch, 0, 0], (size, size))
        right_hand_side = _matrix_at(builder, solution, [*batch, 0, system], (size, 1))
        solve_triangular(builder, replace(matrix, elements=coefficients), InterleavedTensor.of_one(right_hand_side))

    builder.loop_nest([*batch_shape, system_count], solve, unroll=False)
    lowering.bind_results(entry, [result])


class MatrixProduct:
    """``result[batch, rows, columns] = sum(lhs[batch, rows, k] * rhs[batch, k, columns])``.

    Each of batch, rows, columns and k may stand for any number of dimensions.
    """

    def __init__(self, lowering, lhs: Tensor, rhs: Tensor, batch_rank: int, contracted_rank: int):
        self.lowering = lowering
        self.builder: FunctionBuilder = lowering.builder
        self.lhs, self.rhs = lhs, rhs
        self.batch_shape = lhs.shape[:batch_rank]
        self.row_shape = lhs.shape[batch_rank : lhs.rank - contracted_rank]
        self.inner_shape = lhs.shape[lhs.rank - contracted_rank :]
        self.column_shape = rhs.shape[batch_rank + contracted_rank :]
        self.element_type: ElementType = lhs.element_type

    def evaluate(self) -> Tensor:
        rows, columns, inner = map(element_count, (self.row_shape, self.column_shape, self.inner_shape))
        sizes = ProductSizes(rows, columns, inner)
        result_shape = [*self.batch_shape, *self.row_shape, *self.column_shape]
        if self._has_simple_rows(sizes):
            return self._sum_products(on_demand=True)
        if inner == 1 or element_count(result_shape) * inner == 0:
            return self._sum_products()
        if rows == 1 and columns > 1:  # the product of a matrix and a vector is easier to distribute over threads
            return self.lowering.reshaped(self._transposed().evaluate(), result_shape)
        if self._should_be_transposed(sizes):
            batch_rank, first_row = len(self.batch_shape), len(self.batch_shape) + len(self.column_shape)
            order = [*range(batch_rank), *range(first_row, len(result_shape)), *range(batch_rank, first_row)]
            return self.lowering.copy(transpose_view(self._transposed().evaluate(), order))
        inner_is_contiguous = _has_unit_stride(self.lhs, self.inner_shape, 0) and _has_unit_stride(
            self.rhs, self.inner_shape, len(self.column_shape)
        )
        distances = (
            _distance(self.lhs, self.inner_shape, 0),
            _distance(self.rhs, self.inner_shape, len(self.column_shape)),
        )
        if sizes.uses_blas(self.element_type, distances, self.lowering.parallel.thread_count == 1):
            multiply = self._multiply_with_blas
        elif self._suits_kernel(sizes):
            multiply = self._multiply_with_kernel
        elif sizes.multiplication_count <= SMALL_PRODUCT.value or inner_is_contiguous or rows == columns == 1:
            return self._sum_products()
        elif columns == 1:  # a combination of the columns of the matrix
            return self._sum_products(inner_first=True)
        else:
            multiply = self._add_scaled_rows
        result = self.lowering.allocate(result_shape, self.element_type)
        multiply(result, sizes)
        return result

    def _transposed(self) -> MatrixProduct:
        """The product of the transposed factors in reverse order."""
        batch_rank, contracted_rank = len(self.batch_shape), len(self.inner_shape)

        def exchange(tensor: Tensor, first_count: int) -> Tensor:
            """Exchange the dimensions of rows and columns."""
            split = batch_rank + first_count
            order = [*range(batch_rank), *range(split, tensor.rank), *range(batch_rank, split)]
            return transpose_view(tensor, order) if tensor.rank else tensor

        lhs, rhs = exchange(self.lhs, len(self.row_shape)), exchange(self.rhs, contracted_rank)
        return MatrixProduct(self.lowering, rhs, lhs, batch_rank, contracted_rank)

    def _should_be_transposed(self, sizes: ProductSizes) -> bool:
        """Whether the kernel is faster for the transposed product, including the time for copies of matrices."""
        if not sizes.uses_kernel(self.element_type) or _has_unit_stride(self.rhs, self.column_shape, 0):
            return False
        needs_no_copy = _has_unit_stride(self.lhs, self.row_shape, len(self.inner_shape))
        if sizes.rows < ROWS_FOR_COPY.value:
            return needs_no_copy
        additional_copies = sizes.rows * (sizes.columns + (0 if needs_no_copy else sizes.inner))
        additional_copies -= sizes.inner * sizes.columns
        gain = sizes.time(self.element_type) - sizes.transposed.time(self.element_type)
        return gain > REARRANGING_TIME.value * additional_copies

    def _has_simple_rows(self, sizes: ProductSizes) -> bool:
        """Whether SIMD instructions can compute neighboring results, each of which is a sum of a few products."""
        if not 0 < sizes.inner <= UNROLL_LIMIT.value:
            return False
        lhs, rhs, batch_shape = self.lhs, self.rhs, self.batch_shape
        if sizes.columns > 1:
            is_small = sizes.rows == 1 or sizes.columns * sizes.inner <= SMALL_FACTOR.value
            has_rows = is_small and _has_simd_elements(rhs, self.column_shape, 0)
        else:
            has_rows = sizes.rows > 1 and _has_simd_elements(lhs, self.row_shape, len(self.inner_shape))
        return has_rows or all(
            _has_simd_elements(factor, batch_shape, factor.rank - len(batch_shape)) for factor in (lhs, rhs)
        )

    # -- loop orders --------------------------------------------------------------

    def _lhs(self, batch: list, row: list, inner: list) -> Element:
        return self.lhs.element(self.builder, [*batch, *row, *inner])

    def _rhs(self, batch: list, inner: list, column: list) -> Element:
        return self.rhs.element(self.builder, [*batch, *inner, *column])

    def _arithmetic(self, name: str, *elements: Element) -> Element:
        return emit_elementwise(self.builder, name, elements, [self.element_type] * 2, self.element_type)

    def _multiply_add(self, total: Element, lhs: Element, rhs: Element) -> Element:
        product = self._arithmetic("stablehlo.multiply", lhs, rhs)
        with self.builder.extra_float_flags("reassoc"):  # the order of summation is unspecified
            return self._arithmetic("stablehlo.add", total, product)

    def _time_per_product(self) -> float:
        return evaluation_time([self.lhs, self.rhs]) + SIMPLE_OPERATION_TIME.value

    def _sum_products(self, inner_first: bool = False, on_demand: bool = False) -> Tensor:
        """Sums over the innermost loops are accumulated in registers, those over outer ones in memory."""
        batch_rank, inner_rank, row_rank = map(len, (self.batch_shape, self.inner_shape, self.row_shape))
        free_shape = [*self.row_shape, *self.column_shape]
        rest = [*self.inner_shape, *free_shape] if inner_first else [*free_shape, *self.inner_shape]
        shape = [*self.batch_shape, *rest]
        first_inner = batch_rank if inner_first else len(shape) - inner_rank

        def multiply_elements(builder: FunctionBuilder, indices: list) -> Element:
            inner = indices[first_inner : first_inner + inner_rank]
            kept = [*indices[:first_inner], *indices[first_inner + inner_rank :]]
            batch, row, column = kept[:batch_rank], kept[batch_rank:][:row_rank], kept[batch_rank + row_rank :]
            return self._arithmetic("stablehlo.multiply", self._lhs(batch, row, inner), self._rhs(batch, inner, column))

        products = LazyTensor(shape, self.element_type, [self.lhs, self.rhs], multiply_elements, aligned=False)
        add = Reducer.of_operation(self.lowering, "stablehlo.add", self.element_type)
        zero = self.lowering.constant_element(0, self.element_type)
        summed_dimensions = range(first_inner, first_inner + inner_rank)
        if on_demand:
            return reduce_on_demand(products, zero, summed_dimensions, add)
        return reduce_tensors(self.lowering, [products], [zero], summed_dimensions, add)[0]

    def _add_scaled_rows(self, result: BufferTensor, sizes: ProductSizes) -> None:
        """Every row of the result is a combination of rows of the right factor."""
        builder, batch_rank = self.builder, len(self.batch_shape)
        zero = self.lowering.constant_element(0, self.element_type)

        def compute_row(position: list) -> None:
            builder.loop_nest(self.column_shape, lambda column: result.store(builder, zero, [*position, *column]))

            def add_row(inner_indices: list) -> None:
                factor = self._lhs(position[:batch_rank], position[batch_rank:], inner_indices)

                def add_element(column: list) -> None:
                    total = result.element(builder, [*position, *column])
                    total = self._multiply_add(total, factor, self._rhs(position[:batch_rank], inner_indices, column))
                    result.store(builder, total, [*position, *column])

                builder.loop_nest(self.column_shape, add_element)

            builder.loop_nest(self.inner_shape, add_row)

        time_per_row = sizes.columns * sizes.inner * self._time_per_product()
        self.lowering.parallel.loop_nest([*self.batch_shape, *self.row_shape], compute_row, time_per_row)

    # -- matrices in memory -----------------------------------------------------------

    def _suits_kernel(self, sizes: ProductSizes) -> bool:
        has_contiguous_rows = isinstance(self.rhs, BufferTensor) and _has_unit_stride(self.rhs, self.column_shape, 0)
        return sizes.uses_kernel(self.element_type) and (has_contiguous_rows or sizes.rows >= ROWS_FOR_COPY.value)

    def _multiply_with_kernel(self, result: BufferTensor, sizes: ProductSizes) -> None:
        builder, lowering = self.builder, self.lowering
        rows, columns, inner = sizes.rows, sizes.columns, sizes.inner
        shapes = (rows, inner), (inner, columns), (rows, columns)
        lhs, rhs, target = (
            lowering.reshaped(lowering.materialize(tensor), [*self.batch_shape, *shape])
            for tensor, shape in zip((self.lhs, self.rhs, result), shapes)
        )

        def multiply(batch: list) -> None:
            lhs_matrix, rhs_matrix, product = (
                _matrix_at(builder, tensor, [*batch, 0, 0], tensor.shape[-2:]) for tensor in (lhs, rhs, target)
            )
            if rhs_matrix.strides[1] == 1:
                matrix_kernel.multiply(lowering, lhs_matrix, rhs_matrix, product)
                return
            storage = lowering.scratch(inner * columns * self.element_type.byte_size)
            copy = BufferTensor(storage, [inner, columns], self.element_type)
            lowering.evaluate([(rhs_matrix, copy)])
            matrix_kernel.multiply(lowering, lhs_matrix, copy, product)
            storage.unpin()

        lowering.parallel.loop_nest(self.batch_shape, multiply, sizes.time(self.element_type), unroll=False)

    def _multiply_with_blas(self, result: BufferTensor, sizes: ProductSizes) -> None:
        """``gemm`` on the transposed problem, because BLAS stores matrices by column."""
        builder, rows, columns, inner = self.builder, sizes.rows, sizes.columns, sizes.inner
        lhs, (lhs_order, lhs_stride) = self._as_matrices(self.lhs, rows, inner)
        rhs, (rhs_order, rhs_stride) = self._as_matrices(self.rhs, inner, columns)
        target = result.with_shape([*self.batch_shape, rows, columns])
        prefix = BLAS_PREFIXES[self.element_type.mlir_name]
        one, zero = (builder.module.number_reference(value, self.element_type) for value in (1, 0))

        def multiply_block(batch: list, first_row: Index, row_count: Index, first_column: Index, column_count: Index):
            starts = [first_row, 0], [0, first_column], [first_row, first_column]
            pointers = [
                tensor.pointer_to(builder, tensor.position(builder, [*batch, *start]))
                for tensor, start in zip((lhs, rhs, target), starts)
            ]
            call_fortran(
                self.lowering, f"{prefix}gemm", rhs_order, lhs_order, column_count, row_count, inner,
                one, pointers[1], rhs_stride, pointers[0], lhs_stride, zero, pointers[2], columns,
            )  # fmt: skip

        parallel = self.lowering.parallel
        time = sizes.time(self.element_type)
        batch_size = element_count(self.batch_shape)
        if parallel.has_enough_iterations(batch_size, batch_size * time):
            parallel.loop_nest(self.batch_shape, lambda batch: multiply_block(batch, 0, rows, 0, columns), time)
            return
        # Blocks of the result that are almost square need the smallest parts of the factors.
        edge = (rows * columns / max(1, parallel.chunk_count(batch_size * time) / batch_size)) ** 0.5
        block_shape = [min(size, max(1, round(size / max(1, round(size / edge))))) for size in (rows, columns)]
        division = Division.into_blocks(
            [*self.batch_shape, rows, columns], [*[1] * len(self.batch_shape), *block_shape]
        )

        def multiply_chunk(chunk: Index) -> None:
            starts, sizes = division.ranges(builder, chunk)
            multiply_block(starts[:-2], starts[-2], sizes[-2], starts[-1], sizes[-1])

        parallel.for_chunks(division.chunk_count, multiply_chunk, batch_size * time)

    def _as_matrices(self, tensor: Tensor, rows: int, columns: int) -> tuple[BufferTensor, tuple[str, int]]:
        """The factor and its layout; it is copied if necessary."""
        shape = [*self.batch_shape, rows, columns]
        buffer = self.lowering.materialize(tensor)
        matrices = reshape_view(buffer, shape)
        if isinstance(matrices, BufferTensor) and (layout := _blas_layout(matrices)) is not None:
            return matrices, layout
        return self.lowering.copy(buffer).with_shape(shape), ("N", max(1, columns))


def _blas_layout(matrices: BufferTensor) -> tuple[str, int] | None:
    """(transposition flag, leading dimension) of row-major data seen as a transposed matrix."""
    rows, columns = matrices.shape[-2:]
    row_stride, column_stride = matrices.strides[-2:]
    if column_stride == 1 and row_stride >= columns:
        return "N", row_stride
    if row_stride == 1 and column_stride >= rows:
        return "T", column_stride
    return None


def _has_simd_elements(tensor: Tensor, dimensions: Sequence[int], trailing_dimensions: int) -> bool:
    """Whether the last one of these dimensions consists of enough elements that are next to each other in memory."""
    size = next((size for size in reversed(dimensions) if size != 1), 1)
    return size >= ELEMENTS_FOR_SIMD.value and _has_unit_stride(tensor, dimensions, trailing_dimensions)


def _innermost_axis(tensor: Tensor, dimensions: Sequence[int], trailing_dimensions: int) -> int | None:
    """The last one of ``dimensions`` (followed by others) that consists of several elements."""
    end = tensor.rank - trailing_dimensions
    return max((axis for axis in range(end - len(dimensions), end) if tensor.shape[axis] != 1), default=None)


def _distance(tensor: Tensor, dimensions: Sequence[int], trailing_dimensions: int) -> int:
    """How far successive elements along ``dimensions`` (followed by others) will be away from each other in memory."""
    axis = _innermost_axis(tensor, dimensions, trailing_dimensions)
    if isinstance(tensor, BufferTensor) and axis is not None:
        return abs(tensor.strides[axis])
    return element_count(tensor.shape[tensor.rank - trailing_dimensions :])


def _has_unit_stride(tensor: Tensor, dimensions: Sequence[int], trailing_dimensions: int) -> bool:
    """Whether stepping through ``dimensions`` (followed by others) reads consecutive memory."""
    axis = _innermost_axis(tensor, dimensions, trailing_dimensions)
    if axis is None:
        return True
    if isinstance(tensor, BufferTensor):
        return tensor.strides[axis] == 1
    # Deferred computations may also use the same number again and again.
    buffers = [operand for operand in aligned_graph([tensor]) if isinstance(operand, BufferTensor)]
    return all(buffer.strides[axis] <= 1 for buffer in buffers if buffer.shape == tensor.shape)
