"""Factorizations of large matrices by several threads.

The columns of a matrix are divided into blocks.  Each step factorizes one of
them and applies the result to all columns behind it, which the threads do at
the same time.  One of them begins with the next block and factorizes it as soon
as it is up to date, so that the others rarely have to wait for this.

Routines of SciPy's library do the actual work, each call in a single thread.
Therefore it does not matter whether the library could use threads itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ...constants import constant
from ...element_types import INT32, ElementType
from ..ir_builder import FunctionBuilder, Index, Value
from ..tensors import BufferTensor, store_element
from .blas import call_fortran

if TYPE_CHECKING:
    from .lapack import LibrarySolver

SMALLEST_DIVIDED_MATRIX = constant(
    "large_matrices.smallest_divided_matrix",
    96,
    (8, 4096),
    "rows or columns from which on several threads factorize a matrix",
)
# With narrow blocks, threads wait less for each other.  With wide ones, fewer data are transferred from the memory.
BLOCKS_PER_MATRIX = constant(
    "large_matrices.blocks_per_matrix", 48, (2, 512), "blocks into which the columns of a matrix are divided"
)
SMALLEST_BLOCK = constant("large_matrices.smallest_block", 24, (8, 256), "columns of a block at least", multiple_of=8)
LARGEST_BLOCK = constant("large_matrices.largest_block", 128, (8, 1024), "columns of a block at most", multiple_of=8)
BLOCK_UNIT = 8  # divisible by the number of elements in any SIMD register
ROW_EXCHANGES_TIME_SHARE = constant(
    "large_matrices.row_exchanges_time_share",
    0.1,
    (0, 1),
    "of the time for an LU decomposition that its last row exchanges take",
)


def block_size(size: int) -> int:
    """Number of columns in a block if this many have to be factorized."""
    units = round(size / BLOCKS_PER_MATRIX.value / BLOCK_UNIT)
    return min(max(SMALLEST_BLOCK.value, units * BLOCK_UNIT), LARGEST_BLOCK.value)


def _address(builder: FunctionBuilder, array: Value, element_type: ElementType, position: Index) -> Value:
    return builder.element_pointer(array, "i8", builder.index_multiply(position, element_type.byte_size))


class DividedMatrix:
    """One of the matrices of a solver, in the order of Fortran: neighbors belong to the same column."""

    def __init__(self, call: LibrarySolver, tensor: BufferTensor, size: int | None = None):
        """There are ``size`` factorized columns; otherwise as many as possible."""
        self.call, self.builder = call, call.builder
        self.rows, self.columns = tensor.shape[-2:]
        self.address, self.leading = call.pointer(tensor), max(1, self.rows)
        self.size = min(self.rows, self.columns) if size is None else size
        self.block = block_size(self.size)
        self.step_count = -(-self.size // self.block)
        self.block_count = -(-self.columns // self.block)
        self.time_per_step = call.time_per_problem / self.step_count

    def at(self, row: Index, column: Index) -> Value:
        """Address of an element."""
        position = self.builder.index_add(row, self.builder.index_multiply(column, self.leading))
        return _address(self.builder, self.address, self.call.element_type, position)

    def apply(self, name: str, *arguments: str | Index) -> None:
        """Call a routine of the library."""
        call_fortran(self.call.lowering, self.call.routine(name), *arguments)

    def subtract_product(
        self, transpositions: str, rows: Index, columns: Index, terms: Index, first: Value, second: Value, target: Value
    ) -> None:
        one, minus_one, leading = self.call.number(1), self.call.number(-1), self.leading
        sizes = rows, columns, terms
        self.apply("gemm", *transpositions, *sizes, minus_one, first, leading, second, leading, one, target, leading)

    def from_block(self, first: Index) -> Index:
        """Number of factorized columns in the block that begins here."""
        return self.builder.index_min(self.builder.index_subtract(self.size, first), self.block)

    def for_steps(self, count: Index, body: Callable[[Index], None]) -> None:
        """Execute ``body(first)`` for the first column of one block after the other."""
        self.builder.loop(count, lambda step: body(self.builder.index_multiply(step, self.block)), unroll=False)

    def for_columns(self, first: Index, body: Callable[[Index, Index], None], time: float) -> None:
        """Let the threads execute ``body(column, count)`` for blocks of all columns from ``first`` on."""
        builder = self.builder
        remaining = builder.index_subtract(self.columns, first)

        def execute(chunk: Index) -> None:
            offset = builder.index_multiply(chunk, self.block)
            count = builder.index_min(builder.index_subtract(remaining, offset), self.block)
            body(builder.index_add(first, offset), count)

        used_count = builder.index_divide(builder.index_add(remaining, self.block - 1), self.block)
        self.call.lowering.parallel.for_chunks(self.block_count, execute, time, used_count=used_count)

    def factorize_blocks(
        self,
        factorize: Callable[[Index], None],
        update: Callable[[Index, Index, Index], None],
        prepare_update: Callable[[Index], None] = lambda first: None,
    ) -> None:
        """Execute all steps.

        ``factorize(first)`` works on the block that begins with this column, and
        ``update(first, column, count)`` applies the result to some of the columns behind it.
        """  # fmt: skip
        builder = self.builder

        def step(first: Index) -> None:
            following = builder.index_add(first, self.block)

            def update_block(column: Index, count: Index) -> None:
                update(first, column, count)
                is_next = builder.icmp("eq", column, following)
                is_factorized = builder.icmp("slt", column, self.size)
                builder.when(builder.binary("and", is_next, is_factorized), lambda: factorize(column))

            prepare_update(first)
            self.for_columns(following, update_block, self.time_per_step)

        factorize(0)
        self.for_steps(min(self.step_count, self.block_count - 1), step)


class FailureReport:
    """The error code of a factorization: the number of the first column where it has failed, beginning with 1."""

    def __init__(self, call: LibrarySolver, info: BufferTensor):
        self.builder, self.address = call.builder, call.pointer(info)
        self.builder.store(Value("i32", "0"), self.address, INT32.byte_size)

    def add(self, info: Value, first: Index) -> None:
        """Consider the error code of a block."""
        builder = self.builder
        failure, previous = (builder.load("i32", address, INT32.byte_size) for address in (info, self.address))
        has_failed = builder.icmp("ne", builder.cast("sext", failure, "i64"), 0)
        is_first = builder.icmp("eq", builder.cast("sext", previous, "i64"), 0)
        column = builder.binary("add", failure, builder.cast("trunc", builder.index_as_value(first), "i32"))
        builder.when(
            builder.binary("and", has_failed, is_first),
            lambda: builder.store(column, self.address, INT32.byte_size),
        )


def factorize_lu(call: LibrarySolver, matrix: BufferTensor, pivots: BufferTensor, info: BufferTensor) -> None:
    """LU decomposition with exchanges of rows (``getrf``)."""
    a, builder, report = DividedMatrix(call, matrix), call.builder, FailureReport(call, info)
    pivot_address = call.pointer(pivots)

    def pivot(position: Index) -> Value:
        return _address(builder, pivot_address, INT32, position)

    def exchange_rows(first: Index, column: Index, count: Index) -> None:
        """Exchange rows of other columns like in the block that begins at ``first``."""
        a.apply("laswp", count, a.at(first, column), a.leading, 1, a.from_block(first), pivot(first), 1)

    def factorize(first: Index) -> None:
        block_info = builder.variable(INT32.byte_size)
        rows = builder.index_subtract(a.rows, first)
        columns = builder.index_min(builder.index_subtract(a.columns, first), a.block)
        a.apply("getrf", rows, columns, a.at(first, first), a.leading, pivot(first), block_info)
        report.add(block_info, first)

    def update(first: Index, column: Index, count: Index) -> None:
        exchange_rows(first, column, count)
        size, diagonal, target = a.from_block(first), a.at(first, first), a.at(first, column)
        a.apply("trsm", *"LLNU", size, count, call.number(1), diagonal, a.leading, target, a.leading)
        below = builder.index_add(first, size)
        rows = builder.index_subtract(a.rows, below)
        a.subtract_product("NN", rows, count, size, a.at(below, first), target, a.at(below, column))

    a.factorize_blocks(factorize, update)

    def exchange_later(step: Index) -> None:
        column = builder.index_multiply(step, a.block)
        later_steps = builder.index_subtract(a.step_count - 1, step)
        following = builder.index_add(column, a.block)
        a.for_steps(later_steps, lambda offset: exchange_rows(builder.index_add(following, offset), column, a.block))

    if a.step_count > 1:
        time = ROW_EXCHANGES_TIME_SHARE.value * call.time_per_problem
        call.lowering.parallel.for_chunks(a.step_count - 1, exchange_later, time)

    def count_from_first_row(position: Index) -> None:
        """So far, the numbers of rows are relative to the block."""
        first = builder.index_multiply(builder.index_divide(position, a.block), a.block)
        offset = builder.cast("trunc", builder.index_as_value(first), "i32")
        row = builder.load("i32", pivot(position), INT32.byte_size)
        builder.store(builder.binary("add", row, offset), pivot(position), INT32.byte_size)

    builder.loop(a.size, count_from_first_row)


def factorize_cholesky(call: LibrarySolver, matrix: BufferTensor, info: BufferTensor) -> None:
    """Cholesky factorization (``potrf``) of the upper triangle."""
    a, builder, report = DividedMatrix(call, matrix), call.builder, FailureReport(call, info)

    def factorize(first: Index) -> None:
        block_info = builder.variable(INT32.byte_size)
        a.apply("potrf", "U", a.from_block(first), a.at(first, first), a.leading, block_info)
        report.add(block_info, first)

    def solve_rows(first: Index) -> None:
        """All updates need the whole rows of the block."""

        def solve(column: Index, count: Index) -> None:
            diagonal, target = a.at(first, first), a.at(first, column)
            a.apply("trsm", *"LUCN", a.block, count, call.number(1), diagonal, a.leading, target, a.leading)

        a.for_columns(builder.index_add(first, a.block), solve, a.time_per_step * a.block / a.size)

    def update(first: Index, column: Index, count: Index) -> None:
        following = builder.index_add(first, a.block)
        rows = builder.index_subtract(builder.index_add(column, count), following)
        left, right = a.at(first, following), a.at(first, column)
        a.subtract_product("CN", rows, count, a.block, left, right, a.at(following, column))

    a.factorize_blocks(factorize, update, prepare_update=solve_rows)


class Reflections:
    """The product of the Householder reflections that a QR decomposition consists of.

    For every block of them there is a triangular matrix, with which they can be applied at once.
    """

    def __init__(self, call: LibrarySolver, vectors: BufferTensor, factors: BufferTensor):
        self.call, self.builder = call, call.builder
        self.vectors = DividedMatrix(call, vectors, size=factors.shape[-1])
        self.factors = call.pointer(factors)
        self.block = self.vectors.block
        self.triangles = call.lowering.scratch(self.block * self.vectors.size * call.element_type.byte_size)

    def factor(self, first: Index) -> Value:
        return _address(self.builder, self.factors, self.call.element_type, first)

    def _triangle(self, first: Index) -> Value:
        position = self.builder.index_multiply(first, self.block)
        return _address(self.builder, self.triangles.pointer, self.call.element_type, position)

    def prepare(self, first: Index) -> None:
        """Calculate the triangular matrix for the block that begins here."""
        v = self.vectors
        rows, vectors = self.builder.index_subtract(v.rows, first), v.at(first, first)
        size, triangle = v.from_block(first), self._triangle(first)
        v.apply("larft", *"FC", rows, size, vectors, v.leading, self.factor(first), triangle, self.block)

    def apply(self, first: Index, target: DividedMatrix, column: Index, count: Index, is_inverse: bool) -> None:
        """Multiply some columns of a matrix by the product of the reflections of a block."""
        v, transposed = self.vectors, "C" if self.call.element_type.is_complex else "T"
        rows, size = self.builder.index_subtract(v.rows, first), v.from_block(first)
        workspace = self.call.lowering.scratch(target.block * self.block * self.call.element_type.byte_size)
        v.apply(
            "larfb", "L", transposed if is_inverse else "N", *"FC", rows, count, size,
            v.at(first, first), v.leading, self._triangle(first), self.block,
            target.at(first, column), target.leading, workspace.pointer, target.block,
        )  # fmt: skip
        workspace.unpin()

    def release(self) -> None:
        self.triangles.unpin()


def factorize_qr(call: LibrarySolver, matrix: BufferTensor, factors: BufferTensor) -> None:
    """QR decomposition (``geqrf``)."""
    reflections = Reflections(call, matrix, factors)
    a, builder = reflections.vectors, call.builder

    def factorize(first: Index) -> None:
        workspace = call.lowering.scratch(a.block**2 * call.element_type.byte_size)
        block_info = builder.variable(INT32.byte_size)
        rows = builder.index_subtract(a.rows, first)
        columns = builder.index_min(builder.index_subtract(a.columns, first), a.block)
        factors_of_block = reflections.factor(first)
        a.apply(
            "geqrf", rows, columns, a.at(first, first), a.leading, factors_of_block,
            workspace.pointer, a.block**2, block_info,
        )  # fmt: skip
        workspace.unpin()
        reflections.prepare(first)

    def update(first: Index, column: Index, count: Index) -> None:
        reflections.apply(first, a, column, count, is_inverse=True)

    a.factorize_blocks(factorize, update)
    reflections.release()


def multiply_reflections(
    call: LibrarySolver, vectors: BufferTensor, factors: BufferTensor, result: BufferTensor
) -> None:
    """The first columns of the orthogonal matrix of a QR decomposition (``orgqr``)."""
    reflections, q, builder = Reflections(call, vectors, factors), DividedMatrix(call, result), call.builder
    v, element_type = reflections.vectors, call.element_type

    def compute(column: Index, count: Index) -> None:
        def set_to_identity(position: Index) -> None:
            this_column = builder.index_add(column, position)
            builder.memory_set(q.at(0, this_column), 0, q.rows * element_type.byte_size)
            store_element(
                builder, element_type, call.lowering.constant_element(1, element_type), q.at(this_column, this_column)
            )

        builder.loop(count, set_to_identity, unroll=False)
        # A reflection does not change the columns of the identity matrix in front of its own one.
        last_column = builder.index_subtract(builder.index_add(column, count), 1)
        last_step = builder.index_min(builder.index_divide(last_column, v.block), v.step_count - 1)

        def apply(step: Index) -> None:
            first = builder.index_multiply(builder.index_subtract(last_step, step), v.block)
            reflections.apply(first, q, column, count, is_inverse=False)

        builder.loop(builder.index_add(last_step, 1), apply, unroll=False)

    def prepare(step: Index) -> None:
        reflections.prepare(builder.index_multiply(step, v.block))

    call.lowering.parallel.for_chunks(v.step_count, prepare, v.time_per_step)
    q.for_columns(0, compute, call.time_per_problem)
    reflections.release()
