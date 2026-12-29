"""QR decompositions of small matrices by means of Householder reflections.

A reflection ``1 - factor * v * conjugate(transpose(v))`` maps what remains of a
column to a multiple of the first unit vector.  The unitary matrix Q is the
product of the reflections for all columns.  As in LAPACK, the elements of ``v``
take the places below the diagonal of R, except for the first one, which is 1.
The signs are those of LAPACK, too.

Like other functions for small matrices, these can treat several matrices at the
same time, whose elements alternate in memory.  For a single one, SIMD registers
contain neighboring elements of a column.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ..ir_builder import FunctionBuilder, Index, Value
from ..math_functions import call_intrinsic
from ..tensors import BufferTensor, Element, InterleavedTensor, Storage, select
from .small_matrices import Arithmetic, Variable


def _column(
    builder: FunctionBuilder, matrix: InterleavedTensor, number: Index, others: Iterable[InterleavedTensor] = ()
) -> InterleavedTensor:
    """One column of each matrix; ``others`` have been obtained in the same way and are different ones."""
    # LLVM only uses SIMD registers for short loops if it is certain that columns do not overlap.  The statement about
    # this refers to the name of a pointer, so the column needs a new one.
    pointer = builder.emit("ptr", f"getelementptr i8, {matrix.address(builder, [0, number])}, i64 0")
    builder.declare_distinct(pointer, [other.storage.pointer for other in others])
    shape, strides = [matrix.shape[0], matrix.lanes], [matrix.strides[0], 1]
    return InterleavedTensor(BufferTensor(Storage(pointer, 0), shape, matrix.element_type, 0, strides))


class _Reflection:
    """A reflection that changes the elements of columns from a certain row on."""

    def __init__(self, arithmetic: Arithmetic, vector: InterleavedTensor, row: Index):
        self.arithmetic, self.builder, self.vector, self.row = arithmetic, arithmetic.builder, vector, row

    def for_each_row_below(self, body: Callable[[Index], None]) -> None:
        builder, row_count = self.builder, self.vector.shape[0]
        first, count = builder.index_add(self.row, 1), builder.index_subtract(row_count - 1, self.row)
        builder.loop(count, lambda offset: body(builder.index_add(first, offset)))

    def apply(
        self, target: InterleavedTensor, first_column: Index, factor: Element, is_conjugate: bool = False
    ) -> None:
        """Multiply the columns of a matrix from the first one on by the reflection, or by its complex conjugate."""
        builder, column_count = self.builder, self.builder.index_subtract(target.shape[1], first_column)

        def visit(offset: Index) -> None:
            column = _column(builder, target, builder.index_add(first_column, offset), [self.vector])
            self._apply_to_column(column, factor, is_conjugate)

        builder.loop(column_count, visit)

    def _apply_to_column(self, column: InterleavedTensor, factor: Element, is_conjugate: bool) -> None:
        arithmetic, builder, vector = self.arithmetic, self.builder, self.vector
        first = column.element(builder, [self.row])
        projection = Variable(builder, column.element_type, first)

        def add_product(row: Index) -> None:
            element = vector.element(builder, [row])
            multiplier = element if is_conjugate else arithmetic.conjugate(element)
            projection.set(arithmetic.add_product(projection.get(), multiplier, column.element(builder, [row])))

        with arithmetic.sums_in_any_order():
            self.for_each_row_below(add_product)
        multiple = arithmetic.multiply(projection.get(), factor)
        column.store(builder, arithmetic.subtract(first, multiple), [self.row])

        def subtract_multiple(row: Index) -> None:
            element = vector.element(builder, [row])
            multiplier = arithmetic.conjugate(element) if is_conjugate else element
            difference = arithmetic.subtract_product(column.element(builder, [row]), multiplier, multiple)
            column.store(builder, difference, [row])

        self.for_each_row_below(subtract_multiple)

    def find(self) -> Element:
        """Replace a column by the reflection that makes its elements below the current row vanish.

        The current row receives the only remaining element, which is a real
        number.  Returns the factor of the reflection.
        """
        arithmetic, builder, vector = self.arithmetic, self.builder, self.vector
        real = Arithmetic(builder, arithmetic.element_type.real, arithmetic.lanes)
        zero, pivot = real.real_constant(0), vector.element(builder, [self.row])
        real_pivot, *imaginary_pivot = arithmetic.parts(pivot)

        def for_each_vanishing_number(body: Callable[[Value], None]) -> None:
            for part in imaginary_pivot:
                body(part)

            def visit(row: Index) -> None:
                for part in arithmetic.parts(vector.element(builder, [row])):
                    body(part)

            self.for_each_row_below(visit)

        # Numbers without a sign have the same order as integers with the same bits, but NaN is larger than all others.
        largest = Variable(builder, real.integer_type, real.bits(zero))

        def compare(number: Value) -> None:
            largest.set(call_intrinsic(builder, "smax", largest.get(), real.bits(real.magnitude(number))))

        for_each_vanishing_number(compare)
        is_finished = builder.fcmp("oeq", real.from_bits(largest.get()), zero)  # without any reflection
        compare(real_pivot)
        scale, inverse_scale = _scales(real, largest.get())
        squares = Variable(builder, real.element_type, zero)

        def add_square(number: Value) -> None:
            scaled = real.multiply(number, scale)
            squares.set(real.add_product(squares.get(), scaled, scaled))

        with real.sums_in_any_order():
            for_each_vanishing_number(add_square)
        add_square(real_pivot)
        length = call_intrinsic(builder, "sqrt", squares.get())
        # The sign that differs from that of the pivot avoids a difference of similar numbers.
        negative_pivot = builder.negate(real_pivot)
        remaining = call_intrinsic(builder, "copysign", length, negative_pivot)

        def scaled(element: Element) -> Element:
            return arithmetic.map_parts(lambda part: real.multiply(part, scale), element)

        nothing = arithmetic.from_real(zero)
        difference = arithmetic.subtract(arithmetic.from_real(remaining), scaled(pivot))
        factor = arithmetic.map_parts(lambda part: real.divide(part, remaining), difference)
        inverse = select(builder, is_finished, nothing, arithmetic.inverse(difference))
        result = select(builder, is_finished, pivot, arithmetic.from_real(real.multiply(remaining, inverse_scale)))
        vector.store(builder, result, [self.row])

        def normalize(row: Index) -> None:
            element = arithmetic.multiply(scaled(vector.element(builder, [row])), inverse)
            vector.store(builder, arithmetic.subtract(nothing, element), [row])

        self.for_each_row_below(normalize)
        return select(builder, is_finished, nothing, factor)


def _scales(real: Arithmetic, largest_bits: Value) -> tuple[Value, Value]:
    """A factor that turns the largest number into one between 2 and 4, and the inverse of the factor.

    Squares of the products neither overflow nor become too small.  Powers of
    two do not cause any rounding errors.
    """
    builder, smallest = real.builder, float(np.finfo(real.element_type.dtype).tiny)
    # The exponent is the only part of a power of two, and of infinity, whose bits are not zero.
    infinity, first_exponent = (real.bits(real.real_constant(number)) for number in (np.inf, smallest))
    limit = real.bits(real.real_constant(2 * smallest))  # otherwise the inverse factor would be too small
    exponent = builder.binary("and", call_intrinsic(builder, "smax", largest_bits, limit), infinity)
    return (
        real.from_bits(builder.binary("sub", infinity, exponent)),
        real.from_bits(builder.binary("sub", exponent, first_exponent)),
    )


def factorize_qr(builder: FunctionBuilder, matrix: InterleavedTensor, factors: InterleavedTensor) -> None:
    """Replace a matrix by R and the vectors of the reflections (``geqrf``)."""
    arithmetic = Arithmetic(builder, matrix.element_type, matrix.lanes)

    def eliminate(step: Index) -> None:
        reflection = _Reflection(arithmetic, _column(builder, matrix, step), step)
        factor = reflection.find()
        factors.store(builder, factor, [step])
        reflection.apply(matrix, builder.index_add(step, 1), arithmetic.conjugate(factor))

    builder.loop(min(matrix.shape), eliminate)


def multiply_reflections(builder: FunctionBuilder, matrix: InterleavedTensor, factors: InterleavedTensor) -> None:
    """Replace the vectors of some reflections by the first columns of the product of all reflections (``orgqr``)."""
    (rows, columns), (count,) = matrix.shape, factors.shape
    arithmetic = Arithmetic(builder, matrix.element_type, matrix.lanes)
    zero, one = (arithmetic.from_real(arithmetic.real_constant(number)) for number in (0, 1))

    def clear(column: Index, row_count: Index) -> None:
        builder.loop(row_count, lambda row: matrix.store(builder, zero, [row, column]))

    def initialize(offset: Index) -> None:
        """Columns without a reflection are those of a unit matrix at first."""
        column = builder.index_add(count, offset)
        clear(column, rows)
        matrix.store(builder, one, [column, column])

    def multiply(position: Index) -> None:
        number = builder.index_subtract(count - 1, position)
        vector, factor = _column(builder, matrix, number), factors.element(builder, [number])
        reflection = _Reflection(arithmetic, vector, number)
        reflection.apply(matrix, builder.index_add(number, 1), factor)
        # The current column is that of a unit matrix, too, except that its elements are those of the vector.
        clear(number, number)
        vector.store(builder, arithmetic.subtract(one, factor), [number])

        def finish(row: Index) -> None:
            element = arithmetic.multiply(vector.element(builder, [row]), factor)
            vector.store(builder, arithmetic.subtract(zero, element), [row])

        reflection.for_each_row_below(finish)

    builder.loop(columns - count, initialize)
    builder.loop(count, multiply)


def apply_reflections(
    builder: FunctionBuilder,
    vectors: InterleavedTensor,
    factors: InterleavedTensor,
    target: InterleavedTensor,
    is_left: bool,
    is_transposed: bool,
) -> None:
    """Multiply a matrix C by the product Q of some reflections, or by its conjugate transpose (``ormqr``).

    ``is_left`` tells whether Q is the left factor.  Otherwise, the transposed product is calculated:
    transpose(C Q) = transpose(Q) transpose(C).
    """
    (count,), arithmetic = factors.shape, Arithmetic(builder, target.element_type, target.lanes)
    columns = target if is_left else target.transposed()

    def apply(position: Index) -> None:
        number = builder.index_subtract(count - 1, position) if is_left != is_transposed else position
        factor = factors.element(builder, [number])
        reflection = _Reflection(arithmetic, _column(builder, vectors, number), number)
        reflection.apply(
            columns, 0, arithmetic.conjugate(factor) if is_transposed else factor, is_conjugate=not is_left
        )

    builder.loop(count, apply)
