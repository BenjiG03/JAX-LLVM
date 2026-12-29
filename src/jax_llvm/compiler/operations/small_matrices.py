"""Factorizations of small matrices.

For small matrices, the overhead of LAPACK is larger than the computation, and
threads that call it at the same time have to wait for each other.  The
functions here generate loops instead.  Like LAPACK they overwrite their
operands; ``info`` receives the number of the first column that failed, or zero.
Matrices can be stored by rows or by columns, but loops over the elements of a
row are the innermost ones where possible because JAX stores arrays by rows.

If the elements of several matrices alternate in memory, all of these matrices
are factorized at the same time: every number is a SIMD register then.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext

from ...element_types import INT32, INT64, ElementType
from ..ir_builder import FunctionBuilder, Index, Value
from ..llvm_module import register_type
from ..math_functions import PURE
from ..tensors import (
    BufferTensor,
    ComplexValue,
    Element,
    InterleavedTensor,
    Storage,
    load_element,
    select,
    store_element,
)
from .data_movement import index_to_element
from .elementwise import emit_elementwise


class Arithmetic:
    """Operations on real or complex elements, or on SIMD registers with real ones."""

    def __init__(self, builder: FunctionBuilder, element_type: ElementType, lanes: int = 1):
        self.builder = builder
        self.element_type = element_type
        self.lanes = lanes
        # Conditions for elements need no conversion if they select integers of the same size.
        self.integer_type = INT64 if element_type.component_bytes == 8 else INT32

    def _emit(self, name: str, *elements: Element) -> Element:
        types = [self.element_type] * len(elements)
        return emit_elementwise(self.builder, f"stablehlo.{name}", elements, types, self.element_type)

    def add_product(self, augend: Element, first: Element, second: Element) -> Element:
        return self._emit("add", augend, self._emit("multiply", first, second))

    def subtract_product(self, minuend: Element, first: Element, second: Element) -> Element:
        return self._emit("subtract", minuend, self._emit("multiply", first, second))

    def subtract(self, minuend: Element, subtrahend: Element) -> Element:
        return self._emit("subtract", minuend, subtrahend)

    def multiply(self, first: Element, second: Element) -> Element:
        return self._emit("multiply", first, second)

    def divide(self, dividend: Element, divisor: Element) -> Element:
        return self._emit("divide", dividend, divisor)

    def inverse(self, element: Element) -> Element:
        return self.divide(self.from_real(self.real_constant(1)), element)

    def conjugate(self, element: Element) -> Element:
        if not isinstance(element, ComplexValue):
            return element
        return ComplexValue(element.real, self.builder.negate(element.imag))

    def parts(self, element: Element) -> list[Value]:
        """The real numbers that an element consists of."""
        return [element.real, element.imag] if isinstance(element, ComplexValue) else [element]

    def map_parts(self, function: Callable[[Value], Value], element: Element) -> Element:
        parts = [function(part) for part in self.parts(element)]
        return ComplexValue(*parts) if self.element_type.is_complex else parts[0]

    def magnitude(self, element: Element) -> Value:
        """The absolute value, or a measure for the size of a complex number as in LAPACK."""
        real = self.element_type.real
        sizes = [emit_elementwise(self.builder, "stablehlo.abs", [p], [real], real) for p in self.parts(element)]
        return sizes[0] if len(sizes) == 1 else self.builder.binary("fadd", *sizes)

    def bits(self, number: Value) -> Value:
        """The integer that consists of the same bits as a real number."""
        return self.builder.cast("bitcast", number, register_type(self.integer_type.llvm, self.lanes))

    def from_bits(self, integer: Value) -> Value:
        return self.builder.cast("bitcast", integer, register_type(self.element_type.llvm, self.lanes))

    def sums_in_any_order(self) -> AbstractContextManager:
        """Lets LLVM collect parts of a sum in a SIMD register, unless it contains several sums already."""
        return self.builder.extra_float_flags("reassoc") if self.lanes == 1 else nullcontext()

    def real_constant(self, number: float) -> Value:
        return self.builder.repeat(self.builder.constant(number, self.element_type.real), self.lanes)

    def from_real(self, element: Value) -> Element:
        return ComplexValue(element, self.real_constant(0)) if self.element_type.is_complex else element

    def number_of(self, index: Index) -> Value:
        """The number of a row or column according to LAPACK, which counts from one."""
        number = index_to_element(self.builder, self.builder.index_add(index, 1), self.integer_type)
        assert isinstance(number, Value)
        return self.builder.repeat(number, self.lanes)


class Variable:
    """A mutable scalar or SIMD register."""

    def __init__(self, builder: FunctionBuilder, element_type: ElementType, initial: Element):
        self.builder, self.element_type = builder, element_type
        self.lanes = 1 if isinstance(initial, ComplexValue) else initial.lanes
        self.pointer = builder.variable(element_type.byte_size * self.lanes)
        self.set(initial)

    def get(self) -> Element:
        return load_element(self.builder, self.element_type, self.pointer, self.lanes)

    def set(self, value: Element) -> None:
        store_element(self.builder, self.element_type, value, self.pointer)

    def set_if(self, condition: Value, value: Element) -> None:
        self.set(select(self.builder, condition, value, self.get()))


def _temporary_row(builder: FunctionBuilder, matrix: InterleavedTensor) -> InterleavedTensor:
    shape, element_type = (matrix.shape[1], matrix.lanes), matrix.element_type
    byte_size = shape[0] * shape[1] * element_type.byte_size
    return InterleavedTensor(BufferTensor(Storage(builder.alloca(byte_size), byte_size), shape, element_type))


def _store_number(builder: FunctionBuilder, number: Value, array: InterleavedTensor, indices: list[Index]) -> None:
    array.store(builder, builder.cast("trunc", number, register_type("i32", number.lanes)), indices)


class _Failure:
    """The number of the first column for which a factorization was impossible, or zero."""

    def __init__(self, arithmetic: Arithmetic):
        self.arithmetic, self.nothing = arithmetic, arithmetic.number_of(-1)
        self.number = Variable(arithmetic.builder, arithmetic.integer_type, self.nothing)

    def record(self, has_failed: Value, column: Index) -> None:
        builder = self.arithmetic.builder
        is_first = builder.binary("and", has_failed, builder.icmp("eq", self.number.get(), self.nothing))
        self.number.set_if(is_first, self.arithmetic.number_of(column))


def factorize_lu(
    builder: FunctionBuilder, matrix: InterleavedTensor, pivots: InterleavedTensor, info: InterleavedTensor
) -> None:
    """LU decomposition that exchanges rows to divide by the largest possible elements (``getrf``)."""
    rows, columns = matrix.shape
    arithmetic = Arithmetic(builder, matrix.element_type, matrix.lanes)
    # A separate copy of the current row tells LLVM that updates of other rows do not modify it.
    pivot_elements = _temporary_row(builder, matrix)
    one, failure = arithmetic.from_real(arithmetic.real_constant(1)), _Failure(arithmetic)
    exchange_rows = _exchange_rows if matrix.lanes == 1 else _exchange_different_rows

    def eliminate(step: Index) -> None:
        first_below = builder.index_add(step, 1)
        rows_below = builder.index_subtract(rows - 1, step)
        pivot = Variable(builder, arithmetic.integer_type, arithmetic.number_of(step))
        magnitude = arithmetic.magnitude(matrix.element(builder, [step, step]))
        largest = Variable(builder, matrix.element_type.real, magnitude)

        def compare(offset: Index) -> None:
            row = builder.index_add(first_below, offset)
            size = arithmetic.magnitude(matrix.element(builder, [row, step]))
            is_larger = builder.fcmp("ogt", size, largest.get())
            pivot.set_if(is_larger, arithmetic.number_of(row))
            largest.set_if(is_larger, size)

        builder.loop(rows_below, compare)
        _store_number(builder, pivot.get(), pivots, [step])
        exchange_rows(arithmetic, matrix, step, pivot.get(), pivot_elements)
        is_zero = builder.fcmp("oeq", largest.get(), arithmetic.real_constant(0))
        failure.record(is_zero, step)
        divisor = select(builder, is_zero, one, pivot_elements.element(builder, [step]))

        def update_row(row_offset: Index) -> None:
            row = builder.index_add(first_below, row_offset)
            multiplier = arithmetic.divide(matrix.element(builder, [row, step]), divisor)
            matrix.store(builder, multiplier, [row, step])

            def update(offset: Index) -> None:
                column = builder.index_add(first_below, offset)
                element, factor = matrix.element(builder, [row, column]), pivot_elements.element(builder, [column])
                matrix.store(builder, arithmetic.subtract_product(element, multiplier, factor), [row, column])

            builder.loop(builder.index_subtract(columns - 1, step), update)

        builder.loop(rows_below, update_row)

    builder.loop(min(rows, columns), eliminate)
    _store_number(builder, failure.number.get(), info, [])


def _exchange_rows(
    arithmetic: Arithmetic, matrix: InterleavedTensor, row: Index, other_number: Value, new_row: InterleavedTensor
) -> None:
    """Exchange a row and the one with a number according to LAPACK; ``new_row`` receives a copy of the latter."""
    builder = arithmetic.builder
    other_row = builder.index_subtract(builder.cast("sext", other_number, "i64"), 1)

    def exchange(column: Index) -> None:
        first, second = (matrix.element(builder, [number, column]) for number in (row, other_row))
        matrix.store(builder, second, [row, column])
        matrix.store(builder, first, [other_row, column])
        new_row.store(builder, second, [column])

    builder.loop(matrix.shape[1], exchange)


def _exchange_different_rows(
    arithmetic: Arithmetic, matrix: InterleavedTensor, row: Index, other_numbers: Value, new_row: InterleavedTensor
) -> None:
    """The same if the number, which is not smaller than that of the first row, depends on the matrix."""
    builder, columns, first_candidate = arithmetic.builder, matrix.shape[1], arithmetic.builder.index_add(row, 1)
    builder.loop(columns, lambda column: new_row.store(builder, matrix.element(builder, [row, column]), [column]))

    def exchange_with(offset: Index) -> None:
        candidate = builder.index_add(first_candidate, offset)
        is_wanted = builder.icmp("eq", other_numbers, arithmetic.number_of(candidate))

        def exchange(column: Index) -> None:
            first, second = (matrix.element(builder, [number, column]) for number in (row, candidate))
            matrix.store(builder, select(builder, is_wanted, first, second), [candidate, column])
            new_row.store(builder, select(builder, is_wanted, second, new_row.element(builder, [column])), [column])

        builder.loop(columns, exchange)

    def exchange_with_all() -> None:
        builder.loop(builder.index_subtract(matrix.shape[0] - 1, row), exchange_with)
        builder.loop(columns, lambda column: matrix.store(builder, new_row.element(builder, [column]), [row, column]))

    # Many matrices need no exchange at all, for example those of implicit solvers with short steps.
    needs_exchange = builder.icmp("ne", other_numbers, arithmetic.number_of(row))
    needs_any = builder.call("i1", f"llvm.vector.reduce.or.v{matrix.lanes}i1", [needs_exchange], PURE)
    builder.when(needs_any, exchange_with_all)


def factorize_cholesky(
    builder: FunctionBuilder, matrix: InterleavedTensor, info: InterleavedTensor, is_lower: bool
) -> None:
    """Cholesky decomposition of a matrix, of which only one triangle is used (``potrf``)."""
    if not is_lower:  # the conjugate problem, seen from the other side of the diagonal
        matrix = matrix.transposed()
    size, real = matrix.shape[0], matrix.element_type.real
    arithmetic = Arithmetic(builder, matrix.element_type, matrix.lanes)
    multipliers, failure = _temporary_row(builder, matrix), _Failure(arithmetic)

    def eliminate(step: Index) -> None:
        first_below = builder.index_add(step, 1)
        rows_below = builder.index_subtract(size - 1, step)
        pivot = matrix.element(builder, [step, step])
        pivot = pivot.real if isinstance(pivot, ComplexValue) else pivot
        # The comparison is also true for NaN.
        failure.record(builder.fcmp("ule", pivot, arithmetic.real_constant(0)), step)
        root = arithmetic.from_real(emit_elementwise(builder, "stablehlo.sqrt", [pivot], [real], real))
        matrix.store(builder, root, [step, step])

        def divide(offset: Index) -> None:
            row = builder.index_add(first_below, offset)
            quotient = arithmetic.divide(matrix.element(builder, [row, step]), root)
            matrix.store(builder, quotient, [row, step])
            multipliers.store(builder, quotient, [row])

        builder.loop(rows_below, divide)

        def update_row(row_offset: Index) -> None:
            row = builder.index_add(first_below, row_offset)
            multiplier = multipliers.element(builder, [row])

            def update(offset: Index) -> None:
                column = builder.index_add(first_below, offset)
                factor = arithmetic.conjugate(multipliers.element(builder, [column]))
                element = matrix.element(builder, [row, column])
                matrix.store(builder, arithmetic.subtract_product(element, multiplier, factor), [row, column])

            builder.loop(builder.index_add(row_offset, 1), update)

        builder.loop(rows_below, update_row)

    builder.loop(size, eliminate)
    _store_number(builder, failure.number.get(), info, [])
