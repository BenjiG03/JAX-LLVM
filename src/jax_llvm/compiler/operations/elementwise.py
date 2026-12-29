"""Elementwise operations on real, integer, boolean and complex elements."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import NamedTuple

import ml_dtypes

from ...constants import constant
from ...element_types import FLOAT32, FLOAT64, ElementType
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Value
from ..math_functions import (
    PURE,
    call_intrinsic,
    call_math_library,
    digamma,
    exponential,
    hyperbolic_tangent,
    log_gamma,
    power,
)
from ..registry import VIEWS, lowers
from ..tensors import (
    SIMPLE_OPERATION_TIME,
    BufferTensor,
    ComplexValue,
    Element,
    LazyTensor,
    ScalarTensor,
    Tensor,
    UniformTensor,
    select,
)

# operation -> LLVM intrinsic
FLOAT_INTRINSICS = {
    "stablehlo.abs": "fabs",
    "stablehlo.ceil": "ceil",
    "stablehlo.floor": "floor",
    "stablehlo.maximum": "maximum",
    "stablehlo.minimum": "minimum",
    "stablehlo.round_nearest_afz": "round",
    "stablehlo.round_nearest_even": "roundeven",
    "stablehlo.sqrt": "sqrt",
    "stablehlo.fma": "fma",
}

# operation -> C math library function (the "f" suffix selects single precision)
MATH_LIBRARY = {
    "stablehlo.atan2": "atan2",
    "stablehlo.cbrt": "cbrt",
    "stablehlo.cosine": "cos",
    "stablehlo.exp2": "exp2",
    "stablehlo.exponential": "exp",
    "stablehlo.exponential_minus_one": "expm1",
    "stablehlo.log": "log",
    "stablehlo.log2": "log2",
    "stablehlo.log_plus_one": "log1p",
    "stablehlo.power": "pow",
    "stablehlo.sine": "sin",
    "stablehlo.tan": "tan",
    "stablehlo.tanh": "tanh",
    "chlo.acos": "acos",
    "chlo.acosh": "acosh",
    "chlo.asin": "asin",
    "chlo.asinh": "asinh",
    "chlo.atan": "atan",
    "chlo.atanh": "atanh",
    "chlo.cosh": "cosh",
    "chlo.erf": "erf",
    "chlo.erfc": "erfc",
    "chlo.sinh": "sinh",
    "chlo.tan": "tan",
}

# operation -> function for complex numbers in ``runtime/symbols.cc``
COMPLEX_LIBRARY = {
    "stablehlo.cosine": "cos",
    "stablehlo.exponential": "exp",
    "stablehlo.log": "log",
    "stablehlo.power": "pow",
    "stablehlo.sine": "sin",
    "stablehlo.sqrt": "sqrt",
    "stablehlo.tan": "tan",
    "stablehlo.tanh": "tanh",
    "chlo.acos": "acos",
    "chlo.acosh": "acosh",
    "chlo.asin": "asin",
    "chlo.asinh": "asinh",
    "chlo.atan": "atan",
    "chlo.atanh": "atanh",
    "chlo.cosh": "cosh",
    "chlo.sinh": "sinh",
    "chlo.tan": "tan",
}

FLOAT_ARITHMETIC = {
    "stablehlo.add": "fadd",
    "stablehlo.divide": "fdiv",
    "stablehlo.multiply": "fmul",
    "stablehlo.remainder": "frem",
    "stablehlo.subtract": "fsub",
}

BOOLEAN_OPERATIONS = {
    "stablehlo.add": "or",
    "stablehlo.and": "and",
    "stablehlo.maximum": "or",
    "stablehlo.minimum": "and",
    "stablehlo.multiply": "and",
    "stablehlo.or": "or",
    "stablehlo.xor": "xor",
}

INTEGER_OPERATIONS = {
    "stablehlo.add": "add",
    "stablehlo.and": "and",
    "stablehlo.multiply": "mul",
    "stablehlo.or": "or",
    "stablehlo.subtract": "sub",
    "stablehlo.xor": "xor",
}

# Rough estimates in nanoseconds per element; the values of functions depend on
# whether there is a version for SIMD registers.
SLOW_ARITHMETIC = {
    f"stablehlo.{name}": constant(f"elementwise.{name}_time", time, (0.01, 100), "ns for each element")
    for name, time in (("divide", 0.3), ("remainder", 1.0), ("sqrt", 0.3), ("power", 4.0))
}
VECTOR_FUNCTION_TIME = constant(
    "elementwise.vector_function_time", 1.0, (0.01, 100), "ns for a function with a version for SIMD registers"
)
SCALAR_FUNCTION_TIME = constant(
    "elementwise.scalar_function_time", 10.0, (0.1, 1000), "ns for a function without such a version"
)
# Functions that are computed in double precision
SPECIAL_FUNCTIONS = {
    "chlo.digamma": digamma,
    "chlo.lgamma": log_gamma,
}

COMPARISONS = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge"}

OPERATIONS = sorted(
    {
        *FLOAT_INTRINSICS,
        *MATH_LIBRARY,
        *COMPLEX_LIBRARY,
        *FLOAT_ARITHMETIC,
        *INTEGER_OPERATIONS,
        *SPECIAL_FUNCTIONS,
        "chlo.is_inf",
        "chlo.is_neg_inf",
        "chlo.is_pos_inf",
        "chlo.mulhi",
        "chlo.next_after",
        "chlo.square",
        "chlo.conj",
        "stablehlo.clamp",
        "stablehlo.compare",
        "stablehlo.complex",
        "stablehlo.convert",
        "stablehlo.count_leading_zeros",
        "stablehlo.imag",
        "stablehlo.is_finite",
        "stablehlo.logistic",
        "stablehlo.negate",
        "stablehlo.not",
        "stablehlo.popcnt",
        "stablehlo.real",
        "stablehlo.rsqrt",
        "stablehlo.select",
        "stablehlo.shift_left",
        "stablehlo.shift_right_arithmetic",
        "stablehlo.shift_right_logical",
        "stablehlo.sign",
    }
)


def _total_time(operation) -> float:
    (result,) = operation.results
    return reader.size_of(result) * operation_time(reader.operation_name(operation), reader.tensor_type(result)[1])


class Comparison(NamedTuple):
    direction: str  # for example "LT"
    is_total_order: bool  # which includes signs of zero and NaN


@lowers(*OPERATIONS, time=_total_time, elementwise=True)
def lower_elementwise(lowering, entry) -> None:
    operation = entry.operation
    name = reader.operation_name(operation)
    operand_types = [reader.tensor_type(value)[1] for value in operation.operands]
    shape, result_type = reader.tensor_type(operation.results[0])
    comparison = None
    if name == "stablehlo.compare":
        direction, order = (reader.enum_attribute(operation, a) for a in ("comparison_direction", "compare_type"))
        comparison = Comparison(direction, order == "TOTALORDER")

    # Additions may use the exact product instead of the rounded one, but then no other operation should see a product,
    # since algorithms for exact sums and products rely on the rounding.
    is_product = name in ("stablehlo.multiply", "chlo.square") and not result_type.is_complex
    is_rounded = is_product and not _has_single_use(operation.results[0])

    def compute(builder: FunctionBuilder, *elements: Element) -> Element:
        with builder.rounded_products() if is_rounded else nullcontext():
            return emit_elementwise(builder, name, elements, operand_types, result_type, comparison)

    time = operation_time(name, result_type)
    lowering.bind_results(entry, [elementwise(lowering, compute, operation.operands, shape, result_type, time)])


def _has_single_use(array) -> bool:
    """Whether at most one operation needs an array, apart from those that arrange its elements in another way."""
    users = [use.owner for use in array.uses]
    if len(users) == 1 and reader.operation_name(users[0]) in VIEWS:
        return _has_single_use(users[0].results[0])
    return len(users) <= 1


def operation_time(name: str, element_type: ElementType) -> float:
    if name in SLOW_ARITHMETIC:
        return SLOW_ARITHMETIC[name].value
    if name in SPECIAL_FUNCTIONS or (element_type.is_complex and name in COMPLEX_LIBRARY):
        return SCALAR_FUNCTION_TIME.value
    return VECTOR_FUNCTION_TIME.value if name in MATH_LIBRARY else SIMPLE_OPERATION_TIME.value


def elementwise(
    lowering,
    compute: Callable,
    values: Sequence,
    shape: Sequence[int],
    result_type: ElementType,
    time_per_element: float | None = None,
):
    """Apply ``compute`` elementwise, deferring the evaluation of arrays."""
    if len(shape) == 0:
        return ScalarTensor(result_type, compute(lowering.builder, *(lowering.scalar(value) for value in values)))
    operands = [lowering.expression(value) for value in values]
    if all(isinstance(operand, (ScalarTensor, UniformTensor)) for operand in operands):
        elements = (operand.element(lowering.builder, []) for operand in operands)
        return lowering.uniform(shape, result_type, compute(lowering.builder, *elements))

    def compute_element(builder, indices):
        return compute(builder, *(operand.element(builder, indices) for operand in operands))

    return LazyTensor(
        shape,
        result_type,
        operands,
        compute_element,
        aligned=True,
        is_linear=all(operand.is_linear for operand in operands),
        time_per_element=time_per_element,
    )


def emit_elementwise(
    builder: FunctionBuilder,
    name: str,
    elements: Sequence[Element],
    types: Sequence[ElementType],
    result_type: ElementType,
    comparison: Comparison | None = None,
) -> Element:
    """Emit one scalar evaluation of an elementwise operation."""
    if name == "stablehlo.convert":
        return convert(builder, elements[0], types[0], result_type)
    if name == "stablehlo.select":
        return select(builder, *elements)
    if name == "stablehlo.compare":
        assert comparison is not None
        return compare(builder, elements[0], elements[1], types[0], *comparison)
    if name == "stablehlo.complex":
        return ComplexValue(elements[0], elements[1])
    if name in ("stablehlo.real", "stablehlo.imag"):
        if types[0].is_complex:
            return elements[0].real if name == "stablehlo.real" else elements[0].imag
        return elements[0] if name == "stablehlo.real" else builder.constant(0, result_type)
    if name == "chlo.square" and not types[0].is_complex:
        name, elements = "stablehlo.multiply", (elements[0], elements[0])
    if name == "stablehlo.clamp":
        low, value, high = elements  # the upper limit wins if they are exchanged
        raised = emit_elementwise(builder, "stablehlo.maximum", [value, low], types[1:], types[1])
        return emit_elementwise(builder, "stablehlo.minimum", [raised, high], types[1:], types[1])
    element_type = types[0]
    if element_type.is_complex:
        return emit_complex(builder, name, elements, element_type)
    if element_type.is_float:
        return emit_float(builder, name, elements, element_type)
    if element_type.is_bool:
        if name == "stablehlo.not":
            return builder.binary("xor", elements[0], Value("i1", "true"))
        return builder.binary(BOOLEAN_OPERATIONS[name], *elements)
    return emit_integer(builder, name, elements, element_type)


# -- floating point -------------------------------------------------------------


def emit_float(builder: FunctionBuilder, name: str, elements: Sequence[Value], element_type: ElementType) -> Value:
    if name == "chlo.next_after":
        return next_after(builder, elements[0], elements[1], element_type)
    if element_type.bit_width == 16:  # computed in single precision, rounded after every step
        widened = [convert(builder, element, element_type, FLOAT32) for element in elements]
        result = emit_float(builder, name, widened, FLOAT32)
        return result if result.type == "i1" else convert(builder, result, FLOAT32, element_type)
    x = elements[0]
    if name in FLOAT_ARITHMETIC:
        return builder.binary(FLOAT_ARITHMETIC[name], x, elements[1])
    if name in FLOAT_INTRINSICS:
        return call_intrinsic(builder, FLOAT_INTRINSICS[name], *elements)
    if name == "stablehlo.exponential":
        return exponential(builder, x)
    if name == "stablehlo.tanh":
        return hyperbolic_tangent(builder, x)
    if name == "stablehlo.power":
        return power(builder, *elements)
    if name in MATH_LIBRARY:
        return call_math_library(builder, MATH_LIBRARY[name], *elements)
    one, zero = builder.constant(1, element_type), builder.constant(0, element_type)
    if name == "stablehlo.negate":
        return builder.negate(x)
    if name == "stablehlo.rsqrt":
        return builder.binary("fdiv", one, call_intrinsic(builder, "sqrt", x))
    if name == "stablehlo.logistic":
        decay = exponential(builder, builder.negate(x))
        return builder.binary("fdiv", one, builder.binary("fadd", one, decay))
    if name == "stablehlo.sign":  # keeps signed zeros and NaN
        negative = builder.select(builder.fcmp("olt", x, zero), builder.constant(-1, element_type), x)
        return builder.select(builder.fcmp("ogt", x, zero), one, negative)
    if name in ("stablehlo.is_finite", "chlo.is_inf"):
        magnitude = call_intrinsic(builder, "fabs", x)
        infinity = builder.constant(float("inf"), element_type)
        return builder.fcmp("one" if name == "stablehlo.is_finite" else "oeq", magnitude, infinity)
    if name in ("chlo.is_pos_inf", "chlo.is_neg_inf"):
        infinity = builder.constant(float("inf") if name == "chlo.is_pos_inf" else float("-inf"), element_type)
        return builder.fcmp("oeq", x, infinity)
    if name in SPECIAL_FUNCTIONS:
        widened = [convert(builder, element, element_type, FLOAT64) for element in elements]
        return convert(builder, SPECIAL_FUNCTIONS[name](builder, *widened), FLOAT64, element_type)
    if name == "chlo.conj":
        return x
    raise NotImplementedError(f"{name} on {element_type.mlir_name}")


def next_after(builder: FunctionBuilder, x: Value, target: Value, element_type: ElementType) -> Value:
    """The number next to ``x`` in the direction of another one, for which the bits are treated as an integer."""
    bits = FloatBits(element_type)
    x_bits, target_bits = (builder.cast("bitcast", value, bits.integer_type) for value in (x, target))
    size, target_size = (builder.binary("and", value, bits.of(bits.sign - 1)) for value in (x_bits, target_bits))
    target_sign = builder.binary("and", target_bits, bits.of(bits.sign))
    has_other_sign = builder.icmp("slt", builder.binary("xor", x_bits, target_bits), 0)
    shrinks = builder.binary("or", has_other_sign, builder.icmp("ugt", size, target_size))
    neighbor = builder.binary("add", x_bits, builder.select(shrinks, bits.of(-1), bits.of(1)))
    neighbor = builder.select(builder.icmp("eq", size, 0), builder.binary("or", target_sign, bits.of(1)), neighbor)
    both_zero = builder.icmp("eq", builder.binary("or", size, target_size), 0)
    is_reached = builder.binary("or", builder.icmp("eq", x_bits, target_bits), both_zero)
    neighbor = builder.select(is_reached, target_bits, neighbor)
    is_nan, target_is_nan = (builder.icmp("ugt", value, bits.infinity) for value in (size, target_size))
    result = builder.select(builder.binary("or", is_nan, target_is_nan), bits.of(bits.infinity + 1), neighbor)
    return builder.cast("bitcast", result, element_type.llvm)


class FloatBits:
    """The representation of floating point numbers."""

    def __init__(self, element_type: ElementType):
        information = ml_dtypes.finfo(element_type.dtype)
        self.integer_type = f"i{element_type.bit_width}"
        self.sign = 1 << (element_type.bit_width - 1)
        self.mantissa_bits, self.exponent_bits = information.nmant, information.nexp
        self.infinity = ((1 << self.exponent_bits) - 1) << self.mantissa_bits  # larger numbers without sign are NaN

    def of(self, number: int) -> Value:
        return Value(self.integer_type, str(number))


def compare(
    builder: FunctionBuilder,
    lhs: Element,
    rhs: Element,
    element_type: ElementType,
    direction: str,
    total_order: bool = False,
) -> Value:
    predicate = COMPARISONS[direction]
    if element_type.is_complex:
        real = compare(builder, lhs.real, rhs.real, element_type.real, direction)
        imag = compare(builder, lhs.imag, rhs.imag, element_type.real, direction)
        return builder.binary("and" if direction == "EQ" else "or", real, imag)
    if element_type.is_float:
        if total_order:
            return builder.icmp(
                predicate if predicate in ("eq", "ne") else "s" + predicate,
                total_order_key(builder, lhs, element_type),
                total_order_key(builder, rhs, element_type),
            )
        lhs, rhs = widen_float(builder, lhs, element_type), widen_float(builder, rhs, element_type)
        return builder.fcmp(("une" if predicate == "ne" else "o" + predicate), lhs, rhs)
    if predicate not in ("eq", "ne"):
        predicate = ("s" if element_type.is_signed else "u") + predicate
    return builder.icmp(predicate, lhs, rhs)


def total_order_key(builder: FunctionBuilder, x: Value, element_type: ElementType) -> Value:
    """Integer that sorts like -NaN < -inf < ... < -0 < +0 < ... < inf < NaN."""
    bits = FloatBits(element_type)
    x_bits = builder.cast("bitcast", x, bits.integer_type)
    flipped = builder.binary("xor", x_bits, bits.of(bits.sign - 1))
    return builder.select(builder.icmp("slt", x_bits, 0), flipped, x_bits)


# -- integers ---------------------------------------------------------------------


def emit_integer(builder: FunctionBuilder, name: str, elements: Sequence[Value], element_type: ElementType) -> Value:
    x, width, llvm_type = elements[0], element_type.bit_width, element_type.llvm
    signed = element_type.is_signed

    def constant(value: int) -> Value:
        return Value(llvm_type, str(value))

    if name in INTEGER_OPERATIONS:
        return builder.binary(INTEGER_OPERATIONS[name], x, elements[1])
    if name in ("stablehlo.maximum", "stablehlo.minimum"):
        intrinsic = ("s" if signed else "u") + ("max" if name == "stablehlo.maximum" else "min")
        return builder.call(llvm_type, f"llvm.{intrinsic}.{llvm_type}", elements, PURE)
    if name in ("stablehlo.divide", "stablehlo.remainder"):
        return divide_integers(builder, name == "stablehlo.remainder", x, elements[1], element_type)
    if name == "chlo.mulhi":  # upper half of the double-width product
        extension, wide_type = "sext" if signed else "zext", f"i{2 * width}"
        lhs, rhs = (builder.cast(extension, element, wide_type) for element in elements)
        product = builder.binary("mul", lhs, rhs)
        return builder.cast("trunc", builder.binary("lshr", product, Value(wide_type, str(width))), llvm_type)
    if name == "stablehlo.negate":
        return builder.binary("sub", constant(0), x)
    if name == "stablehlo.not":
        return builder.binary("xor", x, constant(-1))
    if name == "stablehlo.abs":
        if not signed:
            return x
        return builder.call(llvm_type, f"llvm.abs.{llvm_type}", [x, Value("i1", "false")], PURE)
    if name == "stablehlo.sign":
        positive = builder.cast("zext", builder.icmp("sgt" if signed else "ne", x, 0), llvm_type)
        if not signed:
            return positive
        return builder.binary("sub", positive, builder.cast("zext", builder.icmp("slt", x, 0), llvm_type))
    if name == "stablehlo.popcnt":
        return builder.call(llvm_type, f"llvm.ctpop.{llvm_type}", [x], PURE)
    if name == "stablehlo.count_leading_zeros":
        return builder.call(llvm_type, f"llvm.ctlz.{llvm_type}", [x, Value("i1", "false")], PURE)
    if name in ("stablehlo.shift_left", "stablehlo.shift_right_logical"):
        shifted = builder.binary("shl" if name == "stablehlo.shift_left" else "lshr", x, elements[1])
        return builder.select(builder.icmp("ult", elements[1], width), shifted, constant(0))
    if name == "stablehlo.shift_right_arithmetic":
        amount = builder.call(llvm_type, f"llvm.umin.{llvm_type}", [elements[1], constant(width - 1)], PURE)
        return builder.binary("ashr", x, amount)
    if name == "stablehlo.power":
        return integer_power(builder, x, elements[1], element_type)
    if name == "chlo.conj":
        return x
    raise NotImplementedError(f"{name} on {element_type.mlir_name}")


def divide_integers(
    builder: FunctionBuilder, remainder: bool, dividend: Value, divisor: Value, element_type: ElementType
) -> Value:
    """Division with the StableHLO results for zero divisors and overflow."""
    llvm_type = element_type.llvm
    by_zero = builder.icmp("eq", divisor, 0)
    unsafe = by_zero
    if element_type.is_signed:
        minimum = -(2 ** (element_type.bit_width - 1))
        overflow = builder.binary("and", builder.icmp("eq", dividend, minimum), builder.icmp("eq", divisor, -1))
        unsafe = builder.binary("or", by_zero, overflow)
    safe_divisor = builder.select(unsafe, Value(llvm_type, "1"), divisor)
    prefix = "s" if element_type.is_signed else "u"
    if remainder:
        result = builder.binary(prefix + "rem", dividend, safe_divisor)
        return builder.select(by_zero, dividend, result)
    result = builder.binary(prefix + "div", dividend, safe_divisor)
    return builder.select(by_zero, Value(llvm_type, "-1"), result)


def integer_power(builder: FunctionBuilder, base: Value, exponent: Value, element_type: ElementType) -> Value:
    """Exponentiation by squaring; negative exponents give 0 unless |base| is 1."""
    llvm_type, size = element_type.llvm, element_type.byte_size
    result_slot, base_slot, exponent_slot = (builder.variable(size) for _ in range(3))
    builder.store(Value(llvm_type, "1"), result_slot, size)
    builder.store(base, base_slot, size)
    builder.store(exponent, exponent_slot, size)

    def square_and_multiply(_) -> None:
        result = builder.load(llvm_type, result_slot, size)
        factor = builder.load(llvm_type, base_slot, size)
        remaining = builder.load(llvm_type, exponent_slot, size)
        odd = builder.icmp("ne", builder.binary("and", remaining, Value(llvm_type, "1")), 0)
        builder.store(builder.select(odd, builder.binary("mul", result, factor), result), result_slot, size)
        builder.store(builder.binary("mul", factor, factor), base_slot, size)
        builder.store(builder.binary("lshr", remaining, Value(llvm_type, "1")), exponent_slot, size)

    builder.loop(element_type.bit_width, square_and_multiply)
    result = builder.load(llvm_type, result_slot, size)
    if not element_type.is_signed:
        return result
    odd = builder.icmp("ne", builder.binary("and", exponent, Value(llvm_type, "1")), 0)
    minus_one_power = builder.select(odd, Value(llvm_type, "-1"), Value(llvm_type, "1"))
    is_minus_one = builder.icmp("eq", base, -1)
    reciprocal = builder.select(is_minus_one, minus_one_power, Value(llvm_type, "0"))
    reciprocal = builder.select(builder.icmp("eq", base, 1), Value(llvm_type, "1"), reciprocal)
    return builder.select(builder.icmp("slt", exponent, 0), reciprocal, result)


# -- complex numbers ---------------------------------------------------------------


def emit_complex(
    builder: FunctionBuilder, name: str, elements: Sequence[ComplexValue], element_type: ElementType
) -> Element:
    z = elements[0]
    component = element_type.real

    def real_operation(operation: str, *operands: Value) -> Value:
        return emit_float(builder, operation, operands, component)

    def scaled(x: Value, factor: float) -> Value:
        return builder.binary("fmul", x, builder.constant(factor, component))

    if name in ("stablehlo.add", "stablehlo.subtract"):
        w = elements[1]
        return ComplexValue(real_operation(name, z.real, w.real), real_operation(name, z.imag, w.imag))
    if name == "stablehlo.multiply":
        return complex_multiply(builder, z, elements[1])
    if name == "chlo.square":
        return complex_square(builder, z, component)
    if name == "stablehlo.divide":
        return complex_divide(builder, z, elements[1], component)
    if name == "stablehlo.power":
        return complex_power(builder, z, elements[1], component)
    if name == "stablehlo.negate":
        return ComplexValue(real_operation(name, z.real), real_operation(name, z.imag))
    if name == "chlo.conj":
        return ComplexValue(z.real, real_operation("stablehlo.negate", z.imag))
    if name == "stablehlo.abs":
        return call_math_library(builder, "hypot", z.real, z.imag)
    if name == "stablehlo.sign":
        magnitude = call_math_library(builder, "hypot", z.real, z.imag)
        is_zero = builder.fcmp("oeq", magnitude, builder.constant(0, component))
        safe = builder.select(is_zero, builder.constant(1, component), magnitude)
        return ComplexValue(builder.binary("fdiv", z.real, safe), builder.binary("fdiv", z.imag, safe))
    if name == "stablehlo.rsqrt":
        root = call_complex_library(builder, "sqrt", [z], component)
        one = ComplexValue(builder.constant(1, component), builder.constant(0, component))
        return complex_divide(builder, one, root, component)
    if name == "stablehlo.exp2":
        magnitude = call_math_library(builder, "exp2", z.real)
        return from_polar(builder, magnitude, scaled(z.imag, math.log(2)), component)
    if name == "stablehlo.log2":
        logarithm = call_complex_library(builder, "log", [z], component)
        return ComplexValue(*(scaled(part, 1 / math.log(2)) for part in (logarithm.real, logarithm.imag)))
    if name == "stablehlo.exponential_minus_one":
        half_sine = call_math_library(builder, "sin", scaled(z.imag, 0.5))
        cosine = call_math_library(builder, "cos", z.imag)
        real = builder.binary("fmul", call_math_library(builder, "expm1", z.real), cosine)
        correction = scaled(builder.binary("fmul", half_sine, half_sine), 2)
        imag = from_polar(builder, exponential(builder, z.real), z.imag, component).imag
        return ComplexValue(builder.binary("fsub", real, correction), imag)
    if name == "stablehlo.logistic":
        one = ComplexValue(builder.constant(1, component), builder.constant(0, component))
        negated = ComplexValue(*(builder.negate(part) for part in (z.real, z.imag)))
        decay = call_complex_library(builder, "exp", [negated], component)
        denominator = ComplexValue(builder.binary("fadd", one.real, decay.real), decay.imag)
        return complex_divide(builder, one, denominator, component)
    if name == "stablehlo.is_finite":
        return builder.binary("and", real_operation(name, z.real), real_operation(name, z.imag))
    if name in COMPLEX_LIBRARY:
        return call_complex_library(builder, COMPLEX_LIBRARY[name], elements, component)
    raise NotImplementedError(f"{name} on {element_type.mlir_name}")


def complex_multiply(builder: FunctionBuilder, z: ComplexValue, w: ComplexValue, flags: str = "") -> ComplexValue:
    real = builder.binary(
        "fsub", builder.binary("fmul", z.real, w.real, flags), builder.binary("fmul", z.imag, w.imag, flags), flags
    )
    imag = builder.binary(
        "fadd", builder.binary("fmul", z.real, w.imag, flags), builder.binary("fmul", z.imag, w.real, flags), flags
    )
    return ComplexValue(real, imag)


def complex_square(builder: FunctionBuilder, z: ComplexValue, component: ElementType) -> ComplexValue:
    """The real part is (x - y) * (x + y), and exactly zero if both parts are equally large."""
    difference, total = (builder.binary(operation, z.real, z.imag) for operation in ("fsub", "fadd"))
    magnitudes = [call_intrinsic(builder, "fabs", part) for part in (z.real, z.imag)]
    is_finite = emit_float(builder, "stablehlo.is_finite", [z.real], component)
    is_zero = builder.binary("and", is_finite, builder.fcmp("oeq", *magnitudes))
    real = builder.select(is_zero, builder.constant(0, component), builder.binary("fmul", difference, total))
    product = builder.binary("fmul", z.real, z.imag)
    return ComplexValue(real, builder.binary("fadd", product, product))


def from_polar(builder: FunctionBuilder, magnitude: Value, angle: Value, component: ElementType) -> ComplexValue:
    """The imaginary part vanishes for zero angles even if the magnitude is infinite."""
    real, imag = (
        builder.binary("fmul", magnitude, call_math_library(builder, function, angle)) for function in ("cos", "sin")
    )
    return ComplexValue(real, builder.select(builder.fcmp("oeq", angle, builder.constant(0, component)), angle, imag))


def complex_power(builder: FunctionBuilder, z: ComplexValue, w: ComplexValue, component: ElementType) -> ComplexValue:
    """Powers of zero are only defined for positive real exponents, except that everything to the power of zero is 1."""

    def is_zero(x: Value) -> Value:
        return builder.fcmp("oeq", x, zero)

    zero, one, undefined = (builder.constant(number, component) for number in (0, 1, math.nan))
    power = call_complex_library(builder, "pow", [z, w], component)
    base_is_zero = builder.binary("and", is_zero(z.real), is_zero(z.imag))
    is_defined = builder.binary("and", is_zero(w.imag), builder.fcmp("oge", w.real, zero))
    real = builder.select(is_defined, builder.select(is_zero(w.real), one, zero), undefined)
    imag = builder.select(is_defined, zero, undefined)
    return ComplexValue(builder.select(base_is_zero, real, power.real), builder.select(base_is_zero, imag, power.imag))


def complex_divide(builder: FunctionBuilder, z: ComplexValue, w: ComplexValue, component: ElementType) -> ComplexValue:
    """Smith's algorithm, which avoids overflow in the intermediate results."""

    def multiply(a: Value, b: Value) -> Value:
        return builder.binary("fmul", a, b)

    zero, one, infinity = (builder.constant(number, component) for number in (0, 1, math.inf))
    magnitudes = [call_intrinsic(builder, "fabs", part) for part in (w.real, w.imag)]
    real_is_larger = builder.fcmp("oge", *magnitudes)
    major = builder.select(real_is_larger, w.real, w.imag)
    minor = builder.select(real_is_larger, w.imag, w.real)
    # The ratio must not become NaN if both parts are zero or infinite: 1 / 0 is infinite, and 1 / inf is zero.
    sign = multiply(*(call_intrinsic(builder, "copysign", one, part) for part in (minor, major)))
    is_infinite = builder.fcmp("oeq", call_intrinsic(builder, "fabs", minor), infinity)
    ratio = builder.select(is_infinite, sign, builder.binary("fdiv", minor, major))
    ratio = builder.select(builder.fcmp("oeq", major, zero), multiply(sign, zero), ratio)
    denominator = builder.binary("fadd", major, multiply(minor, ratio))
    # (a + bi) / (c + di): the roles of the numerator parts swap when |d| > |c|.
    first = builder.select(real_is_larger, z.real, z.imag)
    second = builder.select(real_is_larger, z.imag, z.real)
    real = builder.binary("fdiv", builder.binary("fadd", first, multiply(second, ratio)), denominator)
    difference = builder.binary("fsub", second, multiply(first, ratio))
    imag = builder.binary("fdiv", difference, denominator)
    negated = builder.negate(imag)
    return ComplexValue(real, builder.select(real_is_larger, imag, negated))


def call_complex_library(
    builder: FunctionBuilder, function: str, elements: Sequence[ComplexValue], component: ElementType
) -> ComplexValue:
    """Call a function that replaces its first argument by the result, computed in double precision."""
    slots = []
    for element in elements:
        slots.append(builder.variable(2 * FLOAT64.byte_size))
        for position, part in enumerate((element.real, element.imag)):
            address = builder.element_pointer(slots[-1], "double", position)
            builder.store(convert(builder, part, component, FLOAT64), address, 8)
    builder.call("void", f"jax_llvm_complex_{function}", slots, "nounwind willreturn memory(argmem: readwrite)")
    parts = [builder.load("double", builder.element_pointer(slots[0], "double", position), 8) for position in (0, 1)]
    return ComplexValue(*(convert(builder, part, FLOAT64, component) for part in parts))


# -- conversions ----------------------------------------------------------------------


def convert(builder: FunctionBuilder, x: Element, source: ElementType, target: ElementType) -> Element:
    if source == target:
        return x
    if target.is_complex:
        if source.is_complex:
            return ComplexValue(
                convert(builder, x.real, source.real, target.real), convert(builder, x.imag, source.real, target.real)
            )
        return ComplexValue(convert(builder, x, source, target.real), builder.constant(0, target.real))
    if source.is_complex:
        if target.is_bool:
            real, imag = (convert(builder, part, source.real, target) for part in (x.real, x.imag))
            return builder.binary("or", real, imag)
        return convert(builder, x.real, source.real, target)
    if source.is_float:
        if source.bit_width == 16:
            return convert(builder, widen_float(builder, x, source), FLOAT32, target)
        if target.is_float:
            is_wider = target.bit_width > source.bit_width
            return builder.cast("fpext", x, target.llvm) if is_wider else truncate_float(builder, x, target)
        if target.is_bool:
            return builder.fcmp("une", x, builder.constant(0, source))
        kind = "s" if target.is_signed else "u"
        suffix = {"float": "f32", "double": "f64"}[x.type]
        return builder.call(target.llvm, f"llvm.fpto{kind}i.sat.{target.llvm}.{suffix}", [x], PURE)
    if target.is_bool:
        return builder.icmp("ne", x, 0)
    source_signed = source.is_signed
    if target.is_float:
        operation = "sitofp" if source_signed else "uitofp"
        if target.bit_width == 16:
            return truncate_float(builder, builder.cast(operation, x, "double"), target)
        return builder.cast(operation, x, target.llvm)
    if source.bit_width == target.bit_width:
        return Value(target.llvm, x.name)
    if source.bit_width > target.bit_width:
        return builder.cast("trunc", x, target.llvm)
    return builder.cast("sext" if source_signed else "zext", x, target.llvm)


def converted(tensor: Tensor, target: ElementType) -> Tensor:
    """The same tensor with elements of another type, which are converted when they are read."""
    source = tensor.element_type
    if source == target:
        return tensor

    def compute(builder: FunctionBuilder, indices) -> Element:
        return convert(builder, tensor.element(builder, indices), source, target)

    is_linear = tensor.is_linear
    return LazyTensor(tensor.shape, target, [tensor], compute, aligned=True, is_linear=is_linear)


def accumulation_type(element_type: ElementType) -> ElementType:
    """The type for sums of many numbers: in half precision, rounding errors would exceed the next terms."""
    return FLOAT32 if element_type.is_float and element_type.bit_width == 16 else element_type


def widen_float(builder: FunctionBuilder, x: Value, source: ElementType) -> Value:
    """A number with 16 bits in single precision; others remain as they are."""
    if source.bit_width != 16:
        return x
    if source.mlir_name == "f16":
        return builder.cast("fpext", x, "float")
    bits = builder.binary("shl", builder.cast("zext", x, "i32"), Value("i32", "16"))
    return builder.cast("bitcast", bits, "float")


def truncate_float(builder: FunctionBuilder, x: Value, target: ElementType) -> Value:
    """Round to a narrower format without help from a compiler runtime library."""
    if target.bit_width != 16:
        return builder.cast("fptrunc", x, target.llvm)
    if x.type == "double":
        # Rounding twice is only correct if the first step rounds to odd, i.e.
        # inexact results get the neighbour whose last bit is set.
        nearest = builder.cast("fptrunc", x, "float")
        restored = builder.cast("fpext", nearest, "double")
        bits = builder.cast("bitcast", nearest, "i32")
        is_even = builder.icmp("eq", builder.binary("and", bits, Value("i32", "1")), 0)
        is_inexact = builder.fcmp("one", restored, x)
        too_large = builder.fcmp("ogt", call_intrinsic(builder, "fabs", restored), call_intrinsic(builder, "fabs", x))
        neighbour = builder.binary("add", bits, builder.select(too_large, Value("i32", "-1"), Value("i32", "1")))
        bits = builder.select(builder.binary("and", is_even, is_inexact), neighbour, bits)
        x = builder.cast("bitcast", bits, "float")
    if target.mlir_name == "f16":
        return builder.cast("fptrunc", x, "half")
    # A bfloat16 is the upper half of a float; ties are rounded to even.
    bits = builder.cast("bitcast", x, "i32")
    last_kept = builder.binary("and", builder.binary("lshr", bits, Value("i32", "16")), Value("i32", "1"))
    rounding = builder.binary("add", last_kept, Value("i32", str(0x7FFF)))
    rounded = builder.binary("lshr", builder.binary("add", bits, rounding), Value("i32", "16"))
    rounded = builder.select(builder.fcmp("uno", x, x), Value("i32", str(0x7FC0)), rounded)
    return builder.cast("trunc", rounded, target.llvm)


@lowers("stablehlo.bitcast_convert")
def lower_bitcast_convert(lowering, entry) -> None:
    operation = entry.operation
    (operand,) = operation.operands
    source = reader.tensor_type(operand)[1]
    shape, target = reader.tensor_type(operation.results[0])
    if source.bit_width == target.bit_width and not source.is_complex and not target.is_complex:

        def compute(builder: FunctionBuilder, x: Value) -> Value:
            return builder.cast("bitcast", x, target.llvm)

        lowering.bind_results(entry, [elementwise(lowering, compute, [operand], shape, target)])
        return
    # Reinterpret memory; the element sizes differ, so the shape changes as well.
    packed = lowering.packed(lowering.tensor(operand))
    if source.byte_size > target.byte_size:
        offset = lowering.builder.index_multiply(packed.offset, source.byte_size // target.byte_size)
    else:
        elements_per_target = target.byte_size // source.byte_size
        if not isinstance(packed.offset, int) or packed.offset % elements_per_target:
            packed = lowering.copy(packed)  # may start in the middle of a wider element
        offset = packed.offset // elements_per_target
    lowering.bind_results(entry, [BufferTensor(packed.storage, shape, target, offset, writable=packed.writable)])


@lowers("stablehlo.reduce_precision")
def lower_reduce_precision(lowering, entry) -> None:
    operation = entry.operation
    exponent_bits = reader.integer_attribute(operation, "exponent_bits")
    mantissa_bits = reader.integer_attribute(operation, "mantissa_bits")
    shape, element_type = reader.tensor_type(operation.results[0])

    def compute(builder: FunctionBuilder, x: Value) -> Value:
        return reduce_precision(builder, x, element_type, exponent_bits, mantissa_bits)

    lowering.bind_results(entry, [elementwise(lowering, compute, operation.operands, shape, element_type)])


def reduce_precision(
    builder: FunctionBuilder, x: Value, element_type: ElementType, exponent_bits: int, mantissa_bits: int
) -> Value:
    """Round to a format with fewer bits, flushing its subnormal numbers to zero."""
    own = FloatBits(element_type)
    bits = builder.cast("bitcast", x, own.integer_type)
    sign = builder.binary("and", bits, own.of(own.sign))
    magnitude = builder.binary("and", bits, own.of(own.sign - 1))
    is_nan = builder.icmp("ugt", magnitude, own.infinity)
    if mantissa_bits < own.mantissa_bits:  # round to nearest, ties to even
        dropped = own.mantissa_bits - mantissa_bits
        last_kept = builder.binary("and", builder.binary("lshr", magnitude, own.of(dropped)), own.of(1))
        rounding = builder.binary("add", own.of((1 << (dropped - 1)) - 1), last_kept)
        magnitude = builder.binary("add", magnitude, rounding)
        magnitude = builder.binary("and", magnitude, own.of(~((1 << dropped) - 1) & (own.sign - 1)))
    if exponent_bits < own.exponent_bits:
        own_bias, bias = (1 << (own.exponent_bits - 1)) - 1, (1 << (exponent_bits - 1)) - 1
        smallest, overflow = (own_bias - bias + 1) << own.mantissa_bits, (own_bias + bias + 1) << own.mantissa_bits
        magnitude = builder.select(builder.icmp("uge", magnitude, overflow), own.of(own.infinity), magnitude)
        magnitude = builder.select(builder.icmp("ult", magnitude, smallest), own.of(0), magnitude)
    rounded = builder.cast("bitcast", builder.binary("or", magnitude, sign), element_type.llvm)
    return builder.select(is_nan, x, rounded)
