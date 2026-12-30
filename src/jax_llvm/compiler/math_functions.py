"""Mathematical functions: calls of libraries, and those that libraries do not have or compute slowly."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..element_types import FLOAT32, FLOAT64
from ..native_functions import loses_sign_of_zero, vector_math_function
from .ir_builder import FunctionBuilder
from .llvm_module import SAME_IN_ALL_MODULES, Value, constant_text

PURE = "nounwind willreturn memory(none)"


@dataclass(frozen=True)
class ExponentialConstants:
    """``exp(r) = 1 + r + r**2 * polynomial(r)`` for ``|r| <= log(2) / 2``."""

    coefficients: tuple[float, ...]
    log2_high: float  # has so few digits that small multiples of it are exact
    log2_low: float
    limits: tuple[float, float]  # the exponential function is zero or infinite beyond these arguments
    tanh_limit: float  # the hyperbolic tangent is one beyond this argument
    mantissa_bits: int
    exponent_bias: int


EXPONENTIAL_CONSTANTS = {
    "double": ExponentialConstants(
        (
            0.5000000000000001,
            0.16666666666666669,
            0.04166666666662404,
            0.008333333333330055,
            0.0013888888917258759,
            0.00019841269863088255,
            2.4801521225986432e-05,
            2.7557268406190795e-06,
            2.7620121717381933e-07,
            2.5100411082014903e-08,
        ),
        log2_high=6.93147180369123816490e-01,
        log2_low=1.90821492927058770002e-10,
        limits=(-750.0, 712.0),
        tanh_limit=20.0,
        mantissa_bits=52,
        exponent_bias=1023,
    ),
    "float": ExponentialConstants(
        (0.5, 0.16666576266288757, 0.041666556149721146, 0.008363194763660431, 0.0013926203828305006),
        log2_high=0.693359375,
        log2_low=-2.1219444005471377e-4,
        limits=(-105.0, 90.0),
        tanh_limit=10.0,
        mantissa_bits=23,
        exponent_bias=127,
    ),
}


def _constant(value: float, llvm_type: str = "double") -> Value:
    return Value(llvm_type, constant_text(value, FLOAT64 if llvm_type == "double" else FLOAT32))


def _call_helper(
    builder: FunctionBuilder,
    name: str,
    emit_body: Callable,
    *arguments: Value,
    linkage: str = "internal",
    attributes: str = "alwaysinline",
    call_attributes: str = "",
) -> Value:
    """Define a function once per module and call it.

    Its arithmetic is never rearranged, even if this is permitted for the program.
    """
    module, llvm_type = builder.module, arguments[0].type
    if name not in module.functions:
        helper = FunctionBuilder(module)
        parameters = [Value(llvm_type, f"%argument{index}") for index in range(len(arguments))]
        helper.emit_void(f"ret {emit_body(helper, *parameters)}")
        attributes = f"{PURE} {attributes}"
        helper.finish(name, [*map(str, parameters)], attributes=attributes, return_type=llvm_type, linkage=linkage)
    return builder.call(llvm_type, name, arguments, PURE, call_attributes=call_attributes)


# -- libraries --------------------------------------------------------------------


def call_math_library(builder: FunctionBuilder, name: str, *arguments: Value) -> Value:
    """Call a function of the C math library, or its version for SIMD registers if there is one.

    The two versions round differently.  Therefore the latter is also applied to
    single numbers, for example to those that remain after a loop has processed
    as many as possible at once.  Otherwise results would depend on the position
    in an array, and on the number of threads.
    """
    llvm_type = arguments[0].type
    name += "f" if llvm_type == "float" else ""
    vector_function = vector_math_function(name, llvm_type, len(arguments))
    if vector_function is None:
        return builder.call(llvm_type, name, arguments, PURE)
    vector_name, lanes = vector_function
    vector_type = f"<{lanes} x {llvm_type}>"
    builder.module.import_function(vector_name)

    def compute_one(helper: FunctionBuilder, *numbers: Value) -> Value:
        vectors = [helper.emit(vector_type, f"insertelement {vector_type} poison, {x}, i64 0") for x in numbers]
        copies = f"{vector_type} poison, <{lanes} x i32> zeroinitializer"
        vectors = [helper.emit(vector_type, f"shufflevector {vector}, {copies}") for vector in vectors]
        results = helper.call(vector_type, vector_name, vectors, PURE)
        return helper.emit(llvm_type, f"extractelement {results}, i64 0")

    result = _call_helper(
        builder,
        # If this was called ``sin``, LLVM would make scalar calls out of ``sin(-x)`` or combine it with ``cos``.
        f"single_{name}",
        compute_one,
        *arguments,
        # LLVM would adapt an internal function to its calls, unlike the version for SIMD registers.
        linkage=SAME_IN_ALL_MODULES,
        attributes="noinline",  # until loops have been vectorized
        call_attributes=f'"vector-function-abi-variant"="{vector_name.replace(name, "single_" + name)}({vector_name})"',
    )
    if loses_sign_of_zero(name, vector_name):
        return _with_sign_of_zero(builder, name, arguments[0], result)
    return result


def _with_sign_of_zero(builder: FunctionBuilder, name: str, argument: Value, result: Value) -> Value:
    """The result of a function that returns -0 for -0."""
    if name in ("sin", "sinf", "tan", "tanf"):  # The signs of other arguments and results can differ.
        return builder.select(builder.fcmp("oeq", argument, _constant(0, argument.type)), argument, result)
    return call_intrinsic(builder, "copysign", result, argument)


def call_intrinsic(builder: FunctionBuilder, name: str, *arguments: Value) -> Value:
    """Call a function that is part of LLVM."""
    first = arguments[0]
    suffix = {"float": "f32", "double": "f64"}.get(first.element_type, first.element_type)
    if first.lanes > 1:
        suffix = f"v{first.lanes}{suffix}"
    return builder.call(first.type, f"llvm.{name}.{suffix}", arguments, PURE)


def power(builder: FunctionBuilder, base: Value, exponent: Value) -> Value:
    """``pow``, or something faster if one of the numbers is a suitable constant."""
    constants = {_constant(number, base.type).name: number for number in (-1, -0.5, 0.5, 1, 1.5, 2, 3, 4)}
    one, infinity, negative_infinity = (_constant(number, base.type) for number in (1, math.inf, -math.inf))

    def square_root() -> Value:
        """Unlike the usual one, it has no sign for negative zero, and is infinite for negative infinity."""
        root = call_intrinsic(builder, "fabs", call_intrinsic(builder, "sqrt", base))
        return builder.select(builder.fcmp("oeq", base, negative_infinity), infinity, root)

    if constants.get(base.name) == 2:
        return call_math_library(builder, "exp2", exponent)
    match constants.get(exponent.name):
        case None if builder.is_vectorizable:
            return call_math_library(builder, "pow", base, exponent)
        case None:  # The version for SIMD registers takes much longer than the one for a single number.
            return builder.call(base.type, "pow" if base.type == "double" else "powf", [base, exponent], PURE)
        case -1:
            return builder.binary("fdiv", one, base)
        case -0.5:
            return builder.binary("fdiv", one, square_root())
        case 0.5:
            return square_root()
        case 1.5:
            return builder.binary("fmul", call_intrinsic(builder, "fabs", base), square_root())
        case count:
            return functools.reduce(functools.partial(builder.binary, "fmul"), [base] * int(count))


def _call_scipy(builder: FunctionBuilder, name: str, argument: Value) -> Value:
    symbol = f"scipy_{name}"
    builder.module.import_function(symbol)
    # Cython functions take an additional (ignored) "skip dispatch" flag.
    return builder.call("double", symbol, [argument, Value("i32", "0")], PURE)


# -- exponential functions ------------------------------------------------------
#
# The SIMD functions of glibc compute tiny and infinite results one by one, and
# its hyperbolic tangent is slow.


def exponential(builder: FunctionBuilder, x: Value) -> Value:
    return _call_helper(builder, f"exponential_{x.type}", _emit_exponential, x)


def hyperbolic_tangent(builder: FunctionBuilder, x: Value) -> Value:
    return _call_helper(builder, f"hyperbolic_tangent_{x.type}", _emit_hyperbolic_tangent, x)


def _emit_exponential(builder: FunctionBuilder, x: Value) -> Value:
    low, high = (_constant(limit, x.type) for limit in EXPONENTIAL_CONSTANTS[x.type].limits)
    x = builder.select(builder.fcmp("olt", x, low), low, x)
    x = builder.select(builder.fcmp("ogt", x, high), high, x)
    exponent, difference = _split_exponential(builder, x)
    # The power of two may be too large or too small for a number, but not its square root.
    half = call_intrinsic(builder, "rint", builder.binary("fmul", exponent, _constant(0.5, x.type)))
    first = _power_of_two(builder, half)
    second = _power_of_two(builder, builder.binary("fsub", exponent, half))
    scaled = builder.binary("fadd", builder.binary("fmul", difference, first), first)
    with builder.rounded_products():  # which makes large ones infinite
        return builder.binary("fmul", scaled, second)


def _emit_hyperbolic_tangent(builder: FunctionBuilder, x: Value) -> Value:
    """``d / (d + 2)`` with ``d = exp(-2 * |x|) - 1``, apart from the sign."""
    limit = _constant(EXPONENTIAL_CONSTANTS[x.type].tanh_limit, x.type)
    magnitude = call_intrinsic(builder, "fabs", x)
    magnitude = builder.select(builder.fcmp("ogt", magnitude, limit), limit, magnitude)
    exponent, difference = _split_exponential(builder, builder.binary("fmul", magnitude, _constant(-2, x.type)))
    power = _power_of_two(builder, exponent)
    power_minus_one = builder.binary("fsub", power, _constant(1, x.type))
    decay = builder.binary("fadd", builder.binary("fmul", difference, power), power_minus_one)
    quotient = builder.binary("fdiv", decay, builder.binary("fadd", decay, _constant(2, x.type)))
    return call_intrinsic(builder, "copysign", quotient, x)


def _split_exponential(builder: FunctionBuilder, x: Value) -> tuple[Value, Value]:
    """An integer ``k`` and ``exp(r) - 1``, where ``x = k * log(2) + r`` and ``|r| <= log(2) / 2``."""
    constants = EXPONENTIAL_CONSTANTS[x.type]
    exponent = call_intrinsic(builder, "rint", builder.binary("fmul", x, _constant(1 / math.log(2), x.type)))
    rest = x
    for part in (constants.log2_high, constants.log2_low):
        rest = builder.binary("fsub", rest, builder.binary("fmul", exponent, _constant(part, x.type)))
    square = builder.binary("fmul", rest, rest)
    polynomial = _polynomial(builder, constants.coefficients, rest)
    return exponent, builder.binary("fadd", builder.binary("fmul", square, polynomial), rest)


def _polynomial(builder: FunctionBuilder, coefficients: Sequence[float], x: Value) -> Value:
    """Combines neighboring terms again and again, so that processors can compute many of them at once."""
    terms, power = [_constant(coefficient, x.type) for coefficient in coefficients], x
    while True:
        pairs = zip(terms[::2], terms[1::2])
        rest = terms[-1:] if len(terms) % 2 else []
        terms = [builder.binary("fadd", builder.binary("fmul", high, power), low) for low, high in pairs] + rest
        if len(terms) == 1:
            return terms[0]
        power = builder.binary("fmul", power, power)


def _power_of_two(builder: FunctionBuilder, exponent: Value) -> Value:
    """After adding a large number, the lowest bits of the sum are those of the biased exponent."""
    constants = EXPONENTIAL_CONSTANTS[exponent.type]
    integer_type = "i64" if exponent.type == "double" else "i32"
    offset = _constant(1.5 * 2.0**constants.mantissa_bits + constants.exponent_bias, exponent.type)
    bits = builder.cast("bitcast", builder.binary("fadd", exponent, offset), integer_type)
    shifted = builder.emit(integer_type, f"shl {bits}, {constants.mantissa_bits}")
    return builder.cast("bitcast", shifted, exponent.type)


# -- gamma function ------------------------------------------------------------------


def log_gamma(builder: FunctionBuilder, x: Value) -> Value:
    return builder.call("double", "jax_llvm_log_gamma", [x], PURE)


def digamma(builder: FunctionBuilder, x: Value) -> Value:
    """``digamma(1 - x) - pi / tan(pi * x)`` for negative numbers, for many of which SciPy takes a long time."""
    zero, result = _constant(0.0), builder.variable(8)
    is_negative = builder.fcmp("ole", x, zero)
    positive = builder.select(is_negative, builder.binary("fsub", _constant(1.0), x), x)
    builder.store(_call_scipy(builder, "psi", positive), result, 8)

    def reflect() -> None:
        remainder = builder.binary("fsub", x, call_intrinsic(builder, "rint", x))
        tangent = call_math_library(builder, "tan", builder.binary("fmul", _constant(math.pi), remainder))
        correction = builder.binary("fdiv", _constant(math.pi), tangent)
        reflected = builder.binary("fsub", builder.load("double", result, 8), correction)
        at_zero = builder.binary("fdiv", _constant(-1.0), x)
        at_pole = builder.select(builder.fcmp("oeq", x, zero), at_zero, _constant(math.nan))
        builder.store(builder.select(builder.fcmp("oeq", remainder, zero), at_pole, reflected), result, 8)

    builder.when(is_negative, reflect)
    return builder.load("double", result, 8)
