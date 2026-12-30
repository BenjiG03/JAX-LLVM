"""Mathematical functions: accuracy, special arguments, and that the position of an argument does not matter."""

import decimal
import re
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import interceptor, jit, optimized_code
from jax import lax
from jax.scipy import special

from jax_llvm import native_functions, runtime_library
from jax_llvm.native_functions import vector_math_function

RANDOM = np.random.default_rng(0)
C_LIBRARY, SLEEF = "C library", "SLEEF"


@pytest.fixture(params=[C_LIBRARY, SLEEF])
def math_library(request, monkeypatch):
    """Where functions for SIMD registers come from; SLEEF is used on platforms whose C library has none."""

    def forget_functions():
        jax.clear_caches()
        for cached_function in (native_functions.address, vector_math_function):
            cached_function.cache_clear()

    if request.param == SLEEF:
        if not any(name.startswith("_ZGV") for name in runtime_library.runtime_symbols()):
            pytest.skip("the runtime library has been built without SLEEF")
        monkeypatch.setattr(native_functions, "_vector_math_library", lambda: None)
    forget_functions()
    yield request.param
    forget_functions()


def tanh(x):
    if np.finfo(x.dtype).eps < np.finfo(np.float64).eps:
        return np.expm1(2 * x) / (np.expm1(2 * x) + 2)
    # The errors of this formula would be as large as those of the tested function.
    with decimal.localcontext(prec=60):
        squares = [(2 * decimal.Decimal(number)).exp() for number in x.astype(np.float64).tolist()]
        return np.array([float((square - 1) / (square + 1)) for square in squares])


# Functions that the generated code computes itself: range of the arguments, more precise reference, greatest error in
# units in the last place
OWN_FUNCTIONS = {
    "exp": (jnp.exp, 750, np.exp, 1.1),
    "exp of small numbers": (jnp.exp, 1, np.exp, 1.1),
    "tanh": (jnp.tanh, 25, tanh, 3),
    "tanh of small numbers": (jnp.tanh, 0.7, tanh, 3),
    "logistic": (lambda x: 1 / (1 + jnp.exp(-x)), 30, lambda x: 1 / (1 + np.exp(-x)), 3),
}


# Not every platform has numbers that are more precise than float64.
REFERENCE_ERROR = 0 if np.finfo(np.longdouble).eps < np.finfo(np.float64).eps else 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", OWN_FUNCTIONS)
def test_accuracy(name, dtype):
    function, limit, reference, tolerance = OWN_FUNCTIONS[name]
    limit = min(limit, 88) if dtype == np.float32 else limit
    sizes = RANDOM.uniform(-limit, limit, 20_000), limit * 10.0 ** RANDOM.uniform(-30, 0, 5000)
    x = np.concatenate([sizes[0], sizes[1], -sizes[1]]).astype(dtype)
    actual = np.asarray(jit(function)(x))
    with np.errstate(over="ignore", under="ignore"):
        exact = reference(x.astype(np.longdouble))
        rounded = exact.astype(dtype)
    is_regular = np.isfinite(rounded) & (np.abs(rounded) > np.finfo(dtype).tiny)
    errors = np.abs(actual - exact)[is_regular] / np.spacing(np.abs(rounded[is_regular]))
    assert errors.max() < tolerance + REFERENCE_ERROR
    np.testing.assert_allclose(actual[~is_regular], rounded[~is_regular], atol=np.finfo(dtype).tiny)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", "log1p expm1 sin tan tanh arcsin arctan sinh arcsinh arctanh cbrt erf".split())
def test_signs_of_zeros(name, dtype, math_library):
    """If ``log1p(-0.0)`` was positive, JAX would never finish drawing binomial numbers with the probability 1."""
    function = special.erf if name == "erf" else getattr(jnp, name)
    zeros = np.tile(np.array([0.0, -0.0], dtype), 9)
    for x in (zeros, zeros[:1], zeros[1:2]):
        result = np.asarray(jit(function)(x))
        np.testing.assert_array_equal(result, x)
        np.testing.assert_array_equal(np.signbit(result), np.signbit(x))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_special_arguments(dtype):
    """Infinities, NaNs, results that overflow or almost vanish, and signed zeros."""
    largest = np.log(np.finfo(dtype).max)
    limits = [
        largest,
        np.nextafter(largest, 0),
        np.log(np.finfo(dtype).tiny),
        np.log(np.finfo(dtype).smallest_subnormal),
    ]
    x = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-300, -1e-300, 1e30, -1e30, 1, -1, *limits, 800, -800], dtype)
    for repetitions in (1, 5):  # the last elements are not computed with SIMD instructions
        arguments = np.tile(x, repetitions)[: len(x) * repetitions - 1]
        with np.errstate(all="ignore"):
            exponentials, tangents = np.exp(arguments), np.tanh(arguments)
        actual_exponentials, actual_tangents = jit(lambda x: (jnp.exp(x), jnp.tanh(x)))(arguments)
        tolerance = 4 * np.finfo(dtype).eps
        np.testing.assert_allclose(actual_exponentials, exponentials, rtol=tolerance, atol=np.finfo(dtype).tiny)
        np.testing.assert_allclose(actual_tangents, tangents, rtol=tolerance)
        np.testing.assert_array_equal(np.signbit(actual_tangents), np.signbit(tangents))


NUMPY_FUNCTIONS = """
    arccos arccosh arcsin arcsinh arctan arctanh cbrt cos cosh exp exp2 expm1 log log10 log1p log2 sin sinh tan tanh
""".split()
FUNCTIONS = {name: getattr(jnp, name) for name in NUMPY_FUNCTIONS} | {
    "arccosh": lambda x: jnp.arccosh(1 + x),
    "arctan2": lambda x: jnp.arctan2(x, 1 - x),
    "complex exponential": lambda x: jnp.exp(1j * x).astype(jnp.result_type(x, jnp.complex64)),
    "digamma": special.digamma,
    "erf": lax.erf,
    "erfc": lax.erfc,
    "gammaln": special.gammaln,
    "hypot": lambda x: jnp.hypot(x, 1 - x),
    "logistic": jax.nn.sigmoid,
    "power": lambda x: x ** (x + 1.3),
    "power with constant exponent": lambda x: x**-0.7,
}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", NUMPY_FUNCTIONS)
def test_accuracy_of_libraries(name, dtype, math_library):
    scale = 1 if name in ("arccos", "arcsin", "arctanh") else 3
    x = RANDOM.uniform(0 if name.startswith("log") else -scale, scale, 5003).astype(dtype)
    x = 1 + np.abs(x) if name == "arccosh" else x
    exact = getattr(np, name)(x.astype(np.longdouble))
    errors = np.abs(np.asarray(jit(getattr(jnp, name))(x)) - exact) / np.spacing(np.abs(exact).astype(dtype))
    tolerance = 6 if name in ("log2", "log10") else 4  # JAX multiplies or divides natural logarithms by a constant
    assert errors.max() < tolerance + REFERENCE_ERROR


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_results_depend_only_on_the_argument(name, dtype, math_library, request):
    """They are the same everywhere in an array, and for any number of threads."""
    if name == "hypot" and request.config.getoption("--divide-all"):
        pytest.skip("the last digit depends on how the program is divided")
    x = RANDOM.uniform(0.01, 0.99, 43).astype(dtype)
    function = FUNCTIONS[name]
    expected = np.asarray(jit(function)(x))
    for start in range(1, 9):
        np.testing.assert_array_equal(jit(function)(x[start:]), expected[start:])
        np.testing.assert_array_equal(jit(function)(x[:start]), expected[:start])
    many = np.resize(x, 200_001)  # several threads share the work
    np.testing.assert_array_equal(jit(function)(many), np.resize(expected, many.shape))
    np.testing.assert_array_equal(jit(lambda x: lax.map(function, x))(many), np.resize(expected, many.shape))
    with interceptor.override(num_threads=1):
        np.testing.assert_array_equal(jit(lambda x: lax.map(function, x))(many), np.resize(expected, many.shape))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("exponent", [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.3])
def test_powers_with_constant_exponents(exponent, dtype):
    special_numbers = [0.0, -0.0, 1.0, -1.0, 1e30, -1e30, 1e-30, np.inf, -np.inf, np.nan, -2.5]
    x = np.array([*special_numbers, *RANDOM.uniform(0, 100, 20)], dtype)
    with np.errstate(all="ignore"):
        expected = np.power(x, np.full_like(x, exponent))  # Single exponents are treated in another way.
    actual = np.asarray(jit(lambda x: x**exponent)(x))
    np.testing.assert_allclose(actual, expected, rtol=4 * np.finfo(dtype).eps, atol=np.finfo(dtype).tiny)
    is_number = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(actual)[is_number], np.signbit(expected)[is_number])
    for i in range(len(x)):
        np.testing.assert_array_equal(jit(lambda x: x**exponent)(x[i : i + 1]), actual[i : i + 1])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_powers_of_two(dtype):
    x = np.array([0.0, -0.0, 1.0, -1.0, 10.5, -3.3, np.inf, -np.inf, np.nan, 2000, -2000], dtype)
    with np.errstate(all="ignore"):
        np.testing.assert_allclose(jit(lambda x: 2.0**x)(x), np.exp2(x), rtol=4 * np.finfo(dtype).eps)


@pytest.mark.skipif(not vector_math_function("sin", "double", 1), reason="there are no functions for SIMD registers")
@pytest.mark.parametrize(
    "function",
    [
        lambda x: jnp.sin(-x),
        lambda x: jnp.tan(-x),
        lambda x: jnp.cos(jnp.abs(x)),
        lambda x: 2.0**x,
        lambda x: jnp.sin(x) + jnp.cos(x),
        lambda x: x ** (x + 1),
    ],
)
def test_loops_use_simd_instructions(function):
    """LLVM knows the functions of the C library and might replace them by others."""
    optimized = optimized_code(function, np.ones(1000))
    calls = [line for line in optimized.splitlines() if "call <" in line and "@_ZGV" in line]
    assert len(calls) > len(re.findall(r"^define .*@single_", optimized, re.MULTILINE))


def split(x):
    """The upper and the lower half of the digits."""
    scaled = (2.0**27 + 1) * x
    upper = scaled - (scaled - x)
    return upper, x - upper


def exact_product(x, y):
    """A rounded product and its error, by the algorithm of Dekker."""
    product = x * y
    (x_upper, x_lower), (y_upper, y_lower) = split(x), split(y)
    return product, ((x_upper * y_upper - product) + x_upper * y_lower + x_lower * y_upper) + x_lower * y_lower


@pytest.mark.parametrize("shape", [(), (3,), (24, 3), (1000,)])
def test_errors_of_products(shape):
    """Fused operations must not use a more precise product than the one that the program returns."""
    x, y = RANDOM.normal(size=(2, *shape))
    product, error = map(np.ravel, jit(exact_product)(x, y))
    for *factors, rounded, difference in zip(x.ravel(), y.ravel(), product, error):
        first, second, *terms = map(Fraction, map(float, (*factors, rounded, difference)))
        assert first * second == sum(terms)


def test_products_for_several_additions():
    """LLVM must not fuse only one of the additions with the multiplication."""

    def program(x, y, z):
        product = x * y
        return product + z, jnp.expand_dims(product, 0) - y, x * z + y

    code = optimized_code(program, 1.0, 2.0, 3.0)
    assert len(re.findall(r"= fmul double", code)) == 1 and len(re.findall(r"= fmul contract double", code)) == 1
