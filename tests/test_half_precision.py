"""Floating point numbers with 16 bits: every operation rounds its result, but sums are accumulated in single precision."""

import itertools

import comparison
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from comparison import assert_matches_jax, jit
from jax import lax

RANDOM = np.random.default_rng(9)
SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.3, 1000.0, np.inf, -np.inf, np.nan]


@pytest.fixture(params=[np.float16, ml_dtypes.bfloat16], ids=["float16", "bfloat16"])
def dtype(request):
    return request.param


def numbers(*shape):
    return RANDOM.normal(size=shape)


def test_comparisons(dtype):
    x, y = np.array(list(itertools.product(SPECIAL, SPECIAL)), dtype).T
    comparisons = (lax.eq, lax.ne, lax.lt, lax.le, lax.gt, lax.ge, lax.max, lax.min)
    assert_matches_jax(lambda x, y: [compare(x, y) for compare in comparisons], x, y)
    assert_matches_jax(lambda x: (jnp.sort(x), jnp.argmax(x), jnp.isnan(x), jnp.isfinite(x), jnp.signbit(x)), x)


@pytest.mark.parametrize("target", "bool int8 int32 uint8 uint32 float16 bfloat16 float32 float64 complex64".split())
def test_conversions(dtype, target):
    x = np.array([0.0, -0.0, 1.0, 2.5, 100.0, 0.001], dtype)
    assert_matches_jax(lambda x: (x.astype(target), jnp.real(x.astype(target)).astype(dtype)), x)
    assert_matches_jax(lambda: jnp.arange(5, dtype=dtype))


def test_neighbors(dtype):
    x, y = np.array(list(itertools.product(SPECIAL, SPECIAL)), dtype).T
    np.testing.assert_array_equal(jit(lax.nextafter)(x, y), np.nextafter(x, y))
    assert_matches_jax(lambda x: (jnp.spacing(x), jnp.spacing(x.astype(jnp.float32))), x[np.isfinite(x)])


def test_functions(dtype):
    x = np.abs(numbers(50)).astype(dtype)
    assert_matches_jax(lambda x: (x * x + 1, jnp.sin(x), jnp.exp(x), jnp.log1p(x), jnp.sqrt(x), x**1.5, abs(-x)), x)
    assert_matches_jax(lambda x: (lax.reduce_precision(x, 4, 3), lax.clamp(dtype(0.5), x, dtype(1))), x)


ACCUMULATIONS = {
    "all": lambda x, zero: lax.reduce(x, zero, lax.add, (0, 1)),
    "rows": lambda x, zero: lax.reduce(x, zero, lax.add, (0,)),
    "columns": lambda x, zero: lax.reduce(x, zero, lax.add, (1,)),
    "cumulative": lambda x, zero: (lax.cumsum(x, 0), lax.cumsum(x, 1, reverse=True)),
    "matrix_product": lambda x, zero: x.T @ x,
    "vector_product": lambda x, zero: (x[:, 0] @ x[:, 1], x.T @ x[:, 0]),
    "convolution": lambda x, zero: jnp.convolve(x[:, 0], x[:900, 1], mode="valid"),
    "collective": lambda x, zero: jax.vmap(lambda row: lax.psum(row, "rows"), axis_name="rows")(x),
}


@pytest.mark.parametrize("name", ACCUMULATIONS)
def test_accumulations(name, dtype):
    """If every partial sum were rounded, those of bfloat16 would not exceed 256."""
    accumulate, zero = ACCUMULATIONS[name], np.zeros((), dtype)
    tolerance = 0.06 if comparison.surroundings == "vmap" else 0  # XLA rounds some partial sums of batches
    for x in np.ones((3000, 5)), RANDOM.uniform(0.5, 1.5, (1000, 7)):
        assert_matches_jax(lambda x: accumulate(x, zero), x.astype(dtype), tolerance=tolerance)


@pytest.mark.parametrize("wider", [np.float32, np.float64, np.int32])
def test_products_with_wider_results(wider, dtype):
    dtype = np.int8 if wider is np.int32 else dtype
    shapes = [((3,), (3,)), ((3, 4), (4,)), ((2, 3), (3, 5)), ((40, 40), (40, 40))]
    for lhs, rhs in shapes:
        x, y = ((20 * numbers(*shape)).astype(dtype) for shape in (lhs, rhs))
        assert_matches_jax(lambda x, y: jnp.dot(x, y, preferred_element_type=wider), x, y, tolerance=1e-3)
    image, kernel = ((20 * numbers(*shape)).astype(dtype) for shape in ((2, 3, 9, 8), (4, 3, 3, 2)))
    if wider is not np.int32:
        convolve = lambda x, y: lax.conv(x, y, (1, 2), "SAME", preferred_element_type=wider)
        assert_matches_jax(convolve, image, kernel, tolerance=1e-3)
