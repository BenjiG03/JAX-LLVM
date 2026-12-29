"""Reductions whose elements are combined in blocks, in any order of the dimensions."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, jit
from jax import lax

RANDOM = np.random.default_rng(0)


def special_numbers(shape, dtype):
    """Arrays with equal numbers, NaNs and infinities."""
    numbers = RANDOM.normal(size=shape) * 100
    yield numbers.astype(dtype)
    yield np.round(numbers / 60).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        yield np.where(RANDOM.random(shape) < 3 / numbers.size, np.nan, numbers).astype(dtype)
        yield np.where(RANDOM.random(shape) < 0.9, np.inf, numbers).astype(dtype)
        yield np.where(RANDOM.random(shape) < 0.9, -np.inf, numbers).astype(dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, np.int8, np.bool_])
@pytest.mark.parametrize("shape", [(1,), (3,), (8,), (13,), (1001,), (30, 5), (17, 30), (4, 5, 23), (6, 300)])
def test_position_of_extreme_elements(shape, dtype, thread_mode):
    """The first one counts, and NaNs count as extreme."""
    for axis in (None, *range(len(shape))):
        compiled = jit(lambda x: (jnp.argmin(x, axis), jnp.argmax(x, axis)))
        for numbers in special_numbers(shape, dtype):
            smallest, largest = compiled(numbers)
            np.testing.assert_array_equal(smallest, np.argmin(numbers, axis))
            np.testing.assert_array_equal(largest, np.argmax(numbers, axis))


@pytest.mark.parametrize("shape", [(0,), (1,), (5,), (8,), (11,), (100,), (40, 13), (6, 513), (4099,)])
def test_reducers_that_depend_on_the_order(shape, thread_mode):
    """The composition of affine functions is associative, but not commutative."""

    def compose(outer, inner):
        return outer[0] * inner[0], outer[0] * inner[1] + outer[1]

    slopes, offsets = RANDOM.choice([-1.0, 1.0], size=shape), RANDOM.integers(-5, 6, size=shape).astype(float)
    expected = np.ones(shape[:-1]), np.zeros(shape[:-1])
    for position in range(shape[-1]):
        expected = compose(expected, (slopes[..., position], offsets[..., position]))
    compiled = jit(lambda *arrays: lax.reduce(arrays, (1.0, 0.0), compose, (len(shape) - 1,)))
    for actual, correct in zip(compiled(slopes, offsets), expected):
        np.testing.assert_array_equal(actual, correct)


@pytest.mark.parametrize(
    "shape", [(1, 300), (3, 300), (4, 300), (9, 300), (9, 70), (6, 5), (3, 5, 70), (5, 2, 3, 80), (0, 9)]
)
def test_any_dimensions(shape, thread_mode):
    """Several rows are combined at once if the rows are long and the leading dimensions are reduced."""
    numbers = RANDOM.normal(size=shape)
    rank = len(shape)
    axes = [axes for count in range(1, rank + 1) for axes in itertools.combinations(range(rank), count)]

    def program(x):
        return [
            (
                x.sum(axis),
                jnp.sin(x).prod(axis),
                x.max(axis, initial=-1.0),
                (x > 0.5).any(axis),
                lax.reduce((x, 2 * x), (0.0, 1.0), lambda a, b: (a[0] + b[0], a[1] * b[1]), axis),
            )
            for axis in axes
        ]

    assert_matches_jax(program, numbers)
    assert_matches_jax(lambda x: [jnp.moveaxis(x, 0, -1).sum(axis) for axis in range(rank)], numbers)
    for axis in axes:  # XLA would add the initial value several times
        actual = jit(lambda x: lax.reduce(x, 2.5, lax.add, axis))(numbers)
        np.testing.assert_allclose(actual, numbers.sum(axis) + 2.5)
    if numbers.size:
        assert_matches_jax(lambda x: [(jnp.argmin(x, axis), jnp.ptp(x, axis)) for axis in range(rank)], numbers)


@pytest.mark.parametrize("shape", [(), (5,), (0,), (3, 300)])
def test_no_dimension_at_all(shape):
    """Each element is only combined with the initial value; JAX emits this for scalars."""
    numbers = RANDOM.normal(size=shape)
    both = lambda x: lax.reduce((x, -x), (0.0, 1.0), lambda a, b: (a[0] + b[0], a[1] * b[1]), ())  # noqa: E731
    actual = jit(lambda x: (lax.reduce(x, 0.5, lax.max, ()), both(x)))(numbers)
    jax.tree.map(np.testing.assert_array_equal, actual, (np.maximum(numbers, 0.5), (numbers, -numbers)))


@pytest.mark.parametrize("rows", [1, 2, 4, 7, 9])
def test_combinations_of_a_few_rows(rows, thread_mode):
    matrix, factors = RANDOM.normal(size=(rows, 1000)), RANDOM.normal(size=rows)
    assert_matches_jax(
        lambda a, x: (x @ a, jnp.einsum("i,ij->j", x, jnp.sin(a)), (x[:, None] * a).sum(0)), matrix, factors
    )
    assert_matches_jax(lambda a, x: (x @ a, a.sum(0)), matrix.astype(np.float32), factors.astype(np.float32))
    assert_matches_jax(lambda a, x: x @ a, matrix + 1j, factors * 1j)
    # The number of rows is only known when the program runs.
    count = lambda a, n: lax.fori_loop(0, n, lambda i, s: s + a[i], jnp.zeros(1000))  # noqa: E731
    assert_matches_jax(count, matrix, rows)


def test_derivatives_of_reductions(thread_mode):
    matrix = RANDOM.normal(size=(7, 300))
    assert_matches_jax(jax.grad(lambda a: jnp.sum(jax.nn.logsumexp(a, 0) ** 2)), matrix)
    assert_matches_jax(jax.grad(lambda a: jnp.sum(a.max(0) * a.min(0)) + a.std(0).sum()), matrix)


@pytest.mark.parametrize("shape, dtype", [((150, 2), np.float64), ((4, 150), np.float32)])
def test_rounding_of_products(shape, dtype):
    """Random programs differed from XLA because they computed the sine of such a product, or an index from it.

    The factors are multiplied in another order, so only the last digits differ: here by about 20 and 80 units, where
    XLA is wrong by 3 and 17.
    """
    factors = 1 + np.tanh(np.random.default_rng(0).integers(0, 11, shape)).astype(dtype) / 9
    exact = np.prod(factors.astype(np.longdouble))
    error = abs(np.asarray(jit(jnp.prod)(factors), np.longdouble) - exact)
    assert error < factors.size / 2 * np.finfo(dtype).eps * exact
