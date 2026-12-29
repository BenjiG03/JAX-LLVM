"""Arrays whose dimensions are exchanged, on their own and within larger expressions."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compile_only, interceptor, jit, optimized_code
from jax import lax

RANDOM = np.random.default_rng(0)

ELEMENT_TYPES = ["bool", "int8", "int16", "bfloat16", "float16", "float32", "float64", "complex64", "complex128"]


def random_numbers(shape, dtype="float64"):
    dtype = jnp.dtype(dtype)
    if dtype.kind == "b":
        return RANDOM.random(shape) < 0.5
    if dtype.kind == "i":
        return RANDOM.integers(-100, 100, shape).astype(dtype)
    numbers = RANDOM.normal(size=shape)
    return (numbers + 1j * RANDOM.normal(size=shape) if dtype.kind == "c" else numbers).astype(dtype)


@pytest.mark.parametrize("dtype", ELEMENT_TYPES)
@pytest.mark.parametrize("shape", [(3, 3), (4, 100), (16, 16), (17, 35), (64, 64), (33, 130), (131, 8)])
def test_matrices(shape, dtype, thread_mode):
    matrix = random_numbers(shape, dtype)
    np.testing.assert_array_equal(jit(jnp.transpose)(matrix), matrix.T)


@pytest.mark.parametrize("shape", [(9, 10, 11), (33, 1, 20), (20, 37, 2), (5, 6, 7, 4), (3, 17, 2, 18)])
def test_any_order_of_dimensions(shape, thread_mode):
    """Elements that stay together are moved at once, and dimensions that stay together are treated like one."""
    array = random_numbers(shape, "float32")
    for permutation in itertools.permutations(range(len(shape))):
        np.testing.assert_array_equal(jit(lambda x: x.transpose(permutation))(array), array.transpose(permutation))


@pytest.mark.parametrize(
    "view",
    [
        lambda x: x.T[3:, 5:],
        lambda x: x.T[::-1],
        lambda x: x[::-1, ::-1].T,
        lambda x: x.T[:, ::2],
        lambda x: x[::3].T,
        lambda x: x.T.reshape(-1, 5),
        lambda x: x.reshape(7, 10, 5, 13).transpose(2, 0, 1, 3),
        lambda x: x.reshape(7, 10, 5, 13).transpose(2, 0, 1, 3).reshape(35, -1),
        lambda x: jnp.broadcast_to(x[:, None, :], (70, 9, 65)).transpose(2, 1, 0),
        lambda x: jnp.broadcast_to(x[:, :, None], (70, 65, 9)).transpose(1, 0, 2),
        lambda x: jnp.broadcast_to(x[:, 0, None], (70, 65)),
    ],
)
def test_views(view, thread_mode):
    x = random_numbers((70, 65))
    assert_matches_jax(view, x)
    assert_matches_jax(lambda x: 2 * view(x) + 1, x)


EXPRESSIONS = {
    "one operand": lambda x, y: x.T * 1.5,
    "both orders": lambda x, y: x.T + y,
    "result": lambda x, y: (x + 1).T,
    "function": lambda x, y: jnp.sin(x).T,
    "same array": lambda x, y: (x @ y + (x @ y).T) / 2,
    "choice": lambda x, y: jnp.where(x.T > y, x.T, y),
    "exchanged twice": lambda x, y: (x.T + 1).T * y.T,
    "one of two operands exchanged twice": lambda x, y: (x.T + y).T,
    "several results": lambda x, y: (x.T + y, x + y.T, x.T - 1),
    "slices": lambda x, y: x.T[1:] - x.T[:-1] + y[1:],
    "padding": lambda x, y: jnp.pad(x.T, 1)[2:, 1:-1] + y,
    "neighbors": lambda x, y: jnp.roll(x.T, 1, 0) + jnp.roll(x.T, 1, 1) + y,
    "sums": lambda x, y: (jnp.sum(x.T * y, 0), jnp.sum(x.T * y, 1), jnp.sum(x.T * y)),
    "used twice": lambda x, y: (lambda z: (z.T + z.sum(), z * 2))(x * x),
    "conversion": lambda x, y: x.astype("float32").T + y,
}


@pytest.mark.parametrize("name", EXPRESSIONS)
@pytest.mark.parametrize("shape", [(6, 6), (8, 8), (37, 50), (128, 128), (211, 10), (10, 211)])
def test_expressions(name, shape, thread_mode):
    """A loop copies a few rows of transposed operands before it uses them."""
    assert_matches_jax(EXPRESSIONS[name], random_numbers(shape), random_numbers(shape[::-1]))


@pytest.mark.parametrize("orders", [((2, 0, 1), (1, 2, 0)), ((2, 1, 0), (0, 2, 1)), ((1, 0, 2), (0, 1, 2))], ids=str)
@pytest.mark.parametrize("shape", [(5, 6, 7), (20, 33, 16), (3, 100, 40), (100, 3, 40), (2, 9, 300)])
def test_several_orders_in_one_expression(shape, orders, thread_mode):
    arrays = [random_numbers([shape[order.index(d)] for d in range(3)]) for order in orders]
    assert_matches_jax(lambda x, y: x.transpose(orders[0]) * 2 + jnp.cos(y.transpose(orders[1])), *arrays)


@pytest.mark.parametrize(
    "step",
    [
        lambda x: (x + x.T) / 2,
        lambda x: x.T - 1,
        lambda x: jnp.sin(x.T) + x,
        lambda x: x.at[3:20].add(0.1 * x.T[3:20]),
        lambda x: jnp.sin(x)[::-1].T,
    ],
)
@pytest.mark.parametrize("size", [8, 40, 100])
def test_arrays_that_replace_themselves(step, size, thread_mode):
    """No element may be overwritten before it has been read."""
    assert_matches_jax(lambda x: lax.fori_loop(0, 5, lambda i, x: step(x), x), random_numbers((size, size)))


def test_batches_of_matrices(thread_mode):
    matrices, vectors = random_numbers((50, 9, 12)), random_numbers((50, 9))
    assert_matches_jax(jax.vmap(lambda a, b: (a.T * b + 1, a.T @ b, a.T.ravel())), matrices, vectors)


@pytest.mark.structure
def test_memory_for_transposed_operands():
    """Only a few rows are copied, and nothing at all if the elements are in the right order in the end."""

    def temporary_memory(function):
        x = random_numbers((500, 500))
        return compile_only(function, x, x).program.layout.temporary_bytes

    with interceptor.override(num_threads=1):
        assert temporary_memory(lambda x, y: x.T + y) < 100_000
        assert temporary_memory(lambda x, y: (x.T + 1).T + y) < 1000


@pytest.mark.structure
def test_simd_instructions_for_short_rows(pytestconfig):
    """LLVM knows that an array which alternates between two places does not overlap with its next value."""
    if pytestconfig.getoption("--detect-races") == "loops":
        pytest.skip("the observed code does not use SIMD instructions")

    def repeat(x):
        return lax.fori_loop(0, 10, lambda i, x: jnp.sin(x[::-1]) + x, x)

    with interceptor.override(num_threads=1):
        assert "call double @single_sin" not in optimized_code(repeat, random_numbers((200, 8)))
