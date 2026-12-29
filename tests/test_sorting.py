"""Sorting, and finding the largest elements, for arrays of all lengths and in all kinds of order."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compile_only, interceptor, jit
from jax import lax

from jax_llvm.compiler.operations import sorting

LENGTHS = [1, 2, 7, 8, 9, 17, 31, 64, 127, 129, 500, 1025]
SPECIAL_NUMBERS = [0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan, 1.0]
ORDERS = {
    "random": lambda rng, length: rng.normal(size=length),
    "few values": lambda rng, length: rng.integers(0, 5, length).astype(float),
    "ascending": lambda rng, length: np.arange(length) / 7,
    "descending": lambda rng, length: -np.arange(length) / 7,
    "special numbers": lambda rng, length: rng.choice(SPECIAL_NUMBERS, length),
}


@pytest.fixture(params=["usual sizes", "small sizes"])
def sizes(request, monkeypatch):
    """Small arrays consist of many blocks, pieces and parts as well if these are small."""
    if request.param == "small sizes":
        monkeypatch.setattr(sorting.LARGEST_BLOCK, "default", 32)
        monkeypatch.setattr(sorting.SMALLEST_PIECE, "default", 4)
        monkeypatch.setattr(sorting.LARGEST_PIECE, "default", 16)
        monkeypatch.setattr(sorting.SKIPPED_ELEMENTS, "default", 3)


def total_order(array):
    """Integers whose order is that of the floating-point numbers, including zeros with a sign and NaN."""
    bits = array.view(np.int64)
    return np.where(bits < 0, bits ^ np.int64(2**63 - 1), bits)


@pytest.mark.parametrize("length", LENGTHS)
def test_order_of_equal_elements(length, sizes):
    sort = jit(lambda x: (jnp.sort(x), jnp.argsort(x, stable=True)))
    for create in ORDERS.values():
        x = create(np.random.default_rng(0), length)
        values, positions = sort(x)
        np.testing.assert_array_equal(values, np.sort(x))
        np.testing.assert_array_equal(positions, np.argsort(x, kind="stable"))


@pytest.mark.parametrize("length", LENGTHS[4:])
def test_largest_elements(length, sizes):
    for count in (1, 5, length // 3):
        find_largest = jit(lambda x, count=count: lax.top_k(x, count))
        for create in ORDERS.values():
            x = create(np.random.default_rng(0), length)
            expected = np.argsort(-1 - total_order(x), kind="stable")[:count]
            values, positions = find_largest(x)
            np.testing.assert_array_equal(positions, expected)
            np.testing.assert_array_equal(values, x[expected])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "int8", "uint32", "int64", "bool", "complex64"])
def test_types(dtype, sizes):
    x = jnp.asarray(40 * np.random.default_rng(0).normal(size=(3, 70)), dtype)
    assert_matches_jax(lambda x: (jnp.sort(x), jnp.argsort(x, axis=0), jnp.sort(x, axis=0, descending=True)), x)
    if dtype not in ("bool", "complex64"):
        assert_matches_jax(lambda x: (lax.top_k(x, 3), lax.top_k(x, 60)), x)


def test_several_columns(sizes):
    """Some arrays are sorted by the elements of others."""
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, 4, (2, 300))
    values = rng.normal(size=300)
    assert_matches_jax(lambda a, b, c: lax.sort((a, b, c), num_keys=2), first, second, values)
    assert_matches_jax(lambda a, b, c: jnp.lexsort((c, b, a)), first, second, values)
    assert_matches_jax(
        lambda a, c: jax.vmap(lambda a, c: lax.sort((a, c)))(a, c), first.reshape(6, 50), values.reshape(6, 50)
    )


def test_dimensions(sizes):
    x = np.random.default_rng(0).normal(size=(5, 90, 4))
    assert_matches_jax(lambda x: [jnp.sort(x, axis=axis) for axis in range(3)], x)
    assert_matches_jax(lambda x: [lax.approx_max_k(x, 3, reduction_dimension=axis) for axis in range(3)], x)
    assert_matches_jax(lambda x: (jnp.sort(x[:, ::2], axis=1), jnp.median(x, axis=1), jnp.sort(2 * x, axis=None)), x)
    assert_matches_jax(lambda x: (jnp.sort(x[:0], axis=1), lax.top_k(x, 0), jnp.sort(jnp.ones_like(x), axis=1)), x)


def test_long_arrays():
    rng = np.random.default_rng(0)
    x = rng.normal(size=100_003)
    np.testing.assert_array_equal(jit(jnp.sort)(x), np.sort(x))
    for count in (3, 1000, 50_000):
        values, positions = jit(lambda x, count=count: lax.top_k(x, count))(x)
        np.testing.assert_array_equal(positions, np.argsort(-x, kind="stable")[:count])
        np.testing.assert_array_equal(values, x[positions])


@pytest.mark.parametrize("thread_count", [1, 2, 16])
def test_choice_of_algorithm(thread_count):
    """Only a few elements are selected; it is better to sort everything if many are needed or the array is short."""

    def parts(length, count):
        return sorting._parts_for_selection(length, count, thread_count)

    assert parts(1_000_000, 10) == thread_count
    assert parts(1000, 5) >= 1
    assert parts(20, 5) == parts(1000, 900) == 0
    assert (parts(1_000_000, 100_000) == 0) == (thread_count > 1)


def test_top_k_of_all_elements():
    """If the results have the shape of the operand, its last dimension must not be mistaken for a batch."""

    def program(x):
        return lax.fori_loop(0, 5, lambda _, y: jnp.sin(y) + lax.top_k(jnp.cos(y), y.shape[-1])[0], x)

    with interceptor.override(num_threads=4, thread_start_time=0):
        assert_matches_jax(program, np.arange(5000.0).reshape(1, -1))


@pytest.mark.structure
@pytest.mark.parametrize("count", [3, 20])
def test_threads_share_batches(count):
    """Different rows are independent of each other, so a loop is executed for a part of them by each thread."""

    def program(x):
        return lax.fori_loop(0, 5, lambda _, y: jnp.sin(y) + lax.top_k(jnp.cos(y), count)[0][:, -1:], x)

    with interceptor.override(num_threads=4, thread_start_time=0):
        assert_matches_jax(program, np.arange(20_000.0).reshape(-1, 20))
        assert any("while" in loop or "parts" in loop for loop in compile_only(program, np.ones((1000, 20))).loops)
