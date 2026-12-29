"""Sequences of short operations that are executed together for parts of a batch."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import compare_repeatedly, compile_only, interceptor, jit
from jax import lax

from jax_llvm.compiler import batch_splitting, execution_estimates, parallel, tiles

RANDOM = np.random.default_rng(0)
VECTORS = RANDOM.normal(size=(301, 3))
MATRICES = RANDOM.normal(size=(301, 3, 3))
WEIGHTS = [RANDOM.normal(size=shape) for shape in ((3, 16), (16, 16), (16, 3))]
FACTORS = RANDOM.normal(size=301)
INDICES = RANDOM.integers(0, 3, 301)


@pytest.fixture(autouse=True)
def as_many_groups_as_possible(monkeypatch, parallelize_all):
    """Also of short operations, and if they need no more than one loop anyway."""
    monkeypatch.setattr(parallel.ThreadCosts, "loop_overhead", 1_000_000)
    monkeypatch.setattr(batch_splitting.MAXIMUM_NESTING, "default", 8)
    monkeypatch.setattr(batch_splitting.LONG_LOOP_SHARE, "default", 1)
    monkeypatch.setattr(execution_estimates.Loops, "is_single", False)


@pytest.fixture
def smallest_tiles(monkeypatch):
    """As if arrays always took up much more memory than the cache."""
    monkeypatch.setattr(tiles.MINIMUM_TILED_TIME, "default", 0)
    monkeypatch.setattr(tiles.MINIMUM_ITERATED_TIME, "default", 0)
    monkeypatch.setattr(tiles.UNCACHED_OVERHEAD, "default", 1000)
    monkeypatch.setattr(tiles.CACHE_TIME_PER_BYTE, "default", 1000)
    monkeypatch.setattr(tiles.SMALLEST_GAIN, "default", 0)
    monkeypatch.setattr(tiles.CHEAP_PARTIAL_RESULTS, "default", 1000)
    for name in "peak_bytes", "stored_bytes":
        monkeypatch.setattr(execution_estimates.Loops, name, property(lambda self: 1e9, lambda self, value: None))


def choose_plan(monkeypatch, number):
    """Split arrays in another way than the best one."""
    find_plans = batch_splitting.BatchSplitter.plans

    def one_plan(self, *arguments):
        plans = find_plans(self, *arguments)
        return [dataclasses.replace(plans[number % len(plans)], time=0)] if plans else []

    monkeypatch.setattr(batch_splitting.BatchSplitter, "plans", one_plan)


def network(weights, x):
    for weight in weights:
        x = jnp.tanh(x @ weight)
    return x


def loss(weights, inputs, targets):
    return jnp.mean((jax.vmap(network, (None, 0))(weights, inputs) - targets) ** 2)


def rotate(axis, x):
    axis = axis / jnp.linalg.norm(axis)
    return x * jnp.cos(0.3) + jnp.cross(axis, x) * jnp.sin(0.3) + axis * jnp.dot(axis, x) * (1 - jnp.cos(0.3))


def reductions(x):
    y = jnp.sin(x) + x
    return y, y.sum(0), y.max(0), y.min(0), jnp.prod(1 + y / 100, 0), jnp.sum(y), jnp.any(y > 3, 0), jnp.all(y > -3, 0)


def few_steps(x):
    """The number of iterations is known, and one variable of the loop does not change."""
    scale, y = lax.fori_loop(0, 3, lambda i, s: (s[0], jnp.sin(s[1]) * s[0] + i), (x[0], x))
    return scale, y * 2


def newton(x):
    """The number of iterations depends on the numbers."""
    return lax.while_loop(lambda y: jnp.abs(y * y - x) > 1e-9, lambda y: (y + x / y) / 2, x + 1)


@jax.jit
def stretch(x, y):
    return jnp.exp(-(x**2)) * y, jnp.sqrt(1 + x * x)


def repeated_calls(x):
    y, z = stretch(x, x)
    y, z = stretch(y, z)
    return stretch(z, y)


def constants(x):
    return (x * FACTORS[:, None] + jnp.asarray(WEIGHTS[0][:, 0])) * jnp.arange(301.0)[:, None] + VECTORS[::-1]


def separated(x):
    """Cumulative sums and sorting concern the whole batch."""
    x = jnp.cumsum(jnp.sin(x) * 2, axis=0)
    x = jnp.sort(jnp.cos(x) + x, axis=0)
    return jnp.tanh(x) * 3 - x


def repeated_results(x):
    y = jnp.sin(x) + 1
    total = jnp.sum(y * x, axis=1)
    return y, y, jnp.broadcast_to(total[:, None], (301, 40)), total, y.T, x


def pieces(x, start):
    window = lax.dynamic_slice(x, (start,), (2,))
    return x.at[start].add(window[0]), jnp.take(x, jnp.array([2, 0, start])), jnp.concatenate([x, window])


def random_numbers(key):
    first, second = jax.random.split(key)
    return jax.random.normal(first, (3,)) + jax.random.uniform(second, (3,)), jax.random.randint(first, (2,), 0, 100)


def branches(index, x):
    return lax.switch(index, [jnp.sin, lambda x: x * 2, lambda x: x[::-1]], x) + 1


def smooth(image, kernel):
    return jnp.tanh(lax.conv_general_dilated(image[None, None], kernel[None, None], (1, 1), "SAME")[0, 0]) + image


def two_stages(x):
    """The second stage reads neighbors in the batch, which have to be complete by then."""
    y = jnp.sin(x) + jnp.roll(x, 1, axis=0)
    return jnp.cos(y) * jnp.exp(-y) * (3 * y) + jnp.roll(y, 1, axis=0)


def half_steps(spins):
    """Random numbers for the second half can be drawn as soon as the first half begins, but take up memory then."""
    colors = jnp.indices(spins.shape).sum(0) % 2

    def half_step(spins, color, key):
        neighbors = jnp.roll(spins, 1, 0) + jnp.roll(spins, -1, 0) + jnp.roll(spins, 1, 1)
        is_flipped = jax.random.uniform(key, spins.shape) < jnp.exp(-0.5 * spins * neighbors)
        return jnp.where(is_flipped & (colors == color), -spins, spins)

    first, second = jax.random.split(jax.random.key(3))
    return half_step(half_step(spins, 0, first), 1, second)


def stages_with_sums(x):
    """Sums over the batch and the results are needed at once, even if later stages use them as well."""
    first = jnp.sqrt(x * x + 1)
    total = jnp.sum(jnp.tanh(first), axis=0)
    second = first / total + jnp.cumsum(first, axis=0) * jnp.log(first)
    return first, second * 2, jnp.max(second), jnp.exp(-first) * second[::-1]


def updates_of_the_first_row(x, columns):
    """There are only indices of columns."""
    numbers = lax.ScatterDimensionNumbers((), inserted_window_dims=(0, 1), scatter_dims_to_operand_dims=(1,))
    return jnp.cos(lax.scatter_add(jnp.sin(x) * 2, columns[:2, None], jnp.array([3.0, 4.0]), numbers)) + x


GROUPS = {
    "network": (jax.vmap(network, (None, 0)), WEIGHTS, VECTORS),
    "gradient of a network": (jax.value_and_grad(loss), WEIGHTS, VECTORS, VECTORS),
    "gradient for each input": (jax.vmap(jax.grad(loss, 1), (None, 0, 0)), WEIGHTS, VECTORS[:, None], VECTORS[:, None]),
    "rotations": (jax.vmap(rotate), VECTORS, VECTORS[::-1]),
    "another dimension": (jax.vmap(rotate, (1, 1), 1), VECTORS.T, VECTORS[::-1].T),
    "two dimensions": (jax.vmap(jax.vmap(rotate)), VECTORS[:300].reshape(20, 15, 3), VECTORS[1:].reshape(20, 15, 3)),
    "fewer elements than threads": (jax.vmap(rotate), VECTORS[:3], VECTORS[3:6]),
    "reductions": (reductions, VECTORS),
    "solutions": (jax.vmap(lambda a, b: jnp.linalg.solve(a @ a.T + jnp.eye(3), b)), MATRICES, VECTORS),
    "eigenvalues": (jax.vmap(lambda a: jnp.linalg.eigvalsh(a + a.T) * 2 + 1), MATRICES),
    "short loops": (jax.vmap(few_steps), VECTORS),
    "loops of unknown length": (lambda x: jnp.log(jax.vmap(newton)(jnp.exp(x))) * 2, FACTORS),
    "repeated calls": (repeated_calls, VECTORS),
    "constants": (constants, VECTORS),
    "separated": (separated, VECTORS),
    "independent arrays": (lambda x, y: (jnp.sin(x) @ WEIGHTS[0], jnp.cos(y) * y + 1), VECTORS, FACTORS),
    "two stages": (two_stages, VECTORS),
    "half steps": (half_steps, np.sign(MATRICES[..., 0])),
    "stages with sums": (stages_with_sums, VECTORS),
    "repeated results": (repeated_results, VECTORS),
    "pieces": (jax.vmap(pieces), VECTORS, INDICES),
    "updates of the first row": (updates_of_the_first_row, VECTORS, INDICES),
    "random numbers": (lambda seeds: jax.vmap(random_numbers)(jax.vmap(jax.random.key)(seeds)), np.arange(301)),
    "branches": (jax.vmap(branches), INDICES, VECTORS),
    "convolutions": (jax.vmap(smooth), RANDOM.normal(size=(40, 6, 5)), RANDOM.normal(size=(40, 3, 3))),
    "single precision": (jax.vmap(rotate), VECTORS.astype(np.float32), VECTORS[::-1].astype(np.float32)),
    "complex numbers": (lambda x: jnp.sum(jnp.exp(1j * x) * x, axis=1) + 1, VECTORS),
    "integers": (lambda x: (x * 3 // 2 + jnp.arange(301), jnp.sum(x % 2), jnp.bitwise_xor.reduce(x)), INDICES),
}  # fmt: skip


@pytest.mark.parametrize("name", GROUPS)
def test_groups(name):
    loops = compare_repeatedly(*GROUPS[name])
    assert any("operations for a batch of" in loop for loop in loops)


@pytest.mark.parametrize("way", range(4))
@pytest.mark.parametrize("name", GROUPS)
def test_any_way_to_split_the_arrays(name, way, monkeypatch):
    """Correct results must not depend on the choice of the dimension, even if it is not sensible."""
    choose_plan(monkeypatch, way)
    compare_repeatedly(*GROUPS[name])


@pytest.mark.parametrize("name", GROUPS)
def test_tiles(name, smallest_tiles):
    """A single thread works on one part of the arrays after the other, so that they fit into its cache."""
    with interceptor.override(num_threads=1):
        loops = compare_repeatedly(*GROUPS[name])
    assert any("tiles" in loop for loop in loops) or name == "fewer elements than threads"


@pytest.mark.parametrize("way", range(3))
@pytest.mark.parametrize("name", GROUPS)
def test_any_way_to_choose_tiles(name, way, monkeypatch, smallest_tiles):
    choose_plan(monkeypatch, way)
    with interceptor.override(num_threads=1):
        compare_repeatedly(*GROUPS[name])


@pytest.mark.parametrize("name", GROUPS)
def test_tiles_of_several_threads(name, smallest_tiles):
    """Every thread divides its part of the arrays again."""
    compare_repeatedly(*GROUPS[name])


@pytest.mark.structure
def test_tiles_need_less_memory():
    def waves(x):
        for _ in range(5):
            x = jnp.sin(x) + 0.1 * jnp.roll(x, 1, axis=1)
        return x

    def temporary_bytes(tile_size, is_tiled):
        with interceptor.override(num_threads=1, tile_size=tile_size):
            compiled = compile_only(waves, RANDOM.normal(size=(1000, 100)))
        assert any("tiles" in loop for loop in compiled.loops) == is_tiled
        return compiled.program.layout.temporary_bytes

    large, medium, small = temporary_bytes(2**30, False), temporary_bytes(2**17, True), temporary_bytes(2**15, True)
    assert 2 * small < medium < 0.2 * large


@pytest.mark.parametrize("count", [1, 2, 4, 15, 16, 17, 64, 250])
def test_sizes_of_batches(count):
    compare_repeatedly(jax.vmap(rotate), VECTORS[:count], VECTORS[-count:])
    compare_repeatedly(jax.value_and_grad(loss), WEIGHTS, VECTORS[:count], VECTORS[-count:])


@pytest.mark.structure
def test_layers_of_equal_width_belong_to_one_group():
    """Dimensions of the same size, which many operations have in common, are not more important than the batch."""
    weights = [RANDOM.normal(size=shape) for shape in ((3, 32), (32, 32), (32, 3))]
    (loop,) = compare_repeatedly(jax.grad(loss), weights, VECTORS, VECTORS)
    assert "operations for a batch of 301" in loop


@pytest.mark.structure
def test_operations_on_both_sides_of_an_obstacle():
    first, second, third = [loop for loop in compare_repeatedly(separated, VECTORS) if "batch" in loop]
    assert all("operations for a batch of 301" in loop for loop in (first, second, third))


@pytest.mark.structure
@pytest.mark.parametrize("fun, limit", [(two_stages, 3.4), (half_steps, 9.6), (stages_with_sums, 5.8)])
def test_memory_between_stages(fun, limit):
    """What later stages can compute themselves is not stored for the whole batch; ``limit`` is a number of arrays."""
    x = RANDOM.normal(size=(1000, 50))
    assert compile_only(fun, x).program.layout.temporary_bytes < limit * x.nbytes


def test_callbacks_between_the_operations():
    received = []

    def program(x):
        y = jnp.cos(jnp.sin(x) * 2) + x
        jax.debug.callback(lambda value: received.append(float(value)), jnp.sum(y))
        jax.debug.callback(lambda value: received.append(float(value)), x[0, 0])  # does not depend on the sum
        z = jnp.exp(jnp.sin(y)) * y
        jax.debug.callback(lambda value: received.append(float(value)), z[1, 1])
        return z

    compiled = jit(program)
    expected = np.cos(np.sin(VECTORS) * 2) + VECTORS
    result = compiled(VECTORS)
    np.testing.assert_allclose(received, [np.sum(expected), VECTORS[0, 0], result[1, 1]], rtol=1e-12)
    assert any("operations for a batch of 301" in loop for loop in compile_only(program, VECTORS).loops)


@pytest.mark.structure
def test_short_operations_stay_in_one_thread():
    with interceptor.override(thread_start_time=4):
        assert not compare_repeatedly(jax.vmap(rotate), VECTORS[:50], VECTORS[-50:])
