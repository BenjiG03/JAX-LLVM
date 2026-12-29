"""Sizes of the parts of a batch that a thread works on, one after the other."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compare_repeatedly, compile_only, interceptor
from jax import lax

from jax_llvm.compiler.tiles import SMALLEST_CACHE_SHARE, UNITS_PER_UNEVEN_TILE, UNROLLED_UNITS

RANDOM = np.random.default_rng(0)
NUMBERS = np.arange(1, 1001)


def collatz(n):
    """The number of iterations depends on the argument."""

    def step(state):
        number, count = state
        return jnp.where(number % 2 == 0, number // 2, 3 * number + 1), count + 1

    return lax.while_loop(lambda state: state[0] != 1, step, (n, 0))[1]


def average_of_sines(count, start=0.0):
    return lax.fori_loop(0, count, lambda i, average: 0.9 * average + jnp.sin(start + i * 0.1), 0.0)


def escape_time(x, y):
    def step(state):
        a, b, count = state
        return a * a - b * b + x, 2 * a * b + y, count + 1

    is_inside = lambda state: (state[0] ** 2 + state[1] ** 2 <= 4) & (state[2] < 60)
    return lax.while_loop(is_inside, step, (0.0, 0.0, 0))[2]


def rotate(axis, x):
    unit = axis / jnp.linalg.norm(axis)
    return x * jnp.cos(0.3) + jnp.cross(unit, x) * jnp.sin(0.3) + unit * jnp.dot(unit, x) * (1 - jnp.cos(0.3))


def rotate_repeatedly(axis, x, count=200):
    return lax.fori_loop(0, count, lambda _, x: rotate(axis, x), x)


def division(loops, unit):
    """How many units the first divided batch has, and the number of parts, for example of tiles."""
    for loop in loops:
        if match := re.search(rf"batch of (\d+) in (\d+) {unit}", loop):
            return tuple(map(int, match.groups()))
    raise AssertionError(f"no batch is divided into {unit}: {loops}")


@pytest.mark.parametrize("fun", [collatz, average_of_sines])
def test_tiles_of_uneven_loops(fun):
    """Every tile ends as soon as its own elements are finished."""
    with interceptor.override(num_threads=1):
        loops = compare_repeatedly(jax.vmap(fun), NUMBERS)
    assert division(loops, "tiles") == (1000, -(-1000 // UNITS_PER_UNEVEN_TILE.value))


def test_images_of_uneven_loops():
    """Both dimensions of a two-dimensional batch are divided."""
    x, y = np.linspace(-2, 0.5, 300), np.linspace(-1, 1, 60)
    image = jax.vmap(jax.vmap(escape_time, (0, None)), (None, 0))
    with interceptor.override(num_threads=1):
        loops = compare_repeatedly(image, x, y)
    assert {division([loop], "tiles")[0] for loop in loops if "tiles" in loop} == {60, 300}


@pytest.mark.structure
def test_uneven_loops_of_several_threads():
    """More parts balance the work better, but SIMD instructions have to remain efficient."""
    x = np.arange(4000)
    with interceptor.override(num_threads=8):
        _, even_parts = division(compare_repeatedly(jax.vmap(lambda n: average_of_sines(300, n)), x), "parallel parts")
        _, uneven_parts = division(compare_repeatedly(jax.vmap(average_of_sines), x), "parallel parts")
    assert 2 * even_parts < uneven_parts <= 4000 // UNITS_PER_UNEVEN_TILE.value


def test_tiles_that_fit_into_registers():
    """Loops that repeat calculations with a few numbers for every element of a batch."""
    axes, vectors = RANDOM.normal(size=(2, 1000, 3))
    with interceptor.override(num_threads=1):
        loops = compare_repeatedly(jax.vmap(rotate_repeatedly), axes, vectors)
    unit_count, tile_count = division(loops, "tiles")
    assert unit_count / tile_count <= UNROLLED_UNITS.value
    assert any("stored as the last dimension" in loop for loop in loops)


@pytest.mark.structure
def test_variables_of_loops_fit_into_the_smallest_cache():
    """Loops read and write their variables in every iteration."""

    def smooth(x):
        return lax.fori_loop(0, 50, lambda _, y: 0.6 * y + 0.2 * jnp.roll(y, 1) + 0.2 * jnp.roll(y, -1), x)

    x = RANDOM.normal(size=(800, 100))
    with interceptor.override(num_threads=1):
        unit_count, tile_count = division(compare_repeatedly(jax.vmap(smooth), x), "tiles")
        tile_size = interceptor.settings.tile_size
    assert unit_count / tile_count * x[0].nbytes < SMALLEST_CACHE_SHARE.value * tile_size


@pytest.mark.structure
@pytest.mark.parametrize("threads", [1, 4])
def test_long_loops_share_tiles_with_the_operations_around_them(threads):
    """Although the inner loop takes most of the time.  The outer one cannot be divided because of the exchange."""

    def step(_, state):
        axes, vectors = state
        axes = jax.vmap(rotate)(vectors, axes)
        vectors = jax.vmap(lambda axis, x: rotate_repeatedly(axis, x, count=20))(axes, vectors)
        return jax.vmap(rotate)(vectors, axes)[::-1], vectors

    axes, vectors = RANDOM.normal(size=(2, 1000, 3))
    with interceptor.override(num_threads=threads):
        loops = compare_repeatedly(lambda *state: lax.fori_loop(0, 3, step, state), axes, vectors)
    assert any(re.search(r"\d+ operations for a batch of 1000", loop) for loop in loops)


@pytest.mark.structure
def test_threads_do_not_exchange_whole_arrays():
    """The loop within ``jax.random`` takes most of the time, but its results need not be stored for all samples."""

    def estimate_pi(key):
        points = jax.random.uniform(key, (200_000, 2))
        return 4 * jnp.mean(jnp.sum(points**2, axis=1) < 1)

    key = jax.random.key(0)
    assert_matches_jax(estimate_pi, key)
    size_of_points = 200_000 * 2 * 8
    assert compile_only(estimate_pi, key).program.layout.temporary_bytes < size_of_points / 2


@pytest.mark.structure
def test_single_calculations_need_no_small_tiles():
    x = RANDOM.normal(size=(1000, 3))
    with interceptor.override(num_threads=1):
        loops = compile_only(jax.vmap(lambda x: jnp.sin(x) * jnp.sum(x**2)), x).loops
    assert not any("tiles" in loop for loop in loops)


@pytest.mark.parametrize("count", [1, 2, 7, 15, 16, 17, 31, 33, 100])
@pytest.mark.parametrize("threads", [1, 4])
def test_any_number_of_uneven_loops(count, threads, thread_mode):
    with interceptor.override(num_threads=threads):
        compare_repeatedly(jax.vmap(collatz), NUMBERS[-count:])
        compare_repeatedly(jax.vmap(jax.grad(lambda x: jnp.sin(x) * average_of_sines(5) + x**2)), NUMBERS[:count] / 7)
