"""Results that several operations need: they are either stored or calculated again."""

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import pytest
from comparison import assert_matches_jax, compile_only, interceptor
from jax import lax

from jax_llvm.compiler.legalization import merge_equal_operations

needs_merging = pytest.mark.skipif(jaxlib.__version__ == "0.10.0", reason="equal operations are not merged")
RANDOM = np.random.default_rng(0)
VECTOR = RANDOM.normal(size=5000)


def components(state):
    waves = jnp.sin(state)
    return jnp.sum(waves[0] ** 2), jnp.max(waves[1]), jnp.min(waves[2])


def overlapping_components(state):
    waves = jnp.sin(state)
    return jnp.sum(waves[:2] ** 2), jnp.max(waves[1:])


def two_reductions_of_doubled(x):
    return jnp.sum(2 * x), jnp.max((2 * x)[::-1])


def two_reductions_of_sines(x):
    return jnp.sum(jnp.sin(x)), jnp.max(jnp.sin(x)[::-1])


def difference_from_neighbor(x):
    y = 2 * x
    return y - jnp.roll(y, 1)


def argument_of_function(x):
    @jax.jit
    def norms(array):
        return jnp.sum(jnp.abs(array)), jnp.max(jnp.abs(array)), jnp.min(array)

    return norms(jnp.sin(x))


def initial_value_of_loop(x):
    start = jnp.sin(x)
    return lax.fori_loop(0, 3, lambda _, y: 0.5 * y + 1, start), start @ start


@needs_merging
@pytest.mark.structure
@pytest.mark.parametrize(
    "program, shape, stored_arrays",
    [
        (components, (3, 4000), 0),  # each element is only needed once
        (overlapping_components, (3, 4000), 1),
        (two_reductions_of_doubled, (12_000,), 0),  # it would not take less time to read the memory
        (two_reductions_of_sines, (12_000,), 1),
        (difference_from_neighbor, (12_000,), 1),  # otherwise the shifted elements would have to be stored
        (argument_of_function, (12_000,), 1),
        (initial_value_of_loop, (4000,), 1),
    ],
)
def test_expensive_results_are_stored(program, shape, stored_arrays):
    x = RANDOM.normal(size=shape)
    assert_matches_jax(program, x)
    with interceptor.override(num_threads=1):
        compiled = compile_only(program, x)
    assert compiled.program.layout.temporary_bytes == pytest.approx(stored_arrays * x.nbytes, abs=0.01 * x.nbytes)
    if program is not components:
        assert "".join(compiled.llvm_texts).count("call double @single_sin(") <= 1


def test_operations_whose_results_are_not_needed():
    """Copies of ``jnp.take`` for a part of the indices still contain the original broadcasts of small arrays."""

    def program(indices):
        return jnp.sum(jnp.sin(jnp.take(jnp.arange(5000.0), indices)))

    with interceptor.override(num_threads=2):
        assert_matches_jax(program, RANDOM.integers(0, VECTOR.size, 300_000))


def test_long_chains_of_shared_results():
    """If no result were stored, the first one would have to be calculated 2**40 times."""

    def program(x):
        for shift in range(1, 41):
            x = 0.4 * x + 0.6 * jnp.roll(x, shift)
        return x

    assert_matches_jax(program, VECTOR)


@needs_merging
def test_equal_operations_are_merged():
    """A branch can use what has been calculated before it, but not the other way round."""

    def program(x, y):
        products = jnp.sin(x) * y + jnp.sin(x)
        chosen = lax.cond(y[0] > 0, lambda: jnp.sin(x) + jnp.tanh(y), lambda: jnp.tanh(y))
        return products, chosen, jnp.tanh(y)

    assert_matches_jax(program, VECTOR, VECTOR[::-1])
    module = jax.jit(program).lower(VECTOR, VECTOR).compiler_ir("stablehlo")

    def counts():
        return [str(module).count(name) for name in ("stablehlo.sine", "stablehlo.tanh")]

    assert counts() == [3, 3]
    merge_equal_operations(module)
    assert module.operation.verify() and counts() == [1, 3]
