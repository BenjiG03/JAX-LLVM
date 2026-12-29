"""Loops whose iterations repeat the same computations, which are moved out of them."""

import collections

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, interceptor, jit
from jax import lax

from jax_llvm.compiler import mlir_reader as reader
from jax_llvm.compiler.analysis import Functions
from jax_llvm.compiler.loop_invariants import move_invariant_operations

RANDOM = np.random.default_rng(0)
VECTOR, MATRIX, SPECTRUM = RANDOM.normal(size=40), RANDOM.normal(size=(40, 40)), RANDOM.normal(size=(12, 12))
LONG_VECTOR, LARGE_MATRIX = RANDOM.normal(size=200), np.diag(RANDOM.uniform(1, 5, 200)) + 0.01


def repeat(step, count=5):
    """A program that applies a step function several times."""
    return lambda x, *constants: lax.fori_loop(0, count, lambda _, x: step(x, *constants), x)


def heat(u):
    frequencies = 2 * jnp.pi * jnp.fft.rfftfreq(u.size)
    return jnp.fft.irfft(jnp.fft.rfft(u) * jnp.exp(-(frequencies**2)), u.size)


def sinkhorn(state, cost):
    u, v = state
    kernel = jnp.exp(-cost)
    u = 1 / (kernel @ v)
    return u, 1 / (kernel.T @ u)


def descent(x, matrix, target):
    return x - 1e-3 * (matrix.T @ matrix @ x - matrix.T @ target)


def correlated_noise(x, matrix):
    factor = jnp.linalg.cholesky(matrix @ matrix.T + 40 * jnp.eye(len(x)))
    return 0.9 * x + factor @ jnp.sin(x)


def fixed_point(x, matrix, target):
    """The condition compares with a norm that never changes."""

    def is_unfinished(state):
        x, change, count = state
        return (jnp.linalg.norm(change) > 1e-3 * jnp.linalg.norm(target)) & (count < 50)

    def step(state):
        x, _, count = state
        change = 0.01 * (target - matrix @ x)
        return x + change, change, count + 1

    return lax.while_loop(is_unfinished, step, (x, target, 0))


def two_levels(x, matrix):
    """The inner loop repeats what does not change in the outer one, either."""
    return repeat(lambda x: repeat(lambda x: jnp.cos(x) + jnp.exp(matrix).sum(0) / 1e3, 3)(x) + 1, 4)(x)


def one_level(x, matrix):
    """The computation depends on the variable of the outer loop, but not on that of the inner one."""
    return repeat(lambda x: repeat(lambda y: jnp.cos(y) + jnp.tanh(jnp.outer(x, x)).sum(0), 3)(x), 4)(x)


@jax.jit
def diffusion(u, viscosity):
    k = jnp.fft.fftfreq(u.shape[0], 1 / u.shape[0])
    return jnp.fft.ifft2(jnp.fft.fft2(u) * jnp.exp(-viscosity * (k[:, None] ** 2 + k**2))).real


def two_calls(u):
    return repeat(lambda u: diffusion(diffusion(u, 1e-2) + 1, 1e-2))(u)


def one_branch(x, matrix):
    """Only a part of the iterations needs the result."""
    return lax.fori_loop(
        0, 6, lambda i, x: lax.cond(i % 2 == 0, lambda: x + jnp.exp(matrix).sum(0), lambda: x * 0.5), x
    )


def constant_variables(x, matrix):
    """One variable never changes; another one changes, but only after the first iteration."""

    def step(state, _):
        x, matrix, later = state
        return (x + jnp.sinh(matrix).sum(0) + jnp.arctan(later).sum(0), matrix, matrix), later[0]

    return lax.scan(step, (x, matrix, matrix + 1), None, 4)


# For each program the numbers of some operations that remain within loops
PROGRAMS = {
    "spectral method": (repeat(heat), (VECTOR,), {"exponential": 0, "fft": 2}),
    "kernel": (repeat(sinkhorn), ((VECTOR, VECTOR**2), MATRIX), {"exponential": 0, "dot_general": 2}),
    "matrix products": (repeat(descent), (VECTOR, MATRIX, VECTOR), {"dot_general": 1}),
    "factorization": (repeat(correlated_noise), (VECTOR, MATRIX), {"custom_call": 0, "dot_general": 1, "sine": 1}),
    "condition": (fixed_point, (LONG_VECTOR, LARGE_MATRIX, LONG_VECTOR + 1), {"sqrt": 1}),
    "two levels": (two_levels, (VECTOR, MATRIX), {"exponential": 0, "cosine": 1}),
    "one level": (one_level, (VECTOR, MATRIX), {"tanh": 1, "cosine": 1}),
    "batch": (jax.vmap(repeat(sinkhorn), (0, None)), ((MATRIX, MATRIX**2), MATRIX), {"exponential": 0}),
    "batch of loops": (  # JAX evaluates the condition again within each iteration
        jax.vmap(fixed_point, (0, None, 0)),
        (LARGE_MATRIX[:7], LARGE_MATRIX, LARGE_MATRIX[50:57]),
        {"sqrt": 2},
    ),
    "function": (repeat(diffusion), (SPECTRUM, 1e-2), {"exponential": 0, "fft": 2}),
    "function with two calls": (two_calls, (SPECTRUM,), {"exponential": 0, "fft": 4}),
    "one branch": (one_branch, (VECTOR, MATRIX), {}),
    "constant variables": (constant_variables, (VECTOR, MATRIX), {"sinh": 0}),
    "derivative": (
        jax.grad(lambda x: jnp.sum(lax.scan(lambda x, _: (heat(x), x[0]), x, None, 4)[0] ** 2)),
        (VECTOR,),
        {},
    ),
}


def operations_in_loops(fun, *args) -> collections.Counter:
    module = jax.jit(fun).lower(*args).compiler_ir("stablehlo")
    move_invariant_operations(module)
    assert module.operation.verify()
    functions, names = Functions(module), collections.Counter()

    def visit(entries, is_in_loop):
        for entry in entries:
            name = reader.operation_name(entry.operation)
            names[name.split(".")[-1]] += is_in_loop
            callee = reader.called_function(entry.operation)
            if callee is not None:
                visit(functions.uses(callee).operations, is_in_loop)
            for block in entry.nested_blocks:
                visit(block.operations, is_in_loop or name == "stablehlo.while")

    visit(functions.uses("main").operations, False)
    return names


@pytest.mark.parametrize("name", PROGRAMS)
def test_programs(name):
    fun, args, expected = PROGRAMS[name]
    remaining = operations_in_loops(fun, *args)
    assert {operation: remaining[operation] for operation in expected} == expected
    assert_matches_jax(fun, *args)


def test_results_are_only_stored_if_that_saves_time():
    """Reading an array from memory takes longer than adding a number to it."""
    assert operations_in_loops(repeat(lambda x, matrix: x + (matrix + 1.0).sum(0)), VECTOR, MATRIX)["reduce"] == 0
    assert operations_in_loops(repeat(lambda x, y: x * (y + 1.0)), VECTOR, VECTOR)["add"] >= 1


@pytest.mark.parametrize("is_known", [True, False])
def test_loops_without_iterations(is_known):
    def program(x, matrix, count):
        def step(x, _=None):
            return x + jnp.linalg.cholesky(matrix).sum(0)  # not a number

        if is_known:
            return repeat(step, 0)(x)
        return lax.while_loop(lambda state: state[1] < count, lambda state: (step(state[0]), state[1] + 1), (x, 0))[0]

    assert_matches_jax(program, VECTOR, -np.eye(40), 0)
    np.testing.assert_array_equal(jit(program)(VECTOR, -np.eye(40), 0), VECTOR)


def test_possibly_endless_loops_remain():
    """The outer loop has no iterations here, so the inner one must not be executed at all."""

    def program(x, limit, count):
        def endless(start):
            return lax.while_loop(lambda y: jnp.sum(jnp.exp(y)) >= 0, lambda y: y * 0.5, start)

        def step(state):
            return state[0] + endless(limit), state[1] + 1

        return lax.while_loop(lambda state: state[1] < count, step, (x, 0))[0]

    assert operations_in_loops(program, VECTOR, VECTOR, 0)["while"] == 1
    np.testing.assert_array_equal(jit(program)(VECTOR, VECTOR, 0), VECTOR)


def test_effects_occur_in_every_iteration():
    received = []

    def program(x, matrix):
        def step(x, i):
            jax.debug.callback(lambda total: received.append(float(total)), jnp.exp(matrix).sum(), ordered=True)
            return x + 1, None

        return lax.scan(step, x, jnp.arange(6))[0]

    np.testing.assert_allclose(jit(program)(VECTOR, MATRIX), VECTOR + 6)
    jax.effects_barrier()
    np.testing.assert_allclose(received, [np.exp(MATRIX).sum()] * 6)


def test_random_numbers_of_the_backend_differ():
    def program():
        return lax.map(lambda _: lax.rng_uniform(0.0, 1.0, (20,)), jnp.arange(4))

    assert operations_in_loops(program)["rng"] == 1
    assert len(np.unique(np.asarray(jit(program)()))) == 80


def test_functions_used_in_several_places():
    """A function keeps its own copy of the operations if others call it as well."""

    @jax.jit
    def transform(x, matrix):
        for number in range(60):  # too long to be repeated
            x = jnp.sin(x) + number
        return x + jnp.exp(matrix).sum(0)

    def program(x, matrix):
        first = repeat(transform)(x, matrix)
        return first + transform(first, matrix), repeat(transform, 3)(first, matrix + 1)

    assert_matches_jax(program, VECTOR, MATRIX)
    with interceptor.override(num_threads=1):
        assert_matches_jax(program, VECTOR, MATRIX)
