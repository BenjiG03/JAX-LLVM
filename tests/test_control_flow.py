"""Loops, branches, calls, callbacks and transformations."""

import functools
import re
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, assert_trees_match, compile_only, interceptor, jit, jit_with_xla
from jax import lax

from jax_llvm.compiler.legalization import inline_small_functions

VECTOR = np.random.default_rng(1).normal(size=12)


def test_fori_loop_scalars():
    assert_matches_jax(lambda x: lax.fori_loop(0, 10, lambda i, s: s * 1.1 + i, x), 1.5)


def test_nested_loops():
    def outer(i, state):
        return lax.fori_loop(0, i, lambda j, s: s + i * j * jnp.sin(s), state)

    assert_matches_jax(lambda x: lax.fori_loop(0, 6, outer, x), VECTOR, tolerance=1e-8)  # amplifies rounding errors


def test_unrolled_loop():
    """Every result is used several times, so that the number of paths through the expression is enormous."""

    def program(x, count):
        for _ in range(count):
            x = x * x * 0.5 + jnp.cos(x) * 0.1
        return x

    assert_matches_jax(lambda x: program(x, 300), VECTOR)
    assert_matches_jax(jax.grad(lambda x: jnp.sum(program(x, 60))), VECTOR)


def test_while_loop_with_swapped_state():
    def body(state):
        i, a, b, total = state
        return i + 1, b, a + 1, total + a @ b

    assert_matches_jax(lambda x: lax.while_loop(lambda s: s[0] < 7, body, (0, x, 2 * x, 0.0)), VECTOR)


def test_while_loop_never_entered():
    assert_matches_jax(lambda x: lax.while_loop(lambda s: s[0] < 0, lambda s: (s[0] + 1, s[1] * 2), (0, x + 1)), VECTOR)


def test_loop_reads_neighbours():
    def smooth(_, u):
        return u.at[1:-1].set(0.25 * u[:-2] + 0.5 * u[1:-1] + 0.25 * u[2:])

    assert_matches_jax(lambda x: lax.fori_loop(0, 5, smooth, x), VECTOR)
    assert_matches_jax(lambda x: lax.fori_loop(0, 5, lambda _, u: jnp.roll(u, 1) + u[::-1], x), VECTOR)


def neighbors(x):
    return jnp.roll(x, 1) - 0.5 * jnp.roll(x, -1)


# Variables that cannot be updated in place, because their old elements are still needed.
STEPS = {
    "neighbors": (lambda i, s: (neighbors(s[0]), *s[1:])),
    "leapfrog": lambda i, s: (s[1], 0.1 * neighbors(s[1]) - s[0], *s[2:]),
    "exchanged": lambda i, s: (s[1], s[0], *s[2:]),
    "rotated": lambda i, s: (s[1], s[2], s[0] + i, *s[3:]),
    "one result for two variables": lambda i, s: ((y := neighbors(s[0] + s[1])), y, *s[2:]),
    "different shapes": lambda i, s: (neighbors(s[0]), s[1] + s[3].sum(), s[2][::-1], s[3].T[::-1].T + s[0][0]),
    "partial updates": lambda i, s: (s[0].at[i].set(s[1][-1]), s[1].at[1:].set(s[0][:-1]), *s[2:]),
    "sometimes": lambda i, s: (jax.lax.cond(i % 3 == 1, lambda: neighbors(s[0]), lambda: s[0]), *s[1:]),
    "either": lambda i, s: jax.lax.cond(i % 2 == 0, lambda: (neighbors(s[1]), *s[1:]), lambda: (s[2], s[0], *s[2:])),
    "nested": lambda i, s: (lax.fori_loop(0, i, lambda j, x: neighbors(x) + j, s[0]), s[0], *s[2:]),
    "old and new": lambda i, s: ((y := neighbors(s[0])), s[0] - y, s[1] * y, *s[3:]),
}


@pytest.mark.parametrize("size", [5, 300])  # short arrays are stored on the stack
@pytest.mark.parametrize("name", STEPS)
def test_loops_that_need_two_copies_of_an_array(name, size):
    random = np.random.default_rng(0)
    state = (*random.normal(size=(3, size)), random.normal(size=(3, size)))

    def program(count, state):
        final = lax.fori_loop(0, count, STEPS[name], state)
        again = lax.fori_loop(0, 2, STEPS[name], final)
        return final, again, state, final[0] + state[0]

    for count in (0, 1, 2, 5):
        assert_matches_jax(program, count, state)
    assert_matches_jax(lambda state: program(3, state), state)

    def outputs(state):
        return lax.scan(lambda s, i: (STEPS[name](i, s), (s[0][:3], s[0].sum())), state, jnp.arange(4))

    assert_matches_jax(outputs, state)
    batch = jax.tree.map(lambda x: np.stack([x, x + 1, 2 * x]), state)
    assert_matches_jax(lambda batch: lax.map(lambda state: program(3, state), batch), batch)
    assert_matches_jax(lambda batch: jax.vmap(program)(jnp.arange(3), batch), batch)


def test_loop_with_shared_initial_values():
    def program(x):
        first, second = lax.fori_loop(0, 3, lambda i, s: (s[0] + s[1], s[1] * 2), (x, x))
        return first, second, x

    assert_matches_jax(program, VECTOR)


def test_loop_uses_initial_value_in_body():
    def program(x):
        y = x * 2
        return lax.fori_loop(0, 4, lambda i, s: s + y, y), y

    assert_matches_jax(program, VECTOR)


def test_scan():
    def step(carry, x):
        carry = carry * 0.9 + x
        return carry, (carry, x**2)

    assert_matches_jax(lambda xs: lax.scan(step, 0.0, xs), VECTOR)
    assert_matches_jax(lambda xs: lax.scan(step, 0.0, xs, reverse=True), VECTOR)
    assert_matches_jax(lambda xs: lax.scan(step, jnp.zeros(3), xs.reshape(4, 3)), VECTOR)
    assert_matches_jax(lambda xs: lax.scan(step, 0.0, xs, unroll=5), VECTOR)


def test_map():
    assert_matches_jax(lambda xs: lax.map(lambda x: jnp.sum(jnp.sin(x) * jnp.arange(4)), xs), VECTOR)
    assert_matches_jax(lambda xs: lax.map(jnp.cos, xs, batch_size=5), VECTOR)


def test_cond():
    def program(x, flag):
        a = lax.cond(flag, lambda: x + 1, lambda: x * 2)
        b, c = lax.cond(x[0] > 0, lambda v: (v.sum(), v), lambda v: (v.prod(), v[::-1]), x)
        return a, b, c

    for flag in (True, False):
        assert_matches_jax(program, VECTOR, flag)
        assert_matches_jax(program, -VECTOR, flag)


def test_cond_updates_buffer_in_branches():
    def body(i, buffer):
        return lax.cond(i % 2 == 0, lambda b: b.at[i].set(i * 1.0), lambda b: b, buffer)

    assert_matches_jax(lambda x: lax.fori_loop(0, 12, body, x), VECTOR)

    def three_way(i, state):
        buffer, other = state
        return lax.switch(
            i % 3,
            [
                lambda: (buffer.at[i].add(1.0), other),
                lambda: (buffer, other.at[0].set(buffer[i])),
                lambda: (other, buffer),
            ],
        )

    assert_matches_jax(lambda x: lax.fori_loop(0, 11, three_way, (x, x + 1)), VECTOR)


def test_switch():
    branches = [lambda x: x + 1, lambda x: x * 2, lambda x: jnp.sin(x), lambda x: x[::-1]]
    for index in (-1, 0, 1, 2, 3, 9):
        assert_matches_jax(lambda i, x: lax.switch(i, branches, x), index, VECTOR)
    assert_matches_jax(lambda i, x: lax.switch(i, branches[:1], x), 0, VECTOR)


def test_vmap_of_control_flow():
    def collatz(n):
        def body(state):
            n, count = state
            return jnp.where(n % 2 == 0, n // 2, 3 * n + 1), count + 1

        return lax.while_loop(lambda s: s[0] != 1, body, (n, 0))

    assert_matches_jax(jax.vmap(collatz), np.arange(1, 30))
    assert_matches_jax(jax.vmap(lambda x: lax.cond(x > 0, jnp.sin, jnp.cos, x)), VECTOR)
    assert_matches_jax(jax.vmap(lambda i, x: x.at[i].set(0.0)[::-1], in_axes=(0, None)), np.arange(5), VECTOR)


def test_derivatives():
    def loss(x):
        y = lax.scan(lambda c, v: (jnp.tanh(c * v + 0.1), c), 0.5, x)[1]
        return jnp.sum(y**2)

    assert_matches_jax(jax.value_and_grad(loss), VECTOR)
    assert_matches_jax(jax.hessian(loss), VECTOR[:5])
    assert_matches_jax(jax.jacfwd(lambda x: jnp.outer(x, x)), VECTOR[:4])
    assert_matches_jax(jax.grad(jax.checkpoint(loss)), VECTOR)
    assert_matches_jax(lambda x: jax.jvp(loss, (x,), (jnp.ones_like(x),)), VECTOR)


def test_large_state():
    x = np.random.default_rng(0).normal(size=(40, 50))

    def heat(_, u):
        laplacian = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
        return u.at[1:-1, 1:-1].add(0.1 * laplacian)

    assert_matches_jax(lambda u: lax.fori_loop(0, 20, heat, u), x)
    assert_matches_jax(lambda u: lax.scan(lambda c, _: (c.T.reshape(40, 50) * 0.5, c[0]), u, None, 5), x)


def test_nested_calls():
    @jax.jit
    def inner(x, y):
        return x * y, x.at[0].set(1.0)

    def program(x):
        a, b = inner(x, x + 1)
        c, d = inner(b, a)
        return a, b, c, d, x

    assert_matches_jax(program, VECTOR)


identity = jax.jit(lambda x: x)
exchanged = jax.jit(lambda x, y: (y, x, x))
shifted = jax.jit(lambda x: jnp.roll(identity(x), 1) + 1)
chosen = jax.jit(lambda is_sum, x, y: lax.cond(is_sum, lambda: x + y, lambda: x))
largest = jax.jit(lambda x: lax.reduce(x, -jnp.inf, lambda a, b: jnp.where(a > b, a, b), [0]))
sum_and_product = jax.jit(lambda x, y: (x + y, x * y))

PROGRAMS_WITH_SMALL_FUNCTIONS = {
    "arguments as results": lambda x: exchanged(x, exchanged(x + 1, x)[0] * 2),
    "nothing but a call": identity,
    "within each other": lambda x: shifted(shifted(x) * x),
    "arguments of nested operations": lambda x: chosen(x[0] > 0, chosen(x[1] > 0, x * 2, x), x),
    "calls of nested operations": lambda x: largest(x),
    "unused results": lambda x: (sum_and_product(x, x)[0], sum_and_product(x, x + 1)[1]),
    "in the body of a loop": lambda x: lax.scan(lambda s, y: (shifted(s) * y, identity(y)), x, x),
    "in a condition": lambda x: lax.while_loop(lambda s: identity(s).sum() < 100, lambda s: identity(s) + 1, x),
}


@pytest.mark.parametrize("name", PROGRAMS_WITH_SMALL_FUNCTIONS)
def test_small_functions_are_inlined(name):
    program = PROGRAMS_WITH_SMALL_FUNCTIONS[name]
    assert_matches_jax(program, VECTOR)
    module = jax.jit(lambda x: program(x)).lower(VECTOR).compiler_ir("stablehlo")
    assert "call @" in str(module)
    inline_small_functions(module)
    assert module.operation.verify() and "call @" not in str(module)


def test_static_arguments():
    @functools.partial(jit, static_argnames=("count", "mode"))
    def repeat(x, count, mode="add"):
        for _ in range(count):
            x = x + 1 if mode == "add" else x * 2
        return x

    assert repeat(1.0, 3) == 4.0
    assert repeat(1.0, count=3, mode="double") == 8.0
    assert repeat(1.0, 2, mode="double") == 4.0
    assert jit(lambda n, x: x.reshape(n, -1), static_argnums=0)(3, VECTOR).shape == (3, 4)


def test_composition_with_jax():
    compiled = jit(lambda x: jnp.sum(jnp.sin(x) ** 2))
    np.testing.assert_allclose(jax.grad(compiled)(VECTOR), np.sin(2 * VECTOR))
    np.testing.assert_allclose(
        jax.vmap(compiled)(VECTOR.reshape(3, 4)), np.sum(np.sin(VECTOR.reshape(3, 4)) ** 2, axis=1)
    )


def test_pytrees_and_options():
    fun = lambda tree, *, scale: {"sum": tree["a"] + tree["b"][0], "scaled": (tree["a"] * scale, None)}  # noqa: E731
    tree = {"a": VECTOR, "b": [2.0, 3]}
    assert_trees_match(jit(fun)(tree, scale=2.0), jit_with_xla(fun)(tree, scale=2.0))
    with interceptor.override(fast_math=True):
        fast = jit(lambda x: jnp.sum(x / 3.0) + jnp.prod(x))(VECTOR)
    np.testing.assert_allclose(fast, np.sum(VECTOR / 3) + np.prod(VECTOR))


def test_methods():
    class Model:
        factor = 3.0

        @functools.partial(jit, static_argnums=0)
        def __call__(self, x):
            return x * self.factor

    np.testing.assert_allclose(Model()(VECTOR), 3 * VECTOR)


def test_results_do_not_alias():
    """Outputs of earlier calls must survive later calls, inputs must never be modified."""
    compiled = jit(lambda x: (x.at[0].set(100.0), x))
    original = VECTOR.copy()
    first = compiled(VECTOR)
    second = compiled(VECTOR + 1)
    np.testing.assert_array_equal(VECTOR, original)
    np.testing.assert_array_equal(first[1], original)
    np.testing.assert_array_equal(second[1], original + 1)


def test_large_constants():
    table = jnp.asarray(np.random.default_rng(0).normal(size=(100, 100)))
    assert_matches_jax(lambda x, i: table[i] * x + table.sum(), 2.0, 5)


def test_large_functions_are_compiled_once():
    @jax.jit
    def large(x, scale, flags):
        for shift in range(120):
            x = jnp.where(flags, jnp.sin(x) * scale, x + shift) - 0.1 * x
        return x, x.sum(), flags

    def program(x):
        # All results are used because JAX would create other functions without the unused ones.
        first, total, flags = large(x, 0.5, x > 0)
        second, total, reversed_flags = large(first[::-1], jnp.cos(total), flags[::-1])
        looped = lax.fori_loop(0, 3, lambda i, state: large(state[0], 0.1 * i, state[2]), (first, total, flags))
        return second, total, reversed_flags, looped, x

    assert_matches_jax(program, VECTOR, tolerance=1e-8)
    code = "".join(compile_only(program, VECTOR).llvm_texts)
    assert len(set(re.findall(r"define .*@(function\d+)_", code))) == 2  # the program itself and ``large``


def test_calls_from_several_threads():
    """The native code runs without Python's global lock; calls must not share temporary memory."""

    def program(x):
        ordered = jnp.sort(jnp.sin(x)) + x[::-1]
        return jnp.cumsum(ordered @ jnp.ones((400, 400))) + ordered

    compiled = jit(program)
    inputs = [np.random.default_rng(seed).normal(size=400) for seed in range(32)]
    expected = [compiled(x) for x in inputs]
    with ThreadPoolExecutor(8) as pool:
        for _ in range(10):
            for actual, desired in zip(pool.map(compiled, inputs), expected):
                np.testing.assert_array_equal(actual, desired)
