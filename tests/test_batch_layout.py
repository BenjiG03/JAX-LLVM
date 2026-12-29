"""Batches that become the last dimension of the arrays, because this is faster for a single thread."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import compare_repeatedly, compile_only, interceptor
from jax import lax

RANDOM = np.random.default_rng(0)
VECTORS = RANDOM.normal(size=(24, 3))
MATRICES = RANDOM.normal(size=(24, 3, 4))
SQUARES = RANDOM.normal(size=(24, 3, 3))
CUBES = RANDOM.normal(size=(24, 2, 3, 4))
INDICES = RANDOM.integers(0, 3, (24, 2))
NUMBERS = RANDOM.normal(size=24)


@jax.jit
def stretch(x, scale):
    return jnp.exp(-(x**2)) * scale, scale + 1


def repeated_calls(x):
    y, scale = stretch(x, 2.0)
    z, scale = stretch(y[::-1], scale)
    return z, stretch(z, scale)[0]


def newton(x):
    """The number of iterations is different for each element of the batch."""
    return lax.while_loop(lambda y: jnp.max(jnp.abs(y * y - x)) > 1e-9, lambda y: (y + x / y) / 2, x + 1)


def scan(matrix, x):
    """Some variables of the loop do not depend on the batch, and the results are stored one after the other."""

    def step(state, row):
        x, count = state
        x = jnp.tanh(row[:3] * x + jnp.roll(x, 1)) + count
        return (x, count + 1), (x[::-1], count)

    return lax.scan(step, (x, 0), matrix)


def scatter_windows(x, indices, updates):
    numbers = lax.ScatterDimensionNumbers((1,), inserted_window_dims=(0,), scatter_dims_to_operand_dims=(0,))
    return lax.scatter_add(x, indices[:, None], updates, numbers)


def gather_windows(x, indices):
    numbers = lax.GatherDimensionNumbers((1, 2), collapsed_slice_dims=(), start_index_map=(1,))
    return lax.gather(x, indices[:, None], numbers, slice_sizes=(3, 2))


def several_reductions(x):
    return jnp.argmax(x, axis=0), jnp.argmin(x, axis=1), jnp.sum(x), jnp.max(x, axis=1), jnp.any(x > 1, axis=0)


PROGRAMS = {
    "elementwise": (jax.vmap(lambda x, y: jnp.where(y > 0, jnp.clip(x, -1, y), jnp.sin(x) * 2)), VECTORS, NUMBERS),
    "conversions": (jax.vmap(lambda x: ((x * 9).astype(int) % 4, x.astype(jnp.float32), x + 1j * x[::-1])), VECTORS),
    "bits of the same size": (jax.vmap(lambda x: x.view(np.int64) >> 40), VECTORS),
    "bits of another size": (jax.vmap(lambda x: x.view(np.int32)[::2] + 1), MATRICES),
    "barrier": (jax.vmap(lambda x, y: lax.optimization_barrier((x * 2, y + 1))), VECTORS, NUMBERS),
    "slice": (jax.vmap(lambda x: x[1:, ::2] * x[:-1, 1:3]), MATRICES),
    "dynamic slice": (jax.vmap(lambda x, i: lax.dynamic_slice(x, (i[0], i[1]), (2, 2)) + 1), MATRICES, INDICES),
    "common dynamic slice": (lambda x, i: lax.dynamic_slice(x * 2, (0, i, 1), (24, 1, 2)) + 1, MATRICES, INDICES[0, 0]),
    "update": (lambda x, y, i: lax.dynamic_update_slice(x * 2, y[:, None], (0, i, 0)), MATRICES, MATRICES[:, 0], 1),
    "pad": (jax.vmap(lambda x: lax.pad(x * 2, 1.0, [(1, 0, 0), (-1, 2, 1)])), MATRICES),
    "concatenate": (jax.vmap(lambda x, y: jnp.concatenate([x, y * 2, x[:, :1]], axis=1)), MATRICES, MATRICES),
    "stack": (jax.vmap(lambda x: jnp.stack([x[0], x[1] * x[2], x[0] + x[2]])), VECTORS),
    "enumerated": (jax.vmap(lambda x: x * jnp.arange(3.0)[:, None] + jnp.arange(4)), MATRICES),
    "enumerated batch": (lambda x: x * lax.broadcasted_iota(np.float64, x.shape, 0) + 1, VECTORS),
    "reverse": (jax.vmap(lambda x: x[::-1] - x[:, ::-1]), MATRICES),
    "reduce": (jax.vmap(several_reductions), MATRICES),
    "reduce the batch": (lambda x: (jnp.sum(jnp.sin(x), axis=(0, 2)), x * 2), MATRICES),
    "reduce the rest": (lambda x: jnp.sum(jnp.sin(x), axis=(1, 2)) * 2, MATRICES),
    "broadcast": (jax.vmap(lambda x, y: x[:, None] * y + jnp.broadcast_to(x[0], (3, 4))), VECTORS, MATRICES[:, 0]),
    "transpose": (jax.vmap(lambda x: jnp.sin(x.transpose(2, 0, 1)) + x[:, 0, 0, None]), CUBES),
    "move the batch": (lambda x: jnp.moveaxis(jnp.sin(x), 0, 1) * 2, MATRICES),
    "reshape": (jax.vmap(lambda x: (x.reshape(4, 3) * 2, x.ravel()[1:], x.reshape(3, 1, 2, 2) + 1)), MATRICES),
    "reshape the batch": (lambda x: jnp.sin(x).reshape(8, 9) * 2, VECTORS),
    "divide the batch": (lambda x: jnp.sin(x).reshape(6, 4, 3).sum(axis=2) * 2, VECTORS),
    "matrix product": (jax.vmap(lambda a, b: (a @ b, a.T @ a)), SQUARES, MATRICES),
    "product with a constant": (jax.vmap(lambda a: (a @ MATRICES[0], MATRICES[1].T @ a)), SQUARES),
    "outer product": (jax.vmap(lambda x, y: jnp.einsum("i,jk->kij", x, y)), VECTORS, MATRICES),
    "inner product": (jax.vmap(lambda x, y: jnp.vdot(x * 2, y) + 1), VECTORS, VECTORS[::-1]),
    "tensor product": (jax.vmap(lambda a, b: jnp.einsum("ijk,ljk->jil", a, b * 2)), CUBES, CUBES[::-1]),
    "product over the batch": (lambda x, y: (jnp.sin(x).T @ y, x @ y[:3].T), VECTORS, VECTORS[::-1]),
    "larger matrices": (jax.vmap(lambda a: (a * 2) @ a.T), RANDOM.normal(size=(24, 10, 12))),
    "gather": (jax.vmap(lambda x, i: x[i] * 2), MATRICES, INDICES),
    "gather windows": (jax.vmap(gather_windows), MATRICES, INDICES),
    "gather numbers": (jax.vmap(lambda x, i: x[i, i[::-1]] + x[0, i[0]]), MATRICES, INDICES),
    "common indices": (jax.vmap(lambda x: jnp.take(x * 2, INDICES[0], axis=1)), MATRICES),
    "common array": (lambda x, i: jax.vmap(lambda i: (x * 2)[i])(i + 1), MATRICES[0], INDICES % 2),
    "scatter": (jax.vmap(lambda x, i: (x * 2).at[i].add(1.0).at[:, i].set(x[:, :2])), SQUARES, INDICES),
    "scatter windows": (jax.vmap(scatter_windows), MATRICES, INDICES, RANDOM.normal(size=(24, 2, 4))),
    "scatter over the batch": (lambda x, i: jnp.zeros((3, 4)).at[i].add(jnp.sin(x)), MATRICES[:, 0], INDICES[:, 0]),
    "loop": (jax.vmap(newton), jnp.exp(VECTORS)),
    "scan": (jax.vmap(scan), RANDOM.normal(size=(24, 5, 4)), VECTORS),
    "scan of a common array": (jax.vmap(scan, (None, 0)), RANDOM.normal(size=(5, 4)), VECTORS),
    "conditional": (lambda x, i: lax.cond(i > 0, lambda x: x[:, ::-1] * 2, jnp.sin, x + 1) * 3, VECTORS, 1),
    "branches": (lambda x, i: lax.switch(i, [jnp.sin, jnp.cos, lambda x: x], x + 1) * 3, VECTORS, 2),
    "chosen branches": (jax.vmap(lambda x, i: lax.switch(i, [jnp.sin, jnp.cos, jnp.exp], x)), VECTORS, INDICES[:, 0]),
    "calls": (jax.vmap(repeated_calls), VECTORS),
    "two dimensions": (jax.vmap(jax.vmap(repeated_calls)), VECTORS.reshape(4, 6, 3)),
    "another dimension": (jax.vmap(repeated_calls, 1, 1), MATRICES[:, 0].T.reshape(4, 24)),
    "sort": (jax.vmap(lambda x: jnp.sort(jnp.sin(x)) * 2), VECTORS),
    "cumulative sum": (jax.vmap(lambda x: jnp.cumsum(jnp.sin(x)) * 2), VECTORS),
    "solution": (jax.vmap(lambda a, b: jnp.linalg.solve(a + 5 * jnp.eye(3), b) * 2), SQUARES, VECTORS),
    "random numbers": (jax.vmap(lambda i: jax.random.normal(jax.random.key(i), (3,)) + i), np.arange(24)),
    "single precision": (jax.vmap(lambda a, x: jnp.tanh(a @ x) * x), SQUARES.astype("f"), VECTORS.astype("f")),
}  # fmt: skip


@pytest.mark.parametrize("name", PROGRAMS)
def test_operations(name, every_layout_changed):
    loops = compare_repeatedly(*PROGRAMS[name])
    assert any("stored as the last dimension" in loop for loop in loops)


@pytest.mark.parametrize("name", ["matrix product", "scan", "gather", "calls"])
def test_gradients(name, every_layout_changed):
    fun, *args = PROGRAMS[name]

    def total(x, *others):
        return sum(jnp.sum(jnp.sin(leaf)) for leaf in jax.tree.leaves(fun(x, *others)))

    compare_repeatedly(jax.grad(total), *args)
    compare_repeatedly(lambda x, *others: jax.jvp(lambda x: total(x, *others), (x,), (x * 2,)), *args)


def rotate(axis, x):
    axis = axis / jnp.linalg.norm(axis)
    return x * jnp.cos(0.3) + jnp.cross(axis, x) * jnp.sin(0.3) + axis * jnp.dot(axis, x) * (1 - jnp.cos(0.3))


def rotate_repeatedly(axis, x):
    return lax.fori_loop(0, 1000, lambda i, x: rotate(axis, x), x)


def test_small_systems():
    """The layout changes if this saves time."""
    with interceptor.override(num_threads=1):
        loops = compare_repeatedly(jax.vmap(rotate_repeatedly), VECTORS, VECTORS[::-1])
    assert any("batch of 24, stored as the last dimension" in loop for loop in loops)


@pytest.mark.structure
def test_batch_that_is_too_small_for_threads():
    """All elements have to agree on the end of the loop, so it would take longer to divide them among threads."""

    def rotate_until_aligned(axis, x):
        def advance(state):
            x, error = state
            for _ in range(10):
                x = rotate(axis, x)
            return x, error / 2

        return lax.while_loop(lambda state: state[1] > 1e-3, advance, (x, jnp.linalg.norm(x - axis)))

    with interceptor.override(num_threads=8, thread_start_time=1):
        loops = compare_repeatedly(jax.vmap(rotate_until_aligned), VECTORS[:8], VECTORS[8:16])
    assert any("batch of 8, stored as the last dimension" in loop for loop in loops)
    assert not any("parallel" in loop for loop in loops)


def test_parts_of_large_batches():
    """Every thread changes the layout of its part."""
    axes, vectors = RANDOM.normal(size=(2, 4000, 3))
    loops = compile_only(jax.vmap(rotate_repeatedly), axes, vectors).loops
    assert any("stored as the last dimension" in loop for loop in loops)
    compare_repeatedly(jax.vmap(rotate_repeatedly), axes, vectors)


def smooth(x):
    """Neighbors in the last dimension are together anyway."""
    for _ in range(20):
        x = 0.5 * x + 0.25 * (jnp.roll(x, 1) + jnp.roll(x, -1))
    return x


@pytest.mark.structure
@pytest.mark.parametrize("fun, x", [(jax.vmap(smooth), RANDOM.normal(size=(20, 200))), (smooth, NUMBERS)])
def test_layout_remains(fun, x):
    with interceptor.override(num_threads=1):
        assert not any("stored as the last dimension" in loop for loop in compile_only(fun, x).loops)
