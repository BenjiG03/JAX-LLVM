"""Programs that read neighboring elements across the ends of arrays, or from several arrays one after the other."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compare_repeatedly, compile_only, interceptor
from jax import lax

from jax_llvm.compiler.dimensions import DimensionRule

RANDOM = np.random.default_rng(0)


def laplacian(x):
    neighbors = (jnp.roll(x, shift, axis) for axis in range(x.ndim) for shift in (1, -1))
    return sum(neighbors) - 2 * x.ndim * x


def burgers(u):
    return -u * (jnp.roll(u, -1) - jnp.roll(u, 1)) + 0.1 * laplacian(u)


def padded(mode):
    def difference(x):
        y = jnp.pad(x, 1, mode=mode)
        return y[2:] - 2 * y[1:-1] + y[:-2]

    return difference


def neighbors_in_place(x):
    return x.at[1:-1].add(0.1 * (x[2:] - x[:-2])).at[0].set(x[-1])


def upwind(x):
    """The direction depends on the data."""
    return jnp.where(x > 0, x - jnp.roll(x, 1), jnp.roll(x, -1) - x)


ONE_DIMENSION = {
    "roll": lambda x: jnp.roll(x, 1) + 2 * x,
    "roll by three": lambda x: jnp.roll(x, 3) - jnp.roll(x, -3),
    "roll by a variable": lambda x: jnp.roll(x, x[0].astype(int)) + x,
    "rolled twice": lambda x: jnp.roll(jnp.roll(x, 1) * 2, 2) + x,
    "rolled back": lambda x: jnp.roll(jnp.roll(x, 1), -1) + x,
    "Laplacian": laplacian,
    "Burgers": burgers,
    "upwind": upwind,
    "in place": neighbors_in_place,
    "wrap": padded("wrap"),
    "edge": padded("edge"),
    "reflect": lambda x: padded("reflect")(jnp.append(x, 1.0)),
    "constant": padded("constant"),
    "zeros and ones": lambda x: jnp.concatenate([jnp.zeros(1), x[1:], jnp.ones(2)]) * 3,
    "different parts": lambda x: jnp.concatenate([jnp.sin(x), x[::-1], 2 * x[:3], x]) + 1,
    "many parts": lambda x: jnp.concatenate([x + number for number in range(7)]) * 2,
    "empty parts": lambda x: jnp.concatenate([x[:0], x, x[:0], x[:1]]) * 2,
    "the same part": lambda x: jnp.concatenate([x, x, x]) * jnp.arange(3 * len(x)),
    "sums": lambda x: (jnp.sum(x * jnp.roll(x, 1)), jnp.max(jnp.roll(x, -1) - x), jnp.cumsum(jnp.roll(x, 2))),
    "reversed": lambda x: jnp.roll(x, 1)[::-1] + x,
    "every second": lambda x: jnp.roll(x, 1)[::2] * 2,
    "one element": lambda x: jnp.roll(x * 2, 1)[len(x) // 2] + x[0],
    "slices": lambda x: jnp.concatenate([x, x + 1])[len(x) // 2 : len(x) + 1] * 2,
    "slice at a variable position": lambda x: lax.dynamic_slice(jnp.append(x, x + 1), [x[0].astype(int)], [2]) * 2,
    "selected": lambda x: jnp.concatenate([x, x + 1])[jnp.arange(0, 2 * len(x), 3)] * 2,
    "broadcast": lambda x: jnp.roll(x, 1)[:, None] * jnp.roll(x, -1)[None, :],
    "updated": lambda x: jnp.roll(x, 1).at[0].set(5.0) + x,
    "sorted": lambda x: jnp.sort(jnp.roll(x, 1) - x),
    "loop": lambda x: lax.fori_loop(0, 7, lambda i, u: u + 0.1 * burgers(u), x),
    "loop with outputs": lambda x: lax.scan(lambda u, _: (u + 0.1 * laplacian(u), jnp.roll(u, 1)), x, None, 5),
    "derivative": jax.grad(lambda x: jnp.sum(jnp.sin(laplacian(x)))),
    "branches": lambda x: lax.cond(x[0] > 1, lambda: jnp.roll(x, 1) * 2, lambda: jnp.roll(x, -1) + 1),
}


@pytest.mark.parametrize("size", [1, 2, 3, 8, 9, 31, 33, 100])
@pytest.mark.parametrize("name", ONE_DIMENSION)
def test_one_dimension(name, size):
    assert_matches_jax(ONE_DIMENSION[name], RANDOM.normal(size=size) + 2)


SEVERAL_DIMENSIONS = {
    "Laplacian": laplacian,
    "steps": lambda x: lax.fori_loop(0, 6, lambda i, u: u + 0.1 * laplacian(u), x),
    "outputs of steps": lambda x: lax.scan(lambda u, _: (0.9 * u + 0.1 * laplacian(u), u.sum(0)), x, None, 4),
    "roll along two axes": lambda x: jnp.roll(x, (1, -2), (0, -1)) - x,
    "roll the flattened array": lambda x: jnp.roll(x, 5) - x,
    "transposed": lambda x: jnp.roll(x, 1, -1).T + jnp.roll(x.T, 1, -1),
    "reshaped": lambda x: jnp.roll(x, 1, 0).reshape(-1) + x.reshape(-1),
    "joined along the last axis": lambda x: jnp.concatenate([x, 2 * x, x[..., ::-1]], -1) + 1,
    "joined along the first axis": lambda x: jnp.concatenate([x, 2 * x, x[::-1]], 0) + 1,
    "stacked": lambda x: jnp.stack([x, jnp.sin(x), x + 1], 1) * 2,
    "blocks": lambda x: jnp.block([[x, 2 * x], [3 * x, x]]) + 1,
    "sums of rows": lambda x: (jnp.roll(x, 1, 0) * x).sum(-1) + jnp.roll(x, 1, -1).max(-1),
    "sums of columns": lambda x: (jnp.roll(x, 1, 0) * x).sum(0) + jnp.roll(x, 1, -1).max(0),
    "products": lambda x: jnp.einsum("...ij,...ik->...jk", jnp.roll(x, 1, 0), jnp.roll(x, 1, -1)),
    "batch": lambda x: jnp.apply_along_axis(burgers, -1, x),
    "with boundaries": lambda x: jnp.pad(x, 1).at[..., 0].set(1.0)[..., :-2] + jnp.pad(x, 1, mode="edge")[..., 2:],
    "derivative": jax.grad(lambda x: jnp.sum(jnp.sin(laplacian(x)) * x)),
}


@pytest.mark.parametrize(
    "shape", [(1, 1), (2, 3), (9, 8), (5, 40), (40, 5), (33, 34), (3, 4, 5), (2, 9, 33), (4, 1, 40)]
)
@pytest.mark.parametrize("name", SEVERAL_DIMENSIONS)
def test_several_dimensions(name, shape):
    assert_matches_jax(SEVERAL_DIMENSIONS[name], RANDOM.normal(size=shape))


@pytest.mark.parametrize("dtype", [np.float32, np.complex128, np.int8, np.bool_, np.float16])
def test_element_types(dtype):
    x = (RANDOM.normal(size=(12, 40)) * 5).astype(dtype)
    assert_matches_jax(lambda x: (jnp.roll(x, 1, 0) == x, jnp.roll(x, 1, 1), jnp.concatenate([x, ~(x == x)], 1)), x)
    if dtype != np.bool_:
        assert_matches_jax(lambda x: (laplacian(x), laplacian(x[0]), jnp.concatenate([x, x * x, -x], 1) + 1), x)


@pytest.mark.parametrize("name", ["Laplacian", "steps", "roll along two axes", "transposed", "sums of rows", "blocks"])
def test_several_threads(name, parallelize_all):
    for shape in ((40, 50), (7, 300), (300, 7), (6, 7, 40)):
        compare_repeatedly(SEVERAL_DIMENSIONS[name], RANDOM.normal(size=shape))


@pytest.mark.parametrize("size", [1, 5, 12, 40])
@pytest.mark.parametrize("between", [0, 2])
def test_padding_of_vectors(size, between):
    x = RANDOM.normal(size=size)
    for before in (-3, -1, 0, 1, 20):
        for after in (-2, 0, 1, 15):
            if before + size + (size - 1) * between + after >= 0:
                pad = lambda x: lax.pad(x, 0.5, [(before, after, between)])  # noqa: B023
                assert_matches_jax(lambda x: (pad(x) * 2, pad(x)[::-1] + 1, pad(x).sum()), x)  # noqa: B023


PADDINGS = {
    "all sides": [(1, 1, 0), (2, 3, 0), (1, 0, 0)],
    "one side": [(0, 0, 0), (0, 2, 0), (1, 0, 0)],
    "cropped": [(-1, 1, 0), (2, -2, 0), (-1, -1, 0)],
    "far away": [(5, 5, 0), (40, 0, 0), (0, 40, 0)],
    "nothing left": [(1, 1, 0), (-50, 60, 0), (0, 0, 0)],
    "gaps": [(1, 0, 1), (0, 0, 0), (-1, 2, 2)],
}


@pytest.mark.parametrize("shape", [(3, 40, 4), (33, 9, 34), (4, 50)])
@pytest.mark.parametrize("name", PADDINGS)
def test_padding(name, shape):
    pad = lambda x: lax.pad(x, 1.5, PADDINGS[name][-len(shape) :])  # noqa: E731
    x = RANDOM.normal(size=shape)
    assert_matches_jax(lambda x: (pad(x), jnp.sin(pad(x)) + pad(2 * x), pad(x).sum(0), pad(x).max(-1)), x)
    assert_matches_jax(jax.grad(lambda x: jnp.sum(jnp.cos(pad(x)) ** 2)), x)
    assert_matches_jax(lambda x: pad(jnp.swapaxes(x, 0, 1)).reshape(-1)[3:] - 1, x)


def test_padding_with_the_rules_of_older_versions(monkeypatch, parallelize_all):
    """Before version 0.12 of jaxlib, Shardy did not mention dimensions that are cropped and padded by the same amount."""
    parse = DimensionRule.parse
    monkeypatch.setattr(DimensionRule, "parse", lambda text: parse(re.sub(r" permutation=\{.*?\}", "", text)))
    x = RANDOM.normal(size=(33, 9, 34))
    for padding in PADDINGS.values():
        pad = lambda x: lax.pad(x, 1.5, padding)
        compare_repeatedly(lambda x: (pad(x), jnp.sin(pad(x)) + pad(2 * x), pad(x).sum(0), pad(x).max(-1)), x)


def differences(x):
    return sum(jnp.sum((x[1:] - x[:-1]) ** 2) for x in (jnp.moveaxis(x, axis, 0) for axis in range(x.ndim)))


@pytest.mark.parametrize("shape", [(2,), (9,), (100,), (7, 40), (33, 34), (4, 5, 36)])
def test_derivatives_of_slices(shape):
    """The gradient of a slice is a padded array."""
    x = RANDOM.normal(size=shape)
    assert_matches_jax(jax.value_and_grad(differences), x)
    assert_matches_jax(lambda x: lax.fori_loop(0, 5, lambda _, x: x - 0.1 * jax.grad(differences)(x), x), x)
    assert_matches_jax(lambda x: jax.jvp(jax.grad(differences), (x,), (x + 1,))[1], x)


@pytest.mark.structure
def test_batches_of_small_derivatives():
    """Threads share the work for them, although the paddings of short rows are stored."""
    hessians = jax.vmap(jax.hessian(lambda x: jnp.sum((x[1:] - x[:-1] ** 2) ** 2)))
    with interceptor.override(num_threads=8, thread_start_time=1):
        loops = compare_repeatedly(hessians, RANDOM.normal(size=(500, 20)))
    assert any("operations for a batch of 500" in loop for loop in loops)


@pytest.mark.structure
def test_neighbors_are_read_directly():
    """No array is stored apart from the results and the variables of loops."""

    def temporary_memory(fun, *args):
        with interceptor.override(num_threads=1):
            return compile_only(fun, *args).program.layout.temporary_bytes

    x = RANDOM.normal(size=(300, 300))
    assert temporary_memory(laplacian, x) < 1000
    assert temporary_memory(burgers, x[0]) < 1000
    assert temporary_memory(ONE_DIMENSION["wrap"], x[0]) < 1000
    assert temporary_memory(lambda x: jnp.pad(x, 1)[2:, 1:-1] - jnp.pad(x, 1)[:-2, 1:-1], x) < 1000
    assert temporary_memory(jax.grad(differences), x) < 2.2 * x.nbytes  # each difference contributes to two elements
    steps = temporary_memory(SEVERAL_DIMENSIONS["steps"], x)
    assert steps < 2.1 * x.nbytes  # arrays that are read in one place and written in the other
