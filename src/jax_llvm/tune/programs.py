"""The programs whose run times the tuner compares.

Those in this module need nothing but JAX.  Together they contain all kinds of
operations whose execution depends on constants, in sizes that take between some
microseconds and some milliseconds.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def load_programs(path: Path | None) -> Iterator[tuple[str, Callable, list]]:
    """Names, functions and arguments of the programs in a file, or of those in this module.

    The function ``programs()`` of the file returns a dictionary with the names
    as keys.  Its values are tuples of a function and its arguments, or functions
    without parameters that return such a tuple.
    """
    for name, program in (programs() if path is None else _import(path)).items():
        try:
            function, *arguments = program() if callable(program) else program
        except ImportError as error:
            print(f"skipping {name}: {error}", file=sys.stderr)
        else:
            yield name, function, jax.tree.map(jnp.asarray, arguments)


def _import(path: Path) -> dict[str, Any]:
    specification = importlib.util.spec_from_file_location(path.stem, path)
    if specification is None or specification.loader is None or not path.is_file():
        raise ValueError(f"{path} is not a Python file")
    module = importlib.util.module_from_spec(specification)
    sys.path.insert(0, str(path.resolve().parent))  # like for ``python path``
    specification.loader.exec_module(module)
    if not hasattr(module, "programs"):
        raise ValueError(f"{path} has no function programs(), which returns {{name: (function, *arguments)}}")
    return module.programs()


def heat_equation(temperature):
    def step(_, u):
        neighbors = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        return u.at[1:-1, 1:-1].add(0.2 * (neighbors - 4 * u[1:-1, 1:-1]))

    return lax.fori_loop(0, 10, step, temperature)


def large_arrays(x, y):
    """More than the caches can hold."""
    z = jnp.sin(x) * y + 1
    return jnp.sqrt(z**2 + x) / (1 + y**2), z


def lorenz_systems(states):
    def derivative(state):
        x, y, z = state
        return jnp.stack([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    def step(_, state):
        middle = state + 0.005 * derivative(state)
        return state + 0.01 * derivative(middle)

    return jax.vmap(lambda state: lax.fori_loop(0, 50, step, state))(states)


def adaptive_solver(states, rates):
    """Solves differential equations with the method of Bogacki and Shampine, whose steps depend on the error."""
    nodes = jnp.array([[0, 0, 0], [1 / 2, 0, 0], [0, 3 / 4, 0], [2 / 9, 1 / 3, 4 / 9]])
    weights = jnp.array([[2 / 9, 1 / 3, 4 / 9, 0], [7 / 24, 1 / 4, 1 / 3, 1 / 8]])

    def solve(initial_state, rate):
        def derivative(state):
            prey, predators = state
            return jnp.stack([prey * (rate - predators), predators * (prey - 1) / (1 + 0.1 * prey)])

        def step(state):
            time, size, y, count = state
            slopes = jnp.zeros((4, 2))
            for stage in range(4):
                slopes = slopes.at[stage].set(derivative(y + size * nodes[stage] @ slopes[:3]))
            better, simple = y + size * weights @ slopes
            error = jnp.sqrt(jnp.mean(((better - simple) / (1e-6 + 1e-4 * jnp.abs(better))) ** 2))
            is_accurate = error <= 1
            factor = jnp.clip(0.9 * error ** (-1 / 3), 0.2, 5.0)
            time, y = jnp.where(is_accurate, time + size, time), jnp.where(is_accurate, better, y)
            return time, jnp.minimum(size * factor, 5 - time), y, count + 1

        is_incomplete = lambda state: (state[0] < 5 - 1e-6) & (state[3] < 500)
        return lax.while_loop(is_incomplete, step, (jnp.zeros(()), jnp.array(0.01), initial_state, 0))

    return jax.vmap(solve)(states, rates)


def uneven_loops(points):
    """Newton's method, which needs different numbers of iterations."""

    def solve(a):
        def is_inaccurate(state):
            x, count = state
            return (jnp.abs(x**3 - a) > 1e-3 * a) & (count < 100)

        return lax.while_loop(is_inaccurate, lambda state: (state[0] - (state[0] ** 3 - a) / 5, state[1] + 1), (a, 0))

    return jax.vmap(solve)(points)


def independent_iterations(matrices):
    return lax.map(lambda matrix: jnp.tanh(matrix @ matrix.T).sum(axis=0), matrices)


def network_gradient(weights, x, y):
    def loss(weights):
        z = x
        for weight in weights[:-1]:
            z = jnp.tanh(z @ weight)
        return jnp.mean((z @ weights[-1] - y) ** 2)

    return jax.grad(loss)(weights)


def small_systems(matrices, vectors):
    positive = matrices @ matrices.mT + 4 * jnp.eye(matrices.shape[-1])
    factors = jnp.linalg.cholesky(positive)
    unknowns = jax.scipy.linalg.solve_triangular(factors, vectors, lower=True)
    return jnp.linalg.solve(matrices + 4 * jnp.eye(4), vectors), unknowns, jnp.linalg.qr(matrices)


def large_systems(matrix, vectors):
    positive = matrix @ matrix.T + matrix.shape[0] * jnp.eye(matrix.shape[0])
    factor = jnp.linalg.cholesky(positive)
    return jnp.linalg.solve(positive, vectors), jax.scipy.linalg.solve_triangular(factor, vectors, lower=True)


def decompositions(matrix):
    values, vectors = jnp.linalg.eigh(matrix + matrix.T)
    return values, vectors, jnp.linalg.svd(matrix, full_matrices=False), jnp.linalg.qr(matrix)


def rare_decompositions(matrix):
    symmetric, hermitian = matrix + matrix.T, matrix + matrix.T + 1j * (matrix - matrix.T)
    pivoted = jax.scipy.linalg.qr(matrix, mode="r", pivoting=True)
    reduced = lax.linalg.hessenberg(matrix), lax.linalg.tridiagonal(symmetric), lax.linalg.tridiagonal(hermitian)
    return jnp.linalg.eigvals(matrix), jax.scipy.linalg.schur(matrix), jnp.linalg.eigh(hermitian), pivoted, reduced


def complex_systems(matrix, vectors):
    return jnp.linalg.solve(matrix, vectors), matrix @ matrix, jnp.linalg.qr(matrix[:, :20])


def tridiagonal_system(lower, diagonal, upper, vector):
    return lax.linalg.tridiagonal_solve(lower, diagonal, upper, vector[:, None])


def matrix_products(a, b, small):
    return a @ b, a.T @ b, jnp.einsum("nij,njk->nik", small, small), (a @ b[:, :1]).ravel()


def convolutions(images, kernel):
    layout = ("NHWC", "HWIO", "NHWC")
    result = lax.conv_general_dilated(images, kernel, (1, 1), "SAME", dimension_numbers=layout)
    enlarged = lax.conv_transpose(images, kernel, (2, 2), "SAME", dimension_numbers=layout)
    pooled = lax.reduce_window(result, -jnp.inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")
    return jax.nn.relu(pooled), enlarged


def pooling_gradient(images):
    pool = lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")
    return jax.grad(lambda x: jnp.sum(pool(x) ** 2))(images)


def sorting(numbers, table):
    return jnp.sort(numbers), lax.top_k(numbers, 10), jnp.sort(table, axis=1), jnp.argsort(table[0])


def scattered_updates(numbers, places, table):
    sums = jax.ops.segment_sum(numbers, places, 1000)
    return sums[places] * numbers, table.at[places % table.shape[0], places % table.shape[1]].add(numbers)


def scattered_rows(rows, places):
    return jnp.zeros((500, rows.shape[1])).at[places].add(jnp.sin(rows))


def fourier_transforms(signals, image):
    spectrum = jnp.fft.rfft(signals, axis=-1)
    smooth = jnp.fft.irfft(spectrum * jnp.exp(-jnp.arange(spectrum.shape[-1]) / 100), signals.shape[-1])
    long = jnp.abs(jnp.fft.fft(signals[:90].reshape(3, -1)))
    return smooth, jnp.abs(jnp.fft.fft2(image)), jnp.abs(jnp.fft.fft(signals[:, :509])), long


def reductions(table):
    share = table / jnp.sum(jnp.abs(table), axis=0)
    largest = jnp.argmax(table), jnp.argmax(table, axis=0), jnp.max(share, axis=1)
    return jnp.cumsum(share.ravel()), largest, jnp.var(table)


def rearranged_arrays(table, blocks):
    joined = jnp.concatenate([table.T, jnp.flip(table, 0).T], axis=1)
    padded = jnp.pad(joined, ((1, 1), (2, 2)))
    return padded * 2, jnp.transpose(blocks, (2, 0, 1)) + 1, jnp.roll(table, 3, axis=1)


def random_walk(key):
    steps = jax.random.normal(key, (200, 500))
    fast_key = jax.random.wrap_key_data(jax.random.bits(key, (4,), jnp.uint32), impl="rbg")
    highest = jnp.max(jnp.cumsum(steps, axis=0), axis=0).mean()
    return highest, jax.random.permutation(key, 1000), jax.random.uniform(fast_key, (10_000,))


def special_functions(x):
    return jax.scipy.special.gammaln(x) + jax.scipy.special.erf(x), jnp.exp(1j * x) ** 2, x % 0.3, x**1.7


def programs() -> dict[str, tuple]:
    rng = np.random.default_rng(0)

    def normal(*shape: int) -> Any:
        return rng.normal(size=shape)

    places = rng.integers(0, 500, 20_000)
    return {
        "heat equation, 400 x 400": (heat_equation, normal(400, 400)),
        "operations on 3,000,000 numbers": (large_arrays, rng.uniform(size=3_000_000), rng.uniform(size=3_000_000)),
        "1000 Lorenz systems": (lorenz_systems, normal(1000, 3)),
        "500 adaptive solutions": (adaptive_solver, rng.uniform(0.5, 2, (500, 2)), rng.uniform(0.5, 2, 500)),
        "5000 uneven loops": (uneven_loops, rng.uniform(0.5, 1.5, 5000)),
        "map over 500 matrices": (independent_iterations, normal(500, 16, 16)),
        "gradient of a network": (network_gradient, [normal(8, 32), normal(32, 32), normal(32, 8)], *normal(2, 500, 8)),
        "2000 small systems": (small_systems, normal(2000, 4, 4), normal(2000, 4, 1)),
        "systems with 300 unknowns": (large_systems, normal(300, 300), normal(300, 80)),
        "eigenvalues, SVD and QR, 60 x 60": (decompositions, normal(60, 60)),
        "other decompositions, 40 x 40": (rare_decompositions, normal(40, 40)),
        "complex systems, 60 unknowns": (complex_systems, normal(60, 60) + 1j * normal(60, 60), normal(60, 10) + 0j),
        "tridiagonal system, 10,000 unknowns": (
            tridiagonal_system, normal(10_000), 5 + normal(10_000) / 9, normal(10_000), normal(10_000),
        ),
        "matrix products": (matrix_products, normal(300, 300), normal(300, 300), normal(500, 6, 6)),
        "convolutions": (convolutions, normal(4, 32, 32, 8), normal(3, 3, 8, 8)),
        "gradient of a pooling layer": (pooling_gradient, normal(4, 32, 32, 8)),
        "sorting": (sorting, normal(100_000), normal(200, 300)),
        "scattered updates": (scattered_updates, normal(20_000), places, normal(600, 700)),
        "scattered rows": (scattered_rows, normal(5000, 40), places[:5000]),
        "Fourier transforms": (fourier_transforms, normal(100, 1000), normal(256, 256)),
        "reductions": (reductions, normal(1000, 300)),
        "rearranged arrays": (rearranged_arrays, normal(500, 600), normal(40, 50, 60)),
        "random numbers": (random_walk, jax.random.key(0)),
        "special functions": (special_functions, rng.uniform(1, 5, 20_000)),
    }  # fmt: skip
