"""Updates at indices that are known only at run time.

Threads can share this work in several ways, which have to give the same results.
"""

import math

import comparison
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, jit, with_program
from jax import lax

from jax_llvm.compiler import batch_splitting
from jax_llvm.compiler.operations.scatter import Scatter

RANDOM = np.random.default_rng(0)
TARGETS = RANDOM.normal(size=23)
MATRIX = RANDOM.normal(size=(17, 9))
UPDATES = RANDOM.normal(size=200)
INDICES = RANDOM.integers(-30, 30, 200)  # many duplicates, some of them outside of the array
ROWS, COLUMNS = RANDOM.integers(-20, 20, 200), RANDOM.integers(-10, 10, 200)
METHODS = {"copies": "_update_copies", "parts": "_update_parts", "independent": "_update_independent_windows"}


@pytest.fixture(params=["sequential", "copies", "parts"])
def used_methods(request, monkeypatch, parallelize_all):
    """Lets the threads share the updates in a certain way; a list of this way and the ways that are really used."""
    used = [request.param]

    def observed(name):
        perform = getattr(Scatter, METHODS[name])

        def perform_and_remember(self):
            used.append(name)
            perform(self)

        return perform_and_remember

    for name, method in METHODS.items():
        monkeypatch.setattr(Scatter, method, observed(name))
    if request.param != "copies":
        monkeypatch.setattr(Scatter, "_time_with_copies", lambda self: math.inf)
    if request.param != "parts":
        monkeypatch.setattr(Scatter, "_time_with_sorting", lambda self: math.inf)
    monkeypatch.setattr(batch_splitting.MAXIMUM_NESTING, "default", 0)
    return used


def assert_used(used_methods, expected):
    """Other methods may be used as well if the program is also executed for a batch, or with a single thread."""
    if comparison.surroundings is None and comparison.interceptor.settings.num_threads > 1:
        assert set(used_methods[1:]) == expected


REDUCTIONS = {
    "add": lambda x, i, v: x.at[i].add(v),
    "multiply": lambda x, i, v: x.at[i].multiply(v),
    "division": lambda x, i, v: x.at[i].divide(1 + 0.01 * v),  # a multiplication by the product of the divisors
    "minimum": lambda x, i, v: x.at[i].min(v),
    "maximum": lambda x, i, v: x.at[i].max(v),
    "one contribution": lambda x, i, v: x.at[i].add(1),
    "clipped indices": lambda x, i, v: x.at[i].add(v, mode="clip"),
    "two indices": lambda x, i, v: jnp.outer(x, x).at[i, i[::-1]].add(v),
    "rows": lambda x, i, v: jnp.outer(x, x[:5]).at[i].add(jnp.outer(v, x[:5])),
    "parts of rows": lambda x, i, v: jnp.outer(x, x[:7]).at[i, 2:4].add(v[:, None]),
    "computed updates": lambda x, i, v: x.at[i].add(jnp.exp(jnp.sin(v))),
    "updates from the array": lambda x, i, v: x.at[i].add(x[i[::-1]] * v),
    "small integers": lambda x, i, v: jnp.zeros(23, jnp.int8).at[jnp.uint8(i % 23)].add(jnp.int8(10 * v)),
    "single precision": lambda x, i, v: jnp.float32(x).at[i].multiply(jnp.float32(1 + 0.01 * v)),
    "complex numbers": lambda x, i, v: (x + 1j * x).at[i].add(v - 2j * v),
    "booleans": lambda x, i, v: ((x > 0).at[i].max(v > 1), (x > 0).at[i].min(v > -1)),
    "segment sum": lambda x, i, v: jax.ops.segment_sum(v, i % 9, 9),
    "segment product": lambda x, i, v: jax.ops.segment_prod(v, i % 9, 9),
    "bincount": lambda x, i, v: jnp.bincount(i % 9, length=11),
    "histogram": lambda x, i, v: jnp.histogram(v, bins=13)[0],
    "windows that overlap": jax.grad(
        lambda x, i, v: jax.vmap(lambda i, v: jnp.sum(lax.dynamic_slice(x, (i,), (4,)) * v))(abs(i) % 23, v).sum()
    ),
}
# Cannot be performed by means of copies
OTHER_UPDATES = {
    "last one": lambda x, i, v: x.at[i].set(v),
    "last row": lambda x, i, v: jnp.outer(x, x[:5]).at[i].set(jnp.outer(v, x[:5])),
    "last row of columns": lambda x, i, v: jnp.stack([x, x], 1).at[i, 1].set(v),
    "function": lambda x, i, v: x.at[i].apply(jnp.sin),
    "remainder": lambda x, i, v: lax.scatter_apply(
        x, i[:, None] % 23, lambda a: a % 0.7 + 1, lax.ScatterDimensionNumbers((), (0,), (0,)), update_shape=(200,)
    ),
}


@pytest.mark.parametrize("name", REDUCTIONS)
def test_reductions(name, used_methods):
    assert_matches_jax(REDUCTIONS[name], TARGETS, INDICES, UPDATES)
    wanted = used_methods[0]
    is_possible = wanted != "sequential" and (wanted, name) != ("parts", "windows that overlap")
    assert_used(used_methods, {wanted} if is_possible else set())


@pytest.mark.parametrize("name", OTHER_UPDATES)
def test_order_of_updates(name, used_methods):
    assert_matches_jax(OTHER_UPDATES[name], TARGETS, INDICES, UPDATES)
    assert_used(used_methods, {"parts"} & {used_methods[0]})


INDEPENDENT = {
    "whole slices": lambda x, i, j, v: x.at[:, j].add(v[:17, None]),
    "whole slices, last one": lambda x, i, j, v: x.at[:, j].set(v),
    "batches": lambda x, i, j, v: jax.vmap(lambda x, j, v: x.at[j].add(v))(x, jnp.stack([j[:17], j[17:34]], 1), v[:17]),
    "batches along another dimension": lambda x, i, j, v: jax.vmap(lambda x, i, v: x.at[i].set(v), (1, 0, 0), 1)(
        x, i[:180].reshape(9, 20), v[:180].reshape(9, 20)
    ),
    "unique indices": lambda x, i, j, v: x.at[jnp.argsort(v[:17])].set(x * 2, unique_indices=True),
    "slices in batches": lambda x, i, j, v: jax.vmap(lambda x, i: x.at[:, i].add(1.5))(
        x.repeat(4).reshape(17, 4, 9), j[:51].reshape(17, 3)
    ),
}


@pytest.mark.parametrize("name", INDEPENDENT)
def test_independent_updates(name, used_methods):
    assert_matches_jax(INDEPENDENT[name], MATRIX, ROWS, COLUMNS, UPDATES)
    assert_used(used_methods, {"independent"})


def test_updates_with_the_array_itself(used_methods):
    """The array must not be modified while its previous elements are still needed."""
    indices = np.abs(INDICES[:100]) % 20

    def program(x, indices):
        x, indices = jnp.sin(x), indices // 2
        in_loop = lax.fori_loop(0, 3, lambda _, x: x.at[indices].add(x), x)
        return x.at[indices].add(x), x.at[indices].set(x), indices.at[indices].add(indices), in_loop

    assert_matches_jax(program, UPDATES[:100], indices)


def test_single_windows(used_methods):
    def program(x, start, updates):
        return (
            x.at[1:-1, 1:-1].add(updates[:15, :7]), x.at[3].set(updates[0]), x.at[:, -1].multiply(updates[:, 0]),
            x.at[2:4, 5].min(0.0), x.at[start].add(updates[1]), x.at[40].set(1.0), x.at[-18, 2].set(1.0),
            x.at[()].add(1.0), x.at[start, start].add(1.0), x.at[5:5].add(1.0), x.at[jnp.zeros((0,), int)].add(1.0),
        )  # fmt: skip

    for start in (0, 16, 17, -1, -17, -18):
        assert_matches_jax(program, MATRIX, start, MATRIX[::-1])


def test_updates_in_loops(used_methods):
    def assemble(x, i, v):
        def step(k, x):
            return jnp.sin(x).at[(i + k) % 23].add(0.01 * v * x[i % 23]).at[i[k]].set(0.5)

        return lax.fori_loop(0, 6, step, x)

    assert_matches_jax(assemble, TARGETS, INDICES, UPDATES)
    assert_matches_jax(jax.grad(lambda x, i, v: jnp.sum(assemble(x, i, v) ** 2)), TARGETS, INDICES, UPDATES)


def random_case(generator):
    """An array, index vectors, updates and any combination of dimension numbers."""

    def positions(total, chosen):
        return sorted(generator.permutation(total)[:chosen].tolist())

    rank = int(generator.integers(1, 5))
    shape = generator.integers(1, 9, rank)
    kinds = generator.choice(["batching", "inserted", "window"], rank, p=[0.2, 0.4, 0.4])
    batching, inserted, window = (np.flatnonzero(kinds == kind).tolist() for kind in ("batching", "inserted", "window"))
    index_map = [d for d in generator.permutation(rank).tolist() if d not in batching and generator.random() < 0.7]
    window_sizes = [int(shape[d] if d not in index_map else generator.integers(1, shape[d] + 1)) for d in window]
    index_rank = len(batching) + int(generator.integers(0, 3))
    index_shape = generator.integers(1, 12, index_rank)
    index_batching = positions(index_rank, len(batching))
    generator.shuffle(index_batching)
    index_shape[index_batching] = shape[batching]
    indices = generator.integers(-2, 11, (*index_shape, len(index_map)))
    window_positions = positions(index_rank + len(window), len(window))
    sizes = iter(window_sizes), iter(index_shape)
    update_shape = [int(next(sizes[d not in window_positions])) for d in range(index_rank + len(window))]
    numbers = lax.ScatterDimensionNumbers(
        update_window_dims=tuple(window_positions),
        inserted_window_dims=tuple(inserted),
        scatter_dims_to_operand_dims=tuple(index_map),
        operand_batching_dims=tuple(batching),
        scatter_indices_batching_dims=tuple(index_batching),
    )
    return generator.normal(size=shape), indices, generator.normal(size=update_shape), numbers


@pytest.mark.parametrize("seed", range(12))
def test_any_dimension_numbers(seed, used_methods):
    generator = np.random.default_rng(seed)
    for _ in range(3):
        array, indices, updates, numbers = random_case(generator)
        operations = [lax.scatter, lax.scatter_add, lax.scatter_mul, lax.scatter_min, lax.scatter_max, lax.scatter_sub]
        scatter = operations[generator.integers(len(operations))]
        mode = ["clip", "drop"][generator.integers(2)]
        assert_matches_jax(lambda x, i, v: scatter(x, i, v, numbers, mode=mode), array, indices, updates)


VARIADIC_SCATTER = """
func.func public @main(%x: tensor<23xf64>, %n: tensor<23xi64>, %i: tensor<200x1xi64>, %v: tensor<200xf64>)
    -> (tensor<23xf64>, tensor<23xi64>) {
  %numbers = stablehlo.iota dim = 0 : tensor<200xi64>
  %results:2 = "stablehlo.scatter"(%x, %n, %i, %v, %numbers) ({
    ^bb0(%old: tensor<f64>, %old_number: tensor<i64>, %new: tensor<f64>, %new_number: tensor<i64>):
      %is_larger = stablehlo.compare GT, %new, %old : (tensor<f64>, tensor<f64>) -> tensor<i1>
      %value = stablehlo.select %is_larger, %new, %old : tensor<i1>, tensor<f64>
      %number = stablehlo.select %is_larger, %new_number, %old_number : tensor<i1>, tensor<i64>
      stablehlo.return %value, %number : tensor<f64>, tensor<i64>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>
  } : (tensor<23xf64>, tensor<23xi64>, tensor<200x1xi64>, tensor<200xf64>, tensor<200xi64>)
    -> (tensor<23xf64>, tensor<23xi64>)
  return %results#0, %results#1 : tensor<23xf64>, tensor<23xi64>
}
"""


def test_several_arrays(used_methods):
    """The largest contribution to each element and its number."""
    arguments = TARGETS, np.full(23, -1), INDICES[:, None], UPDATES
    values, numbers = jit(with_program(VARIADIC_SCATTER, lambda x, n, i, v: (x, n), *arguments))(*arguments)
    expected_values, expected_numbers = TARGETS.copy(), np.full(23, -1)
    for number, (index, value) in enumerate(zip(INDICES, UPDATES)):
        if 0 <= index < 23 and value > expected_values[index]:
            expected_values[index], expected_numbers[index] = value, number
    np.testing.assert_array_equal(values, expected_values)
    np.testing.assert_array_equal(numbers, expected_numbers)
