"""Loops that update arrays in place, let them alternate between two places or exchange their memory."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compare_repeatedly, compile_only
from jax import lax

from jax_llvm.compiler import ir_builder, machine_code

pytestmark = pytest.mark.usefixtures("thread_mode")
RANDOM = np.random.default_rng(6)


def smooth(array):
    return 0.5 * array + 0.25 * (jnp.roll(array, 1) + jnp.roll(array, -1))


def sharpen(array):
    return 1.5 * array - 0.25 * (jnp.roll(array, 1) + jnp.roll(array, -1))


def powers(x, y, mask):
    """Some elements keep their values."""

    def step(_, arrays):
        x, y = arrays
        return jnp.where(mask, jnp.sqrt(x), x), jnp.where(mask, x + y, y)

    return lax.fori_loop(0, 10, step, (x, y))


@pytest.mark.parametrize("has_slow_masked_stores", [True, False])
def test_unchanged_elements(has_slow_masked_stores, monkeypatch):
    """They are stored again if this is faster than storing only some elements of a vector."""
    monkeypatch.setattr(ir_builder, "has_slow_masked_stores", lambda: has_slow_masked_stores)
    x = np.linspace(1, 2, 1000)
    arguments = x, x[::-1], np.arange(1000) % 3 == 0
    modules = compile_only(powers, *arguments).modules
    assembly = "".join(machine_code.target_machine().emit_assembly(module.optimized) for module in modules)
    assert "sqrt" in assembly
    assert not (has_slow_masked_stores and "maskmov" in assembly)
    assert_matches_jax(powers, *arguments)


# -- conditions ------------------------------------------------------------------------------


def loop_in_condition(array):
    return lax.fori_loop(0, 3, lambda index, array: array.at[index].add(1.0), array)


def branch_in_condition(array):
    return lax.cond(array[0] > 1, lambda array: array.at[1].set(0.0), lambda array: array.at[2].set(1.0), array)


CONDITIONS = {
    "scatter": lambda array: array.at[0].set(0.0),
    "update of a slice": lambda array: lax.dynamic_update_slice(array, jnp.zeros(3), (2,)),
    "another shape": lambda array: array.reshape(-1, 2).at[1, 1].set(0.0),
    "sort": jnp.sort,
    "loop": loop_in_condition,
    "branch": branch_in_condition,
}


@pytest.mark.parametrize("size", [12, 3000])
@pytest.mark.parametrize("modify", CONDITIONS.values(), ids=CONDITIONS)
def test_condition_works_with_a_copy(modify, size):
    def program(array):
        return lax.while_loop(lambda array: jnp.sum(modify(array)) < 5 * size, lambda array: array + 1, array)

    assert_matches_jax(program, RANDOM.uniform(size=size))
    assert_matches_jax(jax.vmap(program), RANDOM.uniform(size=(7, size)))


# -- several loops ---------------------------------------------------------------------------------


def alternate(count, state):
    return lax.fori_loop(0, count, lambda _, state: (smooth(state[0]), sharpen(state[1])), state)


def exchanged_afterwards(count, state):
    return lax.fori_loop(0, 3, lambda _, state: alternate(count, state)[::-1], state)


def exchanged_by_another_loop(count, state):
    first, second = alternate(count, (2 * state[0], state[1] + 1))
    return lax.fori_loop(0, 2, lambda _, state: (jnp.sin(state[1]), jnp.cos(state[0])), (second, first))


def used_afterwards(count, state):
    def step(_, state):
        first, second = state
        smoothed = lax.fori_loop(0, count, lambda _, array: smooth(array), first)
        latest = jnp.tanh(jnp.roll(smoothed, 3)) + second
        return latest, second + 0.1 * jnp.roll(latest, 2) * smoothed[::-1]

    return lax.fori_loop(0, 3, step, state)


def within_a_branch(count, state):
    def step(_, state):
        return lax.cond(
            jnp.sum(state[0]) > 0,
            lambda state: alternate(count, state)[::-1],
            lambda state: (state[1] + 1, state[0] * 2),
            state,
        )

    return lax.fori_loop(0, 3, step, state)


def batch_with_exchanged_arrays(count, state):
    """Several threads store each final value of the loop."""

    def exchange(first, second):
        return lax.fori_loop(0, count, lambda _, state: (state[1].at[2].set(0.25)[::-1], state[0]), (first, second))

    first, second = (array.reshape(2, -1) for array in state)
    first, second = jax.vmap(exchange)(jnp.sin(first), jnp.tanh(second))
    return first * 2, second * 3


@pytest.mark.parametrize("size", [200, 20_000])
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize(
    "program",
    [
        exchanged_afterwards,
        exchanged_by_another_loop,
        used_afterwards,
        within_a_branch,
        batch_with_exchanged_arrays,
    ],
)
def test_loops_with_alternating_arrays(program, count, size):
    """It depends on the number of iterations where the results of the inner loop are."""
    assert_matches_jax(lambda *state: program(count, state), *RANDOM.normal(size=(2, size)))


# -- arrays that several iterations modify at the same time ------------------------------------------


def columns_in_two_steps(grid):
    def step(column, grid):
        grid = grid.at[:, column].set(jnp.tanh(grid[:, column]) + 1)
        return grid.at[:, column].multiply(jnp.sum(grid[3, column]))

    return lax.fori_loop(0, 2, step, grid)


def columns_in_loops(grid):
    def step(column, grid):
        return lax.fori_loop(0, 3, lambda _, grid: grid.at[:, column].set(jnp.sin(grid[:, column]) + 1), grid)

    return lax.fori_loop(0, 2, step, grid)


def columns_in_branches(grid):
    def step(column, grid):
        return lax.cond(
            grid[0, column] > 0,
            lambda grid: grid.at[:, column].set(jnp.exp(grid[:, column])),
            lambda grid: grid.at[:, column].add(1.0).at[:, column].multiply(2.0),
            grid,
        )

    return lax.fori_loop(0, 2, step, grid)


@pytest.mark.parametrize("row_count", [24, 25, 27])
@pytest.mark.parametrize("program", [columns_in_two_steps, columns_in_loops, columns_in_branches])
def test_iterations_only_store_their_own_elements(program, row_count):
    """Copying whole rows, even back to where they were, would undo what other iterations store meanwhile."""
    compare_repeatedly(program, RANDOM.normal(size=(row_count, 50_000)))


# -- previous values --------------------------------------------------------------------------------


def leapfrog(state):
    previous, current = state
    return current, 2 * current - previous + 0.2 * (jnp.roll(current, 1) - 2 * current + jnp.roll(current, -1))


def three_steps(state):
    first, second, third, value = state
    return second, third, smooth(value), value + 0.1 * (23 * third - 16 * second + 5 * first) / 12


def rotation(state):
    return state[1], state[2], state[0] * 0.5


def previous_sum(state):
    array, total, difference = state
    return jnp.tanh(array + 0.1 * total), total + array, array - difference[::-1]


STEPS = {
    "leapfrog": (leapfrog, 2),
    "three steps": (three_steps, 4),
    "rotation": (rotation, 3),
    "sums": (previous_sum, 3),
}


@pytest.mark.parametrize("size", [50, 5000])
@pytest.mark.parametrize("count", [1, 2, 3, 5])
@pytest.mark.parametrize("name", STEPS)
def test_steps_that_need_previous_values(name, count, size):
    step, array_count = STEPS[name]

    def program(*state):
        return lax.fori_loop(0, count, lambda _, state: step(state), state)

    assert_matches_jax(program, *RANDOM.normal(size=(array_count, size)))
    assert_matches_jax(jax.vmap(program), *RANDOM.normal(size=(array_count, 7, size)))


# -- memory ----------------------------------------------------------------------------------------


def laplacian(grid):
    padded = jnp.pad(grid, 1)
    neighbours = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
    return 4 * grid - neighbours


def conjugate_gradients(b):
    def step(_, state):
        x, residual, direction, norm = state
        product = laplacian(direction)
        length = norm / jnp.sum(direction * product)
        x, residual = x + length * direction, residual - length * product
        next_norm = jnp.sum(residual * residual)
        return x, residual, residual + next_norm / norm * direction, next_norm

    return lax.fori_loop(0, 10, step, (jnp.zeros_like(b), b, b, jnp.sum(b * b)))[0]


def jacobi(b):
    return lax.fori_loop(0, 10, lambda _, x: x + 0.2 * (b - laplacian(x)), jnp.zeros_like(b))


def momentum(b):
    def step(_, state):
        x, velocity = state
        velocity = 0.9 * velocity - 0.05 * (laplacian(x) - b)
        return x + velocity, velocity

    return lax.fori_loop(0, 10, step, (jnp.zeros_like(b), jnp.zeros_like(b)))[0]


def wave(b):
    return lax.fori_loop(0, 10, lambda _, s: (s[1], 2 * s[1] - s[0] - 0.2 * laplacian(s[1])), (b, 0.9 * b))[1]


@pytest.mark.structure
@pytest.mark.parametrize("program, limit", [(conjugate_gradients, 4.2), (jacobi, 2.1), (momentum, 3.1), (wave, 2.1)])
def test_few_arrays_are_stored(program, limit):
    b = RANDOM.normal(size=(256, 256))
    assert_matches_jax(program, b)
    assert compile_only(program, b).program.layout.temporary_bytes < limit * b.nbytes


@pytest.mark.structure
def with_inputs_from_initial_state(array):
    state = jnp.sin(array)
    return lax.scan(lambda state, x: (jnp.sin(state) + x, state.sum()), state, state[:9])


def with_reversed_initial_state(array):
    """The iterations are independent of each other."""
    state = jnp.sin(array).reshape(10, -1)
    inputs = state[::-1]
    return lax.fori_loop(0, 10, lambda index, state: state.at[index].set(2 * inputs[index]), state)


@pytest.mark.parametrize("size", [20, 5000])
@pytest.mark.parametrize("program", [with_inputs_from_initial_state, with_reversed_initial_state])
def test_constants_of_a_loop_that_are_parts_of_its_initial_state(program, size):
    """They are copied before the loop overwrites the array."""
    compare_repeatedly(program, RANDOM.normal(size=size))


@pytest.mark.structure
def test_initial_values_are_computed_in_the_memory_of_the_results():
    def damped_waves(b):
        start = jnp.sin(b), jnp.cos(b)
        return lax.fori_loop(0, 10, lambda _, s: (0.5 * s[0] + s[1], jnp.cos(s[0])), start)

    b = RANDOM.normal(size=(30, 30))  # too small for tiles, which would need some memory
    assert_matches_jax(damped_waves, b)
    assert compile_only(damped_waves, b).program.layout.temporary_bytes < 0.1 * b.nbytes


@pytest.mark.parametrize("program", [conjugate_gradients, jacobi, momentum, wave])
def test_parts_of_different_sizes(program):
    assert_matches_jax(program, RANDOM.normal(size=(257, 131)))


# -- random programs ------------------------------------------------------------------------------

SHAPES = [(200,), (3000,), (40, 12), (7, 60), (150, 90)]


def random_expression(random, arrays, depth=2):
    """A function of some arrays, whose elements may depend on other ones than those with the same index."""

    def operand():
        return random_expression(random, arrays, depth - 1)

    array = arrays[random.integers(len(arrays))]
    match random.integers(9) if depth else 0:
        case 0 | 1:
            return array
        case 2:
            return jnp.roll(operand(), int(random.integers(-3, 4)), int(random.integers(array.ndim)))
        case 3:
            return jnp.flip(operand(), int(random.integers(array.ndim)))
        case 4:
            return jnp.tanh(operand())
        case 5:
            return operand().at[int(random.integers(array.shape[0]))].set(float(random.normal()))
        case 6:
            return jnp.where(operand() > 0, array, 0.5 * operand())
        case 7:
            return operand() * 0.5 + 0.3 * operand()
        case 8:
            return 0.9 * array - 0.1 * jnp.mean(operand())


def random_statements(seed, arrays, nesting=2):
    """Computes as many arrays; JAX may call this several times for the same loop and always gets the same program."""
    random = np.random.default_rng(seed)
    known = list(arrays)
    for _ in range(random.integers(1, 5)):
        latest, seed, count = tuple(known[-len(arrays) :]), int(random.integers(1 << 30)), int(random.integers(1, 5))

        def nested(arrays, variant=0, seed=seed):
            return random_statements(seed + variant, arrays, nesting - 1)

        def is_small(arrays, seed=seed):
            return jnp.sum(random_expression(np.random.default_rng(seed), arrays)) < 1e6

        match random.integers(9) if nesting else 0:
            case 0 | 1 | 2 | 3:
                known.append(random_expression(random, known))
            case 4:
                known.extend(lax.fori_loop(0, count, lambda _, state: nested(state), latest))
            case 5:
                condition = lambda state, count=count: (state[0] < count) & is_small(state[1])
                known.extend(lax.while_loop(condition, lambda state: (state[0] + 1, nested(state[1])), (0, latest))[1])
            case 6:
                known.extend(lax.cond(jnp.sum(known[-1]) > 0, nested, lambda state: nested(state, 1), latest))
            case 7:
                known.extend(lax.scan(lambda state, _: (nested(state), jnp.sum(state[0])), latest, None, count)[0])
            case 8:
                known.append(jax.jit(nested)(latest)[0])
    return tuple(known[position] for position in random.integers(len(known), size=len(arrays)))


def random_program(seed):
    random = np.random.default_rng(seed)
    shape = SHAPES[random.integers(len(SHAPES))]
    arrays = [random.normal(size=shape) for _ in range(random.integers(1, 4))]
    return lambda *arrays: random_statements(seed, arrays), arrays


# Former versions of the package executed these programs incorrectly.
PROGRAMS = [
    2,
    52,
    99,
    257,
    275,
    1110,
    1118,
    1135,
    1185,
    1235,
    1268,
    1279,
    2037,
    2156,
    2181,
    2300,
    2325,
    3059,
    4313,
    7364,
]
BATCHED_PROGRAMS = [99, 1110, 1185, 2037, 2181, 2325, 2379, 2403, 3246, 4407, 5262, 6027, 6225, 6249]


@pytest.mark.parametrize("seed", PROGRAMS)
def test_random_programs(seed):
    program, arrays = random_program(seed)
    assert_matches_jax(program, *arrays, tolerance=1e-6)


@pytest.mark.parametrize("batch_size", [2, 37])
@pytest.mark.parametrize("seed", BATCHED_PROGRAMS)
def test_batches_of_random_programs(seed, batch_size):
    program, arrays = random_program(seed)
    batches = [np.stack([factor * (array + 0.1) for factor in np.linspace(-1, 1, batch_size)]) for array in arrays]
    assert_matches_jax(jax.vmap(program), *batches, tolerance=1e-6)
