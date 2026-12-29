"""How arrays get into and out of compiled programs."""

import ctypes
import gc
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, assert_trees_match, compile_only, interceptor, jit, jit_with_xla
from jax.sharding import NamedSharding, PartitionSpec
from processes import run_python

from jax_llvm.settings import Fallback

LARGE = 1 << 16  # elements of an array that the memory allocator treats in another way than small ones


def results_of_several_kinds(x):
    """Small, large, scalar, weakly typed, boolean and empty results."""
    return (
        x + 1,
        jnp.full(LARGE, x[0]),
        x.sum(),
        2.0,
        x > 1,
        x[:0],
        jnp.arange(3, dtype=jnp.int8) + x[0].astype(jnp.int8),
    )


def test_results_keep_their_values():
    compiled = jit(results_of_several_kinds)
    inputs = [jnp.arange(4.0) + number for number in range(40)]
    results = [compiled(x) for x in inputs]
    del inputs[::2], results[::2]  # memory that is not needed any more may be used again
    gc.collect()
    results += [compiled(x) for x in inputs]
    for x, result in zip(inputs * 2, results):
        assert_trees_match(result, results_of_several_kinds(x))


def test_types_of_results_match():
    ours, expected = (compile(results_of_several_kinds)(jnp.arange(4.0)) for compile in (jit, jit_with_xla))
    for array, other in zip(ours, expected):
        assert isinstance(array, jax.Array)
        assert (array.weak_type, array.committed, array.devices()) == (
            other.weak_type,
            other.committed,
            other.devices(),
        )


def test_search_for_nans():
    """Memory that has not been initialized may contain NaNs, which are not mistakes of the program."""
    compiled = jit(lambda x: (jnp.log(x), x))
    good, bad = jnp.ones(1000), -jnp.ones(1000)
    for _ in range(100):
        compiled(bad)
    with jax.debug_nans(True):
        for _ in range(100):
            compiled(good)
        with pytest.raises(FloatingPointError, match="log"):
            compiled(bad)


def test_functions_without_compilation():
    calls = []

    def program(x):
        calls.append(x)
        return x + 1

    compiled = jit(program)
    compiled(1.0), compiled(2.0)
    assert len(calls) == 1
    with jax.disable_jit():
        assert compiled(3.0) == 4.0 and calls[-1] == 3.0


def test_results_as_arguments():
    def step(position, velocity, field):
        return position + 0.1 * velocity, velocity - 0.1 * jnp.sin(position), field * 0.9 + position[0]

    initial = jnp.arange(3.0), jnp.ones(3), jnp.zeros(LARGE)
    states = [initial, initial]
    for _ in range(50):
        states = [compiled(*state) for compiled, state in zip((jit(step), jit_with_xla(step)), states)]
    assert_trees_match(*states)


def test_results_can_be_donated():
    compiled = jit(lambda x: (x + 1, jnp.full(LARGE, x[0])))
    consume = jax.jit(lambda small, large: (small * 2, large * 2), donate_argnums=(0, 1))
    for number in range(20):
        small, large = consume(*compiled(jnp.full(3, float(number))))
        np.testing.assert_array_equal(small, np.full(3, 2.0 * number + 2))
        np.testing.assert_array_equal(large, np.full(LARGE, 2.0 * number))


def test_donated_arguments_are_replaced():
    """Results are written to the memory of arguments, even if other results still need their former content."""

    def step(x, y, unrelated):
        return y - x[::-1], jnp.cumsum(x) + y, x[0], unrelated[:, 0]

    arguments = np.arange(1000.0), np.ones(1000), np.ones((3, 2))
    expected = jit_with_xla(step)(*arguments)
    compiled = jax.jit(step, donate_argnums=(0, 1))
    for _ in range(3):
        donated = [jnp.asarray(argument) + 0 for argument in arguments]
        addresses = {array.unsafe_buffer_pointer() for array in donated[:2]}
        results = compiled(*donated)
        assert_trees_match(results, expected)
        assert {array.unsafe_buffer_pointer() for array in results[:2]} == addresses
        assert donated[0].is_deleted() and donated[1].is_deleted() and not donated[2].is_deleted()


def test_donated_state_of_a_simulation():
    def step(state):
        position, velocity, count = state
        force = jnp.roll(position, 1) - 2 * position + jnp.roll(position, -1)
        return position + 0.1 * velocity, velocity + 0.1 * force, count + 1

    initial = lambda: (jnp.sin(jnp.arange(500.0)), jnp.zeros(500), jnp.asarray(0))  # noqa: E731
    compiled, reference = jax.jit(step, donate_argnums=0), jit_with_xla(step)
    state, expected = initial(), initial()
    for _ in range(100):
        state, expected = compiled(state), reference(expected)
    assert_trees_match(state, expected)


def test_many_arguments_and_results():
    arrays = [np.arange(3.0) + number for number in range(100)]
    assert_matches_jax(lambda arrays: [array * 2 for array in arrays[::-1]], arrays)


def test_empty_arrays():
    empty = np.zeros((0, 3))
    assert_matches_jax(lambda x: (x + 1, x.sum(0), x.T @ x, jnp.concatenate([x, jnp.ones((2, 3))])), empty)


def test_numpy_arguments():
    array = np.arange(24.0).reshape(4, 6)
    read_only = array.copy()
    read_only.flags.writeable = False
    compiled = jit(lambda x: x * 2)
    for argument in (
        array,
        read_only,
        array.T,
        array[::2, ::-1],
        np.asfortranarray(array),
        array[:0],
    ):
        np.testing.assert_array_equal(compiled(argument), argument * 2)
    for scalar in (1, 2.5, True, 1j, np.float32(3), np.int8(4)):
        assert_matches_jax(lambda x: x * 2, scalar)


def test_arrays_on_several_devices():
    if jax.device_count() < 2:
        pytest.skip("needs several devices")
    x = jnp.arange(8.0).reshape(4, 2)
    mesh = jax.make_mesh((2,), ("device",))
    compiled = jit(lambda x: x * 2)
    np.testing.assert_array_equal(compiled(jax.device_put(x, jax.devices()[1])), x * 2)
    with interceptor.override(fallback=Fallback.LOG):  # XLA divides the program among the devices
        for partition in (PartitionSpec("device"), PartitionSpec()):
            np.testing.assert_array_equal(compiled(jax.device_put(x, NamedSharding(mesh, partition))), x * 2)


def test_deleted_arrays_are_refused():
    x = jnp.arange(3.0) + 1
    x.delete()
    with pytest.raises(RuntimeError, match="deleted"):
        jit(lambda x: x * 2)(x)


def test_arguments_are_awaited():
    """JAX returns arrays before their computation has finished."""
    slow = jax.jit(lambda x: jax.lax.fori_loop(0, 2000, lambda _, y: jnp.sin(y) + 1e-3, x))
    x = jnp.ones(20000)
    np.testing.assert_allclose(jit(lambda x: x + 1)(slow(x)), np.asarray(slow(x)) + 1)


def test_unused_arguments():
    """They are not passed on, but the others still have to arrive in the right place."""
    table = jnp.arange(5000.0)  # a constant of the program

    def program(unused, x, key, options, flag, *, scale, offset):
        sizes = unused.shape[0] + options["a"].shape[0]  # the shapes are known without the elements
        return x * scale + table[:4] + sizes, options["b"]

    options = {"a": jnp.ones((2, 3)), "b": jnp.arange(3), "c": None}
    arguments = (jnp.zeros(7), jnp.arange(4.0), jax.random.key(0), options, True)
    compiled, reference = (compile(program, static_argnums=4) for compile in (jit, jit_with_xla))
    for scale in (2.0, 3.0):
        named = {"scale": scale, "offset": np.ones(3)}
        assert_trees_match(compiled(*arguments, **named), reference(*arguments, **named))
    assert_matches_jax(lambda x, y: 3.0, 1.0, np.ones(3))
    assert_matches_jax(lambda x, y: (y, y), 1.0, np.ones(3))


def test_unused_results_of_loops_are_not_computed():
    def program(x):
        final, (outputs, _) = jax.lax.scan(lambda s, _: (jnp.sin(s), (s * 2, jnp.outer(s, s))), x, None, 9)
        return final, outputs[3]

    assert_matches_jax(program, np.arange(100.0))
    assert compile_only(program, np.arange(100.0)).program.layout.temporary_bytes < 100_000


def test_keys():
    keys = jax.random.split(jax.random.key(0), 3)
    assert_matches_jax(lambda keys: (keys[::-1], jax.random.bits(keys[0])), keys)


def test_jax_stores_arrays_in_row_major_order():
    """Programs read the memory of JAX arrays directly and rely on this."""
    from jax.experimental import layout

    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    column_major = layout.Format(layout.Layout((0, 1)), sharding)
    x = jnp.arange(6.0).reshape(2, 3)
    for array in (x.T + 0, jax.device_put(x, column_major), jax.jit(lambda x: x + 0, out_shardings=column_major)(x)):
        memory = ctypes.cast(array.unsafe_buffer_pointer(), ctypes.POINTER(ctypes.c_double))
        np.testing.assert_array_equal(np.ctypeslib.as_array(memory, (6,)), np.asarray(array).ravel())


@pytest.mark.skipif(jax.__version_info__ < (0, 12, 1), reason="XLA prefers the usual layout")
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_layouts_chosen_by_the_program(order):
    from jax.experimental import layout

    def program(x):
        return layout.with_layout_constraint(x * 2, layout.Layout(order[::-1])), x + 1

    results = jax.jit(program, out_shardings=layout.Format(layout.Layout.AUTO))(jnp.arange(6.0).reshape(2, 3))
    assert [array.format.layout.major_to_minor for array in results] == [order[::-1], (0, 1)]
    np.testing.assert_array_equal(results[0], 2 * np.arange(6.0).reshape(2, 3))


def test_first_calls_from_several_threads():
    """Several threads compile their programs at the same time, among them the first ones of the process."""
    code = """
        import jax, jax.numpy as jnp, numpy as np
        from concurrent.futures import ThreadPoolExecutor
        x = np.random.default_rng(0).normal(size=(300, 300))
        programs = [
            lambda x: jnp.sin(x) + jnp.sum(x, 0),
            lambda x: jnp.linalg.cholesky(x @ x.T + 1000 * jnp.eye(300)),
            lambda x: jnp.fft.rfft(x).real,
            lambda x: jax.lax.map(lambda row: jnp.sort(row).cumsum(), x),
        ]
        with ThreadPoolExecutor(12) as threads:
            results = threads.map(lambda number: jax.jit(programs[number % 4])(x), range(12))
            print(float(sum(abs(result).sum() for result in results)))
    """
    expected = float(run_python(code, JAX_LLVM="0").stdout)
    for _ in range(3):
        actual = float(run_python(code, JAX_LLVM="1", JAX_LLVM_FALLBACK="error").stdout)
        assert actual == pytest.approx(expected, rel=1e-3)


def test_chained_calls_from_several_threads():
    step = jit(lambda x, total: (x * 0.5 + 1, total + x.sum(), jnp.full(LARGE, x[0])))

    def simulate(start):
        x, total = jnp.full(5, float(start)), jnp.asarray(0.0)
        for _ in range(200):
            x, total, large = step(x, total)
        return x, total, large[-1]

    expected = [simulate(start) for start in range(16)]
    with ThreadPoolExecutor(8) as threads:
        assert_trees_match(list(threads.map(simulate, range(16))), expected, tolerance=0)
