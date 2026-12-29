"""Programs that call Python functions."""

import re
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, jit
from jax import lax
from jax.experimental.buffer_callback import buffer_callback
from processes import run_python

VECTOR = np.random.default_rng(0).normal(size=12)
MATRIX = VECTOR.reshape(4, 3)


def test_callbacks():
    calls = []

    def host_function(x, scale):
        calls.append(x.shape)
        return np.cumsum(x) * scale

    def program(x):
        def body(i, state):
            return jax.pure_callback(host_function, jax.ShapeDtypeStruct(x.shape, x.dtype), state, 0.5) + i

        return lax.fori_loop(0, 3, body, x)

    assert_matches_jax(program, VECTOR)
    assert len(calls) >= 6


def test_debug_print(capsys):
    jit(lambda x: jax.debug.print("value {}", x.sum()))(np.ones(3))
    jax.effects_barrier()
    assert "value 3.0" in capsys.readouterr().out


def test_callback_errors_are_raised():
    def fail(x):
        raise RuntimeError("from the host")

    def program(x):
        return lax.while_loop(
            lambda s: True, lambda s: jax.pure_callback(fail, jax.ShapeDtypeStruct((), x.dtype), s), x
        )

    with pytest.raises(RuntimeError, match="from the host"):
        jit(program)(1.0)


def test_callback_errors_reach_the_calling_thread():
    def positive(x):
        time.sleep(0.001)
        if x < 0:
            raise ValueError(f"negative: {x}")
        return x

    compiled = jit(lambda x: jax.pure_callback(positive, jnp.float64(0), x) + 1)

    def outcome(x):
        try:
            return float(compiled(x))
        except (jax.errors.JaxRuntimeError, ValueError) as error:  # depends on the type of the argument
            return re.search("negative: \\S+", str(error))[0]

    compiled(1.0)
    inputs = [float(x) * (-1) ** x for x in range(1, 65)]
    with ThreadPoolExecutor(8) as pool:
        outcomes = list(pool.map(outcome, inputs))
    assert outcomes == [x + 1 if x > 0 else f"negative: {x}" for x in inputs]


@pytest.mark.parametrize("ordered", [False, True])
def test_callbacks_with_effects(ordered, capfd):
    received = []

    def receive(value, factor):
        received.append(value.sum() * factor)
        return np.float64(len(received))

    def program(x):
        first = jax.experimental.io_callback(receive, np.float64(0), x, 2.0, ordered=ordered)
        second = jax.experimental.io_callback(receive, np.float64(0), x + first, 3.0, ordered=ordered)
        jax.debug.print("total: {total:.3f}", total=x.sum(), ordered=ordered)
        jax.debug.callback(lambda value: received.append(value), x[0, 0], ordered=ordered)
        return first, second

    results = jit(program)(MATRIX)
    if ordered:
        expected = [2 * MATRIX.sum(), 3 * (MATRIX + 1).sum(), MATRIX[0, 0]]
        np.testing.assert_allclose(received, expected)
        np.testing.assert_allclose(results, [1.0, 2.0])
    assert len(received) == 3
    assert f"total: {MATRIX.sum():.3f}" in capfd.readouterr().out


def test_floating_point_mode():
    """Programs treat subnormal numbers as zero, but Python functions must not."""
    smallest = np.float32(1e-45)
    received = []
    program = jit(lambda x: jax.pure_callback(lambda x: received.append(x / 2 + smallest) or x, x, x) / 4)
    assert program(np.float32(2e-38)) == 0
    assert received[0] == np.float32(1e-38) and smallest / np.float32(1) > 0


def test_compilation_during_tracing():
    """JAX may compile a program while it is translating another one."""
    program = jax.make_jaxpr(lambda: jax.vmap(jnp.linalg.inv)(jnp.stack([2 * jnp.eye(3)] * 2)))()
    with jax.ensure_compile_time_eval():
        (inverses,) = jax.core.eval_jaxpr(program.jaxpr, program.consts)
    np.testing.assert_allclose(inverses, np.stack([np.eye(3) / 2] * 2))


def test_functions_that_overwrite_their_arguments():
    def double(context, result, argument):
        result, argument = np.asarray(result), np.asarray(argument)
        assert result.ctypes.data == argument.ctypes.data
        result *= 2

    call = buffer_callback(double, jax.ShapeDtypeStruct(VECTOR.shape, VECTOR.dtype), input_output_aliases={0: 0})
    result, sine = jit(lambda x: (call(jnp.sin(x)), jnp.sin(x)))(VECTOR)
    np.testing.assert_allclose(sine, np.sin(VECTOR))
    np.testing.assert_allclose(result, 2 * np.sin(VECTOR))


def test_programs_from_the_cache(tmp_path):
    """They call the functions of the process that uses them."""
    code = """
        import sys, jax, numpy as np
        def scale(x):
            return x * int(sys.argv[1])
        def program(x):
            return jax.pure_callback(scale, x, x) + jax.pure_callback(lambda x: scale(x + 1), x, x)
        print(jax.jit(program)(np.float32(1)))
    """
    options = {"JAX_COMPILATION_CACHE_DIR": str(tmp_path), "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0"}
    options |= {"JAX_LOG_COMPILES": "1", "JAX_LLVM": "1"}
    results = [run_python(code, arguments=[factor], **options) for factor in ("10", "100")]
    assert [float(result.stdout) for result in results] == [30, 300]
    is_cached = jax.__version_info__ >= (0, 11)  # which older versions only do for programs without callbacks
    assert ["JAX-LLVM compiled jit_program" in result.stderr for result in results] == [True, not is_cached]
