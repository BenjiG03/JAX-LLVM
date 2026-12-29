"""Environment variables, programs that are left to XLA, messages for the user and JAX's cache of programs."""

import logging
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import interceptor, jit
from processes import run_python

from jax_llvm.compiler import machine_code
from jax_llvm.interception import UnsupportedProgram
from jax_llvm.settings import Fallback

PROGRAM = """
import jax, jax.numpy as jnp
print(jax.jit(lambda x: jnp.sum(jnp.sin(x)))(jnp.arange(5.0)))
"""
SUM_OF_SINES = "1.1350"
COMPILED = "JAX-LLVM compiled jit__lambda"


# -- environment variables ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "switch, is_active", [("1", True), ("true", True), ("0", False), ("off", False), (None, False)]
)
def test_switch(switch, is_active):
    variables = {"JAX_LOG_COMPILES": "1"} | ({"JAX_LLVM": switch} if switch else {})
    result = run_python(PROGRAM, **variables)
    assert SUM_OF_SINES in result.stdout
    assert (COMPILED in result.stderr) == is_active


def test_nothing_is_imported_unless_it_is_used():
    code = PROGRAM + "import sys; print([name for name in sys.modules if name in ('llvmlite', 'jax_llvm.compiler')])"
    assert run_python(code).stdout.splitlines()[-1] == "[]"


@pytest.mark.parametrize(
    "variables, message",
    [
        ({"JAX_LLVM_NUM_THREAD": "2"}, "did you mean JAX_LLVM_NUM_THREADS?"),
        ({"JAX_LLVM_ENABLED": "1"}, "unknown option JAX_LLVM_ENABLED"),
        ({"JAX_LLVM_NUM_THREADS": "0"}, "greater than 0"),
        ({"JAX_LLVM_FALLBACK": "never"}, "'warn', 'log' or 'error'"),
        ({"JAX_LLVM_TILE_SIZE": "large"}, "could not parse value and unit from byte string"),
        ({"JAX_LLVM_TILE_SIZE": "0"}, "greater than 0"),
        ({"JAX_LLVM_THREAD_START_TIME": "-1"}, "greater than or equal to 0"),
        ({"JAX_LLVM": "perhaps"}, "valid boolean"),
    ],
)
def test_invalid_options_stop_the_program(variables, message):
    result = run_python(PROGRAM, is_expected_to_fail=True, **{"JAX_LLVM": "1", **variables})
    assert message in result.stderr


@pytest.mark.parametrize("fallback", ["warn", "error"])
@pytest.mark.parametrize(
    "difference",
    [
        "compiler.backend_compile_and_load = lambda *arguments: compile(*arguments)",  # other names of parameters
        "xla_client._xla.register_custom_call_target = lambda *arguments: 1 / 0",  # for example because it is too old
    ],
)
def test_incompatible_versions_of_jax(difference, fallback):
    imports = "from jax._src import compiler\nfrom jaxlib import xla_client\n"
    code = imports + f"compile = compiler.backend_compile_and_load\n{difference}\n" + PROGRAM
    is_strict = fallback == "error"
    result = run_python(code, is_expected_to_fail=is_strict, JAX_LLVM="1", JAX_LLVM_FALLBACK=fallback)
    assert f"does not work with JAX {jax.__version__}" in result.stderr
    assert (SUM_OF_SINES in result.stdout) == (not is_strict)


def test_number_of_threads():
    code = PROGRAM + "from jax_llvm.runtime_library import runtime_library as r; print(r().jax_llvm_thread_count())"
    assert run_python(code, JAX_LLVM="1", JAX_LLVM_NUM_THREADS="3").stdout.split()[-1] == "3"


def test_dump(tmp_path):
    run_python(PROGRAM, JAX_LLVM="1", JAX_LLVM_DUMP_TO=str(tmp_path / "programs"))
    contents = {path.name.partition(".")[2]: path.read_text() for path in (tmp_path / "programs").glob("*lambda*")}
    assert set(contents) == {"mlir", "ll", "optimized.ll", "s", "loops.txt"}
    assert "stablehlo.sine" in contents["mlir"] and "define" in contents["optimized.ll"] and "entry" in contents["s"]


# -- programs that XLA has to compile ------------------------------------------------------------------


def unsupported(x):
    return jnp.cbrt(x) + 1


@pytest.fixture
def cube_roots_are_unsupported(monkeypatch):
    from jax_llvm.compiler.registry import OPERATION_LOWERINGS

    def refuse(lowering, entry):
        raise NotImplementedError("cube roots are not supported")

    monkeypatch.setitem(OPERATION_LOWERINGS, "stablehlo.cbrt", refuse)


def test_unsupported_programs_cause_one_warning(cube_roots_are_unsupported):
    x = np.arange(8.0)
    with interceptor.override(fallback=Fallback.WARN):
        with pytest.warns(UserWarning, match="leaves jit_unsupported to XLA: cube roots are not supported"):
            np.testing.assert_allclose(jit(unsupported)(x), np.cbrt(x) + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            jit(unsupported)(x)  # for the same reason


def test_unsupported_programs_are_logged(cube_roots_are_unsupported, caplog):
    with interceptor.override(fallback=Fallback.LOG), warnings.catch_warnings(), caplog.at_level(logging.INFO):
        warnings.simplefilter("error")
        jit(unsupported)(np.arange(8.0))
    assert "cube roots are not supported" in caplog.text


def test_unsupported_programs_are_errors(cube_roots_are_unsupported):
    with pytest.raises(UnsupportedProgram, match="cube roots"):
        jit(unsupported)(np.arange(8.0))


def test_internal_errors_do_not_stop_the_program(monkeypatch):
    def fail(llvm_text):
        raise ValueError("something unexpected")

    monkeypatch.setattr(machine_code, "optimize", fail)
    with interceptor.override(fallback=Fallback.WARN), pytest.warns(UserWarning, match="ValueError: something unexp"):
        assert jit(lambda x: x + 1)(1.0) == 2.0


def test_mistakes_of_the_user_are_reported_like_by_xla():
    lowered = jit(lambda x: x + 1).lower(1.0)
    with interceptor.override(fallback=Fallback.WARN), warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(Exception, match="No such compile option: 'unknown'"):
            lowered.compile({"unknown": 1})


# -- cache and ahead-of-time compilation -------------------------------------------------------------------


def test_persistent_cache(tmp_path):
    """Programs of another process are used if the options are the same."""
    code = """
        import jax, jax.numpy as jnp, numpy as np
        table = np.random.default_rng(0).normal(size=(30, 30))
        def program(x):
            return jax.lax.map(lambda row: jnp.sum(jnp.sin(row) @ table) + jnp.linalg.cholesky(table @ table.T).sum(), x)
        print(np.asarray(jax.jit(program)(table)).sum())
    """
    options = {"JAX_COMPILATION_CACHE_DIR": str(tmp_path), "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0"}
    options |= {"JAX_LOG_COMPILES": "1", "JAX_ENABLE_X64": "1"}
    results = [
        run_python(code, **options, **variables)
        for variables in (
            {"JAX_LLVM": "1"},
            {"JAX_LLVM": "1"},
            {"JAX_LLVM": "1", "JAX_LLVM_FAST_MATH": "1"},
            {"JAX_LLVM": "1", "JAX_LLVM_TILE_SIZE": "128KiB"},
            {"JAX_LLVM": "0"},
        )
    ]
    np.testing.assert_allclose([float(result.stdout) for result in results], float(results[0].stdout), rtol=1e-12)
    was_compiled = ["JAX-LLVM compiled jit_program" in result.stderr for result in results]
    assert was_compiled == [True, False, True, True, False]


def test_serialized_executables():
    from jax.experimental import serialize_executable

    x = np.arange(12.0).reshape(3, 4)
    compiled = jax.jit(lambda x: (x @ x.T, x.sum())).lower(x).compile()
    contents = serialize_executable.serialize(compiled)
    copy = serialize_executable.deserialize_and_load(*contents, execution_devices=jax.devices()[:1])
    for actual, expected in zip(copy(x), compiled(x)):
        np.testing.assert_array_equal(actual, expected)


def test_information_about_executables():
    compiled = jax.jit(lambda x: jnp.sort(x)[::-1]).lower(np.arange(1000.0)).compile()
    assert compiled.memory_analysis().output_size_in_bytes == 8000
    assert "jax_llvm_program" in compiled.as_text()


def _long_program(x):
    return jax.lax.fori_loop(0, 20_000, lambda i, y: jnp.sin(y) + 1, x)


def test_python_does_not_wait_for_long_programs():
    x = jnp.ones(1000)
    compiled = jit(_long_program)
    expected = np.asarray(compiled(x))
    result = compiled(x)
    assert not result.is_ready()
    np.testing.assert_array_equal(result, expected)


def test_short_programs_are_executed_immediately():
    compiled = jit(lambda x: x + 1)
    compiled(jnp.ones(3))
    assert compiled(jnp.ones(3)).is_ready()
