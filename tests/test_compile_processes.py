"""Programs that other processes compile."""

import logging
import os
import pickle
import signal
import subprocess
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import psutil
import pytest
from comparison import interceptor, jit
from processes import run_python

from jax_llvm import compile_processes
from jax_llvm.compile_processes import CompileProcesses

RANDOM = np.random.default_rng(0)


@pytest.fixture(scope="module")
def shared_processes():
    processes = CompileProcesses(2)
    yield processes
    processes.stop()


@pytest.fixture
def processes(shared_processes, monkeypatch):
    """All programs are compiled by other processes."""
    monkeypatch.setattr(compile_processes, "SMALLEST_PROGRAM", 0)
    monkeypatch.setattr(interceptor, "_processes", shared_processes)
    return shared_processes


@pytest.fixture
def compiled_here(monkeypatch):
    """The programs that this process compiles."""
    names = []
    original = compile_processes.compile_and_serialize

    def compile_and_remember(module, *arguments):
        names.append(str(module.operation.attributes["sym_name"]).strip('"'))
        return original(module, *arguments)

    monkeypatch.setattr("jax_llvm.interception.compile_and_serialize", compile_and_remember)
    return names


def solve_and_sum(a, b):
    """Parallel loops, a loop with a condition, functions of LAPACK and a large constant."""
    x = jnp.linalg.solve(a, b) + jnp.asarray(np.arange(4000.0).reshape(1000, 4)).sum()
    return jax.lax.while_loop(lambda s: s[1] < 5, lambda s: (jnp.sin(s[0]) @ b.T @ b, s[1] + 1), (x, 0))[0]


def test_programs_are_the_same(processes, compiled_here):
    a, b = RANDOM.random((50, 40, 40)) + 40 * np.eye(40), RANDOM.random((40, 30))
    results = jax.vmap(solve_and_sum, (0, None))
    compiled = jit(results).lower(a, b)
    interceptor._processes = None
    expected = jit(results)(a, b)
    here = list(compiled_here)
    interceptor._processes = processes
    np.testing.assert_array_equal(compiled.compile()(a, b), expected)
    assert here and compiled_here == here


def test_settings_apply(processes, compiled_here, caplog):
    """A thread may compile with other settings than the environment prescribes."""
    x = RANDOM.random((1000, 1000))

    def loops(thread_count):
        caplog.clear()
        with interceptor.override(num_threads=thread_count), caplog.at_level(logging.DEBUG, "jax_llvm"):
            jit(lambda x: jax.lax.map(lambda row: jnp.sin(row).sum(), x))(x)
        return next(record.getMessage() for record in caplog.records if "loops:" in record.getMessage())

    assert "parallel" not in loops(1) and "parallel" in loops(4)
    assert not compiled_here


def test_callbacks_are_called_in_this_process(processes, compiled_here):
    def double(x):
        assert os.getpid() == this_process
        return 2 * x

    this_process = os.getpid()
    x = np.arange(5.0)
    result = jit(lambda x: jax.pure_callback(double, jax.ShapeDtypeStruct(x.shape, x.dtype), x) + 1)(x)
    np.testing.assert_array_equal(result, 2 * x + 1)
    assert not compiled_here


def test_several_programs_at_the_same_time(processes, compiled_here):
    x, results = np.arange(8.0), {}

    def run(number):
        results[number] = jit(lambda x: jnp.cos(number * x))(x)

    threads = [threading.Thread(target=run, args=[number]) for number in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for number in range(6):
        np.testing.assert_allclose(results[number], np.cos(number * x), rtol=1e-14)
    assert not compiled_here


def test_small_programs_and_files_for_bug_reports_are_made_in_this_process(
    shared_processes, compiled_here, monkeypatch, tmp_path
):
    monkeypatch.setattr(interceptor, "_processes", shared_processes)
    jit(lambda x: x + 1)(np.arange(3.0))
    assert len(compiled_here) == 1
    monkeypatch.setattr(compile_processes, "SMALLEST_PROGRAM", 0)
    with interceptor.override(dump_to=tmp_path):
        jit(lambda x: x + 2)(np.arange(3.0))
    assert len(compiled_here) == 2 and list(tmp_path.glob("*.optimized.ll"))


def test_unsupported_programs_cause_the_same_error(processes, compiled_here, monkeypatch):
    """Here only this process does not support an operation, but it is the one that reports errors."""
    from jax_llvm.interception import UnsupportedProgram

    monkeypatch.setattr(processes, "compile", lambda *arguments: None)

    def refuse(*arguments):
        raise NotImplementedError("for some reason")

    monkeypatch.setattr("jax_llvm.interception.compile_and_serialize", refuse)
    with pytest.raises(UnsupportedProgram, match="for some reason"):
        jit(lambda x: x + 3)(np.arange(3.0))


def test_what_a_process_cannot_compile_is_not_an_error(processes, caplog):
    class NoModule:
        class operation:
            @staticmethod
            def write_bytecode(file):
                file.write(b"no StableHLO")

    with caplog.at_level(logging.DEBUG, "jax_llvm"):
        assert processes.compile(NoModule, interceptor.settings, 1) is None
    assert "compiles a program in the process of the user" in caplog.text
    np.testing.assert_array_equal(jit(lambda x: x + 4)(np.arange(3.0)), np.arange(4.0, 7.0))


def test_processes_that_fail_are_replaced_by_this_one(monkeypatch, compiled_here, caplog):
    processes = CompileProcesses(2)
    monkeypatch.setattr(compile_processes, "SMALLEST_PROGRAM", 0)
    monkeypatch.setattr(interceptor, "_processes", processes)
    for process in list(processes._processes):
        process.kill()
        process.wait()
    for number in range(4):
        np.testing.assert_array_equal(jit(lambda x: x * number)(np.arange(3.0)), number * np.arange(3.0))
    assert len(compiled_here) == 4
    assert sum("has failed" in record.getMessage() for record in caplog.records) == 2


def test_incomprehensible_results(monkeypatch, compiled_here, caplog):
    processes = CompileProcesses(1)
    monkeypatch.setattr(compile_processes, "SMALLEST_PROGRAM", 0)
    monkeypatch.setattr(interceptor, "_processes", processes)
    monkeypatch.setattr(compile_processes, "_receive", lambda stream: pickle.loads(b"no result"))
    np.testing.assert_array_equal(jit(lambda x: x + 8)(np.arange(3.0)), np.arange(8.0, 11.0))
    assert len(compiled_here) == 1 and not processes._processes and "has failed" in caplog.text


def test_missing_interpreter(monkeypatch, compiled_here, caplog):
    monkeypatch.setattr("sys.executable", "does_not_exist")
    monkeypatch.setattr(compile_processes, "SMALLEST_PROGRAM", 0)
    monkeypatch.setattr(interceptor, "_processes", CompileProcesses(2))
    np.testing.assert_array_equal(jit(lambda x: x + 5)(np.arange(3.0)), np.arange(5.0, 8.0))
    assert len(compiled_here) == 1 and "cannot start processes" in caplog.text


def test_interrupted_programs_do_not_confuse_the_next_ones(monkeypatch):
    """The result of an interrupted program must not be taken for that of the next."""
    processes = CompileProcesses(1)
    monkeypatch.setattr(compile_processes, "SMALLEST_PROGRAM", 0)
    monkeypatch.setattr(interceptor, "_processes", processes)
    receive = compile_processes._receive

    def interrupt(stream):
        monkeypatch.setattr(compile_processes, "_receive", receive)
        raise KeyboardInterrupt

    monkeypatch.setattr(compile_processes, "_receive", interrupt)
    first = set(processes._processes)
    with pytest.raises(KeyboardInterrupt):
        jit(lambda x: x + 6)(np.arange(3.0))
    np.testing.assert_array_equal(jit(lambda x: x + 7)(np.arange(3.0)), np.arange(7.0, 10.0))
    assert len(processes._processes) == 1 and processes._processes.isdisjoint(first)
    processes.stop()


SCRIPT = """
import jax, jax.numpy as jnp
import jax_llvm.compile_processes as c
c.SMALLEST_PROGRAM = 0
print("executed")  # only once, although there is no check of __name__
print(jax.jit(lambda x: jnp.sum(jnp.sin(x)))(jnp.arange(5.0)))
from jax_llvm.interception import install
print(*[process.pid for process in install()._processes._processes], flush=True)
"""


def _wait_until_ended(process_ids):
    deadline = time.monotonic() + 30
    while any(psutil.pid_exists(number) for number in process_ids):
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_option_and_regular_end(tmp_path):
    path = tmp_path / "script.py"
    path.write_text(SCRIPT)
    code = f"import runpy; runpy.run_path({str(path)!r}, run_name='__main__')"
    output = run_python(code, JAX_LLVM="1", JAX_LLVM_FALLBACK="error", JAX_LLVM_COMPILE_PROCESSES="2").stdout.split()
    assert output[0] == "executed" and float(output[1]) == pytest.approx(1.1350, abs=1e-3)
    assert output.count("executed") == 1 and len(output) == 4
    _wait_until_ended(map(int, output[2:]))


def test_processes_end_if_the_program_is_killed():
    environment = os.environ | {"JAX_LLVM": "1", "JAX_LLVM_COMPILE_PROCESSES": "2"}
    command = [sys.executable, "-c", SCRIPT + "import time; time.sleep(100)"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=environment) as program:
        lines = [program.stdout.readline() for _ in range(3)]
        process_ids = list(map(int, lines[2].split()))
        assert len(process_ids) == 2 and all(map(psutil.pid_exists, process_ids))
        os.kill(program.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    _wait_until_ended(process_ids)
