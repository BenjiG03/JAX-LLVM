"""Compiles programs in other processes, so that several can be compiled at the same time while Python continues.

Most of our compiler is written in Python, of which a process executes only one thread at a time.  Threads that compile
programs therefore wait for each other, and for whatever else the user's program does, for example tracing the next one.

The processes are not made by ``multiprocessing``, which would execute the user's script again on Windows and macOS.
They only know StableHLO and the settings.  Whatever they cannot do is left to the process of the user, where the same
error appears as without them.
"""

from __future__ import annotations

import atexit
import io
import logging
import os
import pickle
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import IO, Any, NamedTuple

import jax
from jax._src.interpreters import mlir
from jaxlib.mlir import ir

from .compiler import compile_program
from .program import serialize
from .settings import PREFIX, Settings

logger = logging.getLogger("jax_llvm")
OPTION = f"{PREFIX}COMPILE_PROCESSES"
SMALLEST_PROGRAM = 20_000  # bytes of StableHLO; smaller programs are compiled before the others could slow them down
_LENGTH = struct.Struct("<Q")  # precedes every message


class CompilationResult(NamedTuple):
    serialized: bytes  # see ``program.serialize``
    is_long: bool  # see ``CompiledProgram``
    loops: tuple[str, ...]
    duration: float  # milliseconds


def compile_and_serialize(
    module, settings: Settings, device_count: int, dump_name: str | None = None
) -> CompilationResult:
    """Compile a module in this process; ``dump_name`` is the name of files that show intermediate results."""
    start = time.perf_counter()
    compiled = compile_program(module, settings, device_count)
    serialized = serialize(compiled.program)
    if settings.dump_to is not None and dump_name is not None:
        compiled.dump(settings.dump_to, dump_name)
    return CompilationResult(serialized, compiled.is_long, compiled.loops, 1000 * (time.perf_counter() - start))


def _send(stream: IO[bytes], message: Any) -> None:
    content = pickle.dumps(message, pickle.HIGHEST_PROTOCOL)
    stream.write(_LENGTH.pack(len(content)))
    stream.write(content)
    stream.flush()


def _receive(stream: IO[bytes]) -> Any:
    """Raises ``EOFError`` if the other process has ended."""
    header = stream.read(_LENGTH.size)
    content = stream.read(_LENGTH.unpack(header)[0]) if len(header) == _LENGTH.size else b""
    if not content:
        raise EOFError("the process has ended")
    return pickle.loads(content)


class CompileProcesses:
    """Processes that wait for programs.  They end together with this one, even if it is killed."""

    def __init__(self, count: int):
        """Start them, without waiting until they are ready."""
        self._owner = os.getpid()
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen] = set()
        self._idle: queue.SimpleQueue[subprocess.Popen | None] = queue.SimpleQueue()  # None: there are no processes
        atexit.register(self.stop)
        try:
            for _ in range(count):
                self._start()
        except OSError as error:  # for example because Python is part of another program
            logger.warning("JAX-LLVM cannot start processes that compile programs: %s", error)
        if not self._processes:
            self._idle.put(None)

    def _start(self) -> None:
        # The same modules have to be found as in this process.  Without the option, the processes start no others.
        code = f"import sys; sys.path[:] = {sys.path!r}; from {__name__} import serve; serve()"
        environment = {name: value for name, value in os.environ.items() if name != OPTION}
        environment |= {"JAX_PLATFORMS": "cpu", "OPENBLAS_NUM_THREADS": "1"}  # OpenBLAS reserves memory for each thread
        process = subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with self._lock:
            self._processes.add(process)
        self._idle.put(process)

    def compile(self, module, settings: Settings, device_count: int) -> CompilationResult | None:
        """Compile a module that is not modified; the result is None if this process has to do it."""
        if os.getpid() != self._owner:  # after a fork, the processes still belong to the original one
            return None
        bytecode = io.BytesIO()
        module.operation.write_bytecode(bytecode)
        if bytecode.tell() < SMALLEST_PROGRAM:
            return None
        process = self._idle.get()
        if process is None:
            self._idle.put(None)  # for other threads
            return None
        assert process.stdin and process.stdout
        try:
            _send(process.stdin, (bytecode.getvalue(), settings, device_count))
            result = _receive(process.stdout)
        except Exception as error:  # usually EOFError or OSError, because it has ended
            self._remove(process)
            logger.warning("A process that compiles programs for JAX-LLVM has failed: %s", error)
            return None
        except BaseException:  # such as KeyboardInterrupt: the result will still arrive
            self._start()
            self._remove(process)
            raise
        self._idle.put(process)
        if isinstance(result, str):
            logger.debug("JAX-LLVM compiles a program in the process of the user: %s", result)
            return None
        return result

    def _remove(self, process: subprocess.Popen) -> None:
        with self._lock:
            self._processes.discard(process)
            is_last = not self._processes
        _stop(process)
        if is_last:
            self._idle.put(None)

    def stop(self) -> None:
        if os.getpid() != self._owner:
            return
        with self._lock:
            processes, self._processes = self._processes, set()
        for process in processes:
            _stop(process)


def _stop(process: subprocess.Popen) -> None:
    process.kill()
    process.wait()
    for stream in filter(None, (process.stdin, process.stdout)):
        try:
            stream.close()
        except OSError:  # a request that has not been sent completely
            pass


def serve() -> None:
    """What the other processes do: compile programs until the process that has started them ends."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C concerns the user's program
    requests, results = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # whatever libraries print must not get between the results
    jax.devices("cpu")  # registers the functions that programs may call, for example those of LAPACK
    while True:
        try:
            bytecode, settings, device_count = _receive(requests)
        except EOFError:
            return
        result: CompilationResult | str
        try:
            with mlir.make_ir_context():
                result = compile_and_serialize(ir.Module.parse(bytecode), settings, device_count)
        except Exception as error:  # The process of the user tries it again and reports the error.
            result = f"{type(error).__name__}: {error}"
        _send(results, result)
