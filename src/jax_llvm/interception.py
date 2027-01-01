"""Compiles the programs of JAX with JAX-LLVM instead of XLA.

JAX hands every program over to one function that calls XLA.  This function is
replaced by one that calls our compiler first and gives XLA the result.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import logging
import warnings
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import Any

import jax
from jax._src import cache_key, compilation_cache, compiler
from jaxlib.mlir import ir

from .callbacks import provide_functions
from .compile_processes import CompileProcesses, compile_and_serialize
from .compiler import mlir_reader as reader
from .compiler.device_programs import extract_programs
from .constants import constant, size_constant, use_values
from .loader import register_with_xla
from .processor import core_count, memory_size, processor_features
from .program import package_version
from .runtime_library import created_once, runtime_library
from .settings import Fallback, Settings, read_settings
from .shell import EmbeddedProgram, build_shell, build_shell_for_devices

logger = logging.getLogger("jax_llvm")
# How much memory is kept for the temporary arrays of the next programs.  More would be noticeable in comparison with
# XLA, which does not keep any.
LARGEST_CACHE = size_constant(
    "runtime.largest_cache",
    256 << 20,
    (1 << 20, 64 << 30),
    "of memory that is kept for the next programs",
    also_affects="the memory that programs need",
)
CACHE_MEMORY_SHARE = constant(
    "runtime.cache_memory_share",
    1 / 32,
    (0, 1),
    "of the main memory that is kept at most",
    maximum=1,
    also_affects="the memory that programs need",
)
HUGE_PAGES_BYTES = size_constant(
    "runtime.huge_pages_bytes",
    4 << 20,
    (64 << 10, 4 << 30),
    "of an array from which on it should consist of huge pages",
)
# How threads wait for each other, see ``runtime/waiting.h`` and ``runtime/thread_pool.cc``
WAKING_TIME = constant(
    "runtime.waking_time",
    50.0,
    (1, 5000),
    "microseconds until sleeping threads begin to work",
    also_affects="programs that are called after a pause",
)
SURPLUS_WAITING_TIME = constant(
    "runtime.surplus_waiting_time",
    50.0,
    (1, 100_000),
    "microseconds until idle threads sleep that share a core",
    also_affects="other programs on the computer",
)
TEAM_WAITING_TIME = constant(
    "runtime.team_waiting_time", 50.0, (1, 5000), "microseconds that a team waits for its usual threads"
)
YIELDING_TIME = constant(
    "runtime.yielding_time",
    50.0,
    (1, 5000),
    "microseconds after which waiting threads leave the processor to others",
    also_affects="other programs on the computer",
)


class UnsupportedProgram(Exception):
    """A program that is left to XLA; the message tells why."""


def configure_runtime(settings: Settings) -> None:
    """Choose what does not depend on the programs that are executed."""
    library = runtime_library()
    library.jax_llvm_set_thread_count(settings.num_threads)
    library.jax_llvm_set_active_waiting(round(1000 * settings.active_waiting_time), core_count())
    with use_values(settings.constants):
        waiting_times = (WAKING_TIME, SURPLUS_WAITING_TIME, TEAM_WAITING_TIME, YIELDING_TIME)
        library.jax_llvm_set_waiting_times(*(round(1000 * time.value) for time in waiting_times))
        library.jax_llvm_set_cache_capacity(min(LARGEST_CACHE.value, int(CACHE_MEMORY_SHARE.value * memory_size())))
        library.jax_llvm_set_huge_pages(HUGE_PAGES_BYTES.value)


class Interceptor:
    """Stands between JAX and XLA."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._settings_of_thread: ContextVar[Settings | None] = ContextVar("settings_of_thread", default=None)
        self._compile_with_xla = _checked(
            compiler.backend_compile_and_load, "backend module executable_devices options host_callbacks"
        )
        self._read_cache = _checked(
            compilation_cache.get_executable_and_time, "cache_key compile_options backend executable_devices"
        )
        _checked(cache_key.custom_hook, "")
        self._processes: CompileProcesses | None = None
        self._dump_numbers = itertools.count()
        self._reported: set[str] = set()  # reasons that the user has been warned about

    def install(self) -> None:
        """Take the place of XLA; this must happen only once."""
        register_with_xla()
        configure_runtime(self.settings)
        compiler.backend_compile_and_load = self.compile_and_load
        cache_key.custom_hook = self.cache_key
        compilation_cache.get_executable_and_time = self.read_cache
        if self.settings.compile_processes:
            self._processes = CompileProcesses(self.settings.compile_processes)

    @property
    def settings(self) -> Settings:
        return self._settings_of_thread.get() or self._settings

    @settings.setter
    def settings(self, settings: Settings) -> None:
        self._settings = settings

    @contextlib.contextmanager
    def use_in_thread(self, settings: Settings) -> Iterator[None]:
        """Use other settings for programs that this thread compiles, while other threads may use different ones."""
        token = self._settings_of_thread.set(settings)
        try:
            yield
        finally:
            self._settings_of_thread.reset(token)

    @contextlib.contextmanager
    def override(self, **changes: Any) -> Iterator[None]:
        """Use other settings for programs that are compiled within a ``with`` statement."""
        previous, self.settings = self.settings, self.settings.model_copy(update=changes)
        try:
            yield
        finally:
            self.settings = previous

    def cache_key(self) -> str:
        """Everything that programs in JAX's persistent cache depend on in addition to what XLA depends on."""
        if not self.settings.enabled:
            return ""
        irrelevant = {"enabled", "active_waiting_time", "fallback", "dump_to", "profile", "compile_processes"}
        options = self.settings.model_dump(exclude=irrelevant)
        constants = [item for item in sorted(self.settings.constants.items()) if not item[0].startswith("runtime.")]
        return repr((package_version(), options, constants, processor_features()))

    def read_cache(self, cache_key, compile_options, backend, executable_devices, host_callbacks=()) -> Any:
        """Replaces ``jax._src.compilation_cache.get_executable_and_time``."""
        arguments = [cache_key, compile_options, backend, executable_devices]
        if host_callbacks:  # unknown to JAX 0.10
            arguments.append(host_callbacks)
        with provide_functions(host_callbacks):
            return self._read_cache(*arguments)

    def compile_and_load(self, backend, module: ir.Module, executable_devices, options, host_callbacks) -> Any:
        """Replaces ``jax._src.compiler.backend_compile_and_load``."""
        compile_with_xla = functools.partial(self._compile_with_xla, backend)
        remaining = executable_devices, options, host_callbacks
        if not self.settings.enabled or backend.platform != "cpu":
            return compile_with_xla(module, *remaining)
        cause: Exception
        try:
            shell = self._shell(module, _device_count(executable_devices, options))
            with provide_functions(host_callbacks):
                return compile_with_xla(shell, *remaining)
        except (UnsupportedProgram, NotImplementedError) as error:
            reason, cause = str(error), error
        except Exception as error:
            if self.settings.fallback is Fallback.ERROR:
                raise
            reason, cause = f"internal error, please report it: {type(error).__name__}: {error}", error
        message = f"JAX-LLVM leaves {_name(module)} to XLA: {reason}"
        if self.settings.fallback is Fallback.ERROR:
            raise UnsupportedProgram(message) from cause
        executable = compile_with_xla(module, *remaining)  # reports the same error if the user has made a mistake
        logger.info(message, exc_info=cause)
        if self.settings.fallback is Fallback.WARN and reason not in self._reported:
            self._reported.add(reason)
            warnings.warn(message, stacklevel=2)
        return executable

    def _shell(self, module: ir.Module, device_count: int) -> ir.Module:
        """What XLA gets instead of the module."""
        if device_count == 1:
            return build_shell(module, self._compile(module, device_count))
        programs = [self._compile(program, device_count) for program in extract_programs(module, device_count)]
        if not programs:
            raise UnsupportedProgram("only shard_map and pmap can use several devices")
        return build_shell_for_devices(module, programs, device_count)

    def _compile(self, module: ir.Module, device_count: int) -> EmbeddedProgram:
        settings, result = self.settings, None
        if self._processes is not None and settings.dump_to is None:
            result = self._processes.compile(module, settings, device_count)
        if result is None:
            dump_name = None if settings.dump_to is None else f"{next(self._dump_numbers):04}_{_name(module)}"
            result = compile_and_serialize(module, settings, device_count, dump_name)
        logger.log(
            logging.WARNING if jax.config.jax_log_compiles else logging.DEBUG,  # like JAX
            "JAX-LLVM compiled %s in %.1f ms (%d bytes); loops: %s",
            _name(module), result.duration, len(result.serialized), "; ".join(result.loops) or "none",
        )  # fmt: skip
        return EmbeddedProgram(result.serialized, result.is_long)


@created_once
def install() -> Interceptor | None:
    """Install the interceptor that belongs to the settings of this process.

    JAX only logs errors of plugins and continues without them, whereas
    invalid settings have to stop the user's program like those of JAX.
    """
    try:
        settings = read_settings()
    except ValueError as error:
        _stop_programs(error)
        return None
    if not settings.enabled:
        return None
    try:
        interceptor = Interceptor(settings)
        interceptor.install()
    except Exception as error:
        message = f"JAX-LLVM {package_version()} does not work with JAX {jax.__version__} in this environment: {error}"
        if settings.fallback is Fallback.ERROR:
            _stop_programs(RuntimeError(message))
        logger.info(message, exc_info=error)
        if settings.fallback is Fallback.WARN:
            warnings.warn(f"{message}. Therefore XLA compiles all programs.", stacklevel=2)
        return None
    return interceptor


def _stop_programs(error: Exception) -> None:
    """Raise an exception as soon as JAX has to compile something."""

    def stop(*arguments, **options) -> None:
        raise error

    compiler.backend_compile_and_load = stop


def _checked(function: Callable, parameters: str) -> Callable:
    """An internal function of JAX that is going to be replaced, provided that it still has the expected parameters."""
    expected, actual = parameters.split(), list(inspect.signature(function).parameters)
    if actual[: len(expected)] != expected or not set(actual[len(expected) :]) <= {"host_callbacks"}:
        raise RuntimeError(f"unexpected parameters of {function.__name__}: {', '.join(actual)}")
    return function


def _name(module: ir.Module) -> str:
    return reader.string_attribute(module.operation, "sym_name")


def _device_count(devices, options) -> int:
    """How many devices execute a program together."""
    if options.num_replicas > 1:
        raise UnsupportedProgram("programs with several replicas are not supported")
    if any(device.process_index != jax.process_index() for device in devices):
        raise UnsupportedProgram("programs for several processes are not supported")
    return options.num_partitions
