"""Finds the native functions that generated code refers to by name.

A program may be loaded by another process than the one that has compiled it.
Therefore it contains names instead of addresses, which begin as follows:

- ``blas_`` and ``lapack_``: routines of the library that SciPy uses
- ``scipy_``: special functions of SciPy
- ``handler_``: functions that have been registered with XLA, for example by ``jax.ffi``
- ``_ZGV``: mathematical functions for SIMD registers, either from glibc or from the SLEEF library
- others belong to our runtime library, or to the C library
"""

from __future__ import annotations

import ctypes
import functools
import platform
import sys
from contextlib import suppress
from importlib import import_module
from pathlib import Path

from .processor import processor_features, vector_register_bytes
from .runtime_library import created_once, runtime_library, runtime_symbols

HANDLER_PREFIX = "handler_"
OPENBLAS_WITH_OPENMP = 2  # a result of openblas_get_parallel
_VECTOR_FUNCTION_PREFIX = "_ZGV"
# Functions that return 0 for -0 if they come from glibc's library for the SIMD registers of ARM processors; for atanf
# and log1pf, this depends on the version
FUNCTIONS_WITHOUT_NEGATIVE_ZERO = {"atanf", "expm1", "expm1f", "log1p", "log1pf", "sin", "sinf", "tanf"}

_get_name = ctypes.pythonapi.PyCapsule_GetName
_get_name.restype, _get_name.argtypes = ctypes.c_char_p, [ctypes.py_object]
_get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
_get_pointer.restype, _get_pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]


def _capsule_content(capsule) -> int:
    return _get_pointer(capsule, _get_name(capsule))


@functools.cache
def address(symbol: str) -> int:
    """The address of a function in this process."""
    for prefix, find in _FINDERS.items():
        if symbol.startswith(prefix):
            return find(symbol.removeprefix(prefix))
    if symbol.startswith(_VECTOR_FUNCTION_PREFIX):
        if function_address := _vector_function_address(symbol):
            return function_address
        # The program has been compiled on another computer.
        raise NotImplementedError(f"there is no function {symbol} on this computer")
    return runtime_symbols()[symbol]


def _function_address(library: ctypes.CDLL | None, name: str) -> int:
    """Zero if the library does not have such a function."""
    function = getattr(library, name, None)
    return ctypes.cast(function, ctypes.c_void_p).value or 0 if function else 0


# -- SciPy -----------------------------------------------------------------------------


def _cython_function(module: str, name: str) -> int:
    """Address of a function exported by one of SciPy's Cython modules."""
    return _capsule_content(import_module(module).__pyx_capi__[name])


def _blas_function(name: str) -> int:
    _control_blas_threads()
    return _cython_function("scipy.linalg.cython_blas", name)


def _lapack_function(name: str) -> int:
    _control_blas_threads()
    return _cython_function("scipy.linalg.cython_lapack", name)


def _special_function(name: str) -> int:
    # Cython numbers the versions of a function for several types: complex numbers come first, then real ones.
    return _cython_function("scipy.special.cython_special", f"__pyx_fuse_1{name}")


def _blas_library() -> ctypes.CDLL | None:
    """The library that SciPy calls, or something that gives access to its symbols."""
    module_path = import_module("scipy.linalg.cython_blas").__file__
    if sys.platform != "win32":
        return ctypes.CDLL(module_path)  # symbols are also looked up in the libraries that a module depends on
    included_in_wheel = Path(import_module("scipy").__file__).parent.with_name("scipy.libs").glob("*openblas*.dll")
    for name in (*map(str, included_in_wheel), "openblas.dll", "mkl_rt.3.dll", "mkl_rt.2.dll"):
        with suppress(OSError):
            return ctypes.CDLL(name)
    return None  # another library, which uses its own threads


@created_once
def _control_blas_threads() -> None:
    """Tell the thread pool how to control the threads of SciPy's BLAS library."""
    library = _blas_library()

    def find(name: str) -> int:
        variants = [name, *(f"{prefix}{name}{suffix}" for prefix in ("", "scipy_") for suffix in ("", "64_"))]
        return next(filter(None, (_function_address(library, variant) for variant in variants)), 0)

    get_kind = find("openblas_get_parallel")
    if get_kind and ctypes.CFUNCTYPE(ctypes.c_int)(get_kind)() != OPENBLAS_WITH_OPENMP:
        limits_of_threads = (0, 0, 0)
        limit_of_process = (find("openblas_get_num_threads"), find("openblas_set_num_threads"), 0, 0)
    elif exchange_limit := find("MKL_Set_Num_Threads_Local"):
        limits_of_threads = (find("MKL_Get_Max_Threads"), 0, exchange_limit)
        limit_of_process = (0, 0, 0, 0)
    else:
        limits_of_threads = (find("omp_get_max_threads"), find("omp_set_num_threads"), 0)
        limit_of_process = (0, 0, find("blas_is_num_threads_set_explicitly"), find("blas_cpu_number"))
    runtime_library().jax_llvm_set_blas_functions(*limits_of_threads, *limit_of_process)


# -- functions registered with XLA -----------------------------------------------------------


def _foreign_handler(target: str) -> int:
    from jax._src.lib import xla_client

    handler = xla_client.custom_call_targets("cpu").get(target)
    if handler is None:
        raise NotImplementedError(f"custom call target {target!r} is unknown")
    # Handlers with a state cannot be recognized here; XLA reports an error when they ask for it.
    return _capsule_content(handler["execute"] if isinstance(handler, dict) else handler)


# -- SIMD functions -----------------------------------------------------------------------


@functools.cache
def _vector_math_library() -> ctypes.CDLL | None:
    """The part of glibc with functions for SIMD registers.  Old versions only have the most common ones."""
    try:
        return ctypes.CDLL("libmvec.so.1")
    except OSError:  # another C library
        return None


def _vector_function_address(symbol: str) -> int:
    """Zero if there is no such function; those of glibc are faster than the ones in our runtime library."""
    return _function_address(_vector_math_library(), symbol) or runtime_symbols().get(symbol, 0)


def _instruction_set() -> str:
    """The letter that stands for it in the names of functions for SIMD registers."""
    if platform.machine().lower() in ("aarch64", "arm64"):
        return "n"
    has_integer_instructions = {"avx2", "fma"}.issubset(processor_features())
    return {16: "b", 32: "d" if has_integer_instructions else "c", 64: "e"}[vector_register_bytes()]


@functools.cache
def vector_math_function(name: str, llvm_type: str, argument_count: int) -> tuple[str, int] | None:
    """The SIMD version of a function of the C math library, and how many numbers it computes at once."""
    lanes = vector_register_bytes() // {"double": 8, "float": 4}[llvm_type]
    symbol = f"{_VECTOR_FUNCTION_PREFIX}{_instruction_set()}N{lanes}{'v' * argument_count}_{name}"
    return (symbol, lanes) if _vector_function_address(symbol) else None


def loses_sign_of_zero(name: str, symbol: str) -> bool:
    """Whether the SIMD version of a function returns 0 for -0.  SLEEF's functions keep the sign."""
    is_affected = _instruction_set() == "n" and name in FUNCTIONS_WITHOUT_NEGATIVE_ZERO
    return is_affected and _function_address(_vector_math_library(), symbol) != 0


_FINDERS = {
    "blas_": _blas_function,
    "lapack_": _lapack_function,
    "scipy_": _special_function,
    HANDLER_PREFIX: _foreign_handler,
}
