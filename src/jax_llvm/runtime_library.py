"""Binding of the native library that compiled programs depend on; its source code is in ``runtime/``."""

from __future__ import annotations

import ctypes
import functools
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

LIBRARY_NAMES = {"win32": "jax_llvm_runtime.dll", "darwin": "libjax_llvm_runtime.dylib"}

_SIGNATURES = {
    "jax_llvm_execute": (ctypes.c_void_p, ctypes.c_void_p),
    "jax_llvm_instantiate": (ctypes.c_void_p, ctypes.c_void_p),
    "jax_llvm_program_type_id": (ctypes.c_void_p,),
    "jax_llvm_program_type_info": (ctypes.c_void_p,),
    "jax_llvm_reset_after_fork": (None,),
    "jax_llvm_set_active_waiting": (None, ctypes.c_int64, ctypes.c_int64),
    "jax_llvm_set_blas_functions": (None, *[ctypes.c_void_p] * 7),
    "jax_llvm_set_cache_capacity": (None, ctypes.c_int64),
    "jax_llvm_set_huge_pages": (None, ctypes.c_int64),
    "jax_llvm_set_python_functions": (None, ctypes.c_void_p, ctypes.c_void_p),
    "jax_llvm_set_text": (None, ctypes.c_void_p, ctypes.c_char_p),
    "jax_llvm_set_thread_count": (None, ctypes.c_int64),
    "jax_llvm_set_waiting_times": (None, *[ctypes.c_int64] * 4),
    "jax_llvm_symbols": (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)),
    "jax_llvm_take_released_program": (ctypes.c_int64,),
    "jax_llvm_thread_count": (ctypes.c_int64,),
}


class _Symbol(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("address", ctypes.c_void_p)]


def created_once(create: Callable) -> Callable:
    """For native objects that the whole process shares: call the function once, even if several threads need it."""
    lock, cached = threading.Lock(), functools.cache(create)

    @functools.wraps(create)
    def wait_for_result():
        with lock:
            return cached()

    return wait_for_result


def find_library() -> Path:
    name = LIBRARY_NAMES.get(sys.platform, "libjax_llvm_runtime.so")
    # Editable installations consist of two directories.
    candidates = [Path(directory, name) for directory in sys.modules[__package__].__path__]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"{candidates[0]} is missing, please reinstall jax-llvm")


@created_once
def runtime_library() -> ctypes.CDLL:
    library = ctypes.CDLL(str(find_library()))
    for name, (result_type, *argument_types) in _SIGNATURES.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result_type, argument_types
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=library.jax_llvm_reset_after_fork)
    return library


@created_once
def runtime_symbols() -> dict[str, int]:
    """Addresses of the functions that generated code can refer to by name."""
    count = ctypes.c_int64()
    address = runtime_library().jax_llvm_symbols(ctypes.byref(count))
    return {symbol.name.decode(): symbol.address for symbol in (_Symbol * count.value).from_address(address)}
