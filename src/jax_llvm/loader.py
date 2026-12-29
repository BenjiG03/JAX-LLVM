"""Loads the programs that executables of XLA contain into this process.

XLA calls the runtime library when it creates an executable, whether it has just
been compiled or comes from a cache, and the library calls the function in this
module, which links the machine code.
"""

from __future__ import annotations

import base64
import ctypes
import functools
import itertools
import traceback
from collections.abc import Callable
from dataclasses import dataclass

import jax
import llvmlite.binding as llvm
import numpy as np
from jaxlib import xla_client

from .callbacks import bind
from .compiler.machine_code import ENTRY_SYMBOL, linker
from .native_functions import address
from .program import Program, deserialize
from .runtime_library import created_once, runtime_library, runtime_symbols

TARGET = "jax_llvm_program"  # name of the custom call that runs a program
ATTRIBUTE = "program"  # name of its attribute


class _NativeProgram(ctypes.Structure):
    """``Program`` in ``runtime/program.h``"""

    _fields_ = [
        ("entry_point", ctypes.c_void_p),
        ("temporary_bytes", ctypes.c_int64),
        ("device_count", ctypes.c_int64),
        ("shared_bytes", ctypes.c_int64),
        ("number", ctypes.c_int64),
    ]


@dataclass(frozen=True)
class _LoadedProgram:
    """What has to exist as long as the executable of XLA."""

    library: llvm.ResourceTracker
    constants: dict[str, np.ndarray]
    python_calls: list[Callable[[int], None]]


_loaded_programs: dict[int, _LoadedProgram] = {}
_numbers = itertools.count()


def encode(serialized_program: bytes) -> str:
    """The value of the attribute, which has to be a text."""
    return base64.b64encode(serialized_program).decode()


def _link(program: Program, number: int) -> llvm.ResourceTracker:
    builder = llvm.JITLibraryBuilder()
    for object_file in program.object_files:
        builder.add_object_img(object_file)
    builder.export_symbol(ENTRY_SYMBOL)
    # LLVM may call functions of the runtime library that the program does not mention, for example memcpy.
    addresses = runtime_symbols() | {symbol: address(symbol) for symbol in program.imported_symbols}
    for symbol, symbol_address in addresses.items():
        builder.import_symbol(symbol, symbol_address)
    for symbol, array in program.constants.items():
        builder.import_symbol(symbol, array.ctypes.data)
    return builder.link(linker(), f"jax_llvm_{number}")


def _release_unused_programs() -> None:
    while (number := runtime_library().jax_llvm_take_released_program()) >= 0:
        del _loaded_programs[number]


# -- functions that the runtime library calls, see ``runtime/program.cc`` -----------------


def _describe(error: BaseException) -> str:
    """In the format of XLA: where the error comes from, but no source code."""
    frames = traceback.extract_tb(error.__traceback__)
    places = [f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}\n' for frame in frames]
    reason = "".join(traceback.format_exception_only(error)).rstrip()
    return "".join(["Traceback (most recent call last):\n", *places, reason])


def _reports_failures(function: Callable) -> Callable[..., None]:
    """Exceptions must not propagate through native code; the first argument is where it expects their text."""

    @functools.wraps(function)
    def call(failure: int, *arguments) -> None:
        try:
            function(*arguments)
        except BaseException as error:
            runtime_library().jax_llvm_set_text(failure, _describe(error).replace("\0", "").encode())

    return call


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(_NativeProgram))
@_reports_failures
def _load(code_address: int, code_bytes: int, native_program) -> None:
    _release_unused_programs()
    program = deserialize(base64.b64decode(ctypes.string_at(code_address, code_bytes)))
    number = next(_numbers)
    library = _link(program, number)
    _loaded_programs[number] = _LoadedProgram(library, program.constants, bind(program.python_calls))
    native_program[0] = _NativeProgram(library[ENTRY_SYMBOL], number=number, **dict(program.layout))


@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
@_reports_failures
def _call_python(program_number: int, call_number: int, table: int) -> None:
    _loaded_programs[program_number].python_calls[call_number](table)


# -- registration --------------------------------------------------------------------------


@created_once
def register_with_xla() -> None:
    """Make XLA call the runtime library for programs of JAX-LLVM."""
    # Like ``make_cpu_client``, which would only report later that XLA rejects one of our functions.
    xla_client.register_custom_type_handler("cpu", xla_client._xla.register_custom_type)
    xla_client.register_custom_call_handler("cpu", xla_client._xla.register_custom_call_target)
    library = runtime_library()
    library.jax_llvm_set_python_functions(*(ctypes.cast(f, ctypes.c_void_p) for f in (_load, _call_python)))
    type_id, type_info = library.jax_llvm_program_type_id(), library.jax_llvm_program_type_info()
    jax.ffi.register_ffi_type(TARGET, {"type_id": _capsule(type_id), "type_info": _capsule(type_info)}, platform="cpu")
    stages = {
        "instantiate": jax.ffi.pycapsule(library.jax_llvm_instantiate),
        "execute": jax.ffi.pycapsule(library.jax_llvm_execute),
    }
    jax.ffi.register_ffi_target(TARGET, stages, platform="cpu")


def _capsule(pointer: int):
    create = ctypes.pythonapi.PyCapsule_New
    create.restype, create.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return create(pointer, None, None)
