"""Compiled programs, and how they are stored within the executables of XLA."""

from __future__ import annotations

import functools
import struct
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from .element_types import from_mlir_name
from .processor import processor_features

ALIGNMENT = 64
_PREFIX = struct.Struct("<8sQ")  # identifies the format, and the size of the header
_IDENTIFIER = b"JAX-LLVM"


@functools.cache
def package_version() -> str:
    return version("jax-llvm")


class ArrayType(BaseModel):
    model_config = ConfigDict(frozen=True)

    shape: tuple[NonNegativeInt, ...]
    element_type: str  # the name that MLIR uses

    @property
    def dtype(self) -> np.dtype:
        return from_mlir_name(self.element_type).dtype


class PythonCall(BaseModel):
    """A place where a program calls one of the functions that JAX provides, see ``callbacks``."""

    model_config = ConfigDict(frozen=True)

    function: NonNegativeInt
    arguments: tuple[ArrayType | None, ...]  # None stands for tokens
    results: tuple[ArrayType | None, ...]


class MemoryLayout(BaseModel):
    """What the runtime library has to provide for an execution."""

    model_config = ConfigDict(frozen=True)

    temporary_bytes: NonNegativeInt  # memory for temporary arrays
    device_count: PositiveInt = 1  # how many devices execute the program at the same time
    shared_bytes: NonNegativeInt = 0  # memory that these devices use to communicate


@dataclass(frozen=True)
class Program:
    """Machine code and what it needs to run."""

    object_files: tuple[bytes, ...]  # one of them defines the function ``ENTRY_SYMBOL``
    layout: MemoryLayout
    imported_symbols: tuple[str, ...]  # see ``native_functions``
    constants: dict[str, np.ndarray]  # large arrays that the code refers to by name
    python_calls: tuple[PythonCall, ...] = ()


class _Section(BaseModel):
    offset: NonNegativeInt  # relative to the end of the header
    byte_size: NonNegativeInt


class _Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: str
    processor_features: tuple[str, ...]
    layout: MemoryLayout
    imported_symbols: tuple[str, ...]
    object_files: tuple[_Section, ...]
    constants: dict[str, _Section]
    python_calls: tuple[PythonCall, ...]


def serialize(program: Program) -> bytes:
    contents: list[bytes] = []
    end = 0

    def append(content: bytes) -> _Section:
        nonlocal end
        section = _Section(offset=end, byte_size=len(content))
        padding = -len(content) % ALIGNMENT
        contents.extend([content, bytes(padding)])
        end += len(content) + padding
        return section

    header = _Header(
        version=package_version(),
        processor_features=processor_features(),
        layout=program.layout,
        imported_symbols=program.imported_symbols,
        object_files=tuple(map(append, program.object_files)),
        constants={symbol: append(array.tobytes()) for symbol, array in program.constants.items()},
        python_calls=program.python_calls,
    )
    text = header.model_dump_json().encode()
    return b"".join([_PREFIX.pack(_IDENTIFIER, len(text)), text, *contents])


def deserialize(data: bytes) -> Program:
    """Raises ``ValueError`` if the program cannot run in this process."""
    identifier, header_bytes = _PREFIX.unpack_from(data)
    if identifier != _IDENTIFIER:
        raise ValueError("this is not a program compiled by JAX-LLVM")
    start = _PREFIX.size + header_bytes
    header = _Header.model_validate_json(data[_PREFIX.size : start])
    if header.version != package_version():
        raise ValueError(f"compiled by JAX-LLVM {header.version}, but version {package_version()} is installed")
    missing = set(header.processor_features).difference(processor_features())
    if missing:
        raise ValueError(f"compiled for a processor that supports {', '.join(sorted(missing))}, unlike this one")

    def content(section: _Section) -> bytes:
        return data[start + section.offset : start + section.offset + section.byte_size]

    return Program(
        object_files=tuple(map(content, header.object_files)),
        layout=header.layout,
        imported_symbols=header.imported_symbols,
        constants={symbol: _aligned_copy(content(section)) for symbol, section in header.constants.items()},
        python_calls=header.python_calls,
    )


def _aligned_copy(content: bytes) -> np.ndarray:
    """In memory that begins at a cache line, as generated code expects it."""
    memory = np.empty(len(content) + ALIGNMENT, np.uint8)
    offset = -memory.ctypes.data % ALIGNMENT
    array = memory[offset : offset + len(content)]
    array[:] = np.frombuffer(content, np.uint8)
    return array
