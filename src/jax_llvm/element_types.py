"""Mapping between MLIR element types, LLVM types and NumPy dtypes."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import ml_dtypes
import numpy as np


@dataclass(frozen=True)
class ElementType:
    """Describes how one tensor element is stored in memory and in registers.

    Complex numbers are always handled as two separate real components, so
    ``llvm``/``memory`` describe a single component for complex types.
    """

    mlir_name: str
    kind: str  # "float", "signed", "unsigned", "bool" or "complex"
    bit_width: int  # width of one component
    llvm: str  # LLVM type of a component held in a register
    memory: str  # LLVM type of a component held in memory
    dtype: np.dtype

    @property
    def is_float(self) -> bool:
        return self.kind == "float"

    @property
    def is_complex(self) -> bool:
        return self.kind == "complex"

    @property
    def is_integer(self) -> bool:
        return self.kind in ("signed", "unsigned")

    @property
    def is_signed(self) -> bool:
        return self.kind == "signed"

    @property
    def is_bool(self) -> bool:
        return self.kind == "bool"

    @property
    def byte_size(self) -> int:
        """Bytes per element (both components for complex numbers)."""
        return self.dtype.itemsize

    @property
    def component_bytes(self) -> int:
        return self.byte_size // 2 if self.is_complex else self.byte_size

    @property
    def smallest(self):
        """The lower bound of all real values, which is infinite for floating point numbers."""
        if self.is_float:
            return -np.inf
        return False if self.is_bool else np.iinfo(self.dtype).min

    @property
    def largest(self):
        if self.is_float:
            return np.inf
        return True if self.is_bool else np.iinfo(self.dtype).max

    @property
    def real(self) -> ElementType:
        """The component type of a complex type, or the type itself."""
        return from_mlir_name(self.mlir_name[len("complex<") : -1]) if self.is_complex else self


# Starting with these values does not change the result of a reduction.
IDENTITY_ELEMENTS = {
    "stablehlo.add": lambda element_type: 0,
    "stablehlo.multiply": lambda element_type: 1,
    "stablehlo.maximum": lambda element_type: element_type.smallest,
    "stablehlo.minimum": lambda element_type: element_type.largest,
    "stablehlo.and": lambda element_type: True if element_type.is_bool else -1,
    "stablehlo.or": lambda element_type: 0,
    "stablehlo.xor": lambda element_type: 0,
}


def _build_table() -> dict[str, ElementType]:
    table = {}
    for name, llvm_type, dtype in [
        ("f16", "half", np.float16),
        ("bf16", "i16", ml_dtypes.bfloat16),  # LLVM's own type needs library functions that may be missing
        ("f32", "float", np.float32),
        ("f64", "double", np.float64),
    ]:
        dtype = np.dtype(dtype)
        table[name] = ElementType(name, "float", dtype.itemsize * 8, llvm_type, llvm_type, dtype)
    for bits in (8, 16, 32, 64):
        table[f"i{bits}"] = ElementType(f"i{bits}", "signed", bits, f"i{bits}", f"i{bits}", np.dtype(f"int{bits}"))
        table[f"ui{bits}"] = ElementType(f"ui{bits}", "unsigned", bits, f"i{bits}", f"i{bits}", np.dtype(f"uint{bits}"))
    # Booleans occupy one byte in memory (like NumPy) but one bit in registers.
    table["i1"] = ElementType("i1", "bool", 1, "i1", "i8", np.dtype(np.bool_))
    for component, dtype in (("f32", np.complex64), ("f64", np.complex128)):
        real = table[component]
        name = f"complex<{component}>"
        table[name] = ElementType(name, "complex", real.bit_width, real.llvm, real.memory, np.dtype(dtype))
    table["index"] = table["i64"]
    return table


_TABLE = _build_table()


@functools.cache
def from_mlir_name(name: str) -> ElementType:
    """Look up an element type by its MLIR spelling, e.g. ``f64`` or ``ui8``."""
    try:
        return _TABLE[name]
    except KeyError:
        raise NotImplementedError(f"unsupported tensor element type: {name}") from None


@functools.cache
def from_dtype(dtype: np.dtype) -> ElementType:
    return next(element_type for element_type in _TABLE.values() if element_type.dtype == dtype)


FLOAT64 = from_mlir_name("f64")
FLOAT32 = from_mlir_name("f32")
INT32 = from_mlir_name("i32")
INT64 = from_mlir_name("i64")
BOOL = from_mlir_name("i1")
