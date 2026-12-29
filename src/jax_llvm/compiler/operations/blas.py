"""Calls of SciPy's BLAS and LAPACK libraries, which are written in Fortran."""

from __future__ import annotations

import sys

from ...element_types import INT32
from ..ir_builder import Value

BLAS_PREFIXES = {"f32": "s", "f64": "d", "complex<f32>": "c", "complex<f64>": "z"}
BLAS_ROUTINES = ("gemm", "trsm")
# On Windows, OpenBLAS waits forever or computes wrong results if its limit changes while other calls use threads.
CAN_USE_LIBRARY_THREADS = sys.platform != "win32"


def symbol_of(routine: str) -> str:
    """The name under which ``native_functions`` finds the routine."""
    return f"{'blas' if routine[1:] in BLAS_ROUTINES else 'lapack'}_{routine}"


def call_fortran(lowering, routine: str, *arguments: str | int | Value, uses_threads: bool = False) -> None:
    """Call a routine; Fortran receives every argument by reference.

    Characters and integers are placed in constant memory, unless the integers
    are only known at run time.  All other values have to be pointers.
    With ``uses_threads``, the library may use threads of its own.  Afterwards,
    they disturb ours for a while.
    """
    builder, module, parallel = lowering.builder, lowering.module, lowering.parallel

    def reference(argument) -> Value:
        if isinstance(argument, str):
            return module.constant_reference("i8", str(ord(argument)))
        if isinstance(argument, int):
            return module.constant_reference("i32", str(argument))
        if argument.type == "ptr":
            return argument
        variable = builder.variable(INT32.byte_size)
        builder.store(builder.cast("trunc", argument, "i32"), variable, INT32.byte_size)
        return variable

    may_use_threads = uses_threads and CAN_USE_LIBRARY_THREADS
    references = [reference(argument) for argument in arguments]
    parallel.needs_whole_cores = True
    module.import_function(symbol_of(routine))
    state = parallel.call_runtime("jax_llvm_enter_blas", [Value("i32", str(int(may_use_threads)))], "i32")
    builder.call("void", symbol_of(routine), references, "nounwind")
    parallel.call_runtime("jax_llvm_leave_blas", [state])
