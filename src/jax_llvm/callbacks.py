"""Python functions that compiled programs call, for example because of ``jax.pure_callback`` or ``jax.debug.print``.

JAX hands these functions over whenever it compiles a program or reads it from
its cache, and a program refers to them by their numbers.  XLA's own handler for
such calls cannot be used by generated code, because it needs a state that only
XLA can create.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import threading
from collections.abc import Callable, Iterator, Sequence

import numpy as np

from .program import ArrayType, PythonCall

_lock = threading.Lock()  # held while XLA loads a program that calls Python functions
_functions: Sequence[Callable] = ()  # the functions of this program


@contextlib.contextmanager
def provide_functions(functions: Sequence[Callable]) -> Iterator[None]:
    """The program that XLA loads within a ``with`` statement, perhaps in another thread, can call these functions."""
    global _functions
    if not functions:
        yield
        return
    with _lock:
        _functions = functions
        try:
            yield
        finally:
            _functions = ()


def bind(calls: Sequence[PythonCall]) -> list[Callable[[int], None]]:
    """Functions that execute the calls of a program, given the address of a table of addresses."""
    if any(call.function >= len(_functions) for call in calls):
        raise ValueError("the Python functions that it calls belong to another process")
    return [functools.partial(_execute, _functions[call.function], call) for call in calls]


def _view(address: int, array_type: ArrayType) -> np.ndarray:
    dtype = array_type.dtype
    byte_size = int(np.prod(array_type.shape, dtype=np.int64)) * dtype.itemsize
    return np.frombuffer((ctypes.c_char * byte_size).from_address(address), dtype).reshape(array_type.shape)


def _execute(function: Callable, call: PythonCall, table: int) -> None:
    types = call.arguments + call.results
    addresses = (ctypes.c_void_p * len(types)).from_address(table)
    # Tokens, which determine the order of calls, have no type.
    arrays = [None if kind is None else _view(address, kind) for address, kind in zip(addresses, types)]
    arguments, results = arrays[: len(call.arguments)], arrays[len(call.arguments) :]
    try:
        # The function may keep its arguments, whereas the program will use their memory again.
        values = function(*(None if argument is None else argument.copy() for argument in arguments))
        for result, value in zip(results, values or ()):
            if result is not None:
                result[...] = value
    except BaseException:
        for result in results:
            if result is not None:
                result[...] = 0  # some threads may have to continue until all of them can stop
        raise
