"""Registry connecting operation names to the functions that lower them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..constants import Constant
from . import mlir_reader as reader

# name -> function(lowering: ProgramLowering, entry: OperationUses) -> None
OPERATION_LOWERINGS: dict[str, Callable] = {}

# The same for the targets of custom calls.  Others are functions that have been registered with XLA.
CUSTOM_CALL_LOWERINGS: dict[str, Callable] = {}

# The name under which the lowering of ``region_copies.SplitRegion`` is registered; there is no such operation.
SPLIT_REGION = "split region"

# name -> estimated time in nanoseconds, see ``lowers``
OPERATION_TIMES: dict[str, float | Constant | Callable] = {}

# name -> function that estimates the part of this time that is spent on rearranging each operand beforehand.  If the
# operation is divided, every part has to do this again for those operands that are not divided.
PREPARATION_TIMES: dict[str, Callable[[Any], Sequence[float]]] = {}

# Whether operations have no loop of their own, so that their results are computed when other operations need them.
# If this is not the same for all operations with a name, a function decides.
DEFERRED_OPERATIONS: dict[str, bool | Callable[[Any], bool]] = {}

# Those whose results only depend on elements of the operands at the same position
ELEMENTWISE_OPERATIONS: set[str] = set()

# Those whose results refer to elements of their first operand
VIEWS = {
    "stablehlo.broadcast_in_dim",
    "stablehlo.dynamic_slice",
    "stablehlo.reshape",
    "stablehlo.reverse",
    "stablehlo.slice",
    "stablehlo.transpose",
}


def lowers(
    *names: str,
    time: float | Constant | Callable = 0,
    preparation_times: Callable[[Any], Sequence[float]] | None = None,
    deferred: bool | Callable[[Any], bool] = False,
    elementwise: bool = False,
) -> Callable:
    """Decorator registering a lowering function for one or more operations.

    ``time`` is a rough estimate that helps to judge loops before their
    operations are lowered: either the nanoseconds for each element of the
    result, or a function that computes the total for an operation.  A
    ``Constant`` is read when a program is compiled.
    """

    def register(function: Callable) -> Callable:
        for name in names:
            OPERATION_LOWERINGS[name] = function
            OPERATION_TIMES[name] = time
            if preparation_times is not None:
                PREPARATION_TIMES[name] = preparation_times
            DEFERRED_OPERATIONS[name] = deferred or elementwise
            if elementwise:
                ELEMENTWISE_OPERATIONS.add(name)
        return function

    return register


def estimated_time(operation) -> float:
    """Duration of an operation without nested ones in nanoseconds."""
    time = OPERATION_TIMES.get(reader.operation_name(operation), 0)
    if isinstance(time, Constant):
        time = time.value
    if callable(time):
        return time(operation)
    return time * reader.size_of(operation.results[0]) if time else 0


def is_deferred(operation) -> bool:
    """Whether the results are computed when other operations need them, instead of in a loop of their own."""
    deferred = DEFERRED_OPERATIONS.get(reader.operation_name(operation), False)
    return deferred(operation) if callable(deferred) else deferred


def lowers_custom_call(*targets: str) -> Callable:
    """Decorator registering a lowering function for custom calls with these targets."""

    def register(function: Callable) -> Callable:
        CUSTOM_CALL_LOWERINGS.update(dict.fromkeys(targets, function))
        return function

    return register
