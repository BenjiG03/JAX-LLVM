"""Recognizes loops over batches whose elements need different numbers of iterations.

``jax.vmap`` and Equinox continue such a loop as long as any element of the batch
needs another iteration.  Meanwhile, the values of all other elements are kept
with the help of ``select``.  Thus further iterations have no effect on parts of
the batch whose elements are finished: these parts may leave the loop early.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from jaxlib.mlir import ir

from ..constants import constant
from ..element_types import IDENTITY_ELEMENTS
from . import mlir_reader as reader
from .analysis import OperationUses, is_unchanged

RULE_ATTRIBUTE = "sdy.sharding_rule"
MAXIMUM_DEPTH = constant(
    "batched_loops.maximum_depth",
    100,
    (1, 400),
    "operations between the result of a loop and the batch that it is searched for",
    maximum=400,
)
ELEMENTWISE = {
    f"stablehlo.{name}"
    for name in (
        "abs", "add", "and", "compare", "convert", "divide", "is_finite", "maximum", "minimum",
        "multiply", "negate", "not", "or", "select", "sqrt", "subtract", "xor",
    )
}  # fmt: skip


def reduction_operation(operation) -> str | None:
    """The operation that combines the elements, or None if partial results cannot be combined."""
    name = reader.operation_name(operation)
    if name == "stablehlo.dot_general":
        return "stablehlo.add"
    if name not in ("stablehlo.reduce", "stablehlo.scatter") or len(operation.results) != 1:
        return None
    reducer = reader.combining_operation(operation)
    if reducer is None:
        return None
    initial = reader.scalar_constant(operation.operands[1 if name == "stablehlo.reduce" else 0])
    identity = IDENTITY_ELEMENTS[reducer](reader.tensor_type(operation.results[0])[1])
    return reducer if initial is not None and initial == identity else None


class Expressions:
    """Gives the same number to values that are computed in the same way.

    A scalar and an array that consists of copies of it have the same number.
    """

    def __init__(self, source: Callable):
        self._source = source  # tells where values come from that loops hand on unchanged
        self._numbers: dict[tuple, int] = {}
        self._known: dict = {}

    def number(self, value, known: dict | None = None, depth: int = 0) -> int:
        """``known`` contains the numbers of the arguments of a block, if they shall have certain values."""
        known = self._known if known is None else known
        value = self._source(value)
        if value not in known:
            known[value] = self._number_of_result(value, known, depth + 1)
        return known[value]

    def _number_of_result(self, value, known: dict, depth: int) -> int:
        description: tuple = ("value", value)
        if not isinstance(value, ir.BlockArgument) and depth < MAXIMUM_DEPTH.value:
            operation = value.owner
            name, operands = reader.operation_name(operation), list(operation.operands)
            shape, element_type = reader.tensor_type(value)
            is_repetition = name == "stablehlo.broadcast_in_dim" and reader.tensor_type(operands[0])[0] == ()
            if is_repetition:
                return self.number(operands[0], known, depth)
            constant = reader.scalar_constant(value)
            if constant is not None:
                description = "constant", constant, element_type
            elif operands and (len(operation.regions) == 0 or reduction_operation(operation)):
                numbers = [self.number(operand, known, depth) for operand in operands]
                attributes = reader.entries(operation.attributes)
                attributes.pop(RULE_ATTRIBUTE, None)
                description = name, element_type, *numbers, *attributes.items(), reduction_operation(operation)
                if name not in ELEMENTWISE:  # shapes matter
                    types = [str(operand.type) for operand in operands]
                    description += list(operation.results).index(value), shape, *types
        return self._numbers.setdefault(description, len(self._numbers))


@dataclass
class BatchedLoop:
    """A loop that continues as long as any element of a batch needs it."""

    loop: OperationUses
    reduction: OperationUses  # the operation that finds out whether there is such an element
    protected: list  # arguments of the body that do not change any more for finished elements
    unprotected: list  # results of the loop that depend on the number of iterations


def recognize(loop: OperationUses, source: Callable) -> BatchedLoop | None:
    condition, body = loop.nested_blocks
    reduction = _find_any(loop)
    if reduction is None:
        return None
    # An element of the batch needs another iteration if its predicate is true.
    predicate = reduction.operation.operands[0]
    expressions = Expressions(source)
    masks: dict = {}  # used as a set that keeps the order
    new_values: dict = {}  # position -> value after the iteration for elements that are not finished
    unprotected = []
    for position, (argument, returned) in enumerate(zip(body.arguments, body.returned_values)):
        if is_unchanged(body, position):
            continue
        selection = _operands_of(returned, "stablehlo.select")
        if selection and selection[2] == argument:
            mask, new_values[position], _ = selection
            masks[_operands_of(mask, "stablehlo.broadcast_in_dim", [mask])[0]] = None
        else:
            unprotected.append(position)

    def predicate_for(values) -> int:
        """The number of the predicate if the loop has these values."""
        known = {condition.arguments[k]: expressions.number(values[k]) for k in new_values}
        return expressions.number(predicate, known)

    for mask in masks:
        if mask in body.arguments:  # a flag that is computed at the end of every iteration for the next one
            position = body.arguments.index(mask)
            if position in unprotected:
                operands = _operands_of(body.returned_values[position], "stablehlo.and")
                if mask not in operands:
                    return None
                unprotected.remove(position)
                new_values[position] = operands[1 - operands.index(mask)]
            initial_values = loop.operands
            is_equal = expressions.number(initial_values[position]) == predicate_for(
                initial_values
            ) and expressions.number(new_values[position]) == predicate_for(new_values)
        else:
            is_equal = expressions.number(mask) == predicate_for(body.arguments)
        if not is_equal:
            return None
    protected = [body.arguments[position] for position in new_values]
    return BatchedLoop(loop, reduction, protected, [loop.results[position] for position in unprotected])


def _find_any(loop: OperationUses) -> OperationUses | None:
    """The operation ``any`` if the loop runs while it is true, perhaps together with other conditions."""
    condition = loop.nested_blocks[0]
    entries = {result: entry for entry in condition.operations for result in entry.results}
    pending = [condition.returned_values[0]]
    while pending:
        entry = entries.get(pending.pop())
        if entry is None:
            continue
        if entry.name == "stablehlo.and":
            pending += entry.operands
        elif entry.name == "stablehlo.reduce" and reduction_operation(entry.operation) == "stablehlo.or":
            return entry
    return None


def _operands_of(value, name: str, default: Sequence = ()) -> Sequence:
    """The operands of the operation that computes a value if it has this name."""
    return list(value.owner.operands) if reader.origin(value) == name else default
