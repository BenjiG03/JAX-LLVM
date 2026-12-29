"""What operations use and do, which has to be known before they are lowered.

A value used inside a nested region (e.g. a loop body) counts as used by the
operation of the defining block that contains the region.  This keeps values
alive for all iterations of a loop, even though the loop body is lowered once.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence

from jaxlib.mlir import ir

from ..constants import constant
from . import mlir_reader as reader
from .registry import CUSTOM_CALL_LOWERINGS

PYTHON_CALLBACKS = frozenset({"xla_ffi_python_cpu_callback", "xla_ffi_partitioned_python_cpu_callback"})
# What operations may do apart from computing their results: call foreign functions, which may fail, etc.
FOREIGN_CALL, SIDE_EFFECT, SYNCHRONIZATION = "foreign call", "side effect", "synchronization"
COMMUNICATION = {
    "sdy.manual_computation",
    "stablehlo.all_gather",
    "stablehlo.all_reduce",
    "stablehlo.all_to_all",
    "stablehlo.collective_broadcast",
    "stablehlo.collective_permute",
    "stablehlo.partition_id",
    "stablehlo.reduce_scatter",
}
# Functions are inlined, which allows fusion across calls, unless this repeats
# more operations than the following limit.  They are compiled separately then.
REPEATED_OPERATIONS_LIMIT = constant(
    "analysis.repeated_operations_limit",
    500,
    (10, 100_000),
    "operations that the calls of a function may repeat, so that it is inlined",
    also_affects="the compile time",
)


def is_unchanged(body: BlockUses, position: int) -> bool:
    """Whether every iteration of a loop hands on this value as it is."""
    argument, returned = body.arguments[position], body.returned_values[position]
    if returned == argument:
        return True
    if reader.origin(returned) != "stablehlo.select":
        return False
    return all(value == argument for value in list(returned.owner.operands)[1:])


class OperationUses:
    """One operation of a block together with the uses in its nested regions."""

    __slots__ = (
        "operation",
        "name",
        "operands",
        "results",
        "nested_blocks",
        "nested_captures",
        "used_values",
        "_is_constant",
    )

    def __init__(self, operation):
        self.operation = operation
        self.name = reader.operation_name(operation)
        self.operands = list(operation.operands)
        self.results = list(operation.results)
        # Regions of StableHLO operations consist of a single block.
        self.nested_blocks = [BlockUses(region.blocks[0]) for region in operation.regions if len(region.blocks)]
        # Dictionaries serve as sets that keep the order of insertion.
        self.nested_captures = dict.fromkeys(value for block in self.nested_blocks for value in block.captured)
        self.used_values = list(dict.fromkeys([*self.operands, *self.nested_captures]))
        self._is_constant: bool | None = None  # not known yet

    @property
    def is_constant(self) -> bool:
        """Whether the result is an array of constants, see ``mlir_reader.is_constant``."""
        if self._is_constant is None:
            self._is_constant = len(self.results) == 1 and reader.is_constant(self.results[0])
        return self._is_constant

    def uses_once(self, value) -> bool:
        """Whether a value is a single operand and nothing else."""
        return self.operands.count(value) == 1 and value not in self.nested_captures

    def walk(self) -> Iterator[OperationUses]:
        """The operation itself and those of its nested regions."""
        yield self
        for block in self.nested_blocks:
            yield from block.walk()


class BlockUses:
    """Consumers of every value that is used in a block."""

    def __init__(self, block):
        self.arguments = list(block.arguments)
        self.operations = [OperationUses(operation) for operation in block.operations]
        self.defined = set(self.arguments)
        for entry in self.operations:
            self.defined.update(entry.results)
        # Number of operations of this block that use a value.
        self.consumer_counts = Counter(value for entry in self.operations for value in entry.used_values)
        self.captured: list = [value for value in self.consumer_counts if value not in self.defined]

    @property
    def returned_values(self) -> list:
        return self.operations[-1].operands

    def results_for_others(self, entries: Sequence[OperationUses]) -> list:
        """Results of some operations of this block that the remaining ones need."""
        own_uses = Counter(value for entry in entries for value in entry.used_values)
        results = [result for entry in entries for result in entry.results]
        return [result for result in results if self.consumer_counts[result] > own_uses[result]]

    def walk(self) -> Iterator[OperationUses]:
        """All operations, including those of nested regions."""
        for entry in self.operations:
            yield from entry.walk()


class Functions:
    """The functions of a module, together with everything that has been found out about them."""

    def __init__(self, module):
        self.operations = {
            reader.string_attribute(function, "sym_name"): function
            for function in module.body.operations
            if reader.operation_name(function) == "func.func"
        }
        self._uses: dict[str, BlockUses] = {}
        self._effects: dict[str, frozenset[str]] = {}
        self._inlined_sizes: dict[str, int] = {}
        self._call_counts: Counter = Counter()
        for name in self.operations:
            self._call_counts.update(_called_functions(self.uses(name).operations))

    def uses(self, name: str) -> BlockUses:
        if name not in self._uses:
            self._uses[name] = BlockUses(self.operations[name].regions[0].blocks[0])
        return self._uses[name]

    def forget_uses(self, name: str) -> None:
        """Has to be called after operations of a function have been changed."""
        self._uses.pop(name, None)

    def take(self, name: str) -> ir.Operation:
        """A function whose operations can take the place of a call: a copy if there are other calls."""
        self._call_counts[name] -= 1
        if self._call_counts[name] == 0:
            self.forget_uses(name)
            return self.operations.pop(name).operation
        self._call_counts.update(_called_functions(self.uses(name).operations))
        return self.operations[name].operation.clone(ip=False)

    def replace_operations(self, entries: Sequence[OperationUses], functions: Sequence) -> None:
        """Register new functions of the module, which take the place of some operations."""
        self._call_counts.subtract(_called_functions(entries))
        names = [reader.string_attribute(function, "sym_name") for function in functions]
        self.operations.update(zip(names, functions))
        for name in names:
            self._call_counts.update(_called_functions(self.uses(name).operations))

    def should_inline(self, name: str) -> bool:
        if (self._call_counts[name] - 1) * self._inlined_size(name) <= REPEATED_OPERATIONS_LIMIT.value:
            return True
        block = self.uses(name)
        has_tokens = any(map(reader.is_token, [*block.arguments, *block.returned_values]))
        return has_tokens or bool(self._effects_of_function(name))  # failures abort the caller

    def _inlined_size(self, name: str) -> int:
        """Number of operations of a function including its callees."""
        if name not in self._inlined_sizes:
            callees = [reader.called_function(entry.operation) for entry in self.uses(name).walk()]
            self._inlined_sizes[name] = sum(1 if callee is None else self._inlined_size(callee) for callee in callees)
        return self._inlined_sizes[name]

    def effects(self, entry: OperationUses) -> frozenset[str]:
        """What an operation, including nested ones, does apart from computing its results."""
        operation = entry.operation
        name = reader.operation_name(operation)
        if name in COMMUNICATION:
            return frozenset([SYNCHRONIZATION])
        if name == "stablehlo.custom_call":
            has_side_effect = reader.boolean_attribute(operation, "has_side_effect")
            return frozenset([FOREIGN_CALL] * _may_fail(operation) + [SIDE_EFFECT] * has_side_effect)
        callee = reader.called_function(operation)
        if callee is not None:
            return self._effects_of_function(callee)
        nested = (self.effects(nested) for block in entry.nested_blocks for nested in block.operations)
        return frozenset().union(*nested)

    def _effects_of_function(self, name: str) -> frozenset[str]:
        if name not in self._effects:
            self._effects[name] = frozenset().union(*map(self.effects, self.uses(name).operations))
        return self._effects[name]


def _may_fail(custom_call) -> bool:
    """Whether the program has to stop if the called function reports an error."""
    target = reader.string_attribute(custom_call, "call_target_name")
    if target in PYTHON_CALLBACKS:
        return True
    # The solvers of jaxlib do not fail: they return an error code or NaN for matrices they cannot handle.
    return target not in CUSTOM_CALL_LOWERINGS and not reader.is_solver(custom_call)


def _called_functions(entries: Iterable[OperationUses]) -> list[str]:
    """Names of the functions that some operations or nested ones call; repeated if there are several calls."""
    names = [reader.called_function(nested.operation) for entry in entries for nested in entry.walk()]
    return [name for name in names if name is not None]
