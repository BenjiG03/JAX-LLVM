"""Moves computations out of loops if every iteration would repeat them.

Step functions often derive frequencies, factorizations or transformed
parameters from values that never change.  It is sufficient to do so once,
provided that reading the results takes less time than computing them again.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator

from ..constants import constant
from . import mlir_reader as reader
from .analysis import BlockUses, Functions, OperationUses, is_unchanged
from .execution_estimates import SHARED_CACHE_BYTES, trip_count
from .registry import estimated_time

# Rough estimates in nanoseconds
MINIMUM_TIME = constant(
    "loop_invariants.minimum_time", 10.0, (0.1, 100_000), "ns below which LLVM moves a computation out of a loop itself"
)
READING_TIME = constant(
    "loop_invariants.reading_time", 0.1, (0.001, 10), "ns for reading an element that was computed before a loop"
)
READING_TIME_OF_LARGE_ARRAYS = constant(
    "loop_invariants.reading_time_of_large_arrays",
    1.0,
    (0.01, 100),
    "ns for the same if the array does not fit into the caches",
)

# Operations that only make sense at a certain place, or give another result every time
FIXED_OPERATIONS = {
    "stablehlo.after_all",
    "stablehlo.create_token",
    "stablehlo.optimization_barrier",
    "stablehlo.rng",
}


def move_invariant_operations(module) -> None:
    """Change all loops of a module."""
    simplification = _LoopSimplification(Functions(module))
    for name in list(simplification.functions.operations):
        simplification.visit_function(name)


class _LoopSimplification:
    def __init__(self, functions: Functions):
        self.functions = functions

    def visit_function(self, name: str) -> None:
        function = self.functions.operations.get(name)
        if function is not None:  # otherwise, it has been inlined
            self._visit_block(function.regions[0].blocks[0], is_repeated=False)
            self.functions.forget_uses(name)

    def _visit_block(self, block, is_repeated: bool) -> None:
        """Inner loops come first, so that operations can leave several loops one after the other."""
        for operation in list(block.operations):
            is_loop = reader.operation_name(operation) == "stablehlo.while"
            callee = reader.called_function(operation) if is_repeated else None
            if callee is not None and self.functions.should_inline(callee):
                self._inline(operation, callee)
                continue
            for region in operation.regions:
                for nested_block in region.blocks:
                    self._visit_block(nested_block, is_repeated or is_loop)
            if is_loop:
                self._simplify(operation)

    def _inline(self, call, callee: str) -> None:
        """Replace a call by the operations of the function, because some of them may be invariant."""
        function = self.functions.take(callee)
        block = function.regions[0].blocks[0]
        self._visit_block(block, is_repeated=True)
        for argument, operand in zip(block.arguments, call.operands):
            argument.replace_all_uses_with(operand)
        *operations, terminator = block.operations
        for operation in operations:
            operation.move_before(call)
        for result, value in zip(call.results, terminator.operands):
            result.replace_all_uses_with(value)
        call.erase()
        function.erase()

    def _simplify(self, operation) -> None:
        loop = OperationUses(operation)
        condition, body = loop.nested_blocks
        iteration_count = trip_count(loop)
        if iteration_count is not None and iteration_count < 2:
            return
        unchanged = [position for position in range(len(body.arguments)) if is_unchanged(body, position)]
        for block in (condition, body):
            sources = {block.arguments[position]: operation.operands[position] for position in unchanged}
            for entry in self._invariant_operations(block, sources, is_executed=iteration_count is not None):
                for nested in entry.walk():
                    for value in nested.operation.operands:
                        if value in sources:
                            nested.operation.operation.replace_uses_of_with(value, sources[value])
                entry.operation.move_before(operation)

    def _invariant_operations(self, block: BlockUses, unchanged: Collection, is_executed: bool) -> list[OperationUses]:
        """The operations of a loop that are executed before it from now on.

        ``is_executed`` tells whether there certainly is at least one iteration.
        """
        variable = {argument for argument in block.arguments if argument not in unchanged}
        times: dict = {}  # how long it takes to compute values if only those from outside of the loop are available
        candidates = []
        for entry in block.operations[:-1]:
            if variable.isdisjoint(entry.used_values) and self._is_movable(entry, is_executed):
                own_time = self._time(entry)
                total_time = own_time + sum(times.get(value, 0.0) for value in entry.used_values)
                times.update(dict.fromkeys(entry.operation.results, total_time))
                candidates.append((entry, own_time, total_time))
            else:
                variable.update(entry.operation.results)
        needed_values: set = set()  # by the operations that leave the loop
        chosen = []
        for entry, own_time, total_time in reversed(candidates):
            results = entry.operation.results
            is_worthwhile = own_time > 0 and total_time > max(MINIMUM_TIME.value, sum(map(_reading_time, results)))
            if is_worthwhile or not needed_values.isdisjoint(results):
                needed_values.update(entry.used_values)
                chosen.append(entry)
        return chosen[::-1]

    def _is_movable(self, entry: OperationUses, is_executed: bool) -> bool:
        """Whether an operation may be executed even if the loop would not do so."""
        if self.functions.effects(entry):
            return False
        for nested in self._walk(entry):
            name = reader.operation_name(nested.operation)
            if name in FIXED_OPERATIONS:
                return False
            if name == "stablehlo.while" and not is_executed and trip_count(nested) is None:
                return False  # it might never end
        return True

    def _walk(self, entry: OperationUses) -> Iterator[OperationUses]:
        """An operation, those of its nested regions and those of the functions that are called."""
        for nested in entry.walk():
            yield nested
            callee = reader.called_function(nested.operation)
            if callee is not None:
                for called in self.functions.uses(callee).operations:
                    yield from self._walk(called)

    def _time(self, entry: OperationUses) -> float:
        """Estimated duration of an operation; every nested loop counts as a single iteration."""
        return sum(estimated_time(nested.operation) for nested in self._walk(entry))


def _reading_time(value) -> float:
    is_large = reader.byte_size(value) >= SHARED_CACHE_BYTES.value
    time_per_element = READING_TIME_OF_LARGE_ARRAYS.value if is_large else READING_TIME.value
    return time_per_element * reader.size_of(value)
