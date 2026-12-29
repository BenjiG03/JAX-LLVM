"""Estimates how long operations take, which loops they become, and how much memory these need.

Elementwise operations do not have loops of their own.  ``ProgramLowering`` defers
them until another operation needs their results in memory, and then evaluates
everything that is necessary for this in a single loop.  The estimates imitate
this, because it matters for deciding which operations to execute together.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass

from jaxlib.mlir import ir

from ..constants import constant, size_constant
from . import mlir_reader as reader
from .analysis import BlockUses, OperationUses
from .parallel import ThreadCosts
from .registry import VIEWS, estimated_time, is_deferred
from .shared_results import SharingAnalysis

ASSUMED_ITERATIONS = constant(
    "execution_estimates.assumed_iterations", 20, (1, 10_000), "iterations of loops that run until a condition is met"
)
MANY_ITERATIONS = constant(
    "execution_estimates.many_iterations",
    8,
    (2, 10_000),
    "iterations from which on the variables of a loop should stay in registers",
)
SHORTEST_LOOP = constant(
    "execution_estimates.shortest_loop", 1.0, (0.01, 1000), "ns below which LLVM replaces a loop by straight-line code"
)
# Operations that access some elements of their first operand: it is unknown which ones, but not how many.
READING_WINDOWS = {"stablehlo.dynamic_slice", "stablehlo.gather", "stablehlo.slice"}
REPLACING_WINDOWS = {"stablehlo.dynamic_update_slice": 1, "stablehlo.scatter": 2}  # -> position of the new elements
SHORT_LOOPS_SHARE = constant(
    "execution_estimates.short_loops_share", 0.1, (0, 1), "of the time that may be spent outside of a single long loop"
)
# Arrays that need more memory than this do not stay in the caches that all processor cores share.
SHARED_CACHE_BYTES = size_constant(
    "execution_estimates.shared_cache_bytes",
    16 << 20,
    (1 << 20, 4 << 30),
    "that fit into the caches that all processor cores share",
)
# Nanoseconds for writing a byte to the main memory and reading it again, no matter how many threads there are.
MAIN_MEMORY_TIME_PER_BYTE = constant(
    "execution_estimates.main_memory_time_per_byte",
    0.05,
    (0.001, 10),
    "ns for writing a byte to the main memory and reading it again",
)


@dataclass
class Loops:
    """The loops for some operations if they are executed one after the other."""

    costs: ThreadCosts
    count: float = 0.0
    time: float = 0.0  # in nanoseconds, for a single thread
    short_time: float = 0.0  # the part of it for loops that are too short for several threads
    long_count: float = 0.0  # number of the loops that are longer
    iterated_time: float = 0.0  # the part for operations that are repeated many times
    stored_bytes: float = 0.0  # what is written to temporary arrays altogether
    handed_on_bytes: float = 0.0  # what ``stablehlo.while`` loops hand on from one iteration to the next altogether
    peak_bytes: int = 0  # size of all temporary arrays that are needed at the same time
    iteration_bytes: int = 0  # size of those that an iteration of a ``stablehlo.while`` loop needs

    def add(self, time: float, repetitions: float = 1) -> None:
        self.time += time * repetitions
        self.count += repetitions if time >= SHORTEST_LOOP.value else 0
        if time < self.costs.minimum_loop_time:
            self.short_time += time * repetitions
        else:
            self.long_count += repetitions

    def include(self, nested: Loops, repetitions: float, bytes_in_use: int) -> None:
        """Add loops that are executed repeatedly while other arrays need some memory."""
        self.time += nested.time * repetitions
        self.count += nested.count * repetitions
        self.short_time += nested.short_time * repetitions
        self.long_count += nested.long_count * repetitions
        self.iterated_time += (
            nested.time if repetitions >= MANY_ITERATIONS.value else nested.iterated_time
        ) * repetitions
        self.stored_bytes += nested.stored_bytes * repetitions
        self.handed_on_bytes += nested.handed_on_bytes * repetitions
        self.peak_bytes = max(self.peak_bytes, bytes_in_use + nested.peak_bytes)
        self.iteration_bytes = max(self.iteration_bytes, nested.iteration_bytes)

    @property
    def is_single(self) -> bool:
        """Whether almost all of the time is spent in one loop."""
        return self.long_count <= 1 and self.short_time < SHORT_LOOPS_SHARE.value * self.time

    def duration(self, thread_count: int) -> float:
        """Time in nanoseconds if several threads work on one long loop after the other."""
        if thread_count == 1:
            return self.time
        distributed_time = (self.time - self.short_time) / thread_count
        memory_time = (
            self.stored_bytes * MAIN_MEMORY_TIME_PER_BYTE.value if self.peak_bytes > SHARED_CACHE_BYTES.value else 0
        )
        return self.short_time + distributed_time + memory_time + self.long_count * self.costs.loop_overhead


class ExecutionEstimates:
    """Estimates for all operations of a program."""

    def __init__(self, uses_of_function: Callable[[str], BlockUses], costs: ThreadCosts):
        self._uses_of_function, self.costs = uses_of_function, costs
        self.sharing = SharingAnalysis()
        self._nested_blocks: dict[OperationUses, list[tuple[BlockUses, float]]] = {}
        self._times: dict[OperationUses, float] = {}
        self._loop_times: dict[OperationUses, float] = {}
        self._has_unknown_duration: dict[OperationUses, bool] = {}
        self._loops_of_functions: dict[str, Loops] = {}

    def total_time(self, entries: Iterable[OperationUses]) -> float:
        """Duration of some operations in nanoseconds, including nested ones."""
        return sum(map(self.time, entries))

    def time(self, entry: OperationUses) -> float:
        if entry not in self._times:
            time = estimated_time(entry.operation)
            for block, repetitions in self.nested_blocks(entry):
                time += self.total_time(block.operations) * repetitions
            self._times[entry] = time
        return self._times[entry]

    def longest_loop(self, entry: OperationUses) -> float:
        """Duration of the longest ``stablehlo.while`` that an operation consists of; 0 if there is none."""
        if entry not in self._loop_times:
            if entry.name == "stablehlo.while":
                time = self.time(entry)
            else:
                nested = [other for block, _ in self.nested_blocks(entry) for other in block.operations]
                time = max(map(self.longest_loop, nested), default=0.0)
            self._loop_times[entry] = time
        return self._loop_times[entry]

    def has_unknown_duration(self, entry: OperationUses) -> bool:
        """Whether an operation contains loops that run until a condition is met."""
        if entry not in self._has_unknown_duration:
            nested = (other for block, _ in self.nested_blocks(entry) for other in block.operations)
            is_while = entry.name == "stablehlo.while"
            self._has_unknown_duration[entry] = (is_while and trip_count(entry) is None) or any(
                map(self.has_unknown_duration, nested)
            )
        return self._has_unknown_duration[entry]

    def nested_blocks(self, entry: OperationUses) -> list[tuple[BlockUses, float]]:
        """The code of loops, branches and functions, and how often it is executed."""
        if entry not in self._nested_blocks:
            name, callee = entry.name, reader.called_function(entry.operation)
            blocks, repetitions = [], 1.0
            if name == "stablehlo.while":
                count = trip_count(entry)
                blocks, repetitions = entry.nested_blocks, ASSUMED_ITERATIONS.value if count is None else count
            elif name in ("stablehlo.case", "stablehlo.if"):
                blocks, repetitions = entry.nested_blocks, 1 / len(entry.nested_blocks)
            elif callee is not None:
                blocks = [self._uses_of_function(callee)]
            self._nested_blocks[entry] = [(block, repetitions) for block in blocks]
        return self._nested_blocks[entry]

    def loops(self, entries: Sequence[OperationUses], outputs: Collection) -> Loops:
        """The loops for some operations; ``outputs`` are the values that others need."""
        evaluation = _Evaluation(self, entries, outputs)
        for entry in entries:
            evaluation.visit(entry)
        evaluation.finish()
        return evaluation.loops

    def loops_of_operation(self, entry: OperationUses, is_in_order: bool = False) -> Loops:
        """The loops within an operation.

        Several threads may be able to execute the iterations of a ``stablehlo.while`` at the same time, unless it is
        known that they have to be executed ``in_order``.
        """
        loops, time = Loops(self.costs), self.time(entry)
        name, callee = entry.name, reader.called_function(entry.operation)
        if callee is not None:
            if callee not in self._loops_of_functions:
                self._loops_of_functions[callee] = self._loops_of_block(self._uses_of_function(callee))
            return self._loops_of_functions[callee]
        blocks = self.nested_blocks(entry)
        for block, repetitions in blocks:
            loops.include(self._loops_of_block(block), repetitions, 0)
        is_loop = name == "stablehlo.while"
        may_be_parallel = is_loop and not is_in_order and trip_count(entry) is not None
        if not blocks or (may_be_parallel and time >= self.costs.minimum_loop_time):
            loops.time = loops.short_time = loops.long_count = 0
            loops.add(time)
        if is_loop:
            _, (body, repetitions) = blocks
            for argument, returned in zip(body.arguments, body.returned_values):
                accessed_bytes = _accessed_bytes(argument)
                loops.peak_bytes += accessed_bytes
                if returned != argument:
                    loops.handed_on_bytes += accessed_bytes * repetitions
            loops.iteration_bytes = max(loops.iteration_bytes, loops.peak_bytes)
        return loops

    def _loops_of_block(self, block: BlockUses) -> Loops:
        return self.loops(block.operations[:-1], block.returned_values)


class _Evaluation:
    """Imitates how the operations of a block are executed."""

    def __init__(self, estimates: ExecutionEstimates, entries: Sequence[OperationUses], outputs: Collection):
        self.estimates, self.loops = estimates, Loops(estimates.costs)
        self.outputs = dict.fromkeys(outputs)  # a set that keeps the order
        self.shared = estimates.sharing.find(entries, outputs)
        self.deferred: dict = {}  # value -> the operation that computes it
        self.origins: dict = {}  # view of an array in memory -> the array
        # How many operations will read an array.  Those that are deferred have not done so yet.
        self.remaining = Counter(value for entry in entries for value in entry.used_values)
        self.remaining.update(self.outputs.keys())
        self.stored: dict = {}  # temporary array -> size in bytes
        self.live_bytes = 0

    def visit(self, entry: OperationUses) -> None:
        name = entry.name
        if name == "stablehlo.constant":
            return
        if name in VIEWS:
            self._visit_view(entry, name)
        elif is_deferred(entry.operation) and not (name == "stablehlo.concatenate" and self._has_deferred(entry)):
            if name == "stablehlo.gather":
                self._store(entry.used_values)
            self.deferred.update(dict.fromkeys(entry.results, entry))
        else:
            self._execute(entry)

    def _has_deferred(self, entry: OperationUses) -> bool:
        """Whether operands have to be computed first."""
        return any(value in self.deferred for value in entry.used_values)

    def _visit_view(self, view: OperationUses, name: str) -> None:
        (result,), array = view.results, view.operands[0]
        repeats_elements = name == "stablehlo.broadcast_in_dim" and reader.size_of(result) > reader.size_of(array)
        if array in self.deferred and (repeats_elements or array in self.shared.stored):
            self._store([array])
        if array in self.deferred:
            self.deferred[result] = view
        else:
            self.origins[result] = origin = self.origins.get(array, array)
            self.remaining[origin] += self.remaining[result]
            self._finish_reading([array])

    def _execute(self, entry: OperationUses) -> None:
        """An operation with loops of its own, which can evaluate its operands as long as nobody else needs them."""
        nested = self.estimates.loops_of_operation(entry)
        needed = [value for value in entry.used_values if value in self.deferred]
        is_compound = bool(self.estimates.nested_blocks(entry))
        if is_compound:
            self._store(needed)
            is_loop = entry.name == "stablehlo.while"
            variables = {self.origins.get(value, value) for value in entry.operands} if is_loop else ()
            other_bytes = self.live_bytes - sum(self.stored.get(value, 0) for value in variables)
            self.loops.include(nested, 1, other_bytes)
        else:
            self._store([value for value in needed if value in self.shared.stored])
        self._finish_reading(entry.used_values)
        if not is_compound:
            self.loops.add(nested.time + sum(map(self._evaluate, needed)))
        self._allocate(entry.results)

    def finish(self) -> None:
        """Compute what is needed afterwards: arrays of equal shape in the same loop."""
        times: dict[tuple, float] = defaultdict(float)
        for value in self.outputs:
            if value in self.deferred:
                times[reader.tensor_type(value)[0]] += self._evaluate(value)
        for time in times.values():
            self.loops.add(time)

    def _store(self, values: Iterable) -> None:
        for value in values:
            if value in self.deferred:
                self.loops.add(self._evaluate(value))

    def _evaluate(self, value) -> float:
        """Compute a value and everything it depends on in one loop; returns the duration."""
        time, pending, evaluated = 0.0, [value], {}
        while pending:
            value = pending.pop()
            entry = self.deferred.get(value)
            if entry is not None and value not in evaluated:
                time += self.estimates.time(entry)
                evaluated[value] = entry
                pending += entry.used_values
        for value, entry in evaluated.items():
            is_repeated = value not in self.shared.stored and self.shared.counts.get(value, 0) > 1
            if not is_repeated or self.remaining[value] == 0:
                del self.deferred[value]
                self._finish_reading(entry.used_values)
        self._allocate(value for value in evaluated if value in self.shared.stored)
        return time

    def _finish_reading(self, values: Iterable) -> None:
        for value in values:
            origin = self.origins.get(value, value)
            self.remaining[origin] -= 1
            if self.remaining[origin] == 0:
                self.live_bytes -= self.stored.pop(origin, 0)

    def _allocate(self, values: Iterable) -> None:
        for value in values:
            if self.remaining[value] > 0 and value not in self.outputs and not reader.is_token(value):
                self.stored[value] = byte_size = reader.byte_size(value)
                self.live_bytes += byte_size
                self.loops.stored_bytes += byte_size
        self.loops.peak_bytes = max(self.loops.peak_bytes, self.live_bytes)


def _accessed_bytes(array) -> int:
    """How much of an array an iteration of a loop accesses at most: often only a row for the current time."""
    accessed, size = 0, reader.byte_size(array)
    for use in array.uses:
        operation, is_array = use.owner, use.operand_number == 0
        if is_array and operation.name in READING_WINDOWS:
            accessed += reader.byte_size(operation.results[0])
        elif is_array and operation.name in REPLACING_WINDOWS:
            accessed += reader.byte_size(operation.operands[REPLACING_WINDOWS[operation.name]])
            accessed += _accessed_bytes(operation.results[0])
        elif not operation.name.endswith(".return"):
            return size
    return min(accessed, size)


# -- loops with a known number of iterations ---------------------------------------------


def trip_count(loop: OperationUses) -> int | None:
    """Number of iterations if the loop counts from one constant to another."""
    condition, body = loop.nested_blocks
    comparison = definition(condition, condition.returned_values[0])
    if comparison is None or reader.operation_name(comparison) != "stablehlo.compare":
        return None
    counter, limit = comparison.operands
    if counter not in condition.arguments or reader.enum_attribute(comparison, "comparison_direction") != "LT":
        return None
    position = condition.arguments.index(counter)
    increment = definition(body, body.returned_values[position])
    if increment is None or reader.operation_name(increment) != "stablehlo.add":
        return None
    steps = [value for value in increment.operands if value != body.arguments[position]]
    if len(steps) != 1:
        return None
    numbers = [reader.scalar_constant(value) for value in (loop.operands[position], limit, steps[0])]
    if None in numbers or numbers[2] <= 0:
        return None
    first, last, step = numbers
    return max(0, math.ceil((last - first) / step))


def definition(block: BlockUses, value):
    """The operation of a block that computes a value, if there is one."""
    return None if value not in block.defined or isinstance(value, ir.BlockArgument) else value.owner
