"""Loops.

Several threads can work on a loop if its iterations are independent of each
other, or if it can be divided into parts for different elements of a batch.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Sequence
from functools import partial

import numpy as np

from ...constants import constant
from ...element_types import IDENTITY_ELEMENTS
from .. import independent_iterations
from .. import mlir_reader as reader
from ..analysis import FOREIGN_CALL, BlockUses, is_unchanged
from ..execution_estimates import trip_count
from ..independent_iterations import IndependentIterations, constant_step
from ..ir_builder import Index, Value
from ..parallel import CHEAP_PARTIAL_RESULTS, UnsafeParallelLoop, combination_time
from ..registry import lowers
from ..tensors import (
    STACK_ARRAY_LIMIT,
    BufferTensor,
    ScalarTensor,
    Storage,
    Tensor,
    load_element,
    read_only,
    resolved,
    store_element,
)
from .batches import lower_split_region
from .data_movement import index_to_element
from .reductions import combine_partial_results, part_of_first_dimension

# Loops with independent iterations are only split along a batch if this is estimated to take less than this part of the
# time, because the threads need fewer cache lines in common if they work on different iterations.
CLEARLY_FASTER = constant(
    "loops.clearly_faster", 0.8, (0, 1), "of the time of parallel iterations that a division of the batch may take"
)


@lowers("stablehlo.while")
def lower_while(lowering, entry) -> None:
    effects = lowering.functions.effects(entry)
    may_be_parallel = lowering.parallel.thread_count > 1 and effects <= {FOREIGN_CALL}
    distribution = _distribute_iterations(lowering, entry) if may_be_parallel else None
    split_loop = None
    if not effects:
        time_limit = CLEARLY_FASTER.value * distribution.time if distribution else math.inf
        split_loop = lowering.batch_splitter.split_loop(lowering.scope.uses, entry, time_limit)
    if split_loop is not None:
        lower_split_region(lowering, split_loop)
    elif distribution is not None:
        count, chunk_count = distribution.iterations.count, distribution.chunk_count
        lowering.report_loop(entry, f"{count} independent iterations in {chunk_count} parallel chunks")
        _lower_in_any_order(lowering, entry, distribution)
    else:
        lowering.report_loop(entry, "one iteration after the other")
        _lower_in_order(lowering, entry)


# -- one iteration after the other -----------------------------------------------------------


class LoopVariables:
    """Values that a loop hands on from one iteration to the next.

    Scalars are kept in stack slots (registers after optimization).  Arrays
    are updated in place.  If this is impossible, small ones are copied, but
    larger ones are not: stack slots contain their current addresses, so that
    the next value can stay in the place where the body has stored it:

    * the place of another array whose value is not needed any more, for example
      if the last two values of an array are handed on, or
    * a second place, so that the array alternates between both.
    """

    def __init__(self, lowering, body: BlockUses):
        self.lowering = lowering
        self.scalars: dict[int, tuple] = {}  # position -> element type and stack slot
        self._places: dict[int, list[Storage]] = {}  # all memory that an array uses in some iteration
        self._addresses: dict[int, Value] = {}  # stack slots with the current addresses of larger arrays
        self._arrays: dict[int, BufferTensor] = {}  # their values at the start of an iteration
        self._second_places: dict[int, BufferTensor] = {}  # next values that alternate between two places
        self._different_places: list[Value] = []  # addresses of arrays in the current iteration
        self._handed_on: dict[int, int] = {}  # position of an array -> where the body returns the same value
        arguments = {value: position for position, value in enumerate(body.arguments)}
        returned = Counter(body.returned_values)
        for position, value in enumerate(body.returned_values):
            if value in arguments:
                self._handed_on[arguments[value]] = position
            elif returned[value] == 1:
                lowering.scope.destinations[value] = partial(self._destination, position)

    def add_array(self, position: int, array: BufferTensor) -> None:
        array.storage.pin()
        self._arrays[position], self._places[position] = array, [array.storage]
        if array.storage.byte_size > STACK_ARRAY_LIMIT.value:
            self._addresses[position] = self.lowering.builder.variable(8)
            self.lowering.builder.store(array.storage.pointer, self._addresses[position], 8)

    def tensors(self) -> dict[int, Tensor]:
        """The current values."""
        builder = self.lowering.builder
        self._second_places, self._different_places = {}, []
        for position, array in self._arrays.items():
            storage = array.storage
            if position in self._addresses:
                address = builder.load("ptr", self._addresses[position], 8)
                self._add_place(address)
                storage = Storage(address, storage.byte_size, shared_by=storage.shared_by)
            self._arrays[position] = BufferTensor(storage, array.shape, array.element_type)
        scalars = {
            position: ScalarTensor(element_type, load_element(builder, element_type, slot))
            for position, (element_type, slot) in self.scalars.items()
        }
        return {**scalars, **self._arrays}

    def update(self, tensors: Sequence[Tensor]) -> None:
        """Take over the values that the body of the loop returns."""
        origins = self._values_in_place(tensors)  # position -> array whose current place contains the next value
        heirs = {origin: position for position, origin in origins.items()}
        assignments, may_alternate = [], {}
        for position, array in self._arrays.items():
            if position in self._second_places:
                assignments.append((tensors[position], self._second_places[position]))
            elif position not in origins:
                origins[position] = _last(heirs, position)
                destination = BufferTensor(self._arrays[origins[position]].storage, array.shape, array.element_type)
                assignments.append((tensors[position], destination))
                if origins[position] == position and position in self._addresses:
                    may_alternate[destination.storage] = position
        self.lowering.assign(
            assignments, lambda destination: self._second_place(may_alternate.get(destination.storage))
        )
        self._store_addresses(origins)
        for position, (element_type, slot) in self.scalars.items():
            builder = self.lowering.builder
            store_element(builder, element_type, tensors[position].element(builder, []), slot)

    def _values_in_place(self, tensors: Sequence[Tensor]) -> dict[int, int]:
        """Which of the next values already are in the current place of an array (perhaps another one)."""
        movable = self._addresses.keys() - self._second_places  # the others only use their own two places
        owners = {self._arrays[position].storage: position for position in movable}
        origins: dict[int, int] = {}
        for position in movable:
            source = resolved(tensors[position])
            if isinstance(source, BufferTensor) and source.covers_storage() and source.storage in owners:
                origins[position] = owners.pop(source.storage)
        return origins

    def _store_addresses(self, origins: dict[int, int]) -> None:
        builder = self.lowering.builder
        for position, address in self._addresses.items():
            if position in self._second_places:
                builder.store(self._second_places[position].storage.pointer, address, 8)
                continue
            origin = origins[position]
            if origin != position:
                builder.store(self._arrays[origin].storage.pointer, address, 8)
            while origin != position:  # arrays that exchange their places keep the memory of all of them
                self._places[position].append(self._places[origin][0])
                self._places[origin][0].pin()
                origin = origins[origin]

    def _destination(self, position: int, replaceable: Collection[Storage]) -> BufferTensor | None:
        """Where the body should store the next value, so that it need not be copied at the end."""
        last = _last(self._handed_on, position)
        if position not in self._addresses or last not in self._addresses:
            return None
        array, storage = self._arrays[position], self._arrays[last].storage
        if storage.is_unused or storage in replaceable:
            return BufferTensor(storage, array.shape, array.element_type)
        return self._second_place(position) if last == position else None

    def _second_place(self, position: int | None) -> BufferTensor | None:
        if position is None:
            return None
        builder, array, places = self.lowering.builder, self._arrays[position], self._places[position]
        byte_size = array.storage.byte_size
        if len(places) == 1:
            places.append(self.lowering.memory.allocate(byte_size, is_new=True))
            places[1].pin()
        is_first = builder.icmp("eq", array.storage.pointer, places[0].pointer)
        pointer = builder.select(is_first, places[1].pointer, places[0].pointer)
        self._add_place(pointer)
        self._second_places[position] = BufferTensor(Storage(pointer, byte_size), array.shape, array.element_type)
        return self._second_places[position]

    def _add_place(self, address: Value) -> None:
        self.lowering.builder.declare_distinct(address, self._different_places)
        self._different_places.append(address)

    def finish(self) -> dict[int, Tensor]:
        """The values after the last iteration.  Their memory can be used again after ``release``."""
        final = self.tensors()
        for position, places in self._places.items():
            array, storage = self._arrays[position], places[0]
            if len(places) > 1:
                storage = Storage(array.storage.pointer, array.storage.byte_size, partial(_unpin_all, places), places)
                storage.pin()
                builder = self.lowering.builder
                aliases = [builder.original_pointer(alias.pointer) for alias in storage.aliases]
                builder.declare_aliases(storage.pointer, aliases)
            final[position] = self._arrays[position] = BufferTensor(storage, array.shape, array.element_type)
        return final

    def release(self) -> None:
        for array in self._arrays.values():
            array.storage.unpin()


def _unpin_all(storages: Sequence[Storage], _) -> None:
    for storage in storages:
        storage.unpin()


def _last(successors: dict[int, int], position: int) -> int:
    """The end of a chain."""
    while position in successors:
        position = successors[position]
    return position


def _lower_in_order(lowering, entry) -> None:
    operands = entry.operands
    changing = [position for position in range(len(operands)) if not _is_fixed(entry, position)]
    variables, array_positions = LoopVariables(lowering, entry.nested_blocks[1]), []
    for position in changing:
        shape, element_type = reader.tensor_type(operands[position])
        if shape:
            array_positions.append(position)
        else:
            initial_value = lowering.scalar(operands[position])
            variables.scalars[position] = element_type, lowering.scalar_slot(element_type, initial_value)
    for position, array in _writable_arrays(lowering, entry, array_positions).items():
        variables.add_array(position, array)
    fixed = _fixed_values(lowering, entry)
    _release_initial_values(lowering, entry, changing)

    def loop_state(tensors: dict[int, Tensor]) -> list[Tensor | None]:
        current = fixed | tensors
        return [current[position] for position in range(len(operands))]

    def emit_condition() -> Value:
        results = []
        arguments = [tensor and read_only(tensor) for tensor in loop_state(variables.tensors())]
        lowering.lower_region(entry, 0, arguments, lambda tensors: results.append(tensors[0].value))
        return results[0]

    def run_iteration() -> None:
        current = loop_state(variables.tensors())
        _declare_ranges_of_counters(lowering, entry, current)
        lowering.lower_region(entry, 1, current, variables.update)

    lowering.builder.while_loop(emit_condition, run_iteration, is_counted=trip_count(entry) is not None)
    lowering.bind_results(entry, loop_state(variables.finish()))
    variables.release()


def _declare_ranges_of_counters(lowering, entry, current: Sequence[Tensor | None]) -> None:
    """Tell LLVM the limits of the integers that change by a constant in each iteration."""
    count = trip_count(entry)
    for position, tensor in enumerate(current):
        step = constant_step(entry.nested_blocks[1], position) if count else None
        first = reader.scalar_constant(entry.operands[position]) if step is not None else None
        if count and step is not None and first is not None and isinstance(tensor, ScalarTensor):
            last = first + step * (count - 1)
            possible = np.iinfo(tensor.element_type.dtype)
            if possible.min <= min(first, last) and max(first, last) <= possible.max:
                lowering.builder.declare_range(tensor.value, min(first, last), max(first, last))


def _is_fixed(entry, position: int) -> bool:
    """Whether all iterations hand on a value as it is."""
    return reader.is_token(entry.operands[position]) or is_unchanged(entry.nested_blocks[1], position)


def _fixed_values(lowering, entry) -> dict[int, Tensor | None]:
    """To be called after ``_writable_arrays``, which copies parts of arrays that the loop is going to overwrite."""
    return {
        position: None if reader.is_token(value) else lowering.random_access(value)
        for position, value in enumerate(entry.operands)
        if _is_fixed(entry, position)
    }


def _writable_arrays(lowering, entry, positions: Collection[int]) -> dict[int, BufferTensor]:
    """Memory with the initial values of arrays, which the loop may overwrite."""
    operands = entry.operands
    arrays, in_memory = {}, []
    for position in positions:
        value = operands[position]
        if isinstance(lowering.tensor(value), BufferTensor) and entry.uses_once(value):
            in_memory.append(position)
        else:
            arrays[position] = lowering.allocate_result(entry.results[position])
    lowering.assign([(lowering.tensor(operands[position]), array) for position, array in arrays.items()])
    _release_initial_values(lowering, entry, arrays)  # some of them may have to be calculated from the others
    for position in in_memory:
        arrays[position] = lowering.updatable(entry, operands[position])
    return {position: arrays[position] for position in positions}


def _release_initial_values(lowering, entry, positions: Collection[int]) -> None:
    """Let the body of a loop update arrays in place whose initial values are not needed any more."""
    operands = entry.operands
    needed = {value for position, value in enumerate(operands) if position not in positions}
    needed.update(entry.nested_captures)
    lowering.consume_early([operands[position] for position in positions if operands[position] not in needed])


# -- independent iterations -------------------------------------------------------------------


class Distribution:
    """Divides the iterations of a loop into chunks."""

    def __init__(self, lowering, entry, iterations: IndependentIterations, sequential_time: float):
        parallel, self.iterations, self.sequential_time = lowering.parallel, iterations, sequential_time
        is_uneven = lowering.analyses.estimates.has_unknown_duration(entry)
        wanted_chunks = parallel.chunk_count(sequential_time, is_uneven=is_uneven)
        partial_elements = sum(reader.size_of(entry.operands[position]) for position in iterations.reductions)
        if partial_elements <= CHEAP_PARTIAL_RESULTS.value:
            self.chunk_size = max(1, iterations.count // wanted_chunks)
        else:
            self.chunk_size = -(-iterations.count // min(wanted_chunks, parallel.thread_count))
        self.chunk_count = -(-iterations.count // self.chunk_size)
        rounds = math.ceil(self.chunk_count / parallel.thread_count)
        self.time = rounds * self.chunk_size * sequential_time / iterations.count
        self.time += combination_time(partial_elements, self.chunk_count)
        self.is_worthwhile = self.chunk_count > 1 and self.time < parallel.time_limit(sequential_time)


def _distribute_iterations(lowering, entry) -> Distribution | None:
    time = lowering.analyses.estimates.time(entry)
    if lowering.parallel.chunk_count(time) == 1 or entry.operation in lowering.sequential_loops:
        return None
    iterations = independent_iterations.recognize(lowering, entry)
    if iterations is None:
        return None
    distribution = Distribution(lowering, entry, iterations, time)
    return distribution if distribution.is_worthwhile else None


def _lower_in_any_order(lowering, entry, distribution: Distribution) -> None:
    """Let the threads execute the iterations of a loop."""
    operands, iterations = entry.operands, distribution.iterations
    chunk_size, chunk_count = distribution.chunk_size, distribution.chunk_count
    types = {position: reader.tensor_type(v) for position, v in enumerate(operands) if not reader.is_token(v)}
    first_numbers = {position: lowering.scalar(operands[position]) for position in iterations.steps}
    arrays = _writable_arrays(lowering, entry, [position for position, matters in iterations.arrays.items() if matters])
    fixed = _fixed_values(lowering, entry)
    initial_values = {position: lowering.random_access(operands[position]) for position in iterations.reductions}
    for position in iterations.arrays.keys() - arrays.keys():
        arrays[position] = lowering.allocate(*types[position])
    partial_results, final_values = {}, {}
    for position in iterations.reductions:
        shape, element_type = types[position]
        partial_results[position] = lowering.allocate([chunk_count, *shape], element_type)
    for position in iterations.final_values:
        final_values[position] = lowering.allocate(*types[position])
    pinned_arrays = [*arrays.values(), *partial_results.values(), *final_values.values()]
    for array in pinned_arrays:
        array.storage.pin()
    _release_initial_values(lowering, entry, iterations.arrays)
    shared_storages = {}
    for position, array in arrays.items():
        pointer, byte_size = array.storage.pointer, array.storage.byte_size
        shared_storages[position] = Storage(pointer, byte_size, None, [array.storage], shared_by=entry.operation)
        shared_storages[position].pin()

    def numbers(iteration: Index) -> dict[int, Tensor]:
        """The integers that change by a constant."""
        builder = lowering.builder
        current: dict[int, Tensor] = {}
        for position, step in iterations.steps.items():
            element_type = types[position][1]
            distance = index_to_element(builder, builder.index_multiply(iteration, step), element_type)
            current[position] = ScalarTensor(element_type, builder.binary("add", first_numbers[position], distance))
        return current

    def run_chunk(chunk: Index) -> None:
        builder, variables = lowering.builder, LoopVariables(lowering, entry.nested_blocks[1])
        for position in (*iterations.reductions, *iterations.final_values):
            shape, element_type = types[position]
            identity = IDENTITY_ELEMENTS[iterations.reductions.get(position, "stablehlo.add")](element_type)
            element = lowering.constant_element(identity, element_type)
            if shape:
                variables.add_array(position, lowering.copy(lowering.uniform(shape, element_type, element)))
            else:
                variables.scalars[position] = element_type, lowering.scalar_slot(element_type, element)
        first = builder.index_multiply(chunk, chunk_size)
        size: Index = chunk_size
        if iterations.count % chunk_size:
            size = builder.index_clamp(builder.index_subtract(iterations.count, first), 0, chunk_size)
            builder.declare_range(size, 0, chunk_size)

        def run_iteration(index: Index) -> None:
            iteration = builder.index_add(first, index)
            builder.assume(builder.icmp("ult", iteration, iterations.count))  # saves checks of array bounds
            builder.declare_range(iteration, 0, iterations.count - 1)
            current = fixed | variables.tensors() | numbers(iteration)
            for position, array in arrays.items():
                current[position] = BufferTensor(shared_storages[position], array.shape, array.element_type)
            arguments = [current[position] for position in range(len(operands))]
            _declare_ranges_of_counters(lowering, entry, arguments)
            lowering.lower_region(entry, 1, arguments, finish_iteration)

        def finish_iteration(tensors: Sequence[Tensor]) -> None:
            for position, storage in shared_storages.items():
                tensor = resolved(tensors[position])
                if not isinstance(tensor, BufferTensor) or tensor.storage is not storage:
                    raise UnsafeParallelLoop(entry.operation)  # this thread would overwrite the work of others
            variables.update(tensors)

        builder.loop(size, run_iteration, unroll=False)
        results = variables.finish()
        for position, partial_result in partial_results.items():
            lowering.evaluate([(results[position], part_of_first_dimension(builder, partial_result, chunk))])
        if final_values:
            assignments = [(results[position], final_value) for position, final_value in final_values.items()]
            is_last = builder.icmp("eq", chunk, chunk_count - 1)
            builder.when(is_last, lambda: lowering.assign(assignments))
        variables.release()

    lowering.parallel.for_chunks(chunk_count, run_chunk, distribution.sequential_time)
    results = fixed | numbers(iterations.count) | arrays | final_values
    for position, name in iterations.reductions.items():
        total = results[position] = lowering.copy(initial_values[position])
        combine_partial_results(lowering, total, partial_results[position], name)
    lowering.bind_results(entry, [results[position] for position in range(len(operands))])
    for array in pinned_arrays:
        array.storage.unpin()
