"""``jax.shard_map`` and communication between devices, whose place is taken by threads.

A function that is distributed over devices is executed by a team of threads,
one for each device.  They can read the memory of each other, so communication
merely requires that they wait for each other at the right moments.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Index, Value
from ..parallel import CACHE_LINE_BYTES
from ..registry import lowers
from ..tensors import (
    BufferTensor,
    ScalarTensor,
    Storage,
    Tensor,
    element_count,
    range_view,
    row_major_strides,
    slice_view,
)
from .control_flow import lower_identity
from .data_movement import index_to_element
from .elementwise import converted
from .reductions import Reducer

BARRIER_BYTES = 2 * CACHE_LINE_BYTES


def table_entry(lowering, table: Sequence[int], index: Index) -> Index:
    """An entry of a table that is known at compile time."""
    if isinstance(index, int):
        return table[index]
    builder = lowering.builder
    step = table[1] - table[0]
    if all(entry == table[0] + position * step for position, entry in enumerate(table)):
        return builder.index_add(builder.index_multiply(index, step), table[0])
    pointer = lowering.module.constant_data(np.array(table, np.int64))
    return builder.load("i64", builder.element_pointer(pointer, "i64", index), 8)


class DeviceGrid:
    """Devices that are arranged along the axes of a mesh; every member of a team represents one of them."""

    def __init__(self, lowering, axis_sizes: dict[str, int], manual_axes: Sequence[str]):
        """Only the ``manual_axes`` count.  Others are a hint how to distribute the work, which is not needed here."""
        self.lowering = lowering
        self.axis_sizes = {axis: size for axis, size in axis_sizes.items() if axis in manual_axes}
        self.device_count = element_count(list(self.axis_sizes.values()))
        # Position of every device along each of the axes.
        indices = np.unravel_index(np.arange(self.device_count), tuple(self.axis_sizes.values()))
        self.positions = dict(zip(self.axis_sizes, indices))
        strides = dict(zip(axis_sizes, row_major_strides(list(axis_sizes.values()))))
        self.device_numbers = self._combined(self.axis_sizes, strides).tolist()

    def _combined(self, axes: Iterable[str], strides: dict[str, int]) -> np.ndarray:
        return sum((self.positions[axis] * strides[axis] for axis in axes), np.zeros(self.device_count, np.int64))

    def _entry(self, table: np.ndarray) -> Index:
        """The entry for the current device."""
        return table_entry(self.lowering, table.tolist(), self.lowering.parallel.team.member)

    def part(self, tensor: Tensor, divided_by: Sequence[Sequence[str]], shape: Sequence[int]) -> Tensor:
        """The part of an array that belongs to the current device; some axes of the mesh divide each dimension."""
        starts = []
        for axes, size in zip(divided_by, shape):
            axes = [axis for axis in axes if axis in self.axis_sizes]
            strides = dict(zip(axes, row_major_strides([self.axis_sizes[axis] for axis in axes])))
            starts.append(self._entry(size * self._combined(axes, strides)))
        return slice_view(self.lowering.builder, tensor, starts, shape, [1] * len(shape))

    def store(self, results: Iterable[tuple[Tensor, BufferTensor, Sequence[Sequence[str]]]]) -> None:
        """Copy results of the current device to their places in whole arrays."""
        lowering, builder = self.lowering, self.lowering.builder
        assignments = []
        for tensor, whole, divided_by in results:
            target = self.part(whole, divided_by, tensor.shape)
            # Devices that only differ along other axes have the same result.  The first of them stores it.
            other_axes = self.axis_sizes.keys() - {axis for axes in divided_by for axis in axes}
            distance = self._entry(self._combined(other_axes, dict.fromkeys(other_axes, 1)))
            if isinstance(distance, int):
                assignments.append((tensor, target))
            else:
                copy = lowering.quickly_readable(tensor), target
                builder.when(builder.icmp("eq", distance, 0), functools.partial(lowering.evaluate, [copy]))
        lowering.assign(assignments)


@lowers("sdy.manual_computation")
def lower_manual_computation(lowering, entry) -> None:
    """``jax.shard_map``: every device executes the same code for its own part of the arrays."""
    operation, parallel = entry.operation, lowering.parallel
    (block,) = entry.nested_blocks
    in_shardings, out_shardings = (reader.shardings(operation, name) for name in ("in_shardings", "out_shardings"))
    axis_sizes = lowering.meshes[reader.mesh_of_computation(operation)]
    grid = DeviceGrid(lowering, axis_sizes, reader.quoted_strings(operation, "manual_axes"))
    operands = [None if reader.is_token(value) else lowering.random_access(value) for value in operation.operands]
    results: list[BufferTensor | None] = [
        None if reader.is_token(value) else lowering.allocate(*reader.tensor_type(value)) for value in operation.results
    ]

    def run_device(member: Index) -> None:
        enclosing_device = parallel.device
        number = table_entry(lowering, grid.device_numbers, member)
        parallel.device = lowering.builder.index_add(enclosing_device, number)
        parallel.team.devices = grid.device_numbers
        parallel.team.is_inseparable = grid.device_count > 1
        arguments = [
            operand and grid.part(operand, divided_by, reader.tensor_type(value)[0])
            for value, operand, (_, divided_by) in zip(block.arguments, operands, in_shardings)
        ]
        lowering.lower_block(block, arguments, store_results)
        parallel.device = enclosing_device

    def store_results(tensors: Sequence[Tensor]) -> None:
        places = [divided_by for _, divided_by in out_shardings]
        grid.store((tensor, whole, divided_by) for tensor, whole, divided_by in zip(tensors, results, places) if whole)

    parallel.for_chunks(grid.device_count, run_device, math.inf)
    lowering.bind_results(entry, results)


@lowers("stablehlo.partition_id")
def lower_partition_id(lowering, entry) -> None:
    element_type = reader.tensor_type(entry.results[0])[1]
    lowering.bind_results(
        entry, [ScalarTensor(element_type, index_to_element(lowering.builder, lowering.parallel.device, element_type))]
    )


@lowers("stablehlo.replica_id")
def lower_replica_id(lowering, entry) -> None:
    element_type = reader.tensor_type(entry.results[0])[1]
    lowering.bind_results(entry, [lowering.uniform((), element_type, lowering.constant_element(0, element_type))])


class Group:
    """Devices that exchange data, from the point of view of one of them.

    The shared memory of a group consists of a barrier, one slot for every
    device and another one for a common result.  A slot can hold a pointer or a
    few numbers.
    """

    def __init__(self, lowering, groups: Sequence[Sequence[int]]):
        """``groups`` lists the numbers of the devices of all groups."""
        self.lowering = lowering
        team = lowering.parallel.team
        numbers, positions = {}, {}
        for number, devices in enumerate(group for group in groups if not set(group).isdisjoint(team.devices)):
            for position, device in enumerate(devices):
                numbers[device], positions[device] = number, position
        if set(numbers) != set(team.devices):
            raise NotImplementedError("communication along axes of an enclosing shard_map is not supported")
        self.size = len(groups[0])
        self.position = table_entry(lowering, [positions[device] for device in team.devices], team.member)
        if self.size > 1:
            group_bytes = BARRIER_BYTES + (self.size + 1) * CACHE_LINE_BYTES
            first_group = team.shared_offset(str(groups), len(set(numbers.values())) * group_bytes)
            own_group = table_entry(lowering, [numbers[device] for device in team.devices], team.member)
            offset = lowering.builder.index_add(lowering.builder.index_multiply(own_group, group_bytes), first_group)
            self._barrier = lowering.builder.element_pointer(team.shared_memory, "i8", offset)

    def slot(self, position: Index) -> Value:
        builder = self.lowering.builder
        offset = builder.index_add(builder.index_multiply(position, CACHE_LINE_BYTES), BARRIER_BYTES)
        return builder.element_pointer(self._barrier, "i8", offset)

    def wait(self) -> None:
        """Continue when all devices of the group have arrived here."""
        size = self.lowering.builder.index_as_value(self.size)
        self.lowering.parallel.call_runtime("jax_llvm_wait_for_team", [self._barrier, size])

    def publish(self, tensor: Tensor, word: int = 0) -> list[BufferTensor]:
        """Exchange arrays: returns those of all devices, which remain valid until the next ``wait``.

        ``word`` is the part of the slots to use.  It has to be another one if
        some of the devices may not have read the slots since the last ``wait``.
        """
        builder = self.lowering.builder
        own = self.lowering.materialize(tensor)
        pointer = builder.element_pointer(self.slot(self.position), "ptr", word)
        builder.store(own.pointer_to(builder, own.offset), pointer, 8)
        self.wait()
        pointers = [
            builder.load("ptr", builder.element_pointer(self.slot(position), "ptr", word), 8)
            for position in range(self.size)
        ]
        return [
            BufferTensor(Storage(pointer, 0), own.shape, own.element_type, 0, own.strides, writable=False)
            for pointer in pointers
        ]

    def reduce(self, tensor: Tensor, reducer: Reducer) -> Tensor:
        """Combine the arrays of all devices element by element."""
        if tensor.size * tensor.element_type.byte_size <= CACHE_LINE_BYTES:
            return self._reduce_few_elements(tensor, reducer)
        builder, size = self.lowering.builder, tensor.size
        tensor = self.lowering.packed(tensor)
        tensor.retain()
        parts = self.publish(self.lowering.reshaped(tensor, (size,)))
        result = self.lowering.allocate(tensor.shape, tensor.element_type)
        total = self.lowering.reshaped(result, (size,))
        # Every device combines a part of the elements and then fetches the other parts.
        bounds = [position * size // self.size for position in range(self.size + 1)]
        start, end = (table_entry(self.lowering, table, self.position) for table in (bounds[:-1], bounds[1:]))
        builder.loop_nest(
            [builder.index_subtract(end, start)], functools.partial(self.combine, parts, total, reducer), [start]
        )
        for position, whole in enumerate(self.publish(total, word=1)):
            start, end = bounds[position : position + 2]
            pair = tuple(range_view(builder, tensor, 0, start, end - start) for tensor in (whole, total))
            is_missing = builder.icmp("ne", self.position, position)
            builder.when(is_missing, lambda pair=pair: self.lowering.evaluate([pair]))
        self.wait()
        tensor.release()
        return result

    def combine(self, parts: Sequence[Tensor], total: BufferTensor, reducer: Reducer, indices: list) -> None:
        accumulator = reducer.accumulator()
        first, *others = [part.element(self.lowering.builder, indices) for part in parts]
        accumulator.set([first])
        for element in others:
            accumulator.combine([element])
        total.store(self.lowering.builder, accumulator.get()[0], indices)

    def _reduce_few_elements(self, tensor: Tensor, reducer: Reducer) -> Tensor:
        """The device that arrives last does all the work, so that it is sufficient to wait once."""
        lowering, builder = self.lowering, self.lowering.builder
        *parts, total = [
            BufferTensor(Storage(self.slot(position), 0), tensor.shape, tensor.element_type)
            for position in (*range(self.size), self.size)
        ]
        own = BufferTensor(Storage(self.slot(self.position), 0), tensor.shape, tensor.element_type)
        lowering.evaluate([(tensor, own)])
        size = builder.index_as_value(self.size)
        arrived_last = lowering.parallel.call_runtime("jax_llvm_arrive", [self._barrier, size], "i32")

        def combine_all() -> None:
            builder.loop_nest(tensor.shape, functools.partial(self.combine, parts, total, reducer))
            lowering.parallel.call_runtime("jax_llvm_open_barrier", [self._barrier])

        builder.when(builder.icmp("ne", arrived_last, 0), combine_all)
        return lowering.copy(total) if tensor.rank else ScalarTensor(tensor.element_type, total.element(builder, []))


def _lowers_communication(name: str) -> Callable:
    """Decorator like ``lowers``, for operations during which devices access the memory of each other."""

    def register(lower: Callable) -> Callable:
        @lowers(name)
        @functools.wraps(lower)
        def lower_in_one_piece(lowering, entry) -> None:
            with lowering.builder.indivisible():
                lower(lowering, entry)

        return lower_in_one_piece

    return register


def _group_of(lowering, entry) -> Group:
    return Group(lowering, reader.device_groups(entry.operation, "replica_groups", lowering.meshes))


def _part_along(builder: FunctionBuilder, tensor: Tensor, dimension: int, number: Index, count: int) -> Tensor:
    """One of ``count`` equal parts of a tensor."""
    size = tensor.shape[dimension] // count
    return range_view(builder, tensor, dimension, builder.index_multiply(number, size), size)


@_lowers_communication("stablehlo.all_reduce")
def lower_all_reduce(lowering, entry) -> None:
    group = _group_of(lowering, entry)
    if group.size == 1:
        lower_identity(lowering, entry)
        return
    results = []
    for tensor in lowering.fusable(*entry.operands):
        reducer = Reducer.of_region(lowering, entry, 0, [tensor.element_type])
        total = group.reduce(converted(tensor, *reducer.element_types), reducer)
        results.append(converted(total, tensor.element_type))
    lowering.bind_results(entry, results)


@_lowers_communication("stablehlo.reduce_scatter")
def lower_reduce_scatter(lowering, entry) -> None:
    """Every device receives a part of the sum."""
    group, builder = _group_of(lowering, entry), lowering.builder
    if group.size == 1:
        lower_identity(lowering, entry)
        return
    dimension = reader.integer_attribute(entry.operation, "scatter_dimension")
    results = []
    for tensor in lowering.fusable(*entry.operands):
        reducer = Reducer.of_region(lowering, entry, 0, [tensor.element_type])
        arrays = group.publish(converted(tensor, *reducer.element_types))
        parts = [_part_along(builder, array, dimension, group.position, group.size) for array in arrays]
        total = lowering.allocate(parts[0].shape, *reducer.element_types)
        builder.loop_nest(total.shape, functools.partial(group.combine, parts, total, reducer))
        group.wait()
        results.append(converted(total, tensor.element_type))
    lowering.bind_results(entry, results)


@_lowers_communication("stablehlo.all_gather")
def lower_all_gather(lowering, entry) -> None:
    group, builder = _group_of(lowering, entry), lowering.builder
    if group.size == 1:
        lower_identity(lowering, entry)
        return
    dimension = reader.integer_attribute(entry.operation, "all_gather_dim")
    results = []
    for tensor, value in zip(lowering.fusable(*entry.operands), entry.results):
        results.append(lowering.allocate(*reader.tensor_type(value)))
        for position, part in enumerate(group.publish(tensor)):
            lowering.evaluate([(part, _part_along(builder, results[-1], dimension, position, group.size))])
        group.wait()
    lowering.bind_results(entry, results)


@_lowers_communication("stablehlo.all_to_all")
def lower_all_to_all(lowering, entry) -> None:
    """Device i receives the i-th part of the array of every device."""
    group, builder = _group_of(lowering, entry), lowering.builder
    if group.size == 1:
        lower_identity(lowering, entry)
        return
    split, concatenated = (
        reader.integer_attribute(entry.operation, name) for name in ("split_dimension", "concat_dimension")
    )
    results = []
    for tensor, value in zip(lowering.fusable(*entry.operands), entry.results):
        results.append(lowering.allocate(*reader.tensor_type(value)))
        for position, whole in enumerate(group.publish(tensor)):
            source = _part_along(builder, whole, split, group.position, group.size)
            lowering.evaluate([(source, _part_along(builder, results[-1], concatenated, position, group.size))])
        group.wait()
    lowering.bind_results(entry, results)


@_lowers_communication("stablehlo.collective_broadcast")
def lower_collective_broadcast(lowering, entry) -> None:
    """The first device of a group sends its data to the others."""
    group = _group_of(lowering, entry)
    if group.size == 1:
        lower_identity(lowering, entry)
        return
    (tensor,) = lowering.fusable(*entry.operands)
    result = lowering.copy(group.publish(tensor)[0])
    group.wait()
    lowering.bind_results(entry, [result])


@_lowers_communication("stablehlo.collective_permute")
def lower_collective_permute(lowering, entry) -> None:
    """Devices to which nobody sends data receive zeros."""
    builder, team = lowering.builder, lowering.parallel.team
    pairs = reader.integer_matrix(entry.operation, "source_target_pairs").tolist()
    group = Group(lowering, [team.devices])
    sources = {target: source for source, target in pairs if target in team.devices}
    if not set(sources.values()) <= set(team.devices):
        raise NotImplementedError("communication along axes of an enclosing shard_map is not supported")
    shape, element_type = reader.tensor_type(entry.results[0])
    zeros = lowering.uniform(shape, element_type, lowering.constant_element(0, element_type))
    if group.size == 1:
        if sources:
            lower_identity(lowering, entry)
        else:
            lowering.bind_results(entry, [zeros])
        return
    (tensor,) = lowering.fusable(*entry.operands)
    result = lowering.allocate(shape, element_type)
    received = [team.devices.index(sources[device]) if device in sources else -1 for device in team.devices]
    source = table_entry(lowering, received, group.position)
    own = group.publish(tensor)[0]
    pointer = builder.load("ptr", group.slot(builder.index_clamp(source, 0, group.size - 1)), 8)
    sent = BufferTensor(Storage(pointer, 0), own.shape, element_type, 0, own.strides, writable=False)
    is_received = builder.icmp("sge", builder.index_as_value(source), 0)
    lowering.region_depth += 1
    builder.when(is_received, lambda: lowering.evaluate([(sent, result)]), lambda: lowering.evaluate([(zeros, result)]))
    lowering.region_depth -= 1
    group.wait()
    lowering.bind_results(entry, [result])
