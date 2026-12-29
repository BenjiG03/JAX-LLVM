"""Executes operations in parts for different elements of a batch, on which several threads work at the same time."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import TypeGuard

from ...element_types import IDENTITY_ELEMENTS, INT64, ElementType
from .. import mlir_reader as reader
from ..ir_builder import Index
from ..parallel import CACHE_LINE_BYTES
from ..region_copies import SplitRegion
from ..registry import SPLIT_REGION, lowers
from ..tensors import BufferTensor, ScalarTensor, Storage, Tensor, range_view, read_only
from .data_movement import index_to_element
from .reductions import combine_partial_results, part_of_first_dimension


@lowers(SPLIT_REGION)
def lower_split_region(lowering, region: SplitRegion) -> None:
    _report(lowering, region)
    execution, part_count = _PartialExecution(lowering, region), region.partition.part_count
    if region.is_parallel:
        lowering.parallel.for_chunks(part_count, execution.run_part, region.time, region.exchanges_data)
    else:
        lowering.parallel.for_tiles(part_count, execution.run_part)
    execution.finish()


class _PartialExecution:
    """The parts of a region together with the arrays that they read and write.

    Each part works directly in its own section of the results, and of the
    arguments that nobody needs afterwards, provided that these sections are
    contiguous and that threads do not have to share cache lines.  Such arrays
    are called separable.  If the last two parts have some units in common, the
    last one uses extra memory instead, in order not to disturb the other one.
    """

    def __init__(self, lowering, region: SplitRegion):
        self.lowering, self.region, self.partition = lowering, region, region.partition
        self.alignment = CACHE_LINE_BYTES if region.is_parallel else 1  # of separable parts
        self.arguments = [_argument(lowering, value, dimension) for value, dimension in region.arguments]
        self.replaceable = self._replaceable_storages()
        for tensor in self.arguments:
            if tensor is not None:
                tensor.retain()
        self.separable = dict.fromkeys(self.replaceable)  # a set that keeps the order
        self.results = self._allocate_results()
        self.extra_memory: dict[Storage, Storage] = {}
        if self.partition.has_overlap:
            self._allocate_extra_memory()

    def _allocate_results(self) -> list[BufferTensor]:
        lowering, partition = self.lowering, self.partition
        results, available = [], list(self.replaceable)
        for result in self.region.results:
            shape, element_type = reader.tensor_type(result.value)
            if result.reducer:
                whole = lowering.allocate([partition.part_count, *shape], element_type)
            elif self._is_separable(shape, element_type, result.dimension):
                whole = lowering.allocate_result(result.value, _preferred(result.value, self.replaceable, available))
                self.separable[whole.storage] = None
            else:
                whole = lowering.allocate_result(result.value)
            whole.storage.pin()
            available = [storage for storage in available if storage is not whole.storage]
            results.append(whole)
        return results

    def _replaceable_storages(self) -> dict[Storage, object]:
        """Memory of arrays that are not needed after the region, and which value is there."""
        region, found = self.region, dict[Storage, object]()
        use_counts = Counter(value for value, _ in region.arguments)
        consumer_counts = Counter(value for entry in region.entries for value in entry.used_values)
        for (value, dimension), tensor in zip(region.arguments, self.arguments):
            if (
                isinstance(tensor, BufferTensor)
                and use_counts[value] == 1
                and self.lowering.is_exclusive(value, consumer_counts[value])
                and self._is_separable(tensor.shape, tensor.element_type, dimension)
                and not (region.partition.has_overlap and tensor.storage.shared_by is not None)
            ):
                found[tensor.storage] = value
        return found

    def _is_separable(self, shape: Sequence[int], element_type: ElementType, dimension: int | None) -> bool:
        if dimension is None or math.prod(shape[:dimension]) != 1:
            return False
        return self.partition.part_of_size(math.prod(shape) * element_type.byte_size) % self.alignment == 0

    def _allocate_extra_memory(self) -> None:
        lowering, partition = self.lowering, self.partition
        for storage in self.separable:
            self.extra_memory[storage] = lowering.scratch(partition.part_of_size(storage.byte_size))
        for tensor, (_, dimension) in zip(self.arguments, self.region.arguments):
            if self._is_replaceable(tensor):
                last_part = partition.part_of(lowering.builder, tensor, dimension, partition.first_unit_of_last_part)
                copy = BufferTensor(self.extra_memory[tensor.storage], last_part.shape, last_part.element_type)
                lowering.evaluate([(last_part, copy)])

    def _is_replaceable(self, tensor: Tensor | None) -> TypeGuard[BufferTensor]:
        return isinstance(tensor, BufferTensor) and tensor.storage in self.replaceable

    def run_part(self, part: Index) -> None:
        lowering, builder, partition = self.lowering, self.lowering.builder, self.partition
        first_unit = partition.first_unit(builder, part)
        repeated_units = builder.index_subtract(builder.index_multiply(part, partition.units_per_part), first_unit)
        is_last = builder.icmp("eq", part, partition.part_count - 1)
        own_storages: dict[Storage, Storage] = {}

        def own_part(array: BufferTensor, dimension: int | None) -> BufferTensor:
            tensor = partition.part_of(builder, array, dimension, first_unit)
            if array.storage not in self.separable:
                return tensor
            if array.storage not in own_storages:
                pointer = tensor.pointer_to(builder, tensor.offset)
                if array.storage in self.extra_memory:
                    pointer = builder.select(is_last, self.extra_memory[array.storage].pointer, pointer)
                byte_size, loop = partition.part_of_size(array.storage.byte_size), array.storage.shared_by
                own_storages[array.storage] = Storage(pointer, byte_size, shared_by=loop)
            return BufferTensor(own_storages[array.storage], tensor.shape, tensor.element_type)

        arguments: list[Tensor | None] = [
            ScalarTensor(INT64, index_to_element(builder, number, INT64)) for number in (first_unit, repeated_units)
        ]
        for argument, (_, dimension) in zip(self.arguments, self.region.arguments):
            if isinstance(argument, BufferTensor):
                own = own_part(argument, dimension)
                arguments.append(own if self._is_replaceable(argument) else read_only(own))
            else:
                arguments.append(argument and partition.part_of(builder, argument, dimension, first_unit))
        targets = [
            part_of_first_dimension(builder, whole, part) if result.reducer else own_part(whole, result.dimension)
            for whole, result in zip(self.results, self.region.results)
        ]
        destinations = [
            target if whole.storage in self.separable else None for target, whole in zip(targets, self.results)
        ]
        returned = lowering.call_function(self.region.function, arguments, destinations=destinations)
        assignments = []
        for tensor, target, whole, result in zip(returned, targets, self.results, self.region.results):
            if result.reducer or whole.storage in self.separable:
                assignments.append((tensor, target))
            elif result.dimension is None:  # all parts have the same result
                source = lowering.quickly_readable(tensor)
                builder.when(is_last, lambda pair=(source, whole): lowering.evaluate([pair]))
            elif partition.has_overlap:
                self._store_own_units(tensor, target, result.dimension, repeated_units)
            else:
                assignments.append((tensor, target))
        lowering.assign(assignments)
        for tensor in returned:
            tensor.release()
        if self.extra_memory:
            builder.when(is_last, lambda: self._copy_extra_memory(targets))

    def _store_own_units(self, tensor: Tensor, target: BufferTensor, dimension: int, repeated_units: Index) -> None:
        """Store a result except for units that belong to another part, too."""
        builder, source = self.lowering.builder, self.lowering.quickly_readable(tensor)
        starts, sizes = [0] * source.rank, list(source.shape)
        starts[dimension] = builder.index_multiply(repeated_units, sizes[dimension] // self.partition.units_per_part)
        sizes[dimension] = builder.index_subtract(sizes[dimension], starts[dimension])
        builder.loop_nest(
            sizes, lambda indices: target.store(builder, source.element(builder, indices), indices), starts
        )

    def _copy_extra_memory(self, targets: list[BufferTensor]) -> None:
        """Complete the results with those units of the last part that do not belong to another one."""
        for target, whole, result in zip(targets, self.results, self.region.results):
            if whole.storage in self.extra_memory:
                dimension = result.dimension
                assert dimension is not None
                repeated = target.shape[dimension] // self.partition.units_per_part * self.partition.repeated_unit_count
                size = target.shape[dimension] - repeated
                source = range_view(self.lowering.builder, target, dimension, repeated, size)
                start = whole.shape[dimension] - size
                self.lowering.evaluate([(source, range_view(self.lowering.builder, whole, dimension, start, size))])

    def finish(self) -> None:
        lowering = self.lowering
        for storage in self.extra_memory.values():
            storage.unpin()
        for tensor in self.arguments:
            if tensor is not None:
                tensor.release()
        for result, tensor in zip(self.region.results, self.results):
            lowering.bind(result.value, _combined(lowering, tensor, result.reducer) if result.reducer else tensor)
            tensor.storage.unpin()
        for value, source in self.region.forwarded.items():
            lowering.bind(value, None if source is None else lowering.tensor(source))


def _argument(lowering, value, dimension: int | None) -> Tensor | None:
    if reader.is_token(value):
        return None
    tensor = lowering.tensor(value)
    # Arrays that are composed of others need not be stored, because every part only reads its own elements.
    return tensor if dimension is not None and tensor.is_cheap else lowering.random_access(value)


def _preferred(value, replaceable: dict[Storage, object], available: list[Storage]) -> list[Storage]:
    """Storages for a result; the final value of a loop should be where its initial value is."""
    if reader.origin(value) != "stablehlo.while":
        return available
    initial = value.owner.operands[value.result_number]
    return [storage for storage in available if replaceable[storage] == initial]


def _combined(lowering, partial_results: BufferTensor, reducer: str) -> BufferTensor:
    element_type, (_, *shape) = partial_results.element_type, partial_results.shape
    identity = lowering.constant_element(IDENTITY_ELEMENTS[reducer](element_type), element_type)
    result = lowering.copy(lowering.uniform(shape, element_type, identity))
    combine_partial_results(lowering, result, partial_results, reducer)
    return result


def _report(lowering, region: SplitRegion) -> None:
    partition, count = region.partition, len(region.entries)
    operations = f"{count} operations for a " if count > 1 else ""
    kind = "parallel parts" if region.is_parallel else "tiles"
    parts = f" in {partition.part_count} {kind}" if partition.part_count > 1 else ""
    layout = ", stored as the last dimension" if region.has_batch_last else ""
    lowering.report_loop(region.entries[0], f"{operations}batch of {partition.unit_count}{parts}{layout}")
