"""Copies operations into functions that execute them for a part of a batch."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import overload

from jaxlib.mlir import ir

from ..element_types import IDENTITY_ELEMENTS
from . import mlir_reader as reader
from . import mlir_writer as writer
from .analysis import BlockUses, OperationUses, is_unchanged
from .batch_layout import BatchLayout
from .batched_loops import RULE_ATTRIBUTE, reduction_operation
from .dimensions import RegionAnalysis
from .ir_builder import FunctionBuilder, Index
from .tensors import BufferTensor, Tensor, range_view

# These operations give the same result if some elements are processed twice.
IDEMPOTENT_REDUCERS = {"stablehlo.and", "stablehlo.maximum", "stablehlo.minimum", "stablehlo.or"}
# Attributes that repeat the sizes of the dimensions of the first operand.
SIZE_ATTRIBUTES = {
    "stablehlo.slice": "limit_indices",
    "stablehlo.dynamic_slice": "slice_sizes",
    "stablehlo.gather": "slice_sizes",
}
GROUP_COUNTS = {"b": "batch_group_count", "f": "feature_group_count"}  # dimension of the input -> attribute
BRANCHES_AND_LOOPS = {"stablehlo.case", "stablehlo.if", "stablehlo.while"}


@dataclass(frozen=True)
class Partition:
    """Divides dimensions that consist of ``unit_count`` units, for example the elements of a batch.

    All parts have the same size.  If this is impossible otherwise, the last
    part begins with some units that also belong to the part before.
    """

    unit_count: int
    units_per_part: int

    @property
    def part_count(self) -> int:
        return -(-self.unit_count // self.units_per_part)

    @property
    def repeated_unit_count(self) -> int:
        """How many units belong to both the last part and the one before."""
        return self.part_count * self.units_per_part - self.unit_count

    @property
    def has_overlap(self) -> bool:
        return self.repeated_unit_count > 0

    @property
    def first_unit_of_last_part(self) -> int:
        return self.unit_count - self.units_per_part

    def first_unit(self, builder: FunctionBuilder, part: Index) -> Index:
        start = builder.index_multiply(part, self.units_per_part)
        return builder.index_clamp(start, 0, self.first_unit_of_last_part) if self.has_overlap else start

    def part_of_size(self, size: int) -> int:
        return size // self.unit_count * self.units_per_part

    def part_of_shape(self, shape: tuple[int, ...], dimension: int | None) -> list[int]:
        return [self.part_of_size(size) if position == dimension else size for position, size in enumerate(shape)]

    @overload
    def part_of(
        self, builder: FunctionBuilder, tensor: BufferTensor, dimension: int | None, first_unit: Index
    ) -> BufferTensor: ...
    @overload
    def part_of(self, builder: FunctionBuilder, tensor: Tensor, dimension: int | None, first_unit: Index) -> Tensor: ...
    def part_of(self, builder, tensor, dimension, first_unit):
        if dimension is None:
            return tensor
        size = tensor.shape[dimension]
        start = builder.index_multiply(first_unit, size // self.unit_count)
        return range_view(builder, tensor, dimension, start, self.part_of_size(size))


@dataclass
class PartialResult:
    """A value that the function for one part of a batch returns."""

    value: ir.Value  # the result of the whole computation
    dimension: int | None  # the part belongs to a range of this dimension
    reducer: str | None  # the operation that combines the results of all parts


@dataclass
class SplitRegion:
    """A function that executes some operations of a block for one part of a batch.

    Its first arguments are the number of the first unit of the part, and how
    many units belong to the part before as well.
    """

    entries: Sequence[OperationUses]
    function: str
    partition: Partition
    arguments: list[tuple]  # further arguments: arrays, and the dimension along which to split them or None
    results: list[PartialResult]
    forwarded: dict  # results that loops hand on unchanged -> where they come from, None for tokens
    time: float  # estimated duration of all parts together in nanoseconds
    has_batch_last: bool  # whether temporary arrays have another layout, see ``batch_layout``
    is_parallel: bool  # whether threads execute different parts at the same time
    exchanges_data: bool  # whether the parts need results of each other, so that this is even necessary

    @property
    def used_values(self) -> list:
        return [value for value, _ in self.arguments]


@dataclass
class Plan:
    """One way of splitting some operations."""

    dimensions: dict  # array -> the dimension that is split
    reductions: Collection[OperationUses]  # operations that combine elements of all parts
    partition: Partition
    time: float  # estimated duration in nanoseconds
    has_batch_last: bool = False  # whether to change the layout of arrays, see ``batch_layout``
    is_parallel: bool = False  # whether threads execute different parts at the same time
    exchanges_data: bool = False  # whether the parts need results of each other


@dataclass
class Changes:
    """How the copy of some operations or of a function differs from the original."""

    analysis: RegionAnalysis
    dimensions: dict  # array -> the dimension that is split
    reductions: Collection[OperationUses]  # operations that combine elements of all parts
    # Additional arguments of the new function: where the current part begins and how many of its units
    # belong to another part, too
    first_unit: ir.Value
    repeated_units: ir.Value

    def dimension(self, value) -> int | None:
        """Along which dimension an array defined in the original becomes smaller."""
        return self.dimensions.get(self.analysis.source(value))


class RegionCopy:
    """Copies operations of a block into a new function and reduces the size of their arrays."""

    def __init__(
        self, splitter, block: BlockUses, entries: Sequence[OperationUses], analysis: RegionAnalysis, plan: Plan
    ):
        self.splitter, self.lowering, self.analyses = splitter, splitter.lowering, splitter.lowering.analyses
        self.entries, self.analysis, self.plan, self.partition = entries, analysis, plan, plan.partition
        self.module = self.lowering.mlir_module
        self.needed_values = block.results_for_others(entries)
        self.arguments: dict[tuple, ir.Value] = {}  # array from outside and dimension -> argument of the new function
        self.callees: dict[tuple, ir.Operation] = {}  # adapted copies of functions that are called
        self.batch_dimensions: dict[ir.Value, int] = {}  # new array that depends on the part -> dimension

    def finish(self) -> SplitRegion | None:
        with self.module.context, ir.Location.unknown():
            name = self._new_name("region")
            attributes = {
                "sym_name": ir.StringAttr.get(name),
                "sym_visibility": ir.StringAttr.get("private"),
                "function_type": ir.TypeAttr.get(ir.FunctionType.get([], [])),
            }
            function = ir.Operation.create(
                "func.func", regions=1, attributes=attributes, ip=ir.InsertionPoint(self.module.body)
            )
            self.block = function.regions[0].blocks.append()
            changes = Changes(self.analysis, self.plan.dimensions, self.plan.reductions, *_add_indices(self.block))
            region = SplitRegion(
                self.entries,
                name,
                self.partition,
                arguments=[],
                results=[],
                forwarded={},
                time=self.analysis.time,
                has_batch_last=self.plan.has_batch_last,
                is_parallel=self.plan.is_parallel,
                exchanges_data=self.plan.exchanges_data,
            )
            copies, new_values = self._copy_operations()
            reducers = {
                entry.operation.results[0]: reduction_operation(entry.operation)
                for entry in self.plan.reductions
                if entry in self.analysis.final_reductions
            }
            for value in self.needed_values:
                source = self.analysis.source(value)
                if reader.is_token(value):
                    region.forwarded[value] = None
                elif not self.analysis.is_local(source):
                    region.forwarded[value] = source
                else:
                    region.results.append(PartialResult(value, changes.dimension(value), reducers.get(value)))
            returned = [new_values[result.value] for result in region.results]
            ir.Operation.create("func.return", operands=returned, ip=ir.InsertionPoint(self.block))
            for entry, copy in zip(self.entries, copies):
                self._adapt(entry, copy, changes)
            whole_sizes = [0, 0, *(reader.whole_byte_size(array) for array, _ in self.arguments)]
            function.attributes[reader.WHOLE_SIZES] = ir.DenseI64ArrayAttr.get(whole_sizes)
            functions = [function, *self.callees.values()]
            if self.plan.has_batch_last:
                callees = {reader.string_attribute(callee, "sym_name"): callee for callee in self.callees.values()}
                BatchLayout(self.batch_dimensions, callees).change(function)
            for changed in functions:
                _update_function_type(changed)
            try:
                self.module.operation.verify()
            except ir.MLIRError as error:
                self.splitter.failures.append(str(error))
                for created in functions:
                    created.erase()
                return None
        self.splitter.functions_without_rules += functions
        self.lowering.functions.replace_operations(self.entries, functions)
        region.arguments = list(self.arguments)
        return region

    def _copy_operations(self) -> tuple[list[ir.Operation], dict]:
        """The copies, and the results that correspond to those of the original operations.

        Constants from outside are copied as well.
        """
        copies: list[ir.Operation] = []
        new_values: dict = {}
        for entry in self.entries:
            for value in entry.used_values:
                if value not in new_values and reader.is_constant(value):
                    new_values[value] = self._copy_of_constant(value, new_values)
            copy = entry.operation.operation.clone(ip=ir.InsertionPoint(self.block))
            if not new_values.keys().isdisjoint(entry.used_values):
                _replace_operands(entry, copy, new_values)
            new_values.update(zip(entry.operation.results, copy.results))
            copies.append(copy)
        return copies, new_values

    def _copy_of_constant(self, constant, new_values: dict) -> ir.Value:
        """``new_values`` contains the copies of other constants, on which this one may depend."""
        operands = list(constant.owner.operands)
        for value in operands:
            if value not in new_values:
                new_values[value] = self._copy_of_constant(value, new_values)
        copy = constant.owner.clone(ip=ir.InsertionPoint(self.block))
        for position, value in enumerate(operands):
            copy.operands[position] = new_values[value]
        return copy.results[0]

    def _new_name(self, name: str) -> str:
        names = (f"{name}_part_{number}" for number in self.splitter.copy_numbers)
        return next(name for name in names if name not in self.lowering.functions.operations)

    # -- adapting the copies --------------------------------------------------------

    def _part_type(self, array_type: ir.RankedTensorType, dimension: int | None) -> ir.RankedTensorType:
        if dimension is None:
            return array_type
        return writer.resized(array_type, self.partition.part_of_shape(tuple(array_type.shape), dimension))

    def _resize(self, values, new_values, changes: Changes) -> None:
        for value, new_value in zip(values, new_values):
            dimension = changes.dimension(value)
            if dimension is not None:
                new_value.set_type(self._part_type(value.type, dimension))
                self.batch_dimensions[new_value] = dimension

    def _adapt_block(self, block: BlockUses, copy: ir.Block, changes: Changes) -> None:
        self._resize(block.arguments, copy.arguments, changes)
        for entry, operation in zip(block.operations, list(copy.operations)):
            self._adapt(entry, operation.operation, changes)

    def _adapt(self, entry: OperationUses, copy: ir.Operation, changes: Changes) -> None:
        name = copy.name
        if RULE_ATTRIBUTE in copy.attributes:
            del copy.attributes[RULE_ATTRIBUTE]
        self._adapt_sizes(entry, copy, changes)
        for position in range(len(copy.operands)):
            if isinstance(changes.analysis.array(entry, position), tuple):  # comes from outside or is a constant
                copy.operands[position] = self._part_of_outside(entry, copy, position, changes)
        self._resize(entry.operation.results, copy.results, changes)
        if name in BRANCHES_AND_LOOPS:
            for block, region in zip(entry.nested_blocks, copy.regions):
                self._adapt_block(block, region.blocks[0], changes)
            if name == "stablehlo.while":
                body, new_body = entry.nested_blocks[1], copy.regions[1].blocks[0]
                *_, terminator = new_body.operations
                for position, argument in enumerate(new_body.arguments):
                    if is_unchanged(body, position):
                        terminator.operation.operands[position] = argument
        elif name == "stablehlo.iota":
            self._continue_count(entry, copy, changes)
        elif reader.called_function(copy) is not None:
            self._adapt_call(entry, copy, changes)
        elif entry in changes.reductions and self.partition.part_count > 1:
            reducer = reduction_operation(entry.operation)
            assert reducer is not None
            if self.partition.has_overlap and reducer not in IDEMPOTENT_REDUCERS:
                self._ignore_repeated_units(entry, copy, reducer, changes)
            if entry not in changes.analysis.final_reductions:
                self._exchange_partial_results(copy, reducer)

    def _adapt_sizes(self, entry: OperationUses, copy: ir.Operation, changes: Changes) -> None:
        if copy.name not in SIZE_ATTRIBUTES and copy.name != "stablehlo.convolution":
            return
        dimension = changes.dimensions.get(changes.analysis.array(entry, 0))
        if dimension is None:
            return
        if copy.name == "stablehlo.convolution":  # vmap expresses several convolutions as groups of a single one
            layout, *_ = reader.convolution_layouts(copy)
            group_attribute = GROUP_COUNTS.get(layout[dimension])
            if group_attribute and (group_count := reader.integer_attribute(copy, group_attribute)) > 1:
                (group_count,) = self.partition.part_of_shape((group_count,), 0)
                copy.attributes[group_attribute] = writer.integer(group_count)
            return
        size_attribute = SIZE_ATTRIBUTES[copy.name]
        sizes = reader.integer_list(reader.attribute_text(copy, size_attribute))
        shape = reader.tensor_type(entry.operation.operands[0])[0]
        if sizes[dimension] == shape[dimension]:
            sizes[dimension] = self.partition.part_of_shape(shape, dimension)[dimension]
            copy.attributes[size_attribute] = writer.integers(sizes)

    def _part_of_outside(self, entry: OperationUses, copy: ir.Operation, position: int, changes: Changes) -> ir.Value:
        """The operand for the copy of an operation, if the array is available as a whole."""
        dimension = changes.dimensions.get((entry, position))
        value = entry.operation.operands[position]
        source = changes.analysis.source(value)
        if not reader.is_constant(source) and (dimension is not None or value == source):
            key = source, dimension
            if key not in self.arguments:
                part_type = self._part_type(source.type, dimension)
                self.arguments[key] = self.block.add_argument(part_type, ir.Location.unknown())
                if dimension is not None:
                    self.batch_dimensions[self.arguments[key]] = dimension
            return self.arguments[key]
        if dimension is None:  # already available within the copy
            return copy.operands[position]
        part = self._part_of_constant(copy.operands[position], dimension, changes, ir.InsertionPoint(copy))
        self.batch_dimensions[part] = dimension
        return part

    def _part_of_constant(self, constant, dimension: int, changes: Changes, ip: ir.InsertionPoint) -> ir.Value:
        if reader.origin(constant) == "stablehlo.broadcast_in_dim":
            dimensions = reader.integer_list(reader.attribute_text(constant.owner, "broadcast_dimensions"))
            (original,) = constant.owner.operands
            if dimension not in dimensions or original.type.shape[dimensions.index(dimension)] == 1:
                attributes = {"broadcast_dimensions": writer.integers(dimensions)}
                part_type = self._part_type(constant.type, dimension)
                return writer.create("stablehlo.broadcast_in_dim", part_type, [original], ip, attributes)
        starts = [writer.index_constant(0, ip)] * constant.type.rank
        starts[dimension] = self._first_index(constant.type.shape[dimension], changes, ip)
        part_type = self._part_type(constant.type, dimension)
        attributes = {"slice_sizes": writer.integers(part_type.shape)}
        return writer.create("stablehlo.dynamic_slice", part_type, [constant, *starts], ip, attributes)

    def _first_index(self, size: int, changes: Changes, ip: ir.InsertionPoint) -> ir.Value:
        """Where the current part of a dimension begins."""
        unit_size = writer.index_constant(size // self.partition.unit_count, ip)
        return writer.create("stablehlo.multiply", writer.index_type(), [changes.first_unit, unit_size], ip)

    def _continue_count(self, entry: OperationUses, iota: ir.Operation, changes: Changes) -> None:
        """Let ``iota`` begin with the first index of the current part."""
        (original,), (result,) = entry.operation.results, iota.results
        dimension = reader.integer_attribute(iota, "iota_dimension")
        if changes.dimension(original) != dimension:
            return
        ip = ir.InsertionPoint.after(iota)
        first = self._first_index(original.type.shape[dimension], changes, ip)
        first = writer.convert(first, result.type.element_type, ip)
        total = writer.create("stablehlo.add", result.type, [result, writer.broadcast(first, result.type, ip)], ip)
        result.replace_all_uses_except(total, total.owner.operation)
        self.batch_dimensions[total] = dimension

    def _adapt_call(self, entry: OperationUses, copy: ir.Operation, changes: Changes) -> None:
        """Call a version of the function for smaller arrays."""
        name = reader.called_function(copy)
        assert name is not None
        dimensions, reductions = {}, []
        for properties, nodes in self.analyses.classes_of_call(entry, changes.analysis):
            if any(changes.dimensions.get(array) == dimension for array, dimension in nodes):
                dimensions.update(properties.dimensions)
                reductions += properties.reductions
        if not dimensions:
            return
        key = name, frozenset(dimensions.items())
        if key not in self.callees:
            function = self.lowering.functions.operations[name].operation.clone(ip=ir.InsertionPoint(self.module.body))
            function.attributes["sym_name"] = ir.StringAttr.get(self._new_name(name))
            for attribute in {"arg_attrs", "res_attrs"}.intersection(function.attributes):
                del function.attributes[attribute]
            self.callees[key] = function
            block = function.regions[0].blocks[0]
            inner_changes = Changes(self.analyses.of(name), dimensions, reductions, *_add_indices(block))
            self._adapt_block(self.lowering.functions.uses(name), block, inner_changes)
        call = ir.Operation.create(
            "func.call",
            [result.type for result in copy.results],
            [*copy.operands, changes.first_unit, changes.repeated_units],
            {"callee": ir.FlatSymbolRefAttr.get(reader.string_attribute(self.callees[key], "sym_name"))},
            ip=ir.InsertionPoint(copy),
        )
        for result, new_result in zip(copy.results, call.results):
            result.replace_all_uses_with(new_result)
            if result in self.batch_dimensions:
                self.batch_dimensions[new_result] = self.batch_dimensions.pop(result)
        copy.erase()

    def _ignore_repeated_units(self, entry: OperationUses, copy: ir.Operation, reducer: str, changes: Changes) -> None:
        """Replace elements that another part takes into account by the identity element of a reduction."""
        ip = ir.InsertionPoint(copy)
        position = {"stablehlo.reduce": 0, "stablehlo.scatter": 2}.get(copy.name)
        if position is None:  # it is sufficient to change the smaller one of the factors of a product
            position = min(0, 1, key=lambda position: reader.size_of(copy.operands[position]))
        array = copy.operands[position]
        identity = IDENTITY_ELEMENTS[reducer](reader.tensor_type(array)[1])
        identity = writer.convert(writer.index_constant(int(identity), ip), array.type.element_type, ip)
        dimension = changes.dimensions[changes.analysis.array(entry, position)]
        size = entry.operation.operands[position].type.shape[dimension]
        unit_size = writer.index_constant(size // self.partition.unit_count, ip)
        first = writer.create("stablehlo.multiply", writer.index_type(), [changes.repeated_units, unit_size], ip)
        index_type = ir.RankedTensorType.get(array.type.shape, writer.index_type().element_type)
        indices = writer.create("stablehlo.iota", index_type, [], ip, {"iota_dimension": writer.integer(dimension)})
        is_repeated = writer.create(
            "stablehlo.compare",
            ir.RankedTensorType.get(array.type.shape, ir.IntegerType.get_signless(1)),
            [indices, writer.broadcast(first, index_type, ip)],
            ip,
            {"comparison_direction": ir.Attribute.parse("#stablehlo<comparison_direction LT>")},
        )
        operands = [is_repeated, writer.broadcast(identity, array.type, ip), array]
        copy.operands[position] = writer.create("stablehlo.select", array.type, operands, ip)
        self.batch_dimensions[copy.operands[position]] = dimension

    def _exchange_partial_results(self, reduction: ir.Operation, reducer: str) -> None:
        (result,), count = reduction.results, self.partition.part_count
        groups = ir.Attribute.parse(f"dense<[{list(range(count))}]> : tensor<1x{count}xi64>")
        exchange = ir.Operation.create(
            "stablehlo.all_reduce",
            [result.type],
            [result],
            attributes={"replica_groups": groups},
            regions=1,
            ip=ir.InsertionPoint.after(reduction),
        )
        scalar = ir.RankedTensorType.get([], result.type.element_type)
        block = exchange.regions[0].blocks.append(scalar, scalar, arg_locs=[ir.Location.unknown()] * 2)
        ip = ir.InsertionPoint(block)
        combined = writer.create(reducer, scalar, list(block.arguments), ip)
        ir.Operation.create("stablehlo.return", operands=[combined], ip=ip)
        result.replace_all_uses_except(exchange.result, exchange)


def _replace_operands(entry: OperationUses, copy: ir.Operation, new_values: dict) -> None:
    """Let the copy of an operation, including nested ones, use other values than the original."""
    for position, value in enumerate(entry.operation.operands):
        if value in new_values:
            copy.operands[position] = new_values[value]
    for block, region in zip(entry.nested_blocks, copy.regions):
        for nested, nested_copy in zip(block.operations, region.blocks[0].operations):
            _replace_operands(nested, nested_copy.operation, new_values)


def _add_indices(function_body: ir.Block) -> list[ir.Value]:
    """Add two integers to the arguments of a function."""
    return [function_body.add_argument(writer.index_type(), ir.Location.unknown()) for _ in range(2)]


def _update_function_type(function: ir.Operation) -> None:
    block = function.regions[0].blocks[0]
    *_, terminator = block.operations
    argument_types = [value.type for value in block.arguments]
    function.attributes["function_type"] = ir.TypeAttr.get(
        ir.FunctionType.get(argument_types, [value.type for value in terminator.operands])
    )
