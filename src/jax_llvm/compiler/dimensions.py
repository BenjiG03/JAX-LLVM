"""Finds out which dimensions of the arrays in some code belong together.

Shardy, the component of XLA that distributes programs over devices, knows for
every operation which dimensions of its operands and results correspond to each
other.  Dimensions that are connected by operations form a class.  They can only
be split together.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import re
import weakref
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jaxlib.mlir import passmanager

from ..constants import constant
from . import mlir_reader as reader
from .analysis import BlockUses, OperationUses, is_unchanged
from .batch_layout import is_in_changed_function, time_saved_by_layout
from .batched_loops import RULE_ATTRIBUTE, BatchedLoop, recognize, reduction_operation
from .execution_estimates import ExecutionEstimates
from .ir_builder import ELEMENTS_FOR_SIMD
from .parallel import ThreadCosts
from .registry import ELEMENTWISE_OPERATIONS, PREPARATION_TIMES, VIEWS, estimated_time
from .tensors import row_major_strides

_RULE = re.compile(r"<\((.*)\)->\((.*?)\)(?: \{(.*?)\})?((?: \w+=\{.*?\})*)")
_TENSOR = re.compile(r"\[(.*?)\]")
_FACTOR = re.compile(r"[a-z](?:_\d+)?")
_FACTOR_SIZE = re.compile(r"([a-z](?:_\d+)?)=(\d+)")
_FACTOR_SET = re.compile(r"(\w+)=\{(.*?)\}")

# Operations whose results are equal to their operands
IDENTITIES = {"stablehlo.optimization_barrier", "sdy.sharding_constraint"}
# Operations about which everything is known from their attributes and the types of their operands and results, in
# addition to elementwise ones and views
OTHER_SIMPLE_OPERATIONS = {"stablehlo.concatenate", "stablehlo.dynamic_update_slice", "stablehlo.gather"}
# Units with at most this many elements in an array are called compact.
COMPACT_UNIT = constant(
    "dimensions.compact_unit", 16, (1, 1024), "elements in an array up to which a unit of a batch is called compact"
)

Node = int  # a dimension of an array in the analyzed code


def add_dimension_rules(module_or_function) -> None:
    """Let Shardy annotate all operations with their rules."""
    operation, pipeline = module_or_function.operation, "func.func(sdy-populate-op-sharding-rules)"
    with operation.context:
        if operation.name == "builtin.module":
            pipeline = f"builtin.module({pipeline})"
        passmanager.PassManager.parse(pipeline).run(operation)


@dataclass(frozen=True)
class DimensionRule:
    """How the dimensions of the operands and results of an operation are related.

    Dimensions that correspond to each other have the same factor.  A dimension
    can also be the product of several factors, listed from major to minor.
    """

    arrays: list[list[list[str]]]  # the factors of all dimensions of all operands and results
    sizes: dict[str, int]
    reduced: frozenset[str] = frozenset()  # factors along which elements are combined
    inseparable: frozenset[str] = frozenset()  # other factors that cannot be split
    vectorized: frozenset[str] = frozenset()  # factors along which SIMD instructions are used in any case

    @classmethod
    def elementwise(cls, shape: Iterable[int], array_count: int) -> DimensionRule:
        sizes = {f"z_{dimension}": size for dimension, size in enumerate(shape)}
        return cls([[[factor] for factor in sizes]] * array_count, sizes)

    @classmethod
    @functools.cache
    def parse(cls, text: str) -> DimensionRule:
        """Read e.g. ``<([ij, k], [k])->([i, j]) {i=8, j=5, k=5} reduction={k}>``."""
        match = _RULE.search(text)
        assert match is not None, text
        operands, results, sizes, sets = match.groups()
        arrays = [
            [_FACTOR.findall(dimension) for dimension in tensor.split(", ") if dimension]
            for part in (operands, results)
            for tensor in _TENSOR.findall(part)
        ]
        all_sizes = {name: int(size) for name, size in _FACTOR_SIZE.findall(sizes or "")}
        factor_sets = {name: frozenset(_FACTOR.findall(factors)) for name, factors in _FACTOR_SET.findall(sets)}
        reduced = factor_sets.pop("reduction", frozenset())
        inseparable = frozenset().union(*factor_sets.values())
        # A part of the elements is not sufficient to compute results without the corresponding dimension.  For
        # custom operations, only dimensions that all arrays have in common are known to be independent.
        complete = arrays if ", custom>" in text else arrays[len(_TENSOR.findall(operands)) :]
        common = set.intersection(*({factor for factors in array for factor in factors} for array in complete))
        inseparable = inseparable.union(all_sizes.keys() - common - reduced)
        return cls(arrays, all_sizes, reduced, inseparable)

    @classmethod
    def of(cls, operation) -> DimensionRule | None:
        """None if an operation must not be split."""
        name = reader.operation_name(operation)
        if name == "stablehlo.custom_call" and reader.is_solver(operation):
            return cls._of_solver(operation)
        text = reader.attribute_text(operation, RULE_ATTRIBUTE)
        if text:
            rule = cls.parse(text)
            indexed = _indexed_dimensions(operation, name, rule.arrays)
            return dataclasses.replace(rule, inseparable=rule.inseparable.union(*indexed)) if indexed else rule
        if name == "stablehlo.iota":
            return cls.elementwise(reader.tensor_type(operation.results[0])[0], 1)
        if name == "chlo.top_k":
            return cls._of_top_k(operation)
        if name.startswith("chlo."):
            arrays = [*operation.operands, *operation.results]
            shapes = {reader.tensor_type(value)[0] for value in arrays}
            if len(shapes) == 1:
                return cls.elementwise(shapes.pop(), len(arrays))
        return None

    @classmethod
    def _of_top_k(cls, operation) -> DimensionRule:
        """Different rows are independent of each other, but every result depends on a whole row."""
        *batch_shape, length = reader.tensor_type(operation.operands[0])[0]
        count = reader.tensor_type(operation.results[0])[0][-1]
        batch = {f"z_{dimension}": size for dimension, size in enumerate(batch_shape)}
        operand, result = ([[factor] for factor in (*batch, last)] for last in ("length", "count"))
        sizes = {**batch, "length": length, "count": count}
        return cls([operand, result, result], sizes, inseparable=frozenset({"length", "count"}))

    @classmethod
    def _of_solver(cls, solver) -> DimensionRule:
        """Different matrices are independent of each other, and so are systems of equations with the same matrix.

        Shardy does not know the latter, and copies of an operation contain no rule.
        """
        values, batch_rank = [*solver.operands, *solver.results], len(reader.batch_shape(solver))
        batch = [f"batch{dimension}" for dimension in range(batch_rank)]
        arrays = [
            batch + [f"array{number}_{dimension}" for dimension in range(batch_rank, rank)]
            for number, rank in enumerate(map(reader.rank_of, values))
        ]
        if reader.has_batch_last(solver):
            for factors in arrays:
                factors[-1] = "batch"
        if right_hand_sides := reader.right_hand_sides(solver):
            operand, result, dimension = right_hand_sides
            for number in operand, len(solver.operands) + result:
                arrays[number][dimension] = "system"
        sizes = {
            factor: size
            for value, factors in zip(values, arrays)
            for factor, size in zip(factors, reader.tensor_type(value)[0])
        }
        inseparable = frozenset(factor for factor in sizes if factor.startswith("array"))
        dimensions = [[[factor] for factor in factors] for factors in arrays]
        return cls(dimensions, sizes, inseparable=inseparable, vectorized=frozenset({"system"}))


def _indexed_dimensions(operation, name: str, arrays: list[list[list[str]]]) -> list[list[str]]:
    """Factors of dimensions that XLA only splits by adapting the indices or the padding to each part of the array."""
    if name == "stablehlo.scatter":
        numbers = reader.dimension_numbers(operation, "scatter_dimension_numbers")
        indexed = numbers.get("scatter_dims_to_operand_dims", [])
        # If a dimension has no indices, windows that do not cover all of it are at its beginning.
        array, update = arrays[0], arrays[len(operation.results) + 1]
        return [factors for number, factors in enumerate(array) if number in indexed or factors not in update]
    if name == "stablehlo.dynamic_update_slice":
        array, update, *_ = arrays
        return [factors for factors, factors_of_update in zip(array, update) if factors != factors_of_update]
    if name == "stablehlo.pad":
        # Before version 0.12 of jaxlib, rules do not mention dimensions that are cropped and padded by the same amount.
        low, high, gaps = (
            reader.integer_list(reader.attribute_text(operation, attribute))
            for attribute in ("edge_padding_low", "edge_padding_high", "interior_padding")
        )
        return [factors for factors, *padding in zip(arrays[0], low, high, gaps) if any(padding)]
    return []


@dataclass
class Work:
    """What operations do with certain dimensions; durations in nanoseconds."""

    time: float = 0.0  # becomes shorter when the dimensions are split
    wide_time: float = 0.0  # the part of it that is spent on arrays whose units consist of many neighboring elements
    compact_time: float = 0.0  # the part that is spent on arrays whose units consist of few elements altogether
    uneven_time: float = 0.0  # the part for loops that end as soon as all units are finished
    saved_by_layout: float = 0.0  # time that is saved by storing these dimensions last, see ``batch_layout``

    def add(self, other: Work, repetitions: float = 1.0) -> None:
        self.time += other.time * repetitions
        self.wide_time += other.wide_time * repetitions
        self.compact_time += other.compact_time * repetitions
        self.uneven_time += other.uneven_time * repetitions
        self.saved_by_layout += other.saved_by_layout * repetitions


@dataclass(frozen=True)
class RelatedDimensions:
    """What an operation reveals about dimensions of its operands and results that belong together."""

    size: int
    kind: str  # "separable", "inseparable" or "reduced"
    work: Work = field(default_factory=Work)
    exchange_time: float = 0.0


@dataclass(frozen=True)
class OperationFacts:
    """What is known about an operation, independent of the other operations."""

    ranks: list[int]  # of all operands and results
    # For each group of dimensions: numbers of the operands and results, in this order, and of their dimensions
    relations: list[tuple[list[tuple[int, int]], RelatedDimensions]]

    @classmethod
    def of(cls, entry: OperationUses, costs: ThreadCosts, strides_of: Callable[[Any], Sequence[int]]) -> OperationFacts:
        operation, values = entry.operation, [*entry.operands, *entry.results]
        rule, time, shapes = DimensionRule.of(operation), estimated_time(operation), [_shape(value) for value in values]
        ranks = [*map(len, shapes)]
        if rule is None:
            nodes = [(number, dimension) for number, rank in enumerate(ranks) for dimension in range(rank)]
            return cls(ranks, [([node], RelatedDimensions(1, "inseparable")) for node in nodes])
        members: dict[str, list[tuple[int, int]]] = {}
        minor_factors = set()
        # Size of the largest array, and how many neighboring elements belong to a unit
        neighbor_counts: dict[str, tuple[int, int]] = {}
        is_affected: dict[str, list[bool]] = defaultdict(lambda: [False] * len(values))  # see ``batch_layout``
        for number, (value, shape, dimensions) in enumerate(zip(values, shapes, rule.arrays)):
            strides, array_size = strides_of(value), math.prod(shape)
            for dimension, (major_factor, *others) in enumerate(dimensions):
                members.setdefault(major_factor, []).append((number, dimension))
                minor_factors.update(others)
                neighbor_count = strides[dimension] * shape[dimension] // max(1, rule.sizes[major_factor])
                counts = array_size, neighbor_count
                neighbor_counts[major_factor] = max(neighbor_counts.get(major_factor, counts), counts)
                is_affected[major_factor][number] = neighbor_count > 1
        preparation_times = PREPARATION_TIMES.get(reader.operation_name(operation), lambda operation: ())(operation)
        relations = []
        for factor, nodes in members.items():
            kind, exchange_time = "separable", 0.0
            divided = {number for number, _ in nodes}
            repeated_time = sum(t for number, t in enumerate(preparation_times) if number not in divided)
            if factor in rule.inseparable or factor in minor_factors:
                kind = "inseparable"
            elif factor in rule.reduced:
                kind = "reduced" if reduction_operation(operation) else "inseparable"
            if kind == "reduced":
                exchange_time = costs.exchange_time(reader.size_of(entry.results[0]))
            divided_time = time - repeated_time
            array_size, neighbor_count = neighbor_counts[factor]
            is_wide = neighbor_count >= ELEMENTS_FOR_SIMD.value and factor not in rule.vectorized
            wide_time = divided_time if is_wide else 0.0
            compact_time = divided_time if array_size <= COMPACT_UNIT.value * rule.sizes[factor] else 0.0
            work = Work(divided_time, wide_time, compact_time)
            if kind == "inseparable":  # there may be a way to split some of the dimensions without this operation
                for number, dimension in nodes:
                    relations.append(([(number, dimension)], RelatedDimensions(shapes[number][dimension], kind, work)))
            else:
                work.saved_by_layout = time_saved_by_layout(operation, is_affected[factor])
                relations.append((nodes, RelatedDimensions(rule.sizes[factor], kind, work, exchange_time)))
        return cls(ranks, relations)


@dataclass
class DimensionClass(Work):
    """Dimensions that can only be split together."""

    dimensions: dict = field(default_factory=dict)  # array -> number of its dimension
    # Number of parts into which all of the dimensions can be divided.  If this is impossible, it is the size that
    # matters most, because it may become possible without the obstacles.
    unit_count: int = 0
    is_inseparable: bool = False
    # Operations that combine elements of all parts, and the time that it takes to exchange partial results
    reductions: dict[OperationUses, float] = field(default_factory=dict)
    # Operations of the region that work with these dimensions, and those that prevent splitting them.  Dictionaries
    # serve as sets that keep the order of insertion.
    entries: dict[OperationUses, None] = field(default_factory=dict)
    obstacles: dict[OperationUses, None] = field(default_factory=dict)


class RegionAnalysis:
    """Relates the dimensions of all arrays in a function or in some operations of a block.

    Arrays from outside are available to all threads.  Therefore every use of
    them can refer to the whole array or to a part, independent of other uses.
    The same applies to constants.
    """

    def __init__(self, functions: FunctionAnalyses):
        self.functions = weakref.proxy(functions)  # to which this analysis may belong
        self.definitions: dict = {}  # value -> operation in the region
        self.sources: dict = {}  # values that loops hand on unchanged -> where they come from
        self.time = 0.0  # in nanoseconds
        self.outputs: Collection = ()  # results that operations outside of the region need
        self.has_batch_last = False  # whether the layout of the arrays has been changed before
        self.final_reductions: set[OperationUses] = set()  # whose results no other operation of the region needs
        self._outermost: OperationUses | None = None  # the operation of the region that is being visited
        self._batched_loops: list[tuple[BatchedLoop, float]] = []  # and their durations
        self._local_values: set = set()
        self._nodes: dict[Any, range] = {}  # array -> its dimensions
        self._parents: list[Node] = []  # each node leads to a representative of its class, see ``_find``
        # One of some related dimensions, what is known about them, the operation, the one of the region that contains
        # it, and how often it is executed
        self._facts: list[tuple[Node, RelatedDimensions, OperationUses, OperationUses, float]] = []
        self._combined: dict[int, DimensionClass] = {}  # by identity, see ``with_independent_classes``

    @classmethod
    def of_operations(
        cls, functions: FunctionAnalyses, entries: Sequence[OperationUses], outputs: Collection = ()
    ) -> RegionAnalysis:
        analysis = cls(functions)
        analysis.outputs = outputs
        analysis.has_batch_last = any(is_in_changed_function(entry.operation) for entry in entries[:1])
        analysis.time = functions.estimates.total_time(entries)
        analysis._visit_all(entries, 1)
        used_values = {value for entry in entries for value in entry.used_values}
        for entry in entries:
            if used_values.isdisjoint(entry.results) and reduction_operation(entry.operation):
                analysis.final_reductions.add(entry)
        return analysis

    @classmethod
    def of_function(cls, functions: FunctionAnalyses, block: BlockUses) -> RegionAnalysis:
        analysis = cls(functions)
        analysis._local_values.update(block.arguments)
        analysis._visit_all(block.operations, 1)
        for array, value in analysis.interface(block):
            analysis._join_arrays(block.operations[-1], value, [array])
        return analysis

    def is_local(self, value) -> bool:
        """Whether an array is computed within the analyzed code; constants are available everywhere."""
        return value in self._local_values

    def interface(self, block: BlockUses) -> list[tuple]:
        """Keys and values of the arguments and results of a function."""
        returned = [(self.array(block.operations[-1], position), v) for position, v in enumerate(block.returned_values)]
        return [(value, value) for value in block.arguments] + returned

    @functools.cached_property
    def separable_classes(self) -> list[DimensionClass]:
        """The most important ones come first."""
        separable = [c for c in self.classes if c.unit_count > 1 and not c.is_inseparable]
        return sorted(separable, key=lambda properties: properties.time, reverse=True)

    def with_independent_classes(self, candidate: DimensionClass) -> DimensionClass:
        """Independent arrays of the same length can be split at the same time.

        ``candidate`` has to be one of the classes of this analysis.
        """
        if id(candidate) not in self._combined:
            self._combined[id(candidate)] = self._combine(candidate)
        return self._combined[id(candidate)]

    def _combine(self, candidate: DimensionClass) -> DimensionClass:
        combined = dataclasses.replace(
            candidate, dimensions=dict(candidate.dimensions), reductions=dict(candidate.reductions), entries={}
        )
        for properties in self.separable_classes:
            is_similar = properties.unit_count == candidate.unit_count
            needs_exchange = not self.final_reductions.issuperset(properties.reductions)
            if (
                is_similar
                and not needs_exchange
                and combined.dimensions.keys().isdisjoint(properties.dimensions.keys())
            ):
                combined.dimensions.update(properties.dimensions)
                combined.reductions.update(properties.reductions)
                combined.add(properties)
        return combined

    def rearranged_arrays(self, dimensions: Mapping) -> tuple[list, list]:
        """Those from others and for others that have to be rearranged if ``dimensions`` are stored last."""
        inputs = {
            (self.source(key[0].operands[key[1]]), dimension)
            for key, dimension in dimensions.items()
            if isinstance(key, tuple) and len(key) == 2
        }
        outputs = {(source, dimensions.get(source)) for source in map(self.source, self.outputs)}
        rearranged_inputs, rearranged_outputs = (
            [
                array
                for array, dimension in arrays
                if dimension is not None
                and not reader.is_constant(array)
                and math.prod(_shape(array)[dimension + 1 :]) > 1
            ]
            for arrays in (inputs, outputs)
        )
        return rearranged_inputs, rearranged_outputs

    # -- arrays and their dimensions ------------------------------------------------

    def source(self, value):
        while value in self.sources:
            value = self.sources[value]
        return value

    def array(self, entry: OperationUses, position: int):
        """The key for an operand of an operation: the array itself or, if it comes from outside, this use of it."""
        value = self.source(entry.operands[position])
        return value if self.is_local(value) else (entry, position)

    def arrays_of(self, entry: OperationUses) -> list:
        """The keys for all operands and results of an operation."""
        return [*(self.array(entry, position) for position in range(len(entry.operands))), *entry.results]

    def _nodes_of(self, array, rank: int) -> range:
        nodes = self._nodes.get(array)
        if nodes is None:
            nodes = self._nodes[array] = range(len(self._parents), len(self._parents) + rank)
            self._parents.extend(nodes)
        return nodes

    def _find(self, node: Node) -> Node:
        """The representative of the class that a dimension belongs to."""
        parents = self._parents
        while parents[node] != node:
            parents[node] = node = parents[parents[node]]
        return node

    def _join(self, nodes: Sequence[Node]) -> None:
        representative = self._find(nodes[0])
        for node in nodes[1:]:
            self._parents[self._find(node)] = representative

    def _relate(
        self, nodes: Sequence[Node], related: RelatedDimensions, entry: OperationUses, repetitions: float = 1
    ) -> None:
        self._join(nodes)
        self._facts.append((nodes[0], related, entry, self._outermost or entry, repetitions))

    def _join_arrays(self, entry: OperationUses, value, arrays: Sequence) -> None:
        """Relate all dimensions of some arrays, which have the same shape as ``value``."""
        shape = _shape(value)
        nodes_of_arrays = [self._nodes_of(array, len(shape)) for array in arrays]
        for size, *nodes in zip(shape, *nodes_of_arrays):
            self._relate(nodes, RelatedDimensions(size, "separable"), entry)

    # -- operations -------------------------------------------------------------------

    def _visit_all(self, entries: Sequence[OperationUses], repetitions: float) -> None:
        enclosing = self._outermost
        for entry in entries:
            self._outermost = enclosing or entry
            self.definitions.update(dict.fromkeys(entry.results, entry))
            self._visit(entry, repetitions)
        self._outermost = enclosing

    def _visit(self, entry: OperationUses, repetitions: float) -> None:
        operation, name = entry.operation, entry.name
        if name.endswith(".return") or entry.is_constant:
            return
        self._local_values.update(entry.results)
        if name == "stablehlo.while":
            self._visit_loop(entry, repetitions)
        elif name in ("stablehlo.case", "stablehlo.if"):
            self._visit_nested_blocks(entry, repetitions)
            for position, result in enumerate(entry.results):
                returned = [self.array(block.operations[-1], position) for block in entry.nested_blocks]
                self._join_arrays(entry, result, [result, *returned])
        elif name in IDENTITIES:
            for position, result in enumerate(entry.results):
                self._join_arrays(entry, result, [result, self.array(entry, position)])
        elif reader.called_function(operation) is not None:
            self._visit_call(entry, repetitions)
        else:
            self._visit_simple_operation(entry, repetitions)

    def _visit_simple_operation(self, entry: OperationUses, repetitions: float) -> None:
        facts = self.functions.facts(entry)
        nodes = [self._nodes_of(array, rank) for array, rank in zip(self.arrays_of(entry), facts.ranks)]
        outermost, known_facts, parents, find = self._outermost or entry, self._facts, self._parents, self._find
        for ((first_number, first_dimension), *others), related in facts.relations:
            first = nodes[first_number][first_dimension]
            if others:
                representative = find(first)
                for number, dimension in others:
                    parents[find(nodes[number][dimension])] = representative
            known_facts.append((first, related, entry, outermost, repetitions))

    def _visit_loop(self, loop: OperationUses, repetitions: float) -> None:
        condition, body = loop.nested_blocks
        carried = list(zip(condition.arguments, body.arguments, loop.results))
        for position, values in enumerate(carried):
            if is_unchanged(body, position):
                self.sources.update(dict.fromkeys(values, loop.operands[position]))
            else:
                self._local_values.update(values)
        self._visit_nested_blocks(loop, repetitions)
        for position, values in enumerate(carried):
            if values[0] not in self.sources:
                others = [self.array(loop, position), self.array(body.operations[-1], position)]
                self._join_arrays(loop, values[0], [*values, *others])
        batched_loop = recognize(loop, self.source)
        if batched_loop is not None:
            self._batched_loops.append((batched_loop, self.functions.estimates.time(loop) * repetitions))

    def _visit_nested_blocks(self, entry: OperationUses, repetitions: float) -> None:
        for block, repetitions_of_block in self.functions.estimates.nested_blocks(entry):
            self._visit_all(block.operations, repetitions * repetitions_of_block)

    def _visit_call(self, call: OperationUses, repetitions: float) -> None:
        for array, value in zip(self.arrays_of(call), [*call.operands, *call.results]):
            self._nodes_of(array, len(_shape(value)))
        classes = [
            (properties, [self._nodes[array][dimension] for array, dimension in dimensions])
            for properties, dimensions in self.functions.classes_of_call(call, self)
        ]
        for (first, first_nodes), (second, second_nodes) in itertools.combinations(classes, 2):
            if not first.dimensions.keys().isdisjoint(second.dimensions):
                # The function has an array with dimensions of both classes.  They must not be split at the same
                # time, so an array that represents it here has dimensions of both classes as well.
                array = (call, first_nodes[0], second_nodes[0])
                for node, representative in zip(self._nodes_of(array, 2), (first_nodes[0], second_nodes[0])):
                    self._join([node, representative])
        for properties, nodes in classes:
            kind = "inseparable" if properties.is_inseparable else "reduced" if properties.reductions else "separable"
            exchange_time = sum(properties.reductions.values())
            related = RelatedDimensions(properties.unit_count, kind, properties, exchange_time)
            for members in [[node] for node in nodes] if properties.is_inseparable else [nodes]:
                self._relate(members, related, call, repetitions)

    # -- results ---------------------------------------------------------------------

    @functools.cached_property
    def _classes(self) -> dict[Node, DimensionClass]:
        classes: dict[Node, DimensionClass] = defaultdict(DimensionClass)
        conflicts: dict[Node, OperationUses | None] = {}  # class -> an operation that may be responsible
        for array, nodes in self._nodes.items():
            for dimension, node in enumerate(nodes):
                representative = self._find(node)
                properties = classes[representative]
                if array in properties.dimensions:  # no array can be split along two dimensions
                    properties.is_inseparable = True
                    conflicts[representative] = None
                properties.dimensions[array] = dimension
        known_relations: set[tuple] = set()
        times_of_sizes: dict[Node, dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for node, related, entry, outermost, repetitions in self._facts:
            representative = self._find(node)
            properties, work = classes[representative], related.work
            times_of_sizes[representative][related.size] += work.time * repetitions
            if work.time or work.uneven_time or work.saved_by_layout:
                properties.add(work, repetitions)
            properties.entries[outermost] = None
            if related.kind == "inseparable":
                properties.is_inseparable = True
                properties.obstacles[outermost] = None
            elif related.kind == "reduced":
                exchange_time = related.exchange_time * repetitions
                properties.reductions[entry] = properties.reductions.get(entry, 0) + exchange_time
            if (representative, entry) in known_relations and conflicts.get(representative, entry) is None:
                conflicts[representative] = outermost  # the first operation that relates such dimensions
            known_relations.add((representative, entry))
        for representative, responsible in conflicts.items():
            if responsible is not None and not classes[representative].obstacles:
                classes[representative].obstacles[responsible] = None
        for representative, times in times_of_sizes.items():
            properties = classes[representative]
            if properties.is_inseparable:
                properties.unit_count = max(times.keys() - {1}, key=lambda size: (times[size], size), default=1)
            else:
                properties.unit_count = math.gcd(*times)
        for batched_loop, loop_time in self._batched_loops:  # inner loops come first
            for properties in classes.values():
                if batched_loop.reduction in properties.reductions and self._can_stop_separately(
                    batched_loop, properties
                ):
                    del properties.reductions[batched_loop.reduction]
                    properties.uneven_time = min(properties.time, max(properties.uneven_time, loop_time))
        return classes

    def _can_stop_separately(self, batched_loop: BatchedLoop, properties: DimensionClass) -> bool:
        """Whether each part of a batch may execute a different number of iterations.

        This is impossible if the parts have to exchange other data in the loop,
        or if someone needs values that depend on the number of iterations.
        """
        return (
            all(argument in properties.dimensions for argument in batched_loop.protected)
            and not any(any(result.uses) for result in batched_loop.unprotected)
            and not any(
                entry in properties.reductions and entry is not batched_loop.reduction
                for block in batched_loop.loop.nested_blocks
                for entry in block.walk()
            )
        )

    @property
    def classes(self) -> list[DimensionClass]:
        return list(self._classes.values())

    def class_of(self, array, dimension: int) -> DimensionClass:
        return self._classes[self._find(self._nodes[array][dimension])]


class FunctionAnalyses:
    """Analyses of functions, which are needed wherever they are called."""

    def __init__(self, uses_of_function: Callable[[str], BlockUses], costs: ThreadCosts):
        self.uses_of_function, self.costs = uses_of_function, costs
        self.estimates = ExecutionEstimates(uses_of_function, costs)
        self._analyses: dict[str, RegionAnalysis] = {}
        self._facts: dict[OperationUses, OperationFacts] = {}
        self._shared_facts: dict[tuple, OperationFacts] = {}  # by signature
        self._strides: dict[Any, Sequence[int] | None] = {}  # of transposed arrays; None for others

    def of(self, name: str) -> RegionAnalysis:
        if name not in self._analyses:
            self._analyses[name] = RegionAnalysis.of_function(self, self.uses_of_function(name))
        return self._analyses[name]

    def facts(self, entry: OperationUses) -> OperationFacts:
        found = self._facts.get(entry)
        if found is None:
            signature = self._signature(entry)
            found = None if signature is None else self._shared_facts.get(signature)
            if found is None:
                found = OperationFacts.of(entry, self.costs, self._strides_of)
                if signature is not None:
                    self._shared_facts[signature] = found
            self._facts[entry] = found
        return found

    def _signature(self, entry: OperationUses) -> tuple | None:
        """The same for all operations with the same facts, for example copies; None if these depend on other things."""
        name, operands = entry.name, entry.operands
        if name in ELEMENTWISE_OPERATIONS:
            repetitions = None
        elif name in VIEWS or name in OTHER_SIMPLE_OPERATIONS:
            repetitions = tuple(map(operands.index, operands))  # which operands are the same array
        else:
            return None
        values = [*operands, *entry.results]
        types, strides = tuple([value.type for value in values]), tuple(map(self._unusual_strides_of, values))
        return name, repetitions, types, strides, tuple(reader.entries(entry.operation.attributes).items())

    def _strides_of(self, value) -> Sequence[int]:
        """Distances between the elements of an array along each dimension; transposed arrays are mostly views."""
        strides = self._unusual_strides_of(value)
        return row_major_strides(_shape(value)) if strides is None else strides

    def _unusual_strides_of(self, value) -> Sequence[int] | None:
        """None if the array is not transposed."""
        if value not in self._strides:
            strides = None
            if reader.origin(value) == "stablehlo.transpose":
                original = self._strides_of(value.owner.operands[0])
                permutation = reader.integer_list(reader.attribute_text(value.owner, "permutation"))
                strides = tuple(original[dimension] for dimension in permutation)
            self._strides[value] = strides
        return self._strides[value]

    def classes_of_call(self, call: OperationUses, caller: RegionAnalysis) -> list[tuple[DimensionClass, list[tuple]]]:
        """Classes within a function, and the dimensions of the operands and results of the call that belong to them."""
        name = reader.called_function(call.operation)
        assert name is not None
        callee = self.of(name)
        groups: dict[int, tuple[DimensionClass, list[tuple]]] = {}
        for (array, value), outer_array in zip(callee.interface(self.uses_of_function(name)), caller.arrays_of(call)):
            for dimension in range(len(_shape(value))):
                properties = callee.class_of(array, dimension)
                groups.setdefault(id(properties), (properties, []))[1].append((outer_array, dimension))
        return list(groups.values())


def _shape(value) -> tuple[int, ...]:
    return () if reader.is_token(value) else reader.tensor_type(value)[0]
