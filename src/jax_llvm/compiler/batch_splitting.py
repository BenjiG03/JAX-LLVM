"""Splits calculations for batches into parts that several threads can execute.

``jax.vmap`` adds a dimension to all arrays, and many programs work on batches
anyway.  If the elements along this dimension do not depend on each other,
copies of a loop can run at the same time, each for a part of the batch.  Sums
and similar reductions over the batch are possible, too, but the threads have to
exchange partial results then.

Sequences of operations are treated in the same way.  This is faster than
distributing the operations one after the other, because the threads need to be
started only once and find most of the data in their caches.  If the arrays are
too large for this, each thread works on one tile after the other: it divides
its part along another dimension.  Finally, it may be worthwhile to change the
layout of the arrays for a tile, see ``batch_layout``.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Collection, Sequence, Set
from dataclasses import dataclass, field

from ..constants import constant
from . import mlir_reader as reader
from .analysis import BlockUses, OperationUses
from .batched_loops import reduction_operation
from .dimensions import DimensionClass, RegionAnalysis, add_dimension_rules
from .execution_estimates import Loops
from .grouping import divide_into_stages, is_view
from .ir_builder import ELEMENTS_FOR_SIMD, VECTOR_LENGTH
from .parallel import CHEAP_PARTIAL_RESULTS, combination_time
from .region_copies import Partition, Plan, RegionCopy, SplitRegion
from .tensors import MEMORY_TIME_PER_BYTE
from .tiles import (
    NARROW_OVERHEAD,
    SMALLEST_GAIN,
    find_tiles,
    gain_of_layout,
    is_too_short_for_tiles,
    may_need_tiles,
    smallest_uneven_part,
)

# Limits for the time that is spent on looking for groups of operations.
MAXIMUM_ATTEMPTS = constant(
    "batch_splitting.maximum_attempts", 8, (1, 64), "attempts to find a group of operations that can be divided"
)
MAXIMUM_NESTING = constant("batch_splitting.maximum_nesting", 8, (0, 64), "levels of divided groups within each other")
# A single thread may treat loops that take more than this part of the time separately from the operations around them,
# since other tiles may be best for them.
LONG_LOOP_SHARE = constant(
    "batch_splitting.long_loop_share", 0.5, (0, 1), "share of the time from which on a thread treats a loop separately"
)

# Threads execute parts of a group if this is estimated to take less than this share of the time that one thread needs.
SHARE_OF_SEQUENTIAL_TIME = constant(
    "batch_splitting.share_of_sequential_time",
    0.9,
    (0, 1),
    "share of the time of one thread that several may need for a group",
)

# Groups are regarded as uneven if loops whose iterations depend on the data take more than this share of the time.
UNEVEN_SHARE = constant("batch_splitting.uneven_share", 0.5, (0, 1), "of the time in loops that end at different times")
REPEATED_WORK = constant(
    "batch_splitting.repeated_work",
    10.0,
    (0.1, 1000),
    "times the work repeated by all parts that a part has to contain",
)
WIDE_SHARE = constant(
    "batch_splitting.wide_share", 0.5, (0, 1), "of the time for wide arrays below which parts have to fill registers"
)

# Work is distributed more evenly if one of the threads would get this many times its share.
LARGEST_IMBALANCE = constant(
    "batch_splitting.largest_imbalance", 1.05, (1, 4), "times its share of the work that one of the threads may get"
)

Step = OperationUses | SplitRegion


@dataclass
class _Choice:
    """Dimensions that can be split at the same time, because they consist of the same number of units."""

    classes: list[DimensionClass] = field(default_factory=list)
    arrays: set = field(default_factory=set)
    entries: set[OperationUses] = field(default_factory=set)
    saved_time: float = 0.0

    def add_if_independent(self, properties: DimensionClass, saved_time: float) -> None:
        if self.arrays.isdisjoint(properties.dimensions) and self.entries.isdisjoint(properties.obstacles):
            self.classes.append(properties)
            self.arrays.update(properties.dimensions)
            self.entries.update(properties.entries)
            self.saved_time += saved_time


def _saved_time(properties: DimensionClass, part_count: float) -> float:
    """By how many nanoseconds the longest of several parts is shorter than the undivided operations."""
    arrays: set = set()  # those that have to be stored as a whole because of operations that prevent a division
    for obstacle in properties.obstacles:
        arrays.update(obstacle.used_values)
        if not is_view(obstacle):
            arrays.update(obstacle.results)
    stored_bytes = sum(reader.byte_size(array) for array in arrays if array in properties.dimensions)
    narrow_time = properties.time - properties.wide_time
    remaining_time = properties.time / min(properties.unit_count, part_count)
    return (
        properties.time
        - remaining_time
        - NARROW_OVERHEAD.value * narrow_time
        - MEMORY_TIME_PER_BYTE.value * stored_bytes
    )


def _balanced_size(unit_count: int, size: int, smallest_size: int, multiple: int, thread_count: int) -> int:
    """The size of parts that is closest to the given one if all threads should get about the same number of units.

    For example, 16 threads need four rounds for 400 units in parts of 8, but the last round consists of two parts only.
    Parts of 5 units take 5 rounds.
    """

    def longest_share(size: int) -> int:
        part_count = -(-unit_count // size)
        return -(-part_count // thread_count) * size

    if longest_share(size) <= LARGEST_IMBALANCE.value * unit_count / thread_count:
        return size
    sizes = range(-(-max(smallest_size, size // 2, 1) // multiple) * multiple, 2 * size + 1, multiple)
    return min((size, *sizes), key=lambda other: (longest_share(other), abs(other - size)))


class BatchSplitter:
    """Decides how to split the loops and other operations of a program."""

    def __init__(self, lowering):
        self.lowering = lowering
        # Those whose operations Shardy has not analyzed yet; at first, this is the whole module.
        self.functions_without_rules: list = [lowering.mlir_module]
        self.failures: list[str] = []  # reasons why operations could not be copied, for tests
        self.copy_numbers = itertools.count()
        self._separate_analyses: dict[OperationUses, RegionAnalysis] = {}
        self._loops: dict[tuple, SplitRegion | None] = {}
        self._steps: dict[tuple, Sequence[Step]] = {}

    @property
    def estimates(self):
        return self.lowering.analyses.estimates

    def _analyze(self, entries: Sequence[OperationUses], outputs: Collection = ()) -> RegionAnalysis:
        while self.functions_without_rules:
            add_dimension_rules(self.functions_without_rules.pop())
        return RegionAnalysis.of_operations(self.lowering.analyses, entries, outputs)

    def _suits_threads(self, entries: Sequence[OperationUses]) -> bool:
        return self.lowering.parallel.chunk_count(self.estimates.total_time(entries)) > 1

    def _is_too_short(self, entries: Sequence[OperationUses]) -> bool:
        """Whether splitting some operations is out of the question, no matter which loops they become otherwise."""
        return not self._suits_threads(entries) and is_too_short_for_tiles(self.estimates.total_time(entries))

    def _is_long_enough(self, entries: Sequence[OperationUses], loops: Loops) -> bool:
        """Whether it may be worthwhile to split operations, which become some ``loops`` otherwise."""
        return self._suits_threads(entries) or may_need_tiles(entries, loops, self.estimates, self.lowering.tile_bytes)

    def split_loop(self, block: BlockUses, loop: OperationUses, time_limit: float = math.inf) -> SplitRegion | None:
        """None if this is impossible, not worthwhile or takes longer than ``time_limit``."""
        key = loop, self.lowering.parallel.thread_count
        if key not in self._loops:
            self._loops[key] = None
            analysis, plan = self._plan_for_loop(block, loop)
            if analysis is not None and plan is not None and plan.time < time_limit:
                self._loops[key] = RegionCopy(self, block, [loop], analysis, plan).finish()
        return self._loops[key]

    def _plan_for_loop(self, block: BlockUses, loop: OperationUses) -> tuple[RegionAnalysis | None, Plan | None]:
        """The best way to split a single loop, if there is any that is worthwhile."""
        if self._is_too_short([loop]):
            return None, None
        loops = self.estimates.loops_of_operation(loop, is_in_order=True)
        if not self._is_long_enough([loop], loops):
            return None, None
        if loop not in self._separate_analyses:
            self._separate_analyses[loop] = self._analyze([loop], block.results_for_others([loop]))
        analysis = self._separate_analyses[loop]
        return analysis, self._best_plan([loop], analysis, loops, self.lowering.parallel.time_limit(analysis.time))

    # -- groups of operations -------------------------------------------------------

    def steps(self, block: BlockUses) -> Sequence[Step]:
        """The operations of a block; those that are executed together for parts of a batch are replaced by regions."""
        key = block, self.lowering.parallel.thread_count
        if key not in self._steps:
            *entries, terminator = block.operations
            constants = [entry for entry in entries if entry.is_constant]
            arranged = self._arrange(block, [entry for entry in entries if not entry.is_constant])
            is_changed = any(isinstance(step, SplitRegion) for step in arranged)
            self._steps[key] = [*constants, *arranged, terminator] if is_changed else block.operations
        return self._steps[key]

    def _arrange(self, block: BlockUses, entries: Sequence[OperationUses], nesting: int = 0) -> Sequence[Step]:
        """Replace groups of operations by regions as far as this is worthwhile."""
        if nesting >= MAXIMUM_NESTING.value:
            return entries
        candidates = [entry for entry in entries if not self.lowering.functions.effects(entry)]
        if long_loops := self._long_loops(candidates):
            others = [entry for entry in candidates if entry not in long_loops]
            if self.estimates.total_time(others) > SMALLEST_GAIN.value * self.estimates.total_time(candidates):
                if steps := self._arrange_groups(block, entries, candidates, nesting, long_loops):
                    return steps
            candidates = others
        return self._arrange_groups(block, entries, candidates, nesting) or entries

    def _long_loops(self, entries: Sequence[OperationUses]) -> set[OperationUses]:
        """Loops that a single thread might rather execute on their own."""
        found: set[OperationUses] = set()
        if self.lowering.parallel.thread_count > 1:
            return found
        loop_times = {entry: time for entry in entries if (time := self.estimates.longest_loop(entry))}
        remaining_time = self.estimates.total_time(entries)
        for entry, time in sorted(loop_times.items(), key=lambda item: item[1], reverse=True):
            if time <= LONG_LOOP_SHARE.value * remaining_time:
                break
            found.add(entry)
            remaining_time -= self.estimates.time(entry)
        return found

    def _arrange_groups(
        self,
        block: BlockUses,
        entries: Sequence[OperationUses],
        candidates: Sequence[OperationUses],
        nesting: int,
        long_loops: Set[OperationUses] = frozenset(),
    ) -> Sequence[Step]:
        """The steps with groups of some ``candidates``, or nothing if there are none.

        If there are ``long_loops``, at least one of them has to belong to a group.
        """
        chosen = self._dimensions_to_split(block, candidates)
        related = {entry for properties in chosen for entry in properties.entries}
        if not chosen or (long_loops and related.isdisjoint(long_loops)):
            return []
        reductions = {entry for properties in chosen for entry in properties.reductions}
        stages = divide_into_stages(block, entries, related, reductions, self.lowering.functions.effects)
        groups: dict[int, Sequence[Step]] = {}  # position of the stage -> what has become of its group
        if long_loops:
            for position, stage in enumerate(stages):
                if not long_loops.isdisjoint(stage.group):
                    separate_time = self._separate_time(block, stage.group, long_loops)
                    groups[position] = self._split_group(block, stage.group, (1 - SMALLEST_GAIN.value) * separate_time)
            if not any(isinstance(step, SplitRegion) for steps in groups.values() for step in steps):
                return []
        steps: list[Step] = []
        for position, stage in enumerate(stages):
            steps += self._arrange(block, stage.others, nesting + 1)
            steps += groups[position] if position in groups else self._split_group(block, stage.group)
        return steps

    def _wanted_parts(self, block: BlockUses, entries: Sequence[OperationUses]) -> float:
        """The number of threads or, if there is only one, of tiles.

        1 means that it is not worthwhile to split the operations.
        """
        thread_count = self.lowering.parallel.thread_count
        if self._suits_threads(entries):
            return thread_count
        if self._is_too_short(entries):
            return 1
        loops = self.estimates.loops(entries, block.results_for_others(entries))
        if not self._is_long_enough(entries, loops):
            return 1
        return thread_count if thread_count > 1 else max(2, loops.peak_bytes / self.lowering.tile_bytes)

    def _dimensions_to_split(self, block: BlockUses, candidates: Sequence[OperationUses]) -> list[DimensionClass]:
        """The dimensions whose division saves most of the time."""
        for _ in range(MAXIMUM_ATTEMPTS.value):
            wanted_parts = self._wanted_parts(block, candidates)
            if wanted_parts == 1:
                break
            analysis = self._analyze(candidates)
            chosen = self._most_important_classes(analysis, wanted_parts)
            obstacles = {entry for properties in chosen for entry in properties.obstacles}
            for properties in chosen:
                obstacles.update(
                    entry for entry in properties.reductions if reduction_operation(entry.operation) is None
                )
            if not obstacles:
                return chosen
            candidates = [entry for entry in candidates if entry not in obstacles]
        return []

    def _most_important_classes(self, analysis: RegionAnalysis, wanted_parts: float) -> list[DimensionClass]:
        saved_times = [
            (_saved_time(properties, wanted_parts), properties)
            for properties in analysis.classes
            if properties.unit_count > 1 and (properties.obstacles or not properties.is_inseparable)
        ]
        choices: dict[int, _Choice] = defaultdict(_Choice)  # by number of units
        for saved_time, properties in sorted(saved_times, key=lambda pair: pair[0], reverse=True):
            if saved_time > 0:
                choices[properties.unit_count].add_if_independent(properties, saved_time)
        best = max(choices.values(), key=lambda choice: choice.saved_time, default=None)
        return best.classes if best else []

    def _split_group(
        self, block: BlockUses, entries: Sequence[OperationUses], time_limit: float = math.inf
    ) -> Sequence[Step]:
        """The operations themselves if it is better to distribute one after the other, or if it takes too long."""
        if len(entries) < 2 and not any(reader.called_function(entry.operation) for entry in entries):
            return entries
        if self._is_too_short(entries):
            return entries
        outputs = block.results_for_others(entries)
        loops = self.estimates.loops(entries, outputs)
        if loops.is_single or not self._is_long_enough(entries, loops):
            return entries
        analysis = self._analyze(entries, outputs)
        parallel = self.lowering.parallel
        # A group needs no clear advantage over separate parallel loops, because it makes better use of the caches.
        parallel_time_limit = min(
            parallel.time_limit(loops.duration(parallel.thread_count), share=1),
            parallel.time_limit(analysis.time, SHARE_OF_SEQUENTIAL_TIME.value),
        )
        plan = self._best_plan(entries, analysis, loops, parallel_time_limit)
        if plan is None or plan.time >= time_limit:
            return entries
        region = RegionCopy(self, block, entries, analysis, plan).finish()
        return entries if region is None else [region]

    def _separate_time(
        self, block: BlockUses, entries: Sequence[OperationUses], long_loops: Collection[OperationUses]
    ) -> float:
        """Duration in nanoseconds if ``long_loops`` are divided on their own, and the other operations are not."""
        time = 0.0
        for entry in entries:
            plan = self._plan_for_loop(block, entry)[1] if entry in long_loops else None
            time += plan.time if plan else self.estimates.time(entry)
        return time

    # -- plans ----------------------------------------------------------------------

    def _best_plan(self, *arguments) -> Plan | None:
        return min(self.plans(*arguments), key=lambda plan: plan.time, default=None)

    def plans(
        self, entries: Sequence[OperationUses], analysis: RegionAnalysis, loops: Loops, parallel_time_limit: float
    ) -> list[Plan]:
        """All sensible ways to split some operations, which become some ``loops`` otherwise.

        Several threads are only used if this takes less than the given time.
        """
        parallel, tile_bytes = self.lowering.parallel, self.lowering.tile_bytes
        candidates: dict[tuple[int, bool], DimensionClass] = {}
        for properties in analysis.separable_classes:
            candidates.setdefault((properties.unit_count, bool(properties.reductions)), properties)
        plans: list[Plan] = []
        if parallel.thread_count > 1:
            parallel_plans = [self._parallel_parts(analysis, candidate, loops) for candidate in candidates.values()]
            plans += [p for p in parallel_plans if p.partition.part_count > 1 and p.time < parallel_time_limit]
        if may_need_tiles(entries, loops, self.estimates, tile_bytes):
            tiles = [
                find_tiles(analysis, candidate, loops, tile_bytes, parallel.thread_count)
                for candidate in candidates.values()
            ]
            plans += [plan for plan in tiles if plan is not None]
        return plans

    def _parallel_parts(self, analysis: RegionAnalysis, candidate: DimensionClass, loops: Loops) -> Plan:
        parallel, unit_count = self.lowering.parallel, candidate.unit_count
        combined = analysis.with_independent_classes(candidate)
        dimensions, reductions = combined.dimensions, combined.reductions
        separable_time, wide_time = min(combined.time, analysis.time), combined.wide_time
        repeated_time = analysis.time - separable_time  # work that every part has to do
        exchange_time = sum(time for entry, time in reductions.items() if entry not in analysis.final_reductions)
        if exchange_time:
            partition = Partition(unit_count, -(-unit_count // min(parallel.team_size, unit_count)))
            time = separable_time / partition.part_count + repeated_time + exchange_time
            return Plan(dimensions, reductions, partition, time, is_parallel=True, exchanges_data=True)

        is_uneven = combined.uneven_time > UNEVEN_SHARE.value * analysis.time
        part_count = parallel.chunk_count(analysis.time, loops.peak_bytes, is_uneven)
        # Up to the number of threads, repeated work is done at the same time.  Beyond that it takes additional time.
        part_count = min(
            part_count, max(parallel.thread_count, int(separable_time / (REPEATED_WORK.value * repeated_time + 1)))
        )
        partial_elements = sum(reader.size_of(entry.results[0]) for entry in reductions)
        if partial_elements > CHEAP_PARTIAL_RESULTS.value:
            part_count = min(part_count, parallel.thread_count)
        units_per_part, smallest_part, multiple = -(-unit_count // part_count), 1, 1
        if is_uneven:
            smallest_part = smallest_uneven_part(analysis, combined)
        elif candidate.wide_time < WIDE_SHARE.value * candidate.time:  # most of the vectorized loops run over the units
            smallest_part = ELEMENTS_FOR_SIMD.value
        elif unit_count >= ELEMENTS_FOR_SIMD.value * parallel.team_size and gain_of_layout(analysis, combined):
            smallest_part = ELEMENTS_FOR_SIMD.value  # they will do so with another layout
        if smallest_part > 1:
            smallest_part = min(-(-unit_count // parallel.team_size), smallest_part)
            units_per_part = max(units_per_part, smallest_part)
            if units_per_part > VECTOR_LENGTH.value:
                multiple = VECTOR_LENGTH.value
                units_per_part = min(unit_count, -(-units_per_part // multiple) * multiple)
        units_per_part = _balanced_size(unit_count, units_per_part, smallest_part, multiple, parallel.thread_count)
        partition = Partition(unit_count, units_per_part)
        if units_per_part < ELEMENTS_FOR_SIMD.value:  # short loops are slower, and threads have to share cache lines
            separable_time += max(0, separable_time - wide_time) * (ELEMENTS_FOR_SIMD.value / units_per_part - 1)
        rounds = math.ceil(partition.part_count / parallel.thread_count)
        time = rounds * (separable_time / partition.part_count + repeated_time)
        time += combination_time(partial_elements, partition.part_count)
        return Plan(dimensions, reductions, partition, time, is_parallel=True)
