"""Chooses the tiles into which a single thread divides its work, by estimating the time.

Tiles are worthwhile if the arrays of all units together exceed the cache.  How
large they should be depends on the size of a unit:

- If a unit consists of many numbers, for example a row of a grid, tiles often have
  to be as large as possible, because they overlap, or because innermost loops run
  over the units of a tile.  Smaller ones are better if there are loops whose
  variables would fit into the smallest cache then.
- If there are only a few numbers for each unit, for example the state of a small
  system, there is a wide range of suitable sizes.  Then tiles should at least fit
  into the smallest cache.  A loop that repeats some calculations is even faster
  if its variables stay in registers.
- A loop for a batch runs until its last element is finished.  It ends earlier for
  many of the tiles if these are small.

At the same time, the layout of the arrays may be changed, see ``batch_layout``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

from ..constants import constant, size_constant
from . import mlir_reader as reader
from .analysis import OperationUses
from .batch_layout import REARRANGING_TIME, has_short_rows
from .dimensions import DimensionClass, RegionAnalysis
from .execution_estimates import MAIN_MEMORY_TIME_PER_BYTE, SHARED_CACHE_BYTES, ExecutionEstimates, Loops
from .ir_builder import ELEMENTS_FOR_SIMD
from .parallel import CHEAP_PARTIAL_RESULTS
from .region_copies import Partition, Plan

# Operations of a single thread are divided into tiles if they take at least this many nanoseconds.  The second value is
# for loops that repeat some calculations many times.
MINIMUM_TILED_TIME = constant(
    "tiles.minimum_tiled_time", 20_000.0, (100, 10_000_000), "ns from which on a thread divides operations into tiles"
)
MINIMUM_ITERATED_TIME = constant(
    "tiles.minimum_iterated_time", 2_000.0, (100, 10_000_000), "the same for loops that repeat calculations many times"
)
# How much longer operations take if parts do not consist of contiguous elements, because the innermost loops become
# shorter and results have to be copied, or if their arrays do not fit into the cache.
NARROW_OVERHEAD = constant(
    "tiles.narrow_overhead", 0.2, (0, 4), "of the time if parts do not consist of contiguous elements"
)
UNCACHED_OVERHEAD = constant("tiles.uncached_overhead", 0.4, (0, 10), "of the time if arrays do not fit into the cache")
# Tiles that are smaller by this factor fit into the smallest cache.  Otherwise it takes some time (in nanoseconds) to
# exchange a byte with the next cache, and even more, relative to this, if the arrays do not fit into that one either.
SMALLEST_CACHE_SHARE = constant(
    "tiles.smallest_cache_share", 0.25, (0.01, 1), "of a tile that fits into the smallest cache", maximum=1
)
CACHE_TIME_PER_BYTE = constant(
    "tiles.cache_time_per_byte", 0.01, (0.0001, 1), "ns for exchanging a byte with the next cache"
)
SLOWER_CACHE_OVERHEAD = constant(
    "tiles.slower_cache_overhead", 0.5, (0, 10), "of this time if arrays do not fit into that one either"
)
LOOP_START_TIME = constant(
    "tiles.loop_start_time", 2.0, (0.1, 1000), "ns that a short loop needs in addition to those for its elements"
)
TILE_TIME = constant("tiles.tile_time", 60.0, (1, 10_000), "ns for each tile, no matter how large it is")
# Work that does not depend on the units takes longer than estimated by about this factor, because it mostly consists of
# operations with a few numbers that depend on each other.
SERIAL_OVERHEAD = constant(
    "tiles.serial_overhead", 3.0, (0.1, 100), "times as long as estimated for work that does not depend on the units"
)
# LLVM replaces loops over so few units by straight-line code.  If their arrays need at most this many bytes, most of
# their elements stay in registers.  This saves some time (in nanoseconds) for each byte that would be stored otherwise.
UNROLLED_UNITS = constant(
    "tiles.unrolled_units", 32, (1, 1024), "units up to which LLVM replaces a loop by straight-line code"
)
REGISTER_TILE_BYTES = size_constant(
    "tiles.register_tile_bytes",
    2560,
    (128, 64 << 10),
    "for the arrays of a tile, most of whose elements stay in registers",
)
REGISTER_GAIN_PER_BYTE = constant(
    "tiles.register_gain_per_byte", 0.01, (0.0001, 1), "ns that this saves for each byte that would be stored otherwise"
)
# How often a loop has to be repeated until all elements of a batch are finished is assumed to be proportional to this
# power of their number.  Tiles should not be smaller than the given size, because processors execute several
# instructions at the same time.
UNEVENNESS = constant(
    "tiles.unevenness", 0.1, (0, 1), "power of the number of units that the iterations of a loop are proportional to"
)
UNITS_PER_UNEVEN_TILE = constant(
    "tiles.units_per_uneven_tile", 16, (1, 1024), "units of a tile whose loops end at different times"
)
# If the batch is the last dimension, loops run over all of its elements before they turn to the next numbers.  Thus
# this many bytes of each element should fit into the cache.
BYTES_PER_UNIT = size_constant(
    "tiles.bytes_per_unit",
    64,
    (8, 4096),
    "of each unit that should fit into the cache if the batch is the last dimension",
)
# Shares of the time from which on a property of some of the operations matters for all of them
ITERATED_SHARE = constant(
    "tiles.iterated_share", 0.5, (0, 1), "of the time in loops that repeat calculations many times"
)
NARROW_SHARE = constant("tiles.narrow_share", 0.5, (0, 1), "of the time for arrays whose rows consist of units")
COMPACT_SHARE = constant("tiles.compact_share", 0.5, (0, 1), "of the time for arrays whose units have few elements")
# Relative to the time for the whole work
COPIED_TILE_OVERHEAD = constant(
    "tiles.copied_tile_overhead", 0.5, (0, 10), "of the time for a last tile that overlaps with the one before"
)
SMALL_TILE_OVERHEAD = constant(
    "tiles.small_tile_overhead", 0.05, (0, 1), "of the time if tiles are smaller than wanted"
)
WAITING_SHARE = constant(
    "tiles.waiting_share", 0.5, (0, 1), "of main_memory_time_per_byte that calculations hide but copies do not"
)
# The smallest shares of the time that have to be saved by another layout and by the whole plan, since these are only
# estimates
SMALLEST_LAYOUT_GAIN = constant(
    "tiles.smallest_layout_gain", 0.02, (0, 1), "of the time that another layout has to save"
)
SMALLEST_GAIN = constant("tiles.smallest_gain", 0.03, (0, 1), "of the time that tiles have to save", maximum=1)


def is_too_short_for_tiles(time: float) -> bool:
    """Whether tiles are certainly not worthwhile for operations that take so many nanoseconds."""
    return time < min(MINIMUM_ITERATED_TIME.value, MINIMUM_TILED_TIME.value)


def may_need_tiles(
    entries: Sequence[OperationUses], loops: Loops, estimates: ExecutionEstimates, tile_bytes: int
) -> bool:
    """Whether it may be worthwhile to divide operations, which become some ``loops`` otherwise."""
    time = estimates.total_time(entries)
    is_iterated = loops.iterated_time > ITERATED_SHARE.value * time
    if time < (MINIMUM_ITERATED_TIME.value if is_iterated else MINIMUM_TILED_TIME.value):
        return False
    sufficient_bytes = REGISTER_TILE_BYTES.value if is_iterated else SMALLEST_CACHE_SHARE.value * tile_bytes
    return loops.peak_bytes > sufficient_bytes or any(
        has_short_rows(entry) or estimates.has_unknown_duration(entry) for entry in entries
    )


def gain_of_layout(analysis: RegionAnalysis, divided: DimensionClass) -> float:
    """How many nanoseconds it saves to store some dimensions last, or zero if this is not worthwhile."""
    if analysis.has_batch_last:  # it has already been done
        return 0.0
    inputs, outputs = analysis.rearranged_arrays(divided.dimensions)
    gain = divided.saved_by_layout - REARRANGING_TIME.value * sum(map(reader.size_of, [*inputs, *outputs]))
    if sum(map(reader.whole_byte_size, inputs)) > SHARED_CACHE_BYTES.value:
        # A processor hardly waits for the main memory if it calculates something at the same time, unlike for copies.
        waiting_time = MAIN_MEMORY_TIME_PER_BYTE.value * WAITING_SHARE.value * sum(map(reader.byte_size, inputs))
        gain -= waiting_time * analysis.functions.estimates.costs.thread_count
    return gain if gain > SMALLEST_LAYOUT_GAIN.value * analysis.time else 0.0


class TileCosts:
    """Estimated durations of a region in nanoseconds if certain dimensions are divided."""

    def __init__(self, analysis: RegionAnalysis, divided: DimensionClass, loops: Loops, tile_bytes: int):
        self.analysis = analysis
        self.divided = divided
        self.loops = loops
        self.wanted_parts = loops.peak_bytes / tile_bytes  # each of them would fit into the cache
        self.wanted_parts_of_loops = loops.iteration_bytes / tile_bytes
        self.is_compact = _is_compact(analysis, divided)
        self.narrow_time = divided.time - divided.wide_time
        self.saved_time = gain_of_layout(analysis, divided)
        self.has_batch_last = self.saved_time > 0
        self.others = _other_classes(analysis, divided)

    def undivided_time(self, thread_count: int = 1) -> float:
        """Duration without a change of the layout, if several threads work on one long loop after the other."""
        time = self.analysis.time + LOOP_START_TIME.value * self.loops.count
        time += self.loops.duration(thread_count) - self.loops.time
        return time + self._cache_time(1, self.analysis.time * _uncached_share(1, self.wanted_parts))

    def time(self, partition: Partition, smallest_part: int) -> float:
        """Duration of all tiles; their sizes are multiples of ``smallest_part``."""
        total_time, divided_time, part_count = self.analysis.time, self.divided.time, partition.part_count
        repeated_time = SERIAL_OVERHEAD.value * max(
            0, total_time - divided_time
        )  # work that has to be done for every tile
        time = total_time + TILE_TIME.value * part_count + repeated_time * (part_count - 1) - self.saved_time
        time += divided_time * partition.repeated_unit_count / partition.unit_count
        time -= self.divided.uneven_time * (1 - part_count**-UNEVENNESS.value)
        is_vectorized_over_units = self.is_compact and (
            self.has_batch_last or self.narrow_time > NARROW_SHARE.value * divided_time
        )
        if is_vectorized_over_units and partition.units_per_part <= UNROLLED_UNITS.value:
            if self.loops.peak_bytes * partition.units_per_part <= REGISTER_TILE_BYTES.value * partition.unit_count:
                iterated_share = min(1, self.loops.iterated_time / total_time)
                time -= REGISTER_GAIN_PER_BYTE.value * self.loops.stored_bytes * iterated_share
        else:
            narrowest = partition.units_per_part if self.is_compact else smallest_part
            time += LOOP_START_TIME.value * self.loops.count * part_count
            time += NARROW_OVERHEAD.value * self.narrow_time * ELEMENTS_FOR_SIMD.value / narrowest
        return time + self._cache_time(part_count, 0 if self.is_compact else self._uncached_time(part_count))

    def suitable_numbers_of_parts(self) -> list[float]:
        """Different numbers above one, so that the arrays fit into one of the caches or into registers."""
        unit_count = self.divided.unit_count
        numbers = [self.wanted_parts, self.wanted_parts_of_loops / SMALLEST_CACHE_SHARE.value]
        if self.is_compact:
            numbers = [self.wanted_parts / SMALLEST_CACHE_SHARE.value]
            while numbers[-1] > 1:
                numbers.append(numbers[-1] / 2)
            if self.loops.iterated_time:
                largest_tile = UNITS_PER_UNEVEN_TILE.value if self.divided.uneven_time else UNROLLED_UNITS.value
                numbers.append(max(self.loops.peak_bytes / REGISTER_TILE_BYTES.value, unit_count / largest_tile))
        if self.divided.uneven_time:
            numbers.append(unit_count / smallest_uneven_part(self.analysis, self.divided))
        return [number for number in numbers if number > 1]

    def _cache_time(self, part_count: int, uncached_time: float) -> float:
        """Additional time because arrays have to be exchanged with slower caches or the main memory."""

        def exchange_time(transferred_bytes: float, wanted_parts: float) -> float:
            share = _uncached_share(part_count, wanted_parts / SMALLEST_CACHE_SHARE.value)
            share += SLOWER_CACHE_OVERHEAD.value * _uncached_share(part_count, wanted_parts)
            return CACHE_TIME_PER_BYTE.value * transferred_bytes * share

        stored_bytes = self.loops.stored_bytes
        exceeding_share = _uncached_share(part_count, self.loops.peak_bytes / SHARED_CACHE_BYTES.value)
        time = MAIN_MEMORY_TIME_PER_BYTE.value * stored_bytes * exceeding_share
        time += exchange_time(self.loops.handed_on_bytes, self.wanted_parts_of_loops)
        if self.is_compact:
            return time + exchange_time(stored_bytes, self.wanted_parts)
        return time + UNCACHED_OVERHEAD.value * uncached_time

    def _uncached_time(self, part_count: int) -> float:
        """Time for work on arrays that exceed the cache, even if each tile is divided again along another dimension."""
        total_time, share = self.analysis.time, _uncached_share(part_count, self.wanted_parts)
        times = [total_time * share]
        if total_time / part_count >= MINIMUM_TILED_TIME.value:
            for properties in self.others:
                other = self.analysis.with_independent_classes(properties)
                if not _has_cheap_reductions(self.analysis, other, part_count):
                    continue
                divided_time, other_count = (
                    min(other.time, total_time),
                    max(1, other.unit_count / ELEMENTS_FOR_SIMD.value),
                )
                smaller_share = _uncached_share(part_count * other_count, self.wanted_parts)
                times.append(divided_time * smaller_share + (total_time - divided_time) * share)
        return min(times)


def find_tiles(
    analysis: RegionAnalysis, candidate: DimensionClass, loops: Loops, tile_bytes: int, thread_count: int
) -> Plan | None:
    """The best way for a single thread to divide some dimensions.

    There can be a single tile if it is sufficient to change the layout of the arrays.  The result is None if it is
    better to do nothing or to distribute each of the ``loops`` among several threads.
    """
    divided = analysis.with_independent_classes(candidate)
    dimensions, reductions, unit_count = divided.dimensions, divided.reductions, divided.unit_count
    costs, plans = TileCosts(analysis, divided, loops, tile_bytes), []
    if costs.has_batch_last and unit_count * BYTES_PER_UNIT.value <= tile_bytes:
        time = costs.undivided_time() - costs.saved_time
        plans.append(Plan(dimensions, (), Partition(unit_count, unit_count), time, has_batch_last=True))
    if _has_cheap_reductions(analysis, divided):
        # Any size is suitable unless the vectorized loops run over the units.
        is_vectorized_over_units = costs.is_compact or costs.has_batch_last
        smallest_parts = (ELEMENTS_FOR_SIMD.value,) if is_vectorized_over_units else (1, ELEMENTS_FOR_SIMD.value)
        for smallest_part, wanted_parts in itertools.product(smallest_parts, costs.suitable_numbers_of_parts()):
            partition = _tiles_of_suitable_size(unit_count, wanted_parts, smallest_part)
            if partition.part_count > 1:
                time = costs.time(partition, smallest_part)
                plans.append(Plan(dimensions, reductions, partition, time, costs.has_batch_last))
    best = min(plans, key=lambda plan: plan.time, default=None)
    is_worthwhile = best is not None and best.time < (1 - SMALLEST_GAIN.value) * costs.undivided_time(thread_count)
    return best if is_worthwhile else None


def smallest_uneven_part(analysis: RegionAnalysis, divided: DimensionClass) -> int:
    """How many units should stay together if they are loops that do not end at the same time."""
    if _is_compact(analysis, divided):
        return UNITS_PER_UNEVEN_TILE.value
    # If the units are batches themselves, for example the rows of an image, each of them can be divided again.
    return 1 if any(other.uneven_time for other in _other_classes(analysis, divided)) else ELEMENTS_FOR_SIMD.value


def _has_cheap_reductions(analysis: RegionAnalysis, divided: DimensionClass, part_count: int = 1) -> bool:
    """Whether each of some parts can be divided into tiles even if operations combine the results of all units."""
    partial_elements = sum(reader.size_of(entry.results[0]) for entry in divided.reductions) / part_count
    return analysis.final_reductions.issuperset(divided.reductions) and partial_elements <= CHEAP_PARTIAL_RESULTS.value


def _is_compact(analysis: RegionAnalysis, divided: DimensionClass) -> bool:
    return divided.compact_time > COMPACT_SHARE.value * analysis.time


def _other_classes(analysis: RegionAnalysis, divided: DimensionClass) -> list[DimensionClass]:
    """Other dimensions that the parts can be divided along."""
    dimensions = divided.dimensions.items()
    return [other for other in analysis.separable_classes if not other.dimensions.items() <= dimensions]


def _uncached_share(part_count: float, wanted_parts: float) -> float:
    """Share of the work on arrays that exceed the cache, although they are divided into some parts."""
    return 0 if part_count >= wanted_parts else 1 - part_count / wanted_parts


def _tiles_of_suitable_size(unit_count: int, wanted_parts: float, smallest_part: int) -> Partition:
    """Tiles of at most the wanted size, which consist of a multiple of ``smallest_part`` units.

    Smaller ones are better if larger ones would overlap.
    """
    if unit_count <= smallest_part:
        return Partition(unit_count, unit_count)
    largest = max(1, int(unit_count / wanted_parts) // smallest_part)
    sizes = [multiple * smallest_part for multiple in range(-(-largest // 2), largest + 1)]

    def additional_time(tiles: Partition) -> float:
        """Rough estimate, relative to the time for the whole work."""
        repeated_share = tiles.repeated_unit_count / unit_count
        copied_share = tiles.has_overlap / tiles.part_count  # the last tile uses extra memory
        additional_parts = SMALL_TILE_OVERHEAD.value * tiles.part_count / wanted_parts
        return repeated_share + COPIED_TILE_OVERHEAD.value * copied_share + additional_parts

    return min((Partition(unit_count, size) for size in sizes), key=additional_time)
