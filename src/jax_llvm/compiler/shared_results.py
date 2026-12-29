"""Decides which results are stored because they are needed more than once.

Elementwise operations, slices etc. are deferred until a loop needs their
results, see ``tensors``.  This loop only calculates the elements that it needs.
If other loops need the same elements, or the same loop needs them again in
another iteration, they can be stored.  If the calculation is short, repeating
it takes less time than writing and reading the memory.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

from ..constants import constant, size_constant
from . import mlir_reader as reader
from .analysis import OperationUses
from .registry import ELEMENTWISE_OPERATIONS, VIEWS, estimated_time, is_deferred
from .tensors import MEMORY_TIME_PER_BYTE, STACK_ARRAY_LIMIT

if TYPE_CHECKING:
    from .region_copies import SplitRegion


# Temporary arrays are usually in a cache, since operations are divided into tiles.  Small ones stay in the fastest
# cache, so that it takes hardly any time to access them.
CACHED_MEMORY_TIME_PER_BYTE = constant(
    "shared_results.cached_memory_time_per_byte", 0.00625, (0.0001, 1), "ns for reading or writing a byte in a cache"
)
FAST_ARRAY_BYTES = size_constant(
    "shared_results.fast_array_bytes", 2048, (64, 1 << 20), "of an array that can be accessed without any delay"
)
# Memory accesses for storing an element: processors load the previous content as well before they write.
STORING = constant("shared_results.storing", 2.0, (0, 16), "memory accesses that take as long as storing an element")


def should_be_stored(count: float, time: float, size: int, element_bytes: int, concatenated_share: float = 0.0) -> bool:
    """Whether to store an array if each of its elements is needed ``count`` times on average.

    The calculation of an element takes ``time`` nanoseconds.  Concatenations of parts that are not in memory have to
    be stored, so it saves some time if this is not necessary for a share of the elements.
    """
    if count < 1.01:  # sums of shares are not exact
        return False
    memory_time = (
        CACHED_MEMORY_TIME_PER_BYTE.value * element_bytes if size * element_bytes > FAST_ARRAY_BYTES.value else 0
    )
    accesses = count + STORING.value - (1 + STORING.value) * concatenated_share
    return (count - 1) * time > accesses * memory_time


class SharedResults(NamedTuple):
    """What is known about the uses of arrays before any code is generated."""

    counts: dict  # array -> how often each element is needed on average
    deferred: Collection  # results that are not calculated before a loop needs them
    stored: set  # those of them that this loop should store


class _Array(NamedTuple):
    shape: tuple[int, ...]
    size: int  # number of elements, at least 1
    element_bytes: int
    is_small: bool  # whether it is stored on the stack
    reading_time: float  # nanoseconds for each element if the array is in memory


class _Step(NamedTuple):
    """What is known about an operation or a region, no matter which others are executed before and after it."""

    name: str  # empty for regions
    result: Any  # None if the operation always has a loop of its own
    time: float  # for each element of the result in nanoseconds, without its operands
    used_values: Sequence
    arrays: Sequence[_Array]  # the types of these values


class SharingAnalysis:
    """Finds shared results of steps that are executed one after the other.

    It remembers the types of arrays, since the same operations are usually part
    of several sequences that are considered.
    """

    def __init__(self) -> None:
        self._arrays: dict[Any, _Array] = {}
        self._steps: dict[OperationUses, _Step] = {}

    def find(self, steps: Sequence[OperationUses | SplitRegion], outputs: Iterable) -> SharedResults:
        """Consider steps whose ``outputs`` are needed by others later."""
        prepared = [self._step(step) for step in steps]
        times = self._times_per_element(prepared, stored=set())
        stored, counts = self._find(prepared, outputs, times)
        if stored:  # It does not take long to calculate others from them again.
            times = self._times_per_element(prepared, stored)
            stored, counts = self._find(prepared, outputs, times)
        return SharedResults(counts(), times.keys(), stored)

    def _find(self, steps: Sequence[_Step], outputs: Iterable, times: dict) -> tuple[set, Callable[[], dict]]:
        """Go through the steps in reverse order to find out how often each result is needed.

        Returns those that should be stored, and a function that provides how
        often each element of every array is needed on average.

        For small arrays, the number of steps that need them is decisive.  LLVM keeps
        them in registers, provided that simple loops calculate all of their elements.
        """
        stored = set()
        # value -> (loop, operations by which this loop accesses the elements) -> share of the elements that it needs.
        # A loop is identified by the number of the step that contains it, and the shape of the arrays that it reads.
        readers: dict = defaultdict(dict)
        for value in outputs:
            readers[value][(len(steps), self._array(value).shape), ()] = 1.0
        consumers = Counter([*outputs, *(value for step in steps for value in step.used_values)])
        # value -> share of its elements in concatenations that have to be stored if the value is not
        concatenated: dict = defaultdict(float)

        def count(value, array: _Array) -> float:
            shares = readers[value]
            # Some operations may be left over although nobody needs their results.
            return consumers[value] if array.is_small and shares else sum(shares.values())

        for position in range(len(steps) - 1, -1, -1):
            name, result, _, used_values, arrays = steps[position]
            if result is None or result not in times:
                for value, array in zip(used_values, arrays):
                    readers[value][(position, array.shape), ()] = 1.0
                    if name == "stablehlo.concatenate":
                        concatenated[value] = 1.0
                continue
            needed, own_array = readers[result], self._array(result)
            size, own_count = own_array.size, count(result, own_array)
            if should_be_stored(own_count, times[result], size, own_array.element_bytes, concatenated[result]):
                stored.add(result)
                needed = {(min(loop for loop, _ in needed), ()): 1.0}
            if name not in ELEMENTWISE_OPERATIONS:
                needed = {(loop, (position, *path)): share for (loop, path), share in needed.items()}
            is_view = name in VIEWS
            for value, array in zip(used_values, arrays):
                ratio, other = min(1.0, size / array.size), readers[value]
                for key, share in needed.items():
                    share *= ratio
                    if share > other.get(key, 0.0):
                        other[key] = share
                if is_view:
                    concatenated[value] = min(1.0, concatenated[value] + ratio * concatenated[result])
        return stored, lambda: {value: count(value, self._array(value)) for value in consumers}

    def _times_per_element(self, steps: Sequence[_Step], stored: Collection) -> dict:
        """Results of deferred operations -> nanoseconds for calculating an element from arrays in memory."""
        times: dict = {}
        for name, result, time, used_values, arrays in steps:
            # The parts of an array are only stored together if they have to be calculated.
            if result is None or (name == "stablehlo.concatenate" and not times.keys().isdisjoint(used_values)):
                continue
            time_for_operands = 0.0
            for value, array in zip(used_values, arrays):
                is_calculated = value in times and value not in stored
                time_for_operands += times[value] if is_calculated else array.reading_time
            times[result] = time + time_for_operands
        return times

    def _array(self, value) -> _Array:
        found = self._arrays.get(value)
        if found is None:
            array = reader.array_type(value)
            shape: tuple[int, ...] = ()
            size, element_bytes = 1, 0
            if array is not None:
                shape, size, element_bytes = array.shape, max(1, array.size), array.element_type.byte_size
            reading_time = MEMORY_TIME_PER_BYTE.value * element_bytes if shape else 0
            found = _Array(shape, size, element_bytes, size * element_bytes <= STACK_ARRAY_LIMIT.value, reading_time)
            self._arrays[value] = found
        return found

    def _step(self, step: OperationUses | SplitRegion) -> _Step:
        found = self._steps.get(step) if isinstance(step, OperationUses) else None
        if found is None:
            used_values = step.used_values
            arrays = [self._array(value) for value in used_values]
            if not isinstance(step, OperationUses):
                return _Step("", None, 0.0, used_values, arrays)
            name, result, time = step.name, None, 0.0
            if (name in VIEWS or is_deferred(step.operation)) and self._array(step.results[0]).shape != ():
                (result,) = step.results
                time = estimated_time(step.operation) / self._array(result).size
            found = self._steps[step] = _Step(name, result, time, used_values, arrays)
        return found
