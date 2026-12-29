"""Describes convolutions, and finds the fastest method to compute them.

Every element of the result is a sum of products.  Like for products of
matrices, blocks of elements stay in SIMD registers until their sums are
complete, see ``matrix_kernel``.  There are many ways to choose these blocks:
the elements in a register can be neighbors along any dimension of the result,
or belong to the same sum.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
from collections.abc import Iterator, Sequence, Set
from dataclasses import dataclass

from ...constants import constant, size_constant
from .. import mlir_reader as reader
from . import matrix_kernel
from .matrix_kernel import Dependences, best_block_size
from .windows import Window

# Dimensions of the places in a result, see ``Convolution``; the spatial dimensions follow
BATCH, GROUP, OUTPUT, FIRST_POSITION = range(4)

MAXIMUM_PARTS = constant(
    "convolution_methods.maximum_parts",
    16,
    (1, 256),
    "parts of a convolution with gaps between the elements of the input",
)
SMALL_WEIGHTS = size_constant(
    "convolution_methods.small_weights",
    16 << 10,
    (1 << 10, 1 << 20),
    "of weights that fit into the fastest cache together with other data",
)
LARGE_WEIGHTS = size_constant(
    "convolution_methods.large_weights",
    256 << 10,
    (16 << 10, 64 << 20),
    "of weights that do not fit into the caches of a processor core",
)
# Estimated durations in nanoseconds
COPYING_TIME_PER_BYTE = constant(
    "convolution_methods.copying_time_per_byte", 0.04, (0.001, 10), "ns if neighboring elements remain neighbors"
)
REARRANGING_TIME = constant(
    "convolution_methods.rearranging_time", 0.5, (0.01, 100), "ns for each element if they do not"
)
SCATTERING_TIME = constant(
    "convolution_methods.scattering_time", 0.3, (0.01, 100), "ns for storing an element of a register separately"
)
ADDING_TIME = constant(
    "convolution_methods.adding_time", 1.0, (0.01, 100), "ns for the sum of the elements in a register"
)
# Relative to the estimated time
INCOMPLETE_WINDOW_OVERHEAD = constant(
    "convolution_methods.incomplete_window_overhead", 0.1, (0, 4), "of the time if the number of steps varies"
)
DISTANT_ROWS_OVERHEAD = constant(
    "convolution_methods.distant_rows_overhead", 1.0, (0, 10), "of the time if rows displace each other from the caches"
)
LARGE_DISTANCE = size_constant(
    "convolution_methods.large_distance", 4096, (64, 64 << 10), "between rows that displace each other from the caches"
)
UNALIGNED_WINDOWS_OVERHEAD = constant(
    "convolution_methods.unaligned_windows_overhead",
    0.4,
    (0, 4),
    "of the time if windows begin anywhere in the rows of the input",
)
SCATTERED_WEIGHTS_OVERHEAD = constant(
    "convolution_methods.scattered_weights_overhead",
    0.15,
    (0, 4),
    "of the time if elements of large weights are read one by one",
)


@dataclass(frozen=True)
class Convolution:
    """How the elements of the input, the weights and the result are related.

    The place of an element in the result consists of its number in the batch, its group, its number among the outputs
    of the group, and the position of the window.  The element is a sum over steps.  A step consists of a feature of the
    input and the offsets within the window.
    """

    # Which dimensions of the arrays contain the batch or the outputs, the features, and the spatial dimensions
    input_order: Sequence[int]
    weight_order: Sequence[int]
    result_order: Sequence[int]
    place_shape: Sequence[int]
    feature_count: int  # in each group
    has_batch_groups: bool  # whether the groups share the batch of the input instead of its features
    window: Window
    is_reversed: Sequence[bool]

    @classmethod
    def of(cls, operation) -> Convolution:
        input_order, weight_order, result_order = orders = [
            _order(layout) for layout in reader.convolution_layouts(operation)
        ]
        shapes = [reader.tensor_type(value)[0] for value in (*operation.operands, *operation.results)]
        (_, features, *spatial), (_, _, *sizes), (batch, outputs, *positions) = (
            [shape[dimension] for dimension in order] for shape, order in zip(shapes, orders)
        )

        def attribute(name: str) -> list[int]:
            return reader.integer_list(reader.attribute_text(operation, name)) or [1] * len(spatial)

        strides, gaps, dilations = map(attribute, ("window_strides", "lhs_dilation", "rhs_dilation"))
        padding = reader.padding_pairs(operation, "padding", len(spatial))
        reversals = re.findall(r"true|false", reader.attribute_text(operation, "window_reversal"))
        feature_groups = reader.integer_attribute(operation, "feature_group_count", 1)
        batch_groups = reader.integer_attribute(operation, "batch_group_count", 1)
        groups = feature_groups * batch_groups
        return cls(
            input_order,
            weight_order,
            result_order,
            place_shape=[batch, groups, outputs // groups, *positions],
            feature_count=features // feature_groups,
            has_batch_groups=batch_groups > 1,
            window=Window(spatial, sizes, strides, gaps, dilations, padding),
            is_reversed=[word == "true" for word in reversals] or [False] * len(spatial),
        )

    @property
    def step_shape(self) -> list[int]:
        return [self.feature_count, *self.window.sizes]

    @property
    def product_count(self) -> int:
        return math.prod(self.place_shape) * math.prod(self.step_shape)

    @property
    def input_shape(self) -> list[int]:
        batch, groups, *_ = self.place_shape
        batch_groups, feature_groups = (groups, 1) if self.has_batch_groups else (1, groups)
        sizes = [batch * batch_groups, self.feature_count * feature_groups, *self.window.input_shape]
        return in_order(self.input_order, sizes)

    # The following methods describe for each dimension of the places and steps which dimension of an array contains it,
    # and how far neighbors are apart there.

    def input_steps(self) -> list[tuple[int, int]]:
        batch, feature, *spatial = self.input_order
        group = (batch, self.place_shape[BATCH]) if self.has_batch_groups else (feature, self.feature_count)
        positions, offsets = zip(spatial, self.window.strides), zip(spatial, self.window.dilations)
        return [(batch, 1), group, (batch, 0), *positions, (feature, 1), *offsets]

    def weight_steps(self) -> list[tuple[int, int]]:
        output, feature, *spatial = self.weight_order
        offsets = zip(spatial, (-1 if is_reversed else 1 for is_reversed in self.is_reversed))
        group = output, self.place_shape[OUTPUT]
        return [(output, 0), group, (output, 1), *((output, 0) for _ in spatial), (feature, 1), *offsets]

    def result_steps(self) -> list[tuple[int, int]]:
        batch, output, *spatial = self.result_order
        return [(batch, 1), (output, self.place_shape[OUTPUT]), (output, 1), *((dimension, 1) for dimension in spatial)]

    # -- incomplete windows -----------------------------------------------------------------

    def incomplete_dimensions(self) -> dict[int, tuple[int, int]]:
        """Dimensions of the places along which some windows are only partly filled, and the range of the others."""
        incomplete = {}
        for number, position_count in enumerate(self.place_shape[FIRST_POSITION:]):
            interior = self.window.interior(number, position_count)
            if interior != (0, position_count):
                incomplete[FIRST_POSITION + number] = interior
        return incomplete

    def with_complete_windows(self) -> tuple[Convolution, list[int]]:
        """The same convolution for an input that is surrounded by zeros, so that all windows lie within it.

        Also returns the number of zeros at the beginning of each dimension of the input.
        """
        window, input_shape, zeros_before, padding = self.window, [], [0, 0], []
        for number, position_count in enumerate(self.place_shape[FIRST_POSITION:]):
            gap, (low, _) = window.base_dilations[number], window.padding[number]
            before = max(0, low // gap)
            low -= before * gap
            last = (position_count - 1) * window.strides[number] + (window.sizes[number] - 1) * window.dilations[number]
            input_shape.append(max(before + window.input_shape[number], (last - low) // gap + 1))
            padding.append((low, 0))
            zeros_before.append(before)
        window = dataclasses.replace(window, input_shape=input_shape, padding=padding)
        return dataclasses.replace(self, window=window), in_order(self.input_order, zeros_before)

    # -- gaps between the elements of the input ---------------------------------------------

    def with_filled_gaps(self) -> Convolution:
        """The same convolution for an input that contains zeros instead of the gaps."""
        window = self.window
        input_shape = [max(0, (size - 1) * gap + 1) for size, gap in zip(window.input_shape, window.base_dilations)]
        window = dataclasses.replace(window, input_shape=input_shape, base_dilations=[1] * len(input_shape))
        return dataclasses.replace(self, window=window)

    def parts(self) -> list[Part]:
        """Convolutions without gaps for some of the positions each; none if there would be too many of them."""
        window, rank = self.window, len(self.window.sizes)
        gaps = window.base_dilations
        if max(gaps, default=1) == 1:
            return [Part(self, [0] * rank, [0] * rank)]
        if math.prod(gaps) > MAXIMUM_PARTS.value or any(math.gcd(*pair) > 1 for pair in zip(gaps, window.dilations)):
            return []
        parts = []
        for choice in itertools.product(*map(self._positions_with_equal_offsets, range(rank))):
            first_positions, position_counts, first_offsets, sizes, padding = map(list, zip(*choice))
            new_window = dataclasses.replace(window, sizes=sizes, base_dilations=[1] * rank, padding=padding)
            place_shape = [*self.place_shape[:FIRST_POSITION], *position_counts]
            first_weights = [
                old_size - 1 - first - gap * (size - 1) if is_reversed else first
                for old_size, first, gap, size, is_reversed in zip(
                    window.sizes, first_offsets, gaps, sizes, self.is_reversed
                )
            ]
            convolution = dataclasses.replace(self, window=new_window, place_shape=place_shape)
            parts.append(Part(convolution, first_positions, first_weights))
        return parts

    def _positions_with_equal_offsets(self, number: int) -> Iterator[tuple[int, int, int, int, tuple[int, int]]]:
        """Positions along a spatial dimension at which the same offsets coincide with elements of the input.

        Yields the first position, the number of positions, the first offset, the number of offsets, and the padding
        around the input without gaps.
        """
        window, position_count = self.window, self.place_shape[FIRST_POSITION + number]
        size, gap, dilation = window.sizes[number], window.base_dilations[number], window.dilations[number]
        stride, (low, _) = window.strides[number], window.padding[number]
        for first_position in range(min(gap, position_count)):
            start = first_position * stride - low
            first_offset = next(offset for offset in range(gap) if (start + offset * dilation) % gap == 0)
            positions = math.ceil((position_count - first_position) / gap)
            offsets = max(0, math.ceil((size - first_offset) / gap))
            first_index = (start + first_offset * dilation) // gap
            last_index = first_index + (positions - 1) * stride + (offsets - 1) * dilation
            padding = -first_index, last_index - window.input_shape[number] + 1
            yield first_position, positions, first_offset, offsets, padding


@dataclass(frozen=True)
class Part:
    """Every n-th position of a convolution with gaps of this size, for which every n-th weight is needed."""

    convolution: Convolution
    first_positions: Sequence[int]
    first_weights: Sequence[int]


def _order(layout: list[str]) -> list[int]:
    """Where the batch or output dimension, the feature dimension and the spatial dimensions are."""
    batch_or_output = next(number for number, name in enumerate(layout) if name in "bo")
    feature = next(number for number, name in enumerate(layout) if name in "fi")
    spatial = [number for number, name in enumerate(layout) if name.isdigit()]
    return [batch_or_output, feature, *sorted(spatial, key=lambda number: int(layout[number]))]


def in_order(positions: Sequence[int], values: Sequence) -> list:
    """Move each value to the given position."""
    return [value for _, value in sorted(zip(positions, values), key=lambda pair: pair[0])]


# -- methods ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """Distances in memory between neighbors along each dimension of the places and steps of a convolution."""

    input: Sequence[int]
    weights: Sequence[int]
    result: Sequence[int]  # has no steps

    @classmethod
    def of(cls, convolution: Convolution, strides_of_arrays: Sequence[Sequence[int]]) -> Layout:
        """The layout of the parts of a convolution, given the strides of its input, its weights and its result."""
        of_input, of_weights, of_result = map(list, strides_of_arrays)
        for number, gap in enumerate(convolution.window.base_dilations, start=2):
            of_weights[convolution.weight_order[number]] *= gap
            of_result[convolution.result_order[number]] *= gap
        steps = convolution.input_steps(), convolution.weight_steps(), convolution.result_steps()
        return cls(
            *(
                [strides[dimension] * step for dimension, step in steps_of_array]
                for strides, steps_of_array in zip((of_input, of_weights, of_result), steps)
            )
        )


@dataclass(frozen=True)
class Method:
    """How to compute a convolution without gaps.

    Blocks have several rows and columns, which are two of the dimensions of the places.  The elements in a register are
    neighbors along the dimension ``lanes``.  These are the columns, or one of the dimensions of the steps, whose
    products are added up in the end.
    """

    rows: int
    columns: int
    lanes: int
    has_padded_input: bool  # so that all windows are complete
    has_rearranged_input: bool  # so that the elements in a register are neighbors in memory
    has_rearranged_weights: bool
    # Estimated durations
    input_time: float
    weight_time: float
    product_time: float

    @property
    def time(self) -> float:
        return self.input_time + self.weight_time + self.product_time


def best_method(convolution: Convolution, strides_of_arrays: Sequence[Sequence[int]], element_bytes: int) -> Method:
    """The fastest method for all parts of a convolution."""
    parts = [part.convolution for part in convolution.parts()]
    largest = max(parts, key=lambda part: part.product_count)
    incomplete = {dimension for part in parts for dimension in part.incomplete_dimensions()}
    search = MethodSearch(largest, incomplete, Layout.of(convolution, strides_of_arrays), element_bytes)
    method = min(search.methods(), key=lambda method: method.time)
    count = sum(part.product_count for part in parts) / max(1, largest.product_count)
    return dataclasses.replace(method, weight_time=method.weight_time * count, product_time=method.product_time * count)


class MethodSearch:
    """Estimates how long all suitable methods take for a convolution without gaps.

    ``incomplete`` contains the dimensions of the places along which some windows are only partly filled.  This may
    also be the case for other parts of a convolution with gaps, which will use the same method.
    """

    def __init__(self, convolution: Convolution, incomplete: Set[int], layout: Layout, element_bytes: int):
        self.convolution, self.layout, self.element_bytes = convolution, layout, element_bytes
        self.register_lanes = matrix_kernel.lane_count(element_bytes)
        self.sizes = [*convolution.place_shape, *convolution.step_shape]
        self.first_step = len(convolution.place_shape)
        self.incomplete, self.interiors = incomplete, convolution.incomplete_dimensions()

    def methods(self) -> Iterator[Method]:
        for lanes in filter(self._can_be_neighbors, range(len(self.sizes))):
            columns = lanes if lanes < self.first_step else OUTPUT
            for rows in self._suitable_rows(columns):
                yield self._method(rows, columns, lanes, bool(self.incomplete))
                # All rows of a block need the same steps, and registers have to be filled.
                position = lanes - self.first_step - 1 + FIRST_POSITION
                if self.incomplete and self.incomplete.isdisjoint((rows, position)):
                    yield self._method(rows, columns, lanes, False)

    def _can_be_neighbors(self, dimension: int) -> bool:
        """Whether elements of the input along this dimension can be neighbors in memory, or do not depend on it."""
        _, step = self.convolution.input_steps()[dimension]
        smallest = 2 if dimension < self.first_step else self.register_lanes
        return step in (0, 1) and (self.sizes[dimension] >= smallest or dimension == OUTPUT)

    def _suitable_rows(self, columns: int) -> list[int]:
        """The factor whose elements are neighbors is loaded less often if it does not depend on the rows."""
        candidates = [*reversed(range(FIRST_POSITION, self.first_step)), BATCH]
        if self.layout.weights[columns] == 0:
            candidates.insert(0, OUTPUT)
        return [dimension for dimension in candidates if dimension != columns]

    def _method(self, rows: int, columns: int, lanes: int, has_padded_input: bool) -> Method:
        sizes, layout = self.sizes, self.layout
        element_count, step_count = math.prod(sizes[: self.first_step]), math.prod(sizes[self.first_step :])
        row_count, column_count = sizes[rows], sizes[columns]
        dependences = dependences_on(rows, columns, layout.input, layout.weights)

        def time_for(column_count: int, step_count: int, lane_count: int) -> float:
            time = matrix_kernel.product_time(row_count, column_count, step_count, lane_count, dependences)
            return time * element_count / (row_count * sizes[columns])

        has_rearranged_input, has_rearranged_weights = (
            sizes[lanes] > 1 and strides[lanes] not in (0, 1) for strides in (layout.input, layout.weights)
        )
        weight_count = sizes[GROUP] * sizes[OUTPUT] * step_count
        weight_time = REARRANGING_TIME.value * weight_count * has_rearranged_weights
        if lanes != columns:
            register_steps = step_count // sizes[lanes] * math.ceil(sizes[lanes] / self.register_lanes)
            time = time_for(column_count, register_steps, 1) + ADDING_TIME.value * element_count
        else:
            first, end = (0, column_count) if has_padded_input else self.interiors.get(columns, (0, column_count))
            time = time_for(end - first, step_count, self.register_lanes)
            time += (column_count - (end - first)) * time_for(1, step_count, 1)
            time += SCATTERING_TIME.value * element_count * (column_count > 1 and layout.result[columns] != 1)
            size = best_block_size(row_count, column_count, step_count, self.register_lanes, dependences)
            has_large_weights = weight_count * self.element_bytes > SMALL_WEIGHTS.value
            if layout.weights[columns] == 1 and column_count > size.columns and has_large_weights:
                has_rearranged_weights = True  # blocks are read from the beginning to the end
                weight_time = COPYING_TIME_PER_BYTE.value * self.element_bytes * weight_count
        if self.incomplete and not has_padded_input:
            time *= 1 + INCOMPLETE_WINDOW_OVERHEAD.value
        row_distance = layout.input[rows] * self.element_bytes
        if has_rearranged_input and layout.input[rows] < layout.input[lanes]:
            row_distance *= sizes[lanes]
        if row_distance >= LARGE_DISTANCE.value and row_count > 1:
            time *= 1 + DISTANT_ROWS_OVERHEAD.value
        if has_rearranged_input and (FIRST_POSITION <= lanes < self.first_step or lanes > self.first_step):
            time *= 1 + UNALIGNED_WINDOWS_OVERHEAD.value
        if weight_count * self.element_bytes > LARGE_WEIGHTS.value and layout.weights[lanes] == 0:
            time *= 1 + SCATTERED_WEIGHTS_OVERHEAD.value
        input_time = COPYING_TIME_PER_BYTE.value * self.element_bytes * has_padded_input
        input_time = max(input_time, REARRANGING_TIME.value * has_rearranged_input) * math.prod(
            self.convolution.input_shape
        )
        flags = has_padded_input, has_rearranged_input, has_rearranged_weights
        return Method(rows, columns, lanes, *flags, input_time, weight_time, time)


def dependences_on(rows: int, columns: int, input_strides: Sequence[int], weight_strides: Sequence[int]) -> Dependences:
    """Whether the elements of the input and of the weights depend on the row and on the column of a block."""
    of_input, of_weights = ((strides[rows] != 0, strides[columns] != 0) for strides in (input_strides, weight_strides))
    return of_input, of_weights
