"""Recognizes loops whose iterations can be executed in any order.

JAX turns ``lax.map``, ``lax.scan`` and ``lax.fori_loop`` into sequential loops,
which hand on values from one iteration to the next.  The iterations are
nevertheless independent of each other if each of these values is

* an integer that changes by a constant,
* an array in which no iteration needs elements that other iterations modify,
* a sum, maximum or the like of contributions from all iterations, or
* only needed after the loop.

In order to find this out, the body of the loop is evaluated with properties of
the values instead of the values themselves.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from jaxlib.mlir import ir

from ..constants import constant
from ..element_types import IDENTITY_ELEMENTS, ElementType
from . import mlir_reader as reader
from .analysis import BlockUses, OperationUses, is_unchanged
from .dimensions import IDENTITIES
from .execution_estimates import definition, trip_count

SMALL_VECTOR = constant(
    "independent_iterations.small_vector", 8, (1, 64), "elements up to which all of an index vector are examined"
)
MAXIMUM_DEPTH = constant(
    "independent_iterations.maximum_depth",
    20,
    (1, 200),
    "operations that are examined to find out how an index is computed",
    maximum=200,
)


@dataclass(frozen=True)
class Range:
    """An integer that differs from ``slope * iteration`` by ``low`` to ``high``.

    The numbers 0 and 1 represent booleans.
    """

    slope: int
    low: int
    high: int


@dataclass(frozen=True)
class Progression:
    """A vector of any size whose elements increase by a constant."""

    first: int
    step: int

    def __getitem__(self, index: int) -> int:
        return self.first + self.step * index


@dataclass(frozen=True)
class Carried:
    """What the loop hands on at a position, perhaps after modifications by the current iteration."""

    position: int


# What is known about a value: one of the classes above, or a tuple with a range
# for every element of a small array (or None instead of a range).  The property
# None means that a value does not depend on other iterations.
Property = tuple | Progression | Carried | None

TRUE, FALSE = Range(0, 1, 1), Range(0, 0, 0)


@dataclass
class IndependentIterations:
    """How to execute the iterations of a loop in any order; keys are positions of the values that it hands on."""

    count: int
    steps: dict[int, int] = field(default_factory=dict)  # by how much integers increase in every iteration
    arrays: dict[int, bool] = field(default_factory=dict)  # updated arrays -> whether the initial elements matter
    reductions: dict[int, str] = field(default_factory=dict)  # operations that combine the contributions
    final_values: list[int] = field(default_factory=list)  # results of the last iteration


class DependentIterations(Exception):
    """An iteration needs results of another one, or at least this cannot be ruled out."""


@dataclass
class Access:
    """How an operation uses an array that the loop hands on."""

    rows: dict[int, Range]  # dimensions along which the iterations use different parts -> indices in use
    is_update: bool = False
    overwrites_rows: bool = False  # in every iteration, completely
    reducers: frozenset[str] = frozenset()  # with which the operation can combine contributions


def recognize(lowering, loop: OperationUses) -> IndependentIterations | None:
    """None if the iterations depend on each other."""
    count = trip_count(loop)
    if count is None or count < 2:
        return None
    try:
        return _BodyEvaluation(lowering, count).classify(loop)
    except DependentIterations:
        return None


class _BodyEvaluation:
    def __init__(self, lowering, iteration_count: int):
        self.lowering = lowering
        self.iteration_count = iteration_count
        self.accesses: dict[int, list[Access]] = {}  # position of an array or scalar -> operations that use it
        self._is_conditional = False  # whether the current code may be skipped in some iterations
        self._outside: dict = {}  # properties of values that are defined outside of the loop
        self._calls: dict[tuple, list[Property]] = {}  # results of function calls

    def classify(self, loop: OperationUses) -> IndependentIterations:
        body, result = loop.nested_blocks[1], IndependentIterations(self.iteration_count)
        known: dict = {}
        carried = []
        for position, initial in enumerate(loop.operands):
            argument = body.arguments[position]
            step = constant_step(body, position)
            if is_unchanged(body, position):
                known[argument] = self._property(initial, {})
            elif step is not None:
                result.steps[position] = step
                first = reader.scalar_constant(initial)
                known[argument] = None if first is None else (Range(step, first, first),)
            else:
                carried.append(position)
                known[argument] = Carried(position)
                self.accesses[position] = []
        returned = self._evaluate_block(body, known)
        for position in carried:
            shape, _ = reader.tensor_type(loop.operands[position])
            accesses = self.accesses[position]
            if returned[position] != Carried(position):
                if accesses or isinstance(returned[position], Carried):
                    raise DependentIterations
                result.final_values.append(position)
            elif self._have_own_rows(accesses):
                result.arrays[position] = len(accesses) > 1 or not self._replaces_all_rows(accesses[0], shape)
            else:
                reducers = frozenset(IDENTITY_ELEMENTS).intersection(*(access.reducers for access in accesses))
                if not reducers:
                    raise DependentIterations
                result.reductions[position] = min(reducers)
        return result

    def _have_own_rows(self, accesses: Sequence[Access]) -> bool:
        """Whether no iteration uses elements of an array that another iteration modifies."""
        if not accesses:
            return False
        for dimension in set.intersection(*(set(access.rows) for access in accesses)):
            rows = [access.rows[dimension] for access in accesses]
            updated_rows = [access.rows[dimension] for access in accesses if access.is_update]
            if len({part.slope for part in rows}) == 1 and not any(
                self._is_shared(part, other) for part in updated_rows for other in rows
            ):
                return True
        return False

    def _replaces_all_rows(self, access: Access, shape: Sequence[int]) -> bool:
        """Whether nothing is left of an array after an operation has been executed by all iterations."""
        return access.overwrites_rows and any(
            shape[dimension] == abs(indices.slope) * self.iteration_count for dimension, indices in access.rows.items()
        )

    def _is_shared(self, first: Range, second: Range) -> bool:
        """Whether indices ``first`` of one iteration are among the indices ``second`` of another one."""
        slope = abs(first.slope)
        nearest = -((first.high - second.low) // slope)
        farthest = (second.high - first.low) // slope
        limit = self.iteration_count - 1
        return max(nearest, 1) <= min(farthest, limit) or max(nearest, -limit) <= min(farthest, -1)

    # -- evaluation -------------------------------------------------------------------

    def _property(self, value, known: dict, depth: int = 0) -> Property:
        if value in known:
            return known[value]
        if value not in self._outside:
            self._outside[value] = self._property_of_outside(value, depth)
        return self._outside[value]

    def _property_of_outside(self, value, depth: int) -> Property:
        if isinstance(value, ir.BlockArgument) or depth > MAXIMUM_DEPTH.value or not _is_index_vector(value):
            return None
        operation = value.owner
        if len(operation.regions) or len(operation.results) != 1 or reader.called_function(operation) is not None:
            return None
        return self._integers(operation, [self._property(operand, {}, depth + 1) for operand in operation.operands])

    def _evaluate_block(self, block: BlockUses, known: dict) -> list[Property]:
        """The properties of the values that a block returns."""
        for entry in block.operations[:-1]:
            results = entry.results
            if any(any(result.uses) for result in results):
                known.update(zip(results, self._evaluate(entry, known)))
        return [self._property(value, known) for value in block.returned_values]

    def _evaluate(self, entry: OperationUses, known: dict) -> list[Property]:
        operation, name = entry.operation, reader.operation_name(entry.operation)
        operands = [self._property(value, known) for value in operation.operands]
        if name in IDENTITIES or (name == "stablehlo.convert" and operation.operands[0].type == operation.result.type):
            return operands
        if name == "stablehlo.while":
            return self._evaluate_loop(entry, operands, known)
        if name in ("stablehlo.case", "stablehlo.if"):
            return self._evaluate_branches(entry, operands, known)
        callee = reader.called_function(operation)
        if callee is not None:
            return self._evaluate_call(callee, operands)
        if any(isinstance(self._property(value, known), Carried) for value in entry.nested_captures):
            raise DependentIterations
        carried = {number: operand for number, operand in enumerate(operands) if isinstance(operand, Carried)}
        if carried:
            access = self._access(operation, name, operands, list(carried))
            first, *_ = carried.values()
            self.accesses[first.position].append(access)
            return [first if access.is_update or access.reducers else None]
        if len(operation.results) != 1 or not _is_index_vector(operation.result):
            return [None] * len(operation.results)
        return [self._integers(operation, operands)]

    def _evaluate_call(self, callee: str, operands: list[Property]) -> list[Property]:
        key = callee, *operands, self._is_conditional
        if key not in self._calls:
            block = self.lowering.functions.uses(callee)
            self._calls[key] = self._evaluate_block(block, dict(zip(block.arguments, operands)))
        return self._calls[key]

    def _evaluate_loop(self, entry: OperationUses, operands: list[Property], known: dict) -> list[Property]:
        """A loop within the loop: its variables have the same property in all of its iterations."""
        condition, body = entry.nested_blocks
        count = trip_count(entry)
        results: list[Property] = []
        for position, initial in enumerate(operands):
            step = constant_step(body, position)
            within = after = None
            if is_unchanged(body, position) or isinstance(initial, Carried):
                within = after = initial
            elif count and step is not None and (first := _scalar(initial)) is not None:
                element_type, last = reader.tensor_type(entry.operands[position])[1], step * (count - 1)
                within = self._checked((_add(first, Range(0, min(0, last), max(0, last))),), 1, element_type)
                after = self._checked((_add(first, Range(0, last + step, last + step)),), 1, element_type)
            known[condition.arguments[position]] = known[body.arguments[position]] = within
            results.append(after)
        enclosing, self._is_conditional = self._is_conditional, True
        decision = self._evaluate_block(condition, known)
        returned = self._evaluate_block(body, known)
        self._is_conditional = enclosing
        for before, after in zip([None, *operands], [*decision, *returned]):
            if before != after and (isinstance(before, Carried) or isinstance(after, Carried)):
                raise DependentIterations
        return results

    def _evaluate_branches(self, entry: OperationUses, operands: list[Property], known: dict) -> list[Property]:
        if isinstance(operands[0], Carried):
            raise DependentIterations
        enclosing, self._is_conditional = self._is_conditional, True
        outcomes = [self._evaluate_block(block, known) for block in entry.nested_blocks]
        self._is_conditional = enclosing
        results: list[Property] = []
        for first, *others in zip(*outcomes):
            if all(other == first for other in others):
                results.append(first)
            elif any(isinstance(outcome, Carried) for outcome in (first, *others)):
                raise DependentIterations
            else:
                results.append(None)
        return results

    # -- operations on arrays that the loop hands on --------------------------------------

    def _access(self, operation, name: str, operands: list[Property], carried: list[int]) -> Access:
        """Describe an operation whose operands at the positions ``carried`` may depend on other iterations."""
        array_shapes = [reader.tensor_type(value)[0] for value in operation.operands]
        if name in IDENTITY_ELEMENTS and len(carried) == 1:
            return Access({}, reducers=frozenset([name]))
        if name == "stablehlo.subtract" and carried == [0]:
            return Access({}, reducers=frozenset(["stablehlo.add"]))
        if name == "stablehlo.select" and carried == [1, 2] and operands[1] == operands[2]:
            return Access({}, reducers=frozenset(IDENTITY_ELEMENTS))
        if carried != [0]:
            raise DependentIterations
        shape = array_shapes[0]
        if name == "stablehlo.dynamic_slice":
            starts = [_scalar(start) for start in operands[1:]]
            sizes = reader.integer_list(reader.attribute_text(operation, "slice_sizes"))
            return Access(self._own_indices(shape, starts, sizes))
        if name == "stablehlo.dynamic_update_slice":
            rows = self._own_indices(shape, [_scalar(start) for start in operands[2:]], array_shapes[1])
            return Access(rows, True, self._are_complete(rows, shape, array_shapes[1]))
        if name == "stablehlo.gather":
            numbers = reader.dimension_numbers(operation, "dimension_numbers")
            starts = _window_starts(len(shape), operands[1], array_shapes[1], numbers, "start_index_map")
            sizes = reader.integer_list(reader.attribute_text(operation, "slice_sizes"))
            return Access(self._own_indices(shape, starts, sizes))
        if name == "stablehlo.scatter" and len(operands) == 3:
            numbers = reader.dimension_numbers(operation, "scatter_dimension_numbers")
            starts = _window_starts(len(shape), operands[1], array_shapes[1], numbers, "scatter_dims_to_operand_dims")
            unit_dimensions = numbers.get("inserted_window_dims", []) + numbers.get("input_batching_dims", [])
            window = iter(array_shapes[2][dimension] for dimension in numbers.get("update_window_dims", []))
            sizes = [1 if dimension in unit_dimensions else next(window) for dimension in range(len(shape))]
            rows = self._own_indices(shape, starts, sizes)
            block = operation.regions[0].blocks[0]
            first_operation, *others = block.operations
            if not others and first_operation.operands[0] == block.arguments[1]:  # replaces the elements
                return Access(rows, True, self._are_complete(rows, shape, sizes))
            combiner = reader.combining_operation(operation)
            return Access(rows, True, reducers=frozenset([combiner] if combiner else []))
        raise DependentIterations

    def _own_indices(self, shape: Sequence[int], starts: Sequence[Range | None], sizes: Sequence[int]):
        """The part of an array that begins at ``starts``, along dimensions where it depends on the iteration."""
        result = {}
        for dimension, (size, start, length) in enumerate(zip(shape, starts, sizes)):
            if start is not None and start.slope != 0:
                indices = _add(start, Range(0, 0, length - 1))
                low, high = self._bounds(indices)
                if 0 <= low and high < size:  # otherwise the part would begin elsewhere
                    result[dimension] = indices
        return result

    def _are_complete(self, rows: dict[int, Range], shape: Sequence[int], sizes: Sequence[int]) -> bool:
        """Whether all elements with these indices are overwritten in every iteration."""
        if self._is_conditional or len(rows) != 1:
            return False
        ((dimension, indices),) = rows.items()
        is_block = indices.high - indices.low + 1 == sizes[dimension] == abs(indices.slope)
        return is_block and all(sizes[d] == size for d, size in enumerate(shape) if d != dimension)

    # -- integers ---------------------------------------------------------------------------

    def _bounds(self, number: Range) -> tuple[int, int]:
        """The smallest and the largest value in all iterations."""
        last = number.slope * (self.iteration_count - 1)
        return number.low + min(0, last), number.high + max(0, last)

    def _checked(self, found: Property, size: int, element_type: ElementType) -> Property:
        """Forget numbers that the element type cannot represent."""
        if isinstance(found, Progression):
            last = found.first + found.step * (size - 1)
            is_valid = all(element_type.smallest <= number <= element_type.largest for number in (found.first, last))
            return found if is_valid else None
        if not isinstance(found, tuple):
            return None

        def is_representable(number: Range) -> bool:
            low, high = self._bounds(number)
            return element_type.smallest <= low and high <= element_type.largest

        return tuple(number if number is not None and is_representable(number) else None for number in found)

    def _integers(self, operation, operands: list[Property]) -> Property:
        """What is known about a vector or scalar of integers."""
        name = reader.operation_name(operation)
        shape, element_type = reader.tensor_type(operation.result)
        size = math.prod(shape)
        return self._checked(self._unchecked_integers(operation, name, operands, size), size, element_type)

    def _unchecked_integers(self, operation, name: str, operands: list[Property], size: int) -> Property:
        if name == "stablehlo.constant":
            return _describe(reader.constant_value(operation))
        if name == "stablehlo.iota":
            return Progression(0, 1)
        sizes = [reader.size_of(value) for value in operation.operands]
        if name in ("stablehlo.broadcast_in_dim", "stablehlo.reshape"):
            return operands[0] if sizes[0] == size else _repeated(_scalar(operands[0]), size)
        if name == "stablehlo.concatenate" and size <= SMALL_VECTOR.value:
            return sum((_elements(operand, count) for operand, count in zip(operands, sizes)), ())
        if name == "stablehlo.dynamic_slice" and size <= SMALL_VECTOR.value and len(operands) == 2:
            progression, start = _as_progression(operands[0]), _scalar(operands[1])
            if progression is not None and start is not None:
                low, high = self._bounds(start)
                if 0 <= low and high <= sizes[0] - size:
                    first = _multiply(start, _exactly(progression.step))
                    assert first is not None
                    return tuple(_add(first, _exactly(progression[number])) for number in range(size))
            return None
        if name == "stablehlo.reverse":
            progression = _as_progression(operands[0])
            if progression is None:
                return None
            return Progression(progression[size - 1], -progression.step)
        if name == "stablehlo.slice":
            progression = _as_progression(operands[0])
            if progression is None:
                return None
            (first_index,), (stride,) = (
                reader.integer_list(reader.attribute_text(operation, key)) for key in ("start_indices", "strides")
            )
            return Progression(progression[first_index], progression.step * stride)
        function = self._elementwise_function(operation, name)
        if function is None:
            return None
        if size <= SMALL_VECTOR.value:
            elements = [_elements(operand, count) for operand, count in zip(operands, sizes)]
            return tuple(function(*numbers) for numbers in zip(*elements))
        progressions = [p for p in map(_as_progression, operands) if p is not None]
        if name not in _ARITHMETIC or len(progressions) < len(operands):
            return None
        # A progression depends on the index in the same way as a range depends on the iteration.
        result = function(*(Range(p.step, p.first, p.first) for p in progressions))
        return None if result is None else Progression(result.low, result.slope)

    def _elementwise_function(self, operation, name: str) -> Callable | None:
        if name in _ARITHMETIC:
            return _unless_unknown(_ARITHMETIC[name])
        if name == "stablehlo.compare":
            direction = reader.enum_attribute(operation, "comparison_direction")
            return _unless_unknown(lambda first, second: self._compare(direction, first, second))
        if name == "stablehlo.select":
            return _choose
        if reader.tensor_type(operation.result)[1].is_bool:
            return {
                "stablehlo.and": _both,
                "stablehlo.not": _unless_unknown(lambda number: _add(TRUE, _negate(number))),
                "stablehlo.or": _either,
            }.get(name)
        if name == "stablehlo.clamp":
            return _unless_unknown(lambda low, number, high: self._smaller(self._larger(number, low), high))
        functions = {
            "stablehlo.maximum": self._larger,
            "stablehlo.minimum": self._smaller,
            "stablehlo.remainder": self._remainder,
        }
        return _unless_unknown(functions[name]) if name in functions else None

    def _compare(self, direction: str, first: Range, second: Range) -> Range | None:
        low, high = self._bounds(_add(first, _negate(second)))
        is_true, is_false = {
            "EQ": (low == high == 0, low > 0 or high < 0),
            "NE": (low > 0 or high < 0, low == high == 0),
            "GE": (low >= 0, high < 0),
            "GT": (low > 0, high <= 0),
            "LE": (high <= 0, low > 0),
            "LT": (high < 0, low >= 0),
        }[direction]
        return TRUE if is_true else FALSE if is_false else None

    def _larger(self, first: Range, second: Range) -> Range:
        if self._compare("GE", first, second) == TRUE:
            return first
        if self._compare("LE", first, second) == TRUE:
            return second
        return Range(0, *map(max, self._bounds(first), self._bounds(second)))

    def _smaller(self, first: Range, second: Range) -> Range:
        return _negate(self._larger(_negate(first), _negate(second)))

    def _remainder(self, number: Range, divisor: Range) -> Range | None:
        (low, high), (smallest, largest) = self._bounds(number), self._bounds(divisor)
        if smallest <= 0:
            return None
        if -smallest < low and high < smallest:
            return number
        return Range(0, 0 if low >= 0 else 1 - largest, largest - 1)


# -- vectors ----------------------------------------------------------------------------------


def _is_index_vector(value) -> bool:
    if reader.is_token(value):
        return False
    shape, element_type = reader.tensor_type(value)
    return len(shape) <= 1 and (element_type.is_integer or element_type.is_bool)


def _describe(array: np.ndarray) -> Property:
    if array.ndim > 1 or array.size == 0 or array.dtype.kind not in "biu":
        return None
    if array.size <= SMALL_VECTOR.value:
        return tuple(_exactly(int(number)) for number in array.reshape(-1))
    differences = np.diff(array.astype(object if array.dtype == np.uint64 else np.int64))
    return Progression(int(array[0]), int(differences[0])) if (differences == differences[0]).all() else None


def _exactly(number: int) -> Range:
    return Range(0, number, number)


def _scalar(vector: Property) -> Range | None:
    return vector[0] if isinstance(vector, tuple) and len(vector) == 1 else None


def _elements(vector: Property, size: int) -> tuple:
    """The elements of a small vector."""
    if isinstance(vector, Progression):
        return tuple(_exactly(vector[number]) for number in range(size))
    return vector if isinstance(vector, tuple) else (None,) * size


def _as_progression(vector: Property) -> Progression | None:
    if isinstance(vector, Progression):
        return vector
    if not isinstance(vector, tuple) or any(n is None or n.slope != 0 or n.low != n.high for n in vector):
        return None
    numbers = [number.low for number in vector]
    step = numbers[1] - numbers[0] if len(numbers) > 1 else 0
    is_regular = all(number == numbers[0] + index * step for index, number in enumerate(numbers))
    return Progression(numbers[0], step) if is_regular else None


def _repeated(number: Range | None, size: int) -> Property:
    if size <= SMALL_VECTOR.value:
        return (number,) * size
    return Progression(number.low, 0) if number == _exactly(number.low if number else 0) else None


def _window_starts(rank: int, indices: Property, shape: Sequence[int], numbers: dict, map_name: str) -> list:
    """Where the windows of ``gather`` or ``scatter`` begin along each dimension."""
    starts: list[Range | None] = [FALSE] * rank
    dimensions = numbers.get(map_name, [])
    size = math.prod(shape)
    if (
        size > SMALL_VECTOR.value
        or size == 0
        or numbers.get("input_batching_dims")
        or numbers.get("operand_batching_dims")
    ):
        return [None] * rank
    # One row per window, one column per component of the index vectors.
    positions = np.arange(size).reshape(shape)
    if len(shape) > numbers.get("index_vector_dim", 0):
        positions = np.moveaxis(positions, numbers.get("index_vector_dim", 0), -1)
    elements = _elements(indices, size)
    for dimension, column in zip(dimensions, positions.reshape(-1, len(dimensions)).T):
        candidates = [elements[position] for position in column]
        if None in candidates or len({number.slope for number in candidates}) > 1:
            starts[dimension] = None
        else:
            low, high = min(number.low for number in candidates), max(number.high for number in candidates)
            starts[dimension] = Range(candidates[0].slope, low, high)
    return starts


# -- numbers ------------------------------------------------------------------------------------


def _add(first: Range, second: Range) -> Range:
    return Range(first.slope + second.slope, first.low + second.low, first.high + second.high)


def _negate(number: Range) -> Range:
    return Range(-number.slope, -number.high, -number.low)


def _multiply(first: Range, second: Range) -> Range | None:
    """The product, provided that one of the factors is constant."""
    if second.slope != 0 or second.low != second.high:
        first, second = second, first
    if second.slope != 0 or second.low != second.high:
        return None
    ends = first.low * second.low, first.high * second.low
    return Range(first.slope * second.low, min(ends), max(ends))


_ARITHMETIC: dict[str, Callable] = {
    "stablehlo.add": _add,
    "stablehlo.convert": lambda number: number,
    "stablehlo.multiply": _multiply,
    "stablehlo.negate": _negate,
    "stablehlo.subtract": lambda first, second: _add(first, _negate(second)),
}


def _unless_unknown(function: Callable) -> Callable:
    return lambda *numbers: None if None in numbers else function(*numbers)


def _both(first: Range | None, second: Range | None) -> Range | None:
    if FALSE in (first, second):
        return FALSE
    return TRUE if first == second == TRUE else None


def _either(first: Range | None, second: Range | None) -> Range | None:
    if TRUE in (first, second):
        return TRUE
    return FALSE if first == second == FALSE else None


def _choose(condition: Range | None, first: Range | None, second: Range | None) -> Range | None:
    if condition in (TRUE, FALSE):
        return first if condition == TRUE else second
    if first is None or second is None or first.slope != second.slope:
        return None
    return Range(first.slope, min(first.low, second.low), max(first.high, second.high))


def constant_step(body: BlockUses, position: int) -> int | None:
    """By how much a loop increases an integer in every iteration."""
    argument, returned = body.arguments[position], body.returned_values[position]
    if reader.is_token(argument) or not reader.tensor_type(argument)[1].is_integer or argument.type.rank:
        return None
    operation = definition(body, returned)
    if operation is None or reader.operation_name(operation) not in ("stablehlo.add", "stablehlo.subtract"):
        return None
    first, second = operation.operands
    if reader.operation_name(operation) == "stablehlo.subtract":
        step = reader.scalar_constant(second) if first == argument else None
        return None if step is None else -step
    if argument not in (first, second):
        return None
    return reader.scalar_constant(second if first == argument else first)
