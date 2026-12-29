"""Stores the same variable of all elements of a batch in neighboring places.

``jax.vmap`` puts the batch first: the states of 48 systems with 3 variables are
an array of shape [48, 3].  Whenever a calculation needs one of the variables,
the processor has to collect it from many places, which often takes longer than
the calculation itself.  In an array of shape [3, 48], SIMD instructions load
several elements of the batch at once.

Therefore the functions that work on a part of a batch can be changed such that
the batch is the last dimension of every array.  Their arguments and results
keep their layout, and so do operations without a rule in this module.  Arrays
are transposed in between, which costs no more than collecting the elements.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

from jaxlib.mlir import ir

from ..constants import constant
from . import mlir_reader as reader
from . import mlir_writer as writer
from .analysis import OperationUses
from .execution_estimates import ASSUMED_ITERATIONS
from .ir_builder import ELEMENTS_FOR_SIMD, UNROLL_LIMIT, VECTOR_LENGTH
from .registry import ELEMENTWISE_OPERATIONS
from .solver_estimates import suits_interleaved_matrices, time_saved_by_interleaving

# Nanoseconds that it takes to collect an element from another place than its neighbors, and to copy an element of an
# array to another layout
COLLECTING_TIME = constant(
    "batch_layout.collecting_time",
    0.04,
    (0.001, 10),
    "ns for collecting an element from another place than its neighbors",
)
REARRANGING_TIME = constant(
    "batch_layout.rearranging_time", 0.1, (0.001, 10), "ns for copying an element of an array to another layout"
)
CHANGED = "jax_llvm.has_batch_last"  # attribute of functions whose arrays have another layout than in the original
READ_OFTEN = "jax_llvm.read_often"  # attribute of transpositions if it is worthwhile to store their result


def is_in_changed_function(operation) -> bool:
    function = operation.operation
    while function.name != "func.func":
        function = function.parent.operation
    return CHANGED in function.attributes


def _batch_last(rank: int, batch_dimension: int | None) -> list[int]:
    """The dimensions of an array in their new order."""
    others = [dimension for dimension in range(rank) if dimension != batch_dimension]
    return others if batch_dimension is None else [*others, batch_dimension]


def _permuted(values: Sequence, order: Sequence[int]) -> list:
    return [values[position] for position in order]


def _inverse(order: Sequence[int]) -> list[int]:
    return [order.index(dimension) for dimension in range(len(order))]


def time_saved_by_layout(operation, is_affected: Sequence[bool]) -> float:
    """How many nanoseconds an operation takes less if the layout changes; this may be negative.

    ``is_affected`` tells for each operand and result whether another dimension
    than the last one is the batch so far.
    """
    name = reader.operation_name(operation)
    if name in ELEMENTWISE_OPERATIONS or name in _VIEWS or not any(is_affected):
        return 0
    values = [*operation.operands, *operation.results]
    affected = {value for value, is_affected_value in zip(values, is_affected) if is_affected_value}
    if name == "stablehlo.custom_call":
        if is_affected[0] and suits_interleaved_matrices(operation, reader.tensor_type(values[0])[0][-2:]):
            return time_saved_by_interleaving(operation)
    elif name == "stablehlo.dot_general":
        return _time_saved_for_product(operation, affected)
    elif name in _RULES:
        return COLLECTING_TIME.value * _collected_elements(operation, affected)
    return -REARRANGING_TIME.value * sum(map(reader.size_of, affected))


def _collected_elements(operation, affected: set[ir.Value]) -> float:
    """How many elements SIMD instructions need not collect from several places any more.

    The number is negative if they have to do so because of the new layout.
    """
    name, result = reader.operation_name(operation), operation.results[0]
    if name in _WINDOW_FIELDS:  # the elements of each window have been neighbors before
        windows = result if name == "stablehlo.gather" else operation.operands[-1]
        return -reader.size_of(windows) if windows in affected else 0
    moved = result
    if name in _PARTS_OF_ARRAYS:
        values = [*operation.operands, *operation.results]
        whole, part, moved = (values[position] for position in _PARTS_OF_ARRAYS[name])
        fills_registers = name == "stablehlo.reduce" and _row_length(whole) % VECTOR_LENGTH.value == 0
        if _has_same_rows(operation, whole, part) or fills_registers or reader.size_of(part) == 1:
            return 0
    return reader.size_of(moved) if moved not in affected or _has_short_rows(moved) else 0


def has_short_rows(entry: OperationUses) -> bool:
    """Whether some results of an operation, including nested ones, may become faster by another layout."""
    return any(
        _has_short_rows(result)
        for nested in entry.walk()
        for result in nested.results
        if not (reader.is_token(result) or reader.is_constant(result) or reader.origin(result) == "stablehlo.transpose")
    )


def _row_length(array) -> int:
    shape, _ = reader.tensor_type(array)
    return next((size for size in reversed(shape) if size > 1), 1)


def _has_short_rows(array) -> bool:
    """Whether the last dimension of a larger array is too short for SIMD instructions."""
    length = _row_length(array)
    return 1 < length < ELEMENTS_FOR_SIMD.value <= reader.size_of(array) // length


def _has_same_rows(operation, whole, part) -> bool:
    """Whether an operation leaves the rows of an array, that is, its last dimension, together."""
    shape, part_shape = reader.tensor_type(whole)[0], reader.tensor_type(part)[0]
    last = max((dimension for dimension, size in enumerate(shape) if size > 1), default=None)
    if last is None:
        return True
    name = reader.operation_name(operation)
    if name == "stablehlo.reduce":
        return last not in reader.integer_list(reader.attribute_text(operation, "dimensions"))
    if name == "stablehlo.broadcast_in_dim":
        dimensions = reader.integer_list(reader.attribute_text(operation, "broadcast_dimensions"))
        return last in dimensions and part_shape[dimensions.index(last)] == shape[last]
    return part_shape[last] == shape[last]


def rearranging_time(product) -> float:
    """Time for copies of matrices if the rows of the right factor are not contiguous, see ``MatrixProduct``."""
    (lhs, rhs), (_, dimensions) = product.operands, reader.factor_dimensions(product)
    if not dimensions.free or dimensions.free[-1] == reader.rank_of(rhs) - 1:
        return 0.0
    return REARRANGING_TIME.value * min(reader.size_of(rhs), reader.size_of(lhs) + reader.size_of(product.results[0]))


def _time_saved_for_product(product, affected: set[ir.Value]) -> float:
    shape, _ = reader.tensor_type(product.operands[0])
    inner_size = math.prod(shape[dimension] for dimension in reader.factor_dimensions(product)[0].contracted)
    collecting_time = COLLECTING_TIME.value * inner_size * reader.size_of(product.results[0])
    if inner_size <= UNROLL_LIMIT.value:  # SIMD instructions can compute sums of a few products side by side.
        return collecting_time if any(map(_has_short_rows, affected)) else 0
    if affected.issuperset(product.operands):  # The kernel needs every matrix in one place.
        return -collecting_time
    # A single factor that contains the batch becomes the right one, and gets contiguous rows.
    return 0 if affected.isdisjoint(product.operands) else rearranging_time(product)


class BatchLayout:
    """Changes the order of dimensions in the copies of some operations."""

    def __init__(self, batch_dimensions: dict[ir.Value, int], callees: Mapping[str, ir.Operation]):
        """``batch_dimensions`` contains all arrays that depend on the batch, ``callees`` functions to be changed."""
        self._batch_dimensions = batch_dimensions
        self._callees = callees
        self._changed: set[ir.Value] = set()  # arrays whose last dimension is the batch by now
        self._transposed: dict[ir.Value, ir.Value] = {}  # array -> the same one in the other order
        # Callee -> what ``_affected_dimensions`` returned for its results
        self._changed_results: dict[ir.Operation, list[int | None]] = {}

    def change(self, function: ir.Operation) -> None:
        """Change everything but the arguments and results of a function."""
        self._change_operations(function.regions[0].blocks[0])
        for changed in function, *self._callees.values():
            changed.attributes[CHANGED] = ir.UnitAttr.get()

    # -- arrays ---------------------------------------------------------------------

    def _is_affected(self, array: ir.Value) -> bool:
        """Whether an array depends on the batch, but its last dimension does not."""
        dimension = self._batch_dimensions.get(array)
        return dimension is not None and dimension < array.type.rank - 1

    def _affected_dimensions(self, arrays: Sequence[ir.Value]) -> list[int | None]:
        """The batch dimensions of the affected arrays, and None for others."""
        return [self._batch_dimensions[array] if self._is_affected(array) else None for array in arrays]

    def _order(self, array: ir.Value) -> list[int]:
        """Which dimensions of the original array those of the current one are."""
        return _batch_last(array.type.rank, self._batch_dimensions[array] if array in self._changed else None)

    def _change_types(self, arrays: Sequence[ir.Value], dimensions: Sequence[int | None]) -> None:
        """Declare that some new arrays have their batch, which used to be one of the ``dimensions``, at the end."""
        for array, dimension in zip(arrays, dimensions):
            if dimension is not None:
                order = _batch_last(array.type.rank, dimension)
                array.set_type(writer.resized(array.type, _permuted(array.type.shape, order)))
                self._batch_dimensions[array] = dimension
                self._changed.add(array)

    def _with_batch_last(self, array: ir.Value) -> ir.Value:
        return self._in_other_order(array) if self._is_affected(array) and array not in self._changed else array

    def _in_original_order(self, array: ir.Value) -> ir.Value:
        return self._in_other_order(array) if array in self._changed else array

    def _in_other_order(self, array: ir.Value) -> ir.Value:
        if array not in self._transposed:
            order = _batch_last(array.type.rank, self._batch_dimensions[array])
            if isinstance(array, ir.OpResult):
                ip = ir.InsertionPoint.after(array.owner)
            else:
                assert isinstance(array, ir.BlockArgument)
                ip = ir.InsertionPoint.at_block_begin(array.owner)
            is_read_often = array not in self._changed and self._read_count(array) > 1
            other = writer.transposed(array, _inverse(order) if array in self._changed else order, ip)
            if is_read_often:
                other.owner.attributes[READ_OFTEN] = ir.UnitAttr.get()
            self._batch_dimensions[other] = self._batch_dimensions[array]
            if array not in self._changed:
                self._changed.add(other)
            self._transposed[array], self._transposed[other] = other, array
        return self._transposed[array]

    def _read_count(self, array: ir.Value) -> float:
        """How often the operations that use an array read each of its elements on average."""
        count = 0.0
        for use in array.uses:
            operation = use.owner
            if operation.name in _REARRANGEMENTS:  # these are done by the operations that use the result
                (result,) = operation.results
                count += self._read_count(result) * reader.size_of(result) / max(1, reader.size_of(array))
            elif (function := self._callee(operation)) is not None:
                count += self._read_count(function.regions[0].blocks[0].arguments[use.operand_number])
            else:
                count += ASSUMED_ITERATIONS.value if operation.name == "stablehlo.while" else 1
        return count

    def _callee(self, operation: ir.Operation | ir.OpView) -> ir.Operation | None:
        name = reader.called_function(operation) if operation.name == "func.call" else None
        return None if name is None else self._callees.get(name)

    def _replace(self, result: ir.OpResult, new_result: ir.Value) -> None:
        """Replace the only result of an operation; its batch is at the end by now."""
        dimension = self._batch_dimensions.pop(result, None)
        if dimension is not None:
            self._batch_dimensions[new_result] = dimension
            if self._is_affected(new_result):
                self._changed.add(new_result)
        operation = result.owner
        result.replace_all_uses_with(new_result)
        operation.erase()

    # -- blocks and functions ---------------------------------------------------------

    def _change_operations(self, block: ir.Block, returned: Sequence[int | None] = ()) -> None:
        """``returned`` contains the batch dimensions of those returned arrays that have to be changed."""
        *operations, terminator = [operation.operation for operation in block.operations]
        for operation in operations:
            if operation.name in ELEMENTWISE_OPERATIONS:
                self._change_similar(operation)
            else:
                _RULES.get(operation.name, BatchLayout._keep)(self, operation)
        self._change_operands(terminator, returned)

    def _change_operands(self, operation: ir.Operation, dimensions: Sequence[int | None] = ()) -> None:
        """Provide operands with the batch at the end, or in the original order where it is None."""
        for position, operand in enumerate(operation.operands):
            dimension = dimensions[position] if position < len(dimensions) else None
            if dimension is None:
                new_operand = self._in_original_order(operand)
            else:
                self._batch_dimensions.setdefault(operand, dimension)
                new_operand = self._with_batch_last(operand)
            if new_operand != operand:
                operation.operands[position] = new_operand

    def _keep(self, operation: ir.Operation) -> None:
        self._change_operands(operation)

    def _change_loop(self, loop: ir.Operation) -> None:
        dimensions = self._affected_dimensions(loop.results)
        self._change_operands(loop, dimensions)
        condition, body = (region.blocks[0] for region in loop.regions)
        for values in condition.arguments, body.arguments, loop.results:
            self._change_types(values, dimensions)
        self._change_operations(condition)
        self._change_operations(body, dimensions)

    def _change_branches(self, operation: ir.Operation) -> None:
        dimensions = self._affected_dimensions(operation.results)
        for region in operation.regions:
            self._change_operations(region.blocks[0], dimensions)
        self._change_types(operation.results, dimensions)

    def _change_call(self, call: ir.Operation) -> None:
        function = self._callee(call)
        if function is None:
            self._keep(call)
            return
        block = function.regions[0].blocks[0]
        if function not in self._changed_results:
            *_, terminator = block.operations
            self._changed_results[function] = self._affected_dimensions(terminator.operands)
            self._change_types(block.arguments, self._affected_dimensions(block.arguments))
            self._change_operations(block, self._changed_results[function])
        self._change_operands(call, self._affected_dimensions(block.arguments))
        self._change_types(call.results, self._changed_results[function])

    # -- operations -------------------------------------------------------------------

    def _change_custom_call(self, call: ir.Operation) -> None:
        """Solvers that treat several matrices, one for each element of the batch, at the same time."""
        if not self._can_interleave_matrices(call):
            self._keep(call)
            return
        attributes = reader.entries(reader.attribute(call, "mhlo.frontend_attributes"))
        attributes["num_batch_dims"] = ir.StringAttr.get(str(len(reader.batch_shape(call)) - 1))
        self._change_operands(call, [self._batch_dimensions[call.operands[0]]] * len(call.operands))
        self._change_types(call.results, self._affected_dimensions(call.results))
        call.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(attributes)
        call.attributes[reader.BATCH_LAST] = ir.UnitAttr.get()
        for name in "operand_layouts", "result_layouts":
            if name in call.attributes:
                del call.attributes[name]

    def _can_interleave_matrices(self, call: ir.Operation) -> bool:
        if len(call.operands) == 0 or not self._is_affected(matrix := call.operands[0]):
            return False
        if reader.has_batch_last(call):  # Another dimension of the batch has already been moved to the end.
            return False
        original_shape = _permuted(matrix.type.shape, _inverse(self._order(matrix)))
        return suits_interleaved_matrices(call, original_shape[-2:])

    def _change_similar(self, operation: ir.Operation) -> bool:
        """The arrays among the operands have the same batch dimension as the only result.

        Returns whether something has changed.
        """
        (dimension,) = self._affected_dimensions(operation.results)
        self._change_operands(operation, [dimension if operand.type.rank else None for operand in operation.operands])
        self._change_types(operation.results, [dimension])
        return dimension is not None

    def _change_bits(self, operation: ir.Operation) -> None:
        """``bitcast_convert`` may combine the elements of the last dimension or divide them."""
        if operation.operands[0].type.shape == operation.results[0].type.shape:
            self._change_similar(operation)
        else:
            self._keep(operation)

    def _change_barrier(self, operation: ir.Operation) -> None:
        dimensions = self._affected_dimensions(operation.results)
        self._change_operands(operation, dimensions)
        self._change_types(operation.results, dimensions)

    def _change_window(self, operation: ir.Operation) -> None:
        """Operations with one number or index for each dimension."""
        if self._change_similar(operation):
            order, array_count = self._order(operation.results[0]), _ARRAY_COUNTS.get(operation.name, 1)
            indices = list(operation.operands[array_count:])
            if operation.name in _INDEXED_OPERATIONS:
                for position, index in enumerate(_permuted(indices, order), start=array_count):
                    operation.operands[position] = index
            for name in _NUMBERS_FOR_DIMENSIONS.get(operation.name, ()):
                numbers = reader.integer_list(reader.attribute_text(operation, name))
                operation.attributes[name] = writer.integers(_permuted(numbers, order))

    def _change_axis(self, operation: ir.Operation) -> None:
        """Operations with an attribute that refers to one dimension."""
        if self._change_similar(operation):
            name = _AXIS_ATTRIBUTES[operation.name]
            axis = reader.integer_attribute(operation, name)
            operation.attributes[name] = writer.integer(self._order(operation.results[0]).index(axis))

    def _change_reversal(self, operation: ir.Operation) -> None:
        if self._change_similar(operation):
            self._change_dimensions(operation, self._order(operation.results[0]))

    def _change_dimensions(self, operation: ir.Operation, order: list[int]) -> None:
        dimensions = reader.integer_list(reader.attribute_text(operation, "dimensions"))
        operation.attributes["dimensions"] = writer.integers(sorted(map(order.index, dimensions)))

    def _change_reduction(self, operation: ir.Operation) -> None:
        count = len(operation.results)
        batch_dimensions = [d for d in self._affected_dimensions(operation.operands[:count]) if d is not None]
        self._change_operands(operation, batch_dimensions[:1] * count)
        self._change_dimensions(operation, self._order(operation.operands[0]))
        self._change_types(operation.results, self._affected_dimensions(operation.results))

    def _change_broadcast(self, operation: ir.Operation) -> None:
        self._change_operands(operation, self._affected_dimensions(operation.operands))
        (operand,), (result,) = operation.operands, operation.results
        dimensions = reader.integer_list(reader.attribute_text(operation, "broadcast_dimensions"))
        self._change_types([result], self._affected_dimensions([result]))
        dimensions = [self._order(result).index(dimension) for dimension in _permuted(dimensions, self._order(operand))]
        operation.attributes["broadcast_dimensions"] = writer.integers(dimensions)

    def _change_transposition(self, operation: ir.Operation) -> None:
        self._change_operands(operation, self._affected_dimensions(operation.operands))
        (operand,), (result,) = operation.operands, operation.results
        permutation = reader.integer_list(reader.attribute_text(operation, "permutation"))
        self._change_types([result], self._affected_dimensions([result]))
        permutation = [
            self._order(operand).index(dimension) for dimension in _permuted(permutation, self._order(result))
        ]
        operation.attributes["permutation"] = writer.integers(permutation)

    def _change_reshape(self, operation: ir.Operation) -> None:
        """Possible if the dimensions before the batch contain as many elements as before, and those after it, too."""
        (operand,), (result,) = operation.operands, operation.results
        old, new = self._batch_dimensions.get(operand), self._batch_dimensions.get(result)
        if old is not None and new is not None and self._sizes(operand, old) == self._sizes(result, new):
            self._change_operands(operation, self._affected_dimensions([operand]))
            self._change_types([result], self._affected_dimensions([result]))
        else:
            self._keep(operation)

    def _sizes(self, array: ir.Value, dimension: int) -> tuple[int, int, int]:
        """The numbers of elements in the original dimensions before the batch, in the batch and after it."""
        shape = _permuted(array.type.shape, _inverse(self._order(array)))
        return math.prod(shape[:dimension]), shape[dimension], math.prod(shape[dimension + 1 :])

    def _change_windows(self, operation: ir.Operation) -> None:
        """``gather`` and ``scatter``: each index vector refers to a window of the arrays."""
        fields, array_count = _WINDOW_FIELDS[operation.name], _ARRAY_COUNTS.get(operation.name, len(operation.results))
        self._change_operands(operation, self._affected_dimensions(operation.operands))
        self._change_types(operation.results, self._affected_dimensions(operation.results))
        windows = operation.results[0] if operation.name == "stablehlo.gather" else operation.operands[-1]
        order, index_order, window_order = map(
            self._order, (operation.operands[0], operation.operands[array_count], windows)
        )
        numbers = reader.dimension_numbers(operation, fields.attribute)
        batching = zip(numbers.get(fields.batching, []), numbers.get(fields.index_batching, []))
        pairs = sorted((order.index(dimension), index_order.index(other)) for dimension, other in batching)
        vector_dimension = numbers.get("index_vector_dim", 0)
        new_numbers = {
            fields.window: sorted(map(window_order.index, numbers.get(fields.window, []))),
            fields.missing: sorted(map(order.index, numbers.get(fields.missing, []))),
            fields.batching: [dimension for dimension, _ in pairs],
            fields.index_batching: [dimension for _, dimension in pairs],
            fields.index_map: list(map(order.index, numbers.get(fields.index_map, []))),
            # The last dimension may be omitted if index vectors consist of one number.
            "index_vector_dim": [*index_order, len(index_order)].index(vector_dimension),
        }
        text = ", ".join(f"{name} = {value}" for name, value in new_numbers.items())
        operation.attributes[fields.attribute] = ir.Attribute.parse(f"#{operation.name}<{text}>")
        if operation.name == "stablehlo.gather":
            sizes = reader.integer_list(reader.attribute_text(operation, "slice_sizes"))
            operation.attributes["slice_sizes"] = writer.integers(_permuted(sizes, order))

    def _change_product(self, operation: ir.Operation) -> None:
        """``dot_general``: results have the dimensions of the batch, of the left and of the right factor."""
        (result,) = operation.results
        batch_dimension, factors = (
            self._batch_dimensions.get(result),
            list(map(self._with_batch_last, operation.operands)),
        )
        dimensions, orders = reader.factor_dimensions(operation), list(map(self._order, factors))
        kept: list[list[int]] = []  # for both factors: the dimensions of the original result that come from them alone
        batch_rank = first = len(dimensions[0].batch)
        for order, (_, _, free) in zip(orders, dimensions):
            kept.append([first + free.index(dimension) for dimension in order if dimension in free])
            first += len(free)
        sides = [1, 0] if batch_dimension in kept[0] else [0, 1]  # the batch should be the last dimension of the result
        produced = [*range(batch_rank), *kept[sides[0]], *kept[sides[1]]]
        new_dimensions = [
            reader.FactorDimensions(*(list(map(order.index, group)) for group in groups))
            for order, groups in zip(orders, dimensions)
        ]
        ip = ir.InsertionPoint(operation)
        product_type = writer.resized(result.type, _permuted(result.type.shape, produced))
        product = writer.product(product_type, _permuted(factors, sides), _permuted(new_dimensions, sides), ip)
        permutation = [produced.index(dimension) for dimension in _batch_last(len(produced), batch_dimension)]
        if permutation != sorted(permutation):
            product = writer.transposed(product, permutation, ip)
        self._replace(result, product)


_INDEXED_OPERATIONS = {"stablehlo.dynamic_slice", "stablehlo.dynamic_update_slice"}  # with an index for each dimension
# The operands after the arrays are indices or scalars.
_ARRAY_COUNTS = {"stablehlo.dynamic_update_slice": 2, "stablehlo.gather": 1}
# Attributes that contain a number for each dimension
_NUMBERS_FOR_DIMENSIONS = {
    "stablehlo.dynamic_slice": ("slice_sizes",),
    "stablehlo.pad": ("edge_padding_low", "edge_padding_high", "interior_padding"),
    "stablehlo.slice": ("start_indices", "limit_indices", "strides"),
}
_AXIS_ATTRIBUTES = {"stablehlo.concatenate": "dimension", "stablehlo.iota": "iota_dimension"}


class _WindowFields(NamedTuple):
    """What the dimension numbers of ``gather`` and ``scatter`` are called."""

    attribute: str
    window: str  # dimensions of the windows, in the result of ``gather`` or the updates of ``scatter``
    missing: str  # dimensions of the array that windows do not have
    batching: str  # dimensions of the array, each index vector belongs to one of its elements
    index_batching: str  # corresponding dimensions of the indices
    index_map: str  # the dimension of the array for each number of an index vector


_WINDOW_FIELDS = {
    "stablehlo.gather": _WindowFields(
        "dimension_numbers",
        "offset_dims",
        "collapsed_slice_dims",
        "operand_batching_dims",
        "start_indices_batching_dims",
        "start_index_map",
    ),
    "stablehlo.scatter": _WindowFields(
        "scatter_dimension_numbers",
        "update_window_dims",
        "inserted_window_dims",
        "input_batching_dims",
        "scatter_indices_batching_dims",
        "scatter_dims_to_operand_dims",
    ),
}

# Operations that relate an array and a part of it -> positions among the operands and results: those of the array, the
# part, and what is copied to another place
_PARTS_OF_ARRAYS = {
    "stablehlo.broadcast_in_dim": (-1, 0, -1),
    "stablehlo.concatenate": (-1, 0, -1),
    "stablehlo.dynamic_slice": (0, -1, -1),
    "stablehlo.dynamic_update_slice": (0, 1, 1),
    "stablehlo.pad": (-1, 0, -1),
    "stablehlo.reduce": (0, -1, 0),
    "stablehlo.slice": (0, -1, -1),
}
_REARRANGEMENTS = {"stablehlo.broadcast_in_dim", "stablehlo.reshape", "stablehlo.slice", "stablehlo.transpose"}
# Operations that do not access elements themselves
_VIEWS = {
    "func.call",
    "stablehlo.case",
    "stablehlo.if",
    "stablehlo.iota",
    "stablehlo.optimization_barrier",
    "stablehlo.reshape",
    "stablehlo.while",
}

_RULES: dict[str, Callable[[BatchLayout, ir.Operation], object]] = {
    **dict.fromkeys(_AXIS_ATTRIBUTES, BatchLayout._change_axis),
    **dict.fromkeys([*_NUMBERS_FOR_DIMENSIONS, *_INDEXED_OPERATIONS], BatchLayout._change_window),
    **dict.fromkeys(_WINDOW_FIELDS, BatchLayout._change_windows),
    "func.call": BatchLayout._change_call,
    "stablehlo.bitcast_convert": BatchLayout._change_bits,
    "stablehlo.broadcast_in_dim": BatchLayout._change_broadcast,
    "stablehlo.case": BatchLayout._change_branches,
    "stablehlo.custom_call": BatchLayout._change_custom_call,
    "stablehlo.dot_general": BatchLayout._change_product,
    "stablehlo.if": BatchLayout._change_branches,
    "stablehlo.optimization_barrier": BatchLayout._change_barrier,
    "stablehlo.reduce": BatchLayout._change_reduction,
    "stablehlo.reduce_precision": BatchLayout._change_similar,
    "stablehlo.reshape": BatchLayout._change_reshape,
    "stablehlo.reverse": BatchLayout._change_reversal,
    "stablehlo.transpose": BatchLayout._change_transposition,
    "stablehlo.while": BatchLayout._change_loop,
}
