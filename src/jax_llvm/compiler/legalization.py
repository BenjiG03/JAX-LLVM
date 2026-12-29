"""Simplifies programs before they are analyzed.

Operations without a lowering are expanded by passes that are part of StableHLO.
"""

from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Callable

import jaxlib
import numpy as np
from jaxlib.mlir import ir, passmanager
from jaxlib.mlir._mlir_libs import _stablehlo

from ..constants import constant
from ..element_types import BOOL
from . import mlir_reader as reader
from . import mlir_writer as writer
from .registry import ELEMENTWISE_OPERATIONS, OPERATION_LOWERINGS

# Expresses all operations of the CHLO dialect by others, although we compute most of them faster.
CHLO_EXPANSION = "builtin.module(func.func(chlo-legalize-to-stablehlo))"
# Accurate algorithms for some functions of complex numbers
COMPLEX_EXPANSION = "builtin.module(func.func(stablehlo-complex-math-expander))"
# Replaces operations by the results of equal ones, as XLA does.  Programs often contain the same calculation twice,
# for example if a function and its derivative are evaluated.
MERGING = "builtin.module(cse)"
FIRST_VERSION_WITH_MERGING = (0, 10, 2)  # of jaxlib; the pass of 0.10.0 crashes for LU decompositions
# Functions with at most this many operations are replaced by their content.
SMALL_FUNCTION = constant(
    "legalization.small_function",
    5,
    (1, 1000),
    "operations up to which functions are replaced by their content",
    also_affects="the compile time",
)
LONGEST_CHAIN = constant(
    "legalization.longest_chain", 5, (1, 20), "operations that calculate a constant divisor", maximum=20
)


@functools.cache
def _register_passes() -> None:
    _stablehlo.register_stablehlo_passes()


def expand_rare_operations(module) -> None:
    unknown = {reader.operation_name(operation) for operation in reader.walk(module)} - OPERATION_LOWERINGS.keys()
    if any(name.startswith("chlo.") for name in unknown):
        _run_pass(CHLO_EXPANSION, module)
    if any(map(_is_complex_logarithm, reader.walk(module))):  # passes replace operations, so look at them again
        _run_pass(COMPLEX_EXPANSION, module)


def merge_equal_operations(module) -> None:
    if tuple(map(int, re.findall(r"\d+", jaxlib.__version__)[:3])) >= FIRST_VERSION_WITH_MERGING:
        _run_pass(MERGING, module)


def _run_pass(pipeline: str, module) -> None:
    _register_passes()
    with module.context:
        passmanager.PassManager.parse(pipeline).run(module.operation)


def _is_complex_logarithm(operation) -> bool:
    is_logarithm = reader.operation_name(operation) == "stablehlo.log_plus_one"
    return is_logarithm and reader.tensor_type(operation.results[0])[1].is_complex


def remove_neutral_operations(module) -> None:
    """Remove conversions to the same type and factors of one, which JAX often creates."""
    for operation in list(reader.walk(module)):
        original = _unchanged_operand(operation)
        if original is not None:
            operation.results[0].replace_all_uses_with(original)
            operation.erase()


def _unchanged_operand(operation) -> ir.Value | None:
    name = reader.operation_name(operation)
    if name == "stablehlo.convert":
        (operand,) = operation.operands
        return operand if operand.type == operation.results[0].type else None
    if name == "stablehlo.multiply":
        first, second = operation.operands
        return first if reader.scalar_constant(second) == 1 else second if reader.scalar_constant(first) == 1 else None
    return None


def inline_small_functions(module) -> None:
    """Replace calls like those of ``jnp.where`` and ``jnp.roll`` by what these functions do.

    This hardly makes a program longer, but its analysis does not look across calls when it decides which arrays
    have to be stored.  The same is true for ``align_results_with_xla``, so functions that receive or return a mask
    are replaced, too.
    """
    functions = {
        reader.string_attribute(function, "sym_name"): function.operation
        for function in module.body.operations
        if reader.operation_name(function) == "func.func"
    }
    small = {name for name, function in functions.items() if _is_small(function)}
    with module.context, ir.Location.unknown():
        for function in functions.values():
            pending = [*reader.walk(function)][::-1]
            while pending:
                operation = pending.pop()
                name = reader.called_function(operation)
                if name in small or (name in functions and _exchanges_mask(operation, functions[name])):
                    pending += _inline(operation, functions[name])[::-1]


def _is_small(function: ir.Operation) -> bool:
    count = sum(1 for _ in itertools.islice(reader.walk(function), SMALL_FUNCTION.value + 2))
    return count <= SMALL_FUNCTION.value + 1  # one more because of ``return``


def _exchanges_mask(call, function: ir.Operation) -> bool:
    *_, terminator = function.regions[0].blocks[0].operations
    return any(_mask(value) is not None for value in (*call.operands, *terminator.operands))


def _inline(call, function: ir.Operation) -> list[ir.Operation]:
    """Replace a call by the operations of the function; returns the copies, including nested operations."""
    block = function.regions[0].blocks[0]
    *operations, terminator = block.operations
    new_values = dict(zip(block.arguments, call.operands))
    copies = []
    for operation in operations:
        copy = operation.operation.clone(ip=ir.InsertionPoint(call))
        new_operations = [copy, *reader.walk(copy)]
        for original, new in zip([operation, *reader.walk(operation)], new_operations):
            for position, value in enumerate(original.operands):
                if value in new_values:
                    new.operands[position] = new_values[value]
        new_values.update(zip(operation.results, copy.results))
        copies += new_operations
    for result, value in zip(call.results, terminator.operands):
        result.replace_all_uses_with(new_values[value])
    call.erase()
    return copies


def align_results_with_xla(module) -> None:
    """Change some products and quotients in the same way as XLA, because programs rely on the results.

    - ``mask * x`` is zero where the mask is false, even if ``x`` is infinite or not a number there.  This contradicts
      the standard for floating point numbers, but programs multiply logarithms with a mask, for example.  The same
      applies to some quotients, and to products of vectors.
    - ``x / constant`` is computed as ``x * (1 / constant)``, which also takes less time.  It is rounded differently, so
      whether the quotient of a number just below a limit reaches the quotient of the limit depends on this.
    """
    replacements: dict[str, Callable] = {
        "stablehlo.multiply": _product_with_mask,
        "stablehlo.divide": _quotient,
        "stablehlo.dot_general": _scalar_product_with_mask,
    }
    with module.context, ir.Location.unknown():
        for operation in list(reader.walk(module)):
            name = reader.operation_name(operation)
            result = replacements[name](*operation.operands, operation) if name in replacements else None
            if result is not None:
                operation.results[0].replace_all_uses_with(result)
                operation.erase()


def _mask(value):
    """The array of conditions which has been converted to these numbers, if there is one."""
    if reader.origin(value) != "stablehlo.convert":
        return None
    (original,) = value.owner.operands
    return original if reader.tensor_type(original)[1] == BOOL else None


def _masked(mask, value, ip: ir.InsertionPoint) -> ir.Value:
    return writer.create("stablehlo.select", value.type, [mask, value, writer.filled(value.type, 0, ip)], ip)


def _product_with_mask(first, second, product) -> ir.Value | None:
    for factor, other in ((second, first), (first, second)):
        mask = _mask(factor)
        if mask is not None:
            return _masked(mask, other, ir.InsertionPoint(product))
    return None


def _quotient(dividend, divisor, quotient) -> ir.Value | None:
    masked = _quotient_of_mask(dividend, divisor, quotient)
    if masked is not None:
        return masked
    element_type, ip = reader.tensor_type(divisor)[1], ir.InsertionPoint(quotient)
    if element_type.is_integer or element_type.mlir_name == "bf16" or reader.is_constant(dividend):
        return None  # The inverse would be zero or too inaccurate, or nobody has to divide when the program runs.
    inverse = _inverse_of_constant(divisor, ip)
    return None if inverse is None else writer.create("stablehlo.multiply", divisor.type, [dividend, inverse], ip)


def _inverse_of_constant(value, ip: ir.InsertionPoint) -> ir.Value | None:
    name = reader.origin(value)
    if name == "stablehlo.constant":
        numbers = reader.constant_value(value.owner)
        with np.errstate(all="ignore"):
            return writer.constant(np.ones_like(numbers) / numbers, value.type, ip)
    if name == "stablehlo.broadcast_in_dim":
        inverse = _inverse_of_constant(value.owner.operands[0], ip)
        attributes = reader.entries(value.owner.attributes)
        return None if inverse is None else writer.create(name, value.type, [inverse], ip, attributes)
    if _is_constant_number(value, LONGEST_CHAIN.value):
        return writer.create("stablehlo.divide", value.type, [writer.filled(value.type, 1, ip), value], ip)
    return None


def _is_constant_number(value, longest_chain: int) -> bool:
    """Whether a number is a constant or calculated from constants by a few operations, like ``jnp.sqrt(2)``."""
    name = reader.origin(value)
    return name == "stablehlo.constant" or (
        longest_chain > 0
        and name in ELEMENTWISE_OPERATIONS
        and reader.rank_of(value) == 0
        and all(_is_constant_number(operand, longest_chain - 1) for operand in value.owner.operands)
    )


def _quotient_of_mask(dividend, divisor, quotient) -> ir.Value | None:
    """XLA multiplies by the inverse of the divisor if this is a real number, a constant or a square root."""
    mask, origin = _mask(dividend), reader.origin(divisor)
    is_single_number = origin == "stablehlo.broadcast_in_dim" and reader.rank_of(divisor.owner.operands[0]) == 0
    is_inverted = is_single_number or origin in ("stablehlo.constant", "stablehlo.sqrt", "stablehlo.rsqrt")
    if mask is None or not is_inverted or reader.tensor_type(divisor)[1].is_complex:
        return None
    ip = ir.InsertionPoint(quotient)
    ones = writer.filled(divisor.type, 1, ip)
    return _masked(mask, writer.create("stablehlo.divide", divisor.type, [ones, divisor], ip), ip)


def _scalar_product_with_mask(first, second, product) -> None:
    lhs, rhs = reader.factor_dimensions(product)
    if lhs != rhs or lhs.free:
        return
    for position, (factor, other) in enumerate(((second, first), (first, second))):
        mask = _mask(factor)
        if mask is not None:
            product.operands[position] = _masked(mask, other, ir.InsertionPoint(product))
            return


def exchange_transposed_factors(module) -> None:
    """Compute ``(a @ b).T`` as ``b.T @ a.T``.

    JAX creates such products for batches of vectors and for derivatives.  The factors do not have to be transposed,
    because ``dot_general`` can multiply along any of their dimensions.
    """
    with module.context, ir.Location.unknown():
        for operation in list(reader.walk(module)):
            if reader.operation_name(operation) == "stablehlo.transpose":
                (array,) = operation.operands
                if reader.origin(array) == "stablehlo.dot_general" and len([*array.uses]) == 1:
                    _exchange_factors(array.owner, operation)


def _exchange_factors(product, transposition) -> None:
    dimensions, (result,) = reader.factor_dimensions(product), transposition.results
    batch_rank, rank = len(dimensions[0].batch), reader.rank_of(result)
    first_column = batch_rank + len(dimensions[0].free)
    exchanged = [*range(batch_rank), *range(first_column, rank), *range(batch_rank, first_column)]
    if reader.integer_list(reader.attribute_text(transposition, "permutation")) == exchanged:
        factors, ip = [*product.operands][::-1], ir.InsertionPoint(product)
        result.replace_all_uses_with(writer.product(result.type, factors, dimensions[::-1], ip))
        transposition.erase()
        product.erase()


def separate_constant_indices(module) -> None:
    """Let ``gather`` select along as few dimensions as possible: ``a[indices, 3:7]`` becomes ``a[:, 3:7][indices]``.

    Then the other dimensions can be split, and the additional slice is only a view.
    """
    with module.context, ir.Location.unknown():
        for operation in list(reader.walk(module)):
            if reader.operation_name(operation) == "stablehlo.gather":
                _separate_constant_indices(operation)


def _separate_constant_indices(gather) -> None:
    array, index_vectors = gather.operands
    numbers = reader.dimension_numbers(gather, "dimension_numbers")
    axis, indexed_dimensions = numbers.get("index_vector_dim", 0), numbers.get("start_index_map", [])
    if reader.origin(index_vectors) != "stablehlo.concatenate":
        return
    indices = list(index_vectors.owner.operands)
    if reader.integer_attribute(index_vectors.owner, "dimension") != axis or len(indices) != len(indexed_dimensions):
        return
    constants = {dimension: reader.scalar_constant(index) for dimension, index in zip(indexed_dimensions, indices)}
    remaining = [dimension for dimension in indexed_dimensions if constants[dimension] is None]
    if not 0 < len(remaining) < len(indices):
        return
    shape, window = array.type.shape, reader.integer_list(reader.attribute_text(gather, "slice_sizes"))
    starts, limits = [0] * len(shape), list(shape)
    for dimension, first in constants.items():
        if first is not None:
            starts[dimension] = min(max(first, 0), shape[dimension] - window[dimension])
            limits[dimension] = starts[dimension] + window[dimension]
    ip = ir.InsertionPoint(gather)
    kept = [index for dimension, index in zip(indexed_dimensions, indices) if dimension in remaining]
    vector_shape = list(index_vectors.type.shape)
    vector_shape[axis] = len(kept)
    vectors_type = writer.resized(index_vectors.type, vector_shape)
    dimension_numbers = re.sub(
        r"start_index_map = \[.*?\]",
        f"start_index_map = {remaining}",
        reader.attribute_text(gather, "dimension_numbers"),
    )
    gather.operands[0] = writer.crop(array, starts, limits, ip)
    gather.operands[1] = writer.create(
        "stablehlo.concatenate", vectors_type, kept, ip, {"dimension": writer.integer(axis)}
    )
    gather.attributes["dimension_numbers"] = ir.Attribute.parse(dimension_numbers)
