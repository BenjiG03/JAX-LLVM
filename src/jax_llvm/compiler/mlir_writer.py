"""Creates StableHLO operations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from jaxlib.mlir import ir

from ..element_types import from_mlir_name
from .mlir_reader import FactorDimensions


def create(
    name: str, result_type: ir.Type, operands: Sequence, ip: ir.InsertionPoint, attributes: dict | None = None
) -> ir.OpResult:
    """The result of a new operation; requires a current location."""
    return ir.Operation.create(name, [result_type], operands, attributes=attributes, ip=ip).result


def integers(values: Sequence[int]) -> ir.Attribute:
    return ir.DenseI64ArrayAttr.get(values)


def integer(value: int) -> ir.Attribute:
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)


def resized(array_type: ir.RankedTensorType, shape: Sequence[int]) -> ir.RankedTensorType:
    return ir.RankedTensorType.get(shape, array_type.element_type)


def convert(value: ir.Value, element_type: ir.Type, ip: ir.InsertionPoint) -> ir.Value:
    return create("stablehlo.convert", ir.RankedTensorType.get(value.type.shape, element_type), [value], ip)


def broadcast(scalar: ir.Value, array_type: ir.Type, ip: ir.InsertionPoint) -> ir.OpResult:
    return create("stablehlo.broadcast_in_dim", array_type, [scalar], ip, {"broadcast_dimensions": integers([])})


def constant(values: np.ndarray, array_type: ir.RankedTensorType, ip: ir.InsertionPoint) -> ir.OpResult:
    attribute = ir.DenseElementsAttr.get(values, type=array_type)
    return create("stablehlo.constant", array_type, [], ip, {"value": attribute})


def filled(array_type: ir.RankedTensorType, number: int, ip: ir.InsertionPoint) -> ir.OpResult:
    """An array with equal elements of any type."""
    value = np.array(number, from_mlir_name(str(array_type.element_type)).dtype)
    return broadcast(constant(value, resized(array_type, []), ip), array_type, ip)


def transposed(array: ir.Value, permutation: Sequence[int], ip: ir.InsertionPoint) -> ir.OpResult:
    """Dimension ``i`` of the result is dimension ``permutation[i]`` of the array."""
    array_type = resized(array.type, [array.type.shape[dimension] for dimension in permutation])
    return create("stablehlo.transpose", array_type, [array], ip, {"permutation": integers(permutation)})


def product(
    result_type: ir.Type, factors: Sequence[ir.Value], dimensions: Sequence[FactorDimensions], ip: ir.InsertionPoint
) -> ir.OpResult:
    """A product of matrices, or of arrays with other ranks."""
    lhs, rhs = dimensions
    fields = {
        "lhs_batching_dimensions": lhs.batch,
        "rhs_batching_dimensions": rhs.batch,
        "lhs_contracting_dimensions": lhs.contracted,
        "rhs_contracting_dimensions": rhs.contracted,
    }
    numbers = ir.Attribute.parse(f"#stablehlo.dot<{', '.join(f'{key} = {value}' for key, value in fields.items())}>")
    return create("stablehlo.dot_general", result_type, factors, ip, {"dot_dimension_numbers": numbers})


def crop(array: ir.Value, starts: Sequence[int], limits: Sequence[int], ip: ir.InsertionPoint) -> ir.Value:
    shape = [limit - start for start, limit in zip(starts, limits)]
    attributes = {
        "start_indices": integers(starts),
        "limit_indices": integers(limits),
        "strides": integers([1] * len(shape)),
    }
    return create("stablehlo.slice", resized(array.type, shape), [array], ip, attributes)


def index_type() -> ir.RankedTensorType:
    return ir.RankedTensorType.get([], ir.IntegerType.get_signless(64))


def index_constant(value: int, ip: ir.InsertionPoint) -> ir.Value:
    attributes = {"value": ir.DenseElementsAttr.get_splat(index_type(), integer(value))}
    return create("stablehlo.constant", index_type(), [], ip, attributes)
