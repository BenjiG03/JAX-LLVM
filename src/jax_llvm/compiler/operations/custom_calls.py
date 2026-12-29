"""Custom calls: functions that are generated, and those that other libraries have registered with XLA."""

from __future__ import annotations

from .. import mlir_reader as reader
from ..ir_builder import Value
from ..parallel import evaluation_time
from ..registry import CUSTOM_CALL_LOWERINGS, lowers, lowers_custom_call
from ..solver_estimates import solver_time
from ..tensors import ScalarTensor, element_count
from .control_flow import lower_identity
from .elementwise import elementwise, emit_elementwise
from .foreign_calls import FOREIGN_CALL_TIME, lower_foreign_call
from .lapack import lower_solver
from .sorting import sorted_along

SPECIAL_FUNCTIONS = {"cpu_lgamma_ffi": "chlo.lgamma", "cpu_digamma_ffi": "chlo.digamma"}


def custom_call_time(operation) -> float:
    """Estimated duration in nanoseconds."""
    return solver_time(operation) if reader.is_solver(operation) else FOREIGN_CALL_TIME.value


@lowers("stablehlo.custom_call", time=custom_call_time)
def lower_custom_call(lowering, entry) -> None:
    default = lower_solver if reader.is_solver(entry.operation) else lower_foreign_call
    CUSTOM_CALL_LOWERINGS.get(reader.string_attribute(entry.operation, "call_target_name"), default)(lowering, entry)


lowers_custom_call(
    "LayoutConstraint",
    "Sharding",
    "SPMDFullToShardShape",
    "SPMDShardToFullShape",
    "annotate_device_placement",
    "dce_sink",
)(lower_identity)


@lowers_custom_call(*SPECIAL_FUNCTIONS)
def lower_special_function(lowering, entry) -> None:
    operation = entry.operation
    name = SPECIAL_FUNCTIONS[reader.string_attribute(operation, "call_target_name")]
    shape, element_type = reader.tensor_type(operation.results[0])

    def compute(builder, *elements):
        return emit_elementwise(builder, name, elements, [element_type] * len(elements), element_type)

    lowering.bind_results(entry, [elementwise(lowering, compute, operation.operands, shape, element_type)])


@lowers_custom_call("cpu_csr_sparse_dense_ffi")
def lower_sparse_product(lowering, entry) -> None:
    """A matrix in the compressed sparse row format times a dense vector or matrix."""
    builder = lowering.builder
    values, row_starts, columns, dense = map(lowering.random_access, entry.operands)
    shape, element_type = reader.tensor_type(entry.results[0])
    result = lowering.allocate(shape, element_type)
    is_matrix = len(shape) == 2

    def arithmetic(name: str, *elements):
        return emit_elementwise(builder, f"stablehlo.{name}", elements, [element_type] * 2, element_type)

    def for_each_dense_column(body) -> None:
        builder.loop(shape[1] if is_matrix else 1, lambda column: body([column] if is_matrix else []))

    def compute_row(indices: list) -> None:
        (row,) = indices
        zero = lowering.constant_element(0, element_type)
        for_each_dense_column(lambda column: result.store(builder, zero, [row, *column]))
        start, end = (
            lowering.to_index(row_starts.element(builder, [position]), row_starts.element_type)
            for position in (row, builder.index_add(row, 1))
        )

        def add_entry(offset) -> None:
            position = [builder.index_add(start, offset)]
            value = values.element(builder, position)
            inner = lowering.to_index(columns.element(builder, position), columns.element_type)

            def accumulate(column: list) -> None:
                product = arithmetic("multiply", value, dense.element(builder, [inner, *column]))
                result.store(
                    builder, arithmetic("add", result.element(builder, [row, *column]), product), [row, *column]
                )

            for_each_dense_column(accumulate)

        builder.loop(builder.index_subtract(end, start), add_entry)

    time = values.size * element_count(shape[1:]) * evaluation_time([values, columns, dense, result])
    lowering.parallel.loop_nest(shape[:1], compute_row, time / max(1, shape[0]))
    lowering.bind_results(entry, [result])


@lowers_custom_call("ApproxTopK")
def lower_approximate_top_k(lowering, entry) -> None:
    """Computed exactly: sort along the dimension and keep the first elements."""
    operation = entry.operation
    operands = lowering.fusable(*operation.operands[: len(operation.results)])
    axis = reader.dictionary_attribute(operation, "mhlo.backend_config")["reduction_dim"]
    comparator = reader.attribute_text(operation, "called_computations").strip("[]@")

    def is_before(lhs, rhs) -> Value:
        arguments = [
            ScalarTensor(operand.element_type, element)
            for operand, pair in zip(operands, zip(lhs, rhs))
            for element in pair
        ]
        (result,) = lowering.call_function(comparator, arguments)
        return result.value

    count = reader.tensor_type(operation.results[0])[0][axis]
    lowering.bind_results(entry, sorted_along(lowering, operands, axis, is_before, count))
