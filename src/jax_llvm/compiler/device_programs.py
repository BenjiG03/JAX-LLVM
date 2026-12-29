"""Programs that several devices execute at the same time.

The body of ``jax.shard_map`` or ``jax.pmap`` says what a single device does
with its parts of the arrays, so it can be compiled like any other program.
Operations outside of it belong to all devices together.
"""

from __future__ import annotations

import math

from jaxlib.mlir import ir

from . import mlir_reader as reader

MANUAL_COMPUTATION = "sdy.manual_computation"


def find_computations(module, device_count: int) -> list[ir.Operation]:
    """Operations of the main function whose body is executed once by every device."""
    meshes = reader.meshes(module)
    computations = []
    for operation in reader.main_function(module).regions[0].blocks[0].operations:
        if reader.operation_name(operation) == MANUAL_COMPUTATION:
            axis_sizes = meshes[reader.mesh_of_computation(operation)]
            axes = reader.quoted_strings(operation, "manual_axes")
            if math.prod(axis_sizes[axis] for axis in axes) == device_count:
                computations.append(operation.operation)
    return computations


def extract_programs(module, device_count: int) -> list[ir.Module]:
    """For each of these operations, a module whose main function is the body."""
    count = len(find_computations(module, device_count))
    return [_extract_program(module.operation.clone(ip=False), device_count, position) for position in range(count)]


def _extract_program(module: ir.Module, device_count: int, position: int) -> ir.Module:
    main = reader.main_function(module)
    computation = find_computations(module, device_count)[position]
    (body,) = computation.regions[0].blocks
    with module.context, ir.Location.unknown():
        *_, terminator = body.operations
        returned = list(terminator.operands)
        signature = ir.FunctionType.get([value.type for value in body.arguments], [value.type for value in returned])
        attributes = {"sym_name": main.attributes["sym_name"], "function_type": ir.TypeAttr.get(signature)}
        function = ir.Operation.create("func.func", attributes=attributes, regions=1, ip=ir.InsertionPoint(main))
        ir.Operation.create("func.return", operands=returned, ip=ir.InsertionPoint(terminator))
        terminator.erase()
        body.append_to(function.regions[0])
        main.erase()
    return module
