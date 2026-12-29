"""Modules that make XLA execute a compiled program.

Everything that surrounds the computation remains the task of XLA, for example
the memory for results, donated arguments, asynchronous execution and errors.
Therefore the original module is replaced by a shell with the same signature
that merely contains a custom call, whose attribute holds the machine code.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager

from .compiler import mlir_reader as reader
from .compiler.device_programs import MANUAL_COMPUTATION, find_computations
from .loader import ATTRIBUTE, TARGET, encode

LAYOUT_MODE = "mhlo.layout_mode"  # attribute of arguments and results
_API_VERSION = 4  # of custom calls: XLA's foreign function interface
# Types of the additional results of long programs
PREDICATE = "tensor<i1>"
NUMBERS = "tensor<32xcomplex<f32>>"  # XLA executes programs in the background if they need 1000 operations


@dataclass(frozen=True)
class EmbeddedProgram:
    """The content of a shell."""

    serialized: bytes  # see ``program.serialize``
    is_long: bool  # whether XLA should execute it in the background, so that Python does not wait for it


def build_shell(module, program: EmbeddedProgram) -> ir.Module:
    """A shell for a program that takes the place of the whole module, which is not modified."""
    original = reader.main_function(module)
    with module.context, ir.Location.unknown():
        shell = _copy_module(module, lambda operation: reader.operation_name(operation) != "func.func")
        attributes = reader.entries(original.attributes) | _chosen_layouts(original)
        function = ir.Operation.create("func.func", regions=1, attributes=attributes, ip=ir.InsertionPoint(shell.body))
        signature = ir.FunctionType(ir.TypeAttr(original.attributes["function_type"]).value)
        locations = [ir.Location.unknown()] * len(signature.inputs)
        block = function.regions[0].blocks.append(*signature.inputs, arg_locs=locations)
        results = _add_call(block, signature.results, reader.aliased_results(original), program)
        ir.Operation.create("func.return", operands=results, ip=ir.InsertionPoint(block))
    return shell


def build_shell_for_devices(module, programs: Sequence[EmbeddedProgram], device_count: int) -> ir.Module:
    """A shell for programs that were made by ``device_programs.extract_programs``."""
    with module.context, ir.Location.unknown():
        shell = _copy_module(module, lambda operation: True)
        for name, attribute in _chosen_layouts(reader.main_function(module)).items():
            reader.main_function(shell).attributes[name] = attribute
        for computation, program in zip(find_computations(shell, device_count), programs, strict=True):
            (block,) = computation.regions[0].blocks
            operations = list(block.operations)
            result_types = [value.type for value in operations[-1].operands]
            for operation in reversed(operations):
                operation.erase()
            device = ir.Operation.create("stablehlo.partition_id", infer_type=True, ip=ir.InsertionPoint(block)).result
            results = _add_call(block, result_types, {}, program, [device])
            ir.Operation.create("sdy.return", operands=results, ip=ir.InsertionPoint(block))
        PassManager.parse("builtin.module(symbol-dce)").run(shell.operation)  # functions that only the programs need
    return shell


def _chosen_layouts(function) -> dict[str, ir.Attribute]:
    """Attributes for a program that lets the compiler choose how the elements of its results are arranged.

    XLA would choose the usual layout, because it does not see that the program
    demands another one for a value that it returns (see ``with_layout_constraint``).
    """
    descriptions = [reader.entries(description) for description in reader.attribute(function, "res_attrs") or ()]
    is_free = [str(description.get(LAYOUT_MODE)) == '"auto"' for description in descriptions]
    if not any(is_free):
        return {}
    for description, value in itertools.compress(zip(descriptions, _returned_values(function)), is_free):
        if layout := _demanded_layout(value):
            description[LAYOUT_MODE] = ir.StringAttr.get(f"{{{','.join(map(str, layout))}}}")
    return {"res_attrs": ir.ArrayAttr.get([ir.DictAttr.get(description) for description in descriptions])}


def _returned_values(operation) -> list[ir.Value]:
    """What the terminator of the body returns."""
    (block,) = operation.regions[0].blocks
    return list(list(block.operations)[-1].operands)


def _demanded_layout(value: ir.Value) -> list[int] | None:
    """The numbers of the dimensions, beginning with the one whose neighbors are next to each other in memory."""
    if isinstance(value, ir.BlockArgument):
        user = value.owner.owner
        is_operand = reader.operation_name(user) == MANUAL_COMPUTATION
        return _demanded_layout(user.operands[value.arg_number]) if is_operand else None
    result: ir.OpResult = ir.OpResult(value)
    operation = result.owner
    if reader.operation_name(operation) == MANUAL_COMPUTATION:  # look at the program for a single device
        return _demanded_layout(_returned_values(operation)[result.result_number])
    if reader.operation_name(operation) == "sdy.sharding_constraint":
        return _demanded_layout(operation.operands[0])
    if reader.string_attribute(operation, "call_target_name") != "LayoutConstraint":
        return None
    (layout,) = reader.layout_list(operation, "result_layouts")
    return layout


def _copy_module(module, is_needed: Callable[[ir.Operation], bool]) -> ir.Module:
    """A new module with the same attributes and some of the operations: functions, and meshes of devices."""
    copy = ir.Module.create()
    for name, attribute in reader.entries(module.operation.attributes).items():
        copy.operation.attributes[name] = attribute
    for operation in filter(is_needed, module.body):
        operation.clone(ir.InsertionPoint(copy.body))
    return copy


def _add_call(
    block: ir.Block,
    result_types: list[ir.Type],
    aliased_results: dict[int, int],
    program: EmbeddedProgram,
    first_operands: Sequence[ir.Value] = (),
) -> list[ir.OpResult]:
    """Add the call of a program that computes ``result_types`` from the arguments of the block.

    If it is long, its machine code also returns the predicate of a branch, see ``_add_expensive_branch``.
    """
    types = result_types + [ir.Type.parse(text) for text in (PREDICATE, NUMBERS) if program.is_long]
    operands = [*first_operands, *block.arguments]
    call = ir.Operation.create(
        "stablehlo.custom_call",
        types,
        operands,
        _call_attributes([value.type for value in operands], types, aliased_results, program.serialized),
        ip=ir.InsertionPoint(block),
    )
    if program.is_long:
        _add_expensive_branch(block, *call.results[-2:])
    return list(call.results)[: len(result_types)]


def _add_expensive_branch(block: ir.Block, predicate: ir.Value, numbers: ir.Value) -> None:
    """Let XLA know that the program should be executed in the background.

    XLA decides this by the number of floating point operations, but it does not
    know what custom calls do.  Therefore we add enough of them to a branch that
    is never taken.  The branch needs a side effect, or XLA would remove it.
    """
    branches = ir.Operation.create("stablehlo.if", operands=[predicate], regions=2, ip=ir.InsertionPoint(block)).regions
    taken, not_taken = (region.blocks.append() for region in branches)
    transform = {
        "fft_type": ir.Attribute.parse("#stablehlo<fft_type FFT>"),
        "fft_length": ir.DenseI64ArrayAttr.get(numbers.type.shape),
    }
    position = ir.InsertionPoint(taken)
    transformed = ir.Operation.create("stablehlo.fft", [numbers.type], [numbers], transform, ip=position)
    token = ir.Operation.create("stablehlo.create_token", [ir.Type.parse("!stablehlo.token")], ip=position)
    operands = [*transformed.results, *token.results]
    ir.Operation.create("stablehlo.outfeed", [token.results[0].type], operands, ip=position)
    for branch in (taken, not_taken):
        ir.Operation.create("stablehlo.return", ip=ir.InsertionPoint(branch))


def _call_attributes(
    inputs, results, aliased_results: dict[int, int], serialized_program: bytes
) -> dict[str, ir.Attribute]:
    aliases = [
        # Results form a tuple unless there is only one.
        "#stablehlo.output_operand_alias<"
        f"output_tuple_indices = [{result if len(results) > 1 else ''}], "
        f"operand_index = {argument}, operand_tuple_indices = []>"
        for argument, result in aliased_results.items()
    ]
    return {
        "call_target_name": ir.StringAttr.get(TARGET),
        "api_version": ir.IntegerAttr.get(ir.IntegerType.get_signless(32), _API_VERSION),
        "backend_config": ir.DictAttr.get({ATTRIBUTE: ir.StringAttr.get(encode(serialized_program))}),
        "has_side_effect": ir.BoolAttr.get(True),
        "operand_layouts": _row_major_layouts(inputs),
        "result_layouts": _row_major_layouts(results),
        "output_operand_aliases": ir.Attribute.parse(f"[{', '.join(aliases)}]"),
    }


def _row_major_layouts(types) -> ir.Attribute:
    ranks = [value_type.rank if isinstance(value_type, ir.RankedTensorType) else 0 for value_type in types]
    layouts = [f"dense<{list(reversed(range(rank)))}> : tensor<{rank}xindex>" for rank in ranks]
    return ir.Attribute.parse(f"[{', '.join(layouts)}]")
