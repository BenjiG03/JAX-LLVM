"""Helpers for reading StableHLO modules through jaxlib's MLIR bindings.

Structured attributes (gather/scatter/convolution dimension numbers, layouts,
...) are read from their printed form.  The textual syntax of these attributes
is stable, whereas the Python classes exposed for them differ between jaxlib
releases.
"""

from __future__ import annotations

import functools
import math
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

import numpy as np
from jaxlib.mlir import ir

from ..element_types import IDENTITY_ELEMENTS, ElementType, from_mlir_name

BATCH_LAST = "jax_llvm.batch_last"  # attribute of solvers whose arrays have another layout, see ``batch_layout``
# Attribute of functions that process parts of arrays: how many bytes the whole arrays need, for all arguments
WHOLE_SIZES = "jax_llvm.whole_sizes"

_CALLS = {"func.call": "callee", "stablehlo.composite": "decomposition"}  # -> attribute with the name of a function

_TENSOR_TYPE = re.compile(r"^tensor<((?:\d+x)*)(.*)>$")
_INTEGER = re.compile(r"-?\d+")
_BRACKETS = re.compile(r"\[([^\]]*)\]")
_FIELD = re.compile(r"(\w+)\s*=\s*(\[[^\]]*\]|-?\d+)")
_DICTIONARY_ENTRY = re.compile(r'([\w.]+)\s*=\s*("[^"]*"|-?\d+(?:\.\d+(?:e[+-]?\d+)?)?|true|false)')
_NUMBER = re.compile(r"0x[0-9A-Fa-f]+|[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")
_DENSE_LIST = re.compile(r"dense<([^>]*)>\s*:\s*tensor<")
_QUOTED = re.compile(r'"([^"]*)"')
_ESCAPED = re.compile(rb"\\(?:(\\)|([0-9A-F]{2}))")
_BRACES = re.compile(r"\{([^{}]*)\}")
_SYMBOL = re.compile(r"@(\w+)")
_ALIAS = re.compile(r"output_tuple_indices = \[(\d*)\], operand_index = (\d+)")
_MESH_AXIS = re.compile(r'"([^"]*)"=(\d+)')
_SHARDING = re.compile(r"<@([^,]+), \[((?:\{[^{}]*\}(?:p\d+)?(?:, )?)*)\]")


def operation_name(operation) -> str:
    return operation.operation.name


def origin(value) -> str:
    """The name of the operation that computes a value; it is empty for arguments of functions and loops."""
    return "" if isinstance(value, ir.BlockArgument) else operation_name(value.owner)


class ArrayType(NamedTuple):
    shape: tuple[int, ...]
    element_type: ElementType
    size: int  # number of elements
    byte_size: int


@functools.cache
def _parse_type(text: str) -> ArrayType | None:
    if "token" in text:
        return None
    match = _TENSOR_TYPE.match(text)
    if match is None:
        raise NotImplementedError(f"unsupported value type: {text}")
    shape, element_type = tuple(int(size) for size in match[1].split("x") if size), from_mlir_name(match[2])
    size = math.prod(shape)
    return ArrayType(shape, element_type, size, size * element_type.byte_size)


class _KnownTypes(threading.local):
    """Types that this thread has read before.  They must not be kept for good, because each refers to its context."""

    arrays: dict[ir.Type, ArrayType | None] | None = None


_known_types = _KnownTypes()


@contextmanager
def remembered_types() -> Iterator[None]:
    """Reading the type of a value takes a microsecond, since MLIR has to print it, but only once in this context."""
    enclosing, _known_types.arrays = _known_types.arrays, {}
    try:
        yield
    finally:
        _known_types.arrays = enclosing


def array_type(value) -> ArrayType | None:
    """The type of an MLIR value, or None if it is a token."""
    known, mlir_type = _known_types.arrays, value.type
    if known is None:
        return _parse_type(str(mlir_type))
    try:
        return known[mlir_type]
    except KeyError:
        known[mlir_type] = _parse_type(str(mlir_type))
        return known[mlir_type]


def tensor_type(value) -> tuple[tuple[int, ...], ElementType]:
    """Static shape and element type of an MLIR value."""
    found = array_type(value)
    if found is None:
        raise NotImplementedError("a token is not an array")
    return found.shape, found.element_type


def rank_of(value) -> int:
    found = array_type(value)
    return 0 if found is None else len(found.shape)


def size_of(value) -> int:
    """Number of elements."""
    found = array_type(value)
    return 0 if found is None else found.size


def byte_size(value) -> int:
    found = array_type(value)
    return 0 if found is None else found.byte_size


def whole_byte_size(value) -> int:
    """The size of an array.  If it is only a part of one, as an argument of a function for a tile, all of it counts."""
    if isinstance(value, ir.BlockArgument):
        sizes = attribute(value.owner.owner, WHOLE_SIZES)
        if sizes is not None:
            return sizes[value.arg_number]
    return byte_size(value)


def _unescape(text: str) -> str:
    """In printed names, backslashes are doubled, and other special characters are hexadecimal bytes of UTF-8."""
    return _ESCAPED.sub(lambda match: match[1] or bytes.fromhex(match[2].decode()), text.encode()).decode()


def source_location(operation) -> str:
    """The line of Python code that an operation comes from, otherwise the name that JAX gives to it."""
    text = str(operation.location)
    line = re.search(r'\("([^"]+)":(\d+)', text)
    if line:
        return f"{_unescape(line[1])}:{line[2]}"
    name = re.match(r'loc\("([^"]*)"', text)
    return _unescape(name[1]) if name else "unknown location"


def is_token(value) -> bool:
    return array_type(value) is None


def attribute(operation, name: str):
    """The attribute ``name`` or None; attributes that cannot be cast return None."""
    try:
        return operation.attributes[name]
    except KeyError:
        return None


def entries(dictionary) -> dict[str, ir.Attribute]:
    """The content of a dictionary attribute, or of the attributes of an operation."""
    names = [getattr(entry, "name", entry) for entry in dictionary or ()]
    return {name: dictionary[name] for name in names}


def array_dtype(array_attribute) -> np.dtype:
    """The type of the elements of e.g. ``array<i64: 1, 2>`` or ``dense<[1, 2]> : tensor<2xi64>``."""
    text = str(array_attribute)
    match = re.match(r"array<(\w+)", text) or re.search(r"tensor<(?:\d+x)*(\w+)>$", text)
    if match is None:
        raise NotImplementedError(f"unsupported attribute: {text[:100]}")
    return from_mlir_name(match[1]).dtype


def batch_shape(custom_call) -> tuple[int, ...]:
    """The leading dimensions of all arrays that number independent problems, for example different matrices."""
    count = entries(attribute(custom_call, "mhlo.frontend_attributes")).get("num_batch_dims")
    if count is not None:
        rank = int(ir.StringAttr(count).value)
    else:  # Exported programs do not contain the number, which JAX derives from the shapes of the matrices.
        rank = max(map(rank_of, custom_call.operands)) - 2 if is_solver(custom_call) else 0
    return tensor_type(custom_call.operands[0])[0][:rank] if rank else ()


def has_batch_last(solver) -> bool:
    """Whether the last dimension of all arrays numbers independent problems, too."""
    return attribute(solver, BATCH_LAST) is not None


def problem_shape(custom_call, array) -> tuple[int, ...]:
    """The dimensions that an array has for each of these problems."""
    shape, _ = tensor_type(array)
    return shape[len(batch_shape(custom_call)) : len(shape) - has_batch_last(custom_call)]


def is_solver(custom_call) -> bool:
    """Whether this is a routine of LAPACK or BLAS that is applied to matrices."""
    return solver_routine(custom_call) != ""


def solver_routine(custom_call) -> str:
    """The name in LAPACK without the letter for the type of the elements, e.g. ``potrf``; empty for other calls."""
    match = re.fullmatch(r"lapack_\w(\w+)_ffi", string_attribute(custom_call, "call_target_name"))
    return match[1] if match and (has_batch_last(custom_call) or _has_matrices_by_columns(custom_call)) else ""


def _has_matrices_by_columns(custom_call) -> bool:
    """Whether matrices are stored as LAPACK expects it, which would compute something else otherwise."""
    rank = max(map(rank_of, custom_call.operands), default=0)
    layouts = [*layout_list(custom_call, "operand_layouts"), *layout_list(custom_call, "result_layouts")]
    layouts_of_matrices = [layout for layout in layouts if len(layout) == rank]
    expected = [rank - 2, rank - 1, *reversed(range(rank - 2))]
    return layouts_of_matrices != [] and all(layout == expected for layout in layouts_of_matrices)


class RightHandSides(NamedTuple):
    """Where a solver has the right-hand sides of systems of linear equations with the same matrix."""

    operand: int
    result: int  # which contains the solutions
    dimension: int  # of both arrays; the systems along it are independent of each other


def right_hand_sides(custom_call) -> RightHandSides | None:
    routine = solver_routine(custom_call)
    if routine not in ("trsm", "gtsv"):
        return None
    operand, result = (1, 0) if routine == "trsm" else (3, 3)
    # Triangular matrices may also be on the right side of the unknowns, so that each row contains a solution.
    has_rows = dictionary_attribute(custom_call, "mhlo.backend_config").get("side") == ord("R")
    rank = rank_of(custom_call.operands[operand]) - has_batch_last(custom_call)
    return RightHandSides(operand, result, rank - (2 if has_rows else 1))


def attribute_text(operation, name: str, default: str = "") -> str:
    value = attribute(operation, name)
    return default if value is None else str(value)


def string_attribute(operation, name: str) -> str:
    return attribute_text(operation, name).strip('"')


def walk(operation) -> Iterator:
    """All operations within the regions of another one."""
    for region in operation.operation.regions:
        for block in region.blocks:
            for nested in block.operations:
                yield nested
                yield from walk(nested)


def main_function(module) -> ir.Operation:
    """The function that the program consists of."""
    (main,) = (function for function in module.body.operations if string_attribute(function, "sym_name") == "main")
    return main.operation


def aliased_results(function) -> dict[int, int]:
    """Numbers of arguments that the caller does not need any more -> number of the result that replaces them."""
    descriptions = attribute(function, "arg_attrs") or []
    aliases = {}
    for position, description in enumerate(descriptions):
        result = entries(description).get("tf.aliasing_output")
        if result is not None:
            aliases[position] = ir.IntegerAttr(result).value
    return aliases


def operands_in_results(custom_call) -> dict[int, int]:
    """Numbers of operands whose memory the called function uses for a result -> number of the result."""
    text = attribute_text(custom_call, "output_operand_aliases")
    return {int(operand): int(result or 0) for result, operand in _ALIAS.findall(text)}


def called_function(operation) -> str | None:
    """Name of the function invoked by a call-like operation."""
    name = _CALLS.get(operation_name(operation))
    return attribute_text(operation, name).strip('@"') if name else None


def integer_list(text: str) -> list[int]:
    """Parse ``array<i64: 1, 0>``, ``array<i64>`` or ``[1, 0]``."""
    numbers = text.partition(":")[2] if text.startswith("array<") else text
    return [int(number) for number in _INTEGER.findall(numbers)]


def integer_attribute(operation, name: str, default: int = 0) -> int:
    text = attribute_text(operation, name)
    match = _INTEGER.search(text)
    return int(match.group()) if match else default


def boolean_attribute(operation, name: str, default: bool = False) -> bool:
    text = attribute_text(operation, name)
    return default if not text else text.startswith("true")


def enum_attribute(operation, name: str, default: str = "") -> str:
    """The last word of e.g. ``#stablehlo<comparison_direction GT>``."""
    text = attribute_text(operation, name)
    return text.rstrip(">").split()[-1] if text else default


def dimension_numbers(operation, name: str) -> dict[str, Any]:
    """Parse ``#stablehlo.gather<offset_dims = [1], index_vector_dim = 1>``."""
    text = attribute_text(operation, name)
    fields: dict[str, Any] = {}
    for key, value in _FIELD.findall(text):
        fields[key] = integer_list(value) if value.startswith("[") else int(value)
    return fields


class FactorDimensions(NamedTuple):
    """The dimensions of one of the factors of ``dot_general``."""

    batch: list[int]  # Results are calculated from factors with the same indices along these dimensions ...
    contracted: list[int]  # ... by adding the products along these ones.
    free: list[int]  # dimensions of the result that the other factor does not have


def factor_dimensions(product) -> list[FactorDimensions]:
    """For both factors of ``dot_general``."""
    numbers = dimension_numbers(product, "dot_dimension_numbers")
    factors = []
    for side, factor in zip(("lhs", "rhs"), product.operands):
        batch, contracted = (numbers.get(f"{side}_{kind}_dimensions", []) for kind in ("batching", "contracting"))
        free = [dimension for dimension in range(rank_of(factor)) if dimension not in {*batch, *contracted}]
        factors.append(FactorDimensions(batch, contracted, free))
    return factors


def combining_operation(operation) -> str | None:
    """The associative operation with which ``reduce`` or ``scatter`` combines two elements, if it is only one."""
    block = operation.regions[0].blocks[0]
    first, *others = block.operations
    name = operation_name(first)
    combines_both = len(others) == 1 and set(first.operands) == set(block.arguments)
    return name if combines_both and name in IDENTITY_ELEMENTS else None


def convolution_layouts(operation) -> list[list[str]]:
    """What the dimensions of input, kernel and output stand for, e.g. ``["b", "f", "0", "1"]`` for the input."""
    layouts = _BRACKETS.findall(attribute_text(operation, "dimension_numbers"))
    return [[name.strip() for name in layout.split(",")] for layout in layouts]


def dictionary_attribute(operation, name: str) -> dict[str, Any]:
    """Parse a flat dictionary such as ``{index = 0 : ui64, mode = 86 : ui8}``."""
    text = attribute_text(operation, name)
    result: dict[str, Any] = {}
    for key, value in _DICTIONARY_ENTRY.findall(text):
        if value.startswith('"'):
            result[key] = value[1:-1]
        elif value in ("true", "false"):
            result[key] = value == "true"
        else:
            result[key] = float(value) if "." in value else int(value)
    return result


def layout_list(operation, name: str) -> list[list[int]]:
    """Minor-to-major orders from ``operand_layouts``/``result_layouts``."""
    text = attribute_text(operation, name)
    return [[int(number) for number in _INTEGER.findall(body)] for body in _DENSE_LIST.findall(text)]


def integer_matrix(operation, name: str) -> np.ndarray:
    """An attribute such as ``dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>``."""
    value = operation.attributes[name]
    return _dense_to_numpy(value, *tensor_type(value))


def quoted_strings(operation, name: str) -> list[str]:
    return _QUOTED.findall(attribute_text(operation, name))


def mesh_axes(operation) -> dict[str, int]:
    """Names and sizes of the axes of ``sdy.mesh @mesh = <["x"=4, "y"=2]>``."""
    text = attribute_text(operation, "mesh")
    axis_sizes = {name: int(size) for name, size in _MESH_AXIS.findall(text)}
    if axis_sizes and "device_ids" in text:  # a mesh without axes stands for a single device
        raise NotImplementedError("meshes with another order of the devices are not supported")
    return axis_sizes


def meshes(module) -> dict[str, dict[str, int]]:
    """The axes of all meshes of a module."""
    return {
        string_attribute(operation, "sym_name"): mesh_axes(operation)
        for operation in module.body.operations
        if operation_name(operation) == "sdy.mesh"
    }


def mesh_of_computation(manual_computation) -> str:
    """Name of the mesh over which ``jax.shard_map`` distributes the work."""
    for name in ("in_shardings", "out_shardings"):
        for mesh, _ in shardings(manual_computation, name):
            return mesh
    raise NotImplementedError("shard_map without arrays is not supported")


def shardings(operation, name: str) -> list[tuple[str, list[list[str]]]]:
    """For every value of ``<[<@mesh, [{"x"}, {}]>, ...]>``: the mesh, and the axes that divide each dimension."""
    text = attribute_text(operation, name)
    if '":(' in text:
        raise NotImplementedError("shardings with parts of mesh axes are not supported")
    return [
        (mesh, [_QUOTED.findall(axes) for axes in _BRACES.findall(dimensions)])
        for mesh, dimensions in _SHARDING.findall(text)
    ]


def device_groups(operation, name: str, meshes: dict[str, dict[str, int]]) -> list[list[int]]:
    """Numbers of the devices that communicate, listed explicitly or given by axes of a mesh."""
    text = attribute_text(operation, name)
    if "mesh_axes" not in text:
        return integer_matrix(operation, name).tolist()
    if "sub_axis_info" in text:
        raise NotImplementedError("communication along parts of mesh axes is not supported")
    (mesh,) = _SYMBOL.findall(text)
    axes = meshes[mesh]
    numbers = np.arange(math.prod(axes.values())).reshape(tuple(axes.values()))
    names = _QUOTED.findall(text)
    positions = [list(axes).index(name) for name in names]
    numbers = np.moveaxis(numbers, positions, range(-len(names), 0))
    return numbers.reshape(-1, math.prod(axes[name] for name in names)).tolist()


def padding_pairs(operation, name: str, rank: int) -> list[tuple[int, int]]:
    """Low and high padding of every dimension."""
    pairs = integer_matrix(operation, name)
    return [(0, 0)] * rank if pairs is None else [(int(low), int(high)) for low, high in pairs]


def _dense_to_numpy(dense_attribute, shape: tuple[int, ...], element_type: ElementType) -> np.ndarray:
    dense = ir.DenseElementsAttr(dense_attribute)
    values = np.array(dense)
    if values.shape != shape:
        values = (
            np.broadcast_to(values.reshape(-1)[:1].reshape(()), shape) if values.size == 1 else values.reshape(shape)
        )
    return values.astype(element_type.dtype)


def _dense_from_text(text: str, shape: tuple[int, ...], element_type: ElementType) -> np.ndarray:
    """Fallback for constants the bindings cannot expose (complex numbers and bfloat16)."""
    body = text[text.index("dense<") + len("dense<") :]
    if body.startswith('"0x'):
        raw = bytes.fromhex(body[3 : body.index('"', 1)])
        values = np.frombuffer(raw, element_type.dtype)
    else:
        component = element_type.real.dtype
        numbers = [_parse_number(number, component) for number in _NUMBER.findall(body[: body.index(">")])]
        values = np.array(numbers, component)
        if element_type.is_complex:
            values = values[0::2] + 1j * values[1::2]
    if values.size == 1:
        return np.broadcast_to(values.reshape(()), shape).astype(element_type.dtype)
    return values.reshape(shape).astype(element_type.dtype)


def _parse_number(text: str, dtype: np.dtype) -> float:
    if text.startswith("0x"):  # non-finite values are printed as raw bits
        return float(np.array([int(text, 16)], f"uint{8 * dtype.itemsize}").view(dtype)[0])
    return float(text)


def constant_value(operation) -> np.ndarray:
    """The value of a ``stablehlo.constant`` operation as a NumPy array."""
    shape, element_type = tensor_type(operation.results[0])
    try:
        dense_attribute = operation.attributes["value"]
        return _dense_to_numpy(dense_attribute, shape, element_type)
    except (TypeError, ValueError):
        return _dense_from_text(operation.operation.get_asm(large_elements_limit=None), shape, element_type)


def is_constant(value) -> bool:
    """Whether an array is a constant or consists of copies of one, so that nobody needs to store it."""
    name = origin(value)
    return name == "stablehlo.constant" or (
        name == "stablehlo.broadcast_in_dim" and is_constant(value.owner.operands[0])
    )


def scalar_constant(value):
    """The value of a constant whose elements are all equal, or None if it is not known."""
    if not is_constant(value):
        return None
    while origin(value) == "stablehlo.broadcast_in_dim":
        (value,) = value.owner.operands
    array = np.asarray(constant_value(value.owner))
    return array.reshape(-1)[0].item() if array.size and (array == array.reshape(-1)[0]).all() else None
