"""Calls of functions that have been registered with XLA, for example solvers, and callbacks to Python.

Custom calls describe the layouts of their arrays.  Solvers expect matrices in
column-major order.  Arrays with such a layout are ordinary strided buffers
here, so results are used without converting them.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from jaxlib.mlir import ir

from ...constants import constant
from ...element_types import ElementType, from_dtype, from_mlir_name
from ...native_functions import HANDLER_PREFIX, address
from ...program import ArrayType, PythonCall
from .. import mlir_reader as reader
from ..analysis import FOREIGN_CALL, PYTHON_CALLBACKS
from ..ir_builder import Index
from ..llvm_module import ModuleBuilder, Value, constant_text
from ..parallel import EXECUTION
from ..registry import lowers_custom_call
from ..tensors import BufferTensor, element_count

FOREIGN_CALL_TIME = constant(
    "foreign_calls.foreign_call_time", 1000.0, (10, 10_000_000), "ns for a function that nothing is known about"
)

# Constants of runtime/third_party/xla/ffi/api/c_api.h
DATA_TYPES = {
    "i1": 1, "i8": 2, "i16": 3, "i32": 4, "i64": 5, "ui8": 6, "ui16": 7, "ui32": 8, "ui64": 9,
    "f16": 10, "f32": 11, "f64": 12, "complex<f32>": 15, "bf16": 16, "complex<f64>": 18,
}  # fmt: skip
TOKEN_TYPE = 17
ARRAY_ATTRIBUTE, DICTIONARY_ATTRIBUTE, SCALAR_ATTRIBUTE, STRING_ATTRIBUTE = range(1, 5)
DICTIONARY_BYTES = struct.calcsize("NPqPPP")  # size of XLA_FFI_Attrs


class CustomCall:
    """The arrays of a custom call, which may consist of a batch of smaller problems."""

    def __init__(self, lowering, entry):
        self.lowering, self.builder = lowering, lowering.builder
        self.entry, self.operation = entry, entry.operation
        self.operand_layouts = self._layouts("operand_layouts", self.operation.operands)
        self.result_layouts = self._layouts("result_layouts", self.operation.results)
        self.batch_shape = reader.batch_shape(self.operation)
        self.batch_indices: list[Index] = []  # of the problem that the current code solves

    def _layouts(self, name: str, values) -> list[list[int]]:
        """The dimensions of all arrays, beginning with the one whose elements are closest to each other."""
        layouts = reader.layout_list(self.operation, name)
        return layouts or [list(reversed(range(reader.rank_of(value)))) for value in values]

    def has_neighboring_problems(self) -> bool:
        """Whether the problems of the batch follow each other in the memory of all arrays."""
        batch_dimensions = list(reversed(range(len(self.batch_shape))))
        layouts = [layout for layout in self.operand_layouts + self.result_layouts if layout]
        return all(layout[len(layout) - len(batch_dimensions) :] == batch_dimensions for layout in layouts)

    # -- arrays ----------------------------------------------------------------------

    def _with_layout(self, shape: Sequence[int], element_type: ElementType, minor_to_major) -> BufferTensor:
        strides, stride = [0] * len(shape), 1
        for dimension in minor_to_major:
            strides[dimension] = stride
            stride *= shape[dimension]
        storage = self.lowering.allocate_storage(element_count(shape) * element_type.byte_size)
        return BufferTensor(storage, shape, element_type, 0, strides)

    def copy_of_operand(self, position: int, layout: Sequence[int]) -> BufferTensor:
        (tensor,) = self.lowering.fusable(self.operation.operands[position])
        result = self._with_layout(tensor.shape, tensor.element_type, layout)
        self.lowering.evaluate([(tensor, result)])
        return result

    def operand(self, position: int) -> BufferTensor:
        """An operand in the requested layout, for reading only."""
        tensor = self.lowering.tensor(self.operation.operands[position])
        layout = self.operand_layouts[position]
        if isinstance(tensor, BufferTensor) and _is_packed_with_layout(tensor, layout):
            return tensor
        return self.copy_of_operand(position, layout)

    def result(self, position: int, copied_from: int | None = None) -> BufferTensor:
        """Memory for a result, optionally initialized with an operand."""
        layout = self.result_layouts[position]
        if copied_from is not None:
            return self.copy_of_operand(copied_from, layout)
        shape, element_type = reader.tensor_type(self.operation.results[position])
        return self._with_layout(shape, element_type, layout)

    def pointer(self, tensor: BufferTensor) -> Value:
        """Address of the matrix, vector or scalar that belongs to the current problem."""
        indices = self.batch_indices + [0] * (tensor.rank - len(self.batch_indices))
        return tensor.pointer_to(self.builder, tensor.position(self.builder, indices))

    def for_each_problem(self, solve: Callable[[], None], batch_shape: Sequence[int], total_time: float) -> None:
        """Let the threads call ``solve`` for each problem of a batch, which are perhaps parts of the original ones."""

        def visit(indices: list) -> None:
            self.batch_indices = indices
            solve()

        time_per_problem = total_time / max(1, element_count(batch_shape))
        self.lowering.parallel.loop_nest(batch_shape, visit, time_per_problem, unroll=False)


def _is_packed_with_layout(tensor: BufferTensor, minor_to_major: Sequence[int]) -> bool:
    stride = 1
    for dimension in minor_to_major:
        if tensor.shape[dimension] != 1 and tensor.strides[dimension] != stride:
            return False
        stride *= tensor.shape[dimension]
    return True


def _arrays_of(call: CustomCall) -> tuple[list[BufferTensor | None], list[BufferTensor | None]]:
    """The operands and results, which are None if they are tokens."""
    operands, results = call.operation.operands, call.operation.results
    return (
        [None if reader.is_token(value) else call.operand(index) for index, value in enumerate(operands)],
        [None if reader.is_token(value) else call.result(index) for index, value in enumerate(results)],
    )


def _addresses(call: CustomCall, tensors: Iterable[BufferTensor | None], first_problem: Index = 0) -> list[Value]:
    """Where the parts of all arrays begin that belong to a problem."""

    def address_in(tensor: BufferTensor | None) -> Value:
        if tensor is None:
            return Value("ptr", "null")
        elements_per_problem = element_count(tensor.shape[len(call.batch_shape) :])
        start = tensor.position(call.builder, [0] * tensor.rank)
        distance = call.builder.index_multiply(first_problem, elements_per_problem)
        return tensor.pointer_to(call.builder, call.builder.index_add(start, distance))

    return [address_in(tensor) for tensor in tensors]


@lowers_custom_call(*PYTHON_CALLBACKS)
def lower_python_callback(lowering, entry) -> None:
    call = CustomCall(lowering, entry)
    arguments, results = _arrays_of(call)

    def types(tensors) -> tuple[ArrayType | None, ...]:
        return tuple(
            None if tensor is None else ArrayType(shape=tensor.shape, element_type=tensor.element_type.mlir_name)
            for tensor in tensors
        )

    number = len(lowering.module.python_calls)
    function = reader.dictionary_attribute(call.operation, "mhlo.backend_config")["index"]
    lowering.module.python_calls.append(
        PythonCall(function=function, arguments=types(arguments), results=types(results))
    )
    addresses = _addresses(call, arguments + results)
    lowering.parallel.call_runtime("jax_llvm_call_python", [EXECUTION, Value("i64", str(number)), addresses])
    lowering.parallel.leave_after_failure()
    lowering.bind_results(entry, results)


def lower_foreign_call(lowering, entry, time: float | None = None) -> None:
    """Let the threads call the function for different parts of a batch."""
    call = CustomCall(lowering, entry)
    if not call.has_neighboring_problems():
        call.batch_shape = ()  # all of them are solved by a single call
    operands, results = call.operation.operands, call.operation.results
    arguments, outputs = _arrays_of(call)
    for operand, result in reader.operands_in_results(call.operation).items():
        arguments[operand] = outputs[result] = call.result(result, copied_from=operand)
    symbol = HANDLER_PREFIX + reader.string_attribute(call.operation, "call_target_name")
    address(symbol)  # complains if there is no such function
    lowering.module.import_function(symbol)
    description = _describe_call(lowering.module, symbol, call, [*operands, *results], len(operands))

    def solve(starts: list[Index], sizes: list[Index]) -> None:
        addresses, problem_count = _addresses(call, arguments + outputs, *starts), call.builder.index_as_value(*sizes)
        lowering.parallel.call_runtime("jax_llvm_call_handler", [EXECUTION, description, addresses, problem_count])
        if FOREIGN_CALL in lowering.functions.effects(entry):
            lowering.parallel.leave_after_failure()

    lowering.parallel.for_ranges(
        [element_count(call.batch_shape)], solve, FOREIGN_CALL_TIME.value if time is None else time
    )
    lowering.bind_results(entry, outputs)


# -- constants that describe a call ----------------------------------------------------


def _describe_call(module: ModuleBuilder, symbol: str, call: CustomCall, values: list, argument_count: int) -> Value:
    """``ForeignCall`` in ``runtime/foreign_calls.cc``"""
    batch_rank = len(call.batch_shape)
    types: list[int] = []
    byte_sizes: list[int] = []
    ranks: list[int] = []
    dimensions: list[int] = []
    for value in values:
        if reader.is_token(value):
            types.append(TOKEN_TYPE)
            byte_sizes.append(0)
            ranks.append(0)
        else:
            shape, element_type = reader.tensor_type(value)
            shape = (1,) * batch_rank + shape[batch_rank:]
            types.append(DATA_TYPES[element_type.mlir_name])
            byte_sizes.append(element_count(shape) * element_type.byte_size)
            ranks.append(len(shape))
            dimensions += shape
    module.declare(symbol, "ptr", ["ptr"])
    return _structure(
        module,
        [
            Value("ptr", f"@{symbol}"),
            Value("i64", str(argument_count)),
            Value("i64", str(len(values) - argument_count)),
            Value("i64", str(batch_rank)),
            _table(module, "i32", types),
            *(_table(module, "i64", numbers) for numbers in (byte_sizes, ranks, dimensions)),
            _dictionary(module, reader.entries(reader.attribute(call.operation, "mhlo.backend_config"))),
        ],
    )


def _table(module: ModuleBuilder, llvm_type: str, entries: Iterable) -> Value:
    texts = [f"{llvm_type} {entry}" for entry in entries]
    return module.constant_reference(f"[{len(texts)} x {llvm_type}]", f"[{', '.join(texts)}]")


def _structure(module: ModuleBuilder, fields: Sequence[Value]) -> Value:
    types = ", ".join(field.type for field in fields)
    return module.constant_reference(f"{{ {types} }}", f"{{ {', '.join(map(str, fields))} }}")


def _byte_span(module: ModuleBuilder, text: str) -> Value:
    content = np.frombuffer(text.encode(), np.uint8)
    return _structure(module, [module.constant_data(content), Value("i64", str(len(content)))])


def _dictionary(module: ModuleBuilder, entries: dict[str, ir.Attribute]) -> Value:
    """``XLA_FFI_Attrs``, whose entries have to be sorted."""
    names = sorted(entries)
    kinds, values = zip(*(_encode_attribute(module, entries[name]) for name in names)) if names else ((), ())
    return _structure(
        module,
        [
            Value("i64", str(DICTIONARY_BYTES)),
            Value("ptr", "null"),
            Value("i64", str(len(names))),
            _table(module, "i32", kinds),
            _table(module, "ptr", [_byte_span(module, name).name for name in names]),
            _table(module, "ptr", [value.name for value in values]),
        ],
    )


def _encode_attribute(module: ModuleBuilder, attribute: ir.Attribute) -> tuple[int, Value]:
    """The kind of the attribute, and its value in the form that XLA's interface prescribes."""
    if isinstance(attribute, ir.StringAttr):
        return STRING_ATTRIBUTE, _byte_span(module, attribute.value)
    if isinstance(attribute, ir.DictAttr):
        return DICTIONARY_ATTRIBUTE, _dictionary(module, reader.entries(attribute))
    if isinstance(attribute, ir.BoolAttr | ir.IntegerAttr | ir.FloatAttr):
        element_type = from_mlir_name(str(attribute.type))
        number = constant_text(attribute.value, element_type)
        number = str(int(attribute.value)) if element_type.is_bool else number
        value = module.constant_reference(element_type.memory, number)
        return SCALAR_ATTRIBUTE, _structure(module, [_data_type(element_type), value])
    elements: Any = attribute  # one of several classes for arrays
    array = np.asarray(list(elements), reader.array_dtype(attribute))
    fields = [
        _data_type(from_dtype(array.dtype)),
        Value("i64", str(array.size)),
        module.constant_data(array),
    ]
    return ARRAY_ATTRIBUTE, _structure(module, fields)


def _data_type(element_type: ElementType) -> Value:
    return Value("i32", str(DATA_TYPES[element_type.mlir_name]))
