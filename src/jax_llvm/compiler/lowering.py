"""Lowers a StableHLO module to LLVM IR.

The whole program becomes one LLVM function in which every loop is a native
loop; only large functions with several callers are compiled separately, all
other calls are inlined.  Elementwise operations are deferred (see
``tensors.LazyTensor``) and evaluated together in fused loops when their result
has to exist in memory.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from ..constants import constant, size_constant, use_values
from ..element_types import ElementType
from ..program import MemoryLayout, PythonCall
from ..settings import Settings
from . import mlir_reader as reader
from .analysis import FOREIGN_CALL, BlockUses, Functions, OperationUses
from .batch_splitting import BatchSplitter
from .dimensions import FunctionAnalyses
from .function_splitting import define_in_parts
from .garbage_collection import paused_garbage_collection
from .ir_builder import FunctionBuilder, Index, Value
from .legalization import (
    align_results_with_xla,
    exchange_transposed_factors,
    expand_rare_operations,
    inline_small_functions,
    merge_equal_operations,
    remove_neutral_operations,
    separate_constant_indices,
)
from .llvm_module import FunctionDefinition, ModuleBuilder
from .loop_invariants import move_invariant_operations
from .machine_code import ENTRY_SYMBOL
from .memory_planner import MemoryPlanner
from .parallel import EXECUTION, ThreadCosts, UnsafeParallelLoop, WorkSharing, evaluation_time
from .region_copies import SplitRegion
from .registry import OPERATION_LOWERINGS, SPLIT_REGION
from .shared_results import SharedResults, should_be_stored
from .tensors import (
    MEMORY_TIME_PER_BYTE,
    STACK_ARRAY_LIMIT,
    BufferTensor,
    ComplexValue,
    Destination,
    Element,
    Indices,
    LazyTensor,
    LinearIndex,
    PiecewiseTensor,
    RearrangedTensor,
    ScalarTensor,
    Storage,
    Tensor,
    UniformTensor,
    aligned_graph,
    attach_buffers,
    computation_graph,
    element_count,
    load_element,
    replaceable_storages,
    reshape_view,
    resolved,
    store_element,
    transpose_view,
)
from .transposition import (
    copy_in_blocks,
    in_order_of_destination,
    is_rearranged,
    loop_over_strips,
    should_be_copied,
)

TERMINATORS = {"func.return", "sdy.return", "stablehlo.return"}
TOTAL_STACK_LIMIT = size_constant(
    "lowering.total_stack_limit",
    256 << 10,
    (1 << 10, 256 << 10),
    "for all arrays of a function on the stack, whose size is limited",
    maximum=256 << 10,
)
MAXIMUM_EXPRESSION_DEPTH = constant(
    "lowering.maximum_expression_depth",
    128,
    (4, 128),
    "operations that depend on each other and are computed in the same loop",
    maximum=128,
)
LARGEST_INDEX = 2**63 - 1
SMALLEST_LARGE_RESULT = size_constant(
    "lowering.smallest_large_result", 4 << 20, (64 << 10, 4 << 30), "from which on results should consist of huge pages"
)
PREFER_HUGE_PAGES = "jax_llvm_prefer_huge_pages"
TILES_PER_CACHE = constant("lowering.tiles_per_cache", 4, (1, 64), "tiles that fit into the cache of a processor core")
# Programs that take at least this many nanoseconds with a single thread are executed in the background.
LONG_TIME = constant(
    "lowering.long_time",
    50_000.0,
    (1000, 10_000_000),
    "ns from which on programs are executed in the background",
    also_affects="whether Python waits for programs",
)
# Loops are divided at the seams of tensors that are composed of several parts, but not into more parts than this.
MAXIMUM_LOOP_PARTS = constant(
    "lowering.maximum_loop_parts", 9, (1, 81), "parts of a loop whose tensors consist of several pieces"
)


@dataclass(frozen=True)
class LoweredProgram:
    """LLVM IR and everything that is needed to link and call it."""

    llvm_texts: tuple[str, ...]  # one or several modules
    is_long: bool  # whether it should be executed in the background, see ``shell``
    layout: MemoryLayout
    imported_symbols: tuple[str, ...]
    constants: dict[str, np.ndarray]  # large arrays, by the name of their symbol
    python_calls: tuple[PythonCall, ...]
    loops: tuple[str, ...]  # how each of the loops is executed


@dataclass
class CompiledFunction:
    """An LLVM function that receives the addresses of its inputs, outputs and temporaries.

    There is no address for an output that replaces one of the inputs.
    """

    symbol: str
    input_types: list[tuple[tuple[int, ...], ElementType]]
    output_types: list[tuple[tuple[int, ...], ElementType]]
    replaced_inputs: dict[int, int]  # number of an output -> number of the input that it replaces
    blocks_in_outputs: dict[int, int]  # number of a block -> number of the output whose memory it uses
    block_offsets: list[int]  # of the other blocks
    arena_size: int

    def block_pointers(self, builder: FunctionBuilder, arena: Value, outputs: Sequence[Value]) -> list[Value]:
        """Addresses of the temporaries, which the caller has to provide."""
        return [
            outputs[self.blocks_in_outputs[block]]
            if block in self.blocks_in_outputs
            else builder.element_pointer(arena, "i8", offset)
            for block, offset in enumerate(self.block_offsets)
        ]


class FunctionScope:
    """Compile-time state of one (inlined) function invocation."""

    def __init__(self, uses: BlockUses):
        self.environment: dict = {}  # value -> tensor
        self.remaining: dict = {}  # value -> number of consumers not lowered yet
        self.destinations: dict[Any, Destination] = {}  # value -> where it should be stored
        self.uses = uses  # use counts of the block being lowered
        self.owned: set = uses.defined  # values that end their life in this block


def _repetition_time(tensor: LazyTensor) -> float:
    """Time in nanoseconds for computing an element once more, while shared operands are in memory."""
    time = tensor.time_per_element
    for operand in computation_graph(tensor.operands, lambda operand: not operand.is_shared):
        is_stored = isinstance(operand, LazyTensor) and operand.is_shared
        time += MEMORY_TIME_PER_BYTE.value * operand.element_type.byte_size if is_stored else operand.time_per_element
    return time


def _unless_in_use(buffer: BufferTensor, replaceable: Collection[Storage]) -> BufferTensor | None:
    return buffer if buffer.storage.is_unused or buffer.storage in replaceable else None


@paused_garbage_collection()
@reader.remembered_types()
def lower_program(module, settings: Settings, device_count: int = 1) -> LoweredProgram:
    """Lower a program that several devices may execute at the same time; this modifies the module."""
    with use_values(settings.constants):
        return _lower(module, settings, device_count)


def _lower(module, settings: Settings, device_count: int) -> LoweredProgram:
    remove_neutral_operations(module)
    inline_small_functions(module)
    expand_rare_operations(module)
    align_results_with_xla(module)
    exchange_transposed_factors(module)
    separate_constant_indices(module)
    move_invariant_operations(module)
    merge_equal_operations(module)
    sequential_loops: list = []
    while True:
        lowering = ProgramLowering(module, settings, device_count, sequential_loops)
        try:
            return lowering.lower_program()
        except UnsafeParallelLoop as error:
            sequential_loops.append(error.loop)
        finally:
            vars(lowering).clear()  # its parts refer to it, so they would live until Python searches for cycles


class ProgramLowering:
    """State while lowering one program; operation lowerings call back into it."""

    def __init__(self, mlir_module, settings: Settings, device_count: int, sequential_loops: Collection = ()):
        """The iterations of ``sequential_loops`` are not executed at the same time."""
        self.mlir_module = mlir_module
        self.functions = Functions(mlir_module)
        self.meshes = reader.meshes(mlir_module)
        self.sequential_loops = sequential_loops
        self.loops: dict[str, None] = {}  # descriptions in the order of their first appearance
        self.module = ModuleBuilder()
        self.device_count = device_count
        self.thread_count = settings.num_threads
        costs = ThreadCosts(1000 * settings.thread_start_time, settings.num_threads)
        self.parallel = WorkSharing(self, max(1, settings.num_threads // device_count), costs)
        self.tile_bytes = settings.tile_size  # for intermediate results
        self.cache_bytes = (
            TILES_PER_CACHE.value * settings.tile_size
        )  # for everything that a thread works on at the same time
        # Fused multiply-add is always allowed, as in XLA.
        self._float_flags = "fast" if settings.fast_math else "contract"
        self._begin_function("main")
        self._compiled_functions: dict[tuple[str, int], CompiledFunction] = {}  # by name and number of threads
        self.analyses = FunctionAnalyses(self.functions.uses, costs)
        self.batch_splitter = BatchSplitter(self)
        self._shared_results: dict[tuple[BlockUses, int], SharedResults] = {}  # by block and number of threads

    def _begin_function(self, name: str) -> None:
        self.builder = FunctionBuilder(self.module, self._float_flags)
        self.builder.declare_aliases(EXECUTION)
        self.memory = MemoryPlanner()
        self.scope = FunctionScope(self.functions.uses(name))
        self.region_depth = 0  # number of loops and branches around the current position

    # -- program level ------------------------------------------------------------

    def lower_program(self) -> LoweredProgram:
        is_long = self.analyses.estimates.total_time(self.functions.uses("main").operations) >= LONG_TIME.value
        kernel = self._compile_function("main")
        self._define_entry(kernel, is_long)
        layout = MemoryLayout(
            temporary_bytes=kernel.arena_size,
            device_count=self.device_count,
            shared_bytes=self.parallel.team.shared_bytes,
        )
        return LoweredProgram(
            self.module.texts(self.thread_count),
            is_long,
            layout,
            tuple(self.module.imported_symbols),
            self.module.large_constants,
            tuple(self.module.python_calls),
            tuple(self.loops),
        )

    def _compile_function(self, name: str) -> CompiledFunction:
        """Generate an LLVM function."""
        caller = self.builder, self.memory, self.scope, self.region_depth
        self._begin_function(name)
        if name == "main" and self.device_count > 1:
            self.parallel.join_devices(self.device_count)
        block = self.functions.uses(name)
        inputs, input_types = self._function_inputs(name, block)
        outputs, output_types, replaced_inputs = self._function_outputs(name, block, inputs)
        for value, buffer in zip(block.returned_values, outputs):
            if buffer is not None:
                self.scope.destinations[value] = partial(_unless_in_use, buffer)
        self.lower_block(block, inputs, lambda results: self._store_outputs(results, outputs))
        self.builder.emit_void("ret void")
        symbol = f"function{len(self._compiled_functions)}_" + re.sub(r"\W", "_", name)
        memory = self.memory.blocks_in_outputs, *self.memory.arena_offsets()
        function = CompiledFunction(symbol, input_types, output_types, replaced_inputs, *memory)
        replaced = replaced_inputs.values()
        parameters = [str(EXECUTION)]
        for index in range(len(input_types)):
            parameters.append(f"ptr noalias {'' if index in replaced else 'readonly '}%input{index}")
        parameters += [f"ptr noalias %output{index}" for index in range(len(output_types))]
        parameters += [f"ptr noalias %block{index}" for index in range(len(function.block_offsets))]
        define_in_parts(self.builder, FunctionDefinition(symbol, parameters, self.builder.end_function()))
        self._compiled_functions[name, self.parallel.thread_count] = function
        self.builder, self.memory, self.scope, self.region_depth = caller
        return function

    def _function_inputs(self, name: str, block: BlockUses) -> tuple[list[Tensor | None], list]:
        """The arguments of a function, which are None for tokens, and the types of the others."""
        replaced = self._aliased_results(name)
        tensors: list[Tensor | None] = []
        types: list = []
        for position, value in enumerate(block.arguments):
            if reader.is_token(value):
                tensors.append(None)
                continue
            shape, element_type = reader.tensor_type(value)
            pointer = Value("ptr", f"%input{len(types)}")
            types.append((shape, element_type))
            if shape == ():
                tensors.append(ScalarTensor(element_type, load_element(self.builder, element_type, pointer)))
            else:
                storage = Storage(pointer, element_count(shape) * element_type.byte_size)
                tensors.append(BufferTensor(storage, shape, element_type, writable=position in replaced))
        return tensors, types

    def _function_outputs(self, name: str, block: BlockUses, inputs: Sequence) -> tuple[list, list, dict[int, int]]:
        """Memory for the results of a function, which are None for tokens, the types of the others, and those
        that replace an input."""
        sources = {result: argument for argument, result in self._aliased_results(name).items()}
        buffers: list[BufferTensor | None] = []
        types: list = []
        replaced_inputs = {}
        for position, value in enumerate(block.returned_values):
            if reader.is_token(value):
                buffers.append(None)
                continue
            shape, element_type = reader.tensor_type(value)
            storage = Storage(Value("ptr", f"%output{len(types)}"), element_count(shape) * element_type.byte_size)
            source = sources.get(position)
            if source is not None:
                number = sum(tensor is not None for tensor in inputs[:source])
                replaced_inputs[len(types)] = number
                is_array = isinstance(inputs[source], BufferTensor)
                storage = inputs[source].storage if is_array else Storage(Value("ptr", f"%input{number}"), 0)
            types.append((shape, element_type))
            buffers.append(BufferTensor(storage, shape, element_type))
        return buffers, types, replaced_inputs

    def _aliased_results(self, name: str) -> dict[int, int]:
        """Numbers of the arguments whose memory belongs to a result as well -> number of this result."""
        return reader.aliased_results(self.functions.operations[name]) if name == "main" else {}

    def _store_outputs(self, results: Sequence[Tensor | None], outputs: Sequence[BufferTensor | None]) -> None:
        pairs = [
            (tensor, output) for tensor, output in zip(results, outputs) if tensor is not None and output is not None
        ]
        arrays = []
        for number, (tensor, output) in enumerate(pairs):
            if tensor.rank == 0:
                element = tensor.element(self.builder, [])
                store_element(self.builder, tensor.element_type, element, output.storage.pointer)
                continue
            array = resolved(tensor)
            if not (isinstance(array, BufferTensor) and self.memory.become_output(array, output.storage, number)):
                arrays.append((array, output))
        self.assign(arrays)

    def _define_entry(self, kernel: CompiledFunction, is_long: bool) -> None:
        """The exported function, see ``EntryPoint`` in ``runtime/program.h``; it unpacks tables of addresses."""
        builder = FunctionBuilder(self.module)
        tables = [Value("ptr", "%inputs"), Value("ptr", "%outputs")]
        memory, output_count = Value("ptr", "%temporary_memory"), len(kernel.output_types)

        def address(table: Value, index: int) -> Value:
            return builder.load("ptr", builder.element_pointer(table, "ptr", index), 8)

        if is_long:  # there is another result, which is always false, see ``shell``
            builder.store(Value("i8", "0"), address(tables[1], output_count), 1)
        inputs, outputs = (
            [address(table, index) for index in range(count)]
            for table, count in zip(tables, (len(kernel.input_types), output_count))
        )
        for index, (shape, element_type) in enumerate(kernel.output_types):
            byte_size = element_count(shape) * element_type.byte_size
            if byte_size >= SMALLEST_LARGE_RESULT.value and index not in kernel.replaced_inputs:
                self.module.import_function(PREFER_HUGE_PAGES)
                builder.call("void", PREFER_HUGE_PAGES, [outputs[index], Value("i64", str(byte_size))], "nounwind")
        blocks = kernel.block_pointers(builder, memory, outputs)
        builder.call("void", kernel.symbol, [EXECUTION, *inputs, *outputs, *blocks])
        builder.emit_void("ret void")
        builder.finish(ENTRY_SYMBOL, [str(value) for value in (EXECUTION, *tables, memory)], linkage="")

    def report_loop(self, entry: OperationUses, execution: str) -> None:
        self.loops[f"{reader.source_location(entry.operation)}: {execution}"] = None

    # -- blocks, regions and calls --------------------------------------------------

    def lower_block(
        self, uses: BlockUses, arguments: Sequence[Tensor | None], on_terminator: Callable, adopted: Sequence = ()
    ) -> None:
        """Lower all operations of a block; ``on_terminator`` receives the returned tensors.

        ``adopted`` lists values of the enclosing block that are not needed
        after this block, which may therefore reuse their memory.
        """
        scope = self.scope
        enclosing = scope.uses, scope.owned
        scope.uses, scope.owned = uses, uses.defined.union(adopted)
        for value, tensor in zip(uses.arguments, arguments):
            self.bind(value, tensor)
        self._lower_operations(uses, on_terminator)
        scope.uses, scope.owned = enclosing

    def _lower_operations(self, uses: BlockUses, on_terminator: Callable) -> None:
        for step in self.batch_splitter.steps(uses):
            if isinstance(step, SplitRegion):
                entries = step.entries
                OPERATION_LOWERINGS[SPLIT_REGION](self, step)
            else:
                entries = [step]
                self._lower_operation(step, on_terminator)
            for entry in entries:
                for value in entry.used_values:
                    self.consume(value)

    def _lower_operation(self, entry: OperationUses, on_terminator: Callable) -> None:
        name = entry.name
        try:
            if name in TERMINATORS:
                on_terminator([self.tensor(value) for value in entry.operands])
            elif self._is_needed(entry):
                self._materialize_captures(entry)
                lower = OPERATION_LOWERINGS.get(name)
                if lower is None:
                    raise NotImplementedError(f"operation {name} is not supported")
                lower(self, entry)
        except Exception as error:
            if not getattr(error, "__notes__", None):
                error.add_note(f"while lowering: {str(entry.operation)[:400]}")
            raise

    def lower_region(
        self,
        entry: OperationUses,
        region: int,
        arguments: Sequence[Tensor | None],
        on_terminator: Callable,
        adopted: Sequence = (),
    ) -> None:
        """Lower a region that is executed conditionally or repeatedly."""
        self.region_depth += 1
        self.lower_block(entry.nested_blocks[region], arguments, on_terminator, adopted)
        self.region_depth -= 1

    def scalar_region(self, entry: OperationUses, region: int, arguments: Sequence[Element]) -> list[Element]:
        """Inline a region that maps scalars to scalars (reducers, comparators, ...)."""
        block = entry.nested_blocks[region]
        tensors = [
            ScalarTensor(reader.tensor_type(value)[1], element) for value, element in zip(block.arguments, arguments)
        ]
        results: list[Element] = []
        self.lower_region(entry, region, tensors, lambda values: results.extend(value.value for value in values))
        return results

    def call_function(
        self,
        name: str,
        arguments: Sequence[Tensor | None],
        handed_over: Sequence = (),
        destinations: Sequence[BufferTensor | None] = (),
    ) -> list[Tensor | None]:
        """Inline a function of the module; the caller has to release the returned tensors.

        ``handed_over`` lists the MLIR values of arguments that may not be used
        after the call, so that the callee can fuse or overwrite them.  Results
        are stored in the ``destinations`` if the callee does not defer them.
        """
        caller = self.scope
        callee = FunctionScope(self.functions.uses(name))
        for value, buffer in zip(callee.uses.returned_values, destinations):
            if buffer is not None:
                callee.destinations[value] = partial(_unless_in_use, buffer)
        self.scope = callee
        for value, tensor in zip(callee.uses.arguments, arguments):
            self.bind(value, tensor)
        self.scope = caller
        self.consume_early(handed_over)
        self.scope = callee
        results: list[Tensor | None] = []

        def keep_results(tensors: Sequence[Tensor | None]) -> None:
            for tensor in tensors:
                if tensor is not None:
                    tensor.retain()
                results.append(tensor)

        self._lower_operations(callee.uses, keep_results)
        self.scope = caller
        return results

    def call_compiled_function(self, name: str, operands: Sequence) -> list[Tensor]:
        """Call a separately compiled function; the caller has to release the returned tensors."""
        function = self._compiled_functions.get((name, self.parallel.thread_count)) or self._compile_function(name)
        builder = self.builder
        buffers, pointers = [], [EXECUTION]
        for value in operands:
            tensor = self.tensor(value)
            if tensor.rank == 0:
                pointers.append(self.scalar_slot(tensor.element_type, tensor.element(builder, [])))
            else:
                buffer = self.packed(tensor)
                buffer.retain()
                buffers.append(buffer)
                pointers.append(buffer.pointer_to(builder, buffer.offset))
        results: list = []
        outputs = []
        for shape, element_type in function.output_types:
            if shape == ():
                results.append(self.scalar_slot(element_type))
                outputs.append(results[-1])
            else:
                results.append(self.allocate(shape, element_type))
                results[-1].retain()
                outputs.append(results[-1].storage.pointer)
        arena = self.scratch(function.arena_size)
        blocks = function.block_pointers(builder, arena.pointer, outputs)
        builder.call("void", function.symbol, [*pointers, *outputs, *blocks])
        arena.unpin()
        for buffer in buffers:
            buffer.release()
        for position, (shape, element_type) in enumerate(function.output_types):
            if shape == ():
                results[position] = ScalarTensor(element_type, load_element(builder, element_type, results[position]))
                results[position].retain()
        return results

    def _is_needed(self, entry: OperationUses) -> bool:
        counts = self.scope.uses.consumer_counts
        return any(counts[result] for result in entry.results) or bool(self.functions.effects(entry) - {FOREIGN_CALL})

    # -- values ----------------------------------------------------------------------

    def bind(self, value, tensor: Tensor | None) -> None:
        """Associate an MLIR value with its tensor for as long as it has consumers."""
        scope = self.scope
        count = scope.uses.consumer_counts[value]
        if tensor is None:  # tokens
            if count:
                scope.environment[value], scope.remaining[value] = None, count
            return
        if tensor.rank == 0 and not isinstance(tensor, ScalarTensor):
            if count:
                tensor = ScalarTensor(tensor.element_type, tensor.element(self.builder, []))
        if isinstance(tensor, LazyTensor):
            tensor.is_shared = tensor.is_shared or self._is_shared(value, tensor)
            if tensor.region_depth is None:
                tensor.region_depth = self.region_depth
            if tensor.region_depth == self.region_depth:
                tensor.destination = scope.destinations.get(value, tensor.destination)
        tensor.retain()
        if count == 0:
            tensor.release()
            return
        scope.environment[value], scope.remaining[value] = tensor, count

    def _is_shared(self, value, tensor: LazyTensor) -> bool:
        """Whether operations of the current block need the elements so often that they should be stored."""
        block = self.scope.uses
        key = block, self.parallel.thread_count
        if key not in self._shared_results:
            steps = self.batch_splitter.steps(block)[:-1]
            self._shared_results[key] = self.analyses.estimates.sharing.find(steps, block.returned_values)
        shared = self._shared_results[key]
        if value in shared.deferred:
            return value in shared.stored
        # Even arguments of functions can be deferred.
        count, element_bytes = shared.counts.get(value, 0), tensor.element_type.byte_size
        return count > 1 and should_be_stored(count, _repetition_time(tensor), tensor.size, element_bytes)

    def bind_results(self, entry: OperationUses, tensors: Sequence[Tensor | None]) -> None:
        for value, tensor in zip(entry.results, tensors):
            self.bind(value, tensor)

    def consume(self, value) -> None:
        scope = self.scope
        if value not in scope.owned or value not in scope.remaining:
            return
        scope.remaining[value] -= 1
        if scope.remaining[value] == 0:
            del scope.remaining[value]
            tensor = scope.environment.pop(value)
            if tensor is not None:
                tensor.release()

    def consume_early(self, values: Sequence) -> None:
        """Release values whose last consumer is the operation being lowered."""
        for value in dict.fromkeys(values):
            if self.is_last_use(value):
                self.consume(value)

    def is_last_use(self, value) -> bool:
        return value in self.scope.owned and self.scope.remaining.get(value) == 1

    def is_exclusive(self, value, use_count: int) -> bool:
        """Whether a value is in memory that nobody will read after the next operations, so they can overwrite it.

        ``use_count`` is the number of these operations that use the value.
        """
        if value not in self.scope.owned or self.scope.remaining.get(value) != use_count:
            return False
        holder = self.scope.environment[value]
        tensor = resolved(holder)
        return (
            isinstance(tensor, BufferTensor)
            and tensor.writable
            and tensor.covers_storage()
            and holder.reference_count == tensor.reference_count == tensor.storage.reference_count == 1
        )

    def tensor(self, value) -> Tensor:
        return resolved(self.scope.environment[value])

    def scalar(self, value) -> Element:
        return self.tensor(value).element(self.builder, [])

    def index_value(self, value) -> Index:
        """An integer scalar as a 64-bit index; constants become Python integers."""
        return self.to_index(self.scalar(value), reader.tensor_type(value)[1])

    def to_index(self, element: Value, element_type: ElementType) -> Index:
        """Indices have a sign.  Greater numbers become the largest index, which is outside of any array as well."""
        if element.name.lstrip("-").isdigit():
            number = int(element.name)
            return number if element_type.is_signed else min(number % 2**element_type.bit_width, LARGEST_INDEX)
        if element.type != "i64":
            index = self.builder.cast("sext" if element_type.is_signed else "zext", element, "i64")
        elif element_type.is_signed:
            return element
        else:
            limit = Value("i64", str(LARGEST_INDEX))
            index = self.builder.call("i64", "llvm.umin.i64", [element, limit], "nounwind memory(none)")
        if limits := self.builder.range_of(element):
            self.builder.declare_range(index, *limits)
        return index

    # -- access policies -------------------------------------------------------------

    def expression(self, value) -> Tensor:
        """An operand of an elementwise operation; stays deferred unless nesting gets too deep."""
        tensor = self.tensor(value)
        if isinstance(tensor, BufferTensor) and not tensor.is_contiguous:
            return RearrangedTensor(tensor, range(tensor.rank))  # may be copied before it is used
        return self.materialize(tensor) if tensor.depth > MAXIMUM_EXPRESSION_DEPTH.value else tensor

    def fusable(self, *values, with_seams: bool = False) -> list[Tensor]:
        """Operands whose elements are read at most once, all at the same index.

        They stay deferred, except for parts that should be stored because
        others need them, too.  Tensors with seams should be evaluated with
        ``evaluate``, so they are only returned on request.
        """
        for value in values:
            tensor = self.tensor(value)
            if isinstance(tensor, LazyTensor) and not tensor.is_cheap:
                if tensor.is_shared or tensor.depth > MAXIMUM_EXPRESSION_DEPTH.value:
                    self.materialize(tensor)
        groups: dict[tuple[int, ...], list[Tensor]] = {}
        for value in values:
            groups.setdefault(self.tensor(value).shape, []).append(self.tensor(value))
        for roots in groups.values():
            subexpressions = self._shared_results_of(roots)
            if subexpressions:
                self._materialize_all(subexpressions)
        tensors = [self.tensor(value) for value in values]
        return tensors if with_seams else [self.materialize(t) if t.has_seams else t for t in tensors]

    def random_access(self, value) -> Tensor:
        """An operand whose elements may be read many times."""
        return self.quickly_readable(self.tensor(value))

    def quickly_readable(self, tensor: Tensor) -> Tensor:
        return tensor if tensor.is_cheap and not tensor.has_seams else self.materialize(tensor)

    def contiguous(self, value) -> BufferTensor:
        """An operand as densely packed row-major memory."""
        return self.packed(self.tensor(value))

    def packed(self, tensor: Tensor) -> BufferTensor:
        tensor = self.materialize(tensor)
        return tensor if tensor.is_contiguous else self.copy(tensor)

    def updatable(self, entry: OperationUses, value) -> BufferTensor:
        """Memory that contains an operand of the current operation and may be overwritten.

        It is the operand's own memory if nothing else needs it any more, not
        even another operand; otherwise a copy is made.
        """
        tensor = self.tensor(value)
        is_last_use = entry.uses_once(value) and self.is_last_use(value)
        if is_last_use and isinstance(tensor, LazyTensor) and tensor.region_depth == self.region_depth:
            tensor = self.materialize(tensor)
        if is_last_use and isinstance(tensor, BufferTensor) and tensor.writable and tensor.covers_storage():
            holder = self.scope.environment[value]

            def exclusively_owned() -> bool:
                return holder.reference_count == tensor.reference_count == tensor.storage.reference_count == 1

            if not exclusively_owned():
                self._detach_readers(tensor.storage, keep=value)
            if exclusively_owned():
                return tensor
        return self.copy(tensor)

    def _detach_readers(self, storage: Storage, keep) -> None:
        """Evaluate pending readers of a storage so that it can be overwritten."""
        environment = self.scope.environment
        for value, tensor in list(environment.items()):
            if value is keep or tensor is None or storage not in tensor.storages():
                continue
            if isinstance(tensor, LazyTensor) and tensor.buffer is None:
                self.materialize(tensor)
            elif (
                isinstance(tensor, BufferTensor)
                and 2 * tensor.size * tensor.element_type.byte_size <= storage.byte_size
            ):
                replacement = self.copy(tensor)
                replacement.retain()
                environment[value] = replacement
                tensor.release()

    # -- memory ----------------------------------------------------------------------

    def allocate(self, shape: Sequence[int], element_type: ElementType) -> BufferTensor:
        byte_size = element_count(shape) * element_type.byte_size
        return BufferTensor(self.allocate_storage(byte_size), shape, element_type)

    def allocate_result(self, value, replaceable: Sequence[Storage] = ()) -> BufferTensor:
        """Memory for a value that is computed immediately, perhaps one of the ``replaceable`` storages."""
        shape, element_type = reader.tensor_type(value)
        byte_size = element_count(shape) * element_type.byte_size
        replaceable = [storage for storage in replaceable if storage.byte_size == byte_size]
        destination = self.scope.destinations.get(value)
        buffer = destination and destination(replaceable)
        if buffer is not None:
            return buffer
        return BufferTensor(replaceable[0] if replaceable else self.allocate_storage(byte_size), shape, element_type)

    def allocate_storage(self, byte_size: int) -> Storage:
        if byte_size <= STACK_ARRAY_LIMIT.value and self.builder.stack_bytes + byte_size <= TOTAL_STACK_LIMIT.value:
            return Storage(self.builder.alloca(byte_size), byte_size)
        return self.memory.allocate(byte_size)

    @contextmanager
    def separate_memory(self, prefix: str):
        """Temporaries of the enclosed code live in memory that every thread has for itself."""
        enclosing, self.memory = self.memory, MemoryPlanner(prefix)
        enclosing.suspend_reuse()
        self.region_depth += 1
        yield self.memory
        self.region_depth -= 1
        self.memory = enclosing

    def scratch(self, byte_size: int) -> Storage:
        """Temporary memory for a single operation; release it with ``unpin``."""
        storage = self.allocate_storage(byte_size)
        storage.pin()
        return storage

    def scalar_slot(self, element_type: ElementType, initial: Element | None = None) -> Value:
        """A stack slot for a mutable scalar (promoted to registers by LLVM)."""
        pointer = self.builder.variable(element_type.byte_size)
        if initial is not None:
            store_element(self.builder, element_type, initial, pointer)
        return pointer

    def copy(self, tensor: Tensor) -> BufferTensor:
        result = self.allocate(tensor.shape, tensor.element_type)
        self.evaluate([(tensor, result)])
        return result

    # -- evaluation of deferred computations -------------------------------------

    def materialize(self, tensor: Tensor) -> BufferTensor:
        """Evaluate a tensor into memory, along with subexpressions that others need, too."""
        if isinstance(tensor, BufferTensor):
            return tensor
        if not isinstance(tensor, LazyTensor):
            return self.copy(tensor)
        if tensor.buffer is not None:
            return tensor.buffer
        if tensor.region_depth is not None and tensor.region_depth < self.region_depth:
            return self.copy(tensor)  # computed conditionally, so other users cannot rely on it
        others = [other for other in self._shared_results_of([tensor]) if other is not tensor]
        return self._materialize_all([tensor, *others])[0]

    def _materialize_all(self, tensors: Sequence[LazyTensor]) -> list[BufferTensor]:
        buffers = self._memory_for(tensors)
        self.evaluate(list(zip(tensors, buffers)))
        attach_buffers(tensors, buffers)
        return buffers

    def _memory_for(self, tensors: Sequence[LazyTensor]) -> list[BufferTensor]:
        """Memory for tensors that are evaluated in one loop.

        If possible, they replace operands that are not needed any more:
        this takes less time than writing to memory that is not in the caches.
        """
        replaceable = [s for s in replaceable_storages(tensors) if s.byte_size > STACK_ARRAY_LIMIT.value]
        destinations = [tensor.destination and tensor.destination(replaceable) for tensor in tensors]
        for destination in destinations:
            if destination is not None and destination.storage in replaceable:
                replaceable.remove(destination.storage)
        buffers = []
        for tensor, destination in zip(tensors, destinations):
            if destination is None:
                byte_size = tensor.size * tensor.element_type.byte_size
                storage = next((storage for storage in replaceable if storage.byte_size == byte_size), None)
                if storage is None:
                    storage = self.allocate_storage(byte_size)
                else:
                    replaceable.remove(storage)
                destination = BufferTensor(storage, tensor.shape, tensor.element_type)
            buffers.append(destination)
        return buffers

    def _shared_results_of(self, roots: Sequence[Tensor]) -> list[LazyTensor]:
        """The ``roots`` and results that they depend on, as far as they should be stored because others need them, too.

        Only those evaluated at the same index as the roots qualify, since they can be stored by the same loop.
        """
        return [
            tensor
            for tensor in aligned_graph(roots)
            if isinstance(tensor, LazyTensor)
            and tensor.buffer is None
            and not tensor.is_cheap
            and tensor.shape == roots[0].shape
            and tensor.is_shared
        ]

    def _materialize_captures(self, entry: OperationUses) -> None:
        """Values used inside loops or branches are computed once, before entering them."""
        for value in entry.nested_captures:
            tensor = self.scope.environment.get(value)
            if isinstance(tensor, LazyTensor):
                self.quickly_readable(tensor)

    def evaluate(self, assignments: Sequence[tuple[Tensor, BufferTensor]]) -> None:
        """Compute tensors of equal shape in one loop: all reads, then all writes."""
        self._check_destinations(assignments)
        if len(assignments) == 1:
            assignments = [in_order_of_destination(*assignments[0])]
        looped, rearranged = [], []
        for source, destination in assignments:
            source = resolved(source)
            if (
                isinstance(source, BufferTensor)
                and source.is_contiguous
                and destination.is_contiguous
                and source.size > 0
            ):
                self._copy_memory(source, destination)
            elif isinstance(source, BufferTensor) or (
                isinstance(source, RearrangedTensor) and should_be_copied(source)
            ):
                rearranged.append((source, destination))
            else:
                looped.append((source, destination))
        if looped:
            self._evaluate_in_loop(looped)
        for source, destination in rearranged:  # not earlier, because this may overwrite what the loop reads
            view = source if isinstance(source, BufferTensor) else self._view(source)
            if not copy_in_blocks(self, view, destination):
                self._evaluate_in_loop([(view, destination)])

    def _view(self, tensor: RearrangedTensor) -> BufferTensor:
        """The same array after its operand has been stored."""
        return transpose_view(self.materialize(tensor.operands[0]), tensor.permutation)

    @staticmethod
    def _check_destinations(assignments: Sequence[tuple[Tensor, BufferTensor]]) -> None:
        """Threads that share an array must not replace all of its elements."""
        for _, destination in assignments:
            loop = destination.storage.shared_by
            if (
                loop is not None
                and destination.size * destination.element_type.byte_size == destination.storage.byte_size
            ):
                raise UnsafeParallelLoop(loop)

    def _evaluate_in_loop(self, assignments: Sequence[tuple[Tensor, BufferTensor]]) -> None:
        sources, destinations = zip(*assignments)
        shape = sources[0].shape
        rearranged = [
            tensor
            for tensor in aligned_graph(sources)
            if isinstance(tensor, RearrangedTensor) and should_be_copied(tensor)
        ]
        time = evaluation_time(tensor for assignment in assignments for tensor in assignment)
        boundaries = self._loop_boundaries(sources)

        def compute_and_store(indices: Indices, destinations: Sequence[BufferTensor] = destinations) -> None:
            elements = [source.element(self.builder, indices) for source in sources]
            for element, destination in zip(elements, destinations):
                destination.store(self.builder, element, indices)

        if rearranged or any(map(is_rearranged, destinations)):
            views = [(tensor, self._view(tensor)) for tensor in rearranged]
            loop_over_strips(self, shape, compute_and_store, views, destinations, time, boundaries)
        elif all(tensor.is_linear for tensor in (*sources, *destinations)):
            self.parallel.loop_nest(
                (element_count(shape),), lambda indices: compute_and_store(LinearIndex(indices[0])), time
            )
        else:
            self.parallel.loop_nest(shape, compute_and_store, time, boundaries)

    def _loop_boundaries(self, sources: Sequence[Tensor]) -> dict[int, list[int]]:
        """Where the loops over some dimensions should be divided, because tensors are composed of several parts."""
        shape = sources[0].shape
        if element_count(shape) <= 1 or not any(source.has_seams for source in sources):
            return {}
        # Generating the code once shows which parts are needed.
        indices: list[Index] = [0] * len(shape)
        dimensions = {}
        for dimension, size in enumerate(shape):
            if size > 1:
                indices[dimension] = Value("i64", f"%trial{dimension}")
                self.builder.declare_range(indices[dimension], 0, size - 1)
                dimensions[f"%trial{dimension}"] = dimension
        with self.builder.trial() as seams:
            for source in sources:
                source.element(self.builder, indices)
        # Unless it is disturbing, code outside of the innermost loop may choose between the parts.
        innermost = max(dimensions.values())
        positions: dict[int, set[int]] = {}
        for (name, position), is_disturbing in seams.items():
            if name not in dimensions:  # the index of an enclosing loop
                continue
            dimension = dimensions[name]
            if (dimension == innermost or is_disturbing) and 0 < position < shape[dimension]:
                positions.setdefault(dimension, set()).add(position)
        if math.prod(len(seams) + 1 for seams in positions.values()) > MAXIMUM_LOOP_PARTS.value:
            composed = [tensor for tensor in computation_graph(sources) if isinstance(tensor, PiecewiseTensor)]
            for tensor in composed:
                if not any(tensor is source for source in sources):
                    self.materialize(tensor)
            if any(tensor.buffer is not None for tensor in composed):
                return self._loop_boundaries(sources)
        return {dimension: [0, *sorted(seams), shape[dimension]] for dimension, seams in positions.items()}

    def _copy_memory(self, source: BufferTensor, destination: BufferTensor) -> None:
        builder, byte_size = self.builder, source.element_type.byte_size

        def address(tensor: BufferTensor, start: Index) -> Value:
            return tensor.pointer_to(builder, builder.index_add(tensor.offset, start))

        def copy_range(starts: list[Index], sizes: list[Index]) -> None:
            byte_count = builder.index_multiply(sizes[0], byte_size)
            builder.memory_copy(address(destination, starts[0]), address(source, starts[0]), byte_count)

        def copy_all() -> None:
            time = source.size * evaluation_time([source, destination])
            self.parallel.for_ranges((source.size,), copy_range, time)

        if destination.storage in source.storage.aliases:  # the elements may be there already
            builder.when(builder.icmp("ne", address(destination, 0), address(source, 0)), copy_all)
        else:
            copy_all()

    def assign(self, assignments: Sequence[tuple[Tensor, BufferTensor]], replacement: Callable | None = None) -> None:
        """Parallel assignment: destinations may alias memory that the sources read.

        If this makes it impossible to write to a destination directly,
        ``replacement(destination)`` can provide other memory for good.
        """
        groups: dict[tuple[int, ...], list] = {}
        for source, destination in assignments:
            source = resolved(source)
            if (
                isinstance(source, BufferTensor)
                and source.storage is destination.storage
                and source.covers_storage()
                and destination.covers_storage()
            ):
                continue  # updated in place already
            groups.setdefault(source.shape, []).append((source, destination))
        ordered = list(groups.values())
        delayed = []
        for position, group in enumerate(ordered):
            read_later = set().union(*(source.storages() for later in ordered[position + 1 :] for source, _ in later))
            read_elsewhere = set().union(*(source.unaligned_storages() for source, _ in group))
            conflicting = read_later | read_elsewhere
            targets = []
            for source, destination in group:
                if destination.storage in conflicting:
                    substitute = replacement(destination) if replacement else None
                    if substitute is None:
                        substitute = self.allocate(source.shape, source.element_type)
                        substitute.retain()
                        delayed.append((substitute, destination))
                    destination = substitute
                targets.append((source, destination))
            shared = self._shared_results_of([source for source, _ in group])
            buffers = [self.allocate(tensor.shape, tensor.element_type) for tensor in shared]
            self._evaluate_in_order(targets + list(zip(shared, buffers)))
            attach_buffers(shared, buffers)
        for temporary, destination in delayed:
            self.evaluate([(temporary, destination)])
            temporary.release()

    def _evaluate_in_order(self, targets: Sequence[tuple[Tensor, BufferTensor]]) -> None:
        """Copies among the destinations need the loop form, which reads before writing."""
        destinations = {destination.storage for _, destination in targets}
        aliased = any(source.storages() & destinations for source, _ in targets)
        if len(targets) > 1 and aliased:
            self._check_destinations(targets)
            self._evaluate_in_loop(targets)
        else:
            self.evaluate(targets)

    # -- helpers shared by several operations --------------------------------------

    def reshaped(self, tensor: Tensor, shape: Sequence[int]) -> Tensor:
        """Reshape without copying when possible."""
        view = reshape_view(tensor, shape)
        return self.packed(tensor).with_shape(shape) if view is None else view

    def uniform(self, shape: Sequence[int], element_type: ElementType, element: Element) -> Tensor:
        scalar = ScalarTensor(element_type, element)
        return UniformTensor(shape, scalar) if len(shape) else scalar

    def constant_tensor(self, array: np.ndarray, element_type: ElementType) -> Tensor:
        """Read-only data that is part of the program; needs no memory if all elements are equal."""
        if array.size and array.tobytes() == array.reshape(-1)[:1].tobytes() * array.size:
            element = self.constant_element(array.reshape(-1)[0], element_type)
            return self.uniform(array.shape, element_type, element)
        storage = Storage(self.module.constant_data(array), array.nbytes)
        return BufferTensor(storage, array.shape, element_type, writable=False)

    def constant_element(self, value, element_type: ElementType) -> Element:
        if element_type.is_complex:
            component = element_type.real
            number = complex(value)
            return ComplexValue(
                self.builder.constant(number.real, component), self.builder.constant(number.imag, component)
            )
        return self.builder.constant(value, element_type)
