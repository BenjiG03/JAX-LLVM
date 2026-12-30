"""A tiny textual LLVM IR builder.

Only the instructions needed by the compiler are covered.  Index arithmetic
accepts plain Python integers next to LLVM values and folds constants eagerly,
which keeps the generated IR small and readable.
"""

from __future__ import annotations

import math
from collections import ChainMap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

from ..constants import constant
from ..element_types import ElementType
from ..processor import has_avx512, has_slow_masked_stores
from .llvm_module import (
    FunctionBody,
    FunctionDefinition,
    ModuleBuilder,
    Value,
    constant_text,
    names_in,
    register_type,
)

Index = int | Value  # loop indices and offsets; Python ints are compile-time constants


@dataclass(frozen=True)
class KnownIndex:
    """What is known about an index at compile time."""

    origin: str  # name of the index of a loop
    distance: int  # from the origin
    low: int  # smallest possible value
    high: int  # largest possible value


# Loops over at most this many elements are emitted as straight-line code, so
# that small arrays (e.g. the state of an ODE) can be kept in registers.
UNROLL_LIMIT = constant("ir_builder.unroll_limit", 8, (1, 64), "elements up to which loops become straight-line code")
# Loops over at least this many elements make good use of SIMD registers.
ELEMENTS_FOR_SIMD = constant(
    "ir_builder.elements_for_simd", 8, (2, 64), "elements from which on loops make good use of SIMD registers"
)

# Short loops that fill whole SIMD registers have to survive until LLVM's loop
# vectorizer runs; it would otherwise unroll them and vectorize an outer loop,
# which needs many shuffles.
VECTOR_LENGTH = constant("ir_builder.vector_length", 4, (2, 16), "elements that fill a SIMD register")
SHORT_LOOP_LIMIT = constant(
    "ir_builder.short_loop_limit",
    64,
    (1, 1024),
    "elements up to which a loop could be unrolled before it is vectorized",
)

# LLVM only computes the elements of several SIMD registers at once ("interleaving") if there are enough registers for
# all values.  In loops with many iterations, it is usually faster in any case: processors begin several instructions
# in every cycle, but each result is only available after some cycles.  Long bodies contain enough independent
# instructions, and would take longer to compile.
INTERLEAVED_ITERATIONS = constant(
    "ir_builder.interleaved_iterations",
    64,
    (1, 100_000),
    "iterations from which on a loop computes several SIMD registers at once",
)
LONGEST_INTERLEAVED_BODY = constant(
    "ir_builder.longest_interleaved_body",
    256,
    (1, 10_000),
    "instructions up to which a loop computes several registers at once",
)

LONGEST_CONSTANT = constant(
    "ir_builder.longest_constant",
    100,
    (1, 10_000),
    "instructions with which several functions may calculate the same number",
)

FLOAT_ARITHMETIC = {"fadd", "fsub", "fmul", "fdiv", "frem"}
INTEGER_DIVISIONS = {"sdiv", "udiv", "srem", "urem"}

ABORT_LABEL = "abort"  # of the block at the end of functions that return early after a failure
SCOPE_DECLARATION = "llvm.experimental.noalias.scope.decl"
INDIVISIBLE_CODE = ("  ; begin of indivisible code", "  ; end of indivisible code")


@dataclass(frozen=True)
class AliasScope:
    """Memory that only one of several pointers leads to until the next iteration, where they have other values."""

    name: str
    declaration: str  # instruction that follows the definition of the pointer
    metadata: str  # of all instructions that use the pointer


class CodeFragment:
    """A position in the control flow graph whose code is collected separately."""

    def __init__(self, label: str, memo: ChainMap):
        self.first_label = self.current_label = label
        self.lines = [f"{label}:"]
        self.memo = memo


class FunctionBuilder:
    """Emits the body of one LLVM function, block by block."""

    def __init__(self, module: ModuleBuilder, float_flags: str = "contract"):
        self.module = module
        self.float_flags = float_flags  # fast-math flags for all floating point arithmetic
        self.body = FunctionBody()
        self.lines = self.body.lines  # where instructions are added
        self.current_label = "start"
        self.stack_bytes = 0
        self.is_vectorizable = False  # whether LLVM may execute the current code for several elements at once
        # Element expressions already emitted in a block that dominates the current one.
        self.memo: ChainMap = ChainMap()
        self._returns_early = False
        self._counter = 0
        self._loop_count = 0
        self.unroll_limit = UNROLL_LIMIT.value  # for loops over all elements of an array
        self._lets_llvm_unroll = True
        self._value_types: dict[str, str] = {}
        self._selections: set[str] = set()  # names of the values that ``select`` has returned
        self._quotients: set[str] = set()  # names of results of ``_divide``, and of values that depend on them
        self.base_pointers: dict[str, Value] = {}  # of derived pointers
        # Instructions for values that each function calculates itself, instead of receiving them from another one:
        # LLVM has to know which memory derived pointers lead to, and numbers that only depend on constants.
        self.recalculated: dict[str, str] = {}
        self._constant_lengths: dict[str, int] = {}  # number of instructions that calculate one of these numbers
        # Name of a pointer -> others that may lead to the same memory, or None if unknown ones do
        self._aliases: dict[str, set[str] | None] = {}
        self.alias_scopes: dict[str, AliasScope] = {}  # of pointers, see ``declare_distinct``
        self.variables: set[str] = set()  # stack slots of mutable scalars
        self._known_indices: dict[str, KnownIndex] = {}
        self._sums: dict[str, tuple[Value, int]] = {}  # indices that are the sum of another one and a number
        self._seams: dict[tuple[str, int], bool] | None = None  # see ``trial``

    # -- naming and raw emission -------------------------------------------------

    def fresh(self, prefix: str = "v") -> str:
        self._counter += 1
        return f"{prefix}{self._counter}"

    def emit(self, result_type: str, instruction: str) -> Value:
        name = "%" + self.fresh()
        self.lines.append(f"  {name} = {instruction}")
        self._value_types[name] = result_type
        return Value(result_type, name)

    def calculate(self, result_type: str, instruction: str, *operands: Value) -> Value:
        """Emit an instruction whose result depends on nothing but its operands."""
        result = self.emit(result_type, instruction)
        if self._quotients and any(operand.name in self._quotients for operand in operands):
            self._quotients.add(result.name)
        length = 1
        for operand in operands:
            if operand.name.startswith("%"):
                if operand.name not in self._constant_lengths:
                    return result
                length += self._constant_lengths[operand.name]
        if length <= LONGEST_CONSTANT.value:
            self._constant_lengths[result.name] = length
            self.recalculated[result.name] = self.lines[-1]
        return result

    def parameter(self, parameter_type: str, name: str) -> Value:
        """A parameter of outlined code, which nested outlined code may capture."""
        self._value_types[name] = parameter_type
        return Value(parameter_type, name)

    def emit_void(self, instruction: str) -> None:
        self.lines.append("  " + instruction)

    # -- control flow ---------------------------------------------------------------

    def start_block(self, label: str) -> None:
        self.lines.append(f"{label}:")
        self.current_label = label

    def jump(self, label: str) -> None:
        self.emit_void(f"br label %{label}")

    def branch(self, condition: Value, true_label: str, false_label: str) -> None:
        self.emit_void(f"br {condition}, label %{true_label}, label %{false_label}")

    @contextmanager
    def nested_scope(self):
        """Code that is executed conditionally: its values are not visible afterwards."""
        enclosing = self.memo
        self.memo = enclosing.new_child()
        yield
        self.memo = enclosing

    def return_if(self, condition: Value) -> None:
        """Leave the function early, e.g. after a failed callback."""
        continue_label = self.fresh("continue")
        self.branch(condition, ABORT_LABEL, continue_label)
        self.start_block(continue_label)
        self._returns_early = True

    def loop(self, trip_count: Index, body: Callable[[Index], object], unroll: bool = True) -> None:
        """Run ``body(index)`` for ``index`` in ``range(trip_count)``."""
        with self._vectorizable(True):
            if isinstance(trip_count, int) and (trip_count <= 1 or (unroll and trip_count <= UNROLL_LIMIT.value)):
                for index in range(trip_count):
                    body(index)
            else:
                self._emit_loop(trip_count, body)

    def _emit_loop(self, trip_count: Index, body: Callable[[Index], object]) -> None:
        self._loop_count += 1
        loops_before_body, lines_before_body = self._loop_count, len(self.lines)
        preheader = self.current_label
        body_label, latch_label, exit_label = self.fresh("loop"), self.fresh("latch"), self.fresh("exit")
        next_index = "%" + self.fresh("next")
        if isinstance(trip_count, int):
            self.jump(body_label)
        else:
            self.branch(self.icmp("sgt", trip_count, 0), body_label, exit_label)
        with self.nested_scope():
            self.start_block(body_label)
            index = self.emit("i64", f"phi i64 [ 0, %{preheader} ], [ {next_index}, %{latch_label} ]")
            if isinstance(trip_count, int):
                self.declare_range(index, 0, trip_count - 1)
            body(index)
            self.jump(latch_label)
            self.start_block(latch_label)
            self.lines.append(f"  {next_index} = add nuw nsw i64 {index.name}, 1")
            condition = self.emit("i1", f"icmp slt i64 {next_index}, {self.index_text(trip_count)}")
            self.branch(condition, body_label, exit_label)
            if self._loop_count == loops_before_body:  # There are no loops in the body.
                body_length = len(self.lines) - lines_before_body
                self.lines[-1] += self._options_of_innermost_loop(trip_count, body_length, preheader)
            else:
                self.lines[-1] += self.module.loop_options()
        self.start_block(exit_label)

    @contextmanager
    def without_unrolling(self) -> Iterator[None]:
        """Do not permit LLVM to unroll the enclosed loops, apart from outer ones."""
        enclosing, self._lets_llvm_unroll = self._lets_llvm_unroll, False
        yield
        self._lets_llvm_unroll = enclosing

    def _options_of_innermost_loop(self, trip_count: Index, body_length: int, preheader: str) -> str:
        if not self._lets_llvm_unroll:
            return self.module.loop_options(unroll=False)
        count = trip_count if isinstance(trip_count, int) else None
        fills_registers = count is not None and count <= SHORT_LOOP_LIMIT.value and count % VECTOR_LENGTH.value == 0
        # LLVM may merge the beginning of a while loop with the first loop in its condition, but cannot unroll that.
        is_mergeable = preheader.startswith("while")
        has_many_iterations = count is None or count >= INTERLEAVED_ITERATIONS.value
        return self.module.loop_options(
            vectorize_before_unrolling=fills_registers and not is_mergeable,
            interleave=has_many_iterations and body_length <= LONGEST_INTERLEAVED_BODY.value,
        )

    def loop_nest(
        self,
        shape: Sequence[Index],
        body: Callable[[list], None],
        starts: Sequence[Index] | None = None,
        boundaries: Mapping[int, Sequence[int]] | None = None,
        unroll: bool = True,
    ) -> None:
        """Run ``body(indices)`` for all ``starts <= indices < starts + shape`` in row-major order.

        The loops over some dimensions can be divided at certain indices, the
        ``boundaries``, which include the first index and the end.
        """
        indices: list = [0] * len(shape)
        if any(isinstance(size, int) and size == 0 for size in shape):
            return
        # Sizes that are only known at run time belong to large loops.
        sizes = [size if isinstance(size, int) else SHORT_LOOP_LIMIT.value + 1 for size in shape]
        remaining_elements = [math.prod(sizes[dimension:]) for dimension in range(len(shape))]
        # Tiny nests become straight-line code, and so do the inner parts of
        # larger ones if their rows are too short for SIMD instructions.
        is_tiny = math.prod(sizes) <= self.unroll_limit
        has_short_rows = next((size for size in reversed(sizes) if size != 1), 1) < VECTOR_LENGTH.value

        def emit_dimension(dimension: int, emit_inner_loops: Callable[[], None]) -> None:
            is_short = is_tiny or (has_short_rows and remaining_elements[dimension] <= UNROLL_LIMIT.value)
            start = starts[dimension] if starts else 0
            limits = boundaries.get(dimension) if boundaries else None
            for first, size, limit in self._divided(start, shape[dimension], limits):

                def set_index(index: Index, first: Index = first, limit: tuple | None = limit) -> None:
                    indices[dimension] = self.index_add(index, first)
                    if limit:
                        self.declare_range(indices[dimension], *limit)
                    emit_inner_loops()

                self.loop(size, set_index, unroll and is_short)

        def emit_body() -> None:
            body(list(indices))

        emit_loops: Callable[[], None] = emit_body
        for dimension in reversed(range(len(shape))):
            emit_loops = partial(emit_dimension, dimension, emit_loops)
        emit_loops()

    @contextmanager
    def _vectorizable(self, is_vectorizable: bool):
        enclosing, self.is_vectorizable = self.is_vectorizable, is_vectorizable
        yield
        self.is_vectorizable = enclosing

    def _divided(
        self, start: Index, size: Index, boundaries: Sequence[int] | None
    ) -> Iterator[tuple[Index, Index, tuple | None]]:
        """Start and size of the parts of a loop, and the smallest and largest index if they are known."""
        if not boundaries:
            yield start, size, None
            return
        stop = self.index_add(start, size)
        for low, high in pairwise(boundaries):
            first = self.index_max(start, low)
            yield first, self.index_subtract(self.index_min(stop, high), first), (low, high - 1)

    def while_loop(self, condition: Callable[[], Value], body: Callable[[], None], is_counted: bool = False) -> None:
        """Run ``body`` as long as ``condition()`` holds; state lives in stack slots.

        ``is_counted`` tells whether the number of iterations is known in advance.
        """
        self._loop_count += 1
        header_label, body_label, exit_label = self.fresh("while"), self.fresh("do"), self.fresh("done")
        self.jump(header_label)
        with self.nested_scope(), self._vectorizable(is_counted):
            self.start_block(header_label)
            self.branch(condition(), body_label, exit_label)
            self.start_block(body_label)
            body()
            self.jump(header_label)
            self.lines[-1] += self.module.loop_options()
        self.start_block(exit_label)

    @contextmanager
    def fragment(self, fragment: CodeFragment):
        """Append code to ``fragment`` instead of the current position."""
        enclosing = self.lines, self.current_label, self.memo
        self.lines, self.current_label, self.memo = fragment.lines, fragment.current_label, fragment.memo
        yield fragment
        fragment.current_label = self.current_label
        self.lines, self.current_label, self.memo = enclosing

    def new_fragment(self, prefix: str) -> CodeFragment:
        return CodeFragment(self.fresh(prefix), self.memo.new_child())

    def when(self, condition: Value, body: Callable[[], None], otherwise: Callable[[], None] | None = None) -> None:
        """Structured ``if``/``else``."""
        true_label, exit_label = self.fresh("then"), self.fresh("endif")
        false_label = self.fresh("else") if otherwise else exit_label
        self.branch(condition, true_label, false_label)
        for label, emit_branch in ((true_label, body), (false_label, otherwise)):
            if emit_branch is None:
                continue
            with self.nested_scope():
                self.start_block(label)
                emit_branch()
                self.jump(exit_label)
        self.start_block(exit_label)

    @contextmanager
    def indivisible(self) -> Iterator[None]:
        """Code that has to stay in one function, because others use addresses that it stores in memory.

        LLVM would not notice this if the addresses were parameters of another function.
        """
        begin, end = INDIVISIBLE_CODE
        self.lines.append(begin)
        yield
        self.lines.append(end)

    @contextmanager
    def outlined(self) -> Iterator[FunctionBody]:
        """Collect the enclosed code separately, so that it can become a function which other threads execute."""
        enclosing = self.body, self.lines, self.current_label, self.stack_bytes, self.memo, self._returns_early
        body = self.body = FunctionBody()
        self.lines, self.current_label, self.stack_bytes = body.lines, "start", 0
        self.memo, self._returns_early = self.memo.new_child(), False
        yield body
        self.emit_void("ret void")
        self.end_function()
        self.body, self.lines, self.current_label, self.stack_bytes, self.memo, self._returns_early = enclosing
        shared_variables = self.variables.intersection(body.used_but_undefined())
        if any(f"ptr {name}, align" in line for line in body.lines if "store" in line for name in shared_variables):
            raise AssertionError("threads must not share mutable scalars")

    def capture(self, body: FunctionBody) -> list[Value]:
        """The values of the current function that the body of another one uses, and cannot calculate itself."""
        captured, recalculated = body.used_but_undefined(), set()
        needed = list(captured)
        while needed:
            name = needed.pop()
            if name in self.recalculated and name not in recalculated:
                recalculated.add(name)
                needed += names_in(self.recalculated[name])
        if not recalculated:
            return [self.value(name) for name in captured]
        in_order = sorted(recalculated, key=lambda name: int(name.lstrip("%v")))  # Names contain increasing numbers.
        body.lines[1:1] = [self.recalculated[name] for name in in_order]
        return [self.value(name) for name in body.used_but_undefined()]

    def value(self, name: str) -> Value:
        return Value(self._value_types.get(name, "ptr"), name)

    def declare_aliases(self, pointer: Value, others: Iterable[Value] | None = None) -> None:
        """State that other pointers may lead to the same memory, perhaps in other threads or in unknown code."""
        self._aliases[pointer.name] = {other.name for other in others} | {pointer.name} if others is not None else None

    def declare_distinct(self, pointer: Value, others: Iterable[Value] = ()) -> None:
        """State that a new pointer does not lead to the memory of others, for which this has been called before."""
        scope = self.module.alias_scope()
        self.module.declare(SCOPE_DECLARATION, "void", ["metadata"])
        declaration = f"  call void @{SCOPE_DECLARATION}(metadata !{{{scope}}})"
        metadata = f", !alias.scope {self.module.metadata(scope)}"
        if excluded := [self.alias_scopes[other.name].name for other in others]:
            metadata += f", !noalias {self.module.metadata(*excluded)}"
        self.alias_scopes[pointer.name] = AliasScope(scope, declaration, metadata)
        self.lines.append(declaration)

    def _alias_metadata(self, pointer: Value) -> str:
        scope = self.alias_scopes and self.alias_scopes.get(self.original_pointer(pointer).name)
        return scope.metadata if scope else ""

    def parameters(self, values: Sequence[Value]) -> list[str]:
        """Parameters for some values of this function.

        LLVM is told which memory only they lead to, and which numbers are possible.
        """
        names = {value.name for value in values}
        shared: set[str] = set()
        for name in names & self._aliases.keys():
            aliases = self._aliases[name]
            same = {name} if aliases is None else names & aliases
            if aliases is None or len(same) > 1:
                shared |= same

        def attribute(value: Value) -> str:
            if value.type == "ptr" and value.name not in shared:
                return "noalias "
            if value.type in ("i32", "i64") and (limits := self.range_of(value)) and limits[1] < 2**31 - 1:
                return f"range({value.type} {limits[0]}, {limits[1] + 1}) "
            return ""

        return [f"{value.type} {attribute(value)}{value.name}" for value in values]

    # -- memory -----------------------------------------------------------------------

    def alloca(self, byte_size: int, alignment: int = 64) -> Value:
        name = "%" + self.fresh("stack")
        # Without this marker, LLVM 22 (SROA) may merge vectors that are stored here before all of them are computed.
        marker = "llvm.lifetime.start.p0"
        self.module.declare(marker, "void", ["ptr"])
        allocation = f"  {name} = alloca [{max(1, byte_size)} x i8], align {alignment}"
        self.body.entry_lines.append(f"{allocation}\n  call void @{marker}(ptr {name})")
        self.stack_bytes += byte_size
        return Value("ptr", name)

    def variable(self, llvm_type_bytes: int) -> Value:
        """Memory for a mutable scalar, which LLVM promotes to registers."""
        pointer = self.alloca(llvm_type_bytes, llvm_type_bytes)
        self.variables.add(pointer.name)
        return pointer

    def table(self, values: Sequence[Value]) -> Value:
        """Memory that contains some pointers or 64-bit numbers one after the other."""
        table = self.alloca(8 * max(1, len(values)), 8)
        for position, value in enumerate(values):
            self.store(value, self.element_pointer(table, "i64", position), 8)
        return table

    def load(self, llvm_type: str, pointer: Value, alignment: int) -> Value:
        return self.emit(llvm_type, f"load {llvm_type}, {pointer}, align {alignment}{self._alias_metadata(pointer)}")

    def store(self, value: Value, pointer: Value, alignment: int) -> None:
        self.emit_void(f"store {value}, {pointer}, align {alignment}{self._alias_metadata(pointer)}")

    def element_pointer(self, base: Value, llvm_type: str, index: Index) -> Value:
        """The address of an element of an array that begins at ``base``."""
        if isinstance(index, int) and index == 0:
            return base
        if isinstance(index, Value) and index.name in self._sums:
            # If a loop reads neighbors, their addresses differ by constants.  With different indices, LLVM would notice
            # that some are needed in the next iteration as well, and hand them on in registers, which takes more time
            # than reading them again.  The common origin may be outside of the array.
            origin, distance = self._sums[index.name]
            common = self._derived_pointer(base, f"{llvm_type}, {base}, i64 {origin.name}")
            return self._derived_pointer(common, f"{llvm_type}, {common}, i64 {distance}")
        return self._derived_pointer(base, f"inbounds {llvm_type}, {base}, i64 {self.index_text(index)}")

    def _derived_pointer(self, base: Value, calculation: str) -> Value:
        pointer = self.emit("ptr", f"getelementptr {calculation}")
        self.base_pointers[pointer.name] = base
        self.recalculated[pointer.name] = self.lines[-1]
        return pointer

    def original_pointer(self, pointer: Value) -> Value:
        """The pointer that another function captures if it uses this one, see ``capture``."""
        while pointer.name in self.base_pointers:
            pointer = self.base_pointers[pointer.name]
        return pointer

    def memory_copy(self, destination: Value, source: Value, byte_size: Index) -> None:
        self.module.declare("llvm.memcpy.p0.p0.i64", "void", ["ptr", "ptr", "i64", "i1"])
        self.emit_void(
            f"call void @llvm.memcpy.p0.p0.i64(ptr {destination.name}, ptr {source.name}, "
            f"i64 {self.index_text(byte_size)}, i1 false)"
        )

    def memory_set(self, destination: Value, byte: int, byte_size: int) -> None:
        self.module.declare("llvm.memset.p0.i64", "void", ["ptr", "i8", "i64", "i1"])
        self.emit_void(f"call void @llvm.memset.p0.i64({destination}, i8 {byte}, i64 {byte_size}, i1 false)")

    # -- integer index arithmetic (i64, constant folding) ----------------------

    @staticmethod
    def index_text(index: Index) -> str:
        return str(index) if isinstance(index, int) else index.name

    def index_as_value(self, index: Index) -> Value:
        return Value("i64", self.index_text(index))

    def index_add(self, lhs: Index, rhs: Index) -> Index:
        if isinstance(lhs, int) and isinstance(rhs, int):
            return lhs + rhs
        if isinstance(lhs, int):
            lhs, rhs = rhs, lhs
        assert isinstance(lhs, Value)
        origin, distance = self._origin(lhs)
        if isinstance(rhs, int):
            result = self._index_at_distance(origin, distance + rhs)
            if known := self._known_indices.get(lhs.name):
                moved = KnownIndex(known.origin, known.distance + rhs, known.low + rhs, known.high + rhs)
                self._known_indices.setdefault(result.name, moved)
            return result
        other_origin, other_distance = self._origin(rhs)
        common_origin = self.emit("i64", f"add nsw i64 {origin.name}, {other_origin.name}")
        return self._index_at_distance(common_origin, distance + other_distance)

    def _origin(self, index: Value) -> tuple[Value, int]:
        """An index and a number whose sum is the given one."""
        return self._sums.get(index.name, (index, 0))

    def _index_at_distance(self, origin: Value, distance: int) -> Value:
        if distance == 0:
            return origin
        result = self.emit("i64", f"add nsw i64 {origin.name}, {distance}")
        self._sums[result.name] = origin, distance
        return result

    def index_multiply(self, lhs: Index, rhs: Index) -> Index:
        if isinstance(lhs, int) and isinstance(rhs, int):
            return lhs * rhs
        if isinstance(lhs, int):
            lhs, rhs = rhs, lhs
        assert isinstance(lhs, Value)
        if isinstance(rhs, Value):
            return self.emit("i64", f"mul nsw i64 {lhs.name}, {rhs.name}")
        if rhs in (0, 1):
            return lhs if rhs == 1 else 0
        origin, distance = self._origin(lhs)
        return self._index_at_distance(self.emit("i64", f"mul nsw i64 {origin.name}, {rhs}"), distance * rhs)

    def index_subtract(self, lhs: Index, rhs: Index) -> Index:
        if isinstance(rhs, int):
            return self.index_add(lhs, -rhs)
        return self.emit("i64", f"sub nsw i64 {self.index_text(lhs)}, {rhs.name}")

    def index_divide(self, lhs: Index, rhs: Index) -> Index:
        """The quotient of a number that is not negative and a positive one, rounded down."""
        if isinstance(lhs, int) and isinstance(rhs, int):
            return lhs // rhs
        return self.emit("i64", f"udiv i64 {self.index_text(lhs)}, {self.index_text(rhs)}")

    def linear_index(self, indices: Sequence[Index], strides: Sequence[int], offset: Index = 0) -> Index:
        total = offset
        for index, stride in zip(indices, strides):
            if stride != 0:
                total = self.index_add(total, self.index_multiply(index, stride))
        return total

    def index_clamp(self, index: Index, low: Index, high: Index) -> Index:
        """The number between ``low`` and ``high``, which must not be smaller than ``low``, that is closest."""
        return self.index_min(self.index_max(index, low), high)

    def index_max(self, lhs: Index, rhs: Index) -> Index:
        if isinstance(lhs, int) and isinstance(rhs, int):
            return max(lhs, rhs)
        arguments = map(self.index_as_value, (lhs, rhs))
        return self.call("i64", "llvm.smax.i64", arguments, "nounwind memory(none)")

    def index_min(self, lhs: Index, rhs: Index) -> Index:
        if isinstance(lhs, int) and isinstance(rhs, int):
            return min(lhs, rhs)
        arguments = map(self.index_as_value, (lhs, rhs))
        return self.call("i64", "llvm.smin.i64", arguments, "nounwind memory(none)")

    # -- knowledge about indices ------------------------------------------------------------

    def declare_range(self, index: Index, low: int, high: int) -> None:
        if isinstance(index, Value):
            self._known_indices[index.name] = KnownIndex(index.name, 0, low, high)

    def range_of(self, index: Index) -> tuple[int, int] | None:
        """The smallest and the largest possible value, if they are known."""
        if isinstance(index, int):
            return index, index
        known = self._known_indices.get(index.name)
        return (known.low, known.high) if known else None

    def report_seam(self, index: Value, position: int, is_disturbing: bool) -> None:
        """State that different code is needed for smaller indices than for the others.

        This is disturbing if loops over other indices would suffer from the distinction as well.
        """
        known = self._known_indices.get(index.name)
        if known and self._seams is not None:
            seam = known.origin, position - known.distance
            self._seams[seam] = self._seams.get(seam, False) or is_disturbing

    @contextmanager
    def trial(self):
        """Discard the enclosed code; collects its seams (index and position) and whether they are disturbing."""
        entry_lines = self.body.entry_lines
        state = len(self.lines), len(entry_lines), self.current_label, self.stack_bytes, self._loop_count
        self._seams = {}
        with self.nested_scope():
            yield self._seams
        self._seams = None
        del self.lines[state[0] :], entry_lines[state[1] :]
        self.current_label, self.stack_bytes, self._loop_count = state[2:]

    # -- arithmetic ----------------------------------------------------------------------

    @contextmanager
    def extra_float_flags(self, flags: str):
        """Permit additional floating point transformations for the enclosed code."""
        original = self.float_flags
        if flags not in original and original != "fast":
            self.float_flags = f"{original} {flags}"
        yield
        self.float_flags = original

    @contextmanager
    def rounded_products(self):
        """Do not permit LLVM to combine the enclosed multiplications with additions, which omits a rounding."""
        original = self.float_flags
        self.float_flags = original.replace("contract", "").strip()
        yield
        self.float_flags = original

    def binary(self, operation: str, lhs: Value, rhs: Value, flags: str = "") -> Value:
        if operation in INTEGER_DIVISIONS and self.is_vectorizable and rhs.name.startswith("%") and has_avx512():
            return self._divide(operation, lhs, rhs)
        if operation in FLOAT_ARITHMETIC:
            flags = f"{self.float_flags} {flags}".strip()
        flags = flags + " " if flags else ""
        return self.calculate(lhs.type, f"{operation} {flags}{lhs.type} {lhs.name}, {rhs.name}", lhs, rhs)

    def _divide(self, operation: str, lhs: Value, rhs: Value) -> Value:
        """Divide integers so that LLVM 22 can estimate the time for this on processors with AVX-512.

        In loops with fewer iterations than a SIMD register has elements, LLVM divides the elements one by one.  It
        has two estimates of the time, which must prefer the same size of registers, or else LLVM stops the process.
        They only agree if no operand is the result of another division.
        """
        lhs, rhs = (self.opaque(value) if value.name in self._quotients else value for value in (lhs, rhs))
        result = self.calculate(lhs.type, f"{operation} {lhs}, {rhs.name}", lhs, rhs)
        self._quotients.add(result.name)
        return result

    def negate(self, value: Value) -> Value:
        """A floating point number with the opposite sign."""
        return self.calculate(value.type, f"fneg {value}", value)

    def icmp(self, predicate: str, lhs: Index, rhs: Index) -> Value:
        lhs, rhs = (self.index_as_value(side) if isinstance(side, int) else side for side in (lhs, rhs))
        instruction = f"icmp {predicate} {lhs.type} {lhs.name}, {rhs.name}"
        return self.calculate(register_type("i1", lhs.lanes), instruction, lhs, rhs)

    def fcmp(self, predicate: str, lhs: Value, rhs: Value) -> Value:
        instruction = f"fcmp {predicate} {lhs.type} {lhs.name}, {rhs.name}"
        return self.calculate(register_type("i1", lhs.lanes), instruction, lhs, rhs)

    def assume(self, condition: Value) -> None:
        """Tell LLVM about a condition that is always true, but not obvious."""
        self.call("void", "llvm.assume", [condition], "nounwind")

    def select(self, condition: Value, if_true: Value, if_false: Value) -> Value:
        if if_true.type == "i1" and self.is_vectorizable and has_avx512():
            # LLVM may change selections between truth values so that its estimates of their time contradict each
            # other, and stop the process like in ``_divide``, unless it recognizes logical operations.
            match if_true.name, if_false.name:
                case _, "false":
                    return self.binary("and", condition, if_true)
                case "true", _:
                    return self.binary("or", condition, if_false)
                case "false", _:
                    return self.binary("and", self.binary("xor", condition, Value("i1", "true")), if_false)
                case _, "true":
                    return self.binary("or", self.binary("xor", condition, Value("i1", "true")), if_true)
        instruction = f"select {condition}, {if_true}, {if_false}"
        selected = self.calculate(if_true.type, instruction, condition, if_true, if_false)
        self._selections.add(selected.name)
        return selected

    def index_select(self, condition: Value, if_true: Index, if_false: Index) -> Index:
        """One of two indices; LLVM does not use a branch for this, because the processor could not predict it."""
        true_value, false_value = map(self.index_as_value, (if_true, if_false))
        return self.emit("i64", f"select {condition}, {true_value}, {false_value}, !unpredictable !{{}}")

    def opaque(self, value: Value) -> Value:
        """The same value, but LLVM does not see how it is calculated if it looks for patterns of instructions."""
        return self.emit(value.type, f"freeze {value}")

    def without_masked_store(self, value: Value) -> Value:
        """The same value; if it is stored, LLVM does not use slow instructions for this.

        LLVM replaces ``x[i] = condition ? y : x[i]`` by instructions that store only some elements of a vector, no
        matter how long they take.
        """
        return self.opaque(value) if has_slow_masked_stores() and value.name in self._selections else value

    def cast(self, operation: str, value: Value, target_type: str) -> Value:
        if value.type == target_type:
            return value
        return self.calculate(target_type, f"{operation} {value} to {target_type}", value)

    def repeat(self, value: Value, lanes: int) -> Value:
        """A SIMD register whose elements are all equal to the value."""
        if lanes == 1:
            return value
        repeated_type = register_type(value.type, lanes)
        if not value.name.startswith("%"):
            return Value(repeated_type, f"splat ({value})")
        first = self.emit(repeated_type, f"insertelement {repeated_type} poison, {value}, i64 0")
        zeros = f"<{lanes} x i32> zeroinitializer"
        return self.emit(repeated_type, f"shufflevector {first}, {repeated_type} poison, {zeros}")

    def shuffle(self, first: Value, second: Value, lanes: Sequence[int]) -> Value:
        """A SIMD register with elements of two others, whose lanes are numbered consecutively."""
        assert first.type == second.type
        numbers = ", ".join(f"i32 {lane}" for lane in lanes)
        return self.emit(
            f"<{len(lanes)} x {first.element_type}>",
            f"shufflevector {first}, {second}, <{len(lanes)} x i32> <{numbers}>",
        )

    def constant(self, value, element_type: ElementType) -> Value:
        return Value(element_type.llvm, constant_text(value, element_type))

    def call(
        self,
        return_type: str,
        function: str,
        arguments: Iterable[Value],
        attributes: str = "",
        flags: str = "",
        call_attributes: str = "",
    ) -> Value:
        """Call ``function``, declaring it in the module if necessary."""
        arguments = list(arguments)
        self.module.declare(function, return_type, [argument.type for argument in arguments], attributes)
        flags = flags + " " if flags else ""
        text = f"call {flags}{return_type} @{function}({', '.join(map(str, arguments))}) {call_attributes}".rstrip()
        if return_type == "void":
            self.emit_void(text)
            return Value("void", "")  # nothing can refer to it
        if "memory(none)" in attributes:
            return self.calculate(return_type, text, *arguments)
        return self.emit(return_type, text)

    def finish(self, name: str, parameters: Sequence[str], **options: str) -> None:
        """Add the function to the module; the options are those of ``FunctionDefinition``."""
        self.module.define(FunctionDefinition(name, parameters, self.end_function(), **options))

    def end_function(self) -> FunctionBody:
        if self._returns_early:
            self.lines += [f"{ABORT_LABEL}:", "  ret void"]
        return self.body
