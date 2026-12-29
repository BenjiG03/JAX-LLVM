"""LLVM IR in the form of text: functions, constants, and modules that contain them.

The functions of a program can be distributed over several modules, which
different threads compile at the same time.  LLVM can only inline functions of
the same module, so that each one gets copies of all small functions it needs.
"""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..constants import constant, size_constant
from ..element_types import ElementType
from ..processor import scalable_register_bytes, vector_register_bytes
from ..program import PythonCall

EMBEDDED_CONSTANT_LIMIT = size_constant(
    "llvm_module.embedded_constant_limit",
    4096,
    (64, 1 << 20),
    "up to which LLVM reads an array as text",
    also_affects="the compile time",
)
# Estimated time to compile a loop in addition to its instructions, relative to an average instruction.  LLVM generates
# several versions of each loop: for SIMD registers, for the remaining iterations, and for arrays that may overlap.
LOOP_COST = constant(
    "llvm_module.loop_cost",
    50,
    (1, 5000),
    "instructions that take as long to compile as a loop around them",
    also_affects="the compile time",
)
SMALLEST_MODULE = constant(
    "llvm_module.smallest_module",
    1000,
    (50, 1_000_000),
    "instructions that are compiled by a thread of their own",
    also_affects="the compile time",
)
LARGEST_COPY = constant(
    "llvm_module.largest_copy",
    1000,
    (1, 1_000_000),
    "instructions of a function that is copied into several modules",
    also_affects="the compile time",
)
# For functions of which several modules contain the same definition
SAME_IN_ALL_MODULES = "linkonce_odr hidden"

_NAME = re.compile(r"%[\w.]+")
_DEFINITION = re.compile(r"\s*(%[\w.]+) = |([\w.]+):$")
_DEFINITIONS = re.compile(r"^\s*(%[\w.]+) = |^([\w.]+):$", re.MULTILINE)  # the same for several lines
_SIMD_PREFIX = "_ZGV"  # of the names of mathematical functions for several numbers at once
# Names of functions, constants and metadata, and of functions that the vectorizer may use according to an attribute.
_REFERENCE = re.compile(rf'[@!][\w.]+|{_SIMD_PREFIX}\w+(?=\)")')

ALIAS_DOMAIN = "!6"  # contains all alias scopes
_NO_UNROLLING = "!0"  # options for loops
_VECTORIZE_BEFORE_UNROLLING = [_NO_UNROLLING, "!1", "!2"]
_INTERLEAVE = ["!7"]
_METADATA = {
    _NO_UNROLLING: '!{!"llvm.loop.unroll.disable"}',
    "!1": '!{!"llvm.loop.vectorize.followup_vectorized", !3}',
    "!2": '!{!"llvm.loop.vectorize.followup_epilogue", !4, !5}',  # for the remaining iterations
    "!3": '!{!"llvm.loop.unroll.enable"}',
    "!4": '!{!"llvm.loop.isvectorized", i32 1}',
    "!5": '!{!"llvm.loop.unroll.runtime.disable"}',
    ALIAS_DOMAIN: f"distinct !{{{ALIAS_DOMAIN}}}",
    "!7": '!{!"llvm.loop.interleave.count", i32 4}',  # SIMD registers
}


class Value:
    """An SSA value or constant together with its LLVM type."""

    __slots__ = ("type", "name")

    def __init__(self, type: str, name: str):
        self.type = type
        self.name = name

    def __str__(self) -> str:
        return f"{self.type} {self.name}"

    __repr__ = __str__

    @property
    def lanes(self) -> int:
        """The number of elements if this is a SIMD register, otherwise one."""
        return int(self.type[1:].partition(" ")[0]) if self.type.startswith("<") else 1

    @property
    def element_type(self) -> str:
        return self.type.partition(" x ")[2].rstrip(">") if self.type.startswith("<") else self.type


def register_type(element_type: str, lanes: int) -> str:
    """The type of a SIMD register, or that of a single number."""
    return f"<{lanes} x {element_type}>" if lanes > 1 else element_type


def constant_text(value, element_type: ElementType) -> str:
    """Spell a component constant in LLVM syntax (exact for floats)."""
    kind = element_type.kind
    if kind == "bool":
        return "true" if value else "false"
    if kind in ("signed", "unsigned"):
        return str(int(value))
    if element_type.mlir_name == "bf16":
        return str(int.from_bytes(np.asarray(value, element_type.dtype).tobytes(), "little"))
    if element_type.mlir_name == "f16":
        return "0xH" + np.asarray(value, element_type.dtype).tobytes()[::-1].hex().upper()
    # LLVM spells float constants with the bits of the equivalent double.
    with np.errstate(all="ignore"):
        as_double = float(np.asarray(value, element_type.real.dtype))
    return "0x" + struct.pack(">d", as_double).hex().upper()


# -- functions -----------------------------------------------------------------------------


def names_in(line: str) -> list[str]:
    """All names in a line of LLVM IR; if it defines a value, that comes first."""
    return _NAME.findall(line)


def defined_name(line: str) -> str | None:
    """Name of the value or block that a line defines."""
    definition = _DEFINITION.match(line)
    return (definition[1] or f"%{definition[2]}") if definition else None


def compilation_cost(line: str) -> int:
    """Estimated time that LLVM needs for a line, relative to an average instruction."""
    return LOOP_COST.value if line.startswith("loop") else 1  # labels are not indented


@dataclass
class FunctionBody:
    """The instructions of a function; blocks begin with a line that contains their label."""

    lines: list[str] = field(default_factory=lambda: ["start:"])
    entry_lines: list[str] = field(default_factory=list)  # stack allocations, placed in a block of their own

    def used_but_undefined(self) -> list[str]:
        """Names in the order of their first appearance."""
        text = "\n".join(self.lines)  # Searching all lines at once takes less time.
        defined = {value or f"%{label}" for value, label in _DEFINITIONS.findall(text)}
        defined.update(map(defined_name, self.entry_lines))
        return [name for name in dict.fromkeys(_NAME.findall(text)) if name not in defined]


@dataclass(frozen=True)
class FunctionDefinition:
    name: str
    parameters: Sequence[str]  # type, attributes and name of each of them
    body: FunctionBody
    attributes: str = "nounwind"
    return_type: str = "void"
    linkage: str = "internal"  # if only functions of the same module refer to it

    @cached_property
    def _text(self) -> str:
        """Everything that follows after the linkage."""
        first_block = self.body.lines[0].removesuffix(":")
        lines = "\n".join(["entry:", *self.body.entry_lines, f"  br label %{first_block}", *self.body.lines])
        # LLVM saves SIMD registers on the stack, but does not align them there unless it has to.
        register_bytes = vector_register_bytes()
        attributes = f'{self.attributes} alignstack({register_bytes}) "prefer-vector-width"="{8 * register_bytes}"'
        return f"{self.return_type} @{self.name}({', '.join(self.parameters)}) {attributes} {{\n{lines}\n}}\n"

    def text(self, linkage: str) -> str:
        return " ".join(["define", linkage, self._text] if linkage else ["define", self._text])

    @property
    def declaration(self) -> str:
        types = ", ".join(parameter.rpartition(" ")[0] for parameter in self.parameters)
        return f"declare {self.return_type} @{self.name}({types}) {self.attributes}"

    @cached_property
    def references(self) -> set[str]:
        return references_in(self._text)

    @cached_property
    def cost(self) -> int:
        """Estimated time that LLVM needs, relative to an average instruction."""
        return sum(map(compilation_cost, self.body.lines))

    @property
    def is_copied(self) -> bool:
        """Whether each module that refers to this function gets a copy."""
        may_be_inlined = self.linkage == "internal" and "noinline" not in self.attributes
        return self.linkage == SAME_IN_ALL_MODULES or (may_be_inlined and self.cost <= LARGEST_COPY.value)


def references_in(text: str) -> set[str]:
    return set(_REFERENCE.findall(text))


# -- modules -------------------------------------------------------------------------------


class ModuleBuilder:
    """Collects function definitions and everything that they refer to."""

    def __init__(self) -> None:
        self.functions: dict[str, FunctionDefinition] = {}
        self.python_calls: list[PythonCall] = []
        self.imported_symbols: dict[str, None] = {}  # functions that others provide (ordered set)
        self.large_constants: dict[str, np.ndarray] = {}  # arrays that are not part of the LLVM modules
        # Constants, metadata and functions that are only declared: name, which includes @ or !, and definition
        self._others = {name: f"{name} = {content}" for name, content in _METADATA.items()}
        self._constant_names: dict[bytes, str] = {}
        self._metadata_count = len(_METADATA)

    def define(self, function: FunctionDefinition) -> None:
        self.functions[function.name] = function
        self._others.pop(f"@{function.name}", None)

    def declare(self, name: str, return_type: str, argument_types: Iterable[str], attributes: str = "") -> None:
        if name not in self.functions:
            text = f"declare {return_type} @{name}({', '.join(argument_types)}) {attributes}"
            self._others.setdefault(f"@{name}", text.rstrip())

    def import_function(self, name: str) -> None:
        """Permit calls of a function that ``native_functions`` finds when the program is loaded."""
        self.imported_symbols[name] = None

    def loop_options(
        self,
        unroll: bool = True,
        vectorize_before_unrolling: bool = False,
        interleave: bool = False,
        vectorize: bool = True,
    ) -> str:
        """Metadata for the closing branch of a loop, if it needs any."""
        options = [] if unroll else [_NO_UNROLLING]
        options += _VECTORIZE_BEFORE_UNROLLING * vectorize_before_unrolling + _INTERLEAVE * interleave
        if not vectorize:
            options.append(self.metadata('!"llvm.loop.vectorize.enable"', "i1 false"))
        if scalable_register_bytes() == vector_register_bytes():
            options.append(self._registers_of_fixed_size)
        return f", !llvm.loop {self._unique_metadata(*options)}" if options else ""

    @cached_property
    def _registers_of_fixed_size(self) -> str:
        """Option for loops that could use SVE, whose registers are not larger than others on many processors.

        LLVM would neither know how many iterations use the registers, which costs a division before every loop,
        nor be able to unroll short loops.  Loops may still contain instructions of SVE.
        """
        return self.metadata('!"llvm.loop.vectorize.scalable.enable"', "i1 false")

    def alias_scope(self) -> str:
        """Metadata for all instructions that use a certain part of the memory."""
        return self._unique_metadata(ALIAS_DOMAIN)

    def metadata(self, *operands: str) -> str:
        name = f"!{self._metadata_count}"
        self._metadata_count += 1
        self._others[name] = f"{name} = !{{{', '.join(operands)}}}"
        return name

    def _unique_metadata(self, *operands: str) -> str:
        """Metadata that differs from all others, even if they have the same operands."""
        name = f"!{self._metadata_count}"
        self._metadata_count += 1
        self._others[name] = f"{name} = distinct !{{{', '.join([name, *operands])}}}"
        return name

    # -- constants --------------------------------------------------------------

    def constant_data(self, data: np.ndarray) -> Value:
        """Place an array in read-only memory and return a pointer to it."""
        data = np.ascontiguousarray(data)
        raw_bytes = data.tobytes()
        key = hashlib.sha1(raw_bytes + str(data.dtype).encode()).digest()
        if key in self._constant_names:
            return Value("ptr", self._constant_names[key])
        name, size = f"constant_{len(self._constant_names)}", max(1, len(raw_bytes))
        if len(raw_bytes) > EMBEDDED_CONSTANT_LIMIT.value:
            self.large_constants[name] = data
            return self._constant(key, name, f"external constant [{size} x i8], align 64")
        encoded = "".join(f"\\{byte:02X}" for byte in raw_bytes) or "\\00"
        return self._constant(key, name, f'private unnamed_addr constant [{size} x i8] c"{encoded}", align 64')

    def number_reference(self, value: complex, element_type: ElementType) -> Value:
        """Pointer to a constant, which may be complex."""
        real, component = np.asarray(value).real, element_type.real
        if not element_type.is_complex:
            return self.constant_reference(component.memory, constant_text(real, component))
        parts = [f"{component.llvm} {constant_text(part, component)}" for part in (real, np.asarray(value).imag)]
        return self.constant_reference(f"[2 x {component.llvm}]", f"[{', '.join(parts)}]")

    def constant_reference(self, llvm_type: str, text: str) -> Value:
        """Pointer to read-only data, used for Fortran by-reference arguments."""
        name, definition = f"reference_{len(self._constant_names)}", f"private unnamed_addr constant {llvm_type} {text}"
        return self._constant(definition.encode(), name, definition)

    def _constant(self, key: bytes, name: str, definition: str) -> Value:
        """Pointer to the constant with this key, which is defined if there is none."""
        if key not in self._constant_names:
            self._constant_names[key] = f"@{name}"
            self._others[f"@{name}"] = f"@{name} = {definition}"
        return Value("ptr", self._constant_names[key])

    # -- result ---------------------------------------------------------------------

    def texts(self, maximum_count: int = 1) -> tuple[str, ...]:
        """The program in the form of modules that take about the same time to compile."""
        functions = [function for function in self.functions.values() if not function.is_copied]
        costs = {
            function.name: function.cost + sum(copy.cost for copy in self._copies(self._references([function])))
            for function in functions
        }
        count = max(1, min(maximum_count, sum(costs.values()) // SMALLEST_MODULE.value))
        groups: list[list[FunctionDefinition]] = [[] for _ in range(count)]
        total_costs = [0] * count
        for function in sorted(functions, key=lambda function: costs[function.name], reverse=True):
            cheapest = total_costs.index(min(total_costs))
            groups[cheapest].append(function)
            total_costs[cheapest] += costs[function.name]
        members = [{f"@{function.name}" for function in group} for group in groups]
        references = [self._references(group) for group in groups]
        shared = set().union(*(names - own for names, own in zip(references, members)))
        return tuple(self._text(own, names, shared) for own, names in zip(members, references) if own)

    def _references(self, functions: Iterable[FunctionDefinition]) -> set[str]:
        """Everything that a module with these functions has to contain or declare."""
        found: set[str] = set()
        pending = set().union(*(function.references for function in functions))
        while pending:
            found |= pending
            pending = set().union(*map(self._references_of, pending)) - found
        return found

    def _references_of(self, name: str) -> set[str]:
        if name.startswith(_SIMD_PREFIX):
            return {f"@{name}"}
        function = self.functions.get(name[1:])
        if function is None:
            return references_in(self._others.get(name, ""))
        return function.references if function.is_copied else set()

    def _copies(self, references: Collection[str]) -> list[FunctionDefinition]:
        return [
            function for function in self.functions.values() if function.is_copied and f"@{function.name}" in references
        ]

    def _text(self, own: Collection[str], references: Collection[str], shared: Collection[str]) -> str:
        """A module with its ``own`` functions, some of which may be ``shared`` with other modules."""
        others = [text for name, text in self._others.items() if name in references]
        simd_functions = [name for name in self._others if name[1:] in references]
        if simd_functions:  # keeps the declarations alive until the vectorizer runs
            pointers = ", ".join(f"ptr {name}" for name in simd_functions)
            others.append(
                f"@llvm.compiler.used = appending global [{len(simd_functions)} x ptr] [{pointers}], "
                'section "llvm.metadata"'
            )
        functions = []
        for function in self.functions.values():
            name = f"@{function.name}"
            if name in own or (name in references and function.is_copied):
                functions.append(function.text("" if name in own and name in shared else function.linkage))
            elif name in references:
                functions.append(function.declaration)
        return "\n".join([*others, "", *functions])
