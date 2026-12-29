"""Compiles StableHLO modules to machine code."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import jax  # noqa: F401 - loads the library that jaxlib.mlir depends on, which Windows would not find otherwise

from ..program import Program
from ..settings import Settings
from . import machine_code
from . import operations as operations  # registers the lowering rules
from .lowering import lower_program


@dataclass(frozen=True)
class CompiledProgram:
    """A program, and intermediate results that show how it has been made."""

    program: Program
    is_long: bool  # whether it should be executed in the background
    stablehlo: str
    llvm_texts: tuple[str, ...]  # its modules before the optimization by LLVM
    modules: tuple[machine_code.CompiledModule, ...]
    loops: tuple[str, ...]  # where loops come from and how they are executed, e.g. by several threads

    def dump(self, directory: Path, name: str) -> None:
        """Write everything to files whose names begin with ``name``."""
        contents = {"mlir": self.stablehlo, "loops.txt": "\n".join([*self.loops, ""])}
        machine = machine_code.target_machine()
        for number, (llvm_text, module) in enumerate(zip(self.llvm_texts, self.modules)):
            prefix = f"module{number}." if len(self.modules) > 1 else ""
            contents[f"{prefix}ll"] = llvm_text
            contents[f"{prefix}optimized.ll"] = str(module.optimized)
            contents[f"{prefix}s"] = machine.emit_assembly(module.optimized)
        directory.mkdir(parents=True, exist_ok=True)
        for suffix, content in contents.items():
            (directory / f"{name}.{suffix}").write_text(content, encoding="utf-8")


def compile_program(module, settings: Settings, device_count: int = 1) -> CompiledProgram:
    """Compile a program in the form of a StableHLO module, which is not modified.

    ``device_count`` devices execute it at the same time, sharing the threads.
    Raises ``NotImplementedError`` if it uses unsupported features.
    """
    lowered = lower_program(module.operation.clone(ip=False), settings, device_count)
    modules = tuple(machine_code.compile_modules(lowered.llvm_texts))
    program = Program(
        tuple(module.object_file for module in modules),
        lowered.layout,
        lowered.imported_symbols,
        lowered.constants,
        lowered.python_calls,
    )
    return CompiledProgram(program, lowered.is_long, str(module), lowered.llvm_texts, modules, lowered.loops)
