"""Turns LLVM IR into machine code for this computer."""

from __future__ import annotations

import ctypes
import re
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import llvmlite.binding as llvm
from llvmlite.binding import ffi

from ..processor import processor_features
from ..runtime_library import created_once

ENTRY_SYMBOL = "entry"  # the function of a program that executes it
_HAS_JITLINK = sys.platform != "win32"  # whether llvmlite offers the newer one of LLVM's linkers
# An instruction that stores some of the integers in a SIMD register, if a constant selects them
_STORE_OF_INTEGERS = re.compile(
    r"^  (?:tail )?call void @llvm\.masked\.store\.\w+\.p0\((<\d+ x (i8|i16|i32)>) (%[\w.]+), "
    r"ptr [^%@]*align (\d+) ([%@][\w.]+), <\d+ x i1> <([^>]*)>\)(?: #\d+)?(.*)$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class CompiledModule:
    optimized: llvm.ModuleRef
    object_file: bytes


def compile_modules(texts: Sequence[str]) -> list[CompiledModule]:
    """Compile modules in the form of LLVM IR, all of them at the same time."""
    if len(texts) == 1:
        return [_compile(texts[0])]
    with ThreadPoolExecutor(len(texts)) as threads:
        return list(threads.map(_compile, texts))


def _compile(text: str) -> CompiledModule:
    module = optimize(text)
    return CompiledModule(module, _object_file(module))


# Threads must not use the same objects of LLVM, except for the linker.  Therefore every module belongs to a context of
# its own.  llvmlite does not rely on this: it executes only one call at a time, which we avoid if a call takes long.


def _without_lock(function: Callable) -> Callable:
    return getattr(function, "_cfn", function)


@created_once
def _processor() -> dict[str, str]:
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    return {"cpu": llvm.get_host_cpu_name(), "features": llvm.get_host_cpu_features().flatten()}


def target_machine() -> llvm.TargetMachine:
    processor, triple = _processor(), llvm.get_default_triple()
    # Position independent code reaches external functions and data at any
    # address; the linker keeps the sections of a module close to each other.
    addressing = {"reloc": "pic", "codemodel": "small"}
    if not _HAS_JITLINK:
        # The older linker does not, and is less capable for the object format of Windows.
        triple += "-elf"
        addressing = {"reloc": "static", "codemodel": "large"}
    return llvm.Target.from_triple(triple).create_target_machine(opt=3, **processor, **addressing)


@created_once
def linker() -> llvm.LLJIT:
    return llvm.create_lljit_compiler(target_machine(), use_jit_link=_HAS_JITLINK)


def optimize(text: str) -> llvm.ModuleRef:
    """Run LLVM's -O2 pipeline, which includes the loop and SLP vectorizers.

    -O3 needs up to three times as long and does not produce faster programs.
    """
    module = llvm.parse_assembly(text, llvm.create_context())
    module.verify()
    options = llvm.create_pipeline_tuning_options(speed_level=2)
    options.slp_vectorization = options.loop_vectorization = True
    options.loop_interleaving = options.loop_unrolling = True
    pass_builder = llvm.create_pass_builder(target_machine(), options)
    _without_lock(ffi.lib.LLVMPY_RunNewModulePassManager)(pass_builder.getModulePassManager(), module, pass_builder)
    module.verify()  # An invalid module would stop the process while machine code is generated.
    return _with_stores_of_single_integers(module) if "avx512f" in processor_features() else module


def _with_stores_of_single_integers(module: llvm.ModuleRef) -> llvm.ModuleRef:
    """Do not select a single integer of a SIMD register while storing it.

    For AVX-512, LLVM 22 combines this with a preceding conversion from longer integers, but then stores as many bytes
    as the longer integer has.
    """
    text = str(module)
    corrected = _STORE_OF_INTEGERS.sub(_store_of_single_integer, text)
    if corrected == text:
        return module
    module = llvm.parse_assembly(corrected, llvm.create_context())
    module.verify()
    return module


def _store_of_single_integer(call: re.Match) -> str:
    vector_type, element_type, vector, alignment, pointer, mask, metadata = call.groups()
    selected = [index for index, element in enumerate(mask.split(", ")) if element == "i1 true"]
    if len(selected) != 1:
        return call[0]
    name, size = f"%single{call.start()}", int(element_type[1:]) // 8
    return (
        f"  {name}.value = extractelement {vector_type} {vector}, i64 {selected[0]}\n"
        f"  {name}.pointer = getelementptr inbounds i8, ptr {pointer}, i64 {selected[0] * size}\n"
        f"  store {element_type} {name}.value, ptr {name}.pointer, align {min(int(alignment), size)}{metadata}"
    )


def _object_file(module: llvm.ModuleRef) -> bytes:
    """Like ``TargetMachine.emit_object``."""
    with ffi.OutputString() as error:
        buffer = _without_lock(ffi.lib.LLVMPY_TargetMachineEmitToMemory)(target_machine(), module, 1, error)
        if not buffer:
            raise RuntimeError(str(error))
    try:
        return ctypes.string_at(ffi.lib.LLVMPY_GetBufferStart(buffer), ffi.lib.LLVMPY_GetBufferSize(buffer))
    finally:
        ffi.lib.LLVMPY_DisposeMemoryBuffer(buffer)
