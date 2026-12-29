"""Finds memory that several threads use at the same time although one of them modifies it: ``pytest --detect-races``.

Such mistakes rarely lead to wrong results, so that tests hardly notice them.
ThreadSanitizer, a library of GCC, recognizes them by the order in which threads
have to wait for each other.  It has to be told about every access to memory.
llvmlite does not offer LLVM's pass for that, but generated code only contains a
few kinds of accesses, so that the calls can be inserted into its text.
"""

import ctypes
import itertools
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from jax_llvm import runtime_library
from jax_llvm.compiler import machine_code

COMPILER = os.environ.get("CXX") or shutil.which("g++") or "c++"
LIBRARY_NAME = "libtsan.so"
IGNORED_LIBRARIES = Path(__file__).with_name("ignored_libraries.txt")
RUNTIME = Path(__file__).parents[2] / "runtime"
OBSERVED_LIBRARY = "observed_runtime.so"
# Different tests use the same addresses.
OPTIONS = f"suppressions='{IGNORED_LIBRARIES}' suppress_equal_addresses=0 symbolize=0 history_size=2 exitcode=0"

BYTE_SIZES = {"double": 8, "float": 4, "half": 2, "bfloat": 2, "ptr": 8, "i64": 8, "i32": 4, "i16": 2, "i8": 1, "i1": 1}
MEMORY_ORDERS = {"monotonic": 0, "acquire": 2, "release": 3, "acq_rel": 4, "seq_cst": 5}
ATOMIC_OPERATIONS = {"xchg": "exchange", "add": "fetch_add", "sub": "fetch_sub"}
TYPE, POINTER = r"(<[^>]*>|\{[^}]*\}|\[[^]]*\]|\S+)", r"(?:\S+ )*?([%@]\S+)"
LOAD = re.compile(rf"\s*\S+ = load {TYPE}, ptr (\S+?)(?:, .*)?")
STORE = re.compile(rf"\s*store {TYPE} .+, ptr (\S+?)(?:, align.*)?")
COPY = re.compile(rf"\s*call void @llvm\.mem(?:cpy|move)\S*\(ptr {POINTER}, ptr {POINTER}, i64 (\S+), .*")
FILL = re.compile(rf"\s*call void @llvm\.memset\S*\(ptr {POINTER}, i8 \S+, i64 (\S+), .*")
ATOMIC_LOAD = re.compile(r"\s*(\S+) = load atomic (\S+), ptr (\S+) (\w+), .*")
ATOMIC_STORE = re.compile(r"\s*store atomic (\S+) (\S+), ptr (\S+) (\w+), .*")
ATOMIC_UPDATE = re.compile(r"\s*(\S+ = )?atomicrmw (\w+) ptr (\S+), (\S+) (\S+) (\w+).*")
OTHER_ACCESS = re.compile(r"\s*(\S+ = )?(load|store|atomicrmw|cmpxchg|fence|call .*@llvm\.masked)\b.*")

DECLARATIONS = """
declare void @__tsan_func_entry(ptr)
declare void @__tsan_func_exit()
declare void @__tsan_read_range(ptr, i64)
declare void @__tsan_write_range(ptr, i64)
""" + "".join(
    f"""
declare i{bits} @__tsan_atomic{bits}_load(ptr, i32)
declare void @__tsan_atomic{bits}_store(ptr, i{bits}, i32)
declare i{bits} @__tsan_atomic{bits}_exchange(ptr, i{bits}, i32)
declare i{bits} @__tsan_atomic{bits}_fetch_add(ptr, i{bits}, i32)
declare i{bits} @__tsan_atomic{bits}_fetch_sub(ptr, i{bits}, i32)
"""
    for bits in (32, 64)
)

# ThreadSanitizer records the addresses of calling functions.  These are numbers of observed instructions instead.
FIRST_ADDRESS = 1 << 32
_instructions = [("", "")]  # name of the function and text of every observed instruction
_instructions_lock = threading.Lock()  # several threads may compile parts of a program


def byte_size(llvm_type: str) -> int:
    if " x " in llvm_type:
        count, element_type = llvm_type[1:-1].split(" x ")
        return int(count) * byte_size(element_type)
    if llvm_type.startswith("{"):
        return sum(byte_size(part.strip()) for part in llvm_type[1:-1].split(","))
    return BYTE_SIZES[llvm_type]


def _reports_of_accesses(line: str) -> list[str]:
    """Calls to insert before a line."""
    accesses = []
    if match := LOAD.fullmatch(line):
        accesses = [("read", match[2], byte_size(match[1]))]
    elif match := STORE.fullmatch(line):
        accesses = [("write", match[2], byte_size(match[1]))]
    elif match := COPY.fullmatch(line):
        accesses = [("read", match[2], match[3]), ("write", match[1], match[3])]
    elif match := FILL.fullmatch(line):
        accesses = [("write", match[1], match[2])]
    elif OTHER_ACCESS.fullmatch(line):
        raise NotImplementedError(line)
    return [f"call void @__tsan_{kind}_range(ptr {pointer}, i64 {size})" for kind, pointer, size in accesses]


def _atomic_operation(line: str, number: int) -> list[str] | None:
    """Calls that replace a line; threads synchronize by means of these operations."""
    if match := ATOMIC_LOAD.fullmatch(line):
        result, llvm_type, pointer, order = match.groups()
        integer = f"%observed.{number}" if llvm_type == "ptr" else result
        bits = 8 * BYTE_SIZES[llvm_type]
        call = f"{integer} = call i{bits} @__tsan_atomic{bits}_load(ptr {pointer}, i32 {MEMORY_ORDERS[order]})"
        return [call, f"{result} = inttoptr i64 {integer} to ptr"] if llvm_type == "ptr" else [call]
    if match := ATOMIC_STORE.fullmatch(line):
        llvm_type, value, pointer, order = match.groups()
        integer = f"%observed.{number}" if llvm_type == "ptr" else value
        bits = 8 * BYTE_SIZES[llvm_type]
        call = f"call void @__tsan_atomic{bits}_store(ptr {pointer}, i{bits} {integer}, i32 {MEMORY_ORDERS[order]})"
        return [f"{integer} = ptrtoint ptr {value} to i64", call] if llvm_type == "ptr" else [call]
    if match := ATOMIC_UPDATE.fullmatch(line):
        result, operation, pointer, llvm_type, value, order = match.groups()
        bits = 8 * BYTE_SIZES[llvm_type]
        name = f"@__tsan_atomic{bits}_{ATOMIC_OPERATIONS[operation]}"
        return [f"{result or ''}call i{bits} {name}(ptr {pointer}, i{bits} {value}, i32 {MEMORY_ORDERS[order]})"]
    return None


def observed(llvm_text: str) -> str:
    """The same program, which tells ThreadSanitizer about its memory accesses."""
    lines, function = [], ""
    for line_number, line in enumerate(llvm_text.splitlines()):
        if line.startswith("define"):
            function = line.partition("@")[2].partition("(")[0]
        code = line.partition(" ;")[0].rstrip()
        calls = _atomic_operation(code, line_number)
        is_replaced = calls is not None
        calls = calls or _reports_of_accesses(code)
        if calls:
            with _instructions_lock:
                address = FIRST_ADDRESS + 16 * len(_instructions)
                _instructions.append((function, code.strip()))
            calls = [f"call void @__tsan_func_entry(ptr inttoptr (i64 {address} to ptr))", *calls]
            calls.append("call void @__tsan_func_exit()")
        lines += [f"  {call}" for call in calls] if is_replaced else [*(f"  {call}" for call in calls), line]
    return "\n".join([*lines, DECLARATIONS])


def _find_library() -> Path:
    """ThreadSanitizer of the conda package ``libsanitizer`` or of the compiler."""
    question = [COMPILER, f"-print-file-name={LIBRARY_NAME}"]
    of_compiler = subprocess.run(question, capture_output=True, text=True, check=True).stdout.strip()
    for library in (Path(sys.prefix, "lib", LIBRARY_NAME), Path(of_compiler)):
        if library.is_absolute() and library.exists():
            return library
    raise FileNotFoundError(f"there is no {LIBRARY_NAME}; the conda package libsanitizer contains it")


def restart_with_library(config) -> None:
    """ThreadSanitizer has to be loaded before anything else."""
    if LIBRARY_NAME in os.environ.get("LD_PRELOAD", ""):
        return
    environment = os.environ | {"LD_PRELOAD": str(_find_library()), "TSAN_OPTIONS": OPTIONS}
    config.pluginmanager.getplugin("capturemanager").stop_global_capturing()
    os.execve(sys.executable, [sys.executable, "-m", "pytest", *config.invocation_params.args], environment)


def observe(pool: bool, directory: Path) -> None:
    """Observe all code that is compiled from now on, either with the real thread pool or with new threads."""
    path = _observed_runtime_library(pool, directory)
    runtime_library.find_library = lambda: path
    optimize = machine_code.optimize
    machine_code.optimize = lambda llvm_text: optimize(observed(llvm_text))


def _observed_runtime_library(pool: bool, directory: Path) -> Path:
    sources = {path.name: path for path in RUNTIME.glob("*.cc")}
    if not pool:
        sources["thread_pool.cc"] = Path(__file__).with_name("new_threads.cc")
    options = ["-std=c++20", "-O1", "-g", "-fPIC", "-pthread", "-I", str(RUNTIME)]
    objects = []
    for name, source in sources.items():
        objects.append(directory / f"{name}.o")
        # Libraries that are linked with this option would load another copy of ThreadSanitizer.
        subprocess.run([COMPILER, *options, "-fsanitize=thread", "-c", source, "-o", objects[-1]], check=True)
    library = directory / OBSERVED_LIBRARY
    subprocess.run([COMPILER, "-shared", "-pthread", *objects, "-o", library], check=True)
    return library


class Reports:
    """What ThreadSanitizer reports from now on."""

    _numbers = itertools.count()

    def __init__(self, folder: Path):
        self._path = folder / f"races_{next(self._numbers)}"
        ctypes.CDLL(None)["__sanitizer_set_report_path"](str(self._path).encode())

    def races(self) -> list[str]:
        """Conflicts that involve generated code, with the instructions in question, or our runtime library.

        XLA's threads are not observed.  Therefore nothing is known about how others wait for their results.
        """
        path = Path(f"{self._path}.{os.getpid()}")
        reports = path.read_text().split("WARNING: ThreadSanitizer: ")[1:] if path.exists() else []
        path.unlink(missing_ok=True)
        explained = [re.sub(r"0x0*1[0-9a-f]{8}\b", _instruction, report) for report in reports]
        own_code = re.compile(rf"(?:Read|Write|read|write) of size .*\n\s+#0 .*{OBSERVED_LIBRARY}")
        return [
            report
            for report, original in zip(explained, reports)
            if (report != original or own_code.search(original)) and not _involves_xla(original)
        ]


def _involves_xla(report: str) -> bool:
    """Whether one of the threads has been created by XLA instead of our runtime library."""
    creations = re.findall(r"Thread T\d+ [^#]* created by .*\n((?:\s+#.*\n)+)", report)
    return any("libjax_common" in callers and OBSERVED_LIBRARY not in callers for callers in creations)


def _instruction(match: re.Match) -> str:
    number = round((int(match[0], 16) - FIRST_ADDRESS) / 16)
    return "in {}: {}".format(*_instructions[number]) if 0 < number < len(_instructions) else match[0]
