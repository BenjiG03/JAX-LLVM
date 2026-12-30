"""What this process may use of the computer: threads, processor cores, memory and instructions."""

from __future__ import annotations

import ctypes
import functools
import math
import os
import platform
from pathlib import Path

import llvmlite.binding as llvm
import psutil

CONTROL_GROUP = Path("/sys/fs/cgroup")  # where containers find their limits


def _allowed_processors() -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def _limit(file_name: str) -> list[float]:
    """The numbers in a file that describes a limit; infinite if there is none."""
    try:
        words = (CONTROL_GROUP / file_name).read_text().split()
    except OSError:
        return []
    return [math.inf if word == "max" else float(word) for word in words]


@functools.cache
def available_threads() -> int:
    """How many threads can be executed at the same time."""
    limits = [len(_allowed_processors())]
    match _limit("cpu.max") or [*_limit("cpu/cpu.cfs_quota_us"), *_limit("cpu/cpu.cfs_period_us")]:
        case quota, period if 0 < quota < math.inf:
            limits.append(math.ceil(quota / period))
    return max(1, min(limits))


@functools.cache
def core_count() -> int:
    """Number of processor cores, each of which may be able to execute several threads."""
    siblings = set()
    for processor in _allowed_processors():
        path = Path(f"/sys/devices/system/cpu/cpu{processor}/topology/thread_siblings_list")
        if path.exists():
            siblings.add(path.read_text())
    return len(siblings) or min(available_threads(), psutil.cpu_count(logical=False) or 1)


@functools.cache
def memory_size() -> int:
    """Size of the main memory in bytes."""
    limits = [*_limit("memory.max"), *_limit("memory/memory.limit_in_bytes")]
    return int(min(psutil.virtual_memory().total, *limits, math.inf))


@functools.cache
def processor_features() -> tuple[str, ...]:
    """Extensions of the instruction set that this processor supports."""
    return tuple(sorted(name for name, is_supported in llvm.get_host_cpu_features().items() if is_supported))


def has_avx512() -> bool:
    return "avx512f" in processor_features()


@functools.cache
def has_slow_masked_stores() -> bool:
    """Whether it takes much longer to store some elements of a vector than to store all of them.

    This is the case for processors of AMD before Zen 5, which execute 18 micro-operations instead of 2 or 3, unless
    they support AVX-512; see https://uops.info/html-instr/VMASKMOVPD_M256_YMM_YMM.html.
    """
    return llvm.get_host_cpu_name().startswith(("bdver", "btver", "znver")) and "avx512vl" not in processor_features()


@functools.cache
def vector_register_bytes() -> int:
    """Size of the registers that loops use.

    LLVM makes the same choice for most processors: those of Intel may reduce
    their clock rate while they execute instructions for 64 bytes.
    """
    if has_avx512() and llvm.get_host_cpu_name().startswith("znver"):
        return 64
    return 32 if "avx" in processor_features() else 16


@functools.cache
def scalable_register_bytes() -> int:
    """Size of the registers for SVE, an extension of ARM processors.  Zero if there are none.

    LLVM does not know this size, because it depends on the processor.
    """
    if "sve" not in processor_features():
        return 0
    get_vector_length = 51  # PR_SVE_GET_VL in linux/prctl.h
    return max(0, ctypes.CDLL(None).prctl(get_vector_length, 0, 0, 0, 0)) & 0xFFFF


@functools.cache
def vector_register_count() -> int:
    is_x86 = platform.machine().lower() in ("x86_64", "amd64")
    return 16 if is_x86 and "avx512vl" not in processor_features() else 32


def name() -> str:
    """What LLVM calls this kind of processor, for example ``znver3``."""
    return llvm.get_host_cpu_name()
