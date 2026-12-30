"""The thread pool on its own, exercised by native functions without any JAX program."""

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import llvmlite.binding as llvm
import numpy as np
import pytest
from processes import run_python

from jax_llvm.compiler import machine_code
from jax_llvm.runtime_library import created_once, runtime_library, runtime_symbols

CHUNK_FUNCTIONS = """
declare void @jax_llvm_parallel_for(ptr, ptr, i64, i64, i64)
declare void @jax_llvm_wait_for_team(ptr, i64)

; Context: errors, sum of (chunk + 1), work per chunk, inner chunks, then one busy flag per slot.
define void @check_chunk(ptr %context, i64 %chunk, i64 %slot) {
entry:
  %sum_address = getelementptr i64, ptr %context, i64 1
  %work_address = getelementptr i64, ptr %context, i64 2
  %flags = getelementptr i64, ptr %context, i64 4
  %flag = getelementptr i64, ptr %flags, i64 %slot
  %work = load i64, ptr %work_address
  %was_busy = atomicrmw xchg ptr %flag, i64 1 seq_cst
  atomicrmw add ptr %context, i64 %was_busy seq_cst
  %number = add i64 %chunk, 1
  atomicrmw add ptr %sum_address, i64 %number seq_cst
  br label %loop
loop:
  %index = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = add i64 %index, 1
  call void asm sideeffect "", ""()
  %continue = icmp slt i64 %next, %work
  br i1 %continue, label %loop, label %done
done:
  store atomic i64 0, ptr %flag seq_cst, align 8
  ret void
}

; Starts a parallel loop within each chunk; its context follows that of the outer loop.
define void @check_nested(ptr %context, i64 %chunk, i64 %slot) {
  call void @check_chunk(ptr %context, i64 %chunk, i64 %slot)
  %count_address = getelementptr i64, ptr %context, i64 3
  %count = load i64, ptr %count_address
  %chunk_number = add i64 %chunk, 1
  %offset = mul i64 %chunk_number, 64
  %inner_context = getelementptr i64, ptr %context, i64 %offset
  call void @jax_llvm_parallel_for(ptr @check_chunk, ptr %inner_context, i64 %count, i64 16, i64 %count)
  ret void
}

; Context: errors, number of members, number of rounds, barrier (16 words), then one counter per member.
define void @check_team(ptr %context, i64 %member, i64 %slot) {
entry:
  %count_address = getelementptr i64, ptr %context, i64 1
  %rounds_address = getelementptr i64, ptr %context, i64 2
  %barrier = getelementptr i64, ptr %context, i64 3
  %counters = getelementptr i64, ptr %context, i64 19
  %count = load i64, ptr %count_address
  %rounds = load i64, ptr %rounds_address
  %own = getelementptr i64, ptr %counters, i64 %member
  %left_member = add i64 %member, 1
  %neighbor_member = urem i64 %left_member, %count
  %neighbor = getelementptr i64, ptr %counters, i64 %neighbor_member
  br label %check
check:
  %round = phi i64 [ 0, %entry ], [ %next_round, %continue ]
  %is_running = icmp slt i64 %round, %rounds
  br i1 %is_running, label %continue, label %done
continue:
  %next_round = add i64 %round, 1
  store i64 %next_round, ptr %own  ; deliberately not atomic: the barrier has to order it
  call void @jax_llvm_wait_for_team(ptr %barrier, i64 %count)
  %seen = load i64, ptr %neighbor
  %is_wrong = icmp ne i64 %seen, %next_round
  %error = zext i1 %is_wrong to i64
  atomicrmw add ptr %context, i64 %error seq_cst
  call void @jax_llvm_wait_for_team(ptr %barrier, i64 %count)
  br label %check
done:
  ret void
}
"""


@created_once
def chunk_functions():
    (module,) = machine_code.compile_modules([CHUNK_FUNCTIONS])
    builder = llvm.JITLibraryBuilder().add_object_img(module.object_file)
    for name in ("check_chunk", "check_nested", "check_team"):
        builder.export_symbol(name)
    for name, address in runtime_symbols().items():
        builder.import_symbol(name, address)
    return builder.link(machine_code.linker(), "chunk_functions")


def native_function(name):
    """A function with an address, a context, and numbers as its arguments."""
    argument_count = {"jax_llvm_parallel_for": 3, "jax_llvm_run_team": 1}[name]
    arguments = [ctypes.c_void_p] * 2 + [ctypes.c_int64] * argument_count
    return ctypes.CFUNCTYPE(None, *arguments)(runtime_symbols()[name])


def run_loop(chunks: int, slots: int = 16, work: int = 0) -> None:
    context = np.zeros(4 + max(slots, 64), np.int64)
    context[2] = work
    parallel_for = native_function("jax_llvm_parallel_for")
    parallel_for(chunk_functions()["check_chunk"], context.ctypes.data, chunks, slots, 1000 * chunks)
    assert context[0] == 0, "two threads had the same slot"
    assert context[1] == chunks * (chunks + 1) // 2, "chunks were skipped or repeated"


def run_team(members: int, rounds: int) -> None:
    context = np.zeros(19 + members, np.int64)
    context[1:3] = members, rounds
    native_function("jax_llvm_run_team")(chunk_functions()["check_team"], context.ctypes.data, members)
    assert context[0] == 0, "a member passed the barrier too early"
    assert (context[19:] == rounds).all()


def test_chunks_are_executed_once():
    for chunks in (0, 1, 2, 3, 15, 16, 17, 100, 5000):
        for slots in (1, 2, 5, 16):
            for work in (0, 200, 20000 if chunks < 100 else 0):
                run_loop(chunks, slots, work)


def test_many_short_loops():
    for number in range(20000):
        run_loop(1 + number % 20)


def test_nested_loops():
    outer_chunks, inner_chunks = 20, 30
    for _ in range(200):
        context = np.zeros(64 * (outer_chunks + 1), np.int64)
        context[2::64], context[3] = 100, inner_chunks
        parallel_for = native_function("jax_llvm_parallel_for")
        parallel_for(chunk_functions()["check_nested"], context.ctypes.data, outer_chunks, 8, 1000 * outer_chunks)
        assert (context[0::64] == 0).all()
        assert context[1] == outer_chunks * (outer_chunks + 1) // 2
        assert (context[64 + 1 :: 64] == inner_chunks * (inner_chunks + 1) // 2).all()


@pytest.mark.parametrize("members", [1, 2, 7, 16, 40])
def test_teams(members):
    """The largest team has more members than there are processors."""
    for _ in range(5):
        run_team(members, 200 if members <= 16 else 20)
    run_team(members, 0)


def test_loops_and_teams_from_several_threads():
    def work(number):
        for repetition in range(100):
            if number % 4 == 0:
                run_team(2 + repetition % 9, 3)
            else:
                run_loop(1 + repetition % 50, work=500)

    with ThreadPoolExecutor(12) as threads:
        list(threads.map(work, range(12)))


def test_first_use_by_several_threads():
    """All of them have to get the same pool."""
    code = """
        from concurrent.futures import ThreadPoolExecutor
        from jax_llvm.runtime_library import runtime_library
        with ThreadPoolExecutor(12) as threads:
            print(len({id(library) for library in threads.map(lambda _: runtime_library(), range(12))}))
        import test_thread_pool as pool
        pool.test_loops_and_teams_from_several_threads()
    """
    for _ in range(3):
        assert run_python(code).stdout.strip() == "1"


@pytest.fixture
def thread_count():
    """Restores the number of threads."""
    library = runtime_library()
    original = library.jax_llvm_thread_count()
    yield
    library.jax_llvm_set_thread_count(original)


def test_thread_count(thread_count):
    for count in (1, 2, 40, 5):
        runtime_library().jax_llvm_set_thread_count(count)
        assert runtime_library().jax_llvm_thread_count() == count
        run_loop(100, work=1000)


@pytest.mark.parametrize("milliseconds", [0, 300])
def test_active_waiting(milliseconds):
    """Idle threads wait for some time in case there is another loop, and use no processor afterwards."""
    code = f"""
import time, test_thread_pool as pool
library = pool.runtime_library()
library.jax_llvm_set_thread_count(4)
library.jax_llvm_set_active_waiting({milliseconds} * 1_000_000, 4)

def busy_time(seconds):
    start = time.process_time()
    time.sleep(seconds)
    return time.process_time() - start

for _ in range(10):
    pool.run_loop(100, work=1000)
print(busy_time(0.4), busy_time(0.2))
"""
    at_first, later = map(float, run_python(code).stdout.split())
    limit = 0.05  # Windows measures this time in steps of 1/64 s.
    assert (at_first > limit) == (milliseconds > 0)  # other programs may use the processors, too
    assert later < limit


def test_sleeping_threads_are_woken():
    """The estimated time of a loop, or of many together, may be much too short."""
    code = """
import ctypes, time, test_thread_pool as pool
library = pool.runtime_library()
library.jax_llvm_set_thread_count(4)
library.jax_llvm_set_active_waiting(0, 0)
slots = set()

@ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
def run_chunk(context, chunk, slot):
    slots.add(slot)
    time.sleep(chunk_time)

for chunks, chunk_time, loops in (50, 0.002, 1), (4, 1e-5, 500):
    pool.run_loop(100, work=1000)
    time.sleep(0.1)  # until all threads sleep
    slots.clear()
    for _ in range(loops):
        pool.native_function("jax_llvm_parallel_for")(run_chunk, None, chunks, 4, 0)
    print(len(slots))
"""
    assert all(int(count) > 1 for count in run_python(code).stdout.split())


PREPARATION = """
import os, sys, test_thread_pool as pool
pool.runtime_library().jax_llvm_set_thread_count(8)
"""


def test_exit_while_threads_are_active():
    for ending in ("", "import time; time.sleep(0.01)", "sys.exit(0)"):
        run_python(f"{PREPARATION}\nfor _ in range(20): pool.run_loop(100, work=1000)\n{ending}")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_processes():
    code = """
pool.run_loop(100, work=1000)
children = []
for _ in range(4):
    child = os.fork()
    if child == 0:
        pool.run_loop(100, work=1000)
        pool.run_team(5, 10)
        os._exit(0)
    children.append(child)
pool.run_loop(100, work=1000)
print([os.waitpid(child, 0)[1] for child in children])
"""
    assert run_python(PREPARATION + code).stdout.strip() == "[0, 0, 0, 0]"
