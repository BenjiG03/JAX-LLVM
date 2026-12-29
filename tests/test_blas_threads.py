"""How the thread pool controls the threads of BLAS libraries.

Most tests use imitations, because there are several kinds of libraries but only one of them is installed.
"""

import collections
import ctypes
import threading
import time

import pytest
from processes import run_python

from jax_llvm import native_functions
from jax_llvm.runtime_library import runtime_library, runtime_symbols

LIMIT = 16  # of the imitated libraries
POOL_SIZE = 8
KINDS = ["threads", "OpenMP", "OpenMP with a limit for the process", "MKL"]

ChunkFunction = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
Getter = ctypes.CFUNCTYPE(ctypes.c_int)
Setter = ctypes.CFUNCTYPE(None, ctypes.c_int)
Exchange = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)

used_functions = []  # worker threads may call them until the process ends


class Library:
    """Imitates the functions and variables of a library that control its threads."""

    def __init__(self, kind: str):
        self.kind = kind
        self.process_limit = ctypes.c_int(LIMIT)
        self.is_set_explicitly = ctypes.c_int(kind == "OpenMP with a limit for the process")
        self.thread_limits: dict[int, int] = collections.defaultdict(lambda: 0 if kind == "MKL" else LIMIT)

    def limit(self) -> int:
        """How many threads a call from this thread would use."""
        own_limit = self.thread_limits[threading.get_ident()]
        if self.kind == "threads" or self.is_set_explicitly.value or own_limit == 0:
            return self.process_limit.value
        return own_limit

    def register(self) -> None:
        def set_process_limit(limit):
            self.process_limit.value = limit

        def set_thread_limit(limit):
            self.thread_limits[threading.get_ident()] = limit

        def exchange_thread_limit(limit):
            previous = self.thread_limits[threading.get_ident()]
            set_thread_limit(limit)
            return previous

        thread_limit = Getter(lambda: self.thread_limits[threading.get_ident()]), Setter(set_thread_limit)
        process_limit = Getter(lambda: self.process_limit.value), Setter(set_process_limit)
        variables = ctypes.addressof(self.is_set_explicitly), ctypes.addressof(self.process_limit)
        if self.kind == "threads":
            limits = [None, None, None, *process_limit, None, None]
        elif self.kind == "MKL":
            limits = [Getter(self.limit), None, Exchange(exchange_thread_limit), None, None, None, None]
        else:
            limits = [*thread_limit, None, None, None, *variables]
        used_functions.extend([self, *limits])
        runtime_library().jax_llvm_set_blas_functions(*limits)


def run_loop(chunk_function, chunks: int) -> None:
    prototype = ctypes.CFUNCTYPE(None, ChunkFunction, ctypes.c_void_p, *[ctypes.c_int64] * 3)
    parallel_for = prototype(runtime_symbols()["jax_llvm_parallel_for"])
    parallel_for(ChunkFunction(lambda context, chunk, slot: chunk_function(chunk)), None, chunks, POOL_SIZE, 10**6)


@pytest.fixture(params=KINDS)
def library(request):
    """Becomes known when there are already workers."""
    runtime, original_count = runtime_library(), runtime_library().jax_llvm_thread_count()
    runtime.jax_llvm_set_thread_count(POOL_SIZE)
    run_loop(lambda chunk: time.sleep(0.001), 2 * POOL_SIZE)
    library = Library(request.param)
    library.register()
    yield library
    native_functions._control_blas_threads.__wrapped__()
    runtime.jax_llvm_set_thread_count(original_count)


def test_one_thread_in_loops(library):
    limits, threads = [], set()

    def check(chunk):
        limits.append(library.limit())
        threads.add(threading.get_ident())
        time.sleep(0.002)

    for _ in range(3):
        run_loop(check, 5 * POOL_SIZE)
        assert library.limit() == LIMIT
    assert limits == [1] * 15 * POOL_SIZE
    assert len(threads) > 1


def test_simultaneous_loops(library):
    """The end of one loop must not affect another one that has begun later."""
    has_begun, may_end = [threading.Event(), threading.Event()], [threading.Event(), threading.Event()]
    limits = collections.defaultdict(list)

    def work(number):
        def check(chunk):
            limits[number].append(library.limit())
            has_begun[number].set()
            may_end[number].wait(10)
            limits[number].append(library.limit())

        run_loop(check, 2)

    loops = [threading.Thread(target=work, args=[number]) for number in range(2)]
    for loop, event in zip(loops, has_begun):
        loop.start()
        assert event.wait(10)
    for loop, event in zip(loops, may_end):
        event.set()
        loop.join()
    assert limits == {0: [1] * 4, 1: [1] * 4}
    assert library.limit() == LIMIT


def test_calls_with_several_threads(library):
    """They may use as many threads as the pool has, but only one while there is a parallel loop."""
    enter = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32)(runtime_symbols()["jax_llvm_enter_blas"])
    leave = ctypes.CFUNCTYPE(None, ctypes.c_int32)(runtime_symbols()["jax_llvm_leave_blas"])

    def limit_of_call():
        state = enter(1)
        limit = library.limit()
        leave(state)
        return limit

    assert limit_of_call() == (1 if library.kind == "OpenMP" else POOL_SIZE)  # OpenBLAS could not adapt to the pool
    assert library.limit() == LIMIT
    limits = []
    run_loop(lambda chunk: limits.append(limit_of_call()), 2 * POOL_SIZE)
    assert limits == [1] * 2 * POOL_SIZE
    assert library.limit() == LIMIT


def test_choice_of_somebody_else(library):
    """If a limit is changed during a loop, for example by threadpoolctl, the new one remains."""

    def change(chunk):
        if chunk == 0:
            library.is_set_explicitly.value = 1
            library.process_limit.value = 5

    run_loop(change, 2 * POOL_SIZE)
    assert library.limit() == 5


@pytest.mark.parametrize("limit", [2, 4, 40])
def test_explicit_limit_of_openblas(limit):
    """OpenBLAS with OpenMP then ignores the limits of threads and waits forever if there are fewer than it expects."""
    code = f"""
        import jax, jax.numpy as jnp, numpy as np
        from jax_llvm import native_functions
        set_limit = getattr(native_functions._blas_library(), "openblas_set_num_threads", None)
        if set_limit is None:
            raise SystemExit
        set_limit({limit})
        matrix = np.random.default_rng(0).normal(size=(300, 300))

        @jax.jit
        def solve(x):
            product = x @ x.T + 300 * jnp.eye(300)
            return jnp.linalg.cholesky(product), jnp.linalg.inv(product), jax.lax.map(lambda y: x @ y, x.reshape(30, 300, 10))

        for _ in range(5):
            factor, inverse, products = solve(matrix)
        product = matrix @ matrix.T + 300 * np.eye(300)
        np.testing.assert_allclose(factor @ factor.T, product, rtol=1e-9)
        np.testing.assert_allclose(inverse @ product, np.eye(300), atol=1e-9)
        np.testing.assert_allclose(products[7], matrix @ matrix.reshape(30, 300, 10)[7], rtol=1e-9, atol=1e-9)
    """
    run_python(code, JAX_LLVM="1", JAX_LLVM_FALLBACK="error", JAX_LLVM_NUM_THREADS="8", JAX_ENABLE_X64="1")
