import ctypes
import dataclasses
import os
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

os.environ |= {"JAX_LLVM": "1", "JAX_LLVM_FALLBACK": "error", "JAX_LLVM_NUM_THREADS": "4"}
# JAX-FEM loads PETSc, which starts MPI; one process needs no network for that.
os.environ.setdefault("UCX_TLS", "self")

import comparison  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from races import race_detector  # noqa: E402

from jax_llvm.compiler import batch_splitting, function_splitting, llvm_module  # noqa: E402
from jax_llvm.compiler.operations import fourier_kernel, matrix_kernel  # noqa: E402
from jax_llvm.interception import configure_runtime, install  # noqa: E402

M_PERTURB = -6  # option of glibc: a byte that fills memory when it is allocated or released

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_num_cpu_devices", 8)  # for programs that are distributed over devices


def pytest_addoption(parser):
    parser.addoption("--parallelize-all", action="store_true", help="use parallel code for loops of any size")
    parser.addoption(
        "--divide-all", action="store_true", help="divide functions into parts that are as small as possible"
    )
    parser.addoption(
        "--within", choices=comparison.SURROUNDINGS, help="execute every program within a loop, shard_map, etc. as well"
    )
    parser.addoption(
        "--way", type=int, default=0, metavar="N", help="how to split the programs of '--within while' and '... vmap'"
    )
    parser.addoption(
        "--batch-last", action="store_true", help="use one thread that stores batches as the last dimension of arrays"
    )
    parser.addoption(
        "--random-constants", type=int, metavar="N", help="change about half of the constants; N is the seed"
    )
    parser.addoption(
        "--random-programs", type=int, default=60, metavar="N", help="number of random programs to compare"
    )
    parser.addoption("--first-program", type=int, default=0, metavar="N", help="number of the first random program")
    parser.addoption(
        "--detect-races",
        choices=["loops", "pool"],
        help="look for conflicting memory accesses, either of parallel loops or also of the thread pool",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "structure: checks how loops are executed or how much memory they need")
    if sys.platform == "linux":  # New memory contains garbage, so programs must not rely on what they have not written.
        ctypes.CDLL(None).mallopt(M_PERTURB, 0x5A)
    if config.getoption("--detect-races"):
        race_detector.restart_with_library(config)
        directory = Path(tempfile.mkdtemp(prefix="jax_llvm_races_"))
        config.add_cleanup(lambda: shutil.rmtree(directory))
        race_detector.observe(config.getoption("--detect-races") == "pool", directory)
        jax.config.update("jax_cpu_enable_async_dispatch", False)  # threads of XLA are not observed
    comparison.surroundings, way = config.getoption("--within"), config.getoption("--way")
    if config.getoption("--parallelize-all") or comparison.surroundings:
        os.environ["JAX_LLVM_THREAD_START_TIME"] = "0"
        if comparison.surroundings != "vmap":  # test the parallel execution of single operations
            batch_splitting.MAXIMUM_NESTING.default = 0
    if config.getoption("--batch-last"):
        os.environ["JAX_LLVM_NUM_THREADS"] = "1"
        comparison.change_every_layout()
    comparison.interceptor = install()  # loads the runtime library
    if (seed := config.getoption("--random-constants")) is not None:
        settings = comparison.interceptor.settings
        comparison.interceptor.settings = settings.with_constants(
            settings.constants | comparison.random_constants(seed)
        )
        configure_runtime(comparison.interceptor.settings)
    if config.getoption("--divide-all"):
        function_splitting.LARGEST_PART.default, function_splitting.SMALLEST_PART.default = 5, 1
        function_splitting.SMALLEST_WORK.default = 0
        llvm_module.SMALLEST_MODULE.default, llvm_module.LARGEST_COPY.default = 1, 50
    if comparison.surroundings in ("while", "vmap"):
        comparison.hand_on_arguments = way % 2 == 1
        number = way // 2 if comparison.surroundings == "while" else way
        find_plans = batch_splitting.BatchSplitter.plans

        def one_plan(self, *arguments):
            plans = find_plans(self, *arguments)
            return [dataclasses.replace(plans[number % len(plans)], time=0)] if plans else []

        batch_splitting.BatchSplitter.plans = one_plan


def pytest_collection_modifyitems(config, items):
    options = "--batch-last", "--divide-all", "--random-constants"
    if any(config.getoption(option) not in (False, None) for option in options):
        for item in items:
            if item.get_closest_marker("structure"):
                item.add_marker(pytest.mark.skip(reason="an option prescribes how loops are executed"))


@pytest.fixture
def parallelize_all():
    """Several threads share even the shortest loops, like with the option of the same name."""
    with comparison.interceptor.override(thread_start_time=0):
        yield


@pytest.fixture(params=["one thread", "several threads"])
def thread_mode(request):
    """Who executes short loops."""
    if request.param == "several threads":
        request.getfixturevalue("parallelize_all")


@pytest.fixture
def every_layout_changed(monkeypatch):
    """One thread stores batches as the last dimension of arrays, like with the option --batch-last."""
    comparison.change_every_layout(monkeypatch.setattr)
    monkeypatch.setattr(batch_splitting.MAXIMUM_NESTING, "default", 8)  # --parallelize-all changes it
    with comparison.interceptor.override(num_threads=1):
        yield


@pytest.fixture
def registers(monkeypatch):
    """Changes the size and the number of the registers of the processor."""

    def change(register_bytes, count):
        for module in (matrix_kernel, fourier_kernel):
            monkeypatch.setattr(module, "vector_register_bytes", lambda: register_bytes)
        monkeypatch.setattr(matrix_kernel, "vector_register_count", lambda: count)
        matrix_kernel.best_block_size.cache_clear()

    yield change
    matrix_kernel.best_block_size.cache_clear()


@pytest.fixture(params=[(16, 16), (16, 32), (32, 16), (32, 32), (64, 32)], ids=str)
def other_processor(request, registers):
    """Code is generated for the registers of another processor; returns their number."""
    registers(*request.param)
    return request.param[1]


@pytest.fixture(autouse=True)
def reproducible_numbers(request, monkeypatch):
    """The random numbers of a test do not depend on other tests."""
    if hasattr(request.module, "RANDOM"):
        seed = zlib.crc32(request.node.name.encode())
        monkeypatch.setattr(request.module, "RANDOM", np.random.default_rng(seed))


@pytest.fixture(autouse=True)
def invalid_copies(monkeypatch):
    """Loops whose adapted copies are invalid remain in one piece, which would go unnoticed."""
    splitters = []
    initialize = batch_splitting.BatchSplitter.__init__

    def initialize_and_remember(self, *arguments):
        initialize(self, *arguments)
        splitters.append(self)

    monkeypatch.setattr(batch_splitting.BatchSplitter, "__init__", initialize_and_remember)
    yield splitters
    assert not [failure for splitter in splitters for failure in splitter.failures]


@pytest.fixture(autouse=True)
def races(request, tmp_path_factory):
    if not request.config.getoption("--detect-races"):
        yield
        return
    reports = race_detector.Reports(tmp_path_factory.getbasetemp())
    yield
    found = reports.races()
    assert not found, "\n".join(found[:3])
