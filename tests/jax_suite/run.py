"""Runs JAX's own tests with JAX-LLVM.

    python tests/jax_suite/run.py [FILES] [--xla] [--x64] [--cases 1] [--workers 8] [--source DIRECTORY] [-- PYTEST OPTIONS]

FILES are names such as ``lax_numpy``; the default is all that do not need
accelerators, see ``suite.toml``.  The tests of the installed version of JAX are
downloaded into ``build/``.  The other requirements are listed in
``pyproject.toml`` under ``jax-suite``.
"""

import argparse
import os
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
from pathlib import Path

import jax

DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parents[1]


def download_source() -> Path:
    name = f"jax-v{jax.__version__}"
    target = REPOSITORY / "build" / "jax_suite"
    source = target / f"jax-{name}"
    if not source.exists():
        target.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/jax-ml/jax/archive/refs/tags/{name}.tar.gz"
        print("downloading", url, flush=True)
        with urllib.request.urlopen(url) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
            archive.extractall(target, filter="data")
    return source


def test_files(source: Path, names: list[str]) -> list[str]:
    excluded = tomllib.loads((DIRECTORY / "suite.toml").read_text())["excluded_files"]
    excluded_names = {name for files in excluded.values() for name in files}
    names = names or sorted(
        {path.name.removesuffix("_test.py") for path in (source / "tests").glob("*_test.py")} - excluded_names
    )
    return [f"tests/{name}_test.py" for name in names]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--xla", action="store_true", help="do not use JAX-LLVM, to see which tests fail anyway")
    parser.add_argument("--x64", action="store_true", help="numbers have 64 bits by default")
    parser.add_argument("--cases", type=int, default=1, help="how many of the generated cases of each test to run")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of processes")
    parser.add_argument("--threads", type=int, default=4, help="number of threads of JAX-LLVM in every process")
    parser.add_argument("--source", type=Path, help="JAX's repository in the installed version")
    options, pytest_options = parser.parse_known_args()
    source = (options.source or download_source()).resolve()
    variables = {
        "JAX_LLVM": "0" if options.xla else "1",
        "JAX_LLVM_FALLBACK": "log",  # JAX's tests treat warnings as errors
        "JAX_LLVM_NUM_THREADS": str(options.threads),
        "JAX_ENABLE_CHECKS": "true",
        "JAX_ENABLE_X64": str(options.x64),
        "JAX_NUM_GENERATED_CASES": str(options.cases),
        "JAX_PLATFORMS": "cpu",
        "JAX_SKIP_SLOW_TESTS": "true",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(DIRECTORY), os.environ.get("PYTHONPATH")])),
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    }
    # JAX's repository contains the source code of the package, which must not hide the installed one.
    command = [sys.executable, "-P", "-m", "pytest", "-p", "jax_suite_plugin", "-p", "no:cacheprovider"]
    command += ["-q", "--no-header", "--tb=short", "-n", str(options.workers), *pytest_options]
    return subprocess.run(
        command + test_files(source, options.files), cwd=source, env=os.environ | variables
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
