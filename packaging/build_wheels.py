"""Builds the source distribution and the wheels for all platforms on a single computer.

    pip install --group packaging
    python packaging/build_wheels.py [--output dist] [PLATFORM ...]

The Zig compiler contains what is needed from the C libraries of all platforms.  Therefore no containers, emulators
or other computers are necessary, and the wheels work with old versions of Linux distributions.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import ziglang

REPOSITORY = Path(__file__).resolve().parents[1]
ZIG = Path(ziglang.__file__).with_name("zig.exe" if sys.platform == "win32" else "zig")
# Platform tags of wheels, and the names of the platforms for Zig.  The numbers are the oldest version of glibc, which
# is the same as for jaxlib.
PLATFORMS = {
    "manylinux_2_27_x86_64": "x86_64-linux-gnu.2.27",
    "manylinux_2_27_aarch64": "aarch64-linux-gnu.2.27",
    "win_amd64": "x86_64-windows-gnu",
}
XLA_COMMIT = "131bf41acb4650e4391a640c3f1859c1c86ad74b"  # the origin of runtime/third_party/xla
# Programs that generate source code while SLEEF is built, so they have to be executed on this computer
SLEEF_GENERATORS = ["mkalias", "mkdisp", "mkrename"]


def run(*command: str | Path) -> None:
    print("+", *command, flush=True)
    subprocess.run([str(argument) for argument in command], check=True)


def build_source_distribution(output: Path) -> Path:
    run(sys.executable, "-m", "build", "--sdist", "--outdir", output, REPOSITORY)
    return max(output.glob("*.tar.gz"), key=lambda path: path.stat().st_mtime)


def cmake_definitions(target: str) -> dict[str, str | Path]:
    toolchain = REPOSITORY / "packaging" / "zig.cmake"
    return {"CMAKE_TOOLCHAIN_FILE": toolchain, "ZIG": ZIG, "ZIG_TARGET": target}


def build_generators(sources: Path, build_directory: Path) -> dict[str, str | Path]:
    """Download and prepare SLEEF once for all platforms; returns further definitions for CMake."""
    definitions = ["-DCMAKE_BUILD_TYPE=Release", "-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER"]
    run("cmake", "-S", sources, "-B", build_directory, "-G", "Ninja", *definitions)
    run("cmake", "--build", build_directory, "--target", *SLEEF_GENERATORS)
    dependencies = build_directory / "_deps"
    return {
        "FETCHCONTENT_SOURCE_DIR_SLEEF": dependencies / "sleef-src",
        "NATIVE_BUILD_DIR": dependencies / "sleef-build",
    }


def component(name: str, license: str, **more) -> dict:
    return {"type": "library", "name": name, "licenses": [{"expression": license}], **more}


def bill_of_materials(sources: Path, platform: str) -> dict:
    """What the runtime library contains besides the code of this project, in the format CycloneDX."""
    (sleef,) = re.findall(r"shibatch/sleef/archive/refs/tags/([\d.]+)\.tar", (sources / "CMakeLists.txt").read_text())
    zig, version = importlib.metadata.version("ziglang"), sources.name.rpartition("-")[2]
    parts_of_zig = [component(name, "Apache-2.0 WITH LLVM-exception") for name in ("libc++", "libc++abi", "libunwind")]
    if platform.startswith("win"):
        parts_of_zig.append(component("mingw-w64", "ZPL-2.1"))
    components = [
        component("sleef", "BSL-1.0", version=sleef, purl=f"pkg:github/shibatch/sleef@{sleef}"),
        component("xla", "Apache-2.0", version=XLA_COMMIT, purl=f"pkg:github/openxla/xla@{XLA_COMMIT}"),
        component("zig", "MIT", version=zig, purl=f"pkg:pypi/ziglang@{zig}", components=parts_of_zig),
    ]
    package = component("jax-llvm", "Apache-2.0", version=version, purl=f"pkg:pypi/jax-llvm@{version}")
    header = {"bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1, "metadata": {"component": package}}
    return header | {"components": components}


def build_wheel(sources: Path, platform: str, definitions: dict[str, str | Path], output: Path) -> Path:
    with tempfile.TemporaryDirectory() as directory:
        bill = Path(directory) / "runtime_library.cdx.json"
        bill.write_text(json.dumps(bill_of_materials(sources, platform), indent=2))
        definitions = definitions | {"JAX_LLVM_BILL_OF_MATERIALS": bill}
        settings = [f"-Ccmake.define.{name}={value}" for name, value in definitions.items()]
        # The linker has already removed the symbols; programs for other platforms are unknown to ``strip``.
        run(
            sys.executable, "-m", "build", "--wheel", "--outdir", directory, "-Cinstall.strip=false", *settings, sources
        )
        (wheel,) = Path(directory).glob("*.whl")
        run(sys.executable, "-m", "wheel", "tags", "--remove", "--platform-tag", platform, wheel)
        (wheel,) = Path(directory).glob("*.whl")
        return Path(shutil.copy(wheel, output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("platforms", nargs="*", metavar="PLATFORM", help=f"default: {' '.join(PLATFORMS)}")
    parser.add_argument("--output", type=Path, default=REPOSITORY / "dist")
    options = parser.parse_args()
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_distribution = build_source_distribution(output)
    with tempfile.TemporaryDirectory() as directory, tarfile.open(source_distribution) as archive:
        archive.extractall(directory, filter="data")  # what is not part of the source distribution must not be needed
        (sources,) = Path(directory).iterdir()
        shared = build_generators(sources, Path(directory) / "generators")
        for platform in options.platforms or PLATFORMS:
            definitions = cmake_definitions(PLATFORMS[platform]) | shared
            print("built", build_wheel(sources, platform, definitions, output), flush=True)


if __name__ == "__main__":
    main()
