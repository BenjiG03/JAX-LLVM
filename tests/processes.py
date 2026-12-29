"""Runs Python code in a new process, for example because options are only read when JAX is imported."""

import os
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path

DIRECTORIES = [str(Path(__file__).parent), *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]


def run_python(
    code: str, is_expected_to_fail: bool = False, arguments: Sequence[str] = (), **variables: str
) -> subprocess.CompletedProcess:
    """The options of JAX-LLVM in the environment of the tests do not apply; ``variables`` are added."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith("JAX_")}
    environment |= {"PYTHONPATH": os.pathsep.join(DIRECTORIES), **variables}
    command = [sys.executable, "-c", textwrap.dedent(code), *arguments]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, env=environment)
    assert (result.returncode != 0) == is_expected_to_fail, result.stderr
    return result
