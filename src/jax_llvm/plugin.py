"""Entry point for JAX, which calls ``initialize`` when it is used for the first time."""

from __future__ import annotations

import os

SWITCH = "JAX_LLVM"


def initialize() -> None:
    """Take over the compilation of programs for CPUs if the user wishes so."""
    if not os.environ.get(SWITCH):
        return  # without importing anything, since all users of JAX pay for that
    from .interception import install

    install()
