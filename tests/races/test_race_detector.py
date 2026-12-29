"""The race detector has to notice a mistake, otherwise its silence would not mean anything."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import jit

from jax_llvm.compiler import machine_code
from races import race_detector


def test_shared_temporary_memory_is_reported(request, monkeypatch, tmp_path):
    if not request.config.getoption("--detect-races"):
        pytest.skip("needs --detect-races")
    optimize = machine_code.optimize
    offset_of_thread, texts = "mul nsw i64 %slot,", []

    def optimize_with_mistake(llvm_text):
        texts.append(llvm_text)  # one for each module of the program
        return optimize(llvm_text.replace(offset_of_thread, "mul nsw i64 0,"))

    monkeypatch.setattr(machine_code, "optimize", optimize_with_mistake)
    reports = race_detector.Reports(tmp_path)
    sums = jit(lambda x: jax.lax.map(lambda row: jnp.sum(jnp.sort(row)), x))
    sums(np.arange(80_000.0).reshape(80, 1000)).block_until_ready()
    assert offset_of_thread in "".join(texts)
    assert "data race" in "".join(reports.races())
