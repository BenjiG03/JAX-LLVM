"""JAX implementation, compiled by XLA or by JAX-LLVM.

    python benchmarks/shooting_jax.py VARIANT ALL_CORES SECONDS

prints the measurement for ``run_shooting.py``.
"""

import json
import sys

import jax
import jax.numpy as jnp
from jax import lax
from shooting_problem import (
    BISECTION_COUNT,
    INITIAL_SLOPE,
    LEFT_END,
    MAXIMUM_ENERGY,
    STEP_COUNT,
    STEP_SIZE,
    measure,
    problems,
)


def curvature(x, psi, energy, coupling):
    x_squared = x * x
    potential = 0.5 * x_squared + coupling * x_squared * x_squared
    return 2.0 * (potential - energy) * psi


def count_nodes(energy, coupling):
    def runge_kutta_step(index, state):
        psi, slope, nodes = state
        x = LEFT_END + index * STEP_SIZE
        psi_1, slope_1 = slope, curvature(x, psi, energy, coupling)
        psi_2 = slope + 0.5 * STEP_SIZE * slope_1
        slope_2 = curvature(x + 0.5 * STEP_SIZE, psi + 0.5 * STEP_SIZE * psi_1, energy, coupling)
        psi_3 = slope + 0.5 * STEP_SIZE * slope_2
        slope_3 = curvature(x + 0.5 * STEP_SIZE, psi + 0.5 * STEP_SIZE * psi_2, energy, coupling)
        psi_4 = slope + STEP_SIZE * slope_3
        slope_4 = curvature(x + STEP_SIZE, psi + STEP_SIZE * psi_3, energy, coupling)
        next_psi = psi + STEP_SIZE / 6.0 * (psi_1 + 2.0 * psi_2 + 2.0 * psi_3 + psi_4)
        slope = slope + STEP_SIZE / 6.0 * (slope_1 + 2.0 * slope_2 + 2.0 * slope_3 + slope_4)
        return next_psi, slope, nodes + (next_psi * psi < 0.0)

    return lax.fori_loop(0, STEP_COUNT, runge_kutta_step, (0.0, INITIAL_SLOPE, 0))[2]


def find_energy(level, coupling):
    def bisect(_, bracket):
        low, high = bracket
        middle = 0.5 * (low + high)
        too_high = count_nodes(middle, coupling) > level
        return jnp.where(too_high, low, middle), jnp.where(too_high, middle, high)

    low, high = lax.fori_loop(0, BISECTION_COUNT, bisect, (0.0, MAXIMUM_ENERGY))
    return 0.5 * (low + high)


def sequential(levels, couplings):
    return lax.map(lambda pair: find_energy(*pair), (levels, couplings))


def batched(levels, couplings):
    return jax.vmap(find_energy)(levels, couplings)


def main():
    variant, all_cores, seconds = sys.argv[1:]
    jax.config.update("jax_enable_x64", True)
    compiled = jax.jit({"sequential": sequential, "batched": batched}[variant])
    arguments = problems(variant, all_cores == "True")
    energies, *numbers = measure(lambda *args: compiled(*args).block_until_ready(), arguments, float(seconds))
    print(json.dumps([energies.tolist(), *numbers]))


if __name__ == "__main__":
    main()
