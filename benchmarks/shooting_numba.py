"""Numba implementation with explicit loops.

``compile_functions(fastmath=True)`` relaxes rounding, ``parallel=True`` uses all cores.
"""

import numba
import numpy as np
from shooting_problem import BISECTION_COUNT, INITIAL_SLOPE, LEFT_END, MAXIMUM_ENERGY, STEP_COUNT, STEP_SIZE

LANES_PER_TASK = 32


def compile_functions(fastmath=False, parallel=False):
    jit = numba.njit(fastmath=fastmath)

    @jit
    def curvature(x, psi, energy, coupling):
        x_squared = x * x
        potential = 0.5 * x_squared + coupling * x_squared * x_squared
        return 2.0 * (potential - energy) * psi

    @jit
    def runge_kutta_step(x, psi, slope, energy, coupling):
        psi_1, slope_1 = slope, curvature(x, psi, energy, coupling)
        psi_2 = slope + 0.5 * STEP_SIZE * slope_1
        slope_2 = curvature(x + 0.5 * STEP_SIZE, psi + 0.5 * STEP_SIZE * psi_1, energy, coupling)
        psi_3 = slope + 0.5 * STEP_SIZE * slope_2
        slope_3 = curvature(x + 0.5 * STEP_SIZE, psi + 0.5 * STEP_SIZE * psi_2, energy, coupling)
        psi_4 = slope + STEP_SIZE * slope_3
        slope_4 = curvature(x + STEP_SIZE, psi + STEP_SIZE * psi_3, energy, coupling)
        next_psi = psi + STEP_SIZE / 6.0 * (psi_1 + 2.0 * psi_2 + 2.0 * psi_3 + psi_4)
        next_slope = slope + STEP_SIZE / 6.0 * (slope_1 + 2.0 * slope_2 + 2.0 * slope_3 + slope_4)
        return next_psi, next_slope

    @jit
    def count_nodes(energy, coupling):
        psi, slope, nodes = 0.0, INITIAL_SLOPE, 0
        for index in range(STEP_COUNT):
            x = LEFT_END + index * STEP_SIZE
            next_psi, slope = runge_kutta_step(x, psi, slope, energy, coupling)
            nodes += next_psi * psi < 0.0
            psi = next_psi
        return nodes

    @jit
    def sequential(levels, couplings):
        energies = np.empty(len(levels))
        for lane in range(len(levels)):
            low, high = 0.0, MAXIMUM_ENERGY
            for _ in range(BISECTION_COUNT):
                middle = 0.5 * (low + high)
                if count_nodes(middle, couplings[lane]) > levels[lane]:
                    high = middle
                else:
                    low = middle
            energies[lane] = 0.5 * (low + high)
        return energies

    @jit
    def count_nodes_of_all(energies, couplings, psi, slope, nodes):
        psi[:], slope[:], nodes[:] = 0.0, INITIAL_SLOPE, 0
        for index in range(STEP_COUNT):
            x = LEFT_END + index * STEP_SIZE
            for lane in range(len(energies)):
                next_psi, next_slope = runge_kutta_step(x, psi[lane], slope[lane], energies[lane], couplings[lane])
                nodes[lane] += next_psi * psi[lane] < 0.0
                psi[lane], slope[lane] = next_psi, next_slope

    @jit
    def batched(levels, couplings):
        lane_count = len(levels)
        low, high = np.zeros(lane_count), np.full(lane_count, MAXIMUM_ENERGY)
        psi, slope, nodes = np.empty(lane_count), np.empty(lane_count), np.empty(lane_count, np.int64)
        for _ in range(BISECTION_COUNT):
            middle = 0.5 * (low + high)
            count_nodes_of_all(middle, couplings, psi, slope, nodes)
            for lane in range(lane_count):
                if nodes[lane] > levels[lane]:
                    high[lane] = middle[lane]
                else:
                    low[lane] = middle[lane]
        return 0.5 * (low + high)

    @numba.njit(fastmath=fastmath, parallel=True)
    def sequential_parallel(levels, couplings):
        energies = np.empty(len(levels))
        for lane in numba.prange(len(levels)):
            energies[lane] = sequential(levels[lane : lane + 1], couplings[lane : lane + 1])[0]
        return energies

    @numba.njit(fastmath=fastmath, parallel=True)
    def batched_parallel(levels, couplings):
        energies = np.empty(len(levels))
        for task in numba.prange((len(levels) + LANES_PER_TASK - 1) // LANES_PER_TASK):
            lanes = slice(task * LANES_PER_TASK, (task + 1) * LANES_PER_TASK)
            energies[lanes] = batched(levels[lanes], couplings[lanes])
        return energies

    return (sequential_parallel, batched_parallel) if parallel else (sequential, batched)
