"""NumPy implementation; "sequential" means a Python loop over the energies."""

import numpy as np
from shooting_problem import BISECTION_COUNT, INITIAL_SLOPE, LEFT_END, MAXIMUM_ENERGY, STEP_COUNT, STEP_SIZE


def curvature(x, psi, energy, coupling):
    x_squared = x * x
    potential = 0.5 * x_squared + coupling * x_squared * x_squared
    return 2.0 * (potential - energy) * psi


def count_nodes(energy, coupling):
    psi = np.zeros_like(energy)
    slope = np.full_like(energy, INITIAL_SLOPE)
    nodes = np.zeros(np.shape(energy), np.int64)
    for index in range(STEP_COUNT):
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
        nodes += next_psi * psi < 0.0
        psi = next_psi
    return nodes


def find_energy(level, coupling):
    low, high = np.zeros_like(coupling), np.full_like(coupling, MAXIMUM_ENERGY)
    for _ in range(BISECTION_COUNT):
        middle = 0.5 * (low + high)
        too_high = count_nodes(middle, coupling) > level
        low, high = np.where(too_high, low, middle), np.where(too_high, middle, high)
    return 0.5 * (low + high)


def sequential(levels, couplings):
    return np.array([find_energy(level, coupling) for level, coupling in zip(levels, couplings)])


def batched(levels, couplings):
    return find_energy(levels, couplings)
