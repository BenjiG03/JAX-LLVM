"""Loops and operations of all kinds that should make use of all cores."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import optimistix
from jax import lax

RANDOM = np.random.default_rng(0)


def heat_equation(temperature):
    """Array operations within a loop over time steps."""

    def step(_, u):
        neighbors = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        return u.at[1:-1, 1:-1].add(0.2 * (neighbors - 4 * u[1:-1, 1:-1]))

    return lax.fori_loop(0, 100, step, temperature)


def midpoint_rule(count):
    """A long loop that adds up numbers."""
    return lax.fori_loop(0, 10_000_000, lambda i, total: total + 4 / (1 + ((i + 0.5) / count) ** 2), 0.0) / count


def option_price(key):
    """Monte Carlo simulation, one path after the other."""

    def payoff(path):
        steps = jax.random.normal(jax.random.fold_in(key, path), (250,))
        price, _ = lax.scan(lambda price, step: (price * jnp.exp(0.0002 + 0.01 * step), None), 100.0, steps)
        return jnp.maximum(price - 100, 0)

    return jnp.mean(lax.map(payoff, jnp.arange(20_000)))


def gravity(positions):
    """The forces between bodies, one body after the other."""

    def acceleration(position):
        distance = positions - position
        return jnp.sum(distance * (1e-2 + jnp.sum(distance**2, axis=1, keepdims=True)) ** -1.5, axis=0)

    return lax.map(acceleration, positions)


def kernel_matrix(x):
    """Two nested loops that set the elements of a matrix."""

    def row(i, matrix):
        return lax.fori_loop(0, x.size, lambda j, m: m.at[i, j].set(jnp.exp(-((x[i] - x[j]) ** 2))), matrix)

    return lax.fori_loop(0, x.size, row, jnp.zeros((x.size, x.size)))


def histogram(x):
    return lax.fori_loop(0, x.size, lambda i, counts: counts.at[jnp.int32(x[i] * 100)].add(1), jnp.zeros(100, int))


def mandelbrot(c):
    """The number of iterations depends on the pixel."""

    def is_bounded(state):
        z, count = state
        return (z.real**2 + z.imag**2 < 4) & (count < 200)

    return lax.while_loop(is_bounded, lambda state: (state[0] ** 2 + c, state[1] + 1), (c, 0))[1]


def van_der_pol(solver, damping):
    """An oscillator with adaptive time steps."""
    field = lambda t, y, damping: jnp.stack([y[1], damping * (1 - y[0] ** 2) * y[1] - y[0]])
    controller = diffrax.PIDController(rtol=1e-6, atol=1e-6)
    start = jnp.array([2.0, 0.0])
    return diffrax.diffeqsolve(
        diffrax.ODETerm(field), solver, 0.0, 10.0, 0.05, start, damping, stepsize_controller=controller
    ).ys


def fitted_circle(points):
    """Center and radius that fit some points best."""

    def residuals(parameters, points):
        x, y, radius = parameters
        return jnp.hypot(points[:, 0] - x, points[:, 1] - y) - radius

    solver = optimistix.LevenbergMarquardt(rtol=1e-8, atol=1e-8)
    return optimistix.least_squares(residuals, solver, jnp.array([0.0, 0.0, 1.0]), args=points).value


def kalman_step(state, covariance, measurement):
    """Operations on tiny matrices."""
    transition, observation = jnp.eye(4) + 0.1 * jnp.eye(4, k=2), jnp.eye(2, 4)
    state, covariance = transition @ state, transition @ covariance @ transition.T + 0.1 * jnp.eye(4)
    innovation = observation @ covariance @ observation.T + 0.5 * jnp.eye(2)
    gain = jnp.linalg.solve(innovation, observation @ covariance).T
    return state + gain @ (measurement - observation @ state), (jnp.eye(4) - gain @ observation) @ covariance


def loss_of_network(weights, inputs, targets):
    x = inputs
    for matrix in weights:
        x = jnp.tanh(x @ matrix)
    return jnp.mean((x - targets) ** 2)


def loss_of_regression(coefficients, features, targets):
    return jnp.mean((features @ coefficients - targets) ** 2)


def convolution_layer(images, kernel):
    return lax.conv_general_dilated(images, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))


def finite_elements():
    """The residual of a hyperelastic body on a mesh of hexahedra."""
    import finite_element_problems

    problem = finite_element_problems.hyperelasticity(20, 20, 20)
    space = problem.fes[0]
    return lambda u: problem.compute_residual([u])[0], 0.002 * RANDOM.normal(size=(space.num_total_nodes, space.vec))


def programs():
    dampings = RANDOM.uniform(1, 10, 1000)
    pixels = np.linspace(-2, 1, 600) + 1j * np.linspace(-1.5, 1.5, 400)[:, None]
    angles = RANDOM.uniform(0, 2 * np.pi, (1000, 30))
    circles = 2 * np.stack([np.cos(angles), np.sin(angles)], axis=-1) + RANDOM.normal(size=(1000, 1, 2))
    return {
        "heat equation, 100 steps on 1000 x 1000": (heat_equation, RANDOM.normal(size=(1000, 1000))),
        "fori_loop: sum of 10,000,000 numbers": (midpoint_rule, 1e7),
        "fori_loop: histogram of 1,000,000 numbers": (histogram, RANDOM.uniform(size=1_000_000)),
        "fori_loop, nested: 1000 x 1000 matrix": (kernel_matrix, RANDOM.normal(size=1000)),
        "map: 20,000 random paths": (option_price, jax.random.key(0)),
        "map: forces between 2000 bodies": (gravity, RANDOM.normal(size=(2000, 3))),
        "map: sorting 1000 rows": (lambda x: lax.map(jnp.sort, x), RANDOM.normal(size=(1000, 1000))),
        "map: Mandelbrot set, 400 x 600 pixels": (lambda c: lax.map(mandelbrot, c), pixels.ravel()),
        "map: 1000 Diffrax solutions": (
            lambda dampings: lax.map(lambda damping: van_der_pol(diffrax.Tsit5(), damping), dampings),
            dampings,
        ),
        "vmap: 1000 Diffrax solutions": (jax.vmap(lambda damping: van_der_pol(diffrax.Tsit5(), damping)), dampings),
        "vmap: 1000 stiff Diffrax solutions": (
            jax.vmap(lambda damping: van_der_pol(diffrax.Kvaerno5(), damping)),
            10 * dampings,
        ),
        "vmap: 1000 Optimistix fits": (jax.vmap(fitted_circle), circles),
        "vmap: Mandelbrot set, 400 x 600 pixels": (jax.vmap(jax.vmap(mandelbrot)), pixels),
        "vmap: 1000 steps of Kalman filters": (
            jax.vmap(kalman_step),
            RANDOM.normal(size=(1000, 4)),
            np.broadcast_to(np.eye(4), (1000, 4, 4)),
            RANDOM.normal(size=(1000, 2)),
        ),
        "JAX-FEM: hyperelastic residual": finite_elements,
        "gradient: network, 1000 samples": (
            jax.grad(loss_of_network),
            [RANDOM.normal(size=shape) / 6 for shape in ((8, 32), (32, 32), (32, 8))],
            RANDOM.normal(size=(1000, 8)),
            RANDOM.normal(size=(1000, 8)),
        ),
        "gradient: regression, 100,000 samples": (
            jax.grad(loss_of_regression),
            RANDOM.normal(size=10),
            RANDOM.normal(size=(100_000, 10)),
            RANDOM.normal(size=100_000),
        ),
        "segment_sum, 1,000,000 numbers": (
            lambda x, segments: jax.ops.segment_sum(x, segments, 1000),
            RANDOM.normal(size=1_000_000),
            RANDOM.integers(0, 1000, 1_000_000),
        ),
        "cumsum, 1,000,000 numbers": (jnp.cumsum, RANDOM.normal(size=1_000_000)),
        "sort, 1,000,000 numbers": (jnp.sort, RANDOM.normal(size=1_000_000)),
        "matrix product, 2000 x 2000": (lambda x: x @ x, RANDOM.normal(size=(2000, 2000))),
        "fft2, 1000 x 1000": (lambda x: jnp.abs(jnp.fft.fft2(x)), RANDOM.normal(size=(1000, 1000))),
        "convolution layer, 16 to 32 channels": (
            convolution_layer,
            RANDOM.normal(size=(8, 64, 64, 16)).astype(np.float32),
            RANDOM.normal(size=(3, 3, 16, 32)).astype(np.float32),
        ),
    }
