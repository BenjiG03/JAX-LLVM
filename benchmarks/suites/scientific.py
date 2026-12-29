"""Programs from several fields of science, written as one would write them for ``jax.jit``."""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax
import numpy as np
import optimistix
from jax import lax

RANDOM = np.random.default_rng(0)
KEY = jax.random.key(0)


def normal(*shape):
    return jnp.asarray(RANDOM.normal(size=shape))


# -- machine learning and statistics --------------------------------------------------------


def attention(matrices, x):
    """A layer with four heads; the dimensions of ``x`` are batch, time and features."""
    split = lambda y: y.reshape(*y.shape[:2], 4, -1).transpose(0, 2, 1, 3)
    queries, keys, values = (split(x @ matrix) for matrix in matrices[:3])
    weights = jax.nn.softmax(queries @ keys.swapaxes(-1, -2) / jnp.sqrt(queries.shape[-1]), axis=-1)
    return x + (weights @ values).transpose(0, 2, 1, 3).reshape(x.shape) @ matrices[3]


def equinox_training():
    """20 steps of an optimizer for a network with three hidden layers."""
    network = eqx.nn.MLP(8, 1, 64, 3, activation=jax.nn.gelu, key=KEY)
    parameters, static = eqx.partition(network, eqx.is_array)
    zeros = jax.tree.map(jnp.zeros_like, parameters)

    def train(parameters, inputs, targets):
        def loss(parameters):
            return jnp.mean((jax.vmap(eqx.combine(parameters, static))(inputs) - targets) ** 2)

        def step(state, _):
            parameters, means, squares = state
            value, gradient = jax.value_and_grad(loss)(parameters)
            means = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, means, gradient)
            squares = jax.tree.map(lambda s, g: 0.999 * s + 0.001 * g * g, squares, gradient)
            update = lambda p, m, s: p - 1e-3 * m / (jnp.sqrt(s) + 1e-8)
            return (jax.tree.map(update, parameters, means, squares), means, squares), value

        return lax.scan(step, (parameters, zeros, zeros), None, 20)[1]

    return train, parameters, normal(1024, 8).astype(jnp.float32), normal(1024, 1).astype(jnp.float32)


def marginal_likelihood(logarithms, positions, values):
    """Of a Gaussian process."""
    length, variance, noise = jnp.exp(logarithms)
    squared_distances = jnp.sum((positions[:, None] - positions) ** 2, -1)
    covariance = variance * jnp.exp(-0.5 * squared_distances / length**2) + noise * jnp.eye(len(positions))
    factor = jnp.linalg.cholesky(covariance)
    weights = jax.scipy.linalg.cho_solve((factor, True), values)
    return 0.5 * values @ weights + jnp.sum(jnp.log(jnp.diag(factor)))


def hamiltonian_monte_carlo(key, start):
    """A Markov chain of 100 samples."""
    log_density = lambda x: -0.5 * jnp.sum(x**2) - 0.1 * jnp.sum((x[1:] - x[:-1] ** 2) ** 2)
    force = jax.grad(log_density)

    def sample(x, key):
        momentum_key, acceptance_key = jax.random.split(key)
        momentum = jax.random.normal(momentum_key, x.shape)

        def leapfrog(state, _):
            y, p = state
            p = p + 0.05 * force(y)
            y = y + 0.1 * p
            return (y, p + 0.05 * force(y)), None

        (proposal, final), _ = lax.scan(leapfrog, (x, momentum), None, 10)
        change = log_density(proposal) - log_density(x) - 0.5 * (final @ final - momentum @ momentum)
        x = jnp.where(jnp.log(jax.random.uniform(acceptance_key)) < change, proposal, x)
        return x, x[0]

    return lax.scan(sample, start, jax.random.split(key, 100))[1].mean()


def kalman_filter(measurements):
    """The likelihood of a time series."""
    transition, observation = jnp.array([[1, 0.1], [0, 1]]), jnp.array([[1.0, 0]])

    def step(state, measurement):
        mean, covariance = state
        mean, covariance = transition @ mean, transition @ covariance @ transition.T + 0.01 * jnp.eye(2)
        variance = observation @ covariance @ observation.T + 0.1
        gain, error = covariance @ observation.T / variance, measurement - observation @ mean
        likelihood = -0.5 * (error[0] ** 2 / variance[0, 0] + jnp.log(variance[0, 0]))
        return (mean + gain @ error, (jnp.eye(2) - gain @ observation) @ covariance), likelihood

    return lax.scan(step, (jnp.zeros(2), jnp.eye(2)), measurements)[1].sum()


def particle_filter(key, measurements):
    def step(particles, inputs):
        key, measurement = inputs
        noise_key, resampling_key = jax.random.split(key)
        particles = 0.9 * particles + jax.random.normal(noise_key, particles.shape)
        weights = jax.nn.softmax(-0.5 * (measurement - particles) ** 2)
        quantiles = (jnp.arange(particles.size) + jax.random.uniform(resampling_key)) / particles.size
        selected = jnp.searchsorted(jnp.cumsum(weights), quantiles)
        return particles[jnp.clip(selected, 0, particles.size - 1)], jnp.sum(weights * particles)

    return lax.scan(step, jnp.zeros(20_000), (jax.random.split(key, measurements.size), measurements))[1]


def logistic_regression(features, classes):
    """Newton's method."""

    def step(_, coefficients):
        probabilities = jax.nn.sigmoid(features @ coefficients)
        gradient = features.T @ (probabilities - classes)
        hessian = (features.T * (probabilities * (1 - probabilities))) @ features + 1e-3 * jnp.eye(features.shape[1])
        return coefficients - jnp.linalg.solve(hessian, gradient)

    return lax.fori_loop(0, 8, step, jnp.zeros(features.shape[1]))


def kernel_density(samples, grid):
    return jnp.exp(-0.5 * ((grid[:, None] - samples) / 0.1) ** 2).sum(1)


def k_means(points):
    def step(_, centers):
        nearest = jnp.argmin(((points[:, None] - centers) ** 2).sum(-1), 1)
        counts = jnp.bincount(nearest, length=len(centers))
        return jax.ops.segment_sum(points, nearest, len(centers)) / jnp.maximum(1, counts)[:, None]

    return lax.fori_loop(0, 10, step, points[:16])


def bootstrap(key, samples):
    """Standard deviation of the mean."""
    resampled_mean = lambda key: jnp.mean(samples[jax.random.randint(key, samples.shape, 0, samples.size)])
    return jnp.std(jax.vmap(resampled_mean)(jax.random.split(key, 1000)))


# -- physics --------------------------------------------------------------------------------


def poisson_equation(charges):
    """Conjugate gradients."""

    def laplacian(u):
        padded = jnp.pad(u, 1)
        return 4 * u - padded[2:, 1:-1] - padded[:-2, 1:-1] - padded[1:-1, 2:] - padded[1:-1, :-2]

    return jax.scipy.sparse.linalg.cg(laplacian, charges, maxiter=100, tol=1e-12)[0]


def burgers_equation(start):
    """The method of lines with periodic boundaries."""

    def field(t, u, args):
        left, right = jnp.roll(u, 1), jnp.roll(u, -1)
        return -u * (right - left) * 50 + 0.05 * (right - 2 * u + left) * 2500

    return diffrax.diffeqsolve(
        diffrax.ODETerm(field), diffrax.Tsit5(), 0, 0.05, 1e-4, start, max_steps=100_000
    ).ys  # fmt: skip


def n_body(positions, velocities):
    def acceleration(x):
        distances = x - x[:, None]
        return jnp.sum(distances * (jnp.sum(distances**2, -1, keepdims=True) + 1e-2) ** -1.5, 1) / len(x)

    def step(_, state):
        x, v = state
        v = v + 1e-3 * acceleration(x)
        return x + 1e-3 * v, v

    return lax.fori_loop(0, 20, step, (positions, velocities))


def ising_model(key, spins):
    rows, columns = jnp.indices(spins.shape)
    color = (rows + columns) % 2

    def sweep(spins, key):
        for selected, half_key in enumerate(jax.random.split(key)):
            neighbors = sum(jnp.roll(spins, shift, axis) for axis in (0, 1) for shift in (1, -1))
            is_flipped = jax.random.uniform(half_key, spins.shape) < jnp.exp(-0.88 * spins * neighbors)
            spins = jnp.where((color == selected) & is_flipped, -spins, spins)
        return spins, spins.mean()

    return lax.scan(sweep, spins, jax.random.split(key, 20))


def navier_stokes_equations(vorticity):
    """A spectral method for two dimensions."""
    size = len(vorticity)
    frequencies = jnp.fft.fftfreq(size, 1 / size)
    kx, ky = frequencies[:, None], frequencies[: size // 2 + 1]
    squares = kx**2 + ky**2
    inverse = jnp.where(squares == 0, 0, 1 / jnp.where(squares == 0, 1, squares))
    transform, inverted = jnp.fft.rfft2, jnp.fft.irfft2

    def step(_, w):
        stream = w * inverse
        advection = inverted(1j * ky * stream) * inverted(1j * kx * w)
        advection -= inverted(1j * kx * stream) * inverted(1j * ky * w)
        return (w - 1e-3 * transform(advection)) / (1 + 1e-6 * squares)

    return inverted(lax.fori_loop(0, 10, step, transform(vorticity)))


# -- other numerical methods ----------------------------------------------------------------


def loss_of_predators_and_prey(rates, start):
    """Solves the Lotka-Volterra equations with adaptive time steps."""

    def field(t, y, rates):
        return jnp.stack([rates[0] * y[0] - rates[1] * y[0] * y[1], rates[2] * y[0] * y[1] - rates[3] * y[1]])

    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(field), diffrax.Tsit5(), 0, 10, 0.1, start, rates,
        saveat=diffrax.SaveAt(ts=jnp.linspace(0, 10, 20)),
        stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-6),
    )  # fmt: skip
    return jnp.sum(solution.ys**2)


def shortest_paths(costs):
    """Dynamic programming, row by row."""

    def step(best, row):
        best = row + jnp.minimum(best, jnp.minimum(jnp.roll(best, 1), jnp.roll(best, -1)))
        return best, best

    return lax.scan(step, costs[0], costs[1:])[0]


def tridiagonal_system(diagonal, right_side):
    others = -jnp.ones(diagonal.size - 1)
    return lineax.linear_solve(lineax.TridiagonalLinearOperator(diagonal, others, others), right_side).value


def root(constant):
    solver = optimistix.Newton(rtol=1e-10, atol=1e-10)
    return optimistix.root_find(lambda x, c: x**3 + x - c, solver, jnp.array(1.0), constant).value


# -- small systems --------------------------------------------------------------------------


def runge_kutta(derivative, state):
    """1000 steps of the classical method."""

    def step(state, _):
        k1 = derivative(state)
        k2 = derivative(state + 0.005 * k1)
        k3 = derivative(state + 0.005 * k2)
        k4 = derivative(state + 0.01 * k3)
        return state + 0.01 / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

    return lax.scan(step, state, None, 1000)[0]


def lorenz_system(state):
    x, y, z = state
    return jnp.stack([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])


def rigid_body(state):
    """Free rotation: a quaternion for the orientation, and the angular velocity."""
    (a, b, c, d), (x, y, z) = state[:4], state[4:]
    orientation = 0.5 * jnp.stack(
        [-b * x - c * y - d * z, a * x + c * z - d * y, a * y - b * z + d * x, a * z + b * y - c * x]
    )
    return jnp.concatenate([orientation, jnp.stack([-0.3 * y * z, 0.2 * x * z, 0.1 * x * y])])


def newton_regression(features, labels):
    """Logistic regression with six coefficients: ten steps with the exact Hessian."""

    def loss(coefficients):
        logits = features @ coefficients
        return jnp.sum(jax.nn.softplus(logits) - labels * logits) + coefficients @ coefficients

    def step(coefficients, _):
        return coefficients - jnp.linalg.solve(jax.hessian(loss)(coefficients), jax.grad(loss)(coefficients)), None

    return lax.scan(step, jnp.zeros(features.shape[1]), None, 10)[0]


# -- gas dynamics ---------------------------------------------------------------------------


def euler_equations(state):
    """Ten steps for a gas on a periodic grid: limited slopes and Rusanov fluxes for density, momenta and energy."""

    def interface_fluxes(state, direction):
        axis = 1 + direction
        slope = state - jnp.roll(state, 1, axis)
        next_slope = jnp.roll(slope, -1, axis)
        limited = jnp.where(
            slope * next_slope > 0, jnp.sign(slope) * jnp.minimum(jnp.abs(slope), jnp.abs(next_slope)), 0
        )
        sides = state + 0.5 * limited, jnp.roll(state - 0.5 * limited, -1, axis)
        fluxes, speeds = [], []
        for density, *momenta, energy in sides:
            velocity = momenta[direction] / density
            pressure = 0.4 * (energy - 0.5 * (momenta[0] ** 2 + momenta[1] ** 2) / density)
            fluxes.append(velocity * jnp.stack([density, *momenta, energy + pressure]))
            fluxes[-1] = fluxes[-1].at[1 + direction].add(pressure)
            speeds.append(jnp.abs(velocity) + jnp.sqrt(1.4 * pressure / density))
        return 0.5 * (fluxes[0] + fluxes[1] - jnp.maximum(*speeds) * (sides[1] - sides[0]))

    def divergence(state, direction):
        fluxes = interface_fluxes(state, direction)
        return fluxes - jnp.roll(fluxes, 1, 1 + direction)

    def step(state, _):
        return state - 0.05 * (divergence(state, 0) + divergence(state, 1)), None

    return lax.scan(step, state, None, 10)[0]


def gas(size):
    """Density, momenta and energy with a smooth disturbance."""
    x, y = jnp.meshgrid(*[jnp.linspace(0, 2 * jnp.pi, size, endpoint=False)] * 2, indexing="ij")
    return jnp.stack([1 + 0.2 * jnp.sin(x), 0.1 * jnp.cos(y), 0.1 * jnp.sin(x + y), 2.5 + 0.1 * jnp.cos(x)])


def programs():
    matrices = [normal(32, 32).astype(jnp.float32) / 6 for _ in range(4)]
    texts = normal(16, 64, 32).astype(jnp.float32)
    positive = lambda *shape: jnp.asarray(RANDOM.uniform(0.5, 1.5, shape))
    return {
        "attention layer": (attention, matrices, texts),
        "attention layer, gradient": (jax.grad(lambda *x: jnp.sum(attention(*x) ** 2)), matrices, texts),
        "Equinox, 20 training steps": equinox_training(),
        "Gaussian process, gradient": (
            jax.value_and_grad(marginal_likelihood), jnp.zeros(3), normal(400, 3), normal(400),
        ),
        "Hamiltonian Monte Carlo, 1000 chains": (
            jax.vmap(hamiltonian_monte_carlo), jax.random.split(KEY, 1000), normal(1000, 10),
        ),
        "Kalman filter, 1000 time series": (jax.vmap(kalman_filter), normal(1000, 200)),
        "Kalman filter, gradient": (jax.grad(lambda x: jax.vmap(kalman_filter)(x).sum()), normal(1000, 200)),
        "particle filter, 20,000 particles": (particle_filter, KEY, normal(50)),
        "logistic regression, 20,000 x 20": (
            logistic_regression, normal(20_000, 20), jnp.asarray(RANDOM.integers(0, 2, 20_000) * 1.0),
        ),
        "kernel density, 5000 samples": (kernel_density, normal(5000), jnp.linspace(-3, 3, 500)),
        "k-means, 20,000 points": (k_means, normal(20_000, 4)),
        "bootstrap, 1000 times": (bootstrap, KEY, normal(2000)),
        "conjugate gradients, 500 x 500": (poisson_equation, normal(500, 500)),
        "Burgers' equation, 1000 points": (burgers_equation, jnp.sin(jnp.linspace(0, 6.28, 1000))),
        "gravity, 500 bodies": (n_body, normal(500, 3), normal(500, 3)),
        "Ising model, 512 x 512": (ising_model, KEY, jnp.where(normal(512, 512) > 0, 1.0, -1.0)),
        "Navier-Stokes, 256 x 256": (navier_stokes_equations, normal(256, 256)),
        "Diffrax, 200 gradients": (jax.vmap(jax.grad(loss_of_predators_and_prey)), positive(200, 4), positive(200, 2)),
        "dynamic programming, 500 x 2000": (shortest_paths, jnp.abs(normal(500, 2000))),
        "Lineax, 1000 tridiagonal systems": (
            jax.vmap(tridiagonal_system), 3 + jnp.abs(normal(1000, 100)), normal(1000, 100),
        ),
        "Optimistix, 10,000 roots": (jax.vmap(root), normal(10_000)),
        "Lorenz system, 1000 trajectories": (jax.vmap(lambda s: runge_kutta(lorenz_system, s)), normal(1000, 3)),
        "rigid bodies, 1000 rotations": (jax.vmap(lambda s: runge_kutta(rigid_body, s)), normal(1000, 7)),
        "Newton's method, 1000 regressions": (
            jax.vmap(newton_regression), normal(1000, 50, 6), jnp.where(normal(1000, 50) > 0, 1.0, 0.0),
        ),
        "gas dynamics, 256 x 256": (euler_equations, gas(256)),
    }  # fmt: skip
