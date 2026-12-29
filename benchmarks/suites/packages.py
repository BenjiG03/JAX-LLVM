"""Popular packages that are based on JAX.

The packages are listed in the group ``benchmark`` of ``pyproject.toml``.
"""

import tempfile

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

RANDOM = np.random.default_rng(0)
KEY = jax.random.key(0)


def normal(*shape):
    return jnp.asarray(RANDOM.normal(size=shape))


# -- JAX-Fluids: one time step of a compressible flow ---------------------------------------------------


def fluid(cells: tuple[int, ...], boundary: str, **initial_condition):
    """The usual scheme for flows with shocks: WENO reconstruction, HLLC fluxes and three Runge-Kutta stages."""
    from jaxfluids import InitializationManager, InputManager, SimulationManager
    from jaxfluids.data_types.buffers import ControlFlowParameters
    from jaxfluids.data_types.ml_buffers import CallablesSetup, ParametersSetup

    is_viscous = len(cells) == 3
    sizes = dict(zip("xyz", [*cells, 1, 1]))
    sides = {"x": ("east", "west"), "y": ("north", "south"), "z": ("top", "bottom")}
    gas = {"equation_of_state": {"model": "IdealGas", "specific_heat_ratio": 1.4, "specific_gas_constant": 1.0}}
    if is_viscous:
        gas["transport"] = {
            "dynamic_viscosity": {"model": "CUSTOM", "value": 1e-3},
            "bulk_viscosity": 0.0,
            "thermal_conductivity": {"model": "PRANDTL", "prandtl_number": 0.71},
        }
    case = {
        "general": {"case_name": "flow", "end_time": 1.0, "save_dt": 1.0, "save_path": tempfile.mkdtemp()},
        "domain": {axis: {"cells": size, "range": [0.0, 1.0]} for axis, size in sizes.items()},
        "boundary_conditions": {
            side: {"type": boundary if sizes[axis] > 1 else "INACTIVE"} for axis in sizes for side in sides[axis]
        },
        "initial_condition": {"v": 0.0, "w": 0.0, **initial_condition},
        "material_properties": gas,
        "nondimensionalization_parameters": {
            f"{quantity}_reference": 1.0 for quantity in ("density", "length", "velocity", "temperature")
        },
        "output": {"primitives": ["density"]},
    }
    numerical_setup = {
        "conservatives": {
            "halo_cells": 4,
            "time_integration": {"integrator": "RK3", "CFL": 0.5},
            "convective_fluxes": {
                "convective_solver": "GODUNOV",
                "godunov": {
                    "riemann_solver": "HLLC",
                    "signal_speed": "EINFELDT",
                    "reconstruction_stencil": "WENO5-Z",
                    "reconstruction_variable": "CHAR-PRIMITIVE",
                },
            },
            "dissipative_fluxes": {
                "reconstruction_stencil": "CENTRAL4",
                "derivative_stencil_center": "CENTRAL4",
                "derivative_stencil_face": "CENTRAL4",
            },
        },
        "active_physics": {
            "is_convective_flux": True, "is_viscous_flux": is_viscous, "is_heat_flux": is_viscous,
        },
        "precision": {"is_double_precision_compute": True, "is_double_precision_output": True},
        "output": {"derivative_stencil": "CENTRAL4"},
    }  # fmt: skip
    settings = InputManager(case, numerical_setup)
    simulation = SimulationManager(settings)

    def step(buffers):
        return simulation.do_integration_step(buffers, ControlFlowParameters(), ParametersSetup(), CallablesSetup())[0]

    return step, InitializationManager(settings).initialization()


def shock_tube():
    left = "lambda x: 1.0 * (x < 0.5) + {} * (x >= 0.5)"
    return fluid((1000,), "ZEROGRADIENT", rho=left.format(0.125), p=left.format(0.1), u=0.0)


def shock_and_bubble():
    """A flow in two dimensions with pressure waves in all directions."""
    pressure = "lambda x, y: 1.0 + 9.0 * ((x - 0.5)**2 + (y - 0.5)**2 < 0.04)"
    return fluid((256, 256), "ZEROGRADIENT", rho=1.0, p=pressure, u=0.0)


def vortices():
    """The Taylor-Green vortex, which decays to turbulence."""
    wave = "lambda x, y, z: {} * jnp.{}(6.283185307 * x) * jnp.{}(6.283185307 * y) * jnp.cos(6.283185307 * z)"
    return fluid(
        (64, 64, 64), "PERIODIC", rho=1.0, p=10.0, u=wave.format(1, "sin", "cos"), v=wave.format(-1, "cos", "sin")
    )


# -- sampling -----------------------------------------------------------------------------------------------


def numpyro_regression():
    """Four chains of the No-U-Turn sampler for a hierarchical model."""
    import numpyro
    from numpyro import distributions as dist
    from numpyro.infer import MCMC, NUTS

    def model(x, y):
        scale = numpyro.sample("scale", dist.HalfNormal(1.0))
        with numpyro.plate("features", x.shape[1]):
            weights = numpyro.sample("weights", dist.Normal(0.0, scale))
        numpyro.sample("y", dist.Bernoulli(logits=x @ weights), obs=y)

    def posterior(key, x, y):
        sampler = MCMC(
            NUTS(model), num_warmup=100, num_samples=100, num_chains=4, chain_method="vectorized", progress_bar=False
        )
        sampler.run(key, x, y)
        return sampler.get_samples()

    x = normal(1000, 10)
    return posterior, KEY, x, (x @ normal(10) + normal(1000) > 0).astype(float)


def blackjax_chains():
    """One hundred chains for a correlated distribution."""
    import blackjax

    factor = jnp.eye(10) + 0.3 * normal(10, 10)

    def log_density(position):
        return -0.5 * jnp.sum((factor @ position) ** 2) - 0.1 * jnp.sum(position**4)

    def chain(key, position):
        sampler = blackjax.nuts(log_density, step_size=0.2, inverse_mass_matrix=jnp.ones(10))

        def step(state, key):
            state, information = sampler.step(key, state)
            return state, (state.position, information.acceptance_rate)

        return lax.scan(step, sampler.init(position), jax.random.split(key, 100))[1]

    return jax.vmap(chain), jax.random.split(KEY, 100), normal(100, 10)


# -- networks ----------------------------------------------------------------------------------------------


def flax_network():
    """A training step of a small convolutional network for images of 28 x 28 pixels."""
    import optax
    from flax import linen as nn

    class Network(nn.Module):
        @nn.compact
        def __call__(self, images):
            x = images
            for features in (16, 32):
                x = nn.avg_pool(nn.relu(nn.Conv(features, (3, 3))(x)), (2, 2), strides=(2, 2))
            x = nn.relu(nn.Dense(128)(x.reshape(len(x), -1)))
            return nn.Dense(10)(x)

    network, optimizer = Network(), optax.adam(1e-3)
    images = normal(64, 28, 28, 1).astype(jnp.float32)
    labels = jnp.asarray(RANDOM.integers(0, 10, 64))
    parameters = network.init(KEY, images)

    def loss(parameters, images, labels):
        return optax.softmax_cross_entropy_with_integer_labels(network.apply(parameters, images), labels).mean()

    def step(parameters, state, images, labels):
        value, gradient = jax.value_and_grad(loss)(parameters, images, labels)
        updates, state = optimizer.update(gradient, state)
        return optax.apply_updates(parameters, updates), state, value

    return step, parameters, optimizer.init(parameters), images, labels


# -- mechanics ---------------------------------------------------------------------------------------------


def mujoco_humanoids():
    """One step of 128 robots with contacts, as in reinforcement learning."""
    import importlib.resources

    import mujoco
    from mujoco import mjx

    path = importlib.resources.files("mujoco.mjx") / "test_data" / "humanoid" / "humanoid.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.solver, model.opt.iterations, model.opt.ls_iterations = mujoco.mjtSolver.mjSOL_CG, 4, 4
    model = mjx.put_model(model)

    def step(joint_angles, velocities):
        data = mjx.make_data(model)
        positions = data.qpos.at[-len(joint_angles) :].set(joint_angles)
        data = mjx.step(model, data.replace(qpos=positions, qvel=velocities))
        return data.qpos, data.qvel

    joint_count = model.nv - 6  # the torso can move and rotate freely
    return jax.vmap(step), 0.1 * normal(128, joint_count), 0.1 * normal(128, model.nv)


def molecules():
    """Twenty steps for 4000 particles that attract and repel their neighbors."""
    from jax_md import energy, partition, simulate, space

    count, density = 4000, 0.8
    size = (count / density) ** (1 / 3)
    displacement, shift = space.periodic(size)
    neighbors_of, energy_of = energy.lennard_jones_neighbor_list(
        displacement, size, r_cutoff=2.5, dr_threshold=0.3, format=partition.OrderedSparse
    )
    initialize, advance = simulate.nve(energy_of, shift, 1e-3)
    points = np.stack(np.meshgrid(*[np.arange(16)] * 3), -1).reshape(-1, 3)[:count]
    positions = jnp.asarray(points * size / 16)
    neighbors = neighbors_of.allocate(positions)
    state = initialize(KEY, positions, 0.5, neighbor=neighbors)

    def run(state, neighbors):
        def step(_, variables):
            state, neighbors = variables
            neighbors = neighbors.update(state.position)
            return advance(state, neighbor=neighbors), neighbors

        return lax.fori_loop(0, 20, step, (state, neighbors))[0].position

    return run, state, neighbors


# -- other methods -----------------------------------------------------------------------------------------


def optimal_transport():
    """Sinkhorn's algorithm for two clouds of 1000 points."""
    from ott.geometry import pointcloud
    from ott.solvers import linear

    def distance(x, y):
        solution = linear.solve(pointcloud.PointCloud(x, y, epsilon=0.05), max_iterations=500)
        return solution.f, solution.g

    return distance, normal(1000, 3), normal(1000, 3) + 0.5


def time_series():
    """Gradient of the likelihood of a Gaussian process for 10,000 points in time."""
    import tinygp

    def loss(parameters, times, values):
        amplitude, scale, noise = jnp.exp(parameters)
        kernel = amplitude * tinygp.kernels.quasisep.Matern52(scale)
        return -tinygp.GaussianProcess(kernel, times, diag=noise).log_probability(values)

    times = jnp.sort(jnp.asarray(RANDOM.uniform(0, 100, 10_000)))
    return jax.value_and_grad(loss), jnp.zeros(3), times, jnp.sin(times) + 0.1 * normal(10_000)


def programs():
    return {
        "JAX-Fluids: shock tube, 1000 cells": shock_tube,
        "JAX-Fluids: explosion, 256 x 256 cells": shock_and_bubble,
        "JAX-Fluids: vortices, 64 x 64 x 64 cells": vortices,
        "NumPyro: regression, 4 chains": numpyro_regression,
        "BlackJAX: 100 chains": blackjax_chains,
        "Flax and Optax: convolutional network": flax_network,
        "MuJoCo MJX: 128 humanoids": mujoco_humanoids,
        "JAX MD: 4000 particles": molecules,
        "OTT: optimal transport of 1000 points": optimal_transport,
        "tinygp: time series, gradient": time_series,
    }
