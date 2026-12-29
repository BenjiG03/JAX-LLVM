"""Short programs built with Diffrax, Equinox and JAX-FEM, for which the call itself matters as well."""

import functools

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

KEY = jax.random.key(0)


def pendulum(t, y, damping):
    return jnp.array([y[1], -jnp.sin(y[0]) - damping * y[1]])


def solve_pendulum(solver):
    """Adaptive time steps; seven saved states."""

    def solve(y0):
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(pendulum), solver, 0.0, 2.0, 0.01, y0, args=0.1, max_steps=4096,
            saveat=diffrax.SaveAt(ts=jnp.linspace(0.0, 2.0, 7)), stepsize_controller=diffrax.PIDController(1e-7, 1e-9),
        )  # fmt: skip
        return solution.ys

    return solve


def neural_ode():
    """Loss and gradient of a neural ODE with 16 initial states."""
    parameters, static = eqx.partition(eqx.nn.MLP(2, 2, 32, 2, activation=jnp.tanh, key=KEY), eqx.is_array)

    def loss(parameters, initial_states):
        term = diffrax.ODETerm(lambda t, y, args: eqx.combine(parameters, static)(y))
        solve = lambda y0: diffrax.diffeqsolve(term, diffrax.Tsit5(), 0.0, 1.0, 0.1, y0).ys
        return jnp.mean(jax.vmap(solve)(initial_states) ** 2)

    return jax.value_and_grad(loss), parameters, jax.random.normal(KEY, (16, 2))


def finite_elements(name, gradient=False):
    import finite_element_problems

    problem = getattr(finite_element_problems, name)()
    space = problem.fes[0]
    displacement = 0.05 * np.random.default_rng(0).normal(size=(space.num_total_nodes, space.vec))
    residual = lambda u: problem.compute_residual([u])[0]
    return (jax.grad(lambda u: jnp.sum(residual(u) ** 2)) if gradient else residual), displacement


def programs():
    y0 = jnp.array([1.0, 0.0])
    explicit = solve_pendulum(diffrax.Tsit5())
    return {
        "ODE, Tsit5": (explicit, y0),
        "ODE, Tsit5, gradient": (jax.grad(lambda y: jnp.sum(explicit(y) ** 2)), y0),
        "ODE, Tsit5, batch of 32": (jax.vmap(explicit), jax.random.normal(KEY, (32, 2))),
        "ODE, Kvaerno5 (stiff)": (solve_pendulum(diffrax.Kvaerno5()), y0),
        "neural ODE, gradient": neural_ode(),
        "FEM, Poisson residual": functools.partial(finite_elements, "poisson"),
        "FEM, Poisson gradient": functools.partial(finite_elements, "poisson", gradient=True),
        "FEM, hyperelastic residual": functools.partial(finite_elements, "hyperelasticity"),
    }
