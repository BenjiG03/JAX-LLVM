"""Finite element problems of JAX-FEM whose element kernels are compiled by jax_llvm."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, assert_trees_match, xla

pytest.importorskip("jax_fem")
from finite_element_problems import hyperelasticity, poisson  # noqa: E402
from jax_fem.solver import ad_wrapper, solver  # noqa: E402

DIRECT_SOLVER = {"spsolve_solver": {}}


def compiled_by_both(compute):
    """The results of JAX-LLVM and XLA; the library compiles its functions when it needs them."""
    jax.clear_caches()
    ours = compute()
    jax.clear_caches()
    with xla():
        return ours, compute()


@pytest.mark.parametrize("create", [poisson, hyperelasticity])
def test_solutions(create):
    ours, theirs = compiled_by_both(lambda: solver(create(), DIRECT_SOLVER))
    assert_trees_match(ours, theirs, 1e-8)
    assert float(jnp.max(jnp.abs(theirs[0]))) > 1e-2


@pytest.mark.parametrize("create", [poisson, hyperelasticity])
def test_residual_of_whole_mesh(create):
    problem = create()
    unknowns = 0.05 * np.random.default_rng(0).normal(size=(problem.fes[0].num_total_nodes, problem.fes[0].vec))

    def residual(unknowns):
        return problem.compute_residual([unknowns])[0]

    for function in (
        residual,
        lambda u: jax.jvp(residual, (u,), (jnp.ones_like(u),)),
        jax.grad(lambda u: jnp.sum(residual(u) ** 2)),
    ):
        assert_matches_jax(function, unknowns, tolerance=1e-9)


def test_parameter_gradient():
    def gradient():
        problem = hyperelasticity()
        solve = ad_wrapper(problem, DIRECT_SOLVER, DIRECT_SOLVER)
        return jax.grad(lambda stiffness: jnp.sum(solve(stiffness)[0] ** 2))(problem.internal_vars[0])

    assert_trees_match(*compiled_by_both(gradient), 1e-8)
