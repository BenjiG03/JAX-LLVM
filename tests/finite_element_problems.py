"""Problems for JAX-FEM, which tests and benchmarks share."""

import jax
import jax.numpy as jnp
from jax_fem import logger
from jax_fem.generate_mesh import Mesh, box_mesh, get_meshio_cell_type, rectangle_mesh
from jax_fem.problem import Problem

logger.setLevel("ERROR")


class NonlinearPoisson(Problem):
    """Heat conduction with a temperature dependent conductivity, a source and a boundary flux."""

    def get_tensor_map(self):
        return lambda temperature_gradient, *_: (1 + jnp.sum(temperature_gradient**2)) * temperature_gradient

    def get_mass_map(self):
        return lambda temperature, x, *_: jnp.array([-10 * jnp.exp(-jnp.sum((x - 0.5) ** 2) / 0.02)]) + temperature**3

    def get_surface_maps(self):
        return [lambda temperature, x: jnp.array([-jnp.sin(5.0 * x[0])])]


class HyperElasticity(Problem):
    """Compressible Neo-Hookean solid."""

    def get_tensor_map(self):
        def energy(deformation_gradient, stiffness):
            shear, bulk = stiffness / (2 * 1.3), stiffness / (3 * 0.4)
            determinant = jnp.linalg.det(deformation_gradient)
            first_invariant = determinant ** (-2.0 / 3.0) * jnp.trace(deformation_gradient.T @ deformation_gradient)
            return shear / 2 * (first_invariant - 3) + bulk / 2 * (determinant - 1) ** 2

        return lambda gradient, stiffness: jax.grad(energy)(gradient + jnp.eye(3), stiffness)

    def get_surface_maps(self):
        return [lambda displacement, x: jnp.array([0.0, 0.0, 0.2])]

    def set_params(self, stiffness):
        self.internal_vars = [stiffness]


def poisson():
    points = rectangle_mesh(Nx=12, Ny=12, domain_x=1.0, domain_y=1.0)
    mesh = Mesh(points.points, points.cells_dict[get_meshio_cell_type("QUAD4")])
    left, right = lambda p: jnp.isclose(p[0], 0.0, atol=1e-5), lambda p: jnp.isclose(p[0], 1.0, atol=1e-5)
    boundary_values = [[left, right], [0, 0], [lambda p: 0.0, lambda p: 0.1]]
    bottom = lambda p: jnp.isclose(p[1], 0.0, atol=1e-5)  # noqa: E731
    return NonlinearPoisson(
        mesh, vec=1, dim=2, ele_type="QUAD4", dirichlet_bc_info=boundary_values, location_fns=[bottom]
    )


def hyperelasticity(x_cells=4, y_cells=3, z_cells=3):
    points = box_mesh(Nx=x_cells, Ny=y_cells, Nz=z_cells, domain_x=1.0, domain_y=1.0, domain_z=1.0)
    mesh = Mesh(points.points, points.cells_dict["hexahedron"])
    left, right = lambda p: jnp.isclose(p[0], 0.0, atol=1e-5), lambda p: jnp.isclose(p[0], 1.0, atol=1e-5)
    zero = lambda p: 0.0  # noqa: E731
    boundary_values = [[left] * 3, [0, 1, 2], [zero] * 3]
    problem = HyperElasticity(
        mesh, vec=3, dim=3, ele_type="HEX8", dirichlet_bc_info=boundary_values, location_fns=[right]
    )
    problem.set_params(5.0 + jnp.ones((problem.fes[0].num_cells, problem.fes[0].num_quads)))
    return problem
