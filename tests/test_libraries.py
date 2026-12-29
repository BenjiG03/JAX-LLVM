"""Programs built with Equinox, Lineax, Optimistix and Diffrax."""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax
import numpy as np
import optimistix
import pytest
from comparison import assert_matches_jax, assert_trees_match, jit, xla

KEY = jax.random.key(0)


def filter_jit(function):
    """Every program is compiled anew, see ``comparison.jit``."""
    return eqx.filter_jit(lambda *args: function(*args))


def assert_filtered_match(function, *args, tolerance=1e-8):
    with xla():
        expected = filter_jit(function)(*args)
    assert_trees_match(filter_jit(function)(*args), expected, tolerance)


# -- equinox ------------------------------------------------------------------------

LAYERS = {
    "mlp": (lambda key: eqx.nn.MLP(4, 3, 16, 2, key=key), (4,)),
    "conv1d": (lambda key: eqx.nn.Conv1d(2, 3, 3, padding=1, key=key), (2, 9)),
    "conv2d": (lambda key: eqx.nn.Conv2d(2, 3, 3, stride=2, key=key), (2, 9, 9)),
    "conv_transpose": (lambda key: eqx.nn.ConvTranspose2d(2, 3, 3, stride=2, key=key), (2, 5, 5)),
    "layer_norm": (lambda key: eqx.nn.LayerNorm(6), (6,)),
    "group_norm": (lambda key: eqx.nn.GroupNorm(2, 4), (4, 5)),
    "max_pool": (lambda key: eqx.nn.MaxPool2d(2, 2), (2, 6, 6)),
    "avg_pool": (lambda key: eqx.nn.AvgPool2d(3, 1), (2, 6, 6)),
    "adaptive_pool": (lambda key: eqx.nn.AdaptiveAvgPool1d(3), (2, 7)),
}


@pytest.mark.parametrize("name", LAYERS)
def test_layers(name):
    create, shape = LAYERS[name]
    layer = create(KEY)
    x = jax.random.normal(jax.random.key(1), shape)
    assert_filtered_match(lambda layer, x: layer(x), layer, x)
    assert_filtered_match(lambda layer, x: jax.vmap(layer)(jnp.stack([x, 2 * x])), layer, x)
    assert_filtered_match(eqx.filter_value_and_grad(lambda layer, x: jnp.sum(layer(x) ** 2)), layer, x)


def test_recurrent_and_attention():
    gru, lstm = eqx.nn.GRUCell(3, 5, key=KEY), eqx.nn.LSTMCell(3, 5, key=KEY)
    attention = eqx.nn.MultiheadAttention(2, 6, key=KEY)
    embedding = eqx.nn.Embedding(10, 6, key=KEY)

    def program(models, xs):
        gru, lstm, attention, embedding = models
        state = jax.lax.scan(lambda h, x: (gru(x, h), None), jnp.zeros(5), xs)[0]
        lstm_state = jax.lax.scan(lambda h, x: (lstm(x, h), None), (jnp.zeros(5), jnp.zeros(5)), xs)[0]
        tokens = jax.vmap(embedding)(jnp.array([1, 4, 7]))
        return state, lstm_state, attention(tokens, tokens, tokens, mask=jnp.tril(jnp.ones((3, 3), bool)))

    assert_filtered_match(program, (gru, lstm, attention, embedding), jax.random.normal(KEY, (7, 3)))


def test_training_step():
    model = eqx.nn.MLP(2, 1, 8, 2, activation=jax.nn.gelu, key=KEY)
    xs, ys = jax.random.normal(KEY, (32, 2)), jnp.ones((32, 1))

    def step(model, xs, ys):
        loss, gradients = eqx.filter_value_and_grad(lambda m: jnp.mean((jax.vmap(m)(xs) - ys) ** 2))(model)
        return eqx.apply_updates(model, jax.tree.map(lambda g: -0.1 * g, gradients)), loss

    compiled, reference = filter_jit(step), filter_jit(step)
    ours, theirs = model, model
    for _ in range(3):
        ours, our_loss = compiled(ours, xs, ys)
        with xla():
            theirs, their_loss = reference(theirs, xs, ys)
    np.testing.assert_allclose(our_loss, their_loss, rtol=1e-6)


def test_error_if():
    def program(x):
        return eqx.error_if(x, x < 0, "must be positive") * 2

    assert_matches_jax(program, 2.0)
    with pytest.raises(Exception, match="must be positive"):
        jit(program)(-2.0)


@pytest.mark.parametrize("kind", ["lax", "checkpointed", "bounded"])
def test_equinox_loops(kind):
    def program(x):
        def body(state):
            i, y, history = state
            return i + 1, jnp.sin(y) + 0.1, history.at[i].set(y[0])

        state = (0, x, jnp.zeros(8))
        return eqx.internal.while_loop(lambda s: s[0] < 6, body, state, max_steps=8, kind=kind)

    assert_matches_jax(program, jnp.arange(3.0))
    if kind != "lax":
        assert_matches_jax(jax.grad(lambda x: jnp.sum(program(x)[1])), jnp.arange(3.0))


# -- lineax --------------------------------------------------------------------------------

SOLVERS = {
    "lu": lambda: lineax.LU(),
    "qr": lambda: lineax.QR(),
    "svd": lambda: lineax.SVD(),
    "auto": lambda: lineax.AutoLinearSolver(well_posed=True),
    "gmres": lambda: lineax.GMRES(rtol=1e-10, atol=1e-10),
    "bicgstab": lambda: lineax.BiCGStab(rtol=1e-10, atol=1e-10),
}


@pytest.mark.parametrize("name", SOLVERS)
def test_linear_solvers(name):
    matrix = jax.random.normal(KEY, (5, 5)) + 5 * jnp.eye(5)
    vector = jnp.arange(5.0)

    def solve(matrix, vector):
        return lineax.linear_solve(lineax.MatrixLinearOperator(matrix), vector, solver=SOLVERS[name]()).value

    assert_matches_jax(solve, matrix, vector, tolerance=1e-7)
    assert_matches_jax(jax.grad(lambda m, v: jnp.sum(solve(m, v))), matrix, vector, tolerance=1e-6)


def test_structured_linear_solvers():
    matrix = jax.random.normal(KEY, (5, 5))
    spd = matrix @ matrix.T + 3 * jnp.eye(5)
    vector = jnp.arange(5.0)

    def program(spd, vector):
        positive = lineax.MatrixLinearOperator(spd, lineax.positive_semidefinite_tag)
        tridiagonal = lineax.TridiagonalLinearOperator(jnp.diag(spd), jnp.diag(spd, -1), jnp.diag(spd, 1))
        function = lineax.FunctionLinearOperator(
            lambda v: spd @ v, jax.eval_shape(lambda: vector), lineax.positive_semidefinite_tag
        )
        return (
            lineax.linear_solve(positive, vector, lineax.Cholesky()).value,
            lineax.linear_solve(positive, vector, lineax.CG(1e-10, 1e-10)).value,
            lineax.linear_solve(tridiagonal, vector, lineax.Tridiagonal()).value,
            lineax.linear_solve(lineax.DiagonalLinearOperator(jnp.diag(spd)), vector).value,
            lineax.linear_solve(function, vector, lineax.CG(1e-10, 1e-10)).value,
            lineax.linear_solve(lineax.MatrixLinearOperator(jnp.tril(spd), lineax.lower_triangular_tag), vector).value,
        )

    assert_matches_jax(program, spd, vector, tolerance=1e-7)


def test_least_squares():
    matrix = jax.random.normal(KEY, (8, 3))

    def program(matrix):
        operator = lineax.MatrixLinearOperator(matrix)
        return [
            lineax.linear_solve(operator, jnp.arange(8.0), solver).value
            for solver in (lineax.QR(), lineax.SVD(), lineax.LSMR(1e-10, 1e-10), lineax.Normal(lineax.CG(1e-10, 1e-10)))
        ]

    assert_matches_jax(program, matrix, tolerance=1e-6)


# -- optimistix -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Newton", "Chord", "Dogleg", "LevenbergMarquardt", "GaussNewton"])
def test_root_finding(name):
    solver = getattr(optimistix, name)(rtol=1e-10, atol=1e-10)

    def program(y0):
        def residual(y, a):
            return jnp.array([y[0] ** 2 + y[1] - a, jnp.exp(y[0]) - y[1]])

        return optimistix.root_find(residual, solver, y0, args=3.0, throw=False).value

    assert_matches_jax(program, jnp.array([1.0, 2.0]), tolerance=1e-7)


def test_scalar_root_finding():
    def program(a):
        bisection = optimistix.root_find(
            lambda x, a: x**3 - a, optimistix.Bisection(1e-10, 1e-10), 1.0, args=a, options={"lower": 0.0, "upper": 5.0}
        )
        fixed_point = optimistix.fixed_point(
            lambda x, a: jnp.cos(x) * a, optimistix.FixedPointIteration(1e-10, 1e-10), 0.5, args=0.9
        )
        return bisection.value, fixed_point.value

    assert_matches_jax(program, 7.0, tolerance=1e-8)
    assert_matches_jax(jax.grad(lambda a: program(a)[0]), 7.0, tolerance=1e-6)


@pytest.mark.parametrize("name", ["BFGS", "NonlinearCG", "NelderMead", "GradientDescent", "LBFGS"])
def test_minimization(name):
    constructor = getattr(optimistix, name, None)
    if constructor is None:
        pytest.skip("not available in this version of Optimistix")
    solver = constructor(0.02, 1e-8, 1e-8) if name == "GradientDescent" else constructor(rtol=1e-8, atol=1e-8)

    def program(y0):
        objective = lambda y, args: jnp.sum((y - jnp.array([1.0, -2.0])) ** 2) + 0.3 * y[0] ** 4  # noqa: E731
        return optimistix.minimise(objective, solver, y0, max_steps=2000, throw=False).value

    assert_matches_jax(program, jnp.array([0.5, 0.5]), tolerance=1e-5)


def test_curve_fitting():
    times = jnp.linspace(0.0, 2.0, 20)
    data = 2.5 * jnp.exp(-1.3 * times)

    def program(parameters):
        residuals = lambda p, _: p[0] * jnp.exp(-p[1] * times) - data  # noqa: E731
        return optimistix.least_squares(residuals, optimistix.LevenbergMarquardt(1e-8, 1e-8), parameters).value

    assert_matches_jax(program, jnp.array([1.0, 1.0]), tolerance=1e-6)


# -- diffrax --------------------------------------------------------------------------------------

EXPLICIT = ["Euler", "Heun", "Midpoint", "Ralston", "Bosh3", "Tsit5", "Dopri5", "Dopri8"]
IMPLICIT = ["ImplicitEuler", "Kvaerno3", "Kvaerno5", "Sil3"]


def pendulum(t, y, damping):
    return jnp.array([y[1], -jnp.sin(y[0]) - damping * y[1]])


@pytest.mark.parametrize("name", EXPLICIT + IMPLICIT)
def test_ode_solvers(name):
    is_adaptive = name != "Euler"

    def solve(y0, damping):
        controller = diffrax.PIDController(rtol=1e-7, atol=1e-9) if is_adaptive else diffrax.ConstantStepSize()
        term = diffrax.ODETerm(pendulum)
        if name == "Sil3":  # treats one part explicitly and the other implicitly
            term = diffrax.MultiTerm(term, diffrax.ODETerm(lambda t, y, args: -0.5 * y))
        solution = diffrax.diffeqsolve(
            term, getattr(diffrax, name)(), 0.0, 2.0, 0.01, y0, args=damping,
            saveat=diffrax.SaveAt(ts=jnp.linspace(0.0, 2.0, 7)), stepsize_controller=controller, max_steps=20000,
        )  # fmt: skip
        return solution.ts, solution.ys, solution.stats["num_steps"]

    assert_matches_jax(solve, jnp.array([1.0, 0.0]), 0.1, tolerance=1e-6)


def test_ode_options():
    def solve(y0):
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(pendulum), diffrax.Tsit5(), 0.0, 3.0, None, y0, args=0.1,
            saveat=diffrax.SaveAt(steps=True, t1=True, dense=True), stepsize_controller=diffrax.PIDController(1e-5, 1e-7), max_steps=256,
        )  # fmt: skip
        return solution.ys, solution.evaluate(1.234), solution.stats

    assert_matches_jax(solve, jnp.array([1.0, 0.0]), tolerance=1e-7)


def test_ode_event():
    def solve(y0):
        event = diffrax.Event(lambda t, y, args, **kwargs: y[0], optimistix.Newton(1e-8, 1e-8))
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(pendulum), diffrax.Tsit5(), 0.0, 10.0, 0.01, y0, args=0.0, event=event,
            stepsize_controller=diffrax.PIDController(1e-7, 1e-9),
        )  # fmt: skip
        return solution.ts, solution.ys

    assert_matches_jax(solve, jnp.array([1.0, 0.0]), tolerance=1e-6)


@pytest.mark.parametrize("adjoint", ["RecursiveCheckpointAdjoint", "BacksolveAdjoint", "ForwardMode"])
def test_ode_derivatives(adjoint):
    def final_angle(y0):
        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(pendulum), diffrax.Tsit5(), 0.0, 1.0, 0.05, y0, args=0.1,
            stepsize_controller=diffrax.PIDController(1e-7, 1e-9), adjoint=getattr(diffrax, adjoint)(), max_steps=1000,
        )  # fmt: skip
        return solution.ys[-1, 0]

    transform = jax.jacfwd if adjoint == "ForwardMode" else jax.grad
    assert_matches_jax(transform(final_angle), jnp.array([1.0, 0.0]), tolerance=1e-6)


def test_batched_ode():
    def solve(y0):
        return diffrax.diffeqsolve(
            diffrax.ODETerm(pendulum), diffrax.Dopri5(), 0.0, 2.0, 0.1, y0, args=0.1,
            stepsize_controller=diffrax.PIDController(1e-6, 1e-8),
        ).ys  # fmt: skip

    assert_matches_jax(jax.vmap(solve), jax.random.normal(KEY, (6, 2)), tolerance=1e-7)


def test_sde():
    def solve(y0, key):
        path = diffrax.VirtualBrownianTree(0.0, 1.0, tol=1e-3, shape=(), key=key)
        terms = diffrax.MultiTerm(
            diffrax.ODETerm(lambda t, y, args: -y), diffrax.ControlTerm(lambda t, y, args: 0.1 * y, path)
        )
        return diffrax.diffeqsolve(
            terms, diffrax.EulerHeun(), 0.0, 1.0, 0.01, y0, saveat=diffrax.SaveAt(ts=jnp.linspace(0, 1, 5))
        ).ys

    assert_matches_jax(solve, 1.0, KEY, tolerance=1e-8)


def test_neural_ode():
    network = eqx.nn.MLP(2, 2, 16, 2, activation=jnp.tanh, key=KEY)

    def loss(network, y0s):
        def solve(y0):
            return diffrax.diffeqsolve(
                diffrax.ODETerm(lambda t, y, args: network(y)), diffrax.Tsit5(), 0.0, 1.0, 0.1, y0
            ).ys

        return jnp.mean(jax.vmap(solve)(y0s) ** 2)

    assert_filtered_match(eqx.filter_value_and_grad(loss), network, jax.random.normal(KEY, (4, 2)), tolerance=1e-6)
