"""jax.scipy: special functions, statistics, signal processing, interpolation, ..."""

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest
from comparison import assert_matches_jax

RANDOM = np.random.default_rng(3)
REAL = RANDOM.normal(size=15) * 2
POSITIVE = np.abs(REAL) + 0.1
UNIT = 1 / (1 + np.exp(REAL))

SPECIAL_REAL = "erf erfc expit log_ndtr ndtr i0 i0e i1 i1e sinc dawsn erfcx fresnel sici expi".split()
SPECIAL_POSITIVE = "gammaln digamma gamma factorial entr exp1 k0 k0e k1 k1e loggamma spence".split()
SPECIAL_UNIT = "logit ndtri erfinv".split()


@pytest.mark.parametrize("name", SPECIAL_REAL + SPECIAL_POSITIVE + SPECIAL_UNIT)
def test_special_functions(name):
    function = getattr(jsp.special, name, None)
    if function is None:
        pytest.skip("not available in this version of JAX")
    argument = REAL if name in SPECIAL_REAL else POSITIVE if name in SPECIAL_POSITIVE else UNIT
    assert_matches_jax(function, argument, tolerance=1e-9)
    assert_matches_jax(function, argument.astype(np.float32), tolerance=1e-4)


def test_special_functions_of_two_arguments():
    special = jsp.special

    def program(a, x, u):
        return (
            special.betaln(a, x), special.gammainc(a, x), special.gammaincc(a, x), special.betainc(a, x, u), special.xlogy(x, a), special.xlog1py(x, a),
            special.rel_entr(a, x), special.kl_div(a, x), special.zeta(a + 1.1, x), special.polygamma(jnp.arange(15) % 4, x), special.poch(a, 2.0),
            special.beta(a, x), special.binom(a, x) if hasattr(special, "binom") else 0.0, special.multigammaln(a + 3, 3), special.hyp1f1(a, x, u),
        )  # fmt: skip

    assert_matches_jax(program, POSITIVE, POSITIVE[::-1].copy(), UNIT, tolerance=1e-7)


def test_special_values():
    x = np.array([0.0, -1.0, -2.5, 1e-10, 50.0, np.inf, np.nan])
    assert_matches_jax(
        lambda x: (jsp.special.gammaln(x), jsp.special.digamma(x), jsp.special.erfinv(x), jsp.special.erf(x)), x
    )
    x = np.array([-0.5, -1.0, -1.5, -7.25, -100.3, -1e5 - 0.5, 1e-300, 1.0, 2.0, 1e10, -np.inf, -0.0])
    if jax.__version_info__ < (0, 12, 1):
        x = x[:-1]  # XLA's digamma function has another limit
    assert_matches_jax(lambda x: (jsp.special.gammaln(x), jsp.special.digamma(x), jnp.exp(jsp.special.gammaln(x))), x)
    assert_matches_jax(
        jsp.special.erfinv, np.array([1 - 1e-16, 1 - 1e-12, -1 + 1e-9, 0.9999, -0.99, 1e-300, 1.0, -1.0])
    )
    q = np.array([1.0, 0.0, -1.0, -1.5, 2.0])
    assert_matches_jax(lambda s, q: jsp.special.zeta(s, q), *np.meshgrid(np.array([1.0, 0.5, 2.0, 3.0, 2.5]), q))


def test_special_functions_on_several_threads():
    """Functions of the C library must not use global variables."""
    x = np.linspace(-30.2, 30.1, 200_001)
    assert_matches_jax(lambda x: (jsp.special.gammaln(x), jsp.special.digamma(x), jsp.special.gamma(x)), x)


def test_reductions_and_series():
    special = jsp.special
    assert_matches_jax(
        lambda x: (special.logsumexp(x), special.softmax(x), special.log_softmax(x), special.bernoulli(6), special.lpmn_values(2, 2, x / 9, True)
                   if hasattr(special, "lpmn_values") else 0.0),
        REAL,
        tolerance=1e-8,
    )  # fmt: skip


DISTRIBUTIONS = {
    "norm": lambda s, x, u: (s.norm.logpdf(x), s.norm.cdf(x), s.norm.ppf(u), s.norm.sf(x)),
    "t": lambda s, x, u: (s.t.logpdf(x, 3.0), s.t.pdf(x, 2.5)),
    "gamma": lambda s, x, u: (s.gamma.logpdf(jnp.abs(x), 2.0), s.gamma.cdf(jnp.abs(x), 2.0)),
    "beta": lambda s, x, u: (s.beta.logpdf(u, 2.0, 3.0), s.beta.cdf(u, 2.0, 3.0)),
    "expon": lambda s, x, u: (s.expon.logpdf(jnp.abs(x)), s.expon.cdf(jnp.abs(x))),
    "poisson": lambda s, x, u: (s.poisson.logpmf(jnp.arange(5), 2.0), s.poisson.cdf(jnp.arange(5), 2.0)),
    "binom": lambda s, x, u: s.binom.logpmf(jnp.arange(5), 6, 0.3),
    "cauchy": lambda s, x, u: (s.cauchy.logpdf(x), s.cauchy.cdf(x), s.cauchy.ppf(u)),
    "logistic": lambda s, x, u: (s.logistic.logpdf(x), s.logistic.cdf(x), s.logistic.ppf(u)),
    "uniform": lambda s, x, u: (s.uniform.logpdf(x), s.uniform.cdf(x)),
    "multivariate_normal": lambda s, x, u: s.multivariate_normal.logpdf(x[:3], jnp.zeros(3), jnp.eye(3) * 2 + 0.1),
    "chi2": lambda s, x, u: (s.chi2.logpdf(jnp.abs(x), 3.0), s.chi2.cdf(jnp.abs(x), 3.0)),
    "vonmises": lambda s, x, u: s.vonmises.logpdf(x, 2.0),
    "gaussian_kde": lambda s, x, u: s.gaussian_kde(x).evaluate(u),
    "rankdata": lambda s, x, u: (s.rankdata(x), s.mode(jnp.round(x)), s.sem(x)),
}


@pytest.mark.parametrize("name", DISTRIBUTIONS)
def test_statistics(name):
    assert_matches_jax(lambda x, u: DISTRIBUTIONS[name](jsp.stats, x, u), REAL, UNIT, tolerance=1e-8)


SIGNALS = {
    "convolve": lambda x: (
        jsp.signal.convolve(x, x[:4]),
        jsp.signal.fftconvolve(x, x[:4]),
        jsp.signal.correlate(x, x[:5]),
    ),
    "convolve2d": lambda x: jsp.signal.convolve2d(x.reshape(3, 5), x[:4].reshape(2, 2)),
    "detrend": lambda x: jsp.signal.detrend(x),
    "stft": lambda x: (jsp.signal.stft(x, nperseg=8), jsp.signal.welch(x, nperseg=8), jsp.signal.csd(x, x, nperseg=8)),
    "istft": lambda x: jsp.signal.istft(jsp.signal.stft(x[:8], nperseg=4)[2], nperseg=4),
}


@pytest.mark.parametrize("name", SIGNALS)
def test_signal(name):
    assert_matches_jax(SIGNALS[name], REAL, tolerance=1e-8)


def test_transforms():
    assert_matches_jax(
        lambda x: (jsp.fft.dct(x), jsp.fft.idct(x), jsp.fft.dctn(x.reshape(3, 5)), jsp.fft.idctn(x.reshape(3, 5))), REAL
    )


def test_interpolation():
    grid = jnp.arange(5.0)

    def program(x):
        interpolator = jsp.interpolate.RegularGridInterpolator((grid, grid), jnp.outer(grid, grid**2))
        return (
            interpolator(jnp.stack([x, x[::-1]], -1)),
            jsp.ndimage.map_coordinates(jnp.outer(grid, grid), [x, x[::-1]], order=1),
        )

    assert_matches_jax(program, UNIT * 4)


def test_integration():
    assert_matches_jax(lambda x: (jsp.integrate.trapezoid(x), jnp.trapezoid(x, dx=0.1)), REAL)


def test_sparse_solvers():
    a = RANDOM.normal(size=(6, 6))
    a = a @ a.T + 6 * np.eye(6)

    def program(a, b):
        return (
            jsp.sparse.linalg.cg(lambda v: a @ v, b)[0],
            jsp.sparse.linalg.gmres(lambda v: a @ v, b)[0],
            jsp.sparse.linalg.bicgstab(lambda v: a @ v, b)[0],
        )

    assert_matches_jax(program, a, REAL[:6], tolerance=1e-4)


def test_clustering():
    points = jnp.asarray(RANDOM.normal(size=(20, 2)))
    assert_matches_jax(lambda p: jsp.cluster.vq.vq(p, p[:3]), points)


def test_spatial():
    from jax.scipy.spatial.transform import Rotation as rotation

    def program(x):
        first, second = rotation.from_rotvec(x[:3]), rotation.from_quat(x[3:7])
        return (first * second).as_matrix(), first.apply(x[:3]), second.as_euler("xyz")

    assert_matches_jax(program, REAL, tolerance=1e-7)


def test_ordinary_differential_equations():
    from jax.experimental.ode import odeint

    def solve(y0):
        return odeint(lambda y, t: jnp.array([y[1], -jnp.sin(y[0])]), y0, jnp.linspace(0.0, 5.0, 10))

    assert_matches_jax(solve, np.array([1.0, 0.0]), tolerance=1e-7)
    assert_matches_jax(jax.grad(lambda y0: solve(y0)[-1, 0]), np.array([1.0, 0.0]), tolerance=1e-6)
