"""``jax.shard_map`` and communication, either between several devices or with threads in place of them."""

import concurrent.futures
import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_trees_match, jit, jit_with_xla
from jax import lax
from jax._src import dispatch
from jax.experimental import layout
from jax.sharding import AbstractMesh, AxisType, NamedSharding
from jax.sharding import PartitionSpec as P

from jax_llvm.interception import UnsupportedProgram

RANDOM = np.random.default_rng(0)
VECTOR, MATRIX = RANDOM.normal(size=64), RANDOM.normal(size=(16, 24))
SMALL, LARGE = RANDOM.normal(size=(8, 8)), RANDOM.normal(size=(64, 128))
BOTH = ("x", "y")
ROWS, BLOCKS = P("x"), P("x", "y")
RING = [(i, (i + 1) % 4) for i in range(4)]
SEVERAL_DEVICES, ONE_DEVICE = "several devices", "one device"
places = SEVERAL_DEVICES  # where the following programs are executed


@contextlib.contextmanager
def executed_on(new_places):
    global places
    previous, places = places, new_places
    yield
    places = previous


def mesh(*sizes):
    names, types = BOTH[: len(sizes)], (AxisType.Auto,) * len(sizes)
    return (
        jax.make_mesh(sizes, names, axis_types=types)
        if places == SEVERAL_DEVICES
        else AbstractMesh(sizes, names, types)
    )


def distributed(function, inputs=BLOCKS, outputs=BLOCKS, sizes=(4, 2), check_vma=False, **options):
    @functools.wraps(function)
    def call(*args):
        options_of_all = {"in_specs": inputs, "out_specs": outputs, "check_vma": check_vma}
        return jax.shard_map(function, mesh=mesh(*sizes), **options_of_all, **options)(*args)

    return call


def assert_matches_xla(function, argument, new_places, tolerance=1e-10):
    expected = jit_with_xla(function)(argument)
    with executed_on(new_places):
        compiled = jit(function)
        for _ in range(5):  # mistakes may depend on the timing
            assert_trees_match(compiled(argument), expected, tolerance)


def on_line(function, outputs=ROWS):
    """Distribute the first dimension over eight devices."""
    return distributed(function, P("x"), outputs, (8,))


def loop_with_exchanges(a):
    def step(i, s):
        return s + lax.psum(jnp.sin(s).sum(), BOTH) * 1e-5 + lax.ppermute(s, "x", RING) * 1e-2

    return lax.fori_loop(0, 50, step, a)


COLLECTIVES = {
    "no communication": distributed(lambda a: jnp.sin(a) * 2),
    "sum along one axis": distributed(lambda a: lax.psum(a, "x"), outputs=P(None, "y")),
    "sum along both axes": distributed(lambda a: lax.psum(a, BOTH), outputs=P()),
    "sum of scalars": distributed(lambda a: a / lax.psum(a.sum(), BOTH)),
    "maximum and mean": distributed(lambda a: lax.pmax(a, "y") + lax.pmean(a, "x")),
    "sums within groups": distributed(lambda a: lax.psum(a, "x", axis_index_groups=[[0, 3], [2, 1]])),
    "all_gather": distributed(lambda a: lax.all_gather(a, "x", axis=0, tiled=True), outputs=P(None, "y")),
    "all_gather with new dimension": distributed(lambda a: lax.all_gather(a, "x", axis=1).sum(axis=1)),
    "all_to_all": distributed(
        lambda a: lax.all_to_all(a, "x", split_axis=1, concat_axis=0, tiled=True), P("x"), P(None, "x")
    ),
    "psum_scatter": distributed(
        lambda a: lax.psum_scatter(a, "x", scatter_dimension=1, tiled=True), P("x", None), P(None, "x")
    ),
    "ppermute": distributed(lambda a: lax.ppermute(a, "x", RING)),
    "ppermute without all devices": distributed(lambda a: lax.ppermute(a, "x", [(0, 2), (3, 1)])),
    "axis_index": distributed(lambda a: a + lax.axis_index("x") * 10 + lax.axis_index("y")),
    "two axes for one dimension": distributed(lambda a: a * lax.axis_index("x"), P(("y", "x")), P(("y", "x"))),
    "one of two axes": distributed(lambda a: a * lax.psum(jnp.sum(a), "x"), P("x"), P("x"), axis_names={"x"}),
    "loop": distributed(loop_with_exchanges),
    "several results": distributed(
        lambda a: (b := jnp.sin(a), b + 1, lax.psum(jnp.sum(b), BOTH), lax.pmax(b[0, 0], BOTH)),
        outputs=(P("x", "y"), P("x", "y"), P(), P()),
    ),
}


# Programs that XLA has to distribute, because ``shard_map`` does not say exactly what each of the devices does.
LEFT_TO_XLA = {"one of two axes", "within a loop", "nested", "sharding constraint"}


def cases(programs):
    """All combinations of programs and places that are supported."""
    return [
        pytest.param(name, place, id=f"{name}-{place}")
        for name in programs
        for place in (SEVERAL_DEVICES, ONE_DEVICE)
        if (name in LEFT_TO_XLA) <= (place == ONE_DEVICE)
    ]


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("name, place", cases(COLLECTIVES))
def test_collectives(name, place, size):
    assert_matches_xla(COLLECTIVES[name], SMALL if size == "small" else LARGE, place)


def heat(u):
    """The one-dimensional heat equation; the devices exchange the values at their boundaries."""

    def step(u, _):
        left = lax.ppermute(u[-1:], "x", [(i, i + 1) for i in range(7)])
        right = lax.ppermute(u[:1], "x", [(i + 1, i) for i in range(7)])
        padded = jnp.concatenate([left, u, right])
        return u + 0.2 * (padded[2:] - 2 * u + padded[:-2]), None

    return lax.scan(step, u, None, length=30)[0]


def until_converged(a):
    return lax.while_loop(
        lambda s: lax.pmax(jnp.max(jnp.abs(s)), "x") > 1e-3, lambda s: s / 2 + lax.pmean(s, "x") / 9, a
    )


def nested(a):
    inner = jax.shard_map(
        lambda b: b * lax.psum(jnp.sum(b), "y"),
        mesh=jax.sharding.get_abstract_mesh(),
        in_specs=P(None, "y"),
        out_specs=P(None, "y"),
        axis_names={"y"},
    )
    return inner(a) + lax.pmean(a, "x")


mean_square = on_line(lambda v: lax.pmean(jnp.mean(jnp.sin(v) ** 2), "x"), P())

PROGRAMS = {
    "halo exchange": (on_line(heat), VECTOR),
    "gradient": (jax.value_and_grad(mean_square), VECTOR),
    "gradient of halo exchange": (jax.grad(lambda v: jnp.sum(on_line(heat)(v) ** 3)), VECTOR),
    "derivative": (lambda v: jax.jvp(jax.grad(mean_square), (v,), (jnp.ones_like(v),))[1], VECTOR),
    "vmap": (jax.vmap(on_line(heat)), RANDOM.normal(size=(3, 64))),
    "within a loop": (lambda v: lax.scan(lambda c, _: (on_line(heat)(c) * 1.1, None), v, None, length=3)[0], VECTOR),
    "vmap within": (on_line(jax.vmap(lambda row: jnp.sort(row) * lax.psum(jnp.sum(row), "x"))), MATRIX),
    "map within": (on_line(lambda a: lax.map(jnp.cumsum, a)), MATRIX),
    "common condition": (on_line(until_converged), VECTOR),
    "nested": (distributed(nested, P("x"), P("x"), axis_names={"x"}), MATRIX),
    "random numbers": (
        distributed(lambda k: jax.random.normal(jax.random.fold_in(k, lax.axis_index("x")), (4,)), P(), P("x"), (8,)),
        jax.random.key(1),
    ),
    "sharding constraint": (lambda v: lax.with_sharding_constraint(v * 2, NamedSharding(mesh(8), P("x"))) + 1, VECTOR),
}  # fmt: skip


@pytest.mark.parametrize("name, place", cases(PROGRAMS))
def test_programs(name, place):
    assert_matches_xla(*PROGRAMS[name], place, tolerance=1e-9)


PMAPS = {
    "independent": lambda a: jax.pmap(jnp.sin)(a),
    "with communication": lambda a: jax.pmap(lambda row: row / lax.psum(row, "d"), axis_name="d")(a),
    "shared argument": lambda a: jax.pmap(lambda row, all: row @ all.T, in_axes=(0, None))(a, a),
    "chains": lambda a: jax.pmap(
        lambda row: lax.scan(lambda x, _: (jnp.tanh(x) * 1.1, x.sum()), row, None, length=100)
    )(a),
}


@pytest.mark.parametrize("name", PMAPS)
def test_pmap(name):
    argument = RANDOM.normal(size=(8, 300))
    assert_trees_match(PMAPS[name](argument), jit_with_xla(PMAPS[name])(argument))


def test_distributed_argument():
    argument = jax.device_put(VECTOR, NamedSharding(mesh(8), P("x")))
    result = jit(on_line(heat))(argument)
    assert result.sharding.is_equivalent_to(argument.sharding, 1)
    assert_trees_match(result, jit_with_xla(on_line(heat))(argument))


def test_devices_in_another_order():
    """Numbers refer to the order of the devices within the mesh."""
    reversed_mesh = jax.sharding.Mesh(jax.devices()[:4][::-1], "x")
    function = jax.shard_map(
        lambda v: v * lax.axis_index("x") + lax.ppermute(v, "x", RING),
        mesh=reversed_mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False,
    )  # fmt: skip
    argument = jax.device_put(VECTOR, NamedSharding(reversed_mesh, P("x")))
    assert_trees_match(jit(function)(argument), jit_with_xla(function)(argument))


def test_several_computations():
    """The operations around them are executed by XLA."""
    double, heat_up = on_line(lambda v: v * lax.axis_size("x")), on_line(heat)
    assert_matches_xla(lambda v: heat_up(double(v) + 1).sum(), VECTOR, SEVERAL_DEVICES)


def test_layouts_chosen_by_the_program():
    """The compiler has to choose the layout that the program demands for the parts of a result."""
    columns = layout.Layout((1, 0))
    choices = layout.Format(layout.Layout.AUTO, NamedSharding(mesh(8), ROWS))
    transposed = jax.jit(on_line(lambda a: layout.with_layout_constraint(2 * a, columns)), out_shardings=choices)(LARGE)
    assert transposed.format.layout.major_to_minor == columns.major_to_minor
    np.testing.assert_array_equal(transposed, 2 * LARGE)


@pytest.mark.skipif(jax.__version_info__ < (0, 12), reason="XLA waits forever, with and without JAX-LLVM")
def test_simultaneous_executions():
    """Every one has shared memory of its own."""
    compiled = jit(on_line(heat))
    expected = compiled(VECTOR), compiled(2 * VECTOR)
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        results = list(executor.map(compiled, [VECTOR, 2 * VECTOR] * 50))
    for number, result in enumerate(results):
        assert_trees_match(result, expected[number % 2])


@pytest.mark.parametrize("device_count", [16, 64])
def test_more_devices_than_exist(device_count):
    def function(v):
        return v + lax.psum(jnp.sum(v), "x") * lax.axis_index("x")

    many = AbstractMesh((device_count,), ("x",), (AxisType.Auto,))
    result = jit(jax.shard_map(function, mesh=many, in_specs=P("x"), out_specs=P("x")))(VECTOR)
    numbers = np.repeat(np.arange(device_count), 64 // device_count)
    np.testing.assert_allclose(result, VECTOR + VECTOR.sum() * numbers, rtol=1e-12)


@pytest.mark.parametrize("place", [SEVERAL_DEVICES, ONE_DEVICE])
def test_callbacks(place):
    def compute(x):
        if np.any(x > 90):
            raise ValueError("too large")
        return np.sin(x)

    def function(x):
        y = jax.pure_callback(compute, jax.ShapeDtypeStruct(x.shape, x.dtype), x)
        return y + lax.psum(jnp.sum(y), "x")  # nobody may wait forever if a callback fails

    compiled, sines = jit(on_line(function)), np.sin(VECTOR)
    with executed_on(place):
        for _ in range(5):
            with pytest.raises(Exception, match="too large"):
                compiled(np.where(np.arange(64) == 33, 100.0, VECTOR)).block_until_ready()
            np.testing.assert_allclose(compiled(VECTOR), sines + sines.sum(), rtol=1e-12)
    dispatch.runtime_tokens.clear()  # otherwise, the next test that calls jax.effects_barrier receives the errors, too


def test_unsupported_communication():
    def outer(a):
        inner = jax.shard_map(
            lambda b: b * lax.psum(jnp.sum(b), BOTH),
            mesh=jax.sharding.get_abstract_mesh(),
            in_specs=P(None, "y"),
            out_specs=P(None, "y"),
            axis_names={"y"},
        )
        return inner(a)

    with executed_on(ONE_DEVICE), pytest.raises(UnsupportedProgram, match="enclosing shard_map"):
        jit(distributed(outer, ROWS, ROWS, axis_names={"x"}, check_vma=True))(MATRIX)


def test_programs_that_xla_has_to_distribute():
    with pytest.raises(UnsupportedProgram, match="only shard_map and pmap"):
        jit(lambda v: jnp.cumsum(v))(jax.device_put(VECTOR, NamedSharding(mesh(8), P("x"))))
