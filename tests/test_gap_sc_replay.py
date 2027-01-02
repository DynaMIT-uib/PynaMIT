"""Source geometry, clocks, sheet and units for the Dong SC replay."""

import numpy as np
import pandas as pd
import pytest
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble
from experiments.gap_native.mage_validation import vacuum_modes
from experiments.gap_native.sc_ground import (
    _record,
    contrast,
    ground_rows,
    incident_horizontal,
    minute_rates,
    rates,
    score,
)
from experiments.gap_native.sc_replay import (
    Surface,
    _terminal_state,
    continuation,
    contour,
    faraday,
    reference,
    terminals,
)
from kompe import SHBasis
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("bad_sample", [np.nan, 1e5])
def test_dong_axis_extension(bad_sample):
    """Recover an affine perturbation plus a dipole at both poles."""

    def dipole(p):
        r = np.linalg.norm(p, axis=1, keepdims=True)
        return -30000 / r**3 * (3 * p[:, 2:] * p / r**2 - [0, 0, 1])

    def exact(p):
        return np.column_stack((dipole(p) + p, 1 + p[:, :2], np.roll(p, 1, axis=1)))

    class Mesh:
        first_ring = np.array([[-4, 0.08], [-2, 0.04], [2, 0.02], [4, 0.06]])
        data = np.empty((4, 16, 8))

        def values(self, p, *, full):
            assert full
            raw = exact(p)
            edge = np.interp(p[:, 0], *self.first_ring.T)
            raw[np.hypot(p[:, 1], p[:, 2]) < edge - 1e-12] = bad_sample
            return raw

    points = np.array([[-3, 0, 0], [3, 0, 0], [-3, 0.03, -0.04], [3, -0.02, 0.01], [3, 0.05, 0]])
    got = _terminal_state(Mesh(), points, dipole)
    np.testing.assert_allclose(got, exact(points), rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(got[-1:], exact(points[-1:]))


def test_terminal_work_and_vacuum():
    """Check both orientations and reject a pure decaying field."""
    mesh = terminals(background("dipole", 24))
    xyz, x, jump, normal, _, t = mesh
    d = x - (x @ t[..., None]) * t[:, None, :]
    i = np.array([2.0, -3.0])
    area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1)
    h = np.cross(i @ d, t) / area[:, None]
    got = np.einsum("ijk,ik->ij", jump, h * MU0)
    np.testing.assert_allclose(got, np.broadcast_to(i, got.shape), atol=1e-8)
    v = vacuum_modes(xyz, 2)[..., 0]
    db = np.stack([v, 2 * v]) * 1e-9
    electric = np.broadcast_to(normal, db.shape)
    voltage, current, error = reference(mesh, db, electric, 2)
    assert error < 1e-12
    assert np.max(abs(current)) < 1e-8
    assert np.max(abs(voltage)) < 1e-6


def test_poynting_flux_on_shaped_cut():
    """Check the boundary work for arbitrary electric fields."""
    mesh = terminals(background("dipole", 12))
    rng = np.random.default_rng(23)
    db = rng.normal(size=(2, len(mesh.xyz), 3)) * 1e-9
    electric = rng.normal(size=db.shape) * 1e-3
    v, i, _ = reference(mesh, db, electric, 3)
    vacuum, _ = continuation(mesh, db, mesh.xyz, 3)
    x = mesh.tangents
    area = np.linalg.norm(np.cross(x[:, 0], x[:, 1]), axis=1)
    flux = np.cross(electric, (db - vacuum) / MU0)
    expected = np.sum(flux * mesh.normal, axis=-1)
    np.testing.assert_allclose(
        np.sum(v * i, axis=-1).reshape(expected.shape) / area, expected, rtol=2e-12, atol=1e-19
    )


def test_weak_neumann_on_two_grids():
    """Retain flux moments and reject vacuum fields across grids."""
    chart = background("dipole", 12)
    mesh, quad = terminals(chart, 9), terminals(chart, 24)
    n = np.asarray(SHBasis(4, 4).n)
    modes = vacuum_modes(quad.xyz, 4)
    u = np.einsum("ijk,ij->ik", modes, quad.xyz) / (n + 1)
    db = np.broadcast_to(np.eye(3)[:, None], (3, len(quad.xyz), 3))
    fit, error = continuation(quad, db, quad.xyz, 4)
    assert 0 < error
    residual = np.sum((db - fit) * quad.normal, axis=-1)
    np.testing.assert_allclose((residual * quad.area) @ u / quad.area.sum(), 0, atol=2e-14)

    # One degree-four vacuum mode. Joint normalization matters because
    # the two sets of positions have different mean radii.
    field = vacuum_modes(np.vstack((quad.xyz, mesh.xyz)), 4)[..., -1]
    data = np.array([0, 1])[:, None, None] * field * 1e-9
    source, target = np.split(data, [len(quad.xyz)], axis=1)
    _, i, error = reference(mesh, target, np.zeros_like(target), 4, quadrature=(quad, source))
    assert error < 1e-12
    assert np.max(abs(i)) < 1e-8


def test_uniform_field_on_sphere():
    """Uniform applied field gives a decaying dipole."""
    n = np.vstack((np.eye(3), -np.eye(3)))
    empty = np.zeros((len(n), 2, 3))
    mesh = Surface(3 * n, empty, empty, n, np.ones(len(n)), n)
    db = np.broadcast_to(np.eye(3)[:, None], (3, len(n), 3))
    fit, error = continuation(mesh, db, 6 * n, 1)
    expected = (3 * np.sum(db * n, axis=-1, keepdims=True) * n - db) / 16
    np.testing.assert_allclose(fit, expected, atol=1e-15)
    assert error < 1e-14
    with pytest.raises(ValueError, match="quadrature"):
        continuation(mesh, db, 6 * n, 3)


def test_incident_field():
    """Recover a uniform field from both traces at ground level."""
    z, w = np.polynomial.legendre.leggauss(20)
    phi = np.tile(np.arange(40) * np.pi / 20, len(z))
    z = np.repeat(z, 40)
    rho = np.sqrt(1 - z**2)
    n = np.stack((rho * np.cos(phi), rho * np.sin(phi), z), axis=1)
    area = (3 * RE) ** 2 * np.repeat(w, 40) * np.pi / 20
    empty = np.zeros((len(n), 2, 3))
    mesh = Surface(3 * n, empty, empty, n, area, n)
    db = np.broadcast_to(np.eye(3)[:, None], (3, len(n), 3))
    vacuum, _ = continuation(mesh, db, mesh.xyz, 1)
    coords = np.array([[0, 45], [0, 90], [0, 100]])
    c = 2**-0.5
    expected = [[[0, 0, 1], [0, 1, 0]], [[0, -c, c], [-1, 0, 0]]]
    for field in (None, vacuum):
        result = incident_horizontal(coords, mesh, db, vacuum=field)
        np.testing.assert_allclose(result, expected, atol=2e-13)
    np.testing.assert_allclose(incident_horizontal(coords, mesh, vacuum), 0, atol=2e-13)


def test_uniform_faraday():
    """Integrate a uniform ramp on a sphere by octahedral moments."""
    n = np.vstack((np.eye(3), -np.eye(3)))
    d = np.stack([np.roll(n, 1, axis=1), np.roll(n, 2, axis=1)], axis=1)
    mesh = Surface(n, d, np.zeros_like(d), n, np.full(len(n), 4 * np.pi * RE**2 / len(n)), n)
    times = np.arange(1790, 2000, 10)
    slope = np.array([1, -2, 4]) * 1e-9
    db = np.broadcast_to((times - 1800)[:, None, None] * slope, (len(times), 6, 3))
    e = np.broadcast_to(-0.5 * RE * np.cross(slope, n), db.shape)
    for row in faraday(mesh, db, e, times).values():
        assert row["relative"] < 1e-13


def test_causal_contour():
    """Compare the inverse to the trapezoidal initial value problem."""
    t = np.arange(0, 101, 10)
    x = 7 + np.sin(t / 17)
    knots, s, (f,), recover = contour(t, [x])
    y = recover(f / (1 + 20 * s))
    expected = np.zeros_like(knots, dtype=float)
    u = np.interp(knots, t, x - x[0])
    for j in range(1, len(knots)):
        expected[j] = (7 * expected[j - 1] + u[j] + u[j - 1]) / 9
    np.testing.assert_allclose(y, expected, atol=1e-12)


def test_constant_conductance_map():
    """A constant geographic input reproduces the original blocks."""
    chart = background("dipole", 12)
    cfg = dict(rows=6, cells=10, degree=2, radial=3, order=0, speed=0)
    a = assemble(chart, **cfg)
    b = assemble(
        chart,
        **cfg,
        conductance=lambda theta, phi: (np.full_like(theta, 5.0), np.full_like(phi, 8.0)),
    )
    for name in ("R", "f", "H"):
        np.testing.assert_array_equal(a[name], b[name])
    for x, y in zip(a["legs"], b["legs"], strict=True):
        for key in ("D", "forward", "back", "f"):
            np.testing.assert_array_equal(x[key], y[key])


def test_station_clock_and_direction():
    """Uniform axial field, signed 20 s change and leave-one-out."""
    coords = np.array([[0.0, 0.0], [0.0, 90.0], [0.0, 0.0]])
    rows, n = ground_rows(coords)
    np.testing.assert_allclose(rows[:, :, 0], [[1, 0], [1, 0]], atol=1e-13)
    t = np.arange(0, 121, 10)
    centers = np.arange(30, 91)
    x = rates(t, rows[:, :, :1] * t**2, centers)
    np.testing.assert_allclose(x[:, 0], np.tile(2 * centers, (2, 1)))
    assert score(x, -x, centers)["alignment"] == pytest.approx(-1)
    assert contrast(x, x, -x)["better_sites"] == 0


def test_hdz_declination(tmp_path):
    """Check arc minutes, the offset in tenths and missing values."""
    path = tmp_path / "station.sec"
    path.write_text(
        "# DECBAS 600 |\n"
        "DATE TIME DOY ABCH ABCD ABCZ\n"
        "2011-10-24 18:00:00 297 10 5340 -15\n"
        "2011-10-24 18:00:01 297 10 -60 99999.00\n"
    )
    index = pd.date_range("2011-10-24T18:00:00", periods=2, freq="s")
    ned = _record(path, "ABC", index)
    np.testing.assert_allclose(ned, [[0, 10], [10, 0], [-15, np.nan]], atol=1e-12)


def test_filtered_ramp():
    """The symmetric 5 s filter preserves a linear northward ramp."""
    centers = np.arange(29, 34) * 60
    field = np.zeros((1, 3, len(centers)))
    field[0, 0] = 3 * centers
    obs = dict(coords=np.zeros((3, 1)), seconds=centers, xyz=field)
    times = np.arange(1500, 2101, 10)
    n = len(ground_rows(obs["coords"])[1])
    br = np.zeros((len(times), n))
    br[:, 0] = 3 * times
    values = minute_rates(obs, {"ramp": dict(times=times, br=br)})
    np.testing.assert_allclose(values["observed"][0, 0], 3.0)
    np.testing.assert_allclose(values["ramp"], values["observed"], atol=1e-12)


@pytest.fixture(scope="module")
def shell_model():
    """Small matched model with a separate measurement space."""
    from experiments.gap_native.reduced import discretization

    config = discretization(5, 3, rows=15, cells=8)
    config.update(vacuum_degree=16, fast_modes=(2, 1))
    return assemble(background("dipole", 12), **config, order=0, speed=0, trace_modes=(9, 4))


def test_reciprocal_columns(shell_model):
    """Retain the exact exterior decay and both sides of the work."""
    from experiments.gap_native.sc_replay import _ground_columns, _project

    full = shell_model
    space = full["space"]
    base = space["base"]
    trial = _ground_columns(space, 2, 1)
    n, m = map(np.asarray, (base["basis"].n, base["basis"].m))
    edges = base["shell_edges"]
    high = np.flatnonzero((n > 2) | (m > 1))
    assert trial.shape[0] - trial.shape[1] == 2 * (len(edges) - 1) * len(high)
    values = trial[:, high].toarray()[: len(n) * len(edges)].reshape(len(edges), len(n), -1)
    for j, z in enumerate(edges):
        np.testing.assert_allclose(
            values[j], np.eye(len(n))[:, high] * np.exp(-z * (n[high] + 0.5))
        )
    np.testing.assert_array_equal(_ground_columns(space, 5, 3).toarray(), np.eye(trial.shape[0]))
    with pytest.raises(ValueError):
        _ground_columns(space, 6, 1)

    reduced = _project(full, trial)
    rng = np.random.default_rng(526)
    a = rng.normal(size=trial.shape[1])
    chi = rng.normal(size=len(full["f"]))
    z = np.r_[a, chi]
    lifted = np.r_[trial @ a, chi]
    np.testing.assert_allclose(z @ reduced["H"] @ z, lifted @ full["H"] @ lifted, rtol=1e-13)
    for leg, other in zip(full["legs"], reduced["legs"], strict=True):
        np.testing.assert_allclose(other["B"] @ a, leg["B"] @ (trial @ a), atol=1e-11)


def test_replay_current_readout(shell_model):
    """Recover signed moments and check the optional compression."""
    from experiments.gap_native.global_induction import solve, with_reference
    from experiments.gap_native.matched_study import delays
    from experiments.gap_native.sc_replay import RI, replay
    from experiments.gap_native.surface_modes import current_trace

    model = shell_model
    space = model["space"]
    t = np.arange(0, 31, 10)
    rng = np.random.default_rng(232)
    shape = (len(t), 2, len(model["legs"][2]["w"]), 2)
    inputs = [rng.normal(size=shape) * scale for scale in (1e3, 1e4)]
    opts = dict(period=60, damping=3)
    old_space = {k: v for k, v in space.items() if not k.startswith("trace_")}
    control = replay(dict(model, space=old_space), t, *inputs, **opts)
    result = replay(model, t, *inputs, **opts)
    np.testing.assert_array_equal(result["trial_br"], control["br"])
    _, s, (volt, amp), recover = contour(t, inputs, **opts)
    traces = []
    for j, freq in enumerate(s):
        driven = with_reference(model, volt[j], amp[j])
        state = solve(driven, freq, return_time=delays(driven))
        traces.append(current_trace(driven, state))
    n = np.asarray(space["trace_basis"].n)
    expected = -1e9 * MU0 * n / RI * (RE / RI) ** (n - 1) * recover(np.stack(traces))
    full = space["interior_basis"]
    keep = (np.asarray(full.n) <= 9) & (np.asarray(full.m) <= 4)
    assert np.linalg.norm(expected) > 0
    np.testing.assert_allclose(result["br"][:, keep], expected, atol=2e-11)
    assert not np.any(result["br"][:, ~keep])
    compressed = replay(model, t, *inputs, core=(2, 1), **opts)
    assert compressed["work"] < 1e-11
    assert np.isfinite(compressed["br"]).all()


def test_earth_reciprocity(shell_model):
    """Check independent image work including sheet and both legs."""
    from experiments.gap_native.sc_earth import PROFILES, _reaction, feedback
    from experiments.gap_native.surface_modes import current_trace

    model = shell_model
    space = model["space"]
    distorted = dict(space, trace_projection=10 * space["trace_projection"])
    with pytest.raises(ValueError, match="Negative magnetic energy"):
        _reaction(dict(model, space=distorted), 7)
    extended, extra, keep, d = _reaction(model, 7)
    rng = np.random.default_rng(235)
    z = rng.normal(size=len(model["H"]))
    x = [rng.normal(size=leg["B"].shape[:2]) for leg in model["legs"]]
    c = current_trace(model, dict(z=z, current=x))[keep]
    y = -d * c
    augmented = np.insert(z, extra[0], y)
    grad = extended["H"][extra] @ augmented
    for leg, local in zip(extended["legs"], x, strict=True):
        grad += np.einsum("rki,rk,r->i", leg["B"][..., extra], local, leg["w"])
    np.testing.assert_allclose(grad, 0, atol=1e-11)
    t = np.arange(0, 31, 10)
    shape = (len(t), 2, len(model["legs"][2]["w"]), 2)
    v, i = [rng.normal(size=shape) * scale for scale in (1e3, 1e4)]
    response = feedback(model, t, v, i, PROFILES["BC"], degree=7, dt=10)
    assert response["work"] < 1e-9
    assert response["residual"] < 1e-9
    assert np.linalg.norm(response["induced"]) > 0


@pytest.mark.parametrize("fast", [False, True])
def test_incident_reference(shell_model, fast):
    """Preserve the solution when the reference launch vanishes."""
    from experiments.gap_native.global_induction import solve, terminal_fields, with_reference
    from experiments.gap_native.matched_study import delays
    from experiments.gap_native.sc_replay import incident_reference

    model = shell_model.copy()
    if not fast:
        del model["fast"]
    delay = delays(model)
    s = (1 + 2j * np.pi) / 60
    rng = np.random.default_rng(356)
    z = np.stack([leg["terminal"] for leg in model["legs"][2:]])
    v, i = [rng.normal(size=z.shape[:-1]) + 1j * rng.normal(size=z.shape[:-1]) for _ in range(2)]
    vg, ig = incident_reference(model, s, delay, v, i)
    np.testing.assert_allclose(vg, -(z @ ig[..., None])[..., 0], rtol=2e-12, atol=1e-13)
    baseline = with_reference(model, v, i)
    source = with_reference(model, vg, ig)
    x = solve(baseline, s, return_time=delay)
    y = solve(source, s, return_time=delay)
    np.testing.assert_allclose(x["z"], y["z"], rtol=2e-10, atol=1e-10)
    if not fast:
        # Escape without fast modes should leave just g.
        root = np.linalg.cholesky(z)
        a = (np.linalg.solve(root, v[..., None]) + root.swapaxes(-1, -2) @ i[..., None]) / 2
        d = np.zeros_like(delay, dtype=complex)
        use = np.isfinite(delay)
        d[use] = np.exp(-s * delay[use])
        expected = v - (z @ i[..., None])[..., 0] - 2 * (root @ a[::-1])[..., 0] * d[:, None]
        escaped = solve(source, s, return_time=np.full_like(delay, np.inf))
        ve, ie = terminal_fields(source, escaped)
        np.testing.assert_allclose(ve - (z @ ie[..., None])[..., 0], expected, atol=1e-11)


def test_fixed_source_replay(shell_model):
    """Compare the two ways of switching the return law."""
    from experiments.gap_native.sc_replay import replay

    t = np.arange(0, 31, 10)
    shape = (len(t), 2, len(shell_model["legs"][2]["w"]), 2)
    rng = np.random.default_rng(173)
    inputs = (shell_model, t, rng.normal(size=shape), rng.normal(size=shape))
    opts = dict(period=60, damping=3, dt=10)
    a = replay(*inputs, **opts)
    b = replay(*inputs, infer_delay_scale=1, **opts)
    np.testing.assert_allclose(a["br"], b["br"], atol=1e-12)
    x = replay(*inputs, delay_scale=None, **opts)
    y = replay(*inputs, delay_scale=None, infer_delay_scale=1, **opts)
    assert np.linalg.norm(x["br"] - y["br"]) > 1e-5 * np.linalg.norm(x["br"])
    with pytest.raises(ValueError, match="positive delay"):
        replay(*inputs, infer_delay_scale=0, **opts)


def test_directional_power(monkeypatch):
    """An incoming wave has zero outward power at its speed."""
    from experiments.gap_native import sc_replay
    from experiments.gap_native.sc_feedback import raw_power

    chart = background("dipole", 12)
    mesh = terminals(chart, rows=12)

    def pulse(xyz, times, archive):
        np.testing.assert_allclose(xyz, mesh.xyz)
        b = np.cross(mesh.line, [1e-9, 0, 0]) * (times > times[0])[:, None, None]
        e = 1e6 * np.cross(mesh.line, b)
        return b + 7e-9, e + 1e-3

    monkeypatch.setattr(sc_replay, "background", lambda *args, **kwargs: chart)
    monkeypatch.setattr(sc_replay, "dong_fields", pulse)
    result = raw_power(None, cols=12, rows=12)
    ref = result["all", 1800, 1980, 1000]
    assert ref["net"] > 0
    assert ref["ratio"] < 1e-25
    for v in (500, 2000):
        change = result["all", 1800, 1980, v]
        assert change["net"] == ref["net"]
        np.testing.assert_allclose(change["ratio"], 1 / 9)


@pytest.mark.parametrize("degree", [5, 9])
def test_radial_feedback_energy(shell_model, degree):
    """Check both vacuum extensions of the normal field."""
    from experiments.gap_native.global_fields import RI, interior_coefficients
    from experiments.gap_native.global_induction import diagnose, solve, with_reference
    from experiments.gap_native.matched_study import delays
    from experiments.gap_native.sc_attribution import radial_only
    from experiments.gap_native.surface_modes import current_trace

    model = radial_only(shell_model, degree)
    rng = np.random.default_rng(24)
    shape = (2, len(model["legs"][2]["w"]), 2)
    driven = with_reference(model, rng.normal(size=shape) * 1e3, rng.normal(size=shape) * 1e4)
    s = 0.03 + 0.15j
    state = solve(driven, s, return_time=delays(driven))
    diag = diagnose(driven, state, s)
    space = driven["space"]
    c = current_trace(driven, state)
    trace = space["trace_basis"]
    n = np.asarray(trace.n)
    use = n <= degree
    w = 4 * np.pi * MU0 * RI * n / (n + 1)
    assert diag["magnetic"] == pytest.approx(w[use] @ abs(c[use]) ** 2, rel=1e-9)
    assert diag["error"] < 1e-8
    basis = space["interior_basis"]
    trial = interior_coefficients(space, state["z"])
    keep = (np.asarray(basis.n) <= degree) & (np.asarray(basis.m) <= max(trace.m))
    # Almost cancelled coefficients need a common field scale.
    assert np.linalg.norm(trial[keep] - c[use]) < 1e-9 * np.linalg.norm(c[use])
    np.testing.assert_array_equal(trial[~keep], 0)
    with pytest.raises(ValueError):
        radial_only(shell_model, 10)
