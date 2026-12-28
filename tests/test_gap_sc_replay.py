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
    continuation,
    contour,
    faraday,
    reference,
    terminals,
)
from kompe import SHBasis
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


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
