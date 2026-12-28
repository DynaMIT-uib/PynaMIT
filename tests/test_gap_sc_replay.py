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
    minute_rates,
    rates,
    score,
)
from experiments.gap_native.sc_replay import contour, faraday, reference, terminals
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_terminal_work_and_vacuum():
    """Check both orientations and reject a pure decaying field."""
    mesh = terminals(background("dipole", 24))
    xyz, d, jump, normal, _ = mesh
    t = np.cross(d[:, 0], d[:, 1])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    t *= np.sign(np.sum(t * normal, axis=1))[:, None]
    i = np.array([2.0, -3.0])
    area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1)
    h = np.cross(i @ d, t) / area[:, None]
    got = np.einsum("ijk,ik->ij", jump, h * MU0)
    np.testing.assert_allclose(got, np.broadcast_to(i, got.shape), atol=1e-8)
    v = vacuum_modes(xyz, 2)[..., 0]
    db = np.stack([v, 2 * v]) * 1e-9
    electric = np.broadcast_to(t, db.shape)
    voltage, current, error = reference(mesh, db, electric, 2)
    assert error < 1e-12
    assert np.max(abs(current)) < 1e-8
    assert np.max(abs(voltage)) < 1e-6


def test_uniform_faraday():
    """Integrate a uniform ramp on a sphere by octahedral moments."""
    n = np.vstack((np.eye(3), -np.eye(3)))
    d = np.stack([np.roll(n, 1, axis=1), np.roll(n, 2, axis=1)], axis=1)
    mesh = n, d, None, n, np.full(len(n), 4 * np.pi * RE**2 / len(n))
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
