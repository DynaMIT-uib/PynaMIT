"""Test equivalent currents, cap moments and held-out predictions."""

from datetime import datetime

import numpy as np
import pytest
from experiments.gap_native.sc_aurora import (
    MIX_RADIUS,
    equivalent_stream,
    pair_changes,
    pair_frame,
    radial_moments,
)
from experiments.gap_native.sc_earth import PROFILES, SPHERE, induced
from experiments.gap_native.sc_ground import RE, ground_rows, minute_means
from experiments.gap_native.sc_inverse import (
    minute_response,
    reconstruct,
    resolved_change,
    withheld,
)
from experiments.gap_native.sc_replay import TIMES
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from pynamit.geomagnetism.kaiju_geopack import kaiju_geopack_sm


def test_sheet_moments():
    """A rigidly rotating current sheet has uniform interior field."""
    x, wt = np.polynomial.legendre.leggauss(12)
    th = np.arccos(x)
    ph = 2 * np.pi * np.arange(24) / 24
    c, s = x[:, None], np.sin(th[:, None])
    east = np.stack((c * np.cos(ph), c * np.sin(ph), -s * np.ones_like(ph)))
    north = np.stack((-np.sin(ph) + 0 * c, np.cos(ph) + 0 * c, 0 * c * np.ones_like(ph)))
    basis = SHBasis(7, 7)
    br = radial_moments(east, north, th, wt, basis)
    grid = SphericalGrid(
        theta=np.array([90.0, 90.0, 45.0, 135.0]), phi=np.array([0.0, 90.0, 0.0, 90.0])
    )
    b = br @ np.asarray(basis.scalar_evaluation_array(grid, persist=False)).T
    t = 1 / np.sqrt(2)
    expected = -2e9 * MU0 / 3 * np.array([[1, 0, t, 0], [0, 1, 0, t], [0, 0, t, -t]])
    np.testing.assert_allclose(b, expected, atol=2e-11)
    np.testing.assert_allclose(radial_moments(north, -east, th, wt, basis), 0, atol=2e-11)


def test_pair_changes():
    """Check the SM to GEO rotation on a uniform field and dipole."""
    coords = np.array([[67.0, 72.0], [-148.0, -161.0], [700.0, 15.0]])
    up, km, ned = pair_frame(coords)
    basis = SHBasis(1, 1)
    grid = SphericalGrid(theta=np.array([90.0, 90.0, 45.0]), phi=np.array([0.0, 90.0, 0.0]))
    mat = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    unit = np.linalg.solve(mat, [1, 0, np.sqrt(0.5)])
    pulse = np.sin((TIMES - TIMES[0]) * 0.031)
    br = pulse[:, None] * unit
    actual = pair_changes(coords, {"x": br}, degree=1)["x"]
    t, sec = induced(dict(times=TIMES, br=br), PROFILES["BC"], degree=1)
    normal = kaiju_geopack_sm(datetime(2011, 10, 24, 18, 25)).sm_to_geo_matrix[:, 0]
    dipole = (3 * (up @ normal)[:, None] * up - normal) * (RE / (1000 * km[:, None])) ** 3 / 2
    a = np.diff(minute_means(TIMES, pulse))
    b = np.diff(minute_means(t, sec @ mat[0]))
    expected = normal[:, None] * a + dipole[:, :, None] * b
    np.testing.assert_allclose(actual, ned @ expected, atol=2e-12, rtol=0)


def test_poisson_average():
    """A perfect conductor attenuates degree n by exactly q**n."""
    coords = np.array([[67.0, -48.0], [-148.0, 33.0], [700.0, 15.0]])
    up, km, ned = pair_frame(coords)
    basis = SHBasis(7, 7)
    grid = SphericalGrid(theta=np.degrees(np.arccos(up[:, 2])), phi=coords[1])
    g = basis.rhat_cross_gradient_array(grid, persist=False)
    east = ned[:, 1]
    south = np.cross(east, up)
    axes = np.stack([south, east], axis=2)
    current = axes @ np.asarray(g).transpose(1, 0, 2) / MIX_RADIUS
    # Synthesize each unit stream harmonic on a perfect sphere
    # through that station. Use the full tilted geodetic frame.
    br = 1 / equivalent_stream(np.ones(len(basis.n)), basis.n, MIX_RADIUS)
    perfect = np.vstack(
        [
            ground_rows(coords[:, i : i + 1], km[i] * 1000 * (1 - 1e-15), degree=7, vertical=True)[
                0
            ]
            for i in range(2)
        ]
    )
    measured = resolved_change(coords, perfect * br)
    np.testing.assert_allclose(
        measured, current * (km[:, None, None] / MIX_RADIUS) ** basis.n, atol=1e-15
    )


@pytest.mark.parametrize("delay", [30, 45, 50])
def test_step_response(delay):
    """Check the time matrices against a full 5 s Earth solve."""
    t = np.arange(1500, 2101, 5)
    n = SHBasis(5, 5).n
    c, d = minute_response(5, delay=delay)
    rng = np.random.default_rng(441)
    steps = rng.standard_normal((len(t) - 1, len(n)))
    br = np.vstack([np.zeros(len(n)), steps.cumsum(axis=0)])
    _, field = induced(dict(times=t, br=br), PROFILES["BC"], degree=5)
    image = -field / (SPHERE / RE) ** (2 * n + 1)
    for y, expected in [(br, c @ steps), (image, np.einsum("nit,tn->in", d[n - 1], steps))]:
        actual = np.diff(minute_means(t, y.T, delay), axis=-1).T
        np.testing.assert_allclose(actual, expected, atol=2e-12)


def test_inverse_and_station_deletion():
    """Compare the small Gram solve to the explicit rectangular map."""
    coords = np.array([[63.0, 66.0, -45.0], [-150.0, -158.0, 24.0], [0.0, 150.0, 500.0]])
    nmax = 4
    changes = np.random.default_rng(381).normal(size=(3, 2, 4, 2))
    br, gram = reconstruct(coords, changes, degree=nmax)
    c, d = minute_response(nmax)
    r, n = ground_rows(coords, degree=nmax)
    j = ground_rows(coords, SPHERE, degree=nmax)[0] - r
    m = equivalent_stream(np.ones(len(n)), n, MIX_RADIUS)
    scale = np.sqrt(2 * n + 1) / (n * (n + 1) * abs(m))
    a = np.einsum("ism,kt->kismt", r, c) + np.einsum("ism,mkt->kismt", j, d[n - 1])
    a = (a * scale[:, None]).reshape(24, -1)
    b = changes.transpose(2, 0, 1, 3).reshape(24, 2)
    x = np.linalg.lstsq(a, b, rcond=None)[0]
    np.testing.assert_allclose(a @ x, b, atol=2e-11)
    np.testing.assert_allclose(gram, a @ a.T, atol=1e-11)
    np.testing.assert_allclose(
        br, scale[:, None, None] * (c @ x.reshape(len(n), -1, 2)), atol=2e-10
    )
    omit = withheld(gram, changes)
    keep = np.arange(24).reshape(4, 3, 2)[:, 1:].ravel()
    rest = np.linalg.lstsq(a[keep], b[keep], rcond=None)[0]
    estimate = (a @ rest).reshape(4, 3, 2, 2)[:, 0].transpose(1, 0, 2)
    np.testing.assert_allclose(omit[0], estimate, atol=2e-10)
