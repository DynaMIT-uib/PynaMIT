"""Northern drift orientation and current exchange per tube."""

import numpy as np
import pytest
from experiments.gap_native.mage_lateral_transport import (
    RI,
    angular_velocity,
    aperture_history,
    budget,
    complete_stencil,
    mapped_current,
    pressure_current,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_drift_in_northern_chart():
    """Compare the angular rates to E cross B at a negative Br."""
    dphi = 2 * np.pi / 20
    theta = np.linspace(0.2, 0.8, 17)[None, :]
    phi = dphi * np.arange(20)[:, None]
    radius, br = 6.5e6, -5e-5
    voltage = 700 * theta + 300 * np.sin(phi)
    flux = abs(br) * radius**2 * np.sin(theta)
    th, ph = angular_velocity(voltage, flux, theta[0, 1] - theta[0, 0], dphi)
    et = -700 / radius
    ep = -300 * np.cos(phi) * np.sin(dphi) / (dphi * radius * np.sin(theta))
    np.testing.assert_allclose(radius * th, ep / br, atol=1e-12)
    np.testing.assert_allclose(radius * np.sin(theta) * ph, -et / br, atol=1e-12)


def test_pressure_cell_sign_and_balance():
    """An exact V dp integral cancels between adjacent apertures."""
    theta = np.linspace(0.1, 0.75, 8)[None, :]
    phi = (2 * np.pi / 13) * np.arange(13)[:, None]
    v = 1e14 * (theta + 2) + 0 * phi
    p = 1e-9 * (np.sin(phi) + 1) + 0 * theta
    expected = np.diff(v, axis=1) * (np.roll(p, -1, 0) - p)[:, :-1]
    q = pressure_current(v, p)
    np.testing.assert_allclose(q, expected, atol=1e-10)
    np.testing.assert_allclose(q.sum(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(pressure_current(p, v), -q, atol=1e-10)
    np.testing.assert_allclose(pressure_current(v, p + 4e-9), q, atol=1e-10)


def test_same_stencil_and_registration():
    """Wrap longitude and reject derivatives through excluded labels."""
    use = np.ones((15, 12), bool)
    use[0, 4] = False
    ok = complete_stencil(use)
    assert not np.any(ok[:, [0, -1]])
    assert not ok[-2, 4]
    assert ok[-3, 4]
    ring = np.arange(40, dtype=float).reshape(5, 8)
    edge = np.arcsin(np.sqrt(1 / 1.5))
    result = mapped_current(ring, np.array([2 * edge / 5]), np.array([-np.pi / 8]))
    np.testing.assert_allclose(result, (ring[1, -1] + ring[1, 0]) / 2)


def test_lagged_aperture_current():
    """Follow a prescribed 25 s transit on a partial aperture."""
    data = np.random.default_rng(58).normal(size=(30, 3, 4))
    signal = (np.roll(data, 2, axis=0) + np.roll(data, 3, axis=0)) / 2
    one = np.ones((3, 4))
    entries = []
    for j in range(30):
        groups = one.astype(int)
        if j == 3:
            groups[1, 2] = -1
        signal[j, 1, 2] += 1000
        entries.append((groups, one, one, {"mhd": data[j], "fac": signal[j]}))
    result = aperture_history(entries, 2.5 * one)
    assert result["cells"][1] == 11
    assert result["mhd_half_traced"][3, 0] < 1e-25
    assert result["mhd_lag_20"][3, 1] > 0.01
    assert result["mhd_lag_-20"][3, 1] > 0.01


def test_voltage_increment_removes_a_common_tendency():
    """A changed convection voltage predicts a known entropy step."""
    n = 24
    phi, theta = np.meshgrid(2 * np.pi * np.arange(n) / n, np.linspace(0.3, 0.5, 9), indexing="ij")
    polar = 5e-5
    flux = polar * RI**2 * np.sin(2 * theta) / 2
    # Linear entropy slope with a uniform source persisting from
    # the previous interval. The prior voltage is a gauge offset.
    delta = -10 * 2000 * np.cos(phi) * np.sinc(2 / n) / flux
    base = 1 + theta
    one = np.ones_like(theta)
    common = dict(
        theta=theta,
        phi=phi,
        v=one,
        valid=one > 0,
        active=one > 0,
        r=5 * one,
        birk=0 * one,
        q=0 * one,
    )
    old = dict(common, t=0, pot=500 * one, mhd=base - 0.001, rcm=base - 0.001)
    now = dict(common, t=5, pot=2000 * np.sin(phi), mhd=base, rcm=base)
    new = dict(common, t=15, mhd=base + 0.002 + delta, rcm=base + 0.002 + delta)
    scores, _ = budget(now, new, 6378e3, polar, old)
    assert scores["mhd_voltage_entropy"][0, 1] > 0
    assert scores["mhd_voltage_entropy"][3, 1] < 1e-19 * scores["mhd_voltage_entropy"][0, 1]
