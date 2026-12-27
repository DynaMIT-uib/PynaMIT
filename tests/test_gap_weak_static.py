"""Independent DC circuit and induction checks on a dipole."""

import numpy as np
import pytest
from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.continuity_return import RM, SEP
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.matched_study import delays, settings
from experiments.gap_native.weak_static import (
    axis_wave,
    closed_fac,
    closed_slope,
    extrapolate,
    static_sheet,
)
from kompe.constants import MU0
from scipy.special import ellipe, ellipk, roots_legendre

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("side", [1, -1])
def test_static_voltage(side):
    """Check both Ohm components and the open terminal voltage."""
    q = np.array([0.72, 0.87, 0.98])
    a = np.pi * q / 2
    latitude = side * np.arccos(np.sqrt(RI / RM) * np.cos(a))
    south, east = static_sheet(latitude).T
    assert np.all(side * south > 0)
    assert np.all(east < 0)
    br = -2 * np.sin(latitude) / np.sqrt(1 + 3 * np.sin(latitude) ** 2)
    Etheta = (5 * br**2 * south + 8 * br * east) / 89
    Ephi = (5 * east - 8 * br * south) / 89
    np.testing.assert_allclose(Ephi, 0, atol=2e-19)
    # A ring has width RI dλ and circumference 2π RI cos λ.
    dlat = np.pi * np.tan(a) / (2 * np.tan(latitude))
    current = side * RI * np.cos(latitude) * south
    Z = MU0 * 1e6 * np.pi * np.tan(a) / np.sqrt(1 + 3 * np.sin(a) ** 2)
    voltage = RI * dlat * Etheta + Z * current
    np.testing.assert_allclose(voltage, 2 * axis_wave(side, q, q * 0)[:, 0], rtol=1e-12)
    assert not static_sheet(np.radians([0, 30, 56, 69])).any()


def test_ring_potential():
    """Use complete elliptic integrals for each source ring."""
    lat = np.radians([-54.18, -27, 0, 27, 45, 54.18])
    # Integrate in sin(latitude) with analytic longitude
    # integral of cos φ / sqrt(a - b cos φ) over each loop.
    x, w = roots_legendre(40)
    start = np.sqrt(1 - RI / SEP)
    north = start + (1 + x) * (1 - start) / 2
    y = np.r_[north, -north]
    current = static_sheet(np.arcsin(y))[:, 1] * np.tile(w, 2) * (1 - start) / 2
    a = 2 * (1 - np.sin(lat[:, None]) * y)
    b = 2 * np.cos(lat[:, None]) * np.sqrt(1 - y**2)
    m = 2 * b / (a + b)
    ring = 4 * (a * ellipk(m) - (a + b) * ellipe(m)) / (b * np.sqrt(a + b))
    Aphi = (MU0 * RI / (4 * np.pi)) * (ring @ current)
    np.testing.assert_allclose(closed_slope(lat), -(89 / 5) * Aphi, rtol=1e-12)
    assert np.all(Aphi < 0)
    with pytest.raises(ValueError, match="footprint"):
        closed_slope(np.radians(60))


def test_positive_real_extrapolation():
    """Recover a small slope against a larger DC background."""
    h = 1e-5
    s = h * np.array([1, 2, 4])
    dc, slope = extrapolate(0.02 - 0.003 * s + 0.8 * s**2, h)
    np.testing.assert_allclose(dc, 0.02, rtol=1e-13)
    np.testing.assert_allclose(slope, -0.003, rtol=2e-10)


def test_cold_steady_meridional_current():
    """Check returning and escaping rays without a stream error.

    Switch Hall off. In the DC limit Eφ vanishes and the exact
    meridional current is independent of Hall conductance. The
    finite stream space can now represent the zero eastward
    current exactly.
    """
    options = dict(settings("filled"), degree=3, max_order=0, rows=12, cells=16, order=6, radial=3)
    model = assemble(
        background("dipole", 4),
        **options,
        speed=0,
        hall=0,
        incoming=axis_wave,
        separatrix=SEP,
        flux_modes=(1, 0),
    )
    time = delays(model)
    h = 1e-5
    sheets = []
    for s in h * np.array([1, 2, 4]):
        state = solve(model, s, return_time=time)
        sheets.append(diagnose(model, state, s)["sheet"][2])
    dc, _ = extrapolate(sheets, h)
    latitude = np.radians(90 - model["legs"][2]["foot"]["theta"])
    assert np.any(np.isfinite(time)) and np.any(np.isinf(time))
    np.testing.assert_allclose(dc[:, 0], static_sheet(latitude)[:, 0], atol=4e-11, rtol=0)
    np.testing.assert_allclose(dc[:, 1], 0.0, atol=1e-16)


def test_signed_strip():
    """Conserve parallel flux and cancel the equatorial order h."""
    edges = np.radians([-41, -33, -20, 10, 22, 33, 41])
    fac = closed_fac(edges)
    np.testing.assert_allclose(fac, closed_fac(edges, nodes=96), rtol=2e-11)
    np.testing.assert_allclose(fac, closed_fac(-edges[::-1])[::-1], rtol=2e-11)
    # The field-normal area per unit longitude is the integral
    # of |Br|/B against RI² cos(latitude) d(latitude).
    area = np.diff(np.sign(edges) * (np.sqrt(1 + 3 * np.sin(edges) ** 2) - 1))
    np.testing.assert_allclose(fac @ area / area.sum(), closed_fac(edges[[0, -1]]), rtol=1e-11)
    # For a thin equatorial strip the edge and radial polarization
    # fluxes cancel through order h. The FAC average is O(h).
    h = np.radians(0.1)
    np.testing.assert_allclose(closed_fac([-h, h]), 2 * closed_fac([-h / 2, h / 2]), rtol=5e-4)


def test_induced_current_on_closed_tubes():
    """Recover the small-s induced sheet and FAC independently."""
    options = dict(
        grid_options("budget"),
        max_order=0,
        flux_modes=(2, 0),
        rows=48,
        vacuum_degree=32,
        sheet_panels=(6, 2, 3, 3),
    )
    model = assemble(
        background("dipole", 4), **options, speed=0, incoming=axis_wave, sample_apex=probes()
    )
    time = delays(model)
    leg = model["legs"][0]
    h = 5e-5
    east, current = [], []
    for s in h * np.array([1, 2, 4]):
        state = solve(model, s, return_time=time)
        east.append(diagnose(model, state, s)["sheet"][0][:, 1])
        result = map_values(model, state, s, sample_rim=False, longitude_bins=4)
        current.append(result["fac"][8:29, 0] * 1e-9 / s)
    dc, slope = extrapolate(east, h)
    _, fac = extrapolate(current, h)
    target = closed_slope(np.radians(90 - leg["foot"]["theta"]))
    expected = closed_fac(np.linspace(-np.pi / 2, np.pi / 2, 38)[8:30])
    surface = leg["w"] * leg["foot"]["area"]
    normal = result["area"][8:29, 0]
    assert np.sqrt(surface @ abs(dc) ** 2 / surface.sum()) < 1e-10
    assert (surface @ abs(slope - target) ** 2) < 0.04**2 * (surface @ target**2)
    assert (normal @ abs(fac - expected) ** 2) < 0.04**2 * (normal @ expected**2)
