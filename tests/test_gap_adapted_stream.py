"""Continuity, magnetic moments and work of the equatorial stream."""

import numpy as np
import pytest
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_induction import diagnose, solve
from experiments.gap_native.sc_replay import (
    RM,
    SEP,
    TOP,
    assemble,
    background,
    delays,
    discretization,
    geometry,
)
from experiments.gap_native.weak_stream import (
    conductance_stream,
    shapes,
    sheet_splines,
    sheet_stream,
)
from scipy.integrate import quad

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def excess(theta, phi):
    """Specify a compact band with day-night contrast."""
    y = np.cos(np.deg2rad(theta))
    return 85 * np.maximum(1 - (y / 0.16) ** 2, 0) ** 2 * (1 + 0.55 * np.cos(np.deg2rad(phi)))


def test_even_current_odd_stream():
    """Check neutrality of the shape normalization and fold parity."""
    chart = background("dipole", 12)
    p = conductance_stream(chart, RM, 24, excess)
    y = np.linspace(-1, 1, 345)
    np.testing.assert_allclose(p(-y), -p(y), atol=2e-14)
    np.testing.assert_allclose(p([-1.0, 0.0, 1.0]), [-1.0, 0.0, 1.0], atol=2e-14)
    assert p(y, 1).min() >= -1e-13
    assert p(0, 1) > 0 and p(0, 2) == 0
    for d in (0, 1, np.nan, -1):
        with pytest.raises(ValueError):
            conductance_stream(chart, RM, 24, lambda t, f, d=d: d * np.ones_like(t))


def test_dipole_components_and_flux():
    """Test actual sheet vectors against the two derivatives of χ."""
    chart = background("dipole", 12)
    p = conductance_stream(chart, RM, 24, excess)
    b = sheet_splines(dict(rm=RM, arc_top=TOP), SEP, (4, 2, 2, 2), regular_current=True)
    # Last column is P(y)(1-y²)sin(2φ). Integrate each derivative
    # independently to check the charge flux around a rectangle.
    for opened in (False, True):
        for side in (1, -1):
            leg = geometry(chart, RM, 18, 3, opened, side)
            sheet = leg["sheet"]
            t, f = np.radians(sheet["theta"]), np.radians(sheet["phi"])
            y = np.cos(t)
            u = np.sin(t)
            S = sheet_stream(chart, leg, b, 2, profile=p)[:, :, -1]
            south = -2 * u * np.cos(2 * f) * p(y)
            east = -u * (u**2 * p(y, 1) - 2 * y * p(y)) * np.sin(2 * f)
            np.testing.assert_allclose(S, np.stack([south, east], axis=-1), atol=2e-11)

    def trace(y, phi):
        return shapes(b, np.array([y]), np.array([phi]), 2, profile=p)[0, :, -1]

    lo, hi = -0.071, 0.136
    left, right = 0.11, 1.03
    north = quad(lambda f: trace(hi, f)[2] - trace(lo, f)[2], left, right)[0]
    east = quad(lambda y: trace(y, right)[1] - trace(y, left)[1], lo, hi, points=p.x)[0]
    assert abs(east) > 0.1 and abs(north - east) < 1e-12


def test_stiff_model_magnetic_work_and_normalization():
    """Check n=1 independently and verify the full work identity."""
    chart = background("dipole", 12)
    opts = discretization(3, 2, rows=12, cells=8)
    opts.update(
        order=0,
        speed=0,
        incoming=cap_signal,
        closed_rows=24,
        fast_modes=(3, 2),
        flux_modes=(2, 1),
        vacuum_degree=16,
        trace_modes=(16, 5),
        sheet_panels=(4, 2, 2, 2),
    )
    with pytest.raises(ValueError, match="adapted"):
        assemble(chart, **opts, adapted_stream=True)
    opts.update(zonal_excess=excess)
    model = assemble(chart, **opts, adapted_stream=True)
    space = model["space"]
    p = space["sheet_profile"]
    basis = space["trace_basis"]
    j = len(space["sheet_spline"].c) - 1
    mode = (basis.n == 1) & (basis.m == 0)
    expected = 1.5 * quad(lambda y: y * p(y), -1, 1, points=p.x)[0]
    np.testing.assert_allclose(space["trace_projection"][mode, j], expected, atol=1e-11, rtol=0)
    assert len(model["f"]) == 5 * (j + 2) - 1
    z = 0.05 + 0.18j
    state = solve(model, z, return_time=delays(model))
    work = diagnose(model, state, z)
    assert work["joule"] > 0 and work["error"] < 1e-11
    assert np.linalg.norm(state["z"][-len(model["f"]) :][j :: j + 2]) > 1e-9


def test_refined_chart_preserves_zonal_gauge():
    """The gauge leaves even moments of an odd stream zero."""
    from experiments.gap_native.weak_stream import sheet_projection
    from kompe import SHBasis

    from pynamit.simulation.electrodynamics.gap_tubes import _periodic

    chart = background("dipole", 12)
    p = conductance_stream(chart, RM, 24, excess)
    # A chart symmetric across the equator, with the last resolved
    # cosine in x. Its derivative vanishes on all 12 coarse meridians.
    phi = np.radians(chart["phi"])
    chart["tables"] = {}
    for side in (1, -1):
        tab = np.zeros((len(phi), 2, 2, 3))
        tab[:, 0, 0, 0] = (np.cos(phi) + 0.02 * np.cos(6 * phi)) / 2
        tab[:, 0, 0, 1] = np.sin(phi) / 2
        tab[:, 0, 1, :2] = -tab[:, 0, 0, :2]
        tab[:, 0, :, 2] = side / 2
        chart["tables"][side] = (tab, _periodic(tab, 1))
    basis = SHBasis(24, 7)
    space = dict(rm=RM, arc_top=TOP, interior_basis=basis)
    spline = sheet_splines(space, SEP, (6, 3, 3, 3), regular_current=True)
    Q = sheet_projection(chart, space, spline, 0, profile=p)
    even = (basis.n == 5) & (basis.m == 5)
    assert np.max(abs(Q[even, -1])) < 1e-9
