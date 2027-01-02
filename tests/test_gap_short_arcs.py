"""Equatorial closure in the stiff global solve."""

import numpy as np
import pytest
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import background, sheet
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.matched_study import delays
from experiments.gap_native.reduced import discretization
from experiments.gap_native.sc_electrojet import RE, arc_correction, short_fraction
from experiments.gap_native.short_arcs import add_zonal_response, excess_conductance

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_subshell_fraction():
    """Handle a cutoff inside a layer and reversed interfaces."""
    r = np.array([[2, 2, 6, 7, 7], [7, 7, 6, 2, 2]])
    f = short_fraction(r, 3)
    np.testing.assert_array_equal(f[0], [1, 0.25, 0, 0])
    np.testing.assert_array_equal(f[0], f[1, ::-1])
    for invalid in (0, np.inf, 1j):
        with pytest.raises(ValueError):
            short_fraction(r, invalid)


def test_disjoint_polarization_groups():
    """Recover the two variational bounds and an intermediate case."""
    p = np.array([2.0, 3.0, 1.0])
    h = np.array([9.0, 6.0, 1.0])
    f = np.array([1.0, 0.25, 0.0])
    common = h.sum() ** 2 / p.sum()
    upper = np.sum(h * h / p)
    local = f @ (h * h / p) + ((1 - f) @ h) ** 2 / ((1 - f) @ p)
    d = excess_conductance(p, h, f)
    assert np.isclose(common + d, local)
    assert 0 < d < upper - common
    assert np.isclose(excess_conductance(p, -h, 1), upper - common)
    assert excess_conductance(p, h, 0) == 0
    assert excess_conductance(p, p * 3, f) == 0
    assert excess_conductance([0.0, 0.0], [0.0, 0.0], 1.0) == 0.0
    for args in ((p, h, 1.1), (p, -h, np.nan), (p * 0, h, f), (-p, h, 0)):
        with pytest.raises(ValueError):
            excess_conductance(*args)


def test_tensor_and_radial_field_at_and_away_from_equator():
    """Check the split, work and ideal constraint on each ray."""
    field = np.array([[0.0, -1.0, 0.0], [0.2, -0.9, 0.4], [-0.3, -0.8, -0.4]])
    foot = sheet(
        None,
        dict(field=field, theta=np.ones(3), phi=np.ones(3)),
        speed=0,
        pedersen=4.0,
        hall=12.0,
        stream=np.empty((3, 2, 0)),
    )
    d = np.array([80.0, 65.0, 0.0])
    R = foot["R"].copy()
    new = add_zonal_response(foot, d)
    assert add_zonal_response(foot, d * 0) is foot
    np.testing.assert_array_equal(R, foot["R"])
    np.testing.assert_array_equal(R[2], new["R"][2])
    assert np.isclose(new["R"][0, 1, 1], 1 / (4 + 12**2 / 4 + 80))
    for j, b in enumerate(field):
        east = np.array([b[2], -b[1]]) / np.linalg.norm(b[1:])
        k = np.array([3.0 + 1j, 5.0 - 2j])
        e = new["R"][j] @ k
        er = new["radial"][j] @ k
        residual = k - d[j] * east * (east @ e)
        np.testing.assert_allclose(e, R[j] @ residual, atol=1e-15)
        assert abs(er - foot["radial"][j] @ residual) < 1e-15
        assert abs(b @ np.r_[er, e]) < 1e-15
        work = np.vdot(k, e).real
        assert work > 0
        assert np.isclose(
            work, np.vdot(residual, R[j] @ residual).real + d[j] * abs(east @ e) ** 2
        )
    with pytest.raises(ValueError):
        add_zonal_response(foot, -d)


def test_integrated_stiff_work_and_noop():
    """Verify exact zero limit and conservation with incoming waves."""
    chart = background("dipole", 12)
    opts = discretization(3, 2, rows=12, cells=8)
    opts.update(
        order=0,
        speed=0,
        incoming=cap_signal,
        fast_modes=(3, 2),
        flux_modes=(2, 1),
        vacuum_degree=16,
        trace_modes=(16, 5),
        sheet_panels=(4, 2, 2, 2),
    )
    s = 0.06 + 0.2j
    original = assemble(chart, **opts)
    zero = assemble(chart, **opts, zonal_excess=lambda t, f: np.zeros_like(t))
    np.testing.assert_array_equal(
        solve(original, s, return_time=delays(original))["z"],
        solve(zero, s, return_time=delays(zero))["z"],
    )
    changed = assemble(
        chart,
        **opts,
        closed_rows=18,
        equatorial_knots=(0.06,),
        zonal_excess=lambda t, f: 100 * np.exp(-(((t - 90) / 3) ** 2)),
    )
    assert len(changed["legs"][0]["w"]) == 18 * 12
    assert len(changed["legs"][2]["w"]) == 12 * 12
    assert len(changed["H"]) == len(original["H"]) + 10
    check = diagnose(changed, solve(changed, s, return_time=delays(changed)), s)
    assert check["joule"] > 0 and check["error"] < 1e-11
    with pytest.raises(ValueError, match="knots"):
        assemble(chart, **opts, equatorial_knots=(0.09, 0.05))
    with pytest.raises(ValueError, match="stiff"):
        assemble(chart, **dict(opts, speed=10.0), zonal_excess=lambda t, f: t * 0)


def test_parabolic_path_length():
    """Integrate two uniform layers with different Hall ratios."""
    z = np.array([90.0, 91.0, 93.0]) * 1000
    # Midpoint apices at 90.5 and 92 km. The second path meets
    # lengths proportional to sqrt(2)-1 and 1 in the two layers.
    apex = RE + z
    p = np.array([1.0, 4.0, 3.0])
    h = np.array([4.0, 2.0, 3.0])
    f = np.array([1.0, 1.0, 0.0])
    u = np.sqrt(2) - 1
    c = (4 * u + 1) / (u + 2)
    d = excess_conductance(p, h, f) + arc_correction(z, apex, p, h, f)
    expected = h[0] * 4 + h[1] * c + h[2] ** 2 / p[2] - h.sum() ** 2 / p.sum()
    assert np.isclose(d, expected)
    assert arc_correction(z, apex, p, h, f * 0) == 0
    assert np.isclose(arc_correction(z, apex, p, 3 * p, f), 0)
    with pytest.raises(ValueError, match="increasing"):
        arc_correction(z[::-1], apex, p, h, f)
