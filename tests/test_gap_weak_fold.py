"""Equatorial IGRF chart derivatives and currents on short lines."""

import numpy as np
import pytest
from experiments.gap_native.continuity_return import RM
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.matched_study import TOP, delays, smooth_wave
from experiments.gap_native.weak_fold import match_fold

from pynamit.geomagnetism.field_lines import _unit_field
from pynamit.geomagnetism.open_flux import _descend
from pynamit.simulation.electrodynamics.gap_tubes import _direction

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def chart():
    """Keep a deliberately modest interpolation order."""
    return background("igrf", 8, radial=10, latitude=22)


@pytest.mark.parametrize("regular", [False, True])
def test_new_chart(chart, regular):
    """Preserve both original tables, the apex and the polar slope."""
    before = {s: tuple(x.copy() for x in pair) for s, pair in chart["tables"].items()}
    fixed = match_fold(chart, regular_current=regular)
    radius = np.array([1.0, 1.2, 3.5])[:, None] * np.ones(len(chart["phi"]))
    for side in (-1, 1):
        for old, saved in zip(chart["tables"][side], before[side], strict=True):
            np.testing.assert_array_equal(old, saved)
        for beta, keys in [(0, (0, 1, 3)), (np.pi / 2, (0, 1, 2, 3))]:
            angle = np.full_like(radius, beta)
            original = _direction(chart, side, radius, angle)
            corrected = _direction(fixed, side, radius, angle)
            for key in keys:
                np.testing.assert_allclose(corrected[key], original[key], atol=3e-12)
    with pytest.raises(ValueError, match="IGRF"):
        match_fold(background("dipole", 8))


@pytest.mark.parametrize("side", [-1, 1])
def test_field_line(chart, side):
    """Compare the RI derivatives with the field and a direct trace."""
    fixed = match_fold(chart)
    angle = np.array([0, 5e-5, 1e-4])[:, None] * np.ones(len(chart["phi"]))
    e, er, ea, _ = _direction(fixed, side, np.ones_like(angle), angle)
    # At fixed L the derivative of r is -2r tan β. Both tangents
    # must follow the true field with at least quadratic accuracy.
    t = side * (ea - 2 * np.tan(angle)[..., None] * (e + er))
    t /= np.linalg.norm(t, axis=2, keepdims=True)
    b = _unit_field(chart["field"], RI * e.reshape(-1, 3)).reshape(t.shape)
    error = np.max(abs(t - b), axis=(1, 2))
    assert error[0] < 1e-12
    assert error[1] < 0.3 * error[2] + 1e-12

    # Also check the speed in β. Start from the same apex L=RI
    # and trace a tiny arc to a sphere just inside the fold.
    radius = np.cos(angle[2:]) ** 2
    direction = _direction(fixed, side, radius, angle[2:])[0]
    direct = _descend(chart["field"], RI * e[0], RI * radius[0], np.full(len(e[0]), side))
    np.testing.assert_allclose(RI * radius[0, :, None] * direction[0], direct, rtol=0, atol=5e-4)


def test_short_line_current(chart):
    """The full sheet current must approach one value on both legs."""
    q = np.array([1e-5, 1e-4, 1e-3])
    apex = RI / (1 - q**2 * (1 - RI / RM))
    model = assemble(
        match_fold(chart),
        speed=0,
        incoming=smooth_wave,
        sample_apex=apex,
        rows=12,
        cells=16,
        degree=3,
        radial=3,
        order=6,
        travel_time=True,
        arc_top=TOP,
        light_background=True,
    )
    s = (1 + 2j * np.pi) / 10
    state = solve(model, s, return_time=delays(model))
    result = diagnose(model, state, s)
    assert result["error"] < 1e-11
    probes = model["legs"][0]["w"] == 0
    north, south = [k[probes].reshape(len(q), -1, 2) for k in result["sheet"][:2]]
    scale = np.linalg.norm(north[-1])
    assert scale > 0
    for i in (0, 1):
        assert np.linalg.norm(north[i] - south[i]) < 10 * q[i] * scale
        assert np.linalg.norm(north[i] - north[-1]) < 0.01 * scale


def test_limit_separates_singular_flux_and_finite_current():
    """Detect a constant numerator even for a finite slope ratio."""
    from experiments.gap_native.weak_fold import current_limit

    q = np.arange(1, 7) * 0.001
    x = q[:, None]
    phi = np.arange(12) * np.pi / 6
    G = (2 + 3 * x) * np.sin(2 * phi)
    polar = (1j + x) * np.cos(2 * phi)
    F = (-(4 + 1j) * x + 2 * x**2) * np.cos(2 * phi)
    area = x * (1 + 0.2 * np.sin(phi))
    expected = -11 * np.cos(2 * phi) / (1 + 0.2 * np.sin(phi))
    for cusp in (0, 0.25):
        residual, j = current_limit(q, F + cusp * x, G, polar, area)
        np.testing.assert_allclose(residual, -cusp, atol=1e-11)
        np.testing.assert_allclose(j, expected, atol=1e-8)
    with pytest.raises(ValueError, match="five"):
        current_limit(q[:4], F[:4], G[:4], polar[:4], area[:4])


def test_igrf_equatorial_parity(chart):
    """Check the flux balance before dividing by normal area."""
    from experiments.gap_native.continuity_return import SEP
    from experiments.gap_native.weak_fold import fold_currents

    q = np.arange(1, 13) * 0.0005
    apex = RI / (1 - q**2 * (1 - RI / RM))
    options = dict(
        speed=0,
        incoming=smooth_wave,
        sample_apex=apex,
        rows=16,
        cells=16,
        degree=3,
        radial=3,
        order=6,
        travel_time=True,
        arc_top=TOP,
        light_background=True,
        sheet_panels=(3, 1, 2, 2),
        flux_modes=(1, 1),
        separatrix=SEP,
        vacuum_degree=16,
    )
    with pytest.raises(ValueError, match="panels"):
        assemble(chart, regular_current=True)
    regular = assemble(chart, regular_current=True, **options)
    control = assemble(match_fold(chart), **options)
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        values = []
        for model in (control, regular):
            state = solve(model, s, return_time=delays(model))
            d = diagnose(model, state, s)
            assert max(d["error"], d["div"]) < 1e-10
            values.append(fold_currents(model, state, s, d["sheet"], q))
        raw, (residual, j) = values
        assert np.linalg.norm(residual) < 1e-4 * np.linalg.norm(raw[0])
        assert np.linalg.norm(j[0] + j[1]) < 0.01 * np.linalg.norm(j)
        _, near = fold_currents(regular, state, s, d["sheet"], q[:6])
        assert np.linalg.norm(near - j) < 0.01 * np.linalg.norm(j)
        with pytest.raises(ValueError, match="sample_apex"):
            fold_currents(regular, state, s, d["sheet"], q + 1e-5)
