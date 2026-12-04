"""Independent source, geometry and full-jump checks of sheet fields."""

import numpy as np
import pytest
from kompe.math import backend_context
from scipy.integrate import quad_vec
from scripts.tools import check_igrf_sheet_field as sheet_fields
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_chart
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_radial_current import sheet_jump_components
from scripts.tools.check_igrf_sheet_field import (
    continuous_sheet_field,
    prepare_sheet_geometry,
    radial_return_field,
    sheet_curve,
    sheet_curve_integral,
)

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_curve_integral_matches_analytic_nearby_filaments():
    """Match exact finite radial filaments with unequal components."""
    directions = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    coefficients = directions[None]
    derivatives = np.zeros_like(coefficients)
    points = np.array([[OUTER - 1e-5, 4e-6, 1e-12], [0.2, 1.3, 0.1]])
    value, error = sheet_curve_integral(coefficients, derivatives, points, rtol=2e-8, atol=2e-10)
    projection = directions @ points.T
    perpendicular = points[None] - projection[..., None] * directions[:, None]
    distance_squared = np.sum(perpendicular**2, axis=-1)
    ends = np.array([INNER, OUTER])[:, None, None] - projection
    primitive = ends / (distance_squared[None] * np.sqrt(ends**2 + distance_squared[None]))
    expected = (
        np.cross(directions[:, None], perpendicular) * (primitive[0] - primitive[1])[..., None]
    )
    assert error <= max(2e-10, 2e-8 * np.max(abs(value)))
    np.testing.assert_allclose(value, expected, atol=2e-10, rtol=2e-8)


def test_radial_returns_match_independent_biot_savart_quadrature():
    """Check both return segments, including collinear observations."""
    lower = INNER * np.array([[1.0, 0, 0], [0, 1.0, 0]])
    upper = OUTER * np.array([[0.0, 0, 1.0], [1.0, 0, 0]])
    points = np.array([[1.2, 0.1, 0.3], [1.2, 0, 0]])
    actual = radial_return_field(points, lower, upper)
    expected = np.zeros_like(actual)
    for leg in range(2):
        for endpoint, limits in ((lower[leg], (0, INNER)), (upper[leg], (OUTER, np.inf))):
            n = endpoint / np.linalg.norm(endpoint)

            def integrand(s, n=n):
                delta = points - s * n
                return np.cross(n, delta) / np.linalg.norm(delta, axis=-1)[:, None] ** 3

            value, _ = quad_vec(integrand, *limits, epsabs=1e-12, epsrel=1e-12)
            expected[leg] += value
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=2e-12)


def test_continuous_dipole_sheet_matches_exact_piecewise_magnetic_field():
    """Recover the full analytic field on both sides, not an SH fit."""
    with backend_context("numpy"):
        geometry = prepare_sheet_geometry(dipole, radial_degree=12, longitudes=8)
        points = np.array([[1.2, 0.1, 0.3], [-0.7, 0.4, 0.9]])
        B, error = continuous_sheet_field(
            geometry, points, longitude_degree=0, rtol=1e-7, atol=1e-10
        )
    assert error["total_error_estimate"] == (
        2 * error["outer_error_estimate"] + error["integrated_inner_error_estimate"]
    )
    assert error["total_error_estimate"] <= error["requested_tolerance"]
    r = np.linalg.norm(points, axis=-1)
    rho2 = (points[:, :2] ** 2).sum(-1)
    inside = r**3 / rho2 < OUTER
    expected = (
        np.column_stack((-points[:, 1], points[:, 0], np.zeros(len(points))))
        / rho2[:, None]
        / OUTER**2
        * inside[:, None]
    )
    np.testing.assert_allclose(B.sum(axis=-1), expected, atol=2e-11, rtol=1e-10)


def test_sheet_rejects_unresolved_integrated_filament_error(monkeypatch):
    """Small outer error must not conceal an unresolved inner field."""
    geometry = dict(
        coefficients=np.array([[[[1.0, 0, 0]], [[0, 1.0, 0]]]]),
        derivatives=np.zeros((1, 2, 1, 3)),
        orders=np.array([0.0]),
        flux=np.array([1.0]),
    )
    monkeypatch.setattr(
        sheet_fields,
        "sheet_curve_integral",
        lambda c, ct, points, **kw: (np.zeros((2, len(points), 3)), 1.0),
    )
    with pytest.raises(RuntimeError, match="error budget exceeded"):
        continuous_sheet_field(
            geometry, np.array([[1.1, 0.3, 0.2]]), longitude_degree=0, rtol=2e-8, atol=2e-10
        )


def test_sheet_quadrature_handles_nearly_identical_radius_breakpoints():
    """Equal-radius probes must not exhaust adaptive subdivisions."""
    with backend_context("numpy"):
        geometry = prepare_sheet_geometry(dipole, radial_degree=16, longitudes=8)
        u = 1.494
        fraction = np.array([0.07, 0.33, 0.67, 0.93])
        r = u - (u - INNER) * fraction**2
        theta = np.arcsin(np.sqrt(r / u))
        v = np.array([0.0, 0.51, 1.13])
        points = np.stack(
            np.broadcast_arrays(
                r * np.sin(theta) * np.cos(v[:, None]),
                r * np.sin(theta) * np.sin(v[:, None]),
                r * np.cos(theta),
            ),
            axis=-1,
        ).reshape(-1, 3)
        # Roundoff in coordinate norms naturally produces these nearly
        # coincident radii; the geometry is not rounded or displaced.
        B, _ = continuous_sheet_field(
            geometry, points, longitude_degree=0, rtol=2e-6, atol=2e-8, probe_longitudes=v
        )
    expected = (
        np.cross([0, 0, 1], points) / np.sum(points[:, :2] ** 2, axis=-1)[:, None] / OUTER**2
    )
    np.testing.assert_allclose(B.sum(axis=-1), expected, atol=2e-9, rtol=2e-8)


def test_igrf_sheet_field_has_correct_current_balance_and_zero_divergence():
    """Differentiate B, retaining the unbalanced-source term."""
    with backend_context("numpy"):
        geometry = prepare_sheet_geometry(igrf_snapshot(), radial_degree=12, longitudes=24)
        x = np.array([1.2, 0.1, 0.3])
        h = 1e-3
        offsets = np.array([k * d for d in np.eye(3) for k in (-2, -1, 1, 2)])
        B, _ = continuous_sheet_field(
            geometry, x + h * offsets, longitude_degree=0, rtol=2e-8, atol=1e-11
        )
    B = B.reshape(3, 4, 3, 2)
    dx, dy, dz = (B[:, 0] - 8 * B[:, 1] + 8 * B[:, 2] - B[:, 3]) / (12 * h)
    curl = np.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
    divergence = dx[0] + dy[1] + dz[2]
    # Each separate half sheet has nonzero net current. Its Green
    # return has an origin source; curl B therefore includes the
    # compensating radial field. It cancels for balanced sources,
    # and must not be silently interpreted as physical gap FAC.
    mean_flux = geometry["flux"][0].real
    expected = -mean_flux * x / (2 * np.linalg.norm(x) ** 3)
    np.testing.assert_allclose(curl[:, 0], expected, atol=2e-8, rtol=1e-7)
    np.testing.assert_allclose(curl[:, 1], -expected, atol=2e-8, rtol=1e-7)
    np.testing.assert_allclose(curl.sum(axis=-1), 0, atol=2e-8)
    np.testing.assert_allclose(divergence, 0, atol=2e-8)


def test_igrf_sheet_recovers_required_poloidal_and_toroidal_jump():
    """A toroidal-only jump fails this actual-field source test."""
    with backend_context("numpy"):
        field = igrf_snapshot()
        geometry = prepare_sheet_geometry(field, radial_degree=16, longitudes=32)
        chart = apex_chart(field, OUTER, 0.0, -1, np.array([0.5]), step=1e-4)
        gu = chart["gradients"][0, 0]
        normal = gu / np.linalg.norm(gu)
        points = chart["positions"][0] + np.array([-0.01, -0.005, 0.005, 0.01])[:, None] * normal
        B, _ = continuous_sheet_field(
            geometry, points, longitude_degree=0, rtol=2e-8, atol=1e-10, probe_longitudes=[0.0]
        )
        B = B.sum(axis=-1)
        full, toroidal = sheet_jump_components(
            chart["positions"], chart["field"], chart["gradients"][:, 0]
        )
    full = full[0]
    coarse, fine = B[3] - B[0], B[2] - B[1]
    assert np.linalg.norm(full - toroidal[0]) / np.linalg.norm(full) > 0.05
    assert np.linalg.norm(fine - full) < 0.55 * np.linalg.norm(coarse - full)
    assert np.linalg.norm(2 * fine - coarse - full) / np.linalg.norm(full) < 3e-5


def test_interpolated_igrf_sheet_geometry_refines_toward_actual_field_lines():
    """Check alignment off the nodes and exact sphere radii."""
    errors = []
    with backend_context("numpy"):
        field = igrf_snapshot()
        for degree, count in ((8, 16), (12, 24), (16, 32), (20, 48)):
            geometry = prepare_sheet_geometry(field, radial_degree=degree, longitudes=count)
            maximum = 0.0
            for v in (0.137, 0.941, 1.917, 4.123):
                phase = np.exp(1j * geometry["orders"] * v)
                coefficients = np.einsum("rlvc,v->rlc", geometry["coefficients"], phase).real
                derivatives = np.einsum("rlvc,v->rlc", geometry["derivatives"], phase).real
                t = np.sqrt(OUTER - INNER) * np.array([0.13, 0.47, 0.83])
                X, Xt = sheet_curve(coefficients, derivatives, t)
                np.testing.assert_allclose(
                    np.linalg.norm(X, axis=-1),
                    np.broadcast_to((OUTER - t * t)[:, None], X.shape[:-1]),
                    atol=1e-15,
                )
                B = field(X)[0]
                relative = np.linalg.norm(np.cross(Xt, B), axis=-1) / (
                    np.linalg.norm(Xt, axis=-1) * np.linalg.norm(B, axis=-1)
                )
                maximum = max(maximum, float(relative.max()))
            errors.append(maximum)
    assert errors[-1] < 1e-6
    assert errors[-1] < errors[0] / 100


@pytest.mark.parametrize(("leg", "direction"), [(0, -1), (1, 1)])
def test_continuous_source_strength_matches_physical_delta_jacobian(leg, direction):
    """Check K=B0/|grad u|, not just the direction of the current."""
    with backend_context("numpy"):
        field = igrf_snapshot()
        geometry = prepare_sheet_geometry(field, radial_degree=24, longitudes=64)
        v, step = 0.941, 1e-5
        chart = apex_chart(field, OUTER, v, direction, np.array([0.5]), step=1e-4)
        t = np.sqrt(OUTER - np.linalg.norm(chart["positions"][0]))
        positions = []
        for offset in (-step, 0, step):
            phase = np.exp(1j * geometry["orders"] * (v + offset))
            coefficients = np.einsum("rlvc,v->rlc", geometry["coefficients"], phase).real
            derivatives = np.einsum("rlvc,v->rlc", geometry["derivatives"], phase).real
            X, Xt = sheet_curve(coefficients, derivatives, t)
            positions.append(X[leg])
            if offset == 0:
                tangent = Xt[leg]
                flux = (geometry["flux"] @ phase).real
        Xv = (positions[2] - positions[0]) / (2 * step)
        actual = direction * flux * tangent / np.linalg.norm(np.cross(tangent, Xv))
        expected = chart["field"][0] / np.linalg.norm(chart["gradients"][0, 0])
    np.testing.assert_allclose(positions[1], chart["positions"][0], atol=1e-9, rtol=0)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-8
