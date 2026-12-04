"""Finite-width observations integrate the same closed Faraday loops."""

import numpy as np
import pytest
from scipy.special import roots_legendre
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry, tube_jacobian
from scripts.tools.closed_ribbon_bundle import INNER, OUTER, ClosedRibbonBundle, bundle_radii

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("width", [0, 0.02, 0.16])
def test_translated_arcs_and_endpoints_obey_integration_by_parts(width):
    """Leg density is the signed derivative of the arc weight."""
    bundle = ClosedRibbonBundle(1.35, 0.7, 0.13, 0.02 if width else 0, width)
    (v, arc, _), (ends, signed, _) = bundle.longitude_rule(16)
    assert arc.sum() == pytest.approx(bundle.span, abs=2e-15)
    assert signed.sum() == pytest.approx(0, abs=2e-15)
    np.testing.assert_allclose(signed @ np.sin(3 * ends), -arc @ (3 * np.cos(3 * v)), atol=5e-15)


@pytest.fixture(scope="module")
def geometry():
    """Trace the closed dipole lines used by both flux calculations."""
    return {
        "closed": prepare_tube_geometry(dipole, "closed", degree=20, along_degree=16, longitudes=4)
    }


@pytest.mark.parametrize("width", [0, 200])
def test_uniform_magnetic_flux_by_independent_area_and_perimeter(geometry, width):
    """Compare flux through a curved area with its edge integral."""
    b = ClosedRibbonBundle.at_footprint(
        geometry, 1.34, 0.7, 0.18, fwhm_km=width, earth_radius_km=6371.2
    )
    # For any uniform B, A = B cross x / 2; test all three orientations.
    area_via_A, gauge = np.zeros(3), np.zeros(3)
    for table, line, omega in b.boundary_arcs(geometry, 16):
        area_via_A += np.cross(table["points"], line).sum(axis=0) / 2
        gauge += line.sum(axis=0)
        assert (omega is None) == (width == 0)
    for radius, dr in zip(*bundle_radii([b], 28), strict=True):
        for points, line, omega in b.shell_crossings(geometry, radius, 16):
            area_via_A += dr * np.cross(points, line).sum(axis=0) / 2
            gauge += dr * line.sum(axis=0)
            if width:
                assert np.all(omega > 0)
    # Direct product quadrature over translated physical surfaces in
    # (u, longitude center, longitude along arc, field-line fraction).
    # No shell crossing, convolution or vector potential is needed.
    z, w = roots_legendre(12)
    pdf = w * 35 / 32 * (1 - z * z) ** 3
    u, wu = (b.apex + b.du * z, pdf) if width else ([b.apex], [1.0])
    shift, ws = (b.dv * z, pdf) if width else ([0], [1.0])
    area = np.zeros(3)
    for apex, weight in zip(u, wu, strict=True):
        angle = np.arcsin(np.sqrt((apex - INNER) / (OUTER - INNER)))
        v = b.longitude + np.asarray(shift)[:, None] + b.span * z[None, :] / 2
        vv, f = np.broadcast_arrays(v[..., None], (z + 1) / 2)
        labels = np.column_stack((np.full(vv.size, angle), vv.ravel(), f.ravel()))
        _, J = tube_jacobian(geometry["closed"], labels)
        measure = (
            weight * np.asarray(ws)[:, None, None] * w[None, :, None] * w * b.span / 4
        ).ravel()
        for side, sign in ((0, -1), (1, 1)):
            area += sign * (measure @ np.cross(J[:, 2, side], J[:, 1, side]))
    assert np.linalg.norm(area) > 1e-3
    np.testing.assert_allclose(area_via_A, area, rtol=4e-7, atol=5e-9)
    np.testing.assert_allclose(gauge, 0, atol=1.5e-8)


def test_requested_bundle_must_not_cross_the_separator(geometry):
    """Do not change an observation by trimming it at the separator."""
    with pytest.raises(ValueError, match="fit on closed"):
        ClosedRibbonBundle.at_footprint(
            geometry, 1.49, 0.7, 0.15, fwhm_km=250, earth_radius_km=6371.2
        )


def test_split_arc_integrates_the_same_current_through_a_trace_knot(geometry):
    """Integrate a kink in a trace without changing its footprint."""
    b = ClosedRibbonBundle(1.34, 0.7, 0.18, 0.04, 0.02)
    knot = b.apex + b.du / 5

    def integral(order, breaks):
        t, dl, _ = next(b.boundary_arcs(geometry, order, apex_breaks=breaks))
        angle = t["labels"][:, 0]
        u = INNER + (OUTER - INNER) * np.sin(angle) ** 2
        return np.maximum(u - knot, 0) @ dl

    fine = integral(18, [knot])
    assert np.linalg.norm(fine) > 1e-4
    np.testing.assert_allclose(integral(8, [knot]), fine, rtol=1e-10, atol=1e-13)
    assert np.linalg.norm(integral(8, []) - fine) > 1e-8
