"""Sign, geometry and units of history ribbon diagnostics."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_ribbon_history import (
    history_fields,
    ribbon_flux,
    steady_endpoint_checks,
)
from scripts.tools.check_igrf_source_solve import (
    chart_quadrature,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_boundary_history_ribbon_additions_are_the_complete_potential_gradient():
    """Check every coordinate block against an independent scalar.

    No large saved history or precomputed magnetic map is needed. The
    Added lower harmonics, regional jumps, upper traces and source
    corrections must each appear once. Differentiating the scalar also
    checks the radial powers and signs used by the volume ribbon check.
    """
    driver = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_potential_audit_2026-10-14/ribbon_check.py"
    )
    evaluate = runpy.run_path(str(driver))["potential_correction"]
    lower = SHBasis(13, 13, legendre_method="scipy")
    full = SHBasis(16, 16, legendre_method="scipy")
    ell, low_ell = np.asarray(full.n), np.asarray(lower.n)
    start = lower.coefficient_count + 2
    stop = start + 2
    size = stop + 2
    random = np.random.default_rng(287)
    jump = random.normal(size=(full.coefficient_count, 2)) * 1e-3
    jump[ell <= 13] = 0
    upper = random.normal(size=jump.shape) * 1e-3
    correction = random.normal(size=(full.coefficient_count, size)) * 1e-4
    history = dict(
        H=np.empty((size, size)),
        lower_potential_degree=13,
        lower_interface_degree=16,
        lower_interface_coefficients=jump,
        upper_interface_start=start,
        upper_interface_degree=16,
        upper_interface_coefficients=upper,
        boundary_correction_degree=16,
        boundary_correction_coefficients=correction,
        reference_embedding=np.zeros((168, size)),
    )

    def scalar(points):
        r, _, Y, _ = spherical_arrays(points, full)
        regular = Y * (r[:, None] / OUTER) ** ell
        lower_scalar = (
            -INNER
            / (ell + 1)
            * Y
            * (
                (INNER / r[:, None]) ** (ell + 1)
                - (INNER / OUTER) ** (ell + 1) * (r[:, None] / OUTER) ** ell
            )
        )
        result = regular @ correction
        result[:, 168 : lower.coefficient_count] += lower_scalar[:, (ell > 12) & (ell <= 13)]
        result[:, lower.coefficient_count : start] += lower_scalar @ (
            -ell[:, None] * (ell[:, None] + 1) / (INNER * (2 * ell[:, None] + 1)) * jump
        )
        result[:, start:stop] += regular @ upper
        return result

    assert np.sum(low_ell > 12) == lower.coefficient_count - 168
    points = np.array([[1.04, 0.27, 0.36], [-0.47, 1.18, -0.32]])
    step = 1e-5
    expected = np.stack(
        [(scalar(points + step * e) - scalar(points - step * e)) / (2 * step) for e in np.eye(3)],
        axis=1,
    )
    actual = evaluate(history, points, 16)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-9)
    derivative = np.stack(
        [
            (evaluate(history, points + step * e, 16) - evaluate(history, points - step * e, 16))
            / (2 * step)
            for e in np.eye(3)
        ],
        axis=1,
    )
    np.testing.assert_allclose(derivative, derivative.swapaxes(1, 2), atol=3e-8)
    np.testing.assert_allclose(np.einsum("piik->pk", derivative), 0, atol=3e-8)


@pytest.mark.parametrize("degree", [2, 4])
def test_history_uses_actual_lower_potential_degree(degree):
    """Upper enrichment must neither duplicate nor omit lower modes."""
    with backend_context("numpy"):
        basis = SHBasis(degree, degree, legendre_method="scipy")
        upper = SHBasis(5, 5, legendre_method="scipy")
        points = np.array([[1.12, 0.2, 0.31], [-0.7, 0.9, -0.21]])
        size = basis.coefficient_count + upper.coefficient_count
        history = dict(
            upper_degree=np.array(5),
            coordinates=np.empty((0, 0)),
            upper_grazing_lifting=np.empty((0, size)),
        )
        maps = dict(
            points=points,
            footprint=np.empty((2, 4, 0)),
            magnetic=np.empty((2, 3, 0)),
            upper_potential=np.empty((2, 4, 0)),
        )
        magnetic, current = history_fields(history, maps, basis)
        expected = np.concatenate(
            (
                potential_field_array(points, basis),
                regular_upper_potential(points, upper, above_degree=degree)[0],
            ),
            axis=-1,
        )
        np.testing.assert_array_equal(magnetic, expected)
        assert current is None


@pytest.mark.parametrize("direction", [-1, 1])
def test_ribbon_flux_matches_full_cartesian_faraday(direction):
    """Uniform Bdot and ideal E on a nonorthogonal vertical chart.

    X=(u,v,s+u*v), B0=z. The independently given field
    E=(c*v/2-b*z, -c*u/2+a*z,0) has curl(E)=-(a,b,c).
    The longitudinal Bdot=c tests the separate seed normal equation;
    transverse Bdot tests both signs of the ribbon traversal.
    """
    u, v = 0.4, -0.3
    nodes, weights = roots_legendre(5)
    start, end = (0.2, 1.3) if direction == 1 else (1.3, 0.2)
    s = (start + end) / 2 + nodes * (end - start) / 2
    jac = np.broadcast_to([[1, 0, v], [0, 1, u], [0, 0, 1]], (len(s), 3, 3))
    rates = np.array([[0.7, -0.1], [-0.2, 0.3], [0.5, 0.8]])
    magnetic = np.broadcast_to(rates, (len(s), *rates.shape))
    flux = ribbon_flux(jac, magnetic, weights * (end - start) / 2)

    def electric(s):
        z = s + u * v
        a, b, c = rates
        return np.stack((c * v / 2 - b * z, -c * u / 2 + a * z, np.zeros_like(a)))

    difference = jac[0, :2] @ (electric(end) - electric(start))
    np.testing.assert_allclose(difference + flux, 0, atol=3e-16)
    # Coordinate stretch changes the Jacobian and quadrature interval
    # together, not the physical integrated flux.
    stretched = jac.copy()
    stretched[:, 2] *= 4
    np.testing.assert_allclose(ribbon_flux(stretched, magnetic, weights * (end - start) / 8), flux)


def test_closed_ribbon_reverses_the_first_leg():
    """Two apex-to-end integrals join as minus leg0 plus leg1."""
    nodes, weights = roots_legendre(5)
    rates = np.array([0.7, -0.2, 0.5])
    fluxes = []
    endpoints = []
    for length in (-1.3, 0.7):
        jac = np.broadcast_to([[1, 0, 0], [0, 1, 0], [0, 0, length]], (len(nodes), 3, 3))
        fluxes.append(ribbon_flux(jac, np.broadcast_to(rates, (len(nodes), 3)), weights / 2))
        endpoints.append(np.array([-rates[1] * length, rates[0] * length]))
    np.testing.assert_allclose(endpoints[1] - endpoints[0] - fluxes[0] + fluxes[1], 0, atol=3e-16)


def test_area_norm_accepts_a_known_ideal_dipole_potential():
    """Phi=sin(theta)^2/r is constant on each dipole field line."""
    geometry = {
        region: prepare_tube_geometry(dipole, region, degree=20, along_degree=16, longitudes=4)
        for region in ("closed", "cap")
    }
    lower, upper = (
        chart_quadrature(geometry, domain, order=6, longitudes=12) for domain in ("inner", "upper")
    )

    def electric(x):
        r = np.linalg.norm(x, axis=-1)
        n = x / r[:, None]
        # Analytic -grad[(x^2+y^2)/r^3], not ribbon reconstruction.
        return ((1 - 3 * n[:, 2] ** 2)[:, None] * n + 2 * n[:, 2, None] * np.array([0, 0, 1])) / r[
            :, None
        ] ** 2

    checks = steady_endpoint_checks(
        geometry, dipole, lower, upper, electric(lower["points"]), electric(upper["points"])
    )
    assert len(checks) == 3
    assert max(c["relative_area_norm"] for c in checks) < 2e-6
    selected = lower["region"] == 0
    closed = {k: v[selected] for k, v in lower.items()}
    closed_checks = steady_endpoint_checks(
        geometry, dipole, closed, {}, electric(closed["points"]), None
    )
    assert closed_checks == checks[:1]
