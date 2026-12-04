"""Independent dipole limits of the actual-field current quadrature.

The diagnostic uses numerical apex locations and traced intersections.
These references instead use r=u*sin(theta)**2 and an analytic delta
Jacobian. They test projection, not a loaded IGRF evolution solution.
"""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.math import backend_context, get_array_module, get_backend
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_field import (
    APEX_SUPPORT_LIMIT,
    field_line_current_coefficients,
)
from scripts.tools.check_igrf_current_induction import (
    current_mapping_data,
    induction_fields,
    seeded_potential,
)
from scripts.tools.check_igrf_current_reconstruction import (
    magnetic_field_operator,
    sheet_observable_checks,
)
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, spherical_frame
from scripts.tools.check_igrf_mapping import igrf_snapshot

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators


def dipole(position):
    """Return a unit z dipole in the IGRF audit's field tuple."""
    x = np.asarray(position)
    r = np.linalg.norm(x, axis=-1)
    B = 3 * x * x[..., 2, None] / r[..., None] ** 5 - np.array([0, 0, 1]) / r[..., None] ** 3
    return B, None, None


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_traced_sphere_measure_matches_dipole_flux_coordinates():
    """Recover the independent analytic area Jacobian on both legs."""
    radius = 1.12
    u = np.array([radius + 0.001, 1.5, 2.1])
    v = np.array([0.3, 1.2, 4.0])
    position, B, area = apex_sphere_samples(dipole, u, v, radius)
    mu = np.sqrt(1 - radius / u)
    np.testing.assert_allclose(np.linalg.norm(position, axis=-1), radius, rtol=2e-12)
    np.testing.assert_allclose(
        abs(position[..., 2]) / radius, np.broadcast_to(mu, (2, 3)), rtol=2e-8
    )
    np.testing.assert_allclose(area, np.broadcast_to(radius / (2 * u**2 * mu), (2, 3)), rtol=2e-8)
    np.testing.assert_allclose(B, dipole(position)[0])
    with pytest.raises(ValueError, match="strictly above"):
        apex_sphere_samples(dipole, [radius], [0.0], radius)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("sheet", [False, True])
def test_current_moments_match_independent_surface_and_delta_integrals(sheet):
    """Match independent angular and exact delta integrals."""
    radius, degree = 1.17, 6
    with backend_context("numpy"):
        basis = SHBasis(degree, degree, legendre_method="scipy")
        actual, balance = field_line_current_coefficients(
            dipole, basis, radius, order=18, longitude_count=24, sheet=sheet
        )
        phi = np.arange(32) * 2 * np.pi / 32
        if sheet:
            mu0 = np.sqrt(1 - radius / OUTER)
            mu = np.array([-mu0, mu0])
            # delta(r/(1-mu**2)-U) integrates with 1/|du/dmu|.
            weight = np.full(2, radius / (2 * OUTER**2 * mu0))
        else:
            nodes, weights = roots_legendre(80)
            support = np.sqrt(1 - radius / APEX_SUPPORT_LIMIT)
            mu, weight = support * nodes, support * weights
        grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu))[:, None], phi=np.rad2deg(phi)[None])
        position = radius * spherical_frame(grid)[0].T
        v = np.deg2rad(grid.phi)
        if sheet:
            alpha = np.stack((np.cos(v), np.sin(2 * v)), axis=-1)
        else:
            u = radius / np.sin(np.deg2rad(grid.theta)) ** 2
            t = (u - INNER) / (APEX_SUPPORT_LIMIT - INNER)
            alpha = (64 * t**2 * (1 - t) ** 4)[:, None] * np.stack(
                (1 + 0.25 * np.cos(v), np.sin(2 * v)), axis=-1
            )
        current = np.einsum(
            "icp,pcm->ipm", spherical_frame(grid), dipole(position)[0][..., None] * alpha[:, None]
        )
        weight = np.broadcast_to(
            weight[:, None] * 2 * np.pi / phi.size, (mu.size, phi.size)
        ).ravel()
        Y = np.asarray(basis.scalar_evaluation_array(grid))
        grad = np.asarray(basis.surface_gradient_array(grid))
        n = np.asarray(basis.n)
        norm = 4 * np.pi / (2 * n + 1)
        expected = np.stack(
            [
                Y.T @ (weight[:, None] * current[0]) / norm[:, None],
                np.einsum("cpk,cpm,p->km", grad, current[1:], weight)
                / (norm * n * (n + 1))[:, None],
                np.einsum("cpk,cpm,p->km", np.stack((-grad[1], grad[0])), current[1:], weight)
                / (norm * n * (n + 1))[:, None],
            ]
        )
    # Absolute tolerance also covers near-zero moments: a trace's
    # position error can perturb cancellations between the two legs.
    np.testing.assert_allclose(actual, expected, rtol=3e-8, atol=1e-9)
    np.testing.assert_allclose(balance, 0, atol=2e-13)


@pytest.mark.parametrize("source", ["smooth", "sheet"])
def test_radial_green_field_obeys_independent_ampere_and_divergence(source):
    """Differentiate B for analytic regular and square-root currents."""
    with backend_context("numpy"):
        basis = SHBasis(1, 0)
        # f=constant in jr=sqrt(R-r)*f; g=constant in jdf=g/sqrt(R-r).
        # The associated jcf is fixed by div(j)=0, not fitted here.
        coefficients = np.zeros((1, 3, 1, 2))
        coefficients[0, 0, 0] = [0.2, -0.3]
        coefficients[0, 2, 0] = [0.7, 0.4]
        reconstruction = dict(basis=basis, coefficients=coefficients, source=source)
        grid = SphericalGrid(theta=[32, 78, 143], phi=[18, 174, 283])
        r = INNER + (OUTER - INNER) * np.array([0.16, 0.53, 0.89])
        position = r[:, None] * spherical_frame(grid)[0].T

        def evaluate(x, *, electric=False):
            radius = np.linalg.norm(x, axis=1)
            samples = SphericalGrid(
                theta=np.rad2deg(np.arccos(x[:, 2] / radius)),
                phi=np.rad2deg(np.arctan2(x[:, 1], x[:, 0])),
            )
            if electric:
                return MAGNETIC_SCALE_T * induction_fields(reconstruction, x)[1]
            else:
                values = magnetic_field_operator(reconstruction, samples, radius).to_array()
            return np.einsum("icp,ipm->pcm", spherical_frame(samples), values)

        derivatives = []
        step = 1e-4
        for offset in step * np.eye(3):
            mm, m, p, pp = (evaluate(position + k * offset) for k in (-2, -1, 1, 2))
            derivatives.append((mm - 8 * m + 8 * p - pp) / (12 * step))
        dx, dy, dz = derivatives
        curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
        div = dx[:, 0] + dy[:, 1] + dz[:, 2]
        theta = np.deg2rad(grid.theta)
        root = np.sqrt(OUTER - r) if source == "sheet" else np.ones_like(r)
        jr = root[:, None] * coefficients[0, 0, 0] * np.cos(theta)[:, None]
        cf = root - r / (4 * root) if source == "sheet" else root
        jtheta = -cf[:, None] * coefficients[0, 0, 0] * np.sin(theta)[:, None]
        jphi = -np.sin(theta)[:, None] * coefficients[0, 2, 0] / root[:, None]
        expected = MAGNETIC_SCALE_T * np.einsum(
            "icp,ipm->pcm", spherical_frame(grid), np.stack((jr, jtheta, jphi))
        )
        np.testing.assert_allclose(curl, expected, rtol=2e-8, atol=1e-13)
        np.testing.assert_allclose(div, 0, atol=1e-13)
        derivatives = []
        for offset in step * np.eye(3):
            mm, m, p, pp = (evaluate(position + k * offset, electric=True) for k in (-2, -1, 1, 2))
            derivatives.append((mm - 8 * m + 8 * p - pp) / (12 * step))
        dx, dy, dz = derivatives
        curl_E = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
        np.testing.assert_allclose(curl_E, -evaluate(position), rtol=2e-8, atol=1e-13)
        for boundary in (INNER, OUTER):
            field = magnetic_field_operator(reconstruction, grid, boundary).to_array()
            np.testing.assert_allclose(field[0], 0, atol=1e-20)
        sampled = magnetic_field_operator(reconstruction, grid, r)
    # Geometry is CPU setup; application and rates reuse its arrays.
    xp = get_array_module()
    apply = sampled
    if get_backend() == "jax":
        from jax import jit

        apply = jit(sampled)
    np.testing.assert_allclose(
        apply(xp.asarray([0.3, -0.4])), sampled.to_array() @ xp.asarray([0.3, -0.4]), rtol=2e-14
    )


@pytest.fixture(scope="module", params=["smooth", "sheet"])
def reconstructed_ribbons(request):
    """Prepare reconstructed-rate maps before backend application."""
    with backend_context("numpy"):
        coefficients = np.zeros((1, 3, 1, 2))
        coefficients[0, 0, 0] = [0.2, -0.3]
        coefficients[0, 2, 0] = [0.7, 0.4]
        reconstruction = dict(basis=SHBasis(1, 0), coefficients=coefficients, source=request.param)
        field = igrf_snapshot()
        return [
            [
                current_mapping_data(field, reconstruction, latitude, 90, step=step, order=48)
                for step in (5e-4, 2.5e-4)
            ]
            for latitude in (20, -60)
        ]


def test_reconstructed_rate_maps_to_independent_ideal_electric_field(reconstructed_ribbons):
    """Independent potential integration verifies ribbon signs."""
    xp = get_array_module()
    for refinements in reconstructed_ribbons:
        errors = []
        for data in refinements:
            ribbon = {key: xp.asarray(value) for key, value in data["ribbon"].items()}
            transport, induction = ribbon_electric_field_operators(ribbon)
            direct = xp.asarray(data["electric"])
            rate = xp.asarray(data["magnetic_rate"])
            mapped = transport(direct[0]) + induction(rate)
            scale = np.linalg.norm(direct[1])
            errors.append(np.linalg.norm(mapped - direct[1]) / scale)
            np.testing.assert_allclose(
                np.einsum("ec,ecm->em", data["main_field"], direct[:, :, 0]), 0, atol=1e-14
            )
            # A wrong evolving-current rate must not pass this check.
            wrong = transport(direct[0]) + induction(0.7 * rate)
            assert np.linalg.norm(wrong - direct[1]) / scale > 0.29
        assert errors[-1] < 2e-6
        np.testing.assert_allclose(errors[1] / errors[0], 0.25, rtol=0.08)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_energy_and_cap_average_against_analytic_toroidal_field():
    """Check volume and finite-area measures, not two SH evaluations."""
    with backend_context("numpy"):
        coefficients = np.zeros((1, 3, 1, 2))
        amplitudes = np.array([0.2, -0.3])
        coefficients[0, 0, 0] = amplitudes
        reconstruction = dict(basis=SHBasis(1, 0), coefficients=coefficients, source="smooth")
        result = sheet_observable_checks(dipole, reconstruction, [1])
    # B=(r*jr/2)*z cross rhat. The cap mean of rhat is
    # (1+cos(rho))/2 times the centre; integral sin^2(theta)dOmega=8pi/3
    expected_energy = 2 * np.pi / 15 * (OUTER**5 - INNER**5) * np.outer(amplitudes, amplitudes)
    expected = []
    for radius, centers in zip((INNER, OUTER), result["centers_unit_vectors"], strict=True):
        mean = radius / 2 * (1 + np.cos(np.deg2rad(8))) / 2 * np.cross([0, 0, 1], centers)
        expected.extend(mean[..., None] * amplitudes)
    np.testing.assert_allclose(result["cases"][0]["energy_metric"], expected_energy, rtol=2e-13)
    np.testing.assert_allclose(
        result["cases"][0]["cap_average_B_over_Bstar"], expected, rtol=2e-13, atol=1e-15
    )
    assert result["energy_quadrature_relative_change"] < 1e-13
    assert result["cap_quadrature_relative_change"] < 1e-13


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_seeded_potential_matches_closed_and_cap_dipole_integrals():
    """Verify orientation and seeds using an analytic integral."""
    with backend_context("numpy"):
        coefficients = np.zeros((1, 3, 1, 2))
        amplitudes = np.array([0.2, -0.3])
        coefficients[0, 0, 0] = amplitudes
        reconstruction = dict(basis=SHBasis(1, 0), coefficients=coefficients, source="smooth")
        u = np.array([1.4, 1.6])
        positions, _, _ = apex_sphere_samples(dipole, u, [0.3, 1.2], 1.2)
        actual = seeded_potential(dipole, reconstruction, positions, order=24)
        mu = positions[..., 2] / 1.2
        seed = np.zeros_like(mu)
        seed[:, 1] = np.sign(mu[:, 1]) * np.sqrt(1 - OUTER / u[1])

        def primitive(mu):
            return mu**3 / 3 - 2 * mu**5 / 5 + mu**7 / 7

        expected = (u**3 * (primitive(mu) - primitive(seed)))[..., None] * amplitudes
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)
