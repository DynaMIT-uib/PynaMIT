"""Independent identities for the continuous-current Green inverse."""

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scripts.tools.check_igrf_radial_current import (
    arc_green_field,
    cap_circulation,
    sheet_jump_components,
    sheet_toroidal_energy,
    sheet_toroidal_field,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("height", [0, 1e-10, 0.1, 1, 1e10])
def test_arc_integral_matches_independent_quadrature(height):
    """Check coplanar, ordinary and nearly polar observations."""
    starts = np.array([[1.0, 0, 0]])
    end_angle = 1.2
    ends = np.array([[np.cos(end_angle), np.sin(end_angle), 0]])
    n = np.array([[np.cos(-0.2), np.sin(-0.2), height]])
    n /= np.linalg.norm(n, axis=1)[:, None]

    def integrand(s):
        source = np.array([np.cos(s), np.sin(s), 0])
        return -np.cross(n[0], source) / (4 * np.pi * (1 - n[0] @ source))

    reference, _ = quad_vec(integrand, 0, end_angle, epsabs=1e-12, epsrel=1e-12)
    np.testing.assert_allclose(arc_green_field(n, starts, ends)[0, 0], reference, atol=3e-14)
    np.testing.assert_allclose(
        arc_green_field(n, ends, starts), arc_green_field(n, starts, ends), atol=4e-14
    )


def test_arc_pole_and_on_arc_contract():
    """Use the analytic pole limit, but reject undefined arc samples."""
    starts, ends = np.array([[1.0, 0, 0]]), np.array([[0.0, 1, 0]])
    expected = np.array([1.0, -1, 0]) / (4 * np.pi)
    np.testing.assert_allclose(arc_green_field([[0, 0, 1]], starts, ends)[0, 0], expected)
    with pytest.raises(ValueError, match="one-sided trace"):
        arc_green_field([[1, 0, 0]], starts, ends)
    with pytest.raises(ValueError, match="non-antipodal"):
        arc_green_field([[0, 0, 1]], starts, -starts)


def test_exact_equatorial_ring_including_near_sheet_limits():
    """Resolve the finite jump without any angular smoothing scale."""
    # A uniform radial delta current at the equator, with the Green
    # inverse's explicit compensating mean. Integrating a polar cap:
    # 2*pi*r*sin(theta)*b_phi = -I*(1-cos(theta))/2 in the north,
    # and I*(1+cos(theta))/2 in the south.
    vertices = np.array([[[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]], dtype=float)
    flux = np.full((1, 4, 1), np.pi / 2)
    mu = np.array([0.8, 0.1, 1e-8, 1e-12, -1e-12, -0.2, -0.7])
    phi = 0.31
    directions = np.column_stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu)
    )
    radius = 1.17
    actual = sheet_toroidal_field(directions, vertices, flux, radius)[:, :, 0]
    bphi = (mu - np.sign(mu)) / (2 * radius * np.sqrt(1 - mu**2))
    expected = bphi[:, None] * np.array([-np.sin(phi), np.cos(phi), 0])
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-12)


def test_small_circle_geometry_converges_without_a_harmonic_bandlimit():
    """Refine geometry independently of any magnetic SH expansion."""
    # Two rings with opposite physical flux: NO compensating mean.
    # Axisymmetric radial Ampere is an independent closed solution.
    radius, theta0, total = 1.2, 0.8, 1.7
    theta = np.array([0.4, 0.9, 1.4, 2.0, 2.5])
    directions = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
    inside = (theta > theta0) & (theta < np.pi - theta0)
    expected = np.zeros_like(directions)
    expected[:, 1] = inside * total / (2 * np.pi * radius * np.sin(theta))
    errors = []
    for count in (16, 32, 64):
        longitude = (np.arange(count) + 0.37) * 2 * np.pi / count
        vertices = np.stack(
            [
                np.column_stack(
                    (
                        np.sin(t) * np.cos(longitude),
                        np.sin(t) * np.sin(longitude),
                        np.full(count, np.cos(t)),
                    )
                )
                for t in (theta0, np.pi - theta0)
            ]
        )
        flux = np.broadcast_to(np.array([total, -total])[:, None, None] / count, (2, count, 1))
        actual = sheet_toroidal_field(directions, vertices, flux, radius)[:, :, 0]
        errors.append(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert errors[-1] < 2e-4
    assert errors[-1] < errors[0] / 12


def test_field_is_tangential_and_surface_solenoidal():
    """Check Cartesian divergence of an independently sampled field."""
    # Differentiate the Cartesian field independently. A purely
    # toroidal field is divergence free for ANY radial amplitude.
    vertices = np.array([[[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]], dtype=float)
    flux = np.array([[[0.7], [-0.2], [0.1], [-0.6]]])
    points = np.array([[1.1, 0.2, 0.3], [-0.8, 0.6, -0.4]])

    def field(x):
        r = np.linalg.norm(x, axis=1)
        return sheet_toroidal_field(x / r[:, None], vertices, flux, 1)[:, :, 0] * r[:, None] ** 2

    derivatives = []
    for offset in 1e-4 * np.eye(3):
        mm, m, p, pp = [field(points + k * offset) for k in (-2, -1, 1, 2)]
        derivatives.append((mm - 8 * m + 8 * p - pp) / (12e-4))
    divergence = sum(derivatives[i][:, i] for i in range(3))
    np.testing.assert_allclose(divergence, 0, atol=3e-11)
    np.testing.assert_allclose(np.sum(points * field(points), axis=1), 0, atol=2e-16)


def test_ampere_cap_crosses_nonuniform_sheet_without_smearing():
    """Compare actual flux and circulation, including the Green mean."""
    v = np.arange(20) * 2 * np.pi / 20
    theta = 0.9 + 0.07 * np.sin(2 * v)
    vertices = np.stack(
        [np.column_stack((np.sin(theta) * np.cos(v), np.sin(theta) * np.sin(v), np.cos(theta)))]
    )
    flux = (1 + 0.3 * np.cos(v))[None, :, None] * 2 * np.pi / 20
    center = np.array([np.sin(0.95), 0, np.cos(0.95)])
    result = cap_circulation(vertices, flux, 1.16, center, 0.24, order=32)
    np.testing.assert_allclose(
        result["circulation"], result["current"] - result["green_counterterm"], atol=5e-9
    )


@pytest.mark.parametrize("count", [4, 8, 16])
def test_continuous_ring_has_finite_exact_magnetic_energy(count):
    """Check the integrated analytic field, not a wire self-energy."""
    v = np.arange(count) * 2 * np.pi / count
    vertices = np.array([np.column_stack((np.cos(v), np.sin(v), np.zeros(count)))])
    flux = np.full((1, count, 1), 2 * np.pi / count)
    H = sheet_toroidal_energy(vertices, flux, order=16)
    np.testing.assert_allclose(H, [[np.pi * (2 * np.log(2) - 1)]], atol=3e-13)


def test_nonuniform_sheet_energy_converges_to_independent_fourier_identity():
    """Use an independent analytic log-sine Fourier series."""
    # sigma(v)=0.7+0.3*cos(v)-0.5*sin(2v); integrate every panel flux.
    expected = np.pi * 0.7**2 * (2 * np.log(2) - 1) + np.pi / 2 * (0.3**2 + 0.5**2 / 2)
    errors = []
    for count in (16, 32, 64):
        v = np.arange(count + 1) * 2 * np.pi / count
        primitive = 0.7 * v + 0.3 * np.sin(v) + 0.25 * np.cos(2 * v)
        vertices = np.array([np.column_stack((np.cos(v[:-1]), np.sin(v[:-1]), np.zeros(count)))])
        flux = np.diff(primitive)[None, :, None]
        H = sheet_toroidal_energy(vertices, flux, order=16)
        errors.append(abs(H[0, 0] - expected) / expected)
    assert errors[-1] < 0.002
    assert errors[-1] < errors[0] / 12


def test_dipole_sheet_jump_is_entirely_toroidal():
    """Use independent analytic dipole geometry for the local jump."""
    theta = np.array([0.6, 1.2, 1.9, 2.5])
    u = 1.5
    r = u * np.sin(theta) ** 2
    er = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
    et = np.column_stack((np.cos(theta), np.zeros_like(theta), -np.sin(theta)))
    B = (2 * np.cos(theta)[:, None] * er + np.sin(theta)[:, None] * et) / r[:, None] ** 3
    grad_u = u / r[:, None] * (er - 2 / np.tan(theta)[:, None] * et)
    full, toroidal = sheet_jump_components(r[:, None] * er, B, grad_u)
    expected = np.column_stack(
        (np.zeros_like(theta), -1 / (u**2 * r * np.sin(theta)), np.zeros_like(theta))
    )
    np.testing.assert_allclose(full, expected, atol=1e-15)
    np.testing.assert_allclose(toroidal, expected, atol=1e-15)
