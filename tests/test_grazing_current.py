"""Magnetic identities of independently terminating half-sheets."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module
from scipy.special import gammaln, lpmv, roots_legendre
from scripts.tools.check_axisymmetric_induction import axisymmetric_grazing_field
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    spherical_vector_derivatives,
)
from scripts.tools.check_grazing_current import (
    _cap_moments,
    grazing_current_field_operator,
    grazing_toroidal_field,
    grazing_volume_current_coordinates,
    grazing_volume_current_operator,
)
from scripts.tools.check_normal_trace import divergence_free_electric_trace

from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator


def test_grazing_limits_do_not_round_off_sheet_points_onto_the_upper_equator():
    """Resolve both limits even when sin(theta)**2 rounds to one."""
    xp = get_array_module()
    a, R = 1.3, 2.7
    theta = xp.asarray([90 - 1e-7, 90 + 1e-7])
    grid = SphericalGrid(theta=theta, phi=[17, 17])
    angle = xp.deg2rad(theta)
    np.testing.assert_array_equal(xp.sin(angle) ** 2, 1)
    field = grazing_current_field_operator(
        SHBasis(8, 0),
        [0],
        grid,
        xp.asarray(R),
        inner_radius=a,
        outer_radius=R,
        quadrature_order=24,
    ).to_array()[..., 0]
    expected = xp.stack(
        (xp.zeros(2), xp.zeros(2), a / (R * xp.sin(angle)) * xp.sign(xp.cos(angle)))
    )
    np.testing.assert_allclose(field, expected, atol=2e-15)
    current = grazing_volume_current_operator(
        [0], grid, xp.asarray(R), inner_radius=a, outer_radius=R
    ).to_array()[..., 0]
    expected_current = (
        a
        / (MU0 * R**2)
        * xp.sign(xp.cos(angle))
        * xp.stack((2 * xp.cos(angle), xp.sin(angle), xp.zeros(2)))
    )
    np.testing.assert_allclose(current, expected_current, rtol=2e-15)

    # The native trace audit's square-distance quadrature clusters
    # original off-sheet samples close enough to trigger this case.
    def trace(samples):
        return grazing_current_field_operator(
            SHBasis(8, 0),
            [0],
            samples,
            xp.asarray(R),
            inner_radius=a,
            outer_radius=R,
            quadrature_order=24,
        ).to_array()[1:, :, 0]

    probes = SphericalGrid(theta=[40, 70, 110, 140], phi=[17, 81, 203, 277])
    actual = divergence_free_electric_trace(
        trace, probes, max_order=0, quadrature_order=96, cosine_breaks=[0]
    )
    np.testing.assert_allclose(actual, trace(probes), atol=2e-15)
    with pytest.raises(ValueError, match="one-sided"):
        grazing_current_field_operator(
            SHBasis(8, 0),
            [0],
            SphericalGrid(theta=[90], phi=[17]),
            xp.asarray(R),
            inner_radius=a,
            outer_radius=R,
            quadrature_order=24,
        )


def test_grazing_volume_current_is_the_curl_of_its_magnetic_primitive():
    """The half-sheet's polar factor carries volume current as well."""
    xp = get_array_module()
    a, R = 1.3, 2.7
    points = SphericalGrid(theta=[17, 41, 78, 106, 149, 166], phi=[13, 78, 151, 205, 278, 326])
    r = np.array([1.5, 1.8, 2.1, 1.9, 1.7, 2.2])
    for order in (0, 1, -1, 2, -3):

        def primitive(samples, radii, order=order):
            theta, phi = xp.deg2rad(xp.asarray(samples.theta)), xp.deg2rad(xp.asarray(samples.phi))
            radii = xp.asarray(radii)
            f = a / radii * xp.sin(theta) ** 2
            phase = xp.sin(abs(order) * phi) if order < 0 else xp.cos(order * phi)
            F = a * (f / (a / R)) ** (1 + abs(order) / 2) * xp.sign(xp.cos(theta))
            azimuthal = xp.where(f < a / R, F * phase / (radii * xp.sin(theta)), 0)
            return xp.stack((xp.zeros_like(theta), xp.zeros_like(theta), azimuthal))

        curl, _ = spherical_vector_derivatives(primitive, points, r, derivative_step=2e-5)
        current = grazing_volume_current_operator(
            [order], points, r, inner_radius=a, outer_radius=R
        ).to_array()[..., 0]
        np.testing.assert_allclose(MU0 * current, curl, atol=3e-10, rtol=2e-9)


@pytest.mark.parametrize("radius", [1.3, 1.9, 2.7])
def test_grazing_radial_current_includes_the_terminating_sheet_flux(radius):
    """The finite volume current alone is not a closed current system.

    For F=a*beta*(f/fc)^p*sign(mu) on the caps, each cap's outward
    volume current is a*beta/mu0 per longitude. Its separating sheet
    returns exactly that amount. At r=R the two half-sheet traces
    coincide: their currents ADD, rather than vanish at grazing.
    """
    xp = get_array_module()
    a, R = 1.3, 2.7
    orders, longitude = np.array([0, 2, -6]), 17.0
    phase = np.array([1, np.cos(2 * np.deg2rad(longitude)), np.sin(6 * np.deg2rad(longitude))])
    nodes, weights = roots_legendre(24)
    c = np.sqrt(1 - radius / R)
    mu = (1 + c + (1 - c) * nodes) / 2
    weights *= (1 - c) / 2
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(np.r_[mu, -mu])), phi=longitude)
    jr = grazing_volume_current_operator(
        orders, grid, xp.asarray(radius), inner_radius=a, outer_radius=R
    ).to_array()[0]
    volume_flux = (
        np.einsum("p,hpm->hm", weights, np.asarray(jr).reshape(2, len(mu), -1)) * radius**2
    )
    expected = np.broadcast_to(a / MU0 * phase, volume_flux.shape)
    np.testing.assert_allclose(volume_flux, expected, rtol=5e-14, atol=5e-9)

    # Independently measure the magnetic jump, including its continuous
    # Helmholtz correction, rather than inserting its analytic value.
    centres = (
        np.array([np.arccos(c)]) if radius == R else np.array([np.arccos(c), np.pi - np.arccos(c)])
    )
    theta = (centres[:, None] + np.array([-1, 1]) * 1e-7).ravel()
    field = grazing_toroidal_field(
        orders,
        xp.asarray(theta),
        xp.full(theta.size, np.deg2rad(longitude)),
        xp.full(theta.size, radius / a),
        R / a,
    )
    circulation = radius * np.sin(theta)[:, None] * np.asarray(field[2]) / MU0
    sheet_flux = np.diff(circulation.reshape(len(centres), 2, -1), axis=1)[:, 0]
    multiplier = 2 if radius == R else 1
    np.testing.assert_allclose(
        sheet_flux, -multiplier * expected[: len(centres)], rtol=2e-6, atol=1e-3
    )
    np.testing.assert_allclose(
        MU0 / a * (volume_flux.sum(axis=0) + sheet_flux.sum(axis=0)), 0, atol=4e-6
    )


def test_grazing_volume_coordinates_preserve_the_physical_current():
    """The sheet split must not change the independently specified j."""
    a, R = 1.3, 2.7
    currents = DipoleCurrentBasis(3, 3, inner_radius=a, outer_radius=R, dipole_moment=-2)
    grid = SphericalGrid(theta=[17, 41, 78, 106, 149, 166], phi=[13, 78, 151, 205, 278, 326])
    radius = get_array_module().asarray([1.5, 1.8, 2.1, 1.9, 1.7, 2.2])
    orders = [1, -1, 2, -3]
    actual = currents.current_operator(grid, radius)(
        grazing_volume_current_coordinates(currents, orders)
    )
    expected = grazing_volume_current_operator(
        orders, grid, radius, inner_radius=a, outer_radius=R
    ).to_array()
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=3e-10)


def test_grazing_cap_moments_match_independent_integrals():
    """Integrate with independent SciPy functions on each cap."""
    xp = get_array_module()
    n = np.array([2, 4, 10, 3, 7, 4, 8])
    m = np.array([1, -1, 1, 2, -2, 3, -3])
    c = np.array([0.0, 0.21, 0.73, 0.94])
    z, w = roots_legendre(64)
    mu = (1 + c[:, None] + (1 - c[:, None]) * z) / 2
    weight = (1 - c[:, None]) * w / 2
    normalization = (-1.0) ** abs(m) * np.exp(
        0.5 * (np.log(2) + gammaln(n - abs(m) + 1) - gammaln(n + abs(m) + 1))
    )
    expected = 2 * np.sum(
        weight[..., None]
        * (1 - mu[..., None] ** 2) ** (abs(m) / 2)
        * lpmv(abs(m), n, mu[..., None])
        * normalization,
        axis=1,
    )
    np.testing.assert_allclose(_cap_moments(n, m, xp.asarray(c)), expected, atol=2e-14, rtol=2e-12)


def test_grazing_zero_order_is_the_exact_axisymmetric_field():
    """Retain the exact axisymmetric limit of the reconstruction."""
    xp = get_array_module()
    theta = xp.asarray([0.23, 0.61, 1.1, 1.7, 2.42, 2.87])
    r = xp.asarray([1.1, 1.3, 1.2, 1.3, 1.2, 1.7])
    grid = SphericalGrid(theta=xp.rad2deg(theta), phi=xp.asarray([11, 33, 72, 115, 199, 241]))
    actual = grazing_current_field_operator(
        SHBasis(8, 0),
        np.array([0]),
        grid,
        r,
        inner_radius=1.0,
        outer_radius=2.0,
        quadrature_order=24,
    ).to_array()[..., 0]
    expected = axisymmetric_grazing_field(theta, r, inner_radius=1.0, outer_radius=2.0)
    np.testing.assert_allclose(actual, expected, atol=2e-15)


def test_grazing_toroidal_surface_divergence_and_jump():
    """The surface split preserves both divergence and the true jump."""
    xp = get_array_module()
    theta = xp.asarray([0.3, 0.6, 1.2, 1.9, 2.8])
    phi = xp.asarray([0.1, 0.4, 0.8, 1.5, 2.1])
    rho = xp.full(5, 1.3)
    orders = np.array([0, 1, 2, -1, -2])
    h = 2e-5

    def field(t, p):
        return grazing_toroidal_field(orders, t, p, rho, 2.0)

    derivative_t = (
        xp.sin(theta + h)[:, None] * field(theta + h, phi)[1]
        - xp.sin(theta - h)[:, None] * field(theta - h, phi)[1]
    ) / (2 * h)
    derivative_p = (field(theta, phi + h)[2] - field(theta, phi - h)[2]) / (2 * h)
    np.testing.assert_allclose(derivative_t + derivative_p, 0, atol=6e-9)
    center = np.arcsin(np.sqrt(1.3 / 2))
    phi = xp.asarray([0.71, 0.71])
    rho = xp.full(2, 1.3)
    jumps = []
    for epsilon in (1e-4, 1e-5):
        theta = xp.asarray([center - epsilon, center + epsilon])
        B = grazing_toroidal_field(orders, theta, phi, rho, 2.0)
        phase = np.where(orders < 0, np.sin(abs(orders) * 0.71), np.cos(orders * 0.71))
        expected = -phase / (1.3 * np.sin(center))
        jumps.append(np.linalg.norm(np.asarray(B[2, 1] - B[2, 0]) - expected))
    assert jumps[1] < 0.11 * jumps[0]


def test_grazing_full_field_has_zero_boundary_normal_trace():
    """No new normal flux is smuggled into the added current modes."""
    xp = get_array_module()
    basis = SHBasis(18, 2)
    orders = np.array([0, 1, 2, -1, -2])
    grid = SphericalGrid(theta=[13, 37, 66, 113, 141, 167], phi=[7, 49, 84, 156, 194, 312])
    for r in (1.0, 2.0):
        field = grazing_current_field_operator(
            basis,
            orders,
            grid,
            xp.asarray(r),
            inner_radius=1.0,
            outer_radius=2.0,
            quadrature_order=40,
        )
        np.testing.assert_allclose(field.to_array()[0], 0, atol=3e-14)


def test_grazing_field_is_solenoidal_and_curl_converges_to_parallel_current():
    """Difference the full field in physical coordinates."""
    xp = get_array_module()
    orders = np.array([1, -1])
    h = 1e-5
    t = xp.asarray([0.31, 0.71, 1.23, 1.91, 2.51, 2.81])
    p = xp.asarray([0.1, 0.7, 1.4, 2.3, 3.1, 4.2])
    r = xp.asarray([1.2, 1.4, 1.3, 1.6, 1.5, 1.8])
    errors = []
    for degree in (12, 24, 48):
        basis = SHBasis(degree, 1)

        def field(t, p, r, basis=basis):
            grid = SphericalGrid(theta=xp.rad2deg(t), phi=xp.rad2deg(p))
            return grazing_current_field_operator(
                basis, orders, grid, r, inner_radius=1.0, outer_radius=2.0, quadrature_order=80
            ).to_array()

        B = field(t, p, r)
        rt, lt = field(t + h, p, r), field(t - h, p, r)
        rp, lp = field(t, p + h, r), field(t, p - h, r)
        rr, lr = field(t, p, r + h), field(t, p, r - h)
        Dt = (rt - lt) / (2 * h)
        Dp = (rp - lp) / (2 * h)
        Dr = (rr - lr) / (2 * h)
        sine = xp.sin(t)[:, None]
        cosine = xp.cos(t)[:, None]
        radius = r[:, None]
        div = Dr[0] + 2 * B[0] / radius + (cosine * B[1] / sine + Dt[1] + Dp[2] / sine) / radius
        curl = xp.stack(
            (
                (cosine * B[2] / sine + Dt[2] - Dp[1] / sine) / radius,
                (Dp[0] / sine - B[2]) / radius - Dr[2],
                (B[1] - Dt[0]) / radius + Dr[1],
            )
        )
        phase = xp.stack((xp.cos(p), xp.sin(p)), axis=1)
        f = xp.sin(t) ** 2 / r
        alpha = 3 * (2 * f) ** 0.5 * xp.sign(xp.cos(t)) * (f < 0.5)
        expected = (
            xp.stack((2 * xp.cos(t), xp.sin(t), xp.zeros_like(t)))[:, :, None]
            * (alpha / r**3)[None, :, None]
            * phase[None]
        )
        np.testing.assert_allclose(div, 0, atol=4e-8)
        errors.append(float(xp.linalg.norm(curl - expected)))
    assert errors[-1] < 0.35 * errors[0], errors


def test_grazing_energy_uses_the_same_field_as_evolution():
    """Compare the modal Gram with direct full-field volume work."""
    xp = get_array_module()
    basis = SHBasis(8, 1)
    currents = DipoleCurrentBasis(0, 1, inner_radius=1.0, outer_radius=2.0, dipole_moment=1.0)
    orders = np.array([0, 1, -1])
    edges = np.array([1.0, 1.5, 2.0])

    def poloidal(radius):
        zero = xp.zeros((len(radius), basis.coefficient_count, currents.coefficient_count))
        return zero, zero

    H = continuous_current_energy(
        currents,
        basis,
        poloidal,
        edges,
        source_order=24,
        angular_order=96,
        radial_order=10,
        grazing_orders=orders,
    )
    # Contract before taking the norm; no shared toroidal/poloidal
    # decomposition or energy formula supplies the expected answer.
    k = currents.coefficient_count
    coordinates = xp.asarray(np.random.default_rng(503).normal(size=k + 6))
    expected = 0.0
    for radius, dr, grid in _dipole_energy_quadrature(edges, 1, 128, 10):
        B = currents.toroidal_field_operator(grid, radius, quadrature_order=24)(coordinates[:k])
        B += junction_current_field_operator(
            basis, orders, grid, radius, inner_radius=1.0, outer_radius=2.0, quadrature_order=24
        )(coordinates[k : k + 3])
        B += grazing_current_field_operator(
            basis, orders, grid, radius, inner_radius=1.0, outer_radius=2.0, quadrature_order=24
        )(coordinates[-3:])
        expected += (
            radius**2 * dr / MU0 * xp.einsum("cp,p,cp", B, xp.asarray(grid.area_weights), B)
        )
    actual = coordinates @ H @ coordinates
    np.testing.assert_allclose(actual, expected, rtol=2e-11)
    # The exact m=0 magnetic energy independently fixes all constants.
    c = np.sqrt(0.5)
    exact = 8 * np.pi * 2 / (3 * MU0) * c * c / (1 + c)
    np.testing.assert_allclose(H[-3, -3], exact, rtol=2e-10)
