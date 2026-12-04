"""Independent ribbon induction for the free-normal dipole boundary."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, pointwise_component_map
from scipy.linalg import expm
from scipy.special import roots_legendre
from scripts.tools.check_dipole_gap import absorbing_twist_decay_rate
from scripts.tools.check_gap_impedance import (
    _ribbon_field_values,
    boundary_faraday_fluxes,
    dipole_faraday_residuals,
    dipole_mapped_electric_field,
    impedance_ribbon_residuals,
    surface_electric_curl,
)
from scripts.tools.check_gap_reconstruction import spherical_vector_derivatives
from scripts.tools.check_lifted_endpoints import (
    dipole_boundary_clearance,
    separator_ribbon_endpoints,
)
from scripts.tools.check_separator_limits import dipole_electric_components

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def _resistance(theta, polarity):
    xp = get_array_module()
    angle = xp.deg2rad(xp.asarray(theta))
    direction = polarity * xp.stack((2 * xp.cos(angle), xp.sin(angle), xp.zeros_like(angle)))
    direction /= xp.linalg.norm(direction, axis=0)
    return perpendicular_resistance_tensor(
        xp.full(angle.size, 0.1), xp.full(angle.size, 0.03), direction
    )[1:, 1:]


def test_endpoint_vector_audit_retains_normal_and_nonideal_fields_at_grazing():
    """Small E_theta must not hide a finite E_r near the apex."""
    theta = np.array([40, 89.999999, 90, 90.000001, 140])
    angle = np.deg2rad(theta)
    direction = np.stack((2 * np.cos(angle), np.sin(angle), np.zeros_like(angle)))
    direction /= np.linalg.norm(direction, axis=0)
    perpendicular = np.stack((direction[1], -direction[0], np.zeros_like(angle)))
    fields = np.stack((perpendicular, direction), axis=-1)
    amplitudes = np.array([1.0, 2.5, -4.0])
    fields = fields[..., None] * amplitudes
    components = dipole_electric_components(fields, theta)
    np.testing.assert_allclose(
        components[0, :, 0], np.broadcast_to(amplitudes, (5, 3)), atol=1e-15
    )
    np.testing.assert_allclose(components[1:, :, 0], 0, atol=1e-15)
    np.testing.assert_allclose(components[:2, :, 1], 0, atol=1e-15)
    np.testing.assert_allclose(
        components[2, :, 1], np.broadcast_to(amplitudes, (5, 3)), atol=1e-15
    )
    np.testing.assert_allclose(
        np.sum(components**2, axis=0), np.sum(fields**2, axis=0), rtol=3e-15
    )
    assert abs(fields[1, 2, 0, 0]) < 2e-16
    assert components[0, 2, 0, 0] == 1  # The normal field was not discarded.


def test_endpoint_vector_scales_follow_dipole_ribbon_transport():
    """Transport frozen scales to either side of the grazing circle."""
    xp = get_array_module()
    a, R, M = 1.0, 1.6, -2.0
    flux, phi, start, end, _ = separator_ribbon_endpoints(a / R, [0.01, 1e-6, 1e-10], 6)
    ribbon = dipole_ribbon_quadrature(
        M / a * flux, phi, start, end, dipole_moment=M, quadrature_order=2
    )
    transport, _ = ribbon_electric_field_operators(ribbon)
    t0, t1 = np.deg2rad(start), np.deg2rad(end)
    radial = np.asarray(ribbon["endpoint_r"])
    # A unit sheet E_theta has the radial component imposed by ideality.
    seeds = np.zeros((3, len(start), 2))
    seeds[0, :, 0], seeds[1, :, 0], seeds[2, :, 1] = -np.tan(t0) / 2, 1, 1
    actual = dipole_electric_components(transport(xp.asarray(seeds)), end)
    ratio = (radial[0] / radial[1]) ** 1.5
    predicted = -ratio * np.hypot(2 * np.cos(t1), np.sin(t1)) / (2 * np.cos(t0))
    np.testing.assert_allclose(actual[0, :, 0], predicted, rtol=3e-15)
    np.testing.assert_allclose(actual[1, :, 1], ratio, rtol=3e-15)
    np.testing.assert_allclose(actual[2], 0, atol=3e-16)


def test_separator_ribbons_retain_both_hemispheres_and_connectivity():
    """The south cap seed differs from a nearby closed line's seed."""
    fc, offsets = 0.65, np.array([0.01, 0.001, 0.0001])
    flux, phi, start, end, closed = separator_ribbon_endpoints(fc, offsets, 6)
    np.testing.assert_allclose(np.sin(np.deg2rad(start)) ** 2, flux, atol=2e-16)
    np.testing.assert_allclose(
        np.sin(np.deg2rad(end)) ** 2 * np.where(closed, 1, fc), flux, atol=2e-16
    )
    np.testing.assert_array_equal(phi.reshape(3, 3, 2), np.tile([0, 15], (3, 3, 1)))
    start, end = start.reshape(3, 3, 2), end.reshape(3, 3, 2)
    assert np.all(start[0] < end[0]) and np.all(end[0] < 90)
    assert np.all(start[1] > end[1]) and np.all(end[1] > 90)
    np.testing.assert_allclose(start[1], 180 - start[0])
    np.testing.assert_allclose(end[1], 180 - end[0])
    np.testing.assert_allclose(end[2], 180 - start[2])
    assert np.all(start[2] < 90) and np.all(end[2] > 90)
    np.testing.assert_array_equal(closed.reshape(3, 3, 2)[:, 0, 0], [False, False, True])
    # A separation of zero would sample the singular junction itself,
    # not independently evaluate either one-sided branch.
    for invalid in ([0], [-0.01], [np.nan], [1], [[0.01]]):
        with pytest.raises(ValueError):
            separator_ribbon_endpoints(fc, invalid, 6)


def test_boundary_curl_stencil_stays_on_its_own_side_of_the_separator():
    """A cross-interface stencil is not a local derivative."""
    a, R = 6.5e6, 9567149.797516344
    _, phi, start, end, closed = separator_ribbon_endpoints(a / R, [0.0001], 6)
    points = SphericalGrid(theta=np.r_[start, end], phi=np.tile(phi, 2))
    radii = np.r_[np.full(len(start), a), np.where(closed, a, R)]
    clearance = dipole_boundary_clearance(points, radii, inner_radius=a, outer_radius=R)
    assert np.all(clearance[radii == a] < 4 * 5e-5)
    assert np.all(clearance[radii == R] > 4 * 5e-5)
    assert np.all(clearance > 4 * 8e-6)
    # Validate the whole eight-point stencil directly, independently
    # of the distance calculation.
    footprint = np.arcsin(np.sqrt(a / R))
    theta = np.deg2rad(points.theta)
    for step, crossed in ((5e-5, True), (8e-6, False)):
        lo, hi = theta - 4 * step, theta + 4 * step
        actual = ((lo < footprint) & (hi > footprint)) | (
            (lo < np.pi - footprint) & (hi > np.pi - footprint)
        )
        assert np.all(actual[radii == a] == crossed)
    with pytest.raises(ValueError, match="boundary sphere"):
        dipole_boundary_clearance(points, (a + R) / 2, inner_radius=a, outer_radius=R)


def test_southern_separator_jump_includes_conjugate_endpoint_error():
    """Zero sheet-footprint jumps cannot replace conjugate matching.

    With Bdot=0, give each hemisphere C*cos(m*phi)/(r*sin(theta))
    e_phi. Each sheet footprint is continuous. Closed lines nevertheless
    carry the northern C into the south, whereas the southern cap uses
    its own C. The missing conjugate-endpoint condition appears as a
    southern separator jump. Neither off-interface curl nor ideality
    detects that delta source.
    """
    xp = get_array_module()
    a, R, M, m = 1.0, 3.0, 2.0, 3
    north, south = xp.asarray([0.7, -0.2]), xp.asarray([0.1, 0.3])
    radii = np.array([1.2, 1.8, 2.4])
    separator = np.pi - np.arcsin(np.sqrt(radii / R))
    phi = 0.4

    def sheet(points):
        theta = xp.deg2rad(xp.asarray(points.theta))
        longitude = xp.deg2rad(xp.asarray(points.phi))
        constant = xp.where((theta < xp.pi / 2)[:, None], north, south)
        ephi = constant * (xp.cos(m * longitude) / (a * xp.sin(theta)))[:, None]
        return xp.stack((xp.zeros_like(ephi), xp.zeros_like(ephi), ephi))

    def field(points, radius):
        return dipole_mapped_electric_field(
            lambda g, r: xp.zeros((3, g.size, 2)),
            sheet,
            points,
            radius,
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
            quadrature_order=4,
        )

    theta = np.r_[separator - 0.001, separator + 0.001]
    points = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    r = np.tile(radii, 2)
    value = field(points, r)
    covector = np.asarray(value[2]) * (r * np.sin(theta))[:, None]
    np.testing.assert_allclose(
        covector[3:] - covector[:3],
        np.broadcast_to(np.asarray(south - north) * np.cos(m * phi), (3, 2)),
        atol=3e-15,
    )
    curl, _ = spherical_vector_derivatives(field, points, r, derivative_step=1e-4)
    np.testing.assert_allclose(curl, 0, atol=2e-11)
    # The analytic sheet jump is zero, but closed endpoint mismatch D
    # is not. At any southern separator radius the covariant jump is
    # a*sin(theta_I)*(J_south-D), not a*sin(theta_I)*J_south.
    theta_I = np.arcsin(np.sqrt(a / R))
    endpoint_error = (north - south) * np.cos(m * phi) / (a * np.sin(theta_I))
    np.testing.assert_allclose(
        covector[3:] - covector[:3],
        np.broadcast_to(-a * np.sin(theta_I) * endpoint_error, (3, 2)),
        atol=3e-15,
    )


def test_ribbon_audit_separates_potential_and_current_batches():
    """Diagnostic batch axes retain padding and all histories."""
    xp = get_array_module()
    flux, phi, start, end, _ = separator_ribbon_endpoints(1 / 3, [0.01], 3)
    ribbon = dipole_ribbon_quadrature(
        2 * flux,
        phi,
        start,
        end,
        dipole_moment=2.0,
        quadrature_order=8,
        theta_breaks=np.arange(15, 180, 15),
    )
    _, induction = ribbon_electric_field_operators(ribbon)
    histories = xp.asarray([[0.2, 0.7], [-0.1, 0.0], [0.6, 0.9]])

    def parts(points, radii):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        r = xp.asarray(radii)
        potential = xp.stack((xp.cos(t), -xp.sin(t), xp.zeros_like(t)))
        current = xp.stack((r * xp.sin(p), xp.cos(p) / r**2, xp.sin(t)))
        return xp.stack((potential, current), axis=2)[..., None, None] * histories

    sampled = _ribbon_field_values(parts, ribbon)
    separate = induction(sampled)
    total = induction(_ribbon_field_values(lambda g, r: parts(g, r).sum(axis=2), ribbon))
    assert separate.shape == (3, len(phi), 2, 3, 2)
    np.testing.assert_allclose(separate.sum(axis=2), total, rtol=3e-14, atol=2e-14)


@pytest.mark.parametrize("frequency", [256, 512])
def test_surface_curl_step_converges_for_short_angular_scales(frequency):
    """Check truncation of the diagnostic, not a model discretization.

    For E_theta=sin(k*theta)*sin(m*phi) and
    E_phi=cos(k*theta)*cos(m*phi), radial curl is analytic.
    A small step is not automatically better for a noisy field;
    establish the stencil's own eighth-order error independently.
    """
    xp = get_array_module()
    grid = SphericalGrid(theta=[23, 48, 79, 109, 154], phi=[17, 73, 157, 211, 303])
    radii = np.linspace(6.5e6, 9.5e6, grid.size)
    m = 6

    def electric(points, radius):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        return xp.stack(
            (
                xp.zeros_like(t),
                xp.sin(frequency * t) * xp.sin(m * p),
                xp.cos(frequency * t) * xp.cos(m * p),
            )
        )

    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    exact = (
        np.cos(m * p)
        / radii
        * (np.cos(frequency * t) / np.tan(t) - (frequency + m / np.sin(t)) * np.sin(frequency * t))
    )
    errors = np.array(
        [
            np.max(abs(surface_electric_curl(electric, grid, radii, derivative_step=h) - exact))
            / np.max(abs(exact))
            # Resolve each wavelength through the truncation regime,
            # before floating-point angular evaluation sets the floor.
            for h in np.array([1.0, 0.5, 0.25, 0.125]) / frequency
        ]
    )
    assert np.all(errors[:-1] / errors[1:] > 180)
    assert errors[-1] < 1e-6


def test_surface_curl_checks_total_fields_without_cancelling_a_shared_defect():
    """A correct difference does not certify the two total fields."""
    xp = get_array_module()
    grid = SphericalGrid(theta=[24, 67, 118, 151], phi=[13, 92, 203, 314])
    radii = np.array([2.0, 3.0, 4.0, 5.0])
    amplitudes = xp.asarray([0.3, -0.2])

    def electric(points, radius):
        azimuthal = (
            xp.asarray(radius)[:, None]
            * xp.sin(xp.deg2rad(xp.asarray(points.theta)))[:, None]
            * amplitudes
        )
        return xp.stack((xp.zeros_like(azimuthal), xp.zeros_like(azimuthal), azimuthal))

    curl = surface_electric_curl(electric, grid, radii, derivative_step=1e-4)
    exact = 2 * np.cos(np.deg2rad(grid.theta))[:, None] * np.asarray(amplitudes)
    np.testing.assert_allclose(curl, exact, rtol=2e-11)
    shared_defect = 1e-3
    radial_rate = -exact + shared_defect
    np.testing.assert_allclose(radial_rate + curl, shared_defect, atol=2e-12)
    np.testing.assert_allclose(np.diff(radial_rate + curl, axis=1), 0, atol=2e-12)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("rectangular", [False, True])
def test_surface_flux_balance_has_independent_orientation_and_units(batched, rectangular):
    """A manufactured E tests all four edge orientations.

    E_theta=cos(theta)*sin(phi), E_phi=sin(theta)*cos(phi), in V/m.
    curl(E)_r=cos(theta)*cos(phi)*(2-1/sin(theta))/r. Integrating
    its negative over the patch gives a closed-form magnetic flux rate.
    Different radii, hemispheres and longitude wrapping must all agree.
    """
    xp = get_array_module()
    theta, phi = np.deg2rad([37, 82, 129]), np.deg2rad([359, 73, 182])
    radii = np.array([6.5e6, 9e6, 13e6])
    widths = np.array([[0.02, 0.04, 0.03], [0.04, 0.01, 0.06]]) if rectangular else 0.04
    dt, dp = widths if rectangular else (widths, widths)
    centers = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    amplitudes = xp.asarray([[1, -0.4, 0], [2, 0.3, -1]] if batched else 1.0)
    trailing = (1,) * amplitudes.ndim

    def electric(points, radius):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        field = xp.stack((xp.zeros_like(t), xp.cos(t) * xp.sin(p), xp.sin(t) * xp.cos(p)))
        return field.reshape(field.shape + trailing) * amplitudes

    def rate(points, radius):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        field = -xp.cos(t) * xp.cos(p) * (2 - 1 / xp.sin(t)) / xp.asarray(radius)
        return field.reshape(field.shape + trailing) * amplitudes

    flux, circulation = boundary_faraday_fluxes(
        centers, radii, rate, electric, half_width=widths, quadrature_order=(12, 8)
    )

    def primitive(t):
        return np.sin(t) ** 2 - np.sin(t)

    expected = (
        -radii * (primitive(theta + dt) - primitive(theta - dt)) * (2 * np.cos(phi) * np.sin(dp))
    )
    expected = expected.reshape(expected.shape + trailing) * np.asarray(amplitudes)
    np.testing.assert_allclose(flux, expected, rtol=3e-13)
    np.testing.assert_allclose(circulation, -expected, rtol=3e-13)
    np.testing.assert_allclose(flux + circulation, 0, atol=2e-8)
    # A wrong rate must be exposed, not normalized away or fitted.
    wrong, same = boundary_faraday_fluxes(
        centers,
        radii,
        lambda points, r: 0.7 * rate(points, r),
        electric,
        half_width=widths,
        quadrature_order=12,
    )
    np.testing.assert_allclose(wrong + same, -0.3 * expected, rtol=2e-12)


@pytest.mark.parametrize("phase", [0.0, np.pi / 4])
def test_nonaxisymmetric_force_free_rate_has_the_full_ideal_faraday_solution(phase):
    """An analytic m=2 current tests the full Ampere and Faraday laws.

    With s=sin(theta), c=cos(theta), D=log(tan(theta/2))+c,
    b_dot=(s² sin(2phi),-sc sin(2phi),-sc² cos(2phi))/(2r³).
    Its curl is s² cos(2phi)/r times the unit-moment dipole.
    The explicit E below is ideal and curl(E)=-b_dot. Its polar
    logarithms are integrable, with E tending to zero at the axes;
    derivatives are tested off-axis, not claimed uniformly smooth.

    Compare three histories together: a valid solution, the same
    physics with a deliberately incompatible sheet E, and zero rate.
    Neither batching nor normalization may hide the second defect.
    """
    xp = get_array_module()
    a, R, M = 1.0, 2.4, -3.0
    points = SphericalGrid(theta=[25, 70, 105, 155], phi=[17, 73, 153, 291])
    radii = np.array([1.2, 1.7, 1.9, 1.3])
    amplitudes, defects = xp.asarray([1.0, -0.7, 0.0]), xp.asarray([0.0, 0.03, 0.0])

    def fields(grid, radius):
        t = xp.deg2rad(xp.asarray(grid.theta))
        p = xp.deg2rad(xp.asarray(grid.phi)) + phase
        s, c, r = xp.sin(t), xp.cos(t), xp.asarray(radius)
        D = xp.log(xp.tan(t / 2)) + c
        rate = xp.stack(
            (s**2 * xp.sin(2 * p), -s * c * xp.sin(2 * p), -s * c**2 * xp.cos(2 * p))
        ) / (2 * r**3)
        electric = xp.stack(
            (
                -(s**2) * D * xp.cos(2 * p),
                2 * s * c * D * xp.cos(2 * p),
                s * (c - 2 * D) * xp.sin(2 * p),
            )
        ) / (2 * r**2)
        return rate, electric

    def rate(grid, radius):
        return fields(grid, radius)[0][..., None] * amplitudes

    def sheet(grid):
        t, p = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        extra = xp.stack((xp.zeros_like(t), xp.zeros_like(t), xp.sin(t) * xp.cos(p)))
        return fields(grid, a)[1][..., None] * amplitudes + extra[..., None] * defects

    t, p = np.deg2rad(points.theta), np.deg2rad(points.phi) + phase
    direction = np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
    expected_curl = direction * (np.sin(t) ** 2 * np.cos(2 * p) / radii**4)
    curl_b, div_b = spherical_vector_derivatives(rate, points, radii, derivative_step=5e-4)
    np.testing.assert_allclose(curl_b, expected_curl[..., None] * amplitudes, atol=3e-12)
    np.testing.assert_allclose(div_b, 0, atol=3e-12)
    curl_e, _ = spherical_vector_derivatives(
        lambda grid, radius: fields(grid, radius)[1], points, radii, derivative_step=5e-4
    )
    np.testing.assert_allclose(curl_e, -fields(points, radii)[0], atol=3e-12)
    np.testing.assert_allclose(np.sum(fields(points, radii)[1] * direction, axis=0), 0, atol=1e-16)

    checked = dipole_faraday_residuals(
        rate,
        sheet,
        points,
        radii,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        quadrature_order=12,
        derivative_step=5e-4,
        radial_breaks=np.linspace(a, R, 9)[1:-1],
        theta_breaks=np.linspace(0, 180, 17)[1:-1],
    )
    expected = (direction * (a**2 * np.cos(np.deg2rad(points.phi)) / radii**3))[
        ..., None
    ] * defects
    np.testing.assert_allclose(
        checked["curl_B_rate_T_per_s_m"], expected_curl[..., None] * amplitudes, atol=3e-12
    )
    np.testing.assert_allclose(checked["residual_T_per_s"], expected, atol=3e-12)
    np.testing.assert_allclose(
        checked["electric_field_V_m"][..., 0], fields(points, radii)[1], atol=3e-12
    )
    np.testing.assert_allclose(checked["parallel_electric_V_m"], 0, atol=1e-16)
    np.testing.assert_allclose(checked["transported_seed_residual_T_per_s"], expected, atol=3e-12)
    assert checked["faraday_relative"][0] < 3e-10
    assert checked["faraday_relative"][1] > 0.1
    assert checked["faraday_relative"][2] is None
    assert checked["propagation_relative"][2] is None
    assert max(checked["propagation_relative"][:2]) < 3e-10
    pointwise = np.asarray(checked["pointwise_faraday_relative"], dtype=object)
    assert pointwise.shape == (points.size, 3)
    assert all(value is None for value in pointwise[:, 2])
    np.testing.assert_allclose(
        pointwise[:, :2].astype(float),
        np.linalg.norm(expected[..., :2], axis=0)
        / np.linalg.norm(rate(points, radii)[..., :2], axis=0),
        atol=3e-10,
    )


def test_faraday_diagnostic_replays_potential_field_changes_linearly():
    """A potential-only refinement need not repeat unchanged currents.

    Compare a full reevaluation with the baseline plus a zero-seed
    replay of its field change. Use independent Cartesian l=1 solid
    harmonics, nonzero seed E and signed/zero batched amplitudes.
    Relative errors are nonlinear and must not be added this way.
    This tests diagnostic reuse, not satisfaction of the boundary laws.
    """
    xp = get_array_module()
    grid = SphericalGrid(theta=[25, 75, 100, 155], phi=[17, 73, 153, 291])
    radii = np.array([1.2, 1.8, 2.4, 1.3])
    amplitude = xp.asarray([0.7, -0.2, 0.0])

    def baseline(points, radius):
        t = xp.deg2rad(xp.asarray(points.theta))
        # -grad(r*cos(theta)) is a uniform Cartesian magnetic field.
        return xp.stack((-xp.cos(t), xp.sin(t), xp.zeros_like(t)))[..., None] * amplitude

    def change(points, radius):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        # -grad(sin(theta)*cos(phi)/r^2) is an x-directed dipole.
        field = xp.stack((2 * xp.sin(t) * xp.cos(p), -xp.cos(t) * xp.cos(p), xp.sin(p)))
        return (0.03 * field / xp.asarray(radius) ** 3)[..., None] * amplitude

    def seed(points):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        s, c = xp.sin(t), xp.cos(t)
        return xp.stack((-0.5 * s**2, s * c, s * xp.cos(p)))[..., None] * amplitude

    options = dict(
        inner_radius=1.0,
        outer_radius=3.0,
        dipole_moment=-3.0,
        quadrature_order=12,
        derivative_step=0.001,
    )
    original = dipole_faraday_residuals(baseline, seed, grid, radii, **options)
    delta = dipole_faraday_residuals(
        change, lambda g: xp.zeros((3, g.size, amplitude.size)), grid, radii, **options
    )
    total = dipole_faraday_residuals(
        lambda g, r: baseline(g, r) + change(g, r), seed, grid, radii, **options
    )
    for name in (
        "magnetic_rate_T_per_s",
        "electric_field_V_m",
        "parallel_electric_V_m",
        "curl_E_T_per_s",
        "curl_B_rate_T_per_s_m",
        "div_B_rate_T_per_s_m",
        "seed_radial_residual_T_per_s",
        "residual_T_per_s",
        "transported_seed_residual_T_per_s",
    ):
        np.testing.assert_allclose(
            total[name], original[name] + delta[name], rtol=2e-12, atol=2e-12
        )
        np.testing.assert_array_equal(total[name][..., -1], 0)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("jump_direction", ["normal", "tangential"])
def test_ribbon_interface_loops_distinguish_normal_and_tangential_electric_jumps(
    polarity, jump_direction
):
    """Distinguish a permitted normal jump from a singular curl source.

    At f=a*sin(theta)^2/r=a/R, -H(f-a/R)*grad(f) has only a normal
    electric jump and zero distributional curl. In contrast,
    H(f-a/R)*cos(m*phi)/(r*sin(theta))*e_phi has zero classical curl
    off the sheet but a nonzero circulation across it. Both fields
    are ideal and have zero magnetic rate. The latter deliberately
    violates seed Faraday; ribbon transport must preserve that defect.
    """
    xp = get_array_module()
    a, R, m = 1.0, 3.0, 3
    amplitudes = xp.asarray([0.7, -0.2, 0.0])
    radii = np.tile([1.2, 1.8, 2.4], 2)
    theta = np.arcsin(np.sqrt(radii[:3] / R))
    theta = np.r_[theta, np.pi - theta]
    phi, longitude_width = 0.4, 0.2
    centres = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))

    def zero_rate(points, radius):
        return xp.zeros((3, points.size, amplitudes.size))

    def exact_electric(points, radius):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        r = xp.asarray(radius)
        s, c = xp.sin(t), xp.cos(t)
        f = a * s**2 / r
        if jump_direction == "normal":
            field = xp.stack((f / r, -2 * a * s * c / r**2, xp.zeros_like(t)))
        else:
            field = xp.stack((xp.zeros_like(t), xp.zeros_like(t), xp.cos(m * p) / (r * s)))
        return (field * (f > a / R))[..., None] * amplitudes

    def mapped_electric(points, radius):
        return dipole_mapped_electric_field(
            zero_rate,
            lambda g: exact_electric(g, a),
            points,
            radius,
            inner_radius=a,
            outer_radius=R,
            dipole_moment=polarity * 3.0,
            quadrature_order=8,
        )

    probes = SphericalGrid(
        theta=np.rad2deg(np.r_[theta - 0.02, theta + 0.02]), phi=np.rad2deg(phi)
    )
    probe_radii = np.tile(radii, 2)
    field = mapped_electric(probes, probe_radii)
    np.testing.assert_allclose(field, exact_electric(probes, probe_radii), atol=2e-14)
    t = np.deg2rad(probes.theta)
    direction = np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
    np.testing.assert_allclose(np.sum(field * direction[..., None], axis=0), 0, atol=2e-14)
    curl, _ = spherical_vector_derivatives(
        mapped_electric, probes, probe_radii, derivative_step=1e-4
    )
    np.testing.assert_allclose(curl, 0, atol=2e-11)

    # Integrate actual mapped fields around shrinking loops across the
    # separator. The expected voltage comes from the analytic azimuthal
    # line integral, not a finite difference or a fitted jump.
    expected = np.zeros((centres.size, amplitudes.size))
    if jump_direction == "tangential":
        orientation = np.repeat([1, -1], 3)
        expected = (
            orientation[:, None]
            * (2 * np.cos(m * phi) * np.sin(m * longitude_width) / m)
            * np.asarray(amplitudes)
        )
    for width in (0.01, 0.001, 0.0001):
        flux, circulation = boundary_faraday_fluxes(
            centres,
            radii,
            lambda g, r: zero_rate(g, r)[0],
            mapped_electric,
            half_width=np.array([width, longitude_width]),
            quadrature_order=12,
        )
        np.testing.assert_array_equal(flux, 0)
        np.testing.assert_allclose(circulation, expected, atol=3e-13)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("seed_defect", [0, 0.03])
def test_interior_faraday_audit_distinguishes_mapping_and_boundary_errors(polarity, seed_defect):
    """A wrong sheet E propagates along B0; mapping does not repair it.

    Use independently differentiated ideal E=-omega*cos(theta)*cos(phi)
    grad(psi)-Bz_dot*r*sin(theta)/2 e_phi. An added sheet field
    c*sin(theta)*cos(phi) e_phi transports to
    c*a²/r²*sin(theta)*cos(phi) e_phi. Its curl is exactly
    c*a²*cos(phi)/M times the background B0.
    This tests all three components, both hemispheres/polarities, and
    separates the seed error from magnetic reconstruction or fitting.
    """
    xp = get_array_module()
    a, R, M, omega, vertical_rate = 1.0, 2.4, polarity * 3.0, 0.02, 0.015
    grid = SphericalGrid(theta=[25, 70, 105, 155], phi=[17, 73, 153, 291])
    r = np.array([1.2, 1.7, 1.9, 1.3])

    def rate(points, radius):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        s, c = xp.sin(t), xp.cos(t)
        return omega * M / xp.asarray(radius) ** 3 * xp.stack(
            (2 * c**2 * xp.sin(p), s * c * xp.sin(p), -(s**3) * xp.cos(p))
        ) + vertical_rate * xp.stack((c, -s, xp.zeros_like(s)))

    def sheet(points):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        s, c = xp.sin(t), xp.cos(t)
        return -omega * c * xp.cos(p) * M / a**2 * xp.stack(
            (-(s**2), 2 * s * c, xp.zeros_like(s))
        ) + xp.stack(
            (
                xp.zeros_like(s),
                xp.zeros_like(s),
                s * (seed_defect * xp.cos(p) - vertical_rate * a / 2),
            )
        )

    checked = dipole_faraday_residuals(
        rate,
        sheet,
        grid,
        r,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        quadrature_order=12,
        derivative_step=1e-3,
        radial_breaks=np.linspace(a, R, 9)[1:-1],
        theta_breaks=np.linspace(0, 180, 17)[1:-1],
    )
    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    expected = (
        seed_defect
        * a**2
        * np.cos(p)
        / r**3
        * np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
    )
    np.testing.assert_allclose(checked["residual_T_per_s"], expected, atol=5e-13)
    np.testing.assert_allclose(checked["transported_seed_residual_T_per_s"], expected, atol=5e-13)
    assert checked["propagation_relative"] < 4e-11
    assert checked["perpendicular_relative"] < 4e-11
    assert checked["radially_scaled_divergence_relative"] < 4e-11
    assert (checked["faraday_relative"] > 0.1) == bool(seed_defect)
    # The south cap starts at the south sheet, but the southern
    # branch of a closed line starts in the north and crosses its apex.
    assert checked["seed_theta_deg"][2] < 90 < checked["seed_theta_deg"][3]


def test_supplied_normal_trace_cannot_hide_a_volume_faraday_defect():
    """A separate normal trace changes the diagnostic, never the field.

    B_dot is a uniform vertical field. An intentionally wrong sheet E
    leaves a real Faraday defect; even a trace chosen to cancel its seed
    diagnostic must leave the measured volume defect untouched.
    """
    xp = get_array_module()
    a, R, M, vertical_rate = 1.0, 2.4, 3.0, 0.015
    grid = SphericalGrid(theta=[25, 105], phi=[17, 153])
    radii = np.array([1.2, 1.9])

    def rate(points, radius):
        theta = xp.deg2rad(xp.asarray(points.theta))
        return vertical_rate * xp.stack((xp.cos(theta), -xp.sin(theta), xp.zeros_like(theta)))

    def sheet(points):
        # The compatible value would be -vertical_rate*a*sin(theta)/2.
        return xp.zeros((3, points.size))

    settings = dict(
        inner_radius=a, outer_radius=R, dipole_moment=M, quadrature_order=16, derivative_step=1e-3
    )
    original = dipole_faraday_residuals(rate, sheet, grid, radii, **settings)

    def interior_rate(points, radius):
        # A layer-volume evaluator need not support its limiting trace.
        assert np.all(np.asarray(radius) > a)
        return rate(points, radius)

    separate = dipole_faraday_residuals(
        interior_rate,
        sheet,
        grid,
        radii,
        seed_normal_rate=lambda points: xp.zeros(points.size),  # deliberately wrong
        **settings,
    )
    for name in (
        "magnetic_rate_T_per_s",
        "electric_field_V_m",
        "curl_E_T_per_s",
        "curl_B_rate_T_per_s_m",
        "div_B_rate_T_per_s_m",
        "residual_T_per_s",
    ):
        np.testing.assert_array_equal(separate[name], original[name])
    assert original["faraday_relative"] > 0.1
    assert original["propagation_relative"] < 1e-9
    np.testing.assert_array_equal(separate["seed_radial_residual_T_per_s"], 0)
    np.testing.assert_array_equal(separate["transported_seed_residual_T_per_s"], 0)
    assert separate["propagation_relative"] == separate["faraday_relative"]


@pytest.mark.parametrize("null", [False, True])
def test_ribbon_audit_skips_only_zero_weights_and_restores_sample_order(null):
    """Reordered/batched evaluation cannot change either ribbon flux."""
    xp = get_array_module()
    start = np.array([20, 70, 150])
    ribbon = dipole_ribbon_quadrature(
        np.array([0.1, 0.3, 0.2]),
        [13, 73, 241],
        start,
        start if null else [25, 115, 143],
        dipole_moment=3.0,
        theta_breaks=np.linspace(1, 179, 179),
    )
    calls = []

    def field(points, r):
        t, p, r = (
            xp.deg2rad(xp.asarray(points.theta)),
            xp.deg2rad(xp.asarray(points.phi)),
            xp.asarray(r),
        )
        return xp.stack((r * xp.cos(t), xp.sin(t) * xp.cos(p), r * xp.sin(p)))

    def record(points, r):
        calls.append(r)
        return field(points, r)

    actual = _ribbon_field_values(record, ribbon)
    dense = field(SphericalGrid(theta=ribbon["theta"], phi=ribbon["phi"]), ribbon["r"].ravel())
    active = np.any(ribbon["area_weights"] != 0, axis=(0, 1)).ravel()
    assert sum(len(values) for values in calls) == active.sum()
    assert active.sum() < active.size
    if calls:
        assert all(len(values) <= 256 for values in calls)
        assert np.all(np.diff(np.concatenate(calls)) >= 0)
    np.testing.assert_allclose(actual[:, active], dense[:, active], atol=0)
    np.testing.assert_array_equal(actual[:, ~active], 0)
    flux = ribbon_flux_operator(ribbon["area_weights"])
    np.testing.assert_allclose(flux(actual), flux(dense), rtol=2e-15, atol=1e-14)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("include_junction_current", [False, True])
def test_dynamic_boundary_satisfies_integrated_ribbon_induction(
    polarity, include_junction_current
):
    """Both cap ends and conjugate footpoints obey retained Faraday.

    Integrate the geometric line inductance and endpoint electric fields
    against every retained torsional test field. Neither the magnetic
    energy matrix nor its boundary-work assembly enters this identity.
    Finite current spaces enforce these integrated equations, not every
    pointwise ribbon equation. Random initial normal fields at BOTH
    spheres exercise the magnetic continuation and Hall coupling.
    """
    xp = get_array_module()
    a, R, M, speed = 6.5e6, 13e6, polarity * 8e15, 1e6
    segments = dipole_gap_segments(
        np.linspace(0, 1, 7), [0, 360], inner_radius=a, outer_radius=R, dipole_moment=M
    )
    grid = dipole_boundary_grid(segments, 32, 1)
    gap = DipoleGap(
        segments,
        SHBasis(6, 0),
        grid,
        [a, R],
        current_quadrature_order=32,
        radial_quadrature_order=4,
        include_junction_current=include_junction_current,
        outer_normal="dynamic",
    )
    theta = xp.deg2rad(xp.asarray(grid.theta))
    B0 = M / R**3 * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    # Choose density for a constant v_A, so the independent endpoint
    # formula below needs only dipole direction, not another load call.
    density = xp.sum(B0**2, axis=0) / (MU0 * speed**2)
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    impedance = alfven_impedance_operator(B0, density, normal)
    operators = gap.impedance_evolution_operators(
        pointwise_component_map(_resistance(grid.theta, polarity)), impedance
    )
    state = xp.asarray(np.random.default_rng(450).normal(size=gap.state_shape) * 1e-9)
    rate = operators["state"](state)
    count = gap.basis.coefficient_count
    trials = xp.asarray(np.eye(gap.state_shape[0])[:, count:-count] * 1e-9)
    trial_alpha = np.asarray(gap.alpha_operator(trials))
    alpha_dot = np.asarray(gap.alpha_operator(rate))
    edges = np.asarray(segments["flux_edges"])
    indices = np.asarray(segments["segment_indices"])[..., 0]
    nodes, weights = roots_legendre(48)
    flux_work, electric_work = [], []
    for branch in (0, 1):
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            closed = lo >= a / R
            if closed and branch == 1:
                continue  # One closed ribbon connects both ionospheres.
            endpoint_radius = a if closed else R
            c0, c1 = np.sqrt(1 - np.array([hi, lo]) * endpoint_radius / a)
            cosine = (c0 + c1 + (c1 - c0) * nodes) / 2
            flux = a / endpoint_radius * (1 - cosine**2)
            df = a / endpoint_radius * cosine * (c1 - c0) * weights
            mu_I = np.sqrt(1 - flux)
            mu_start = mu_I if branch == 0 else -mu_I
            mu_end = -mu_I if closed else (-cosine if branch else cosine)
            angles = np.rad2deg(np.arccos(np.stack((mu_start, mu_end))))
            radii = np.broadcast_to([[a], [endpoint_radius]], angles.shape).ravel()
            endpoints = SphericalGrid(theta=angles.ravel(), phi=np.zeros(angles.size))
            field = gap.field_operator(endpoints, radii)(state)
            below = gap.basis.surface_gradient_operator(endpoints)(
                gap.inner_Br_operator(state) / xp.asarray(gap.basis.n)
            )
            jump = field[1:] - below
            current = xp.stack((-jump[1], jump[0])) / MU0
            sheet_E = xp.einsum("cdp,dp->cp", _resistance(endpoints.theta, polarity), current)
            angle = np.deg2rad(endpoints.theta)
            C = np.abs(2 * np.cos(angle)) / np.sqrt(1 + 3 * np.cos(angle) ** 2)
            # g_theta=b_phi/mu0, Z_theta=mu0*v_A*abs(B_r)/|B|.
            outer_E_theta = speed * C * np.asarray(field[2])
            E_theta = np.where(radii == a, np.asarray(sheet_E[0]), outer_E_theta)
            covectors = (E_theta * radii**2 / (2 * M * np.sin(angle) * np.cos(angle))).reshape(
                2, -1
            )
            # F=mu0*M/a*integral_0^f alpha df. Integrate each constant
            # alpha patch directly, without evaluating magnetic fields.
            widths = np.clip(flux[:, None] - edges[:-1], 0, np.diff(edges))
            Fdot = MU0 * M / a * (widths @ alpha_dot[indices[branch]])
            Ftest = MU0 * M / a * (widths @ trial_alpha[indices[branch]])
            if include_junction_current and closed:
                Fdot += a * np.asarray(gap.junction_amplitude_operator(rate))[0]
                Ftest += a * np.asarray(gap.junction_amplitude_operator(trials))
            inductance = a**2 / (M * flux**2) * (mu_start - mu_end)
            orientation = -1 if branch else 1
            measure = orientation * M / a * df
            flux_work.append(Ftest.T @ (measure * inductance * Fdot))
            electric_work.append(Ftest.T @ (measure * (covectors[0] - covectors[1])))
    actual, expected = np.sum(flux_work, axis=0), np.sum(electric_work, axis=0)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 5e-10


def test_dynamic_boundary_torsional_evolution_converges_to_line_inductance():
    """Refine current space against independent exact ribbon dynamics.

    Hall-free torsion leaves both normal magnetic traces zero, without
    prescribing either trace. The exact local solution is
    F(f,0)*exp(-lambda*t), with lambda from ribbon inductance and loads.
    Its cap/closed jump is an actual sheet-current coordinate,
    not a smoothed transition. Compare finite magnetic twist, not the
    pointwise density of that delta current.
    """
    xp = get_array_module()
    a, R, M, speed, etaP, beta0, time = 6.5e6, 13e6, 8e15, 8e5, 0.1, 1e-9, 20.0
    nodes, weights = roots_legendre(64)
    flux = np.concatenate((0.25 * (1 + nodes), 0.5 + 0.25 * (1 + nodes)))
    weights = np.tile(weights, 2) / 4
    angle = np.rad2deg(np.arcsin(np.sqrt(flux)))
    output = SphericalGrid(theta=angle, phi=np.zeros_like(angle))
    decay = absorbing_twist_decay_rate(
        flux, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
    )
    exact_twist = a * beta0 * flux * np.exp(-time * decay)
    errors = []
    for cells in (3, 6, 12):
        segments = dipole_gap_segments(
            np.r_[np.linspace(0, 0.5, cells + 1), np.linspace(0.5, 1, cells + 1)[1:]],
            [0, 360],
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
        )
        grid = dipole_boundary_grid(segments, 24, 1)
        theta = xp.deg2rad(xp.asarray(grid.theta))
        direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
        B0 = M / R**3 * direction
        density = xp.sum(B0**2, axis=0) / (MU0 * speed**2)
        normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
        impedance = alfven_impedance_operator(B0, density, normal)
        direction = direction / xp.linalg.norm(direction, axis=0)
        resistance = pointwise_component_map(
            perpendicular_resistance_tensor(etaP, 0, direction)[1:, 1:]
        )
        gap = DipoleGap(
            segments,
            SHBasis(2, 0),
            grid,
            [a, R],
            current_quadrature_order=24,
            radial_quadrature_order=4,
            include_junction_current=True,
            outer_normal="dynamic",
        )
        evolution = gap.impedance_evolution_operators(resistance, impedance)["state"]
        embedding = gap.alpha_operator.to_matrix() * (MU0 * M / a**2)
        initial = embedding.T @ xp.full(embedding.shape[0], beta0)
        # SciPy's exponential is an explicit CPU boundary for this test;
        # magnetic assembly and evaluation use both tested backends.
        final = xp.asarray(expm(time * evolution.to_matrix(backend="numpy"))) @ initial
        np.testing.assert_allclose(gap.inner_Br_operator(final), 0, atol=1e-22)
        np.testing.assert_allclose(gap.outer_Br_operator(final), 0, atol=1e-22)
        twist = np.asarray(gap.field_operator(output, a)(final))[2] * a * np.sqrt(flux)
        errors.append(
            np.sqrt(
                np.sum(weights * (twist - exact_twist) ** 2) / np.sum(weights * exact_twist**2)
            )
        )
    assert errors[-1] < 0.0015
    assert np.all(np.asarray(errors[1:]) < 0.55 * np.asarray(errors[:-1]))


def test_dynamic_poloidal_field_satisfies_pointwise_phi_ribbons():
    """Check the other ribbon covector without energy or ribbon helpers.

    With zero Hall resistance and constant v_A, axisymmetric potential
    magnetic fields give bandlimited E_phi on both spheres. The normal
    SH space therefore resolves this manufactured case exactly. For
    each individual line, integrate B_dot through its longitude ribbon
    using x_theta cross x_phi=(r² sin(theta),-2r² cos(theta),0), derived
    directly from the dipole line r=(M/psi)*sin(theta)². Compare with
    endpoint covectors r*sin(theta)*E_phi at cap and conjugate ends.
    This subspace does not establish general Hall/MAGE convergence.
    """
    xp = get_array_module()
    a, R, M, speed, etaP = 6.5e6, 13e6, 8e15, 1e6, 0.1
    segments = dipole_gap_segments(
        np.linspace(0, 1, 7), [0, 360], inner_radius=a, outer_radius=R, dipole_moment=M
    )
    grid = dipole_boundary_grid(segments, 24, 1)
    gap = DipoleGap(
        segments,
        SHBasis(6, 0),
        grid,
        [a, R],
        current_quadrature_order=24,
        radial_quadrature_order=4,
        outer_normal="dynamic",
    )
    theta = xp.deg2rad(xp.asarray(grid.theta))
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    B0 = M / R**3 * direction
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    impedance = alfven_impedance_operator(B0, xp.sum(B0**2, axis=0) / (MU0 * speed**2), normal)
    direction = direction / xp.linalg.norm(direction, axis=0)
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(etaP, 0, direction)[1:, 1:]
    )
    evolution = gap.impedance_evolution_operators(resistance, impedance)["state"]
    count = gap.basis.coefficient_count
    state = np.zeros(gap.state_shape)
    values = np.random.default_rng(206).normal(size=2 * count) * 1e-9
    state[:count], state[-count:] = values[:count], values[count:]
    state = xp.asarray(state)
    rate = evolution(state)
    np.testing.assert_allclose(gap.volume_current_coordinates(rate), 0, atol=1e-22)

    endpoints_theta = np.asarray(segments["endpoint_theta"])
    endpoints_r = np.asarray(segments["endpoint_r"])
    endpoints = SphericalGrid(theta=endpoints_theta.ravel(), phi=0)
    field = gap.field_operator(endpoints, endpoints_r.ravel())(state)
    below = gap.basis.surface_gradient_operator(endpoints)(
        gap.inner_Br_operator(state) / xp.asarray(gap.basis.n)
    )
    sheet_E_phi = etaP * (field[1] - below[0]) / MU0
    upper_E_phi = -speed * field[1]
    E_phi = np.asarray(
        xp.where(xp.asarray(endpoints_r.ravel() == a), sheet_E_phi, upper_E_phi)
    ).reshape(endpoints_r.shape)
    covectors = endpoints_r * np.sin(np.deg2rad(endpoints_theta)) * E_phi

    nodes, weights = roots_legendre(48)
    start, end = np.deg2rad(endpoints_theta)
    theta = (start + end)[None] / 2 + nodes[:, None] * (end - start)[None] / 2
    radii = M / np.asarray(segments["psi"])[None] * np.sin(theta) ** 2
    samples = SphericalGrid(theta=np.rad2deg(theta.ravel()), phi=0)
    magnetic_rate = np.asarray(gap.field_operator(samples, radii.ravel())(rate))
    magnetic_rate = magnetic_rate.reshape((3,) + radii.shape)
    integrand = radii**2 * (
        np.sin(theta) * magnetic_rate[0] - 2 * np.cos(theta) * magnetic_rate[1]
    )
    flux_rate = np.sum(weights[:, None] * integrand, axis=0) * (end - start) / 2
    expected = covectors[0] - covectors[1]
    np.testing.assert_allclose(flux_rate, expected, rtol=3e-11, atol=1e-9)

    def sheet_electric(points, current):
        angle = xp.deg2rad(xp.asarray(points.theta))
        direction = xp.stack((2 * xp.cos(angle), xp.sin(angle), xp.zeros(points.size)))
        direction /= xp.linalg.norm(direction, axis=0)
        return xp.einsum(
            "cdp,dp->cp", perpendicular_resistance_tensor(etaP, 0, direction)[:, 1:], current
        )

    def boundary_electric(points, B):
        angle = xp.deg2rad(xp.asarray(points.theta))
        c = xp.abs(2 * xp.cos(angle)) / xp.sqrt(1 + 3 * xp.cos(angle) ** 2)
        Et = speed * c * B[2]
        return xp.stack((-xp.tan(angle) / 2 * Et, Et, -speed * B[1]))

    check = impedance_ribbon_residuals(
        gap,
        state,
        rate,
        sheet_electric=sheet_electric,
        boundary_electric=boundary_electric,
        order=24,
        trace_order=16,
    )
    attribution = check["normal_trace_attribution"]
    np.testing.assert_allclose(attribution["normal_trace_contribution_V_m"], 0, atol=2e-18)
    np.testing.assert_allclose(attribution["remaining_gap_residual_V_m"], 0, atol=2e-16)

    # Deliberately change the rate, not E, to introduce a known normal
    # Faraday error. Poloidal induction depends only on normal rates;
    # the attribution must retain the entire signed ribbon residual.
    changed = impedance_ribbon_residuals(
        gap,
        state,
        0.3 * rate,
        sheet_electric=sheet_electric,
        boundary_electric=boundary_electric,
        order=24,
        trace_order=16,
    )
    attribution = changed["normal_trace_attribution"]
    # This Hall-free axisymmetric E is entirely DF. A rate reduced to
    # 30% leaves 70% of each endpoint E as its normal-Faraday error.
    # Check both signed pieces independently, before their cancellation.
    np.testing.assert_allclose(
        attribution["transported_start_contribution_V_m"],
        0.7 * np.asarray(check["transported_endpoint_E_V_m"]),
        rtol=1e-10,
        atol=2e-16,
    )
    np.testing.assert_allclose(
        attribution["negative_end_contribution_V_m"],
        -0.7 * np.asarray(check["endpoint_E_V_m"])[1],
        rtol=1e-10,
        atol=2e-16,
    )
    for region, selected in (("caps", slice(0, 6)), ("closed", slice(6, 9))):
        count = 6 if region == "caps" else 3
        for array, rms in (
            ("transported_start_contribution_V_m", "transported_start_rms_V_m"),
            ("negative_end_contribution_V_m", "end_rms_V_m"),
        ):
            np.testing.assert_allclose(
                attribution[region][rms],
                np.linalg.norm(np.asarray(attribution[array])[:, selected]) / np.sqrt(count),
            )
    original_error = np.asarray(changed["reconstructed_inductive_change_V_m"]) - np.asarray(
        changed["required_inductive_change_V_m"]
    )
    assert np.linalg.norm(original_error) > 1e-5
    np.testing.assert_allclose(
        attribution["normal_trace_contribution_V_m"], original_error, rtol=1e-10, atol=2e-16
    )
    np.testing.assert_allclose(attribution["remaining_gap_residual_V_m"], 0, atol=2e-16)
