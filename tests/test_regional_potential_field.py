"""Independent checks of the direct magnetic layer integral."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.math import get_array_module, get_backend
from scipy.special import roots_legendre
from scripts.tools.check_boundary_lifting import prepare_lifted_potential_field
from scripts.tools.check_gap_reconstruction import (
    potential_trace_operators,
    spherical_vector_derivatives,
)
from scripts.tools.check_regional_traces import (
    _spherical_newton_kernel,
    closed_endpoint_embedding,
    prepare_regional_potential_field,
    regional_closed_embedding,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator


@pytest.mark.parametrize("radius_ratio", [0.5, 0.9])
@pytest.mark.parametrize("cutoff", [1, 4])
def test_lower_regular_image_tail_has_uniform_l2_bound(radius_ratio, cutoff):
    """Check the addition-theorem bound without a fitted field tail."""
    xp = get_array_module()
    basis = SHBasis(10, 10)
    n = np.asarray(basis.n)
    a, R = 2.0, 2.0 / radius_ratio
    # Integrate the actual library harmonics to normalize their input
    # L2(dOmega) norm independently of coefficient conventions.
    mu, weights = roots_legendre(12)
    sphere = SphericalGrid(
        theta=np.rad2deg(np.arccos(mu[:, None])), phi=np.arange(21)[None] * 360 / 21
    )
    Y = np.asarray(basis.scalar_evaluation_array(sphere))
    area = np.broadcast_to(weights[:, None] * (2 * np.pi / 21), (12, 21)).ravel()
    norms = np.sqrt(np.einsum("pn,pn,p->n", Y, Y, area))
    coefficients = xp.asarray(np.eye(len(n)) * (n > cutoff) / norms)
    zero = xp.zeros_like(coefficients)

    def zero_free(grid, radii):
        return xp.zeros((3, grid.size, len(n))), xp.zeros((grid.size, 3, len(n)))

    field = prepare_lifted_potential_field(
        zero_free,
        basis,
        coefficients,
        zero,
        xp.stack((zero, zero)),
        inner_radius=a,
        outer_radius=R,
    )
    grid = SphericalGrid(theta=[0, 31, 78, 145, 180], phi=[0, 17, 89, 231, 50])
    # The Hilbert--Schmidt norm bounds vector point evaluation. Summing
    # all 2*l+1 phases gives l*(2*l+1)^2/(4*pi) before the image factor.
    degrees = np.arange(cutoff + 1, basis.max_degree + 1)
    q = radius_ratio**2
    for radius in (a, (a + R) / 2, R):
        value, _ = field(grid, radius)
        exact = (
            radius_ratio**4
            / (4 * np.pi)
            * np.sum(degrees**3 * q**degrees * (radius / R) ** (2 * degrees - 2))
        )
        np.testing.assert_allclose(np.sum(np.asarray(value) ** 2, axis=(0, 2)), exact, rtol=5e-14)
    # The positive closed form bounds the entire omitted infinite tail,
    # uniformly for a <= r <= R; it does not assume smooth input u.
    L = cutoff + 1
    tail = q**L * (
        L**3 / (1 - q)
        + 3 * L**2 * q / (1 - q) ** 2
        + 3 * L * q * (1 + q) / (1 - q) ** 3
        + q * (1 + 4 * q + q * q) / (1 - q) ** 4
    )
    degrees = np.arange(L, 5000)
    np.testing.assert_allclose(tail, np.sum(degrees**3 * q**degrees), rtol=5e-15)
    assert exact <= radius_ratio**4 * tail / (4 * np.pi)


def test_newton_kernel_and_derivatives_match_longitude_quadrature():
    """Differentiate 1/|rho*n-n'| without Legendre Q identities."""
    phi = (np.arange(8192) + 0.5) * 2 * np.pi / 8192
    rho, theta = np.array([0.6, 1.03, 1.8, 4]), np.array([0.7, 1.1, 2.2, 2.8])
    mu = 0.3
    st, ct, ss = np.sin(theta), np.cos(theta), np.sqrt(1 - mu * mu)
    dot = ct[:, None] * mu + st[:, None] * ss * np.cos(phi)
    distance = np.sqrt(rho[:, None] ** 2 + 1 - 2 * rho[:, None] * dot)
    angular_dot = -st[:, None] * mu + ct[:, None] * ss * np.cos(phi)
    integrands = np.stack(
        (
            1 / distance,
            -(rho[:, None] - dot) / distance**3,
            rho[:, None] * angular_dot / distance**3,
        )
    )
    expected = np.einsum("cpl,ml->cmp", integrands, np.cos(np.arange(5)[:, None] * phi)) / (
        2 * len(phi)
    )
    actual = _spherical_newton_kernel(4, rho, ct, mu)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=3e-15)


def test_direct_potential_field_recovers_solid_harmonics_on_both_sides():
    """Check components, batches, units, and exact above trace."""
    backend, xp = get_backend(), get_array_module()
    degree, cap, order = 3, 2, 3
    width = 2 + degree + 1 + 2 * (cap + 1)
    coefficients = np.zeros(((2 * order + 1) * width - 1, 3))
    coefficients[0, 0] = 1  # cos(theta)
    coefficients[width - 1, 1] = 1  # sin(theta)*cos(phi)
    coefficients[6 * width, 2] = 1  # sin(theta)^3*cos(theta)*sin(3*phi)
    # Retain differently sized and exactly zero histories independently.
    scales = np.array([1e-9, 1e-16, 0])
    coefficients = xp.asarray(coefficients[..., None] * scales)
    field = prepare_regional_potential_field(
        coefficients,
        degree,
        order,
        cap_degree=cap,
        inner_radius=2,
        outer_radius=3.6,
        relative_tolerance=1e-10,
    )
    theta = np.tile([25, 70, 105, 150], 5)
    phi = np.tile([13, 57, 171, 290], 5)
    rho = np.repeat([0.6, 0.995, 1, 1.005, 2], 4)
    grid = SphericalGrid(theta=theta, phi=phi)
    t, p = np.deg2rad(theta), np.deg2rad(phi)
    s, c = np.sin(t), np.cos(t)
    u = np.stack((c, s * np.cos(p), s**3 * c * np.sin(3 * p)), axis=-1)
    gt = np.stack((-s, c * np.cos(p), (3 * s * s * c * c - s**4) * np.sin(3 * p)), axis=-1)
    gp = np.stack((0 * s, -np.sin(p), 3 * s * s * c * np.cos(3 * p)), axis=-1)
    ell = np.array([1, 1, 4])
    outside = rho[:, None] >= 1
    power = rho[:, None] ** np.where(outside, -ell - 2, ell - 1)
    tangential = np.where(outside, -ell, ell + 1)
    expected = (
        np.stack((ell * (ell + 1) * u, tangential * gt, tangential * gp)) * power / (2 * ell + 1)
    )
    actual, errors = field(grid, 2 * rho)
    for j, scale in enumerate(scales[:2]):
        np.testing.assert_allclose(actual[..., j] / scale, expected, rtol=2e-10, atol=2e-12)
    np.testing.assert_array_equal(actual[..., -1], 0)
    assert errors.shape == (grid.size, 3, 3, 3)
    assert np.isfinite(errors).all()
    zero_field = prepare_regional_potential_field(
        xp.zeros(coefficients.shape[0]),
        degree,
        order,
        cap_degree=cap,
        inner_radius=2,
        outer_radius=3.6,
    )
    zero, zero_error = zero_field(grid, 2 * rho)
    np.testing.assert_array_equal(zero, 0)
    np.testing.assert_array_equal(zero_error, 0)
    assert get_backend() == backend


def test_lifted_potential_field_recovers_independent_finite_gap_solution():
    """Both lifts and the finite-gap image are needed, with their signs.

    A smooth regional sheet has an exact solid-harmonic continuation.
    Compare the direct-sheet decomposition to a boundary-normal solve
    at both spheres and in the volume; retain mixed scales and zero.
    """
    xp = get_array_module()
    basis = SHBasis(4, 3)
    a, R = 2.0, 3.6
    degree, cap, order = 3, 2, 3
    width = 2 + degree + 1 + 2 * (cap + 1)
    coefficients = np.zeros(((2 * order + 1) * width - 1, 3))
    coefficients[0, 0] = 1
    coefficients[width - 1, 1] = 1
    coefficients[6 * width, 2] = 1
    options = dict(inner_radius=a, outer_radius=R, cap_degree=cap)
    projection, *_ = regional_potential_traces(
        basis, degree, energy_degree=4, quadrature_order=24, **options
    )
    # Flatten two independent batch axes only at the diagnostic input;
    # the helper itself must preserve arbitrary scientific batch axes.
    scales = xp.asarray([1e-9, 1e-16, 0])
    coefficients = xp.asarray(coefficients)[..., None] * scales
    lower = xp.einsum("nu,usb->nsb", projection, coefficients)
    rng = np.random.default_rng(3127)
    upper = xp.asarray(rng.normal(size=lower.shape)) * scales
    lifts = xp.asarray(rng.normal(size=(2,) + lower.shape)) * scales
    free = prepare_regional_potential_field(
        coefficients, degree, order, **options, relative_tolerance=1e-10
    )
    field = prepare_lifted_potential_field(
        free, basis, lower, upper, lifts, inner_radius=a, outer_radius=R
    )
    points = SphericalGrid(theta=[25, 70, 105, 150], phi=[13, 57, 171, 290])
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    q = normal(xp.stack((lower, upper)) + lifts)
    for radius in (a, 2.7, R, np.array([a, 2.7, 3.4, R])):
        expected = gap_boundary_field_operator(
            SolidHarmonicOperators(basis), points, radius, inner_radius=a, outer_radius=R
        )(q)
        actual, _ = field(points, radius)
        for j, scale in enumerate(np.asarray(scales)[:2]):
            np.testing.assert_allclose(
                actual[..., j] / scale, expected[..., j] / scale, rtol=3e-10, atol=5e-11
            )
        np.testing.assert_array_equal(actual[..., -1], 0)


@pytest.mark.parametrize("cutoff", [2, 4])
def test_lifted_harmonic_tail_replay_matches_truncated_reconstruction(cutoff):
    """Removing upper and both lift tails matches a smaller SH basis.

    The nonzero free field and bandlimited lower image must cancel
    from the difference. Keep both scientific batch axes and a zero
    field; compare at both boundaries and mixed interior radii.
    """
    xp = get_array_module()
    basis, coarse_basis = SHBasis(6, 2), SHBasis(cutoff, 2)
    a, R = 2.0, 3.6
    points = SphericalGrid(theta=[25, 70, 105, 150], phi=[13, 57, 171, 290])
    radii = xp.asarray([a, 2.5, 3.1, R])
    rng = np.random.default_rng(3128)
    amplitudes = xp.asarray([[1, 0.1, 0], [-0.4, 2, 0]])
    shape = (basis.coefficient_count,) + amplitudes.shape
    lower = xp.asarray(rng.normal(size=shape)) * amplitudes
    lower = xp.where(xp.asarray(basis.n)[:, None, None] <= 2, lower, 0)
    upper = xp.asarray(rng.normal(size=shape)) * amplitudes
    lifts = xp.asarray(rng.normal(size=(2,) + shape)) * amplitudes

    def free_field(grid, radius):
        t = xp.deg2rad(xp.asarray(grid.theta))
        value = xp.stack((-xp.cos(t), xp.sin(t), xp.zeros_like(t)))
        return value[..., None, None] * amplitudes, xp.zeros((grid.size, 3, 2, 3))

    def zero_field(grid, radius):
        return xp.zeros((3, grid.size, 2, 3)), xp.zeros((grid.size, 3, 2, 3))

    fine = prepare_lifted_potential_field(
        free_field, basis, lower, upper, lifts, inner_radius=a, outer_radius=R
    )
    keep = basis.n <= cutoff
    coarse = prepare_lifted_potential_field(
        free_field,
        coarse_basis,
        lower[keep],
        upper[keep],
        lifts[:, keep],
        inner_radius=a,
        outer_radius=R,
    )
    tail = xp.asarray(~keep)[:, None, None]
    difference = prepare_lifted_potential_field(
        zero_field,
        basis,
        xp.zeros_like(lower),
        -upper * tail,
        -lifts * tail[None],
        inner_radius=a,
        outer_radius=R,
    )
    full, _ = fine(points, radii)
    smaller, _ = coarse(points, radii)
    delta, _ = difference(points, radii)
    np.testing.assert_allclose(full + delta, smaller, rtol=3e-14, atol=3e-14)
    np.testing.assert_array_equal(delta[..., -1], 0)


@pytest.mark.parametrize("batch_shape", [(), (2, 3)])
def test_lifted_potential_with_no_harmonic_correction_preserves_free_field(batch_shape):
    """An empty selected space adds nothing, with or without batches."""
    xp = get_array_module()
    basis = SHBasis(4, 3)
    points = SphericalGrid(theta=[27, 71, 105, 150], phi=[13, 57, 171, 290])
    values = xp.arange(3 * points.size).reshape(3, points.size)
    values = xp.broadcast_to(
        values.reshape(values.shape + (1,) * len(batch_shape)), values.shape + batch_shape
    )
    error = xp.zeros_like(values)

    def free_field(grid, radii):
        return values, error

    zero = xp.zeros((basis.coefficient_count,) + batch_shape)
    field = prepare_lifted_potential_field(
        free_field, basis, zero, zero, xp.stack((zero, zero)), inner_radius=2, outer_radius=3.6
    )
    result, returned_error = field(points, xp.asarray([2, 2.7, 3.4, 3.6]))
    np.testing.assert_array_equal(result, values)
    assert returned_error is error


@pytest.mark.parametrize("cap_coordinates", ["integrated", "polar-weighted"])
@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_regional_layer_field_matches_independent_biot_savart_and_vacuum_equations(
    cap_coordinates, closed_coordinates
):
    """Nonsmooth regional currents; direct 2D Biot-Savart reference."""
    degree, cap, order = 2, 2, 2
    width = 2 + degree + 1 + 2 * (cap + 1)
    coefficients = np.random.default_rng(591).normal(size=(2 * order + 1) * width - 1)
    options = dict(
        inner_radius=1,
        outer_radius=1.8,
        cap_degree=cap,
        cap_coordinates=cap_coordinates,
        closed_coordinates=closed_coordinates,
    )
    field = prepare_regional_potential_field(
        coefficients, degree, order, **options, relative_tolerance=1e-10
    )
    _, gradient, *_ = regional_potential_traces(
        SHBasis(4, order), degree, energy_degree=4, quadrature_order=8, **options
    )
    x, w = roots_legendre(96)
    c = np.sqrt(1 - 1 / 1.8)
    v = (x + 1) / 2
    mu = np.r_[c * x, np.sqrt(c * c + v * v / 1.8), -np.sqrt(c * c + v * v / 1.8)]
    weights = np.r_[c * w, w * v / (3.6 * abs(mu[96:192])), w * v / (3.6 * abs(mu[192:]))]
    if closed_coordinates == "sine-graded":
        mu[:96] = c * np.sin(np.pi * x / 2)
        weights[:96] = c * np.pi / 2 * np.cos(np.pi * x / 2) * w
    phi = (np.arange(128) + 0.5) * 2 * np.pi / 128
    mt, pt = np.meshgrid(mu, phi, indexing="ij")
    source = SphericalGrid(theta=np.rad2deg(np.arccos(mt.ravel())), phi=np.rad2deg(pt.ravel()))
    t, p = np.deg2rad(source.theta), np.deg2rad(source.phi)
    normal = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1)
    et = np.stack((np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)), axis=-1)
    ep = np.stack((-np.sin(p), np.cos(p), 0 * p), axis=-1)
    G = np.asarray(gradient(source)) @ coefficients
    # mu0*K = -n cross grad(u), so Ktheta=Gphi, Kphi=-Gtheta.
    current = G[1, :, None] * et - G[0, :, None] * ep
    points = SphericalGrid(theta=[23, 81, 119, 157], phi=[17, 73, 153, 291])
    radii = np.array([0.7, 1.3, 1.5, 0.6])
    t, p = np.deg2rad(points.theta), np.deg2rad(points.phi)
    frames = np.stack(
        (
            np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1),
            np.stack((np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)), axis=-1),
            np.stack((-np.sin(p), np.cos(p), 0 * p), axis=-1),
        )
    )
    displacement = radii[:, None, None] * frames[0, :, None] - normal
    cartesian = np.einsum(
        "psd,s->pd",
        np.cross(current, displacement) / np.linalg.norm(displacement, axis=-1)[..., None] ** 3,
        np.repeat(weights, len(phi)),
    ) / (2 * len(phi))
    expected = np.einsum("cpd,pd->cp", frames, cartesian)
    actual, _ = field(points, radii)
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=2e-12)
    curl, div = spherical_vector_derivatives(
        lambda g, r: field(g, r)[0], points, radii, derivative_step=2e-4
    )
    np.testing.assert_allclose(curl, 0, atol=3e-10)
    np.testing.assert_allclose(div, 0, atol=3e-10)
    above, _ = field(points, 1)
    below = above.copy()
    below[1:] += np.asarray(gradient(points)) @ coefficients
    errors = []
    for distance in (1e-3, 1e-4):
        outer, _ = field(points, 1 + distance)
        inner, _ = field(points, 1 - distance)
        errors.append(np.linalg.norm(np.stack((outer - above, inner - below))))
    # One-sided off-sheet evaluations must approach the exact traces
    # for this nonsmooth source, not just smooth eigenmodes.
    assert errors[1] < 0.11 * errors[0]


def test_direct_potential_field_preserves_compact_embedding():
    """A compact coordinate change must retain the entire source."""
    E, _ = closed_endpoint_embedding(16, 3, profile_pairs=5)
    T = regional_closed_embedding(E, 2, 1)
    x = np.random.default_rng(331).normal(size=(T.shape[1], 2))
    options = dict(inner_radius=1, outer_radius=1.7, cap_degree=2)
    compact = prepare_regional_potential_field(x, 16, 1, closed_embedding=E, **options)
    full = prepare_regional_potential_field(T @ x, 16, 1, **options)
    points = SphericalGrid(theta=[27, 83, 151], phi=[37, 154, 271])
    np.testing.assert_allclose(
        compact(points, 1.05)[0], full(points, 1.05)[0], rtol=2e-11, atol=1e-12
    )


@pytest.mark.parametrize("radii", [0, np.nan, -1])
def test_direct_potential_field_rejects_invalid_radii(radii):
    """Reject invalid evaluation radii at the diagnostic boundary."""
    field = prepare_regional_potential_field(np.zeros(7), 1, 0, inner_radius=1, outer_radius=2)
    with pytest.raises(ValueError, match="positive radii"):
        field(SphericalGrid(theta=[45], phi=[0]), radii)
