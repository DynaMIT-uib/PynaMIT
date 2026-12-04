"""Local dipole-segment currents through explicit SH gap projection."""

import numpy as np
import pytest
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, get_backend

from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    dipole_segment_current_operator,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.gap_field import (
    gap_current_projection_operators,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)


def segment_geometry():
    """One closed and two independent cap patches per longitude."""
    return dipole_gap_segments(
        [0, 0.5, 1], [0, 180, 360], inner_radius=6.5e6, outer_radius=13e6, dipole_moment=-8e15
    )


def test_constant_segment_alpha_recovers_analytic_dipole_twist_and_ribbons():
    """j=alpha B0 gives b_phi=mu0 alpha M sin(theta)/r²."""
    xp = get_array_module()
    segments = segment_geometry()
    basis = SHBasis(max_degree=3, max_order=1)
    transform = SphericalTransform(basis, gauss_legendre_grid(4), area_weighted=True)
    solid = SolidHarmonicOperators(basis)
    ribbon = dipole_ribbon_quadrature(
        segments["psi"],
        segments["phi"],
        *segments["endpoint_theta"],
        dipole_moment=segments["dipole_moment"],
        quadrature_order=64,
    )
    grid = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    radius = ribbon["r"].ravel()
    theta = xp.deg2rad(grid.theta)
    alpha = xp.full(segments["psi"].size, 0.02)
    expected_B = xp.stack(
        (
            xp.zeros_like(radius),
            xp.zeros_like(radius),
            MU0 * alpha[0] * segments["dipole_moment"] * xp.sin(theta) / radius**2,
        )
    )
    endpoint_theta = xp.deg2rad(segments["endpoint_theta"])
    expected_flux = (
        MU0
        * alpha[0]
        * segments["dipole_moment"]
        / segments["psi"]
        * (xp.cos(endpoint_theta[0]) - xp.cos(endpoint_theta[1]))
    )
    # This prescribed state obeys the explicit, physical compatibility
    # condition. Projection does not supply or infer this constraint.
    np.testing.assert_allclose(segments["current_balance_weights"] @ alpha, 0, atol=1e-8)
    errors = []
    for count in (8, 16, 32):
        edges = np.linspace(
            float(segments["inner_radius"]), float(segments["outer_radius"]), count + 1
        )
        radial, horizontal = gap_current_projection_operators(
            lambda r: dipole_segment_current_operator(
                segments, r, transform.grid.theta, transform.grid.phi
            ),
            transform,
            shell_edges=edges,
        )
        field = (
            gap_radial_current_field_operator(solid, grid, radius, edges) @ radial
            + gap_shell_current_field_operator(solid, grid, radius, edges) @ horizontal
        )
        flux = ribbon_flux_operator(ribbon["area_weights"]) @ field
        actual_B, actual_flux = field(alpha), flux(alpha)
        errors.append(float(xp.linalg.norm(actual_B - expected_B) / xp.linalg.norm(expected_B)))
        np.testing.assert_allclose(actual_flux[0], expected_flux, rtol=2e-12, atol=1e-12)
        np.testing.assert_allclose(actual_flux[1], 0, atol=1e-4)
    assert max(errors) < 2e-12


def test_independent_cap_states_receive_only_the_declared_angular_projection():
    """SH fitting imposes neither conjugacy nor current balance."""
    xp = get_array_module()
    segments = segment_geometry()
    basis = SHBasis(max_degree=5, max_order=3)
    transform = SphericalTransform(basis, gauss_legendre_grid(12), area_weighted=True)
    edges = np.linspace(float(segments["inner_radius"]), float(segments["outer_radius"]), 4)

    def current(r):
        return dipole_segment_current_operator(
            segments, r, transform.grid.theta, transform.grid.phi
        )

    radial, horizontal = gap_current_projection_operators(current, transform, shell_edges=edges)
    indices = np.asarray(segments["segment_indices"])
    north = np.zeros(segments["psi"].size)
    north[indices[0, 0]] = [0.02, -0.02]
    south = np.zeros_like(north)
    south[indices[1, 0]] = [0.02, -0.02]
    balance = np.asarray(segments["current_balance_weights"])
    np.testing.assert_allclose(balance @ north, 0, atol=1e-8)
    np.testing.assert_allclose(balance @ south, 0, atol=1e-8)
    columns = xp.asarray(np.stack((north, south), axis=1))
    assert np.linalg.matrix_rank(np.asarray(radial(columns)).reshape(-1, 2)) == 2
    exact_samples = current(edges[0])(columns)
    np.testing.assert_array_equal(exact_samples[:, np.asarray(transform.grid.theta) > 90, 0], 0)
    np.testing.assert_array_equal(exact_samples[:, np.asarray(transform.grid.theta) < 90, 1], 0)

    # Compare with independent weighted full-rank least squares for all
    # input columns, including incompatible net-current states. Nothing
    # secretly projects alpha onto its physical compatibility subspace.
    scalar = np.asarray(transform.scalar_synthesis_array)
    vector = np.asarray(transform.helmholtz_synthesis_array).reshape(2 * transform.grid.size, -1)
    scalar_weight = np.asarray(transform.sqrt_weights).ravel()
    vector_weight = np.asarray(transform.helmholtz_sqrt_weights).ravel()
    eye = xp.eye(segments["psi"].size)
    expected_radial, expected_horizontal = [], []
    for radius in edges:
        samples = np.asarray(current(radius)(eye))[0]
        expected_radial.append(
            np.linalg.lstsq(
                scalar * scalar_weight[:, None], samples * scalar_weight[:, None], rcond=None
            )[0]
        )
    for radius in (edges[:-1] + edges[1:]) / 2:
        samples = np.asarray(current(radius)(eye))[1:].reshape(2 * transform.grid.size, -1)
        coefficients = np.linalg.lstsq(
            vector * vector_weight[:, None], samples * vector_weight[:, None], rcond=None
        )[0]
        expected_horizontal.append(coefficients.reshape(2, basis.coefficient_count, -1)[1])
    np.testing.assert_allclose(radial(eye), expected_radial, rtol=2e-12, atol=2e-19)
    np.testing.assert_allclose(horizontal(eye), expected_horizontal, rtol=2e-12, atol=2e-19)

    unbalanced = np.zeros_like(north)
    unbalanced[indices[0, 0, 0]] = 0.02
    assert abs(balance @ unbalanced) > 1e6
    # It remains the caller's error to use this incompatible state in
    # magnetic reconstruction. Returning a fit is not balancing it.
    np.testing.assert_allclose(
        radial(xp.asarray(unbalanced)),
        np.einsum("esk,k->es", expected_radial, unbalanced),
        rtol=2e-12,
        atol=2e-19,
    )


def test_projection_retains_shaped_input_batches_and_all_resolved_modes():
    """Full-rank projection ignores solver truncation tolerances."""
    xp = get_array_module()
    basis = SHBasis(max_degree=3, max_order=1)
    transform = SphericalTransform(
        basis, gauss_legendre_grid(4), area_weighted=True, tolerance=0.9
    )
    coefficients = np.zeros((3, basis.coefficient_count, 2, 2))
    rng = np.random.default_rng(333)
    coefficients[:] = rng.normal(size=coefficients.shape)
    scalar = transform.scalar_synthesis_operator(xp.asarray(coefficients[0]))
    tangent = transform.helmholtz_synthesis_operator(xp.asarray(coefficients[1:]))
    sampled = xp.concatenate((scalar[None], tangent), axis=0)
    current = as_linear_map(sampled, input_shape=(2, 2), output_shape=(3, transform.grid.size))
    radial, horizontal = gap_current_projection_operators(
        lambda radius: current, transform, shell_edges=[1, 2, 3]
    )
    assert radial.input_shape == horizontal.input_shape == (2, 2)
    np.testing.assert_allclose(
        radial.to_array(),
        np.broadcast_to(coefficients[0], (3, *coefficients[0].shape)),
        rtol=3e-14,
        atol=3e-14,
    )
    np.testing.assert_allclose(
        horizontal.to_array(),
        np.broadcast_to(coefficients[2], (2, *coefficients[2].shape)),
        rtol=3e-14,
        atol=3e-14,
    )
    for operator in (radial, horizontal):
        x = xp.asarray(
            rng.normal(size=(*operator.input_shape, 2, 3))
            + 1j * rng.normal(size=(*operator.input_shape, 2, 3))
        )
        y = xp.asarray(
            rng.normal(size=(*operator.output_shape, 2, 3))
            + 1j * rng.normal(size=(*operator.output_shape, 2, 3))
        )
        expected = operator(x)
        np.testing.assert_allclose(
            xp.vdot(y, expected), xp.vdot(operator.adjoint()(y), x), rtol=3e-14, atol=3e-14
        )
        if get_backend() == "jax":
            import jax

            np.testing.assert_allclose(jax.jit(operator)(x), expected, rtol=3e-14, atol=3e-14)
        np.testing.assert_allclose(
            operator(x).reshape(operator.shape[0], -1),
            operator.to_matrix() @ x.reshape(operator.shape[1], -1),
            rtol=3e-14,
            atol=3e-14,
        )


@pytest.mark.parametrize("edges", [[1], [0, 1], [2, 1], [1, np.nan]])
def test_projection_rejects_invalid_shell_geometry(edges):
    """Shell geometry is an explicit input boundary."""
    basis = SHBasis(max_degree=1, max_order=0)
    transform = SphericalTransform(basis, gauss_legendre_grid(2), area_weighted=True)
    with pytest.raises(ValueError, match="shell_edges"):
        gap_current_projection_operators(None, transform, shell_edges=edges)


def test_projection_rejects_regularization_rank_loss_and_component_mismatch():
    """Do not hide smoothing, missing vector modes, or wrong axes."""
    xp = get_array_module()
    basis = SHBasis(max_degree=1, max_order=0)
    grid = gauss_legendre_grid(2)
    transform = SphericalTransform(basis, grid, area_weighted=True, reg_lambda=1e-3)
    with pytest.raises(ValueError, match="unregularized"):
        gap_current_projection_operators(None, transform, shell_edges=[1, 2])
    # One polar sample resolves scalar Y10 but neither tangent gradient.
    transform = SphericalTransform(basis, SphericalGrid(theta=[0], phi=[0]))
    with pytest.raises(ValueError, match="at least as many rows|full column rank"):
        gap_current_projection_operators(None, transform, shell_edges=[1, 2])
    transform = SphericalTransform(basis, grid, area_weighted=True)
    wrong = as_linear_map(
        xp.ones((grid.size, 3, 2)), input_shape=(2,), output_shape=(grid.size, 3)
    )
    with pytest.raises(ValueError, match="spherical"):
        gap_current_projection_operators(lambda radius: wrong, transform, shell_edges=[1, 2])
