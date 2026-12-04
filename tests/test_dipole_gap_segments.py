"""Connected dipole patches and explicit current continuity."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.math import get_array_module, get_backend
from scipy.special import eval_jacobi

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    dipole_segment_current_operator,
)


@pytest.mark.parametrize("radius_ratio", [0.2, 0.5, 0.9])
@pytest.mark.parametrize("panels", [1, 3, 8])
@pytest.mark.parametrize("coordinate,order", [("cosine", 4), ("angle", 24)])
def test_current_basis_boundary_quadrature_resolves_integrable_cap_cusps(
    radius_ratio, panels, coordinate, order
):
    """Integrate cusp powers analytically, without shifting a footprint.

    On both caps, integral (abs(mu)-c)^p dOmega equals
    4*pi*(1-c)^(p+1)/(p+1), c=sqrt(1-a/R). This includes an
    unbounded but integrable current profile and finite magnetic cusps.
    In the cosine-root coordinate these integrands are polynomials;
    the angular coordinate integrates smooth nonpolynomial functions.
    """
    currents = DipoleCurrentBasis(
        2, 1, inner_radius=radius_ratio * 13e6, outer_radius=13e6, dipole_moment=8e15
    )
    grid = dipole_boundary_grid(currents, order, 7, panels=panels, cap_coordinate=coordinate)
    c = np.sqrt(1 - radius_ratio)
    mu = np.cos(np.deg2rad(grid.theta))
    cap = np.abs(mu) > c
    assert np.all(grid.area_weights > 0)
    np.testing.assert_allclose(np.sum(grid.area_weights), 4 * np.pi, rtol=2e-15)
    np.testing.assert_allclose(np.dot(grid.area_weights, mu**2), 4 * np.pi / 3, rtol=2e-15)
    for power in (-0.5, 0.5, 1.5):
        integral = np.dot(grid.area_weights[cap], (np.abs(mu[cap]) - c) ** power)
        expected = 4 * np.pi * (1 - c) ** (power + 1) / (power + 1)
        np.testing.assert_allclose(
            integral, expected, rtol=3e-13 if coordinate == "cosine" else 3e-11
        )


@pytest.mark.parametrize("panels", [1, 3])
@pytest.mark.parametrize("coordinate", ["cosine", "angle"])
@pytest.mark.parametrize("closed_coordinate", ["cosine", "sine"])
def test_boundary_quadrature_recovers_manufactured_surface_curl(
    panels, coordinate, closed_coordinate
):
    """Curl(rotgrad Y_lm)=-l(l+1)Y_lm, including both real phases."""
    currents = DipoleCurrentBasis(2, 2, inner_radius=6.5e6, outer_radius=13e6, dipole_moment=8e15)
    grid = dipole_boundary_grid(
        currents,
        32,
        9,
        panels=panels,
        cap_coordinate=coordinate,
        closed_coordinate=closed_coordinate,
    )
    basis = SHBasis(24, 2)
    gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))
    coefficients = np.zeros(basis.coefficient_count)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    coefficients[(basis.n == 3) & (signed == 1)] = 1
    coefficients[(basis.n == 7) & (signed == -2)] = -0.3
    du = gradient @ coefficients
    E = np.stack((-du[1], du[0]))
    norms = 4 * np.pi / (2 * basis.n + 1)
    curl = (
        -np.einsum(
            "pn,p->n",
            gradient[0] * E[1, :, None] - gradient[1] * E[0, :, None],
            np.asarray(grid.area_weights),
        )
        / norms
    )
    np.testing.assert_allclose(curl, -basis.n * (basis.n + 1) * coefficients, atol=2e-12)


@pytest.mark.parametrize("degree", [128, 512])
def test_angular_cap_quadrature_resolves_high_frequency_curl(degree):
    """Resolve harmonic products near poles, not just smooth moments.

    E_phi = d_theta P_l(cos(theta))/l has curl = -(l+1) P_l.
    A mode above the test band must not alias into lower harmonics.
    SciPy's Jacobi identity supplies E independently of the gradient.
    """
    currents = DipoleCurrentBasis(2, 0, inner_radius=6.5e6, outer_radius=9.6e6, dipole_moment=8e15)
    grid = dipole_boundary_grid(currents, 48, 1, panels=16, cap_coordinate="angle")
    theta = np.deg2rad(grid.theta)
    Ephi = (
        -(degree + 1) / (2 * degree) * np.sin(theta) * eval_jacobi(degree - 1, 1, 1, np.cos(theta))
    )
    basis = SHBasis(128, 0)
    gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))[0]
    curl = -gradient.T @ (Ephi * np.asarray(grid.area_weights)) * (2 * basis.n + 1) / (4 * np.pi)
    expected = np.where(basis.n == degree, -degree - 1, 0)
    np.testing.assert_allclose(curl, expected, rtol=2e-12, atol=5e-11)


@pytest.mark.parametrize("panels", [1, 3])
def test_patch_boundary_quadrature_retains_polynomial_moments(segments, panels):
    """Composite panels preserve patch areas and polynomial moments."""
    grid = dipole_boundary_grid(segments, 4, 7, panels=panels)
    mu = np.cos(np.deg2rad(grid.theta))
    for power in range(8):
        expected = 0 if power % 2 else 4 * np.pi / (power + 1)
        np.testing.assert_allclose(np.dot(grid.area_weights, mu**power), expected, atol=8e-15)


@pytest.mark.parametrize("keyword", ["order", "longitude_count", "panels"])
def test_boundary_quadrature_requires_positive_counts(segments, keyword):
    """Reject invalid counts at the grid-construction boundary."""
    arguments = dict(order=4, longitude_count=3, panels=2)
    arguments[keyword] = 0
    with pytest.raises(ValueError, match="positive integers"):
        dipole_boundary_grid(segments, **arguments)


def test_boundary_quadrature_rejects_unsupported_coordinates(segments):
    """A patch grid has no continuous-current cap coordinate."""
    with pytest.raises(ValueError, match="cap_coordinate must be"):
        dipole_boundary_grid(segments, 4, 1, cap_coordinate="radial")
    with pytest.raises(ValueError, match="requires a DipoleCurrentBasis"):
        dipole_boundary_grid(segments, 4, 1, cap_coordinate="angle")


@pytest.fixture
def segments():
    """Use unequal flux and longitude patches with both cap branches."""
    return dipole_gap_segments(
        [0, 0.15, 0.5, 0.7, 1],
        [-30, 10, 130, 330],
        inner_radius=6.5e6,
        outer_radius=13e6,
        dipole_moment=-8e15,
    )


def test_closed_segments_share_one_state_and_caps_remain_independent(segments):
    """A closed tube owns one state; its separate caps need two."""
    indices = np.asarray(segments["segment_indices"])
    assert indices.shape == (2, 4, 3)
    np.testing.assert_array_equal(indices[0, 2:], indices[1, 2:])
    assert not np.any(indices[0, :2] == indices[1, :2])
    np.testing.assert_array_equal(np.unique(indices), np.arange(18))
    np.testing.assert_array_equal(segments["hemisphere"], np.repeat([0, 1, -1], 6))


@pytest.mark.parametrize("polarity", [-1, 1])
def test_patch_areas_and_signed_fluxes_cover_each_boundary_once(polarity):
    """Check global surface areas and analytic dipole flux integrals."""
    RI, RM, moment = 6.5e6, 19.5e6, polarity * 8e15
    geometry = dipole_gap_segments(
        [0, 0.1, RI / RM, 0.9, 1],
        [20, 70, 190, 380],
        inner_radius=RI,
        outer_radius=RM,
        dipole_moment=moment,
    )
    closed = np.asarray(geometry["hemisphere"]) == 0
    area = np.asarray(geometry["endpoint_area"])
    flux = np.asarray(geometry["endpoint_magnetic_flux"])
    balance = np.asarray(geometry["current_balance_weights"])
    np.testing.assert_allclose(area[0].sum() + area[1, closed].sum(), 4 * np.pi * RI**2)
    np.testing.assert_allclose(area[1, ~closed].sum(), 4 * np.pi * RM**2)
    np.testing.assert_array_equal(balance[closed], 0)
    np.testing.assert_array_equal(flux[0, closed], -flux[1, closed])
    np.testing.assert_array_equal(flux[0, ~closed], flux[1, ~closed])
    # Integrate the analytic 2 M cos(theta)/R³ over a hemisphere.
    north, south = (
        np.asarray(geometry["hemisphere"]) == 1,
        np.asarray(geometry["hemisphere"]) == -1,
    )
    np.testing.assert_allclose(balance[north].sum(), 2 * np.pi * moment / RM)
    np.testing.assert_allclose(balance[south].sum(), -2 * np.pi * moment / RM)
    # Driving one cap alone is retained, not silently balanced.
    alpha = north.astype(float)
    np.testing.assert_allclose(balance @ alpha, 2 * np.pi * moment / RM)
    np.testing.assert_allclose(balance @ np.ones(balance.size), 0, atol=1e-6)


def test_centerlines_fit_existing_ribbon_quadrature_without_apex_shift(segments):
    """Centerline ribbons include apices without shifting them."""
    geometry = dipole_ribbon_quadrature(
        segments["psi"],
        segments["phi"],
        *segments["endpoint_theta"],
        dipole_moment=segments["dipole_moment"],
        quadrature_order=25,
    )
    np.testing.assert_allclose(geometry["endpoint_r"], segments["endpoint_r"], rtol=2e-15)
    closed = np.asarray(segments["hemisphere"]) == 0
    np.testing.assert_allclose(np.asarray(geometry["theta"])[closed, 12], 90, atol=2e-14)
    assert np.all(np.asarray(geometry["r"]) >= float(segments["inner_radius"]))
    assert np.all(np.asarray(geometry["r"]) <= float(segments["outer_radius"]))


def test_alpha_is_constant_along_each_connected_segment(segments):
    """Exact current follows B0 and never crosses a patch boundary."""
    xp = get_array_module()
    theta_start, theta_end = segments["endpoint_theta"]
    theta = theta_start[:, None] + (theta_end - theta_start)[:, None] * xp.asarray([0.1, 0.5, 0.9])
    phi = xp.broadcast_to(segments["phi"][:, None], theta.shape)
    r = segments["dipole_moment"] / segments["psi"][:, None] * xp.sin(xp.deg2rad(theta)) ** 2
    operator = dipole_segment_current_operator(segments, r, theta, phi)
    alpha = xp.arange(1, segments["psi"].size + 1) / 30
    current = operator(alpha).reshape(3, *theta.shape)
    radians = xp.deg2rad(theta)
    B = (
        segments["dipole_moment"]
        / r**3
        * xp.stack((2 * xp.cos(radians), xp.sin(radians), xp.zeros_like(r)))
    )
    np.testing.assert_allclose(current, alpha[None, :, None] * B, rtol=2e-15)
    # Across patch interfaces, normal current is zero: B·grad(lambda)=0,
    # Also B_phi=0, so patch jumps introduce no volume-current sources.
    grad_lambda = xp.stack(
        (
            -segments["inner_radius"] * xp.sin(radians) ** 2 / r**2,
            2 * segments["inner_radius"] * xp.sin(radians) * xp.cos(radians) / r**2,
            xp.zeros_like(r),
        )
    )
    np.testing.assert_allclose(xp.sum(current * grad_lambda, axis=0), 0, atol=5e-28)
    np.testing.assert_array_equal(current[2], 0)


def test_conjugate_samples_share_only_the_closed_region(segments):
    """Independent caps are not tied by global SH constraints."""
    xp = get_array_module()
    RI = segments["inner_radius"]
    theta_north = xp.rad2deg(xp.arcsin(xp.sqrt(xp.asarray([0.05, 0.3, 0.6, 0.9]))))
    theta = xp.stack((theta_north, 180 - theta_north))
    field = dipole_segment_current_operator(segments, RI, theta, 60)
    alpha = xp.arange(1, segments["psi"].size + 1, dtype=float)
    jtheta = field(alpha).reshape(3, 2, 4)[1]
    Btheta = segments["dipole_moment"] / RI**3 * xp.sin(xp.deg2rad(theta))
    evaluated_alpha = np.asarray(jtheta / Btheta)
    np.testing.assert_array_equal(evaluated_alpha[0, 2:], evaluated_alpha[1, 2:])
    assert np.all(evaluated_alpha[0, :2] != evaluated_alpha[1, :2])


def test_periodic_longitude_and_shared_vertex_trace_are_explicit(segments):
    """The axis uses a finite patch trace and the seam is periodic."""
    xp = get_array_module()
    alpha = xp.arange(1, segments["psi"].size + 1, dtype=float)
    operator = dipole_segment_current_operator(
        segments, segments["inner_radius"], [0, 0, 0, 90], [-30, 330, 690, -30]
    )
    current = operator(alpha)
    np.testing.assert_array_equal(current[:, 0], current[:, 1])
    np.testing.assert_array_equal(current[:, 0], current[:, 2])
    assert np.all(np.isfinite(current))


def test_current_map_preserves_batch_adjoint_materialization_and_jit(segments):
    """The adjoint accumulates repeated gathers without a dense map."""
    xp = get_array_module()
    operator = dipole_segment_current_operator(
        segments, segments["inner_radius"], [[20, 70], [110, 160]], [[0, 60], [180, 300]]
    )
    rng = np.random.default_rng(413)
    alpha = xp.asarray(
        rng.normal(size=(*operator.input_shape, 2, 3))
        + 1j * rng.normal(size=(*operator.input_shape, 2, 3))
    )
    values = xp.asarray(
        rng.normal(size=(*operator.output_shape, 2, 3))
        + 1j * rng.normal(size=(*operator.output_shape, 2, 3))
    )
    result = operator(alpha)
    assert operator.materialized_matrix is None
    np.testing.assert_allclose(
        xp.vdot(result, values), xp.vdot(alpha, operator.adjoint()(values)), rtol=3e-14
    )
    if get_backend() == "jax":
        import jax

        np.testing.assert_allclose(jax.jit(operator)(alpha), result, rtol=3e-14)
    matrix = operator.to_matrix()
    np.testing.assert_allclose(
        result.reshape(operator.shape[0], -1),
        matrix @ alpha.reshape(operator.shape[1], -1),
        rtol=3e-14,
    )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"flux_edges": [0, 0.4, 1]}, "explicitly include"),
        ({"flux_edges": [0, 0.5, 0.4, 1]}, "increasing"),
        ({"flux_edges": [0.1, 0.5, 1]}, "span exactly 0 to 1"),
        ({"longitude_edges": [0, 120, 300]}, "360"),
        ({"dipole_moment": 0}, "nonzero"),
        ({"inner_radius": 2, "outer_radius": 1}, "exceed"),
    ],
)
def test_invalid_segment_geometry_is_not_repaired(overrides, message):
    """Do not split mislabeled patches or repair missing boundaries."""
    parameters = dict(
        flux_edges=[0, 0.5, 1],
        longitude_edges=[0, 180, 360],
        inner_radius=1,
        outer_radius=2,
        dipole_moment=3,
    )
    parameters.update(overrides)
    with pytest.raises(ValueError, match=message):
        dipole_gap_segments(**parameters)


@pytest.mark.parametrize(
    "r, theta, phi, message",
    [
        (6e6, 30, 20, "radii"),
        (14e6, 30, 20, "radii"),
        (7e6, -1, 20, "theta"),
        (7e6, 181, 20, "theta"),
        (7e6, 30, np.nan, "finite"),
    ],
)
def test_current_evaluation_rejects_points_outside_gap(segments, r, theta, phi, message):
    """Reject invalid evaluation coordinates at the API boundary."""
    with pytest.raises(ValueError, match=message):
        dipole_segment_current_operator(segments, r, theta, phi)
