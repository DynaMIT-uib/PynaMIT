"""Normal subspaces retain the full magnetic induction pairing."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, pointwise_component_map
from scipy.linalg import block_diag
from scipy.special import roots_jacobi

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.dipole_normal import dipole_normal_embedding
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


@pytest.mark.parametrize("outer_normal", ["prescribed", "dynamic"])
def test_normal_subspaces_are_congruences_of_the_complete_magnetic_problem(outer_normal):
    """Rectangular, distinct boundary embeddings preserve every block.

    No mode-dependent equilibrium relation is supplied. The reduced
    rate solves P.T*(H+C)*P*xdot=P.T*work, not P.T*full_rate. Include
    current, junction, outer, and prescribed outer-rate cross terms.
    """
    xp = get_array_module()
    basis = SHBasis(5, 1)
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    count = basis.coefficient_count
    rng = np.random.default_rng(67)
    inner = np.linalg.qr(rng.normal(size=(count, count - 2)))[0]
    outer = np.linalg.qr(rng.normal(size=(count, count - 3)))[0]
    grid = dipole_boundary_grid(currents, 24, 3)  # Cross the trace-assembly batch boundary.
    options = dict(
        current_quadrature_order=12,
        radial_quadrature_order=4,
        include_junction_current=True,
        outer_normal=outer_normal,
    )
    full = DipoleGap(currents, basis, grid, [1, 1.4, 2], **options)
    reduced = DipoleGap(
        currents,
        basis,
        grid,
        [1, 1.4, 2],
        **options,
        inner_normal_embedding=xp.asarray(inner),
        outer_normal_embedding=xp.asarray(outer) if outer_normal == "dynamic" else None,
    )
    blocks = [inner, np.eye(currents.coefficient_count + full.junction_orders.size)]
    if outer_normal == "dynamic":
        blocks.append(outer)
    P = xp.asarray(block_diag(*blocks))
    for name in ("energy_metric", "volume_induction"):
        expected = P.T @ getattr(full, name).to_matrix() @ P
        np.testing.assert_allclose(
            getattr(reduced, name).to_matrix(), expected, rtol=1e-12, atol=1e-7
        )
    for name in ("inner_Br_operator", "sheet_current", "outer_magnetic_load"):
        np.testing.assert_allclose(
            getattr(reduced, name).to_matrix(),
            getattr(full, name).to_matrix() @ P,
            rtol=2e-13,
            atol=1e-8,
        )
    inner_field = reduced.field_operator(grid, 1).to_array()
    below = (basis.surface_gradient_array(grid) / basis.n) @ reduced.inner_Br_operator.to_matrix()
    jump = inner_field[1:] - below
    expected_current = xp.stack((-jump[1], jump[0])) / MU0
    np.testing.assert_allclose(
        reduced.sheet_current.to_array(), expected_current, rtol=4e-13, atol=1e-8
    )
    np.testing.assert_allclose(
        reduced.outer_field.to_array(),
        reduced.field_operator(grid, 2).to_array(),
        rtol=4e-13,
        atol=1e-14,
    )
    points = SphericalGrid(theta=[23, 64, 104, 147], phi=[19, 107, 203, 312])
    radii = xp.asarray([1, 1.2, 1.6, 2])
    np.testing.assert_allclose(
        reduced.field_operator(points, radii).to_matrix(),
        full.field_operator(points, radii).to_matrix() @ P,
        rtol=3e-13,
        atol=1e-14,
    )
    full_mass = (full.energy_metric + full.volume_induction).to_matrix()
    reduced_mass = (reduced.energy_metric + reduced.volume_induction).to_matrix()
    if outer_normal == "prescribed":
        np.testing.assert_allclose(
            reduced_mass @ reduced.outer_normal_rate_operator.to_matrix(),
            P.T @ full_mass @ full.outer_normal_rate_operator.to_matrix(),
            rtol=5e-12,
            atol=2e-7,
        )
        return
    theta = xp.deg2rad(xp.asarray(grid.theta))
    B0 = -xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta))) / 8
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    Z = alfven_impedance_operator(B0, xp.sum(B0**2, axis=0) / MU0, normal)
    resistance = pointwise_component_map(xp.broadcast_to(xp.eye(2)[:, :, None], (2, 2, grid.size)))
    original = full.impedance_evolution_operators(resistance, Z)
    actual = reduced.impedance_evolution_operators(resistance, Z)
    for name in ("state", "electric", "boundary_electric"):
        expected = P.T @ full_mass @ original[name].to_matrix()
        if name == "state":
            expected = expected @ P
        np.testing.assert_allclose(
            reduced_mass @ actual[name].to_matrix(), expected, rtol=2e-11, atol=1
        )
    # The selected normal amplitudes actually have independent rates.
    assert np.linalg.norm(actual["electric"].to_matrix()[: inner.shape[1]]) > 0


def test_footprint_embedding_preserves_low_modes_flux_and_quadrature_convergence():
    """Every extra amplitude has a normalized, mean-free tail."""
    basis = SHBasis(32, 1)
    maps = [
        dipole_normal_embedding(
            basis, 8, inner_radius=1, outer_radius=2, quadrature_order=q
        ).to_matrix()
        for q in (72, 144)
    ]
    low = basis.n <= 8
    count = np.count_nonzero(low)
    expected = np.eye(basis.coefficient_count)[:, low]
    for matrix in maps:
        np.testing.assert_array_equal(matrix[:, :count], expected)
        np.testing.assert_array_equal(matrix[low, count:], 0)
        n = basis.n
        norm = 4 * np.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
        np.testing.assert_allclose(
            np.sum(norm[:, None] * matrix[:, count:] ** 2, axis=0), 1, rtol=5e-13
        )
        assert np.linalg.matrix_rank(np.asarray(matrix)) == matrix.shape[1]
    # Log moments need quadrature convergence, unlike polynomial SH.
    np.testing.assert_allclose(maps[0], maps[1], rtol=2e-5, atol=2e-5)
    assert basis.omits_constant_mode()  # Every independent tail is mean-free.


def test_square_root_tail_matches_independent_weighted_gaussian_moments():
    """Jacobi quadrature integrates the half-power weight exactly."""
    basis, degree, center = SHBasis(24, 0), 6, 0.5
    matrix = np.asarray(
        dipole_normal_embedding(
            basis, degree, inner_radius=1, outer_radius=1 / (1 - center**2), quadrature_order=64
        ).to_matrix()
    )
    nodes, weights = roots_jacobi(13, 0.5, 0)
    half = (center + 1) / 2
    mu = (center - 1) / 2 + half * nodes
    # P_n are ordinary Legendre polynomials for m=0 in this convention.
    values = np.polynomial.legendre.legvander(mu, 24)[:, 1:]
    coefficients = half**1.5 * (values.T @ weights) * (2 * basis.n + 1) / 2
    coefficients[basis.n <= degree] = 0
    coefficients /= np.sqrt(np.sum(4 * np.pi / (2 * basis.n + 1) * coefficients**2))
    np.testing.assert_allclose(matrix[:, degree], coefficients, rtol=2e-11, atol=2e-12)
    np.testing.assert_allclose(
        matrix[:, degree + 3], (-1.0) ** basis.n * coefficients, rtol=2e-11, atol=2e-12
    )


def test_logarithmic_tails_match_exact_legendre_moments():
    """Integration by parts gives log moments in terms of Legendre Q.

    For n>0, integral(P_n(mu)*log|mu-c|) is
    2*(Q_{n+1}(c)-Q_{n-1}(c))/(2*n+1). The ordinary three-term
    recurrence then supplies the moments without singular quadrature.
    Multiplication by mu-c gives the x*log|x| profile.
    """
    basis, degree, center = SHBasis(24, 0), 6, 0.5
    matrix = np.asarray(
        dipole_normal_embedding(
            basis, degree, inner_radius=1, outer_radius=4 / 3, quadrature_order=128
        ).to_matrix()
    )
    Q = [np.arctanh(center), center * np.arctanh(center) - 1]
    for n in range(1, 26):
        Q.append(((2 * n + 1) * center * Q[n] - n * Q[n - 1]) / (n + 1))
    moments = np.r_[
        (1 + center) * np.log1p(center) + (1 - center) * np.log1p(-center) - 2,
        [2 * (Q[n + 1] - Q[n - 1]) / (2 * n + 1) for n in range(1, 26)],
    ]
    n = basis.n
    profiles = np.stack(
        (
            moments[n],
            ((n + 1) * moments[n + 1] + n * moments[n - 1]) / (2 * n + 1) - center * moments[n],
        ),
        axis=-1,
    )
    coefficients = profiles * (2 * n[:, None] + 1) / 2
    coefficients[n <= degree] = 0
    coefficients /= np.sqrt(np.sum(4 * np.pi / (2 * n[:, None] + 1) * coefficients**2, axis=0))
    np.testing.assert_allclose(
        matrix[:, degree + 1 : degree + 3], coefficients, rtol=5e-8, atol=2e-8
    )
    # Reflection preserves log and reverses the signed x*log profile.
    np.testing.assert_allclose(
        matrix[:, degree + 4 : degree + 6],
        (-1.0) ** n[:, None] * coefficients * np.array([1, -1]),
        rtol=5e-8,
        atol=2e-8,
    )
