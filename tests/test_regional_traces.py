"""Independent identities for topology-aligned magnetic potentials."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.special import eval_jacobi, eval_legendre, gammaln, roots_legendre
from scripts.tools import check_regional_traces as traces
from scripts.tools.check_gap_impedance import boundary_faraday_fluxes
from scripts.tools.check_gap_reconstruction import (
    boundary_poloidal_coefficients,
    continuous_current_energy,
    dipole_current_log_coefficients,
    longitude_components,
    potential_trace_operators,
)
from scripts.tools.check_grazing_current import grazing_current_field_operator
from scripts.tools.check_regional_traces import (
    _logarithmic_product_weights,
    _surface_curl_energy,
    _toroidal_legendre,
    closed_endpoint_embedding,
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    regional_closed_embedding,
    regional_newton_trace,
    regional_potential_traces,
    regional_sheet_energy,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def test_polar_weighted_caps_are_an_invertible_change_of_coordinates():
    """Same functions, continuation, jump, energy and Newton trace."""
    xp = get_array_module()
    D, C, M = 4, 5, 3
    basis = SHBasis(18, M)
    options = dict(
        inner_radius=1.0, outer_radius=1.7, cap_degree=C, energy_degree=32, quadrature_order=64
    )
    old = regional_potential_traces(basis, D, **options)
    new = regional_potential_traces(basis, D, cap_coordinates="polar-weighted", **options)
    # Independent polynomial interpolation gives the exact finite
    # connection: no pseudoinverse, filtering or omitted columns.
    nodes, _ = roots_legendre(C + 1)
    k = np.arange(C + 1)
    polynomial = np.ones((C + 1, C + 1))
    polynomial[:, 1:] = (
        (k[None, 1:] + 2)
        / k[None, 1:]
        * (nodes[:, None] - 1)
        / 2
        * eval_jacobi(k[None, 1:] - 1, 1, 2, nodes[:, None])
    )
    original = 2 * np.sqrt(2 * k + 2) / (k + 2) * polynomial
    T = np.eye(old[0].shape[1])
    first = 0
    for phase in np.r_[np.arange(M + 1), -np.arange(1, M + 1)]:
        m = abs(phase)
        g = 1 if not m else 2
        width = g + D + 1 + 2 * (C + 1)
        if m:
            norm = np.exp(
                (
                    np.log(2 * k + m + 6)
                    + gammaln(k + 1)
                    + gammaln(k + m + 6)
                    - gammaln(k + m + 1)
                    - gammaln(k + 6)
                )
                / 2
            )
            weighted = norm * eval_jacobi(k[None], m, 5, nodes[:, None])
            connection = np.linalg.solve(original, weighted)
            for side in (0, 1):
                indices = first + g + D + 1 + side * (C + 1) + k
                T[np.ix_(indices, indices)] = connection
        first += width
    T = xp.asarray(T)
    points = SphericalGrid(
        theta=[12, 31, 58, 79, 96, 123, 146, 167], phi=[19, 49, 82, 132, 171, 201, 251, 310]
    )
    np.testing.assert_allclose(new[0], old[0] @ T, atol=2e-13)
    np.testing.assert_allclose(new[1](points), old[1](points) @ T, atol=8e-12)
    np.testing.assert_allclose(new[2], T.T @ old[2] @ T, atol=2e-6, rtol=5e-11)
    np.testing.assert_allclose(new[3], old[3] @ T, atol=1e-11)
    energy = dict(inner_radius=1.0, outer_radius=1.7, cap_degree=C, quadrature_order=64)
    H = regional_sheet_energy(old[1], D, M, **energy)
    Hnew = regional_sheet_energy(new[1], D, M, **energy)
    np.testing.assert_allclose(Hnew, T.T @ H @ T, atol=5e-4, rtol=3e-10)
    x = xp.asarray(np.random.default_rng(435).normal(size=(T.shape[1], 2)))
    for quantity in ("normal", "vector_potential"):
        opts = dict(
            inner_radius=1.0,
            outer_radius=1.7,
            cap_degree=C,
            quantity=quantity,
            relative_tolerance=1e-8,
        )
        expected, _ = regional_newton_trace(T @ x, points, D, M, **opts)
        actual, _ = regional_newton_trace(
            x, points, D, M, cap_coordinates="polar-weighted", **opts
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-7)


def test_polar_cap_metric_stays_resolved_at_high_degree():
    """High-m cap refinement needs no diagonal shift or lost modes."""
    D, C, M = 4, 64, 6
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(6, M),
        D,
        cap_degree=C,
        cap_coordinates="polar-weighted",
        inner_radius=6500000,
        outer_radius=9567149.797516344,
        energy_degree=6,
        quadrature_order=96,
    )
    H = np.asarray(
        regional_sheet_energy(
            gradient,
            D,
            M,
            cap_degree=C,
            inner_radius=6500000,
            outer_radius=9567149.797516344,
            quadrature_order=192,
        )
    )
    first = 0
    for m in range(M + 1):
        width = (1 if not m else 2) + D + 1 + 2 * (C + 1)
        block = H[first : first + width, first : first + width]
        scale = np.sqrt(np.diag(block))
        normalized = block / scale[:, None] / scale[None, :]
        np.linalg.cholesky(normalized)
        assert np.linalg.eigvalsh(normalized)[0] > 1e-5
        first += width


@pytest.mark.parametrize("pairs", [2, 5])
def test_closed_endpoint_embedding_retains_low_modes_and_projected_profiles(pairs):
    """Independently integrate derivatives to check the trial space."""
    xp = get_array_module()
    degree, retained = 24, 3
    E, R = closed_endpoint_embedding(degree, retained, profile_pairs=pairs)
    np.testing.assert_allclose(E.T @ E, np.eye(E.shape[1]), atol=6e-16)
    np.testing.assert_array_equal(E[:, : retained + 1], np.eye(degree + 1)[:, : retained + 1])
    assert R.shape == (2 * pairs, 2 * pairs)
    assert np.linalg.matrix_rank(R) == 2 * pairs
    profiles = ((1.0, True), (1.5, False), (2.0, True), (2.5, False), (3.0, True))
    for p, logarithmic in profiles[:pairs]:

        def derivative(x, p=p, logarithmic=logarithmic):
            d = 1 - x
            return -(d ** (p - 1)) * (p * np.log(d) + 1 if logarithmic else p)

        # The subtracted line's constant derivative has zero moment
        # against P_n for n>=1. No endpoint offset or sampled infinity.
        coefficients = np.array(
            [
                -np.sqrt(2 * n + 1)
                / 2
                * quad(lambda x, n=n: derivative(x) * eval_legendre(n, x), -1, 1, epsabs=1e-11)[0]
                for n in range(1, degree + 2)
            ]
        )
        for reflection in (np.ones(degree + 1), (-1.0) ** np.arange(degree + 1)):
            values = xp.asarray(coefficients * reflection)
            np.testing.assert_allclose(E @ (E.T @ values), values, atol=4e-10, rtol=2e-8)


def test_closed_endpoint_trial_is_nested_without_trajectory_fitting():
    """More profiles or low polynomials add to the same parent space."""
    xp = get_array_module()
    E2, _ = closed_endpoint_embedding(96, 12, profile_pairs=2)
    E5, _ = closed_endpoint_embedding(96, 12, profile_pairs=5)
    refined, _ = closed_endpoint_embedding(96, 24, profile_pairs=5)
    np.testing.assert_allclose(E5 @ (E5.T @ E2), E2, atol=8e-15)
    np.testing.assert_allclose(refined @ (refined.T @ E5), E5, atol=2e-12)
    # Congruence is the same quadratic form, not a new metric or
    # damping. Check a nonsymmetric Hall-like form too.
    rng = np.random.default_rng(9021)
    H = xp.diag(xp.arange(1, 98, dtype=float))
    W = xp.asarray(rng.normal(size=(97, 97)))
    y = xp.asarray(rng.normal(size=(E5.shape[1], 3)))
    for form in (H, W):
        np.testing.assert_allclose(
            y.T @ (E5.T @ form @ E5) @ y, (E5 @ y).T @ form @ (E5 @ y), rtol=3e-13, atol=3e-11
        )
    with pytest.raises(ValueError, match="Resolve"):
        closed_endpoint_embedding(16, 12, profile_pairs=5)


def test_compact_regional_assembly_is_the_same_physical_congruence():
    """Contracting before quadrature preserves physical forms."""
    xp = get_array_module()
    E, _ = closed_endpoint_embedding(18, 3, profile_pairs=5)
    injection = regional_closed_embedding(E, 2, 2)
    T = xp.asarray(injection.toarray())
    options = dict(
        inner_radius=1, outer_radius=1.7, cap_degree=2, energy_degree=32, quadrature_order=64
    )
    full = regional_potential_traces(SHBasis(12, 2), 18, **options)
    compact = regional_potential_traces(SHBasis(12, 2), 18, closed_embedding=E, **options)
    points = SphericalGrid(theta=[20, 57, 80, 101, 125, 158], phi=[37, 57, 92, 156, 240, 291])
    np.testing.assert_allclose(compact[0], full[0] @ T, atol=3e-16)
    np.testing.assert_allclose(compact[1](points), full[1](points) @ T, atol=1e-14)
    np.testing.assert_allclose(compact[2], T.T @ full[2] @ T, rtol=3e-12, atol=1e-10)
    np.testing.assert_allclose(compact[3], full[3] @ T, atol=1e-14)
    energy_options = dict(inner_radius=1, outer_radius=1.7, cap_degree=2, quadrature_order=48)
    H = regional_sheet_energy(full[1], 18, 2, **energy_options)
    Hc = regional_sheet_energy(compact[1], 18, 2, closed_count=E.shape[1], **energy_options)
    np.testing.assert_allclose(Hc, T.T @ H @ T, rtol=4e-11, atol=3e-8)
    # Hall work is nonsymmetric: test the full form, not its energy
    # or only the diagonal. The same K and load apply to both spaces.
    rotation = xp.asarray([[0, -1], [1, 0]])
    K = full[1](points)
    Kc = compact[1](points)
    W = xp.einsum("cpi,cd,dpj->ij", K, rotation, K)
    Wc = xp.einsum("cpi,cd,dpj->ij", Kc, rotation, Kc)
    np.testing.assert_allclose(Wc, T.T @ W @ T, atol=2e-13)


@pytest.mark.parametrize("quantity", ["normal", "vector_potential"])
def test_compact_newton_trace_keeps_the_expanded_polynomial_sources(quantity):
    """Independent Newton evaluation retains every projected source."""
    E, _ = closed_endpoint_embedding(16, 3, profile_pairs=5)
    T = regional_closed_embedding(E, 2, 1)
    y = np.random.default_rng(572).normal(size=(T.shape[1], 2))
    points = SphericalGrid(theta=[27, 83, 151], phi=[37, 154, 271])
    options = dict(
        inner_radius=1, outer_radius=1.7, cap_degree=2, quantity=quantity, relative_tolerance=1e-8
    )
    expected = regional_newton_trace(T @ y, points, 16, 1, **options)
    actual = regional_newton_trace(y, points, 16, 1, closed_embedding=E, **options)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("complex_fields", [False, True])
def test_contracted_regional_energy_retains_both_real_phases_and_cross_terms(complex_fields):
    """Contracting fields must commute with the double integral."""
    xp = get_array_module()
    basis = SHBasis(8, 2)
    _, gradient, _, _, _ = regional_potential_traces(
        basis,
        2,
        cap_degree=3,
        inner_radius=1,
        outer_radius=1.7,
        energy_degree=8,
        quadrature_order=32,
    )
    options = dict(inner_radius=1, outer_radius=1.7, cap_degree=3, quadrature_order=48)
    H = regional_sheet_energy(gradient, 2, 2, **options)
    x = xp.asarray(np.random.default_rng(443).normal(size=(H.shape[0], 4)))
    if complex_fields:
        x = x + 1j * xp.asarray(np.random.default_rng(444).normal(size=x.shape))
    gram = regional_sheet_energy(gradient, 2, 2, coefficients=x, **options)
    np.testing.assert_allclose(gram, x.conj().T @ H @ x, rtol=3e-13, atol=1e-7)
    with pytest.raises(ValueError, match="Ntrace,Nfields"):
        regional_sheet_energy(gradient, 2, 2, coefficients=x[:-1], **options)


def test_regional_newton_trace_recovers_smooth_eigenmodes_and_finite_gap_normal():
    """Check the integral against analytic harmonics and gap images."""
    backend = get_backend()
    xp = get_array_module()
    degree, cap, order, a, R = 3, 2, 3, 1.0, 1.8
    width = 2 + degree + 1 + 2 * (cap + 1)
    coefficients = np.zeros(((2 * order + 1) * width - 1, 3))
    coefficients[0, 0] = 1  # mu, degree one
    coefficients[width - 1, 1] = 1  # sin(theta)*cos(phi), degree one
    coefficients[6 * width, 2] = 1  # sin(theta)^3*mu*sin(3*phi), degree four
    grid = SphericalGrid(theta=[25, 70, 105, 150], phi=[13, 57, 171, 290])
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    u = np.stack(
        (
            np.cos(theta),
            np.sin(theta) * np.cos(phi),
            np.sin(theta) ** 3 * np.cos(theta) * np.sin(3 * phi),
        ),
        axis=-1,
    )
    ell = np.array([1, 1, 4])
    kwargs = dict(inner_radius=a, outer_radius=R, cap_degree=cap, relative_tolerance=1e-10)
    actual, estimates = regional_newton_trace(
        xp.asarray(coefficients), grid, degree, order, **kwargs
    )
    np.testing.assert_allclose(actual, u * ell * (ell + 1) / (2 * ell + 1), rtol=2e-11, atol=2e-12)
    assert estimates.shape == (grid.size, 3)
    assert np.isfinite(estimates).all()
    vector, _ = regional_newton_trace(
        xp.asarray(coefficients), grid, degree, order, quantity="vector_potential", **kwargs
    )
    gt = np.stack(
        (
            -np.sin(theta),
            np.cos(theta) * np.cos(phi),
            (3 * np.sin(theta) ** 2 * np.cos(theta) ** 2 - np.sin(theta) ** 4) * np.sin(3 * phi),
        ),
        axis=-1,
    )
    gp = np.stack(
        (
            np.zeros_like(theta),
            -np.sin(phi),
            3 * np.sin(theta) ** 2 * np.cos(theta) * np.cos(3 * phi),
        ),
        axis=-1,
    )
    np.testing.assert_allclose(vector, np.stack((gp, -gt)) / (2 * ell + 1), rtol=3e-10, atol=2e-12)
    # The smooth image/upper terms complete the same finite-gap Br.
    outer = 0.3 * u
    direct = (
        actual
        + ell**2 / (2 * ell + 1) * (a / R) ** (2 * ell + 1) * u
        - ell * (a / R) ** (ell - 1) * outer
    )
    basis = SHBasis(8, order)
    P, *_ = regional_potential_traces(
        basis,
        degree,
        inner_radius=a,
        outer_radius=R,
        energy_degree=8,
        quadrature_order=64,
        cap_degree=cap,
    )
    un = P @ xp.asarray(coefficients)
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    expected = basis.scalar_evaluation_operator(grid)(normal(xp.stack((un, 0.3 * un)))[0])
    np.testing.assert_allclose(direct, expected, rtol=2e-11, atol=2e-12)
    scalar, _ = regional_newton_trace(
        xp.asarray(coefficients[:, 0] * 1e-9), grid, degree, order, **kwargs
    )
    np.testing.assert_allclose(scalar, actual[:, 0] * 1e-9, rtol=2e-11, atol=2e-21)
    zeros, _ = regional_newton_trace(
        xp.zeros(coefficients.shape[0]), grid, degree, order, **kwargs
    )
    np.testing.assert_array_equal(zeros, 0)
    assert get_backend() == backend


@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_regional_newton_trace_retains_both_footprint_line_sources(closed_coordinates):
    """Nonsmooth traces converge to the independent integral."""
    xp = get_array_module()
    degree, cap, order = 2, 2, 1
    count = (2 * order + 1) * (2 + degree + 1 + 2 * (cap + 1)) - 1
    coefficients = xp.asarray(np.random.default_rng(215).normal(size=(count, 2)))
    grid = SphericalGrid(theta=[25, 70, 105, 150], phi=[13, 57, 171, 290])
    direct, _ = regional_newton_trace(
        coefficients,
        grid,
        degree,
        order,
        inner_radius=1,
        outer_radius=1.8,
        cap_degree=cap,
        relative_tolerance=1e-9,
        closed_coordinates=closed_coordinates,
    )
    refined, _ = regional_newton_trace(
        coefficients,
        grid,
        degree,
        order,
        inner_radius=1,
        outer_radius=1.8,
        cap_degree=cap,
        relative_tolerance=1e-10,
        closed_coordinates=closed_coordinates,
    )
    np.testing.assert_allclose(direct, refined, rtol=3e-9, atol=3e-10)
    errors = []
    cutoffs = (128, 256) if closed_coordinates == "integrated" else (128, 1024)
    for cutoff in cutoffs:
        basis = SHBasis(cutoff, order)
        P, *_ = regional_potential_traces(
            basis,
            degree,
            cap_degree=cap,
            inner_radius=1,
            outer_radius=1.8,
            energy_degree=cutoff,
            quadrature_order=2 * cutoff,
            closed_coordinates=closed_coordinates,
        )
        weight = basis.n * (basis.n + 1) / (2 * basis.n + 1)
        spectral = basis.scalar_evaluation_operator(grid)(weight[:, None] * (P @ coefficients))
        errors.append(np.linalg.norm(spectral - direct) / np.linalg.norm(direct))
    # The derivative jumps make SH convergence algebraic, not exact.
    assert errors[1] < 0.3 * errors[0]
    assert errors[1] < 0.006
    with pytest.raises(ValueError, match="off the poles"):
        regional_newton_trace(
            coefficients,
            SphericalGrid(theta=[0], phi=[0]),
            degree,
            order,
            inner_radius=1,
            outer_radius=1.8,
            cap_degree=cap,
        )


@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_newton_vector_potential_circulation_recovers_nonsmooth_trace_flux(closed_coordinates):
    """Circulation agrees with the distributional Laplacian flux."""
    xp = get_array_module()
    degree, cap, order, a, R = 2, 2, 1, 2.3, 4.14
    count = (2 * order + 1) * (2 + degree + 1 + 2 * (cap + 1)) - 1
    coefficients = xp.asarray(np.random.default_rng(216).normal(size=(count, 2, 2)))
    grid = SphericalGrid(theta=[25, 70, 105, 150], phi=[13, 57, 171, 290])
    options = dict(
        inner_radius=a,
        outer_radius=R,
        cap_degree=cap,
        relative_tolerance=1e-10,
        closed_coordinates=closed_coordinates,
    )

    def radial(points, radius):
        return regional_newton_trace(coefficients, points, degree, order, **options)[0]

    def potential(points, radius):
        value, _ = regional_newton_trace(
            coefficients, points, degree, order, quantity="vector_potential", **options
        )
        return a * np.concatenate((np.zeros_like(value[:1]), value))

    flux, circulation = boundary_faraday_fluxes(
        grid, a, radial, potential, half_width=np.deg2rad(2.0), quadrature_order=6
    )
    np.testing.assert_allclose(circulation, flux, rtol=2e-9, atol=2e-11)


def test_newton_trace_agrees_with_independent_jacobi_source(monkeypatch):
    """The all-degree recurrence changes cost, not the Newton source."""
    degree, cap, order = 64, 3, 1
    width = 2 + degree + 1 + 2 * (cap + 1)
    coefficients = np.random.default_rng(173).normal(size=(3 * width - 1, 2))
    grid = SphericalGrid(theta=[31, 77], phi=[21, 113])
    options = dict(inner_radius=1, outer_radius=1.8, cap_degree=cap, relative_tolerance=1e-9)
    actual, _ = regional_newton_trace(coefficients, grid, degree, order, **options)

    def jacobi_polynomials(n, x, *, diff_n):
        assert diff_n == 1
        k = np.arange(n + 1)
        derivative = np.r_[0, (k[1:] + 1) / 2 * eval_jacobi(k[1:] - 1, 1, 1, x)]
        return np.stack((eval_jacobi(k, 0, 0, x), derivative))

    monkeypatch.setattr(traces, "legendre_p_all", jacobi_polynomials)
    expected, _ = regional_newton_trace(coefficients, grid, degree, order, **options)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("m", [1, 2, 6])
def test_quadratic_equatorial_trace_has_canonical_phases_and_exact_moments(m):
    """Check the shape without a solved boundary equation."""
    basis, degree = SHBasis(24, m), m + 3
    P, gradient = equatorial_quadratic_traces(basis, degree, m)
    mu, w = roots_legendre(32)
    mu, w = np.r_[(mu - 1) / 2, (mu + 1) / 2], np.tile(w / 2, 2)
    count = 2 * m + 1
    phi = 360 * np.arange(count) / count
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(mu)), count), phi=np.tile(phi, len(mu))
    )
    G = np.asarray(basis.surface_gradient_array(grid))
    area = np.repeat(w, count) * 2 * np.pi / count
    projection = np.einsum("cpn,cpk,p->nk", G, gradient(grid), area)
    factor = 4 * np.pi * basis.n * (basis.n + 1) / (2 * basis.n + 1)
    np.testing.assert_allclose(projection, factor[:, None] * P, rtol=2e-10, atol=1e-12)
    theta, phi = np.array([23, 63, 89, 118, 159]), np.array([7, 53, 113, 231, 308])
    meridian = SphericalGrid(theta=theta, phi=0)
    _, cosine, sine = longitude_components(gradient(meridian), np.array([m, -m]))
    angle = np.deg2rad(m * phi)[None, :, None]
    reconstructed = cosine[m] * np.cos(angle) + sine[m] * np.sin(angle)
    np.testing.assert_allclose(
        reconstructed, gradient(SphericalGrid(theta=theta, phi=phi)), rtol=2e-12, atol=3e-15
    )


def test_equatorial_coordinate_selection_preserves_fields_and_energy():
    """Unused longitude columns need not be allocated or evolved."""
    basis = SHBasis(18, 2)
    options = dict(outer_radius=1.8, energy_degree=36)
    P, gradient, tail = equatorial_potential_traces(basis, 5, **options)
    columns = np.array([P.shape[1] - 1, 0, 7, P.shape[1] - 4])
    selected, grad_selected, tail_selected = equatorial_potential_traces(
        basis, 5, columns=columns, **options
    )
    points = SphericalGrid(theta=[15, 42, 90, 118, 160], phi=[5, 37, 107, 187, 292])
    np.testing.assert_array_equal(selected, P[:, columns])
    np.testing.assert_array_equal(grad_selected(points), gradient(points)[..., columns])
    np.testing.assert_array_equal(tail_selected, np.asarray(tail)[np.ix_(columns, columns)])


def test_equatorial_potential_tails_retain_their_exact_boundary_gradient_and_energy():
    """Weak projection checks cubic and logarithmic potential tails."""
    xp = get_array_module()
    degree, maximum, R = 8, 40, 1.8
    basis = SHBasis(maximum, 2)
    P, gradient, tail = equatorial_potential_traces(
        basis, degree, outer_radius=R, energy_degree=320
    )
    low = np.flatnonzero(basis.n <= degree)
    np.testing.assert_array_equal(P[low, low.size :], 0)
    np.testing.assert_array_equal(tail[: low.size], 0)
    nodes, weights = roots_legendre(192)
    v, dv = (nodes + 1) / 2, weights / 2
    mu, area = np.r_[-(v**2), v**2], np.tile(2 * v * dv, 2)
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(mu)), 5), phi=np.tile(np.arange(5) * 72.0, mu.size)
    )
    area = xp.asarray(np.repeat(area, 5) * 2 * np.pi / 5)
    # Integration by parts compares the exact gradient with SH moments.
    actual = xp.einsum("cpn,p,cpk->nk", basis.surface_gradient_array(grid), area, gradient(grid))
    norm_laplacian = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2
    np.testing.assert_allclose(actual, norm_laplacian[:, None] * P, rtol=2e-8, atol=3e-8)
    assert np.linalg.eigvalsh(tail[low.size :, low.size :]).min() > 0
    finer = SHBasis(80, 2)
    Pf, _, tf = equatorial_potential_traces(finer, degree, outer_radius=R, energy_degree=320)

    def total_energy(b, p, t):
        w = R**3 / MU0 * 4 * xp.pi * b.n / (2 * b.n + 1)
        return p.T @ (w[:, None] * p) + t

    np.testing.assert_allclose(
        total_energy(basis, P, tail), total_energy(finer, Pf, tf), rtol=2e-13, atol=2e-10
    )
    points = SphericalGrid(theta=[0, 25, 90, 155, 180], phi=[17, 73, 153, 291, 0])
    assert np.isfinite(gradient(points)).all()


def test_continuous_current_work_recovers_an_exact_changing_dipole_twist():
    """A nonzero FAC rate satisfies the same continuum work equation.

    The exact rate is b_dot_phi=beta_dot*a^3*sin(theta)^3/(2*r^3).
    Its alpha is proportional to the dipole flux f=a*sin(theta)^2/r.
    The independent ideal E below has curl(E)=-b_dot. Check boundary
    work against every volume, paired-sheet and half-sheet test, using
    the common magnetic Gram, not a previously solved history.
    """
    xp = get_array_module()
    a, R, beta_dot = 1.0, 1.8, 0.7
    currents = DipoleCurrentBasis(3, 0, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    basis = SHBasis(4, 0)
    fc = a / R
    # Expand f in the declared normalized polynomials. In the cap
    # chart alpha=P(u)/u, so expand u*f=fc*(u-u^3), not f itself.
    raw = np.zeros(currents.raw_shape)
    raw[0, 0, :2] = [(1 + fc) / 2, (1 - fc) / (2 * np.sqrt(3))]
    raw[1:, 0] = fc * np.array([1 / 4, 1 / 20, -1 / 4, -1 / 20]) / np.sqrt([1, 3, 5, 7])
    rate = beta_dot * xp.concatenate(
        (currents.embedding.adjoint()(xp.asarray(raw.ravel())), xp.zeros(2))
    )

    # Axisymmetric field-aligned currents have purely toroidal B.
    def poloidal(radii):
        zeros = xp.zeros((len(radii), basis.coefficient_count, currents.coefficient_count))
        return zeros, zeros

    energy = continuous_current_energy(
        currents,
        basis,
        poloidal,
        np.linspace(a, R, 5),
        source_order=32,
        angular_order=128,
        radial_order=32,
        grazing_orders=[0],
    )
    exact_norm = 16 * np.pi * a**3 * (1 - (a / R) ** 3) / (105 * MU0) * beta_dot**2
    np.testing.assert_allclose(rate @ energy @ rate, exact_norm, rtol=2e-11)

    grid = dipole_boundary_grid(currents, 96, 1)
    theta = xp.deg2rad(xp.asarray(grid.theta))
    work = xp.zeros(rate.size)
    for radius, orientation in ((a, 1), (R, -1)):
        fields = [currents.toroidal_field_operator(grid, radius, quadrature_order=32).to_array()]
        fields.extend(
            evaluator(
                basis,
                currents.orders,
                grid,
                radius,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=32,
            ).to_array()
            for evaluator in (junction_current_field_operator, grazing_current_field_operator)
        )
        field = xp.concatenate(fields, axis=-1)
        exact_rate = beta_dot / 2 * (a / radius) ** 3 * xp.sin(theta) ** 3
        np.testing.assert_allclose((field @ rate)[2], exact_rate, rtol=2e-11, atol=2e-14)
        electric_theta = beta_dot * a**3 / radius**2 * xp.sin(theta) * xp.cos(theta) ** 2
        # K_theta=-b_phi/mu0 at I; g_theta=+b_phi/mu0 at M.
        work += (
            orientation
            * radius**2
            / MU0
            * (field[2].T @ (xp.asarray(grid.area_weights) * electric_theta))
        )
    np.testing.assert_allclose(work, energy @ rate, rtol=2e-10, atol=2e-12 * exact_norm)


def test_rigid_rotation_satisfies_the_regional_and_continuous_current_work_equations():
    """An independent ideal E induces a potential dipole, not FAC.

    For rotation about y, the moment rate is A*ex and
    B_dot=A/r**3*(2*sin(theta)*cos(phi),
    -cos(theta)*cos(phi), sin(phi)).
    E=-v cross B0 is written explicitly below. Its boundary work must
    equal H*B_dot against each regional potential and continuous
    current test, including the paired and independent half-sheets.
    The latter are orthogonal to a potential field, so their work
    vanishes. This checks the newer continuum-energy approximation,
    without the old finite-cell volume correction or a solved history.
    """
    xp = get_array_module()
    a, R, A = 1.0, 1.8, 0.7
    degree, cap_degree = 3, 2
    basis, outer = SHBasis(32, 1), SHBasis(3, 1)
    currents = DipoleCurrentBasis(2, 1, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    grid = dipole_boundary_grid(currents, 96, 5)
    P, gradient, tail, _, _ = regional_potential_traces(
        basis,
        degree,
        inner_radius=a,
        outer_radius=R,
        energy_degree=128,
        quadrature_order=192,
        cap_degree=cap_degree,
    )
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    electric = A * xp.stack(
        (
            -xp.sin(theta) * xp.cos(theta) * xp.sin(phi),
            2 * xp.cos(theta) ** 2 * xp.sin(phi),
            2 * xp.cos(theta) * xp.cos(phi),
        )
    )
    inner_E, upper_E = electric / a**2, electric / R**2
    areas = xp.asarray(grid.area_weights)

    # The exact potential jump is 3*A/a^3*Y11; upper potential
    # is A/R^3*Y11. Global profiles include this field exactly.
    u = xp.zeros(P.shape[1])
    first_cosine_one = 1 + degree + 1 + 2 * (cap_degree + 1)
    u += 3 * A / a**3 * (xp.arange(u.size) == first_cosine_one)
    phases = np.r_[outer.cosine_order.ravel(), -outer.sine_order.ravel()]
    v = A / R**3 * xp.asarray((outer.n == 1) & (phases == 1))
    outer_embedding = xp.asarray(np.eye(basis.coefficient_count)[:, basis.n <= 3])
    potentials = xp.concatenate(
        (
            xp.stack((P, xp.zeros_like(P))),
            xp.stack((xp.zeros_like(outer_embedding), outer_embedding)),
        ),
        axis=-1,
    )
    _, energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    expected = (
        potentials.reshape(-1, potentials.shape[-1]).T
        @ energy(xp.stack((P @ u, outer_embedding @ v))).ravel()
    )
    expected += xp.concatenate((tail @ u, xp.zeros(v.size)))
    gu, gv = gradient(grid), outer.surface_gradient_array(grid)
    inner_work = (
        -(a**2) / MU0 * xp.einsum("cpk,cp,p->k", xp.stack((gu[1], -gu[0])), inner_E[1:], areas)
    )
    upper_work = (
        -(R**2) / MU0 * xp.einsum("cpk,cp,p->k", xp.stack((-gv[1], gv[0])), upper_E[1:], areas)
    )
    work = xp.concatenate((inner_work, upper_work))
    scale = float(xp.linalg.norm(expected))
    assert float(xp.linalg.norm(work - expected)) / scale < 2e-10

    cf = boundary_poloidal_coefficients(
        basis,
        lambda radius: currents.projection_operator(
            basis, radius, component="divergence_free", quadrature_order=96
        ).to_array(),
        inner_radius=a,
        outer_radius=R,
        quadrature_order=96,
        logarithmic_coefficients=lambda radius: dipole_current_log_coefficients(
            currents, basis, radius
        ),
    )
    fields = []
    for index, radius in enumerate((a, R)):
        volume = currents.toroidal_field_operator(grid, radius, quadrature_order=96).to_array()
        volume += xp.concatenate(
            (
                xp.zeros((1, grid.size, currents.coefficient_count)),
                basis.surface_gradient_operator(grid)(cf[index]),
            )
        )
        sheets = [
            evaluator(
                basis,
                currents.orders,
                grid,
                radius,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=96,
            ).to_array()
            for evaluator in (junction_current_field_operator, grazing_current_field_operator)
        ]
        fields.append(xp.concatenate((volume, *sheets), axis=-1))
    current_work = -(a**2) / MU0 * xp.einsum(
        "cpk,cp,p->k", xp.stack((-fields[0][2], fields[0][1])), inner_E[1:], areas
    ) - R**2 / MU0 * xp.einsum(
        "cpk,cp,p->k", xp.stack((fields[1][2], -fields[1][1])), upper_E[1:], areas
    )
    assert float(xp.linalg.norm(current_work)) / scale < 2e-8


@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_regional_gradient_matches_independent_weak_harmonic_projection(closed_coordinates):
    """Continuity removes interface terms when integrating by parts."""
    xp = get_array_module()
    before = get_backend()
    basis = SHBasis(16, 2)
    degree, a, R = 4, 1.0, 1.8
    P, gradient, _, _, _ = regional_potential_traces(
        basis,
        degree,
        inner_radius=a,
        outer_radius=R,
        energy_degree=48,
        quadrature_order=100,
        closed_coordinates=closed_coordinates,
    )
    assert get_backend() == before
    z, w = roots_legendre(140)
    c, s2 = np.sqrt(1 - a / R), a / R
    v, dv = (z + 1) / 2, w / 2
    cap = np.sqrt(c * c + s2 * v * v)
    mu = np.r_[c * z, cap, -cap]
    weights = np.r_[c * w, s2 * v / cap * dv, s2 * v / cap * dv]
    if closed_coordinates == "sine-graded":
        mu[: z.size] = c * np.sin(np.pi * z / 2)
        weights[: z.size] = c * np.pi / 2 * np.cos(np.pi * z / 2) * w
    phi = np.arange(5) * 72.0
    grid = SphericalGrid(theta=np.repeat(np.rad2deg(np.arccos(mu)), 5), phi=np.tile(phi, mu.size))
    area = xp.asarray(np.repeat(weights, 5) * 2 * np.pi / 5)
    actual = xp.einsum("cpn,p,cpk->nk", basis.surface_gradient_array(grid), area, gradient(grid))
    norm_N = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2
    np.testing.assert_allclose(actual, norm_N[:, None] * P, rtol=2e-10, atol=2e-10)
    # The first trace is mu, exactly Y10 with the chosen convention.
    expected = np.zeros(basis.coefficient_count)
    expected[0] = 1
    np.testing.assert_allclose(P[:, 0], expected, atol=3e-12)
    probes = SphericalGrid(theta=[0, 21, 88, 120, 180], phi=[31, 29, 3, 19, 57])
    g = gradient(probes)
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g[0, :, 0], -np.sin(np.deg2rad(probes.theta)), atol=2e-15)
    np.testing.assert_array_equal(g[1, :, 0], 0)


@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_regional_jumps_match_true_one_sided_gradients(closed_coordinates):
    """Check orientation, Fourier phases and integrated polynomials."""
    xp = get_array_module()
    basis = SHBasis(24, 2)
    P, gradient, _, jumps, cap_start = regional_potential_traces(
        basis,
        5,
        inner_radius=1,
        outer_radius=2,
        energy_degree=64,
        quadrature_order=120,
        closed_coordinates=closed_coordinates,
    )
    x = xp.asarray(np.random.default_rng(73).normal(size=P.shape[1]))
    phi = np.array([17, 93, 210])
    orders = np.array([0, 1, 2, -1, -2])
    angle = np.deg2rad(phi[:, None]) * abs(orders)
    phases = xp.asarray(np.where(orders < 0, np.sin(angle), np.cos(angle)))
    expected = xp.stack(((jumps @ x) @ phases.T, xp.zeros((2, 3))))
    centers = np.repeat([45, 135], 3)
    errors = []
    for epsilon in (1e-5, 1e-7):
        points = SphericalGrid(
            theta=np.r_[centers - epsilon, centers + epsilon], phi=np.tile(phi, 4)
        )
        values = gradient(points) @ x
        actual = (values[:, 6:] - values[:, :6]).reshape(2, 2, 3)
        errors.append(float(xp.linalg.norm(actual - expected)))
    assert errors[1] < 0.12 * errors[0]
    assert errors[1] < 0.002 * float(xp.linalg.norm(expected))
    # Each selected cap coordinate controls one interface phase.
    controlled = np.asarray(jumps).reshape(10, -1)[:, cap_start.ravel()]
    assert np.count_nonzero(controlled) == 10
    assert np.all(np.diag(controlled) > 0)


def test_regional_continuation_does_not_change_the_physical_state_or_energy():
    """A larger evaluator must retain the same trace functions."""
    xp = get_array_module()
    traces, gradients, energies = [], [], []
    probes = SphericalGrid(theta=[11, 53, 76, 106, 146, 173], phi=[17, 28, 91, 188, 232, 307])
    for L in (24, 48):
        basis = SHBasis(L, 1)
        P, gradient, tail, _, _ = regional_potential_traces(
            basis, 4, inner_radius=1, outer_radius=2, energy_degree=192, quadrature_order=256
        )
        _, H = potential_trace_operators(basis, inner_radius=1, outer_radius=2)
        fields = xp.stack((P, xp.zeros_like(P)))
        metric = fields.reshape(-1, P.shape[1]).T @ H(fields).reshape(-1, P.shape[1]) + tail
        assert np.linalg.eigvalsh(metric)[0] > 0
        traces.append((basis, P))
        gradients.append(gradient(probes))
        energies.append(metric)
    np.testing.assert_allclose(traces[0][1], traces[1][1][traces[1][0].n <= 24], atol=2e-13)
    np.testing.assert_array_equal(gradients[0], gradients[1])
    np.testing.assert_allclose(energies[0], energies[1], rtol=4e-13, atol=2e-8)


def test_regional_energy_and_its_quadrature_are_refined_separately():
    """No favorable trajectory substitutes for this check."""
    xp = get_array_module()
    basis = SHBasis(32, 1)
    energies = []
    for N, Q in ((192, 512), (384, 512), (768, 512), (768, 1024)):
        P, _, tail, _, _ = regional_potential_traces(
            basis, 3, inner_radius=1, outer_radius=2, energy_degree=N, quadrature_order=Q
        )
        _, H = potential_trace_operators(basis, inner_radius=1, outer_radius=2)
        fields = xp.stack((P, xp.zeros_like(P)))
        energies.append(
            np.asarray(fields.reshape(-1, P.shape[1]).T @ H(fields).reshape(-1, P.shape[1]) + tail)
        )
    increments = [
        np.max(abs(eigh(b - a, b, eigvals_only=True)))
        for a, b in zip(energies[:-1], energies[1:], strict=True)
    ]
    assert increments[1] < 0.4 * increments[0]
    assert increments[2] < 1e-9


@pytest.mark.parametrize("closed_degree, cap_degree", [(5, 2), (2, 5), (2, 2)])
def test_cap_and_closed_resolutions_retain_identical_common_functions(closed_degree, cap_degree):
    """Explicit nested spaces do not introduce mode damping."""
    basis = SHBasis(24, 1)
    options = dict(inner_radius=1, outer_radius=2, energy_degree=128, quadrature_order=256)
    full = regional_potential_traces(basis, 5, **options)
    coarse = regional_potential_traces(basis, closed_degree, cap_degree=cap_degree, **options)
    selected, first = [], 0
    for global_count in (1, 2, 2):
        selected.extend(range(first, first + global_count + closed_degree + 1))
        for hemisphere in range(2):
            selected.extend(
                range(
                    first + global_count + 6 + 6 * hemisphere,
                    first + global_count + 6 + 6 * hemisphere + cap_degree + 1,
                )
            )
        first += global_count + 18
    selected = np.asarray(selected)
    probes = SphericalGrid(
        theta=[0, 17, 61, 87, 121, 163, 180], phi=[1, 34, 94, 143, 235, 300, 360]
    )
    np.testing.assert_allclose(coarse[0], full[0][:, selected], atol=3e-13)
    np.testing.assert_array_equal(coarse[1](probes), full[1](probes)[..., selected])
    np.testing.assert_allclose(
        coarse[2], np.asarray(full[2])[np.ix_(selected, selected)], rtol=3e-13, atol=2e-11
    )
    np.testing.assert_array_equal(coarse[3], full[3][..., selected])
    controlled = np.asarray(coarse[3]).reshape(6, -1)[:, coarse[4].ravel()]
    assert np.count_nonzero(controlled) == 6


def test_logarithmic_product_weights_integrate_known_polynomials():
    """Check the singular diagonal by integrals, not a cutoff."""
    x, w = roots_legendre(12)
    D = _logarithmic_product_weights(x, w)
    one = np.ones_like(x)
    np.testing.assert_allclose(D, D.T, rtol=0, atol=2e-16)
    np.testing.assert_allclose(one @ D @ one, 4 * np.log(2) - 6, atol=4e-14)
    np.testing.assert_allclose(x @ D @ x, -1, atol=2e-14)
    np.testing.assert_allclose(one @ D @ x, 0, atol=2e-15)
    np.testing.assert_allclose(one @ D @ ((3 * x * x - 1) / 2), 1 / 3, atol=2e-14)


def test_toroidal_kernel_matches_independent_longitude_quadrature():
    """Check Heine's normalization and Fourier phase independently."""
    x, w = roots_legendre(1200)
    phi = np.pi * (x + 1)
    distance = np.array([0.0002, 0.04, 0.499, 0.501, 2.0, 30.0])
    for m in (0, 1, 2, 4, 16, 32):
        measured = (
            np.pi
            * w
            @ (np.cos(m * phi)[:, None] / np.sqrt(2 * (distance + 1 - np.cos(phi)[:, None])))
            / 2
        )
        np.testing.assert_allclose(
            _toroidal_legendre(m, distance), measured, rtol=2e-8, atol=2e-12
        )


def test_surface_current_integral_recovers_independent_sh_energy():
    """Surface-curl energy has eigenvalues l(l+1)/(2l+1)."""
    basis = SHBasis(8, 3)
    columns = [np.flatnonzero(basis.cosine_order.ravel() == m) for m in range(4)]
    norms = 4 * np.pi * basis.n * (basis.n + 1) / (2 * basis.n + 1) ** 2
    errors = []
    before = get_backend()
    for Q in (48, 96, 192):
        metrics = _surface_curl_energy(
            lambda p: basis.surface_gradient_array(p, persist=False),
            columns,
            inner_radius=1,
            outer_radius=2,
            quadrature_order=Q,
        )
        errors.append(
            max(
                np.max(abs(metric - np.diag(norms[cols]))) / np.max(norms[cols])
                for cols, metric in zip(columns, metrics, strict=True)
            )
        )
        for metric in metrics:
            assert np.linalg.eigvalsh(metric)[0] > 0
            np.testing.assert_allclose(metric, metric.T, rtol=0, atol=2e-14)
    assert get_backend() == before
    assert errors[-1] < 6e-7
    assert errors[-1] < 0.2 * errors[-2] < 0.04 * errors[-3]


def test_surface_current_kernel_blocking_preserves_quadrature(monkeypatch):
    """Uneven blocks retain diagonal and cross-region contributions."""
    from scripts.tools import check_regional_traces as traces

    basis = SHBasis(6, 3)
    columns = [np.flatnonzero(basis.cosine_order.ravel() == m) for m in range(4)]
    options = dict(inner_radius=1.3, outer_radius=2.4, quadrature_order=23)

    def gradient(points):
        return basis.surface_gradient_array(points, persist=False)

    dense_rows = _surface_curl_energy(gradient, columns, **options, block_size=23)
    kernel = traces._toroidal_legendre
    sizes = []

    def bounded_kernel(order, distance):
        sizes.append(distance.size)
        return kernel(order, distance)

    monkeypatch.setattr(traces, "_toroidal_legendre", bounded_kernel)
    blocked = _surface_curl_energy(gradient, columns, **options, block_size=7)
    assert max(sizes) <= 7 * 3 * 23
    for expected, actual in zip(dense_rows, blocked, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=3e-14)
    # Selecting one exact Fourier sector must neither relabel it as
    # m=0 nor integrate all the absent sectors.
    sizes.clear()
    selected = _surface_curl_energy(
        gradient, [np.array([], dtype=int)] * 3 + [columns[3]], **options, block_size=7
    )
    assert all(value.shape == (0, 0) for value in selected[:3])
    np.testing.assert_array_equal(selected[3], blocked[3])


@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_regional_sheet_energy_matches_resolved_harmonic_sum(closed_coordinates):
    """Compare distinct integrals, including regional cross terms."""
    basis = SHBasis(32, 1)
    a, R = 1.3, 2.4
    P, gradient, tail, _, _ = regional_potential_traces(
        basis,
        2,
        inner_radius=a,
        outer_radius=R,
        energy_degree=16384,
        quadrature_order=16384,
        closed_coordinates=closed_coordinates,
    )
    weights = a**3 / MU0 * 4 * np.pi * basis.n * (basis.n + 1) / (2 * basis.n + 1) ** 2
    spectral = P.T @ (weights[:, None] * P) + tail
    # The harmonic tail's finite-R image is exponentially small above
    # degree 32 at these radii; both comparisons retain the same modes.
    metrics = [
        np.asarray(
            regional_sheet_energy(
                gradient,
                2,
                1,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=Q,
                closed_coordinates=closed_coordinates,
            )
        )
        for Q in (96, 192, 384)
    ]
    changes = [
        max(abs(eigh(b - a, b, eigvals_only=True)))
        for a, b in zip(metrics[:-1], metrics[1:], strict=True)
    ]
    assert changes[1] < 0.2 * changes[0]
    assert changes[1] < 3e-5
    assert max(abs(eigh(metrics[-1] - spectral, metrics[-1], eigvals_only=True))) < 1e-5
