"""Independent Ampere, divergence, boundary and operator checks."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, get_backend
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.gap_field import (
    _radial_flux_weights,
    gap_boundary_field_operator,
    gap_current_energy_matrix,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)


def _axisymmetric_mode(basis, degree):
    return np.flatnonzero((basis.n == degree) & (basis.m == 0))[0]


@pytest.mark.parametrize("radii, count", [(1.5, 1), ([1.2, 1.5, 1.2, 1.5], 2)])
def test_radial_kernels_are_shared_at_repeated_radii(monkeypatch, radii, count):
    """Surface evaluation shares Green kernels across grid points."""
    from pynamit.simulation.electrodynamics import gap_field

    original = gap_field._poloidal_field_operator
    shapes = []

    def record(basis, grid, radial, tangential, indices):
        shapes.append((radial.shape, tangential.shape))
        return original(basis, grid, radial, tangential, indices)

    monkeypatch.setattr(gap_field, "_poloidal_field_operator", record)
    solid = SolidHarmonicOperators(SHBasis(3, 2))
    grid = SphericalGrid(theta=[20, 50, 90, 140], phi=[0, 50, 180, 270])
    gap_shell_current_field_operator(solid, grid, radii, [1, 1.4, 2, 3])
    gap_boundary_field_operator(solid, grid, radii, inner_radius=1, outer_radius=3)
    assert shapes == [((count, 3, 3), (count, 3, 3)), ((count, 2, 3), (count, 2, 3))]


@pytest.mark.parametrize("degree", [1, 2, 4])
@pytest.mark.parametrize("branch", ["regular", "irregular"])
def test_boundary_field_recovers_analytic_solid_harmonics(degree, branch):
    """Known scalar potentials fix both normal and tangential signs."""
    xp = get_array_module()
    basis = SHBasis(max_degree=4, max_order=0)
    solid = SolidHarmonicOperators(basis)
    radii = np.linspace(1, 3, 11)
    theta = np.linspace(12, 168, radii.size)
    grid = SphericalGrid(theta=theta, phi=np.zeros_like(theta))
    operator = gap_boundary_field_operator(solid, grid, radii, inner_radius=1, outer_radius=3)
    mode = _axisymmetric_mode(basis, degree)
    normal = np.zeros((2, basis.coefficient_count))
    # V=C*r^l*Y or V=C*r^(-l-1)*Y, with B=-grad V.
    amplitude = 2e-8
    power = degree if branch == "regular" else -degree - 1
    normal[:, mode] = -amplitude * power * np.array([1, 3.0]) ** (power - 1)
    harmonic = np.polynomial.Legendre.basis(degree)
    angles = np.deg2rad(theta)
    expected = np.array(
        [
            -amplitude * power * radii ** (power - 1) * harmonic(np.cos(angles)),
            amplitude * radii ** (power - 1) * np.sin(angles) * harmonic.deriv()(np.cos(angles)),
            np.zeros_like(radii),
        ]
    )
    np.testing.assert_allclose(operator(xp.asarray(normal)), expected, rtol=3e-13, atol=1e-22)


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_fixed_normal_response_changes_the_poloidal_sheet_current(degree):
    """A fixed native reference does not select zero correction Br."""
    xp = get_array_module()
    a, R, amplitude = 6.5e6, 9567149.797516344, 3e-9
    basis = SHBasis(4, 0)
    solid = SolidHarmonicOperators(basis)
    grid = SphericalGrid(theta=[23.0, 57.0, 111.0, 154.0], phi=0)
    q = xp.asarray(np.eye(basis.coefficient_count)[_axisymmetric_mode(basis, degree)] * amplitude)
    decay = (a / R) ** (degree + 2)
    traces = xp.stack(
        (xp.stack((q, q), axis=-1), xp.stack((xp.zeros_like(q), decay * q), axis=-1))
    )
    field = gap_boundary_field_operator(solid, grid, a, inner_radius=a, outer_radius=R)(traces)
    outside = gap_boundary_field_operator(solid, grid, R, inner_radius=a, outer_radius=R)(traces)
    below = basis.surface_gradient_operator(grid)(q) / degree
    jumps = field[1:] - below[..., None]
    image_factor = 1 / (1 - (a / R) ** (2 * degree + 1))
    np.testing.assert_allclose(jumps[..., 0], image_factor * jumps[..., 1], rtol=3e-14, atol=1e-23)
    np.testing.assert_allclose(outside[0, :, 0], 0, atol=1e-23)
    np.testing.assert_allclose(outside[0, :, 1], basis.scalar_evaluation_operator(grid)(q) * decay)
    assert image_factor > 1


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_cell_current_obeys_ampere_and_divergence(degree):
    """Differentiate the reconstructed field inside each cell."""
    xp = get_array_module()
    basis = SHBasis(max_degree=4, max_order=0)
    solid = SolidHarmonicOperators(basis)
    edges = np.array([1.0, 1.4, 2.1, 3.0])
    cell_current = np.array([0.7, -0.4, 1.1])
    coefficients = np.zeros((3, basis.coefficient_count))
    coefficients[:, _axisymmetric_mode(basis, degree)] = cell_current
    radii, theta = np.array([1.21, 1.76, 2.52]), np.array([0.63, 1.1, 2.2])
    step = 1e-5

    def evaluate(r, t):
        grid = SphericalGrid(theta=np.rad2deg(t), phi=np.zeros_like(t))
        return np.asarray(
            gap_shell_current_field_operator(solid, grid, r, edges)(xp.asarray(coefficients))
        )

    centre = evaluate(radii, theta)
    radial_plus, radial_minus = evaluate(radii + step, theta), evaluate(radii - step, theta)
    theta_plus, theta_minus = evaluate(radii, theta + step), evaluate(radii, theta - step)
    curl_phi = (
        ((radii + step) * radial_plus[1] - (radii - step) * radial_minus[1]) / (2 * step)
        - (theta_plus[0] - theta_minus[0]) / (2 * step)
    ) / radii
    divergence = ((radii + step) ** 2 * radial_plus[0] - (radii - step) ** 2 * radial_minus[0]) / (
        2 * step * radii**2
    ) + (np.sin(theta + step) * theta_plus[1] - np.sin(theta - step) * theta_minus[1]) / (
        2 * step * radii * np.sin(theta)
    )
    harmonic = np.polynomial.Legendre.basis(degree)
    current_phi = -cell_current * np.sin(theta) * harmonic.deriv()(np.cos(theta))
    np.testing.assert_allclose(curl_phi, MU0 * current_phi, rtol=2e-9, atol=1e-16)
    np.testing.assert_allclose(divergence, 0, atol=2e-15)
    np.testing.assert_array_equal(centre[2], 0)


def test_cell_current_is_continuous_at_edges_and_has_zero_boundary_flux():
    """Volume currents give continuous B across radial cell edges."""
    xp = get_array_module()
    basis = SHBasis(max_degree=4, max_order=3)
    solid = SolidHarmonicOperators(basis)
    edges = np.array([1.0, 1.5, 2.0, 3.0])
    rng = np.random.default_rng(294)
    coefficients = xp.asarray(rng.normal(size=(3, basis.coefficient_count)))
    theta, phi = np.array([23.0, 74.0, 122.0, 157.0]), np.array([18.0, 73.0, 169.0, 244.0])
    grid = SphericalGrid(theta=theta, phi=phi)
    for boundary in edges[[0, -1]]:
        field = gap_shell_current_field_operator(solid, grid, boundary, edges)(coefficients)
        np.testing.assert_allclose(field[0], 0, atol=1e-20)
    for radius in edges[1:-1]:
        before = gap_shell_current_field_operator(solid, grid, radius - 1e-8, edges)(coefficients)
        after = gap_shell_current_field_operator(solid, grid, radius + 1e-8, edges)(coefficients)
        np.testing.assert_allclose(before, after, rtol=2e-6, atol=1e-13)


def test_subdividing_constant_current_cells_does_not_change_the_field():
    """Exact cell kernels are additive even across evaluation radii."""
    xp = get_array_module()
    basis = SHBasis(max_degree=5, max_order=3)
    solid = SolidHarmonicOperators(basis)
    grid = SphericalGrid(theta=[21, 57, 91, 124], phi=[75, 137, 220, 318])
    radii = [1.13, 1.37, 1.79, 2.56]
    coefficients = xp.asarray(np.random.default_rng(74).normal(size=(1, basis.coefficient_count)))
    coarse = gap_shell_current_field_operator(solid, grid, radii, [1, 3])(coefficients)
    refined = gap_shell_current_field_operator(solid, grid, radii, np.linspace(1, 3, 19))(
        xp.broadcast_to(coefficients, (18, basis.coefficient_count))
    )
    np.testing.assert_allclose(coarse, refined, rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("edge_count, degree", [(2, 1), (3, 2), (4, 3), (7, 3)])
def test_radial_flux_interpolation_has_exact_ampere_current(edge_count, degree):
    """Polynomial r²jr in 1/r gives an independently known full curl."""
    xp = get_array_module()
    basis = SHBasis(max_degree=1, max_order=0)
    solid = SolidHarmonicOperators(basis)
    edges = np.linspace(1, 3, edge_count)
    flux = np.polynomial.Polynomial([0.8, -0.2, 0.11, -0.04][: degree + 1])
    current = xp.asarray((flux(1 / edges) / edges**2)[:, None])
    radii = np.array([1, 1.24, 1.5, 2.4, 3.0])
    theta = np.deg2rad([17, 37, 80, 119, 153])
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.zeros_like(theta))
    operator = gap_radial_current_field_operator(solid, grid, radii, edges)
    field = np.asarray(operator(current))
    expected = MU0 * flux(1 / radii) / radii * np.sin(theta) / 2
    np.testing.assert_array_equal(field[:2], 0)
    np.testing.assert_allclose(field[2], expected, rtol=3e-14)
    indices, weights, derivative = _radial_flux_weights(xp.asarray(radii), xp.asarray(edges))
    sampled = current[indices, 0]
    np.testing.assert_allclose(xp.sum(weights * sampled, axis=0), flux(1 / radii), rtol=3e-14)
    np.testing.assert_allclose(
        xp.sum(derivative * sampled, axis=0), -flux.deriv()(1 / radii) / radii**2, rtol=2e-13
    )
    # Independently differentiate the field away from cell edges.
    radii, theta, step = radii[[1, 3]], theta[[1, 3]], 1e-5

    def evaluate(r, t):
        grid = SphericalGrid(theta=np.rad2deg(t), phi=np.zeros_like(t))
        return np.asarray(gap_radial_current_field_operator(solid, grid, r, edges)(current))[2]

    curl_r = (
        np.sin(theta + step) * evaluate(radii, theta + step)
        - np.sin(theta - step) * evaluate(radii, theta - step)
    ) / (2 * step * radii * np.sin(theta))
    curl_theta = -(
        (radii + step) * evaluate(radii + step, theta)
        - (radii - step) * evaluate(radii - step, theta)
    ) / (2 * step * radii)
    jr = flux(1 / radii) / radii**2 * np.cos(theta)
    jtheta = flux.deriv()(1 / radii) * np.sin(theta) / (2 * radii**3)
    np.testing.assert_allclose(curl_r, MU0 * jr, rtol=2e-9)
    np.testing.assert_allclose(curl_theta, MU0 * jtheta, rtol=2e-9)


def test_nonaxisymmetric_radial_current_fixes_both_tangential_signs():
    """jr=sin(theta)*cos(phi)/r² gives a known toroidal vector field."""
    xp = get_array_module()
    basis = SHBasis(max_degree=1, max_order=1)
    solid = SolidHarmonicOperators(basis)
    edges = np.array([1.0, 1.4, 3.0])
    current = np.zeros((edges.size, basis.coefficient_count))
    current[:, np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]] = edges**-2
    theta, phi = np.deg2rad([19, 81, 158]), np.deg2rad([32, 126, 284])
    radii = np.array([1.15, 1.9, 2.8])
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    field = gap_radial_current_field_operator(solid, grid, radii, edges)(xp.asarray(current))
    expected = np.array(
        [
            np.zeros_like(radii),
            -MU0 * np.sin(phi) / (2 * radii),
            -MU0 * np.cos(theta) * np.cos(phi) / (2 * radii),
        ]
    )
    np.testing.assert_allclose(field, expected, rtol=2e-14, atol=1e-21)


def test_dipole_field_aligned_current_is_exact_between_radial_edges():
    """Constant alpha needs no radial refinement to align its curl."""
    xp = get_array_module()
    basis = SHBasis(max_degree=1, max_order=0)
    solid = SolidHarmonicOperators(basis)
    theta = np.deg2rad(np.linspace(20, 160, 19))
    radii = np.linspace(1.13, 2.87, theta.size)
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.zeros_like(theta))
    alpha_M = 0.73
    exact = MU0 * alpha_M * np.sin(theta) / radii**2
    for count in (1, 3, 17):
        edges = np.geomspace(1, 3, count + 1)
        jr = xp.asarray((2 * alpha_M / edges**3)[:, None])
        field = gap_radial_current_field_operator(solid, grid, radii, edges)(jr)
        np.testing.assert_allclose(field[2], exact, rtol=3e-14)


@pytest.mark.parametrize("power", [2, 3])
def test_modal_energy_matches_analytic_radial_current(power):
    """Integrate analytic radial and dipole-current field energies."""
    xp = get_array_module()
    basis, amplitude = SHBasis(1, 0), 0.73
    edges = xp.asarray([1.0, 1.4, 2.1, 3.0])
    jr = as_linear_map(
        (amplitude / edges**power)[:, None, None], input_shape=(1,), output_shape=(4, 1)
    )
    jdf = as_linear_map(xp.zeros((3, 1, 1)), input_shape=(1,), output_shape=(3, 1))
    metric = gap_current_energy_matrix(basis, jr, jdf, edges, order=12)
    radial_integral = (3 - 1) if power == 2 else (1 - 1 / 3)
    expected = MU0 * amplitude**2 * radial_integral * 2 * np.pi / 3
    np.testing.assert_allclose(metric, [[expected]], rtol=2e-14)


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("poloidal_only", [False, True])
def test_modal_energy_matches_independent_volume_quadrature(normalized, poloidal_only):
    """Retain all SH components, cross terms and normalizations."""
    xp = get_array_module()
    basis = SHBasis(4, 3, schmidt_quasi_normalized=normalized)
    solid, grid = SolidHarmonicOperators(basis), gauss_legendre_grid(6)
    edges = np.array([1.0, 1.4, 2.1, 3.0])
    rng = np.random.default_rng(342)
    maps = []
    for count in (4, 3):
        shape = (count, basis.coefficient_count)
        coefficients = rng.normal(size=shape + (2,)) + 1j * rng.normal(size=shape + (2,))
        maps.append(as_linear_map(xp.asarray(coefficients), input_shape=(2,), output_shape=shape))
    jr, jdf = maps
    metric = gap_current_energy_matrix(basis, None if poloidal_only else jr, jdf, edges, order=4)
    expected = np.zeros((2, 2), dtype=complex)
    nodes, weights = roots_legendre(4)
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        for node, weight in zip(nodes, weights, strict=True):
            radius = (upper + lower + (upper - lower) * node) / 2
            operator = gap_shell_current_field_operator(solid, grid, radius, edges) @ jdf
            if not poloidal_only:
                operator += gap_radial_current_field_operator(solid, grid, radius, edges) @ jr
            field = operator.to_array()
            expected += (
                radius**2
                * (upper - lower)
                * weight
                / (2 * MU0)
                * np.einsum("cpi,p,cpj->ij", field.conj(), grid.area_weights, field)
            )
    np.testing.assert_allclose(metric, expected, rtol=3e-13, atol=1e-20)


@pytest.mark.parametrize("kind", ["shell", "boundary", "radial"])
@pytest.mark.parametrize("radii", [1.31, [1, 1.31, 1.31, 3]])
def test_gap_operators_preserve_batches_adjoint_and_materialization(kind, radii):
    """Portable maps agree with adjoints and explicit matrices."""
    xp = get_array_module()
    basis = SHBasis(max_degree=3, max_order=2)
    solid = SolidHarmonicOperators(basis)
    grid = SphericalGrid(theta=[17, 49, 121, 164], phi=[22, 113, 274, 341])
    # Repeated radii exercise reuse and adjoint accumulation, not only
    # the easier one-kernel-per-point case.
    edges = [1, 1.5, 2, 2.5, 3]
    if kind == "shell":
        operator = gap_shell_current_field_operator(solid, grid, radii, edges)
    elif kind == "boundary":
        operator = gap_boundary_field_operator(solid, grid, radii, inner_radius=1, outer_radius=3)
    else:
        operator = gap_radial_current_field_operator(solid, grid, radii, edges)
    assert operator.materialized_matrix is None
    rng = np.random.default_rng(794)
    values = xp.asarray(
        rng.normal(size=operator.input_shape + (2, 3))
        + 1j * rng.normal(size=operator.input_shape + (2, 3))
    )
    dual = xp.asarray(
        rng.normal(size=operator.output_shape + (2, 3))
        + 1j * rng.normal(size=operator.output_shape + (2, 3))
    )
    result, adjoint = operator(values), operator.adjoint()(dual)
    assert result.shape == (3, grid.size, 2, 3)
    np.testing.assert_allclose(
        np.vdot(result, dual), np.vdot(values, adjoint), rtol=1e-13, atol=1e-16
    )
    if get_backend() == "jax":
        import jax

        np.testing.assert_allclose(jax.jit(operator)(values), result, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(
            jax.jit(operator.adjoint())(dual), adjoint, rtol=1e-13, atol=1e-15
        )
    matrix = operator.to_matrix()
    expected = (matrix @ values.reshape(operator.shape[1], -1)).reshape(result.shape)
    np.testing.assert_allclose(expected, result, rtol=2e-13, atol=1e-15)
    np.testing.assert_allclose(operator(values), result, rtol=2e-13, atol=1e-15)
    np.testing.assert_allclose(operator.adjoint()(dual), adjoint, rtol=2e-13, atol=1e-15)


def test_high_degree_inactive_shells_do_not_overflow():
    """Neither branch raises unphysical radius ratios to high powers."""
    xp = get_array_module()
    basis = SHBasis(max_degree=180, max_order=0)
    solid = SolidHarmonicOperators(basis)
    grid = SphericalGrid(theta=[20, 74, 151], phi=[0, 0, 0])
    edges = np.geomspace(1e6, 1e9, 8)
    with np.errstate(over="raise", invalid="raise"):
        operator = gap_shell_current_field_operator(solid, grid, [1e6, 1e7, 1e9], edges)
        result = operator(xp.ones(operator.input_shape))
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "factory", [gap_shell_current_field_operator, gap_radial_current_field_operator]
)
@pytest.mark.parametrize(
    ("radii", "edges", "message"),
    [
        (2, [1], "at least two"),
        (2, [[1, 3]], "one-dimensional"),
        (2, [1, 1, 3], "increasing"),
        (2, [-1, 3], "positive"),
        (2, [1, np.inf], "finite"),
        (np.nan, [1, 3], "finite"),
        (0, [1, 3], "positive"),
        (4, [1, 3], "between"),
        ([1, 2, 3], [1, 3], "match"),
    ],
)
def test_invalid_gap_coordinates_fail_at_construction(factory, radii, edges, message):
    """Invalid geometry fails before any field evaluation."""
    basis = SHBasis(max_degree=2, max_order=0)
    solid = SolidHarmonicOperators(basis)
    grid = SphericalGrid(theta=[20, 160], phi=[0, 0])
    with pytest.raises(ValueError, match=message):
        factory(solid, grid, radii, edges)


def test_monopole_basis_is_rejected():
    """The no-monopole magnetic reconstruction is explicit."""
    solid = SolidHarmonicOperators(SHBasis(max_degree=2, max_order=0, mean_free=False))
    grid = SphericalGrid(theta=[30], phi=[0])
    with pytest.raises(ValueError, match="mean-free"):
        gap_boundary_field_operator(solid, grid, 2, inner_radius=1, outer_radius=3)
