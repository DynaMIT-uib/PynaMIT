"""Connected current spaces and their magnetic reconstruction."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, get_backend, pointwise_component_map
from scipy.integrate import quad
from scipy.special import eval_jacobi, eval_legendre, roots_legendre
from scripts.tools.check_current_potential import (
    current_potential_field_operator,
    current_potential_source,
)
from scripts.tools.check_dipole_gap import boundary_quadrature

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.gap_field import (
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)


@pytest.fixture
def currents():
    """Retain both Fourier phases and independent cap polynomials."""
    return DipoleCurrentBasis(3, 2, inner_radius=1, outer_radius=2, dipole_moment=-1)


def current_quadrature(radius):
    """Integrate sampled vectors using the upper-footpoint cosine."""
    nodes, weights = roots_legendre(40)
    u, du = (nodes + 1) / 2, weights / 2
    c = np.sqrt(1 - radius / 2)
    cap_mu = np.sqrt(c**2 + radius / 2 * u**2)
    cap_area = radius / 2 * u / cap_mu * du
    mu = np.r_[-cap_mu, c * nodes, cap_mu]
    area = np.r_[cap_area, c * weights, cap_area]
    theta, phi = np.meshgrid(np.rad2deg(np.arccos(mu)), np.arange(9) * 40, indexing="ij")
    return SphericalGrid(
        theta=theta,
        phi=phi,
        area_weights=np.broadcast_to(area[:, None] * 2 * np.pi / 9, theta.shape),
    )


@pytest.mark.parametrize("degree", [6, 40])
def test_current_polynomials_are_orthonormal_in_the_declared_measures(degree):
    """Check Jacobi recurrence and polar conditioning independently."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(degree, 3, inner_radius=1, outer_radius=2, dipole_moment=1)
    nodes, weights = roots_legendre(degree + 5)
    u, du = (nodes + 1) / 2, weights / 2
    k = np.arange(degree + 1)
    cap = np.asarray(currents._polynomials(xp.asarray(nodes), cap=True))
    closed = np.asarray(currents._polynomials(xp.asarray(nodes)))
    for m in range(4):
        expected = np.column_stack(
            [np.sqrt(2 * n + m + 1) * eval_jacobi(n, m, 0, nodes) for n in k]
        )
        np.testing.assert_allclose(cap[:, m], expected, rtol=2e-11, atol=2e-11)
        gram = cap[:, m].T @ ((du * (1 - u) ** m)[:, None] * cap[:, m])
        np.testing.assert_allclose(gram, np.eye(degree + 1), rtol=3e-12, atol=3e-12)
        # The physical upper radial-current numerator has the remaining
        # bounded factor (1+u)^m; its Gram eigenvalues lie in [1,2^m].
        surface_gram = cap[:, m].T @ ((du * (1 - u**2) ** m)[:, None] * cap[:, m])
        eigenvalues = np.linalg.eigvalsh(surface_gram)
        assert eigenvalues[0] >= 1 - 3e-12
        assert eigenvalues[-1] <= 2**m + 3e-12
    np.testing.assert_allclose(closed, cap[:, 0], rtol=2e-14, atol=2e-14)
    if degree == 40:
        old = np.column_stack([eval_legendre(n, nodes) for n in k])
        old_gram = old.T @ ((du * (1 - u**2) ** 3)[:, None] * old)
        assert np.linalg.cond(old_gram) > 1e8


def test_current_coordinate_change_preserves_the_complete_polynomial_span():
    """Compare every current with an invertible old-span expansion."""
    currents = DipoleCurrentBasis(6, 3, inner_radius=1, outer_radius=2, dipole_moment=-1)
    nodes, weights = roots_legendre(16)
    k = np.arange(currents.degree + 1)
    old = np.column_stack([eval_legendre(n, nodes) for n in k])
    transforms = []
    for m in range(currents.max_order + 1):
        new = np.column_stack([np.sqrt(2 * n + m + 1) * eval_jacobi(n, m, 0, nodes) for n in k])
        transform = (2 * k + 1)[:, None] * (old.T @ ((weights / 2)[:, None] * new))
        np.testing.assert_allclose(np.tril(transform, -1), 0, atol=2e-12)
        assert np.all(np.diag(transform) > 0)  # No degree or state is discarded.
        transforms.append(transform)
    count = np.prod(currents.raw_shape)
    change = np.zeros((count, count))
    for region in range(3):
        for order, m in enumerate(abs(currents.orders)):
            start = (region * currents.orders.size + order) * k.size
            block = slice(start, start + k.size)
            change[block, block] = transforms[m if region else 0]
    theta = np.array([7, 21, 40, 68, 81, 103, 116, 142, 162, 175])
    phi = np.array([11, 39, 97, 161, 221, 281, 331, 41, 103, 247])
    radii = np.linspace(1, 2, theta.size)
    flux = np.sin(np.deg2rad(theta)) ** 2 / radii
    closed = flux > 0.5
    u = np.sqrt(np.where(closed, 1, 1 - 2 * flux))
    phase = np.where(
        currents.orders < 0,
        np.sin(np.deg2rad(phi[:, None]) * abs(currents.orders)),
        np.cos(np.deg2rad(phi[:, None]) * abs(currents.orders)),
    )
    phase *= flux[:, None] ** (abs(currents.orders) / 2)
    raw = np.zeros((theta.size,) + currents.raw_shape)
    for region, mask in enumerate((closed, ~closed & (theta < 90), ~closed & (theta > 90))):
        z = 4 * flux - 3 if region == 0 else 2 * u - 1
        polynomial = np.column_stack([eval_legendre(n, z) for n in k])
        if region:
            polynomial /= u[:, None]
        raw[:, region] = mask[:, None, None] * phase[..., None] * polynomial[:, None]
    expected = raw.reshape(theta.size, -1) @ change @ currents.embedding.to_matrix()
    actual = currents.alpha_operator(SphericalGrid(theta=theta, phi=phi), radii).to_array()
    np.testing.assert_allclose(-MU0 * actual, expected, rtol=2e-12, atol=2e-12)


def test_current_basis_preserves_connectivity_poles_and_global_balance(currents):
    """No cap conjugacy or arbitrary pole cutoff is introduced."""
    xp = get_array_module()
    theta = xp.asarray([0, 20, 160, 60, 120, 180])
    grid = SphericalGrid(theta=theta, phi=43)
    alpha = currents.alpha_operator(grid, 1).to_array()
    np.testing.assert_allclose(alpha[3] * MU0, alpha[4] * MU0, rtol=2e-14, atol=5e-15)
    assert float(xp.linalg.norm(alpha[1] - alpha[2])) > 1
    # The axis limit is independent of the arbitrary longitude label.
    poles = SphericalGrid(theta=[0, 180], phi=[117, 271])
    np.testing.assert_allclose(
        currents.alpha_operator(poles, 1).to_array(), alpha[xp.asarray([0, 5])], atol=1e-9
    )
    raw = np.zeros(currents.raw_shape)
    raw[:, np.abs(currents.orders) == 2] = 1
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.ravel()))
    np.testing.assert_array_equal(currents.current_operator(poles, 1)(coefficients), 0)
    np.testing.assert_array_equal(
        currents.toroidal_field_operator(poles, 1, quadrature_order=16)(coefficients), 0
    )
    # The same flux label at different heights has the same alpha.
    flux, radii = np.array([0.2, 0.7]), np.array([1.8, 1.2])
    lower = SphericalGrid(theta=np.rad2deg(np.arcsin(np.sqrt(flux))), phi=43)
    upper = SphericalGrid(theta=np.rad2deg(np.arcsin(np.sqrt(flux * radii))), phi=43)
    np.testing.assert_allclose(
        currents.alpha_operator(lower, 1).to_array() * MU0,
        currents.alpha_operator(upper, radii).to_array() * MU0,
        rtol=2e-14,
        atol=3e-15,
    )
    grid = current_quadrature(1)
    j = currents.current_operator(grid, 1).to_array()
    weights = xp.asarray(grid.area_weights)
    np.testing.assert_allclose(weights @ j[0] * MU0, 0, atol=3e-11)


@pytest.mark.parametrize("magnetic_order", [2, 3])
def test_current_harmonics_equal_independent_vector_quadrature(currents, magnetic_order):
    """Check both current components and all cosine/sine signs."""
    xp = get_array_module()
    basis = SHBasis(10, magnetic_order)
    radial = currents.projection_operator(basis, 1.5, component="radial", quadrature_order=24)
    horizontal = currents.projection_operator(
        basis, 1.25, component="divergence_free", quadrature_order=24
    )
    for radius, coefficients, is_radial in (
        (1.5, radial.to_array()[0], True),
        (1.25, horizontal.to_array()[0], False),
    ):
        grid = current_quadrature(radius)
        values = currents.current_operator(grid, radius).to_array()
        Y = basis.scalar_evaluation_array(grid)
        w = xp.asarray(grid.area_weights)
        norms = xp.einsum("pk,p,pk->k", Y, w, Y)
        if is_radial:
            expected = xp.einsum("pk,p,pm->km", Y, w, values[0]) / norms[:, None]
        else:
            gradient = basis.surface_gradient_array(grid)
            rotated = xp.stack((-gradient[1], gradient[0]))
            expected = xp.einsum("cpk,p,cpm->km", rotated, w, values[1:])
            expected /= (norms * xp.asarray(basis.n * (basis.n + 1)))[:, None]
        # The independent point evaluation recovers u from theta; its
        # rounding error is amplified close to the grazing endpoint.
        np.testing.assert_allclose(coefficients * MU0, expected * MU0, rtol=2e-11, atol=3e-12)


@pytest.mark.parametrize("component", ["radial", "divergence_free"])
def test_current_projection_preserves_batch_adjoint_and_materialization(currents, component):
    """Repeated Fourier gathers must scatter-add in the adjoint."""
    xp = get_array_module()
    basis = SHBasis(8, 3)  # Includes a phase absent from the current space.
    projection = currents.projection_operator(
        basis, [1.25, 1.75], component=component, quadrature_order=24
    )
    rng = np.random.default_rng(149)
    x = xp.asarray(rng.normal(size=(currents.coefficient_count, 2, 3)))
    y = xp.asarray(rng.normal(size=(2, basis.coefficient_count, 2, 3)))
    forward, adjoint = projection(x), projection.adjoint()(y)
    np.testing.assert_allclose(
        xp.sum(forward * y, axis=(0, 1)), xp.sum(x * adjoint, axis=0), rtol=3e-13, atol=1e-8
    )
    np.testing.assert_allclose(projection(x[:, 0, 0]), forward[..., 0, 0], rtol=3e-13, atol=1e-8)
    # Materializing must not change the same reusable map.
    array = projection.to_array()
    np.testing.assert_allclose(
        xp.einsum("rpk,kij->rpij", array, x), forward, rtol=3e-13, atol=1e-8
    )
    np.testing.assert_allclose(projection(x), forward, rtol=3e-13, atol=1e-8)
    np.testing.assert_allclose(projection.adjoint()(y), adjoint, rtol=3e-13, atol=1e-8)


def test_cap_df_moment_keeps_analytic_logarithmic_grazing_limit():
    """Check the degree-one cap moment against its exact primitive."""
    xp = get_array_module()
    a, R = 1.0, 2.0
    currents = DipoleCurrentBasis(0, 1, inner_radius=a, outer_radius=R, dipole_moment=-1)
    basis = SHBasis(1, 1)
    raw = np.zeros(currents.raw_shape + (4,))
    for column, (region, order) in enumerate(((1, 1), (1, -1), (2, 1), (2, -1))):
        raw[region, list(currents.orders).index(order), 0, column] = 1 / np.sqrt(2)
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, 4)))
    radii = np.array([1.1, 1.75, R * (1 - 1e-4), R * (1 - 1e-8), R * (1 - 1e-12)])
    actual = currents.projection_operator(
        basis, radii, component="divergence_free", quadrature_order=48
    )(coefficients)

    # alpha=f^0.5*phase/u and Y_11=sin(theta)*phase. Longitude
    # integration rotates cosine to negative sine and sine to cosine.
    # With rho=r/R, c²=1-rho, the remaining integral is I0-I2:
    # I0=int du/sqrt(c²+rho*u²), I2=int u² du/sqrt(c²+rho*u²).
    rho, c_squared = radii / R, (R - radii) / R
    I0 = np.arcsinh(np.sqrt(rho / c_squared)) / np.sqrt(rho)
    I2 = (1 - c_squared * I0) / (2 * rho)
    moment = 3 * a**2 / (8 * MU0 * radii**3) * rho**1.5 * np.sqrt(a / R) * (I0 - I2)
    expected = np.zeros((radii.size, basis.coefficient_count, 4))
    expected[:, 1, 1] = expected[:, 1, 3] = moment
    expected[:, 2, 0] = expected[:, 2, 2] = -moment
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-10)
    # The true moment grows without saturation as r approaches R;
    # at R itself the existing nonintegrable-trace error still applies.
    assert moment[-1] > 1.4 * moment[-2]


@pytest.mark.parametrize("component", ["radial", "divergence_free"])
def test_magnetic_refinement_resolves_closed_region_projection_products(currents, component):
    """The polynomial exactness bound prevents angular aliasing."""
    xp = get_array_module()
    basis = SHBasis(24, 2)
    raw = np.zeros(currents.raw_shape)
    raw[0] = np.random.default_rng(349).normal(size=raw[0].shape)
    values = currents.embedding.adjoint()(xp.asarray(raw.ravel()))
    radii = [1, 1.5, 2] if component == "radial" else [1.25, 1.75]
    minimum = currents.projection_operator(basis, radii, component=component, quadrature_order=1)
    refined = currents.projection_operator(basis, radii, component=component, quadrature_order=48)
    np.testing.assert_allclose(
        minimum(values) * MU0, refined(values) * MU0, rtol=3e-12, atol=2e-13
    )


def test_polynomial_refinement_retains_the_identical_current_space(currents):
    """Higher degree retains the old functions without refitting."""
    xp = get_array_module()
    finer = DipoleCurrentBasis(4, 2, inner_radius=1, outer_radius=2, dipole_moment=-1)
    injection = np.zeros((np.prod(finer.raw_shape), np.prod(currents.raw_shape)))
    columns = np.arange(injection.shape[1])
    rows = (
        np.arange(injection.shape[0]).reshape(finer.raw_shape)[..., : currents.degree + 1].ravel()
    )
    injection[rows, columns] = 1
    embedding = (
        finer.embedding.adjoint() @ as_linear_map(xp.asarray(injection)) @ currents.embedding
    )
    grid = SphericalGrid(theta=[13, 43, 77, 102, 125, 160], phi=[15, 49, 92, 110, 213, 267])
    for radius in (1, 1.4, 2):
        coarse = currents.current_operator(grid, radius).to_array()
        refined = (finer.current_operator(grid, radius) @ embedding).to_array()
        np.testing.assert_allclose(refined * MU0, coarse * MU0, rtol=3e-14, atol=1e-14)


def test_smooth_current_field_converges_to_independent_analytic_solution(currents):
    """Refine magnetic sampling for an exactly represented current."""
    xp = get_array_module()
    modes = [(0, 1), (1, 1), (-2, 0)]
    raw = np.zeros(currents.raw_shape + (len(modes),))
    nodes, weights = roots_legendre(8)
    u = (nodes + 1) / 2
    for region, (lo, hi) in enumerate(((0.5, 1), (0, 0.5), (0, 0.5))):
        for column, (m, power) in enumerate(modes):
            order = list(currents.orders).index(m)
            if region != 0:
                # Project the exact numerator u*f^power independently
                # in the declared orthonormal Jacobi measure.
                for n in range(currents.degree + 1):
                    raw[region, order, n, column] = np.sum(
                        weights
                        / 2
                        * (1 - u) ** abs(m)
                        * u
                        * (0.5 * (1 - u**2)) ** power
                        * np.sqrt(2 * n + abs(m) + 1)
                        * eval_jacobi(n, abs(m), 0, nodes)
                    )
            elif power == 0:
                raw[region, order, 0, column] = 1
            else:
                raw[region, order, :2, column] = [(hi + lo) / 2, (hi - lo) / (2 * np.sqrt(3))]
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, len(modes))))
    basis = SHBasis(9, 2)
    grid = SphericalGrid(theta=[18, 49, 83, 111, 156], phi=[13, 35, 94, 175, 250])
    radii = xp.asarray([1.12, 1.27, 1.43, 1.61, 1.82])
    expected = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        grid,
        radii,
        inner_radius=1,
        outer_radius=2,
    ).to_array()
    errors = []
    for cells in (8, 16, 32):
        edges = np.linspace(1, 2, cells + 1)
        jr = currents.projection_operator(basis, edges, component="radial", quadrature_order=16)
        jdf = currents.projection_operator(
            basis, (edges[:-1] + edges[1:]) / 2, component="divergence_free", quadrature_order=16
        )
        solid = SolidHarmonicOperators(basis)
        field = (
            gap_radial_current_field_operator(solid, grid, radii, edges) @ jr
            + gap_shell_current_field_operator(solid, grid, radii, edges) @ jdf
        )(coefficients)
        errors.append(float(xp.linalg.norm(field - expected) / xp.linalg.norm(expected)))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1e-3


def test_finite_upper_normal_current_has_no_grazing_cutoff(currents):
    """Normal current stays finite as alpha grows at grazing."""
    xp = get_array_module()
    raw = np.zeros(currents.raw_shape)
    raw[1:, 0, 0] = 1
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.ravel()))
    mu = np.r_[10.0 ** -np.arange(2, 6), -(10.0 ** -np.arange(2, 6))]
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=0)
    current = currents.current_operator(grid, 2)(coefficients)
    np.testing.assert_allclose(current[0] * MU0, np.sign(mu) / 4, rtol=3e-12)
    alpha = currents.alpha_operator(grid, 2)(coefficients)
    np.testing.assert_allclose(alpha * MU0 * abs(mu), -1, rtol=3e-11)
    with pytest.raises(ValueError, match="grazing"):
        currents.alpha_operator(SphericalGrid(theta=90, phi=0), 2)


def test_integrable_grazing_current_converges_to_exact_magnetic_field():
    """Check the square-root magnetic cusp without squaring alpha."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(0, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = xp.asarray([0.0, 1.0, 1.0])
    coefficients = currents.embedding.adjoint()(raw)
    radius = 1.5
    grid = boundary_quadrature([-1, -0.5, 0, 0.5, 1], 40, 1)
    theta = xp.deg2rad(xp.asarray(grid.theta))
    flux = xp.sin(theta) ** 2 / radius
    # I(f)=integral_0^f beta df is 1-sqrt(1-2f) in the caps,
    # and 1 on closed lines. b_phi=I/(r*sin(theta)), b_r=b_theta=0.
    cap = flux < 0.5
    integral = 1 - xp.sqrt(xp.where(cap, 1 - 2 * flux, 0))
    expected = xp.stack(
        (xp.zeros_like(theta), xp.zeros_like(theta), integral / (radius * xp.sin(theta)))
    )
    weights = xp.asarray(grid.area_weights)
    errors = []
    for degree in (16, 32, 64):
        basis = SHBasis(degree, 0)
        edges = np.array([1, radius, 2])
        jr = currents.projection_operator(basis, edges, component="radial", quadrature_order=64)
        field = (
            gap_radial_current_field_operator(SolidHarmonicOperators(basis), grid, radius, edges)
            @ jr
        )(coefficients)
        errors.append(
            float(
                xp.sqrt(xp.sum(weights * (field - expected) ** 2) / xp.sum(weights * expected**2))
            )
        )
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.01


def test_direct_toroidal_field_matches_smooth_harmonics_and_pole_limits():
    """Use jr proportional to one known degree m+1 scalar harmonic."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 3, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = np.zeros(currents.raw_shape + (currents.orders.size,))
    for column in range(currents.orders.size):
        # P0^(m,0)+P1^(m,0)=(m+2)u cancels cap 1/u exactly.
        raw[0, column, 0, column] = 1
        m = abs(currents.orders[column])
        raw[1:, column, :, column] = 1 / ((m + 2) * np.sqrt([m + 1, m + 3]))
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, currents.orders.size)))
    theta = np.array([0, 5, 37, 60, 90, 120, 145, 175, 180])
    phi = np.array([13, 37, 89, 125, 171, 233, 278, 317, 347])
    grid = SphericalGrid(theta=theta, phi=phi)
    radii = np.linspace(1, 2, grid.size)
    actual = currents.toroidal_field_operator(grid, radii, quadrature_order=32)(coefficients)
    expected = np.zeros(actual.shape)
    s, x = np.sin(np.deg2rad(theta)), np.cos(np.deg2rad(theta))
    for column, signed_m in enumerate(currents.orders):
        m = abs(signed_m)
        phase = np.sin(m * np.deg2rad(phi)) if signed_m < 0 else np.cos(m * np.deg2rad(phi))
        derivative = (
            m * np.cos(m * np.deg2rad(phi)) if signed_m < 0 else -m * np.sin(m * np.deg2rad(phi))
        )
        scale = 2 / radii ** (2 + m / 2) / ((m + 1) * (m + 2))
        expected[1, :, column] = scale * x * s ** max(m - 1, 0) * derivative
        expected[2, :, column] = -scale * (m * x**2 * s ** max(m - 1, 0) - s ** (m + 1)) * phase
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12)


def test_direct_toroidal_field_retains_the_exact_integrable_grazing_cusp():
    """Integrate the singular cap current without any SH projection."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(0, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    coefficients = currents.embedding.adjoint()(xp.asarray([0.0, 1.0, 1.0]))
    grid = SphericalGrid(theta=[0, 18, 59.99, 60, 60.01, 90, 119.99, 120.01, 162, 180], phi=0)
    radius = 1.5
    theta = np.deg2rad(grid.theta)
    u_squared = (radius - 2 + 2 * np.cos(theta) ** 2) / radius
    integral = 1 - np.sqrt(np.where(u_squared > 0, u_squared, 0))
    expected = np.zeros((3, grid.size))
    expected[2, 1:-1] = integral[1:-1] / (radius * np.sin(theta[1:-1]))
    for order in (1, 5):
        actual = currents.toroidal_field_operator(grid, radius, quadrature_order=order)(
            coefficients
        )
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)
    # The upper grazing trace itself exists although alpha does not.
    equator = currents.toroidal_field_operator(
        SphericalGrid(theta=90, phi=47), 2, quadrature_order=1
    )(coefficients)
    np.testing.assert_allclose(equator[:, 0], [0, 0, 0.5], atol=2e-15)


def test_toroidal_latitude_reuse_preserves_arbitrary_point_order_and_phases(currents):
    """Repeated (r,theta) pairs share only their latitude integrals."""
    theta = np.array([[0, 47, 47, 180], [123, 47, 0, 123], [47, 180, 90, 47 + 1e-10]])
    phi = np.array([[13, 41, 197, 279], [163, 302, 71, 19], [83, 311, 157, 41]])
    radii = np.array([[1, 1.2, 1.2, 2], [1.6, 1.7, 1, 1.6], [1.2, 2, 2, 1.2]])
    grid = SphericalGrid(theta=theta, phi=phi)
    actual = currents.toroidal_field_operator(grid, radii, quadrature_order=16).to_array()
    expected = np.concatenate(
        [
            currents.toroidal_field_operator(
                SphericalGrid(theta=colatitude, phi=longitude), radius, quadrature_order=16
            ).to_array()
            for colatitude, longitude, radius in zip(
                theta.ravel(), phi.ravel(), radii.ravel(), strict=True
            )
        ],
        axis=1,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-15)


def test_direct_toroidal_curl_recovers_singular_nonaxisymmetric_radial_current(currents):
    """Differentiate the actual field away from physical interfaces."""
    xp = get_array_module()
    theta = np.deg2rad(np.array([20, 50, 75, 100, 135, 160]))
    phi = np.deg2rad(np.array([13, 49, 87, 143, 239, 307]))
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    radius, step = 1.5, 2e-5
    values = xp.asarray(np.random.default_rng(714).normal(size=(currents.coefficient_count, 2)))
    theta_derivative = np.zeros((grid.size, 2))
    phi_derivative = np.zeros_like(theta_derivative)
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        shifted = SphericalGrid(theta=np.rad2deg(theta + offset * step), phi=np.rad2deg(phi))
        field = currents.toroidal_field_operator(shifted, radius, quadrature_order=32)(values)
        theta_derivative += weight * np.sin(theta + offset * step)[:, None] * np.asarray(field[2])
        shifted = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi + offset * step))
        field = currents.toroidal_field_operator(shifted, radius, quadrature_order=32)(values)
        phi_derivative += weight * np.asarray(field[1])
    radial_curl = (theta_derivative - phi_derivative) / (
        12 * step * radius * np.sin(theta)[:, None]
    )
    expected = MU0 * currents.current_operator(grid, radius)(values)[0]
    np.testing.assert_allclose(radial_curl, expected, rtol=5e-8, atol=2e-9)


def test_direct_toroidal_energy_matches_the_same_analytic_field():
    """Integrate the known field b_phi=sin(theta)/r² independently."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = np.zeros(currents.raw_shape)
    raw[0, 0, 0], raw[1:, 0, :] = 1, [0.5, 0.5 / np.sqrt(3)]
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.ravel()))
    metric = currents.toroidal_energy_matrix([1, 1.5, 2], radial_order=6, quadrature_order=24)
    expected = 8 * np.pi / (3 * MU0) * (1 - 1 / 2)
    np.testing.assert_allclose(coefficients @ metric @ coefficients, expected, rtol=3e-7)
    np.testing.assert_allclose(metric, metric.T, rtol=3e-14, atol=1e-10)
    assert np.linalg.eigvalsh(metric).min() > 0


def test_singular_toroidal_energy_converges_to_independent_integral():
    """Retain magnetic energy for currents without a finite L2 norm."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(0, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    coefficients = currents.embedding.adjoint()(xp.asarray([0.0, 1.0, 1.0]))

    def energy_at_radius(radius):
        # The exact field is b_phi=(1-u)/(r*sin(theta)) in each cap
        # and 1/(r*sin(theta)) on closed lines. Integrate its square,
        # not the singular current or the production field operator.
        c = np.sqrt(1 - radius / 2)
        cap = quad(
            lambda u: u * (1 - u) / ((1 + u) * np.sqrt(c**2 + radius / 2 * u**2)),
            0,
            1,
            epsabs=1e-11,
            epsrel=1e-11,
        )[0]
        return 4 * np.pi / MU0 * (np.arctanh(c) + cap)

    expected = quad(energy_at_radius, 1, 2, epsabs=1e-5, epsrel=1e-11)[0]
    errors = []
    for radial_order in (4, 8):
        metric = currents.toroidal_energy_matrix(
            np.linspace(1, 2, 5), radial_order=radial_order, quadrature_order=24
        )
        errors.append(abs(float(coefficients @ metric @ coefficients) / expected - 1))
    assert errors[1] < errors[0] / 5
    assert errors[1] < 2e-6


@pytest.mark.parametrize("kind", ["current", "toroidal"])
def test_current_maps_batch_adjoint_and_compiled_application(currents, kind):
    """Use the ordinary LinearMap API, without a new execution path."""
    xp = get_array_module()
    grid = SphericalGrid(theta=[20, 70, 125, 165], phi=[0, 30, 90, 190])
    op = (
        currents.current_operator(grid, 1.2)
        if kind == "current"
        else currents.toroidal_field_operator(grid, 1.2, quadrature_order=16)
    )
    rng = np.random.default_rng(628)
    values = xp.asarray(rng.normal(size=(currents.coefficient_count, 2, 3)))
    dual = xp.asarray(rng.normal(size=(3, grid.size, 2, 3)))
    expected = xp.einsum("cpk,kij->cpij", op.to_array(), values)
    np.testing.assert_allclose(op(values), expected, rtol=2e-14, atol=1e-8)
    np.testing.assert_allclose(
        xp.vdot(op(values), dual), xp.vdot(values, op.adjoint()(dual)), rtol=2e-14
    )
    if get_backend() == "jax":
        import jax

        np.testing.assert_allclose(jax.jit(op)(values), expected, rtol=2e-14, atol=1e-8)


def test_current_grid_shape_and_explicit_numerical_boundaries(currents):
    """Grid-shaped radii are values, not extra coefficient axes."""
    grid = SphericalGrid(theta=[[20, 50], [100, 150]], phi=[[10, 20], [30, 40]])
    radii = np.array([[1.1, 1.3], [1.6, 1.8]])
    shaped = currents.current_operator(grid, radii).to_array()
    flat = currents.current_operator(grid, radii.ravel()).to_array()
    np.testing.assert_array_equal(shaped, flat)
    with pytest.raises(ValueError, match="within the gap"):
        currents.current_operator(grid, 0)
    with pytest.raises(ValueError, match="every current longitude"):
        currents.projection_operator(SHBasis(4, 1), [1, 2], component="radial", quadrature_order=8)


def test_projection_distinguishes_integrable_radial_and_divergent_horizontal_traces(currents):
    """Do not assign a finite quadrature value to a divergent trace."""
    radial = currents.projection_operator(
        SHBasis(6, 2), 2, component="radial", quadrature_order=16
    )
    assert np.isfinite(radial.to_array()).all()
    assert radial.output_shape == (1, SHBasis(6, 2).coefficient_count)
    with pytest.raises(ValueError, match="not integrable at outer_radius"):
        currents.projection_operator(
            SHBasis(6, 2), 2, component="divergence_free", quadrature_order=16
        )
    axisymmetric = DipoleCurrentBasis(3, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    zero = axisymmetric.projection_operator(
        SHBasis(6, 0), [1, 2], component="divergence_free", quadrature_order=1
    )
    np.testing.assert_array_equal(zero.to_array(), 0)


@pytest.mark.parametrize("radii", [[], [0.9], [2.1], [np.nan]])
def test_projection_requires_physical_radii(currents, radii):
    """Reject undefined projection surfaces at the public boundary."""
    with pytest.raises(ValueError, match="Projection radii"):
        currents.projection_operator(SHBasis(4, 2), radii, component="radial", quadrature_order=8)


@pytest.mark.parametrize("field_normalization", [None, True, False])
def test_smooth_current_gap_retains_normal_traces_and_induction_work(
    currents, field_normalization, monkeypatch
):
    """Assemble the same boundary physics with the new current space."""
    xp = get_array_module()
    grid = boundary_quadrature([-1, -np.sqrt(0.5), 0, np.sqrt(0.5), 1], 16, 9)
    requested = []
    projection = currents.projection_operator

    def record_projection(*args, **kwargs):
        requested.append(kwargs["component"])
        return projection(*args, **kwargs)

    monkeypatch.setattr(currents, "projection_operator", record_projection)
    gap = DipoleGap(
        currents,
        SHBasis(8, 2),
        grid,
        np.linspace(1, 2, 9),
        current_quadrature_order=16,
        radial_quadrature_order=4,
        voltage_basis=SHBasis(4, 2),
        current_field_basis=None
        if field_normalization is None
        else SHBasis(12, 2, schmidt_quasi_normalized=field_normalization),
        include_junction_current=True,
    )
    assert gap.state_shape == (gap.basis.coefficient_count + currents.coefficient_count + 5,)
    assert requested and set(requested) == {"divergence_free"}
    assert gap.radial_current is None
    assert gap.horizontal_current.output_shape[-1] == gap.current_field_basis.coefficient_count
    state = xp.asarray(np.random.default_rng(514).normal(size=gap.state_shape))
    for radius in (1, 2):
        field = gap.field_operators(grid, radius)[0](state)
        expected = (
            gap.basis.scalar_evaluation_operator(grid)(gap.inner_Br_operator(state))
            if radius == 1
            else 0
        )
        np.testing.assert_allclose(field[0], expected, rtol=3e-13, atol=3e-13)
    boundary = gap.boundary_operators(1e-12)
    resistance = pointwise_component_map(
        xp.broadcast_to(xp.array([[0.1, -0.03], [0.03, 0.1]])[..., None], (2, 2, grid.size))
    )
    evolution = gap.evolution_operators(resistance, boundary)
    J = boundary["current_moments"](gap.outer_field(state))
    K = gap.sheet_current(state)
    dissipation = xp.sum(0.1 * xp.asarray(grid.area_weights) * K**2) + J @ xp.linalg.solve(
        boundary["admittance"].to_matrix(), J
    )
    rate = evolution["state"](state)
    np.testing.assert_allclose(
        state @ (gap.energy_metric(rate) + gap.volume_induction(rate)), -dissipation, rtol=3e-13
    )
    # A prescribed outer normal rate has its own volume-work columns;
    # retaining only the state columns would omit this physical drive.
    induction = gap.energy_metric + gap.volume_induction
    expected = (gap.outer_electric_work @ gap.outer_rate_to_E).to_matrix()
    expected -= gap.outer_cross_metric.to_matrix() + gap.outer_volume_induction.to_matrix()
    np.testing.assert_allclose(
        (induction @ gap.outer_normal_rate_operator).to_matrix(), expected, rtol=2e-11, atol=1e-7
    )
