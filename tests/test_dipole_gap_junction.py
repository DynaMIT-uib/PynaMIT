"""An evolving current sheet is distinct from finite volume alpha."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend, pointwise_component_map
from numpy.polynomial.legendre import Legendre
from scipy.linalg import eigvalsh, expm
from scipy.special import roots_legendre
from scripts.tools.check_dipole_gap import boundary_quadrature, interior_faraday_residual
from scripts.tools.check_junction_sheet import check_junction

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.dipole_junction import (
    junction_coupled_energy_matrix,
    junction_cross_energy,
    junction_current_field_operator,
    junction_energy_metric,
    junction_potential_coefficients,
)
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
)
from pynamit.simulation.electrodynamics.gap_field import gap_shell_current_field_operator
from pynamit.simulation.electrodynamics.induction import prepare_gap_evolution
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def test_junction_potential_coefficients_keep_physical_derivatives_and_field_scaling():
    """Potential scales with length; its gradient does not."""
    xp = get_array_module()
    basis = SHBasis(6, 2)
    orders = [0, 1, -1, 2, -2]
    radii = xp.asarray([1.7, 1.2, 1.7])
    options = dict(inner_radius=1.0, outer_radius=2.0, quadrature_order=24)
    potential, derivative = junction_potential_coefficients(basis, orders, radii, **options)
    assert potential.shape == (3, basis.coefficient_count, len(orders))
    np.testing.assert_array_equal(potential[0], potential[2])
    np.testing.assert_array_equal(potential[..., 0], 0)
    np.testing.assert_array_equal(derivative[..., 0], 0)
    step = 1e-5
    plus = junction_potential_coefficients(basis, orders, radii + step, **options)[0]
    minus = junction_potential_coefficients(basis, orders, radii - step, **options)[0]
    np.testing.assert_allclose((plus - minus) / (2 * step), derivative, rtol=3e-8, atol=2e-11)

    grid = SphericalGrid(theta=[32, 76, 131], phi=[17, 123, 241])
    field = junction_current_field_operator(basis, orders, grid, radii, **options).to_array()
    scalar = basis.scalar_evaluation_array(grid)
    np.testing.assert_allclose(field[0], -xp.einsum("pk,pko->po", scalar, derivative), atol=2e-15)

    scale = 6.5e6
    scaled_potential, scaled_derivative = junction_potential_coefficients(
        basis,
        orders,
        radii * scale,
        inner_radius=scale,
        outer_radius=2 * scale,
        quadrature_order=24,
    )
    np.testing.assert_allclose(scaled_potential / scale, potential, rtol=3e-13, atol=2e-15)
    np.testing.assert_allclose(scaled_derivative, derivative, rtol=3e-13, atol=2e-15)
    scaled_field = junction_current_field_operator(
        basis,
        orders,
        grid,
        radii * scale,
        inner_radius=scale,
        outer_radius=2 * scale,
        quadrature_order=24,
    ).to_array()
    np.testing.assert_allclose(scaled_field, field, rtol=3e-13, atol=2e-15)
    _, boundary_derivative = junction_potential_coefficients(basis, orders, [1.0, 2.0], **options)
    np.testing.assert_allclose(boundary_derivative, 0, atol=2e-15)
    for values in junction_potential_coefficients(basis, [0], radii, **options):
        np.testing.assert_array_equal(values, 0)


@pytest.fixture
def gap():
    """Include a separate junction mode with regular currents."""
    segments = dipole_gap_segments(
        np.linspace(0, 1, 7), [0, 360], inner_radius=6.5e6, outer_radius=13e6, dipole_moment=8e15
    )
    return DipoleGap(
        segments,
        SHBasis(8, 0),
        dipole_boundary_grid(segments, 24, 1),
        [6.5e6, 13e6],
        current_quadrature_order=24,
        radial_quadrature_order=4,
        include_junction_current=True,
    )


def _resistance(grid, etaP=0.1, etaH=0.03):
    xp = get_array_module()
    theta = xp.deg2rad(xp.asarray(grid.theta))
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction /= xp.linalg.norm(direction, axis=0)
    return pointwise_component_map(perpendicular_resistance_tensor(etaP, etaH, direction)[1:, 1:])


def test_junction_field_and_coordinates_are_not_volume_alpha(gap):
    """Retain the magnetic jump without inventing finite alpha."""
    xp = get_array_module()
    state = gap.junction_amplitude_operator.adjoint()(xp.asarray([1e-9]))
    np.testing.assert_array_equal(gap.alpha_operator(state), 0)
    np.testing.assert_array_equal(gap.inner_Br_operator(state), 0)
    np.testing.assert_array_equal(gap.outer_field(state), 0)
    a, R = gap.inner_radius, gap.outer_radius
    grid = SphericalGrid(theta=[0, 30, 70, 110, 150, 180], phi=0)
    radius = 1.4 * a
    field = gap.field_operators(grid, radius)[0](state)
    expected = np.zeros((3, grid.size))
    theta = np.deg2rad(grid.theta)
    closed = np.sin(theta) ** 2 > radius / R
    expected[2, closed] = a * 1e-9 / (radius * np.sin(theta[closed]))
    np.testing.assert_allclose(field, expected, rtol=2e-15, atol=0)

    # Ampere's jump gives a surface current in A/m, not a peak alpha.
    angle = np.arcsin(np.sqrt(radius / R))
    probe = SphericalGrid(theta=np.rad2deg([angle - 1e-7, angle + 1e-7]), phi=0)
    B = gap.field_operators(probe, radius)[0](state)
    normal = np.array([-np.sin(angle), 2 * np.cos(angle), 0])
    normal /= np.linalg.norm(normal)
    K = np.cross(normal, np.asarray(B[:, 1] - B[:, 0])) / MU0
    B0 = np.array([2 * np.cos(angle), np.sin(angle), 0])
    np.testing.assert_allclose(np.cross(K, B0), 0, atol=1e-18)
    np.testing.assert_allclose(
        np.linalg.norm(K), a * 1e-9 / (MU0 * radius * np.sin(angle)), rtol=1e-6
    )


def test_junction_energy_and_cross_terms_have_closed_integrals(gap):
    """Compare with independent elementary antiderivatives."""
    xp = get_array_module()
    a, R, M = gap.inner_radius, gap.outer_radius, gap.dipole_moment
    c = np.sqrt(1 - a / R)
    sheet = gap.junction_amplitude_operator.adjoint()(xp.ones(1))
    embedding = gap.alpha_operator.to_matrix() * MU0 * M / a**2
    uniform = embedding.T @ xp.ones(embedding.shape[0])
    scale = 4 * np.pi * a**3 / MU0
    np.testing.assert_allclose(
        sheet @ gap.energy_metric(sheet), scale * (c / (1 - c**2) - np.arctanh(c)), rtol=3e-13
    )
    np.testing.assert_allclose(
        sheet @ gap.energy_metric(uniform), 2 * scale * (np.arctanh(c) - c), rtol=3e-13
    )
    np.testing.assert_array_equal(gap.inner_Br_operator(gap.energy_metric(sheet)), 0)
    np.testing.assert_array_equal(gap.outer_cross_metric.adjoint()(sheet), 0)


def test_junction_hall_column_includes_both_footprint_delta_functions(gap):
    """The evolving sheet must supply its full distributional curl."""
    xp = get_array_module()
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    ops = gap.evolution_operators(_resistance(gap.grid), boundary)
    beta = 1e-9
    state = gap.junction_amplitude_operator.adjoint()(xp.asarray([beta]))
    actual = gap.inner_Br_operator(ops["state"](state))
    c = np.sqrt(1 - gap.inner_radius / gap.outer_radius)
    nodes, weights = roots_legendre(80)
    mu, dmu = c * nodes, c * weights
    expected = []
    for n in range(gap.basis.max_degree + 1):
        P = Legendre.basis(n)
        smooth = np.sum(dmu * 2 * P(mu) / (1 + 3 * mu**2) ** 1.5)
        jumps = -2 * c / np.sqrt(1 + 3 * c**2) * (P(c) + P(-c))
        norm = 4 * np.pi / (2 * n + 1)
        expected.append(
            2 * np.pi * 0.03 * beta / (MU0 * gap.inner_radius * norm) * (smooth + jumps)
        )
    assert abs(expected[0]) < 1e-24
    np.testing.assert_allclose(actual, expected[1:], rtol=3e-12, atol=1e-23)


def test_junction_work_and_prescribed_normal_forcing_share_the_full_state(gap):
    """Pair all forces with the same magnetic coordinates and metric."""
    xp = get_array_module()
    rng = np.random.default_rng(624)
    state = xp.asarray(rng.normal(size=gap.state_shape) * 1e-9)
    z = xp.asarray(rng.normal(size=gap.outer_to_sheet_current.input_shape) * 1e-9)
    zdot = z / 50
    forcing = xp.asarray(rng.normal(size=gap.sheet_current.output_shape) * 1e-4)
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    chi = xp.asarray(rng.normal(size=boundary["admittance"].input_shape) * 100)
    R = _resistance(gap.grid)
    ops = gap.evolution_operators(R, boundary)
    rate = (
        ops["state"](state)
        + ops["electric"](forcing)
        + ops["incoming"](chi)
        + ops["outer_normal"](z)
        + ops["outer_normal_rate"](zdot)
    )
    K = gap.sheet_current(state)
    E = R(K + gap.outer_to_sheet_current(z)) + forcing
    J = boundary["current_moments"](gap.outer_field(state))
    voltage = xp.linalg.solve(boundary["admittance"].to_matrix(), J) + chi
    work = (
        -(gap.inner_radius**2) * xp.sum(xp.asarray(gap.grid.area_weights) * xp.sum(K * E, axis=0))
        - J @ voltage
        + state @ gap.outer_electric_work(gap.outer_rate_to_E(zdot))
    )
    actual = state @ (gap.energy_metric(rate) + gap.outer_cross_metric(zdot))
    np.testing.assert_allclose(actual, work, rtol=3e-12)
    sheet = gap.junction_amplitude_operator.adjoint()(xp.ones(1))
    np.testing.assert_array_equal(boundary["current_moments"](gap.outer_field(sheet)), 0)

    values = xp.asarray(rng.normal(size=gap.state_shape + (2, 3)))
    dual = xp.asarray(rng.normal(size=gap.sheet_current.output_shape + (2, 3)))
    np.testing.assert_allclose(
        xp.vdot(gap.sheet_current(values), dual),
        xp.vdot(values, gap.sheet_current.adjoint()(dual)),
        rtol=3e-13,
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(
            jit(ops["state"])(state), ops["state"](state), rtol=3e-12, atol=1e-23
        )


def test_junction_evolution_uses_the_existing_stepper_and_restart(gap):
    """Advance and restart with the existing integrator."""
    xp = get_array_module()
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    ops = gap.evolution_operators(_resistance(gap.grid), boundary)
    state = gap.junction_amplitude_operator.adjoint()(xp.asarray([1e-9]))
    z = xp.zeros(ops["outer_normal"].input_shape)
    advance = prepare_gap_evolution(
        ops,
        xp.zeros(gap.sheet_current.output_shape),
        xp.zeros(ops["incoming"].input_shape),
        z,
        outer_Br_rate=z,
    )
    times = np.array([0, 7, 15])
    result = xp.concatenate(list(advance(state, times)), axis=-1)
    expected = np.stack(
        [expm(np.asarray(ops["state"].to_matrix()) * t) @ np.asarray(state) for t in times],
        axis=-1,
    )
    np.testing.assert_allclose(result, expected, rtol=2e-11, atol=1e-22)
    restarted = xp.concatenate(list(advance(result[:, 1], [0, 8])), axis=-1)
    np.testing.assert_allclose(restarted[:, -1], result[:, -1], rtol=2e-11, atol=1e-22)
    assert np.max(abs(np.asarray(gap.inner_Br_operator(result[:, -1])))) > 1e-12


def test_junction_interior_faraday_preserves_the_sheet_projection_residual(gap):
    """Continue full E without hiding the finite SH sheet residual."""
    xp = get_array_module()
    state = gap.junction_amplitude_operator.adjoint()(xp.asarray([1e-9]))
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    rate = gap.evolution_operators(_resistance(gap.grid), boundary)["state"](state)
    result = interior_faraday_residual(gap, state, rate, ribbon_order=32)
    assert result["relative_rms"] > 1000 * result["sheet_error_transport_relative_rms"]
    assert result["E_parallel_relative_rms"] < 1e-14
    assert result["perpendicular_relative_rms"] < 1e-7
    assert result["sheet_error_transport_relative_rms"] < 1e-7


def test_junction_history_converges_to_independent_absorbing_solution():
    """Resolve finite fields without a narrowing volume-current peak."""
    if get_backend() != "numpy":
        pytest.skip("The CPU convergence study complements backend-neutral identities.")
    c = np.sqrt(0.5)
    grid = boundary_quadrature([-1, -c, 0, c, 1], 128, 1)
    errors = []
    for degree, patches in ((16, 6), (32, 12)):
        result, _, _ = check_junction(degree, patches, etaH=0, order=48, output_grid=grid)
        errors.append(
            np.asarray(
                [result["exact_relative_error"]["junction_sheet"][name] for name in ("K", "E")]
            )
        )
        original = np.asarray(
            [result["exact_relative_error"]["original"][name] for name in ("K", "E")]
        )
        # The jump develops during the trajectory; its benefit is
        # largest late, not immediately after the smooth initial state.
        assert np.all(errors[-1] < 0.2 * original)
        assert np.all(errors[-1][:, -1] < 0.02 * original[:, -1])
    assert np.all(errors[1] < errors[0])
    assert np.max(errors[1]) < 0.005


def test_longitude_dependent_junction_uses_the_same_energy_and_boundary_state(gap):
    """All Fourier sheets have energy, but no scalar upper FAC."""
    xp = get_array_module()
    segments = dipole_gap_segments(
        np.linspace(0, 1, 5),
        np.linspace(0, 360, 4),
        inner_radius=gap.inner_radius,
        outer_radius=gap.outer_radius,
        dipole_moment=gap.dipole_moment,
    )
    gap = DipoleGap(
        segments,
        SHBasis(8, 1),
        dipole_boundary_grid(segments, 12, 5),
        np.linspace(gap.inner_radius, gap.outer_radius, 5),
        current_quadrature_order=16,
        radial_quadrature_order=6,
        include_junction_current=True,
    )
    np.testing.assert_array_equal(gap.junction_orders, [0, 1, -1])
    sheets = gap.junction_amplitude_operator.adjoint()(xp.eye(3))
    np.testing.assert_array_equal(gap.alpha_operator(sheets), 0)
    np.testing.assert_array_equal(gap.inner_Br_operator(sheets), 0)
    assert float(xp.min(xp.linalg.eigvalsh(gap.energy_metric.to_matrix()))) > 0
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    assert float(xp.max(xp.abs(gap.outer_field(sheets)[1:, :, 1:]))) > 0.1
    current = boundary["current_moments"](gap.outer_field(sheets))
    np.testing.assert_allclose(MU0 / gap.outer_radius * current, 0, atol=2e-14)

    resistance = _resistance(gap.grid)
    ops = gap.evolution_operators(resistance, boundary)
    state = xp.asarray(np.random.default_rng(441).normal(size=gap.state_shape) * 1e-9)
    K = gap.sheet_current(state)
    J = boundary["current_moments"](gap.outer_field(state))
    dissipation = gap.inner_radius**2 * xp.sum(
        xp.asarray(gap.grid.area_weights) * xp.sum(K * resistance(K), axis=0)
    ) + J @ xp.linalg.solve(boundary["admittance"].to_matrix(), J)
    np.testing.assert_allclose(
        state @ gap.energy_metric(ops["state"](state)), -dissipation, rtol=2e-12
    )
    assert float(dissipation) > 0


def test_junction_energy_converges_without_a_sheet_width():
    """Refine auxiliary energy harmonics without a sheet width."""
    if get_backend() != "numpy":
        pytest.skip("CPU refinement study; assembled evolution is checked on both backends.")
    metrics = []
    for degree, order in ((8, 24), (16, 24), (32, 24), (32, 40)):
        metric = (
            junction_energy_metric(
                SHBasis(degree, 2),
                [0, 1, -1, 2, -2],
                inner_radius=1,
                outer_radius=2,
                quadrature_order=order,
            ).to_matrix()
            * MU0
        )
        np.testing.assert_array_equal(metric, np.diag(np.diag(metric)))
        np.testing.assert_array_equal(metric[1, 1], metric[2, 2])
        np.testing.assert_array_equal(metric[3, 3], metric[4, 4])
        metrics.append(np.diag(metric))
    c = np.sqrt(0.5)
    np.testing.assert_allclose(
        np.asarray(metrics)[:, 0], 4 * np.pi * (c / (1 - c**2) - np.arctanh(c)), rtol=2e-13
    )
    # Orthogonal poloidal modes add positive energy to the exact
    # toroidal field as the auxiliary expansion is refined.
    assert np.all(metrics[2][1:] > metrics[1][1:])
    assert np.all(metrics[1][1:] > metrics[0][1:])
    np.testing.assert_allclose(metrics[2], metrics[3], rtol=2e-11)
    assert np.max(abs(metrics[2] / metrics[1] - 1)) < 0.0003


def test_junction_energy_matches_volume_integral_of_the_evaluated_field():
    """Integrate B.B directly, independently of the energy identity."""
    xp = get_array_module()
    basis, orders = SHBasis(8, 2), [0, 1, -1, 2, -2]
    a, R, order = 1.0, 2.0, 24
    nodes, weights = roots_legendre(order)
    c = np.sqrt(1 - a / R) * (nodes + 1) / 2
    dc = np.sqrt(1 - a / R) * weights / 2
    radii = R * (1 - c**2)
    edges = np.stack((-np.ones_like(c), -c, c, np.ones_like(c)), axis=1)
    lower, upper = edges[:, :-1], edges[:, 1:]
    mu = (lower + upper)[..., None] / 2 + (upper - lower)[..., None] * nodes / 2
    dmu = (upper - lower)[..., None] * weights / 2
    longitude = np.arange(7) * 360 / 7
    theta = np.repeat(np.rad2deg(np.arccos(mu)).ravel(), longitude.size)
    phi = np.tile(longitude, mu.size)
    r = np.repeat(radii, 3 * order * longitude.size)
    volume = np.repeat((radii**2 * 2 * R * c * dc)[:, None, None] * dmu, longitude.size) * (
        2 * np.pi / longitude.size
    )
    field = junction_current_field_operator(
        basis,
        orders,
        SphericalGrid(theta=theta, phi=phi),
        xp.asarray(r),
        inner_radius=a,
        outer_radius=R,
        quadrature_order=order,
    ).to_array()
    direct = xp.einsum("cpi,p,cpj->ij", field, xp.asarray(volume), field)
    metric = (
        junction_energy_metric(
            basis, orders, inner_radius=a, outer_radius=R, quadrature_order=order
        ).to_matrix()
        * MU0
    )
    np.testing.assert_allclose(metric, direct, rtol=2e-9, atol=2e-12)


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
@pytest.mark.parametrize("normalized", [True, False], ids=["schmidt", "unnormalized"])
def test_nonaxisymmetric_coupled_energy_matches_direct_full_field_integral(normalized):
    """Integrate mixed B directly, without T/P orthogonality."""
    a, R = 1.0, 1.5
    currents = DipoleCurrentBasis(2, 1, inner_radius=a, outer_radius=R, dipole_moment=-1)
    field_basis = SHBasis(6, 1, schmidt_quasi_normalized=normalized)
    field_harmonics = SolidHarmonicOperators(field_basis)
    junction_basis, orders = SHBasis(8, 1), [0, 1, -1]
    edges = np.linspace(a, R, 5)
    source_order, radial_order = 24, 8
    horizontal = currents.projection_operator(
        field_basis,
        (edges[:-1] + edges[1:]) / 2,
        component="divergence_free",
        quadrature_order=source_order,
    )
    metric = MU0 * junction_coupled_energy_matrix(
        currents,
        field_basis,
        horizontal,
        junction_basis,
        orders,
        edges,
        quadrature_order=source_order,
        radial_order=radial_order,
    )
    # Independently sample all three components of B. Use more angular
    # nodes and longitudes than assembly, integrating cross terms rather
    # than applying spherical-harmonic or T/P orthogonality identities.
    radial_nodes, radial_weights = roots_legendre(radial_order)
    nodes, weights = roots_legendre(48)
    u, du = (nodes + 1) / 2, weights / 2
    longitude = np.arange(7) * 360 / 7
    direct = np.zeros_like(metric)
    mixtures = np.random.default_rng(971).normal(size=(metric.shape[0], 5))
    mixed_energies = np.zeros(mixtures.shape[1])
    radial_energy = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        c0, c1 = np.sqrt(1 - np.array([upper, lower]) / R)
        for c, dc in zip(
            (c0 + c1 + (c1 - c0) * radial_nodes) / 2, (c1 - c0) * radial_weights / 2, strict=True
        ):
            radius = R * (1 - c**2)
            cap_mu = np.sqrt(c**2 + radius / R * u**2)
            cap_weight = radius / R * u / cap_mu * du
            mu = np.r_[-cap_mu, c * nodes, cap_mu]
            dmu = np.r_[cap_weight, c * weights, cap_weight]
            grid = SphericalGrid(
                theta=np.repeat(np.rad2deg(np.arccos(mu)), longitude.size),
                phi=np.tile(longitude, mu.size),
            )
            volume_field = (
                currents.toroidal_field_operator(grid, radius, quadrature_order=source_order)
                + gap_shell_current_field_operator(field_harmonics, grid, radius, edges)
                @ horizontal
            ).to_array()
            sheet_field = junction_current_field_operator(
                junction_basis,
                orders,
                grid,
                radius,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=source_order,
            ).to_array()
            field = np.concatenate((volume_field, sheet_field), axis=-1)
            volume = (
                radius**2
                * 2
                * R
                * c
                * dc
                * np.repeat(dmu, longitude.size)
                * (2 * np.pi / longitude.size)
            )
            direct += np.einsum("cpi,p,cpj->ij", field, volume, field)
            mixed_field = np.einsum("cpk,ki->cpi", field, mixtures)
            mixed_energies += np.einsum("cpi,p,cpi->i", mixed_field, volume, mixed_field)
            radial_energy += np.einsum("pi,p,pi->", mixed_field[0], volume, mixed_field[0])
    assert radial_energy > 1e-3  # This must exercise the nonaxisymmetric poloidal sector.
    assert np.linalg.norm(metric - direct) < 1e-7 * np.linalg.norm(direct)
    cross = np.s_[: currents.coefficient_count, currents.coefficient_count :]
    cross_norms = np.linalg.norm(direct[cross], axis=0)
    assert np.all(cross_norms > 0.1)
    assert np.all(np.linalg.norm(metric[cross] - direct[cross], axis=0) < 1e-7 * cross_norms)
    np.testing.assert_allclose(
        np.sum(mixtures * (metric @ mixtures), axis=0), mixed_energies, rtol=1e-7
    )


def _axisymmetric_flux_energy(currents, quadrature_order):
    """Independent mu0*H/a^3 from exact flux-current antiderivatives.

    Write b_phi=a*I(f)/(r*sin(theta)), f=a*sin(theta)^2/r.
    A branch contributes 2*pi*integral (mu_I-mu_end)*I(f)^2/f^2 df.
    Integrate cap Legendre polynomials in u and closed polynomials in
    f analytically. The sheet adds one to I on closed flux tubes.
    """
    nodes, weights = roots_legendre(quadrature_order)
    fc = currents.inner_radius / currents.outer_radius
    embedding = np.asarray(currents.embedding.to_matrix())
    count = currents.degree + 1
    primitives = [(np.sqrt(2 * k + 1) * Legendre.basis(k)).integ() for k in range(count)]
    u, du = (nodes + 1) / 2, weights / 2
    f = fc * (1 - u**2)
    cap_integrals = np.column_stack([fc * (P(1) - P(2 * u - 1)) for P in primitives])
    distance = f * (1 / fc - 1) / (np.sqrt(1 - f) + u)
    volume = 2 * np.pi * distance * (2 * fc * u * du) / f**2
    metric = np.zeros((currents.coefficient_count + 1,) * 2)
    for region in (1, 2):
        raw = np.zeros((u.size, 3 * count))
        raw[:, region * count : (region + 1) * count] = cap_integrals
        values = np.column_stack((raw @ embedding, np.zeros(u.size)))
        metric += values.T @ (volume[:, None] * values)
    cmax = np.sqrt(1 - fc)
    c, dc = cmax * (nodes + 1) / 2, cmax * weights / 2
    f = 1 - c**2
    z = 2 * (f - fc) / (1 - fc) - 1
    raw = np.zeros((c.size, 3 * count))
    raw[:, :count] = np.column_stack([(1 - fc) / 2 * (P(z) - P(-1)) for P in primitives])
    raw[:, count] = 2 * fc  # Common integrated cap current by the net-current constraint.
    values = np.column_stack((raw @ embedding, np.ones(c.size)))
    # Both hemispheres of each closed line contribute to its energy.
    metric += values.T @ ((8 * np.pi * c**2 * dc / f**2)[:, None] * values)
    return metric


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_connected_current_and_sheet_energy_resolves_weak_magnetic_combinations():
    """Test positive energy and its weakest directions independently.

    High-degree finite currents nearly reproduce the sheet field.
    Separate low-order self/cross quadratures can violate their Schwarz
    inequality even when each self block is positive. Normalizing by
    the exact flux Gram exposes errors hidden by a normwise comparison.
    """
    a, R = 1.0, 9567149.7975 / 6.5e6
    currents = DipoleCurrentBasis(24, 0, inner_radius=a, outer_radius=R, dipole_moment=1)
    reference = _axisymmetric_flux_energy(currents, 128)
    np.testing.assert_allclose(
        eigvalsh(_axisymmetric_flux_energy(currents, 192), reference), 1, atol=2e-6
    )
    # This combination cancels most of the sheet field using finite
    # currents; its small positive energy is not a numerical nullspace.
    cancellation = np.r_[-np.linalg.solve(reference[:-1, :-1], reference[:-1, -1]), 1.0]
    exact_energy = cancellation @ reference @ cancellation
    assert 0 < exact_energy < 1e-4 * reference[-1, -1]
    errors, cancellation_errors = [], []
    for radial_order in (4, 8, 16):
        gap = DipoleGap(
            currents,
            SHBasis(2, 0),
            dipole_boundary_grid(currents, 64, 1),
            np.linspace(a, R, 9),
            current_field_basis=SHBasis(64, 0),
            current_quadrature_order=128,
            radial_quadrature_order=radial_order,
            include_junction_current=True,
        )
        embedding = np.concatenate(
            (
                gap.volume_current_coordinates.adjoint().to_matrix(),
                gap.junction_amplitude_operator.adjoint().to_matrix(),
            ),
            axis=1,
        )
        metric = MU0 / a**3 * (embedding.T @ gap.energy_metric(embedding))
        relative_energies = eigvalsh(metric, reference)
        assert relative_energies[0] > 0
        errors.append(np.max(abs(relative_energies - 1)))
        cancellation_errors.append(abs(cancellation @ metric @ cancellation / exact_energy - 1))
    assert errors[0] > 1e-2  # The coarse quadrature genuinely tests weak-field resolution.
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 1e-4
    assert errors[-1] < 0.1 * errors[0]
    assert np.all(np.diff(cancellation_errors) < 0)
    assert cancellation_errors[-1] < 1e-4
    assert cancellation_errors[-1] < 0.1 * cancellation_errors[0]


def test_connected_current_and_sheet_energy_matches_flux_integrals():
    """Check backend-native assembly, including nearly cancelling B."""
    xp = get_array_module()
    a, R = 1.0, 1.5
    currents = DipoleCurrentBasis(3, 0, inner_radius=a, outer_radius=R, dipole_moment=-1)
    reference = _axisymmetric_flux_energy(currents, 64)
    gap = DipoleGap(
        currents,
        SHBasis(2, 0),
        dipole_boundary_grid(currents, 16, 1),
        np.linspace(a, R, 5),
        current_quadrature_order=24,
        radial_quadrature_order=24,
        include_junction_current=True,
    )
    coordinates = np.column_stack(
        (
            np.r_[np.zeros(currents.coefficient_count), 1.0],
            np.r_[-np.linalg.solve(reference[:-1, :-1], reference[:-1, -1]), 1.0],
            np.random.default_rng(407).normal(size=currents.coefficient_count + 1),
        )
    )
    states = gap.volume_current_coordinates.adjoint()(xp.asarray(coordinates[:-1]))
    states += gap.junction_amplitude_operator.adjoint()(xp.asarray(coordinates[-1:]))
    actual = MU0 / a**3 * xp.sum(states * gap.energy_metric(states), axis=0)
    expected = np.sum(coordinates * (reference @ coordinates), axis=0)
    assert expected[1] < 0.02 * expected[0]
    np.testing.assert_allclose(actual, expected, rtol=2e-5)


def test_junction_boundary_trace_is_independent_of_other_sample_radii():
    """Mixing interior and boundary points must not change the trace."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    segments = dipole_gap_segments(
        np.linspace(0, 1, 5),
        np.linspace(0, 360, 4),
        inner_radius=a,
        outer_radius=R,
        dipole_moment=8e15,
    )
    gap = DipoleGap(
        segments,
        SHBasis(6, 1),
        dipole_boundary_grid(segments, 10, 5),
        np.linspace(a, R, 5),
        current_quadrature_order=16,
        radial_quadrature_order=6,
        include_junction_current=True,
    )
    theta, phi = np.array([60, 37, 90, 120, 72]), np.array([37, 91, 17, 43, 91])
    radii = xp.asarray([a, R, R, a, 1.3 * a])
    grid = SphericalGrid(theta=theta, phi=phi)
    states = gap.junction_amplitude_operator.adjoint()(xp.eye(3))
    mixed = gap.field_operator(grid, radii)(states)
    for i in range(grid.size):
        single = SphericalGrid(theta=[theta[i]], phi=[phi[i]])
        expected = gap.field_operator(single, radii[i])(states)
        np.testing.assert_allclose(mixed[:, i], expected[:, 0], rtol=2e-13, atol=1e-15)


def test_junction_cross_energy_pairs_the_continuous_magnetic_fields():
    """Closed integral for a solenoidal zero-normal field."""
    from kompe.math import as_linear_map

    xp = get_array_module()

    def magnetic(grid, radius):
        phi_component = xp.sin(xp.deg2rad(xp.asarray(grid.theta))) / radius**2
        values = xp.stack(
            (xp.zeros_like(phi_component), xp.zeros_like(phi_component), phi_component)
        )
        return as_linear_map(values[..., None], input_shape=(1,), output_shape=(3, grid.size))

    cross = junction_cross_energy(
        magnetic, SHBasis(6, 2), [0, 1, -1, 2, -2], [1, 1.4, 2], quadrature_order=12
    )
    c = np.sqrt(0.5)
    expected = np.array([[8 * np.pi * (np.arctanh(c) - c), 0, 0, 0, 0]])
    np.testing.assert_allclose(MU0 * cross, expected, atol=2e-13, rtol=2e-13)


def test_dipole_boundary_grid_resolves_the_exact_junction_area(gap):
    """Integrate each side of the footprint with its physical area."""
    c = np.sqrt(1 - gap.inner_radius / gap.outer_radius)
    mu = np.cos(np.deg2rad(gap.grid.theta))
    areas = np.asarray(gap.grid.area_weights)
    np.testing.assert_allclose(areas.sum(), 4 * np.pi, rtol=2e-15)
    np.testing.assert_allclose(areas[abs(mu) < c].sum(), 4 * np.pi * c, rtol=2e-15)
