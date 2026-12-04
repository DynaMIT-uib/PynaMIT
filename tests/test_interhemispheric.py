"""Surface quadrature and finite, physical footpoint residuals."""

import numpy as np
import pytest
from kompe import GlobalCSBasis, SHBasis, SphericalGrid, SphericalTransform, gauss_legendre_grid
from kompe.constants import EARTH_RADIUS_M, MU0
from kompe.math import get_array_module

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.interhemispheric import (
    constraint_grids,
    footpoint_residual_maps,
)
from pynamit.simulation.geometry import SimulationGeometry

RADIUS = EARTH_RADIUS_M + 110e3


def test_full_vector_resistance_has_the_correct_perpendicular_metric():
    """R.T R = (etaP² + etaH²)(I - bb.T), including Br=0."""
    from pynamit.simulation.electrodynamics.ionospheric_closure import (
        perpendicular_resistance_tensor,
        wind_to_vector_E_tensor,
    )

    xp = get_array_module()
    rng = np.random.default_rng(68)
    b = rng.normal(size=(3, 9))
    b /= np.linalg.norm(b, axis=0)
    b[:, -1] = (0.0, 1.0, 0.0)
    etaP, etaH = rng.uniform(0.01, 0.4, size=(2, 9))
    R = perpendicular_resistance_tensor(xp.asarray(etaP), xp.asarray(etaH), xp.asarray(b))
    P = np.eye(3)[:, :, None] - b[:, None] * b[None, :]
    np.testing.assert_allclose(
        np.einsum("kip,kjp->ijp", R, R), (etaP**2 + etaH**2) * P, atol=2e-16
    )
    np.testing.assert_allclose(np.einsum("ijp,jp->ip", R, b), 0, atol=2e-16)
    u = rng.normal(size=(2, 9))
    B = 4e-5 * b
    motional = wind_to_vector_E_tensor(xp.asarray(B))
    expected = -np.cross(np.vstack((np.zeros(9), u)).T, B.T).T
    np.testing.assert_allclose(np.einsum("ijp,jp->ip", motional, u), expected, atol=1e-19)


@pytest.mark.parametrize("kind", ["dipole", "kaiju_dipole", "igrf"])
def test_full_apex_electric_map_and_its_residual(kind):
    """Full E stays perpendicular and rank two at the dip equator."""
    xp = get_array_module()
    field = MainField(kind=kind, ionosphere_height_km=110)
    latitude = np.array([0.0, 1e-4, 10.0, 40.0])
    grids = [
        field.grid_from_magnetic_coordinates(
            sign * latitude, [0, 45, 135, 270], area_weights=np.ones(4)
        )
        for sign in (1, -1)
    ]
    forward = [field.apex_to_electric_field_array(grid, RADIUS) for grid in grids]
    for D, grid in zip(forward, grids, strict=True):
        singular = np.linalg.svd(np.moveaxis(D, -1, 0), compute_uv=False)
        assert np.min(singular) > 0.1
        b = field.unit_vector(grid, RADIUS)
        np.testing.assert_allclose(np.einsum("ip,ijp->jp", b, D), 0, atol=1e-14)
        vectors = field.basis_vectors(RADIUS, grid.theta, grid.phi)
        np.testing.assert_allclose(
            np.einsum("aip,bip->abp", np.asarray(vectors[:3]), np.asarray(vectors[3:])),
            np.broadcast_to(np.eye(3)[:, :, None], (3, 3, grid.size)),
            atol=2e-14,
        )
        np.testing.assert_allclose(np.cross(vectors[5], b, axis=0), 0, atol=2e-14)
    north, south = footpoint_residual_maps(*forward, np.ones(4), np.ones(4))
    invariant = xp.asarray([[1.0, -2.0, 3.0, -4.0], [2.0, 1.0, -1.0, -3.0]])
    fields = [xp.einsum("ijp,jp->ip", D, invariant) for D in forward]
    np.testing.assert_allclose(north(fields[0]) + south(fields[1]), 0, atol=1e-14)


@pytest.mark.parametrize("latitude", [0.0, 30.0, 50.0, 90.0])
def test_split_quadrature_integrates_sharp_regions(latitude):
    """The cutoff is an integration boundary, not a sampled step."""
    caps, north, south = constraint_grids(MainField(kind="dipole"), latitude, 1000)
    s = np.sin(np.deg2rad(latitude))
    for grid, expected_area in (
        (caps, 4 * np.pi * (1 - s)),
        (north, 2 * np.pi * s),
        (south, 2 * np.pi * s),
    ):
        if expected_area == 0:
            assert grid is None
        else:
            assert np.sum(grid.area_weights) == pytest.approx(expected_area, rel=1e-14)
            assert np.all(grid.theta != 90)
            mu = np.cos(np.deg2rad(grid.theta))
            if grid is caps:
                assert np.all(np.abs(mu) > s)
                expected_moment = 4 * np.pi * (1 - s**3) / 3
            else:
                assert np.all(np.abs(mu) < s)
                expected_moment = 2 * np.pi * s**3 / 3
            assert np.sum(grid.area_weights * mu**2) == pytest.approx(expected_moment, rel=1e-13)


@pytest.mark.parametrize("kind", ["dipole", "kaiju_dipole", "igrf"])
def test_forward_apex_maps_invert_away_from_the_equator(kind):
    """Synthesis and analysis must use the same field-line geometry."""
    field = MainField(kind=kind, ionosphere_height_km=110)
    grid = field.grid_from_magnetic_coordinates(
        [20.0, -20.0, 70.0], [0.0, 70.0, 130.0], area_weights=[1, 1, 1]
    )
    forward = np.asarray(field.apex_to_horizontal_array(grid, RADIUS))
    inverse = np.asarray(field.horizontal_to_apex_array(grid, RADIUS))
    np.testing.assert_allclose(
        np.einsum("abn,bcn->acn", inverse, forward),
        np.repeat(np.eye(2)[:, :, None], 3, axis=2),
        atol=2e-7,
    )
    np.testing.assert_allclose(
        field.apex_to_radial_scale(grid, RADIUS) * field.radial_to_apex_scale(grid, RADIUS),
        1,
        atol=2e-7,
    )


@pytest.mark.parametrize("components,apex_components", [(1, 1), (2, 2), (3, 2)])
def test_footpoint_residual_matches_independent_physical_least_squares(
    components, apex_components
):
    """Local elimination preserves the norm, batches and adjoint."""
    xp = get_array_module()
    rng = np.random.default_rng(53)
    north, south = rng.normal(size=(2, components, apex_components, 5))
    weights = rng.uniform(0.1, 2, size=(2, 5))
    y_north, y_south = rng.normal(size=(2, components, 5, 3))
    map_north, map_south = footpoint_residual_maps(xp.asarray(north), xp.asarray(south), *weights)
    actual = map_north(xp.asarray(y_north)) + map_south(xp.asarray(y_south))
    expected = np.empty((2 * components, 5, 3))
    for i in range(5):
        A = np.concatenate(
            (np.sqrt(weights[0, i]) * north[:, :, i], np.sqrt(weights[1, i]) * south[:, :, i])
        )
        y = np.concatenate(
            (np.sqrt(weights[0, i]) * y_north[:, i], np.sqrt(weights[1, i]) * y_south[:, i])
        )
        expected[:, i] = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    np.testing.assert_allclose(actual, expected, atol=2e-14)
    for operator, values in ((map_north, y_north), (map_south, y_south)):
        applied = operator(xp.asarray(values))
        materialized = operator.to_matrix()
        np.testing.assert_allclose(
            applied.reshape(-1, 3), materialized @ values.reshape(-1, 3), atol=1e-14
        )
        np.testing.assert_allclose(
            operator.rmatmat(expected.reshape(-1, 3)),
            np.asarray(materialized).T @ expected.reshape(-1, 3),
            atol=1e-14,
        )


def test_dip_equator_has_a_finite_physical_residual():
    """Even jr and meridional E have bounded mapping errors."""
    xp = get_array_module()
    latitude = np.array([0.0, 1e-7, 1e-3, 10.0])
    field = MainField(kind="dipole")
    north, south = (SphericalGrid(lat=sign * latitude, lon=0) for sign in (1, -1))
    areas = np.ones(latitude.size)
    for forward in (
        lambda grid: field.apex_to_radial_scale(grid, RADIUS)[None, None, :],
        lambda grid: field.apex_to_horizontal_array(grid, RADIUS),
    ):
        d_north, d_south = forward(north), forward(south)
        map_north, map_south = footpoint_residual_maps(d_north, d_south, areas, areas)
        apex_values = xp.ones((d_north.shape[1], latitude.size))
        y_north = xp.einsum("abn,bn->an", d_north, apex_values)
        y_south = xp.einsum("abn,bn->an", d_south, apex_values)
        np.testing.assert_allclose(map_north(y_north) + map_south(y_south), 0, atol=1e-14)
        bad = xp.zeros_like(y_north) + xp.asarray(np.arange(y_north.shape[0]) == 0)[:, None]
        residual = map_north(bad) + map_south(bad)
        np.testing.assert_allclose(xp.sum(residual**2, axis=0), 2, rtol=1e-12)


def test_zero_mapping_residual_does_not_bound_the_shared_current():
    """Local compatibility does not bound the shared apex current."""
    xp = get_array_module()
    field = MainField(kind="dipole")
    latitude = np.array([1e-2, 1e-4, 1e-6])
    north, south = (SphericalGrid(lat=sign * latitude, lon=0) for sign in (1, -1))
    scale_north = field.apex_to_radial_scale(north, RADIUS)
    scale_south = field.apex_to_radial_scale(south, RADIUS)
    map_north, map_south = footpoint_residual_maps(
        scale_north[None, None], scale_south[None, None], np.ones(3), np.ones(3)
    )
    fixed_current = xp.ones((1, 3))
    np.testing.assert_allclose(map_north(fixed_current) - map_south(fixed_current), 0, atol=1e-14)
    # These fixed, opposite footpoint values do not extend to a smooth
    # radial current across the equator. The eliminated apex
    # current diverges although every off-equator pair is compatible.
    apex_current = xp.abs(1 / scale_north)
    np.testing.assert_allclose(apex_current[1:] / apex_current[:-1], 100, rtol=1e-7)


def test_smooth_equatorial_currents_are_weakly_controlled_by_the_residual():
    """Even regular fields have no uniform current bound from this norm.

    T = C epsilon**(3/2) F(mu/epsilon), F(x) = x exp(-x**2/2).
    Its odd jr has zero equatorial trace and exact paired continuity.
    Normalize its low-latitude L2 current to 1e-8 A/m²: the cap and
    electric residuals still tend to zero as epsilon tends to zero.
    This continuum check does not depend on an SH truncation or solver.
    """
    xp = get_array_module()
    field = MainField(kind="dipole")
    nodes, weights = np.polynomial.legendre.leggauss(256)
    boundary = np.sin(np.deg2rad(35))
    low_mu = boundary * (nodes + 1) / 2
    nlow = low_mu.size
    cap_mu = (1 + boundary + (1 - boundary) * nodes) / 2
    low_area = xp.asarray(np.pi * boundary * weights)
    cap_area = xp.asarray(np.pi * (1 - boundary) * weights)
    north, south = (
        SphericalGrid(lat=sign * np.rad2deg(np.arcsin(low_mu)), lon=0) for sign in (1, -1)
    )
    current_north, current_south = footpoint_residual_maps(
        field.apex_to_radial_scale(north, RADIUS)[None, None, :],
        field.apex_to_radial_scale(south, RADIUS)[None, None, :],
        low_area,
        low_area,
    )
    electric_north, electric_south = footpoint_residual_maps(
        field.apex_to_electric_field_array(north, RADIUS),
        field.apex_to_electric_field_array(south, RADIUS),
        low_area,
        low_area,
    )
    mu = xp.asarray(np.concatenate((low_mu, cap_mu)))
    br = -2 * xp.asarray(low_mu) / xp.sqrt(1 + 3 * xp.asarray(low_mu) ** 2)
    bt = -xp.sqrt(1 - xp.asarray(low_mu) ** 2) / xp.sqrt(1 + 3 * xp.asarray(low_mu) ** 2)
    electric_norms = []
    for width in (0.08, 0.04, 0.02):
        x = mu / width
        T_prime = width**0.5 * (1 - x**2) * xp.exp(-(x**2) / 2)
        T_second = width**-0.5 * (x**3 - 3 * x) * xp.exp(-(x**2) / 2)
        jr = ((1 - mu**2) * T_second - 2 * mu * T_prime) / (RADIUS * MU0)
        scale = 1e-8 / xp.sqrt(2 * xp.sum(low_area * jr[:nlow] ** 2))
        jr = scale * jr
        np.testing.assert_allclose(2 * xp.sum(low_area * jr[:nlow] ** 2), 1e-16, rtol=1e-13)
        np.testing.assert_allclose(
            current_north(jr[None, :nlow]) - current_south(jr[None, :nlow]), 0, atol=1e-20
        )
        assert float(xp.sqrt(2 * xp.sum(cap_area * jr[nlow:] ** 2))) < 4e-18
        J_theta = scale * xp.sqrt(1 - mu[:nlow] ** 2) * T_prime[:nlow] / MU0
        # Full perpendicular Ohm's law for Pedersen/Hall 5/3 S.
        # The radial field must participate in the production norm.
        E_north = xp.stack(
            (-5 / 34 * br * bt * J_theta, 5 / 34 * br**2 * J_theta, -3 / 34 * br * J_theta)
        )
        E_south = E_north * xp.asarray([-1, 1, -1])[:, None]
        residual = electric_north(E_north) + electric_south(E_south)
        electric_norms.append(float(xp.linalg.norm(residual)))
    # Halving the width gives the asymptotic O(epsilon²) E residual.
    assert np.all(np.asarray(electric_norms[1:]) < 0.3 * np.asarray(electric_norms[:-1]))


@pytest.mark.parametrize("electric_weight", [1e-7, 1e-5, 1e-3])
def test_coupling_recovers_a_manufactured_regular_dipole_solution(electric_weight):
    """Recover independent T, jr, Ohm's law and mapped Phi.

    T = 1e-7 (P1 + P3/5) tesla and Phi = 20 kV P2 are smooth and
    have finite field-aligned current and radial E at the equator.
    The manufactured motional field can be supplied by bounded winds.
    Its angular Helmholtz potentials have units V/m, not volts.
    """
    from pynamit import Simulation

    xp = get_array_module()
    grid = gauss_legendre_grid(23)
    geometry = SimulationGeometry.from_bases(
        SHBasis(8, 0, mean_free=False),
        conductance_basis=SHBasis(0, 0, mean_free=False),
        model_grid=grid,
        main_field_kind="dipole",
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=35,
        area_weighted_least_squares=True,
    )
    simulation = Simulation.from_geometry(
        geometry,
        least_squares_solver="svd",
        least_squares_tolerance=1e-13,
        interhemispheric_electric_field_weight=electric_weight,
    )
    simulation.inputs.set_conductance(
        pedersen=xp.full(grid.size, 5.0), hall=xp.full(grid.size, 3.0), grid=grid
    )
    mu = xp.cos(xp.deg2rad(xp.asarray(grid.theta)))
    sin_theta = xp.sin(xp.deg2rad(xp.asarray(grid.theta)))
    br = -2 * mu / xp.sqrt(1 + 3 * mu**2)
    sheet_theta = 1e-7 / MU0 * sin_theta * (0.7 + 1.5 * mu**2)
    jr = -1e-7 / (geometry.RI * MU0) * (2 * mu + 1.2 * (5 * mu**3 - 3 * mu))
    E_current = xp.stack((5 / 34 * br**2 * sheet_theta, -3 / 34 * br * sheet_theta))
    E_target = xp.stack((3 * 2e4 / geometry.RI * mu * sin_theta, xp.zeros_like(mu)))
    transform = geometry.horizontal_transform
    jr_coeffs = transform.analyze_scalar(jr)
    driving_E = geometry.helmholtz_analysis_operator(E_target - E_current)
    # Manufacture the full forcing at the independent constraint nodes.
    # Projecting its rational Ohm-law factors first would change it.
    residual = 0
    for mapping, points in zip(
        geometry.interhemispheric_electric_field_residual_maps,
        geometry.constraint_grids[1:],
        strict=True,
    ):
        mu = xp.sin(xp.deg2rad(xp.asarray(points.lat)))
        sine = xp.sqrt(1 - mu**2)
        br, bt = -2 * mu / xp.sqrt(1 + 3 * mu**2), -sine / xp.sqrt(1 + 3 * mu**2)
        J = 1e-7 / MU0 * sine * (0.7 + 1.5 * mu**2)
        E_current = xp.stack((-5 / 34 * br * bt * J, 5 / 34 * br**2 * J, -3 / 34 * br * J))
        E_target = xp.stack(
            (-3e4 / geometry.RI * sine**2, 6e4 / geometry.RI * mu * sine, xp.zeros_like(mu))
        )
        residual = residual + mapping(E_target - E_current)
    actual_E, actual_jr = simulation.response._solve_electric_closure(
        driving_E, jr_coeffs, residual
    )
    # Check off the fitting/constraint nodes, including the equator.
    query = SphericalGrid(lat=[-70, -20, -1e-3, 0, 1e-3, 20, 70], lon=0)
    evaluation = SphericalTransform(geometry.horizontal_basis, query)
    mu = xp.sin(xp.deg2rad(xp.asarray(query.lat)))
    expected_jr = -1e-7 / (geometry.RI * MU0) * (2 * mu + 1.2 * (5 * mu**3 - 3 * mu))
    expected_E = xp.stack(
        (3 * 2e4 / geometry.RI * mu * xp.cos(xp.deg2rad(xp.asarray(query.lat))), xp.zeros_like(mu))
    )
    np.testing.assert_allclose(
        evaluation.synthesize_scalar(actual_jr), expected_jr, rtol=1e-10, atol=1e-19
    )
    np.testing.assert_allclose(
        evaluation.synthesize_helmholtz(actual_E), expected_E, rtol=1e-10, atol=1e-14
    )


@pytest.mark.parametrize("kind", ["kaiju_dipole", "igrf"])
def test_magnetic_quadrature_covers_the_geographic_sphere(kind):
    """Include the non-dipolar area Jacobian and conjugate mapping."""
    field = MainField(kind=kind, ionosphere_height_km=110)
    grids = constraint_grids(field, 50, 8000)
    total_area = sum(np.sum(grid.area_weights) for grid in grids)
    assert total_area == pytest.approx(4 * np.pi, rel=3e-5)
    second_moment = sum(
        np.sum(grid.area_weights * np.cos(np.deg2rad(grid.theta)) ** 2) for grid in grids
    )
    assert second_moment == pytest.approx(4 * np.pi / 3, rel=3e-5)
    _, north, south = grids
    theta, phi = field.conjugate_coordinates(RADIUS, north.theta, north.phi)
    np.testing.assert_allclose(theta, south.theta, atol=1e-3)
    longitude_error = (phi - south.phi + 180) % 360 - 180
    np.testing.assert_allclose(longitude_error, 0, atol=1e-3)


@pytest.mark.parametrize("latitude", [0.0, 35.0, 90.0])
@pytest.mark.parametrize("kind", ["dipole", "kaiju_dipole", "igrf"])
def test_prescribed_current_only_populates_cap_rhs(latitude, kind):
    """Even low-latitude input must not drive current mismatch."""
    xp = get_array_module()
    geometry = SimulationGeometry.from_bases(
        SHBasis(4, 2, mean_free=False),
        model_grid=gauss_legendre_grid(11),
        main_field_kind=kind,
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=latitude,
    )
    basis = geometry.horizontal_basis
    values = xp.asarray((basis.n == 2) & (basis.m == 0), dtype=float)
    values = xp.stack((values, -2 * values), axis=1)
    prescribed = geometry.prescribed_radial_current_operator
    actual = prescribed(values).reshape(-1, 2)
    caps = geometry.constraint_grids[0]
    expected = np.zeros((geometry.radial_current_constraint_operator.shape[0], 2))
    if caps is not None:
        mu = np.cos(np.deg2rad(caps.theta))
        expected[: caps.size] = (np.sqrt(caps.area_weights) * (3 * mu**2 - 1) / 2)[:, None] * [
            1,
            -2,
        ]
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    materialized = prescribed.to_matrix()
    np.testing.assert_allclose(materialized @ values, actual, atol=1e-14)
    probe = xp.linspace(-1, 1, actual.size).reshape(actual.shape)
    np.testing.assert_allclose(prescribed.rmatmat(probe), materialized.T @ probe, atol=1e-14)


def test_low_latitude_current_input_cannot_drive_the_coupled_response():
    """An input supported away from the caps supplies no forcing."""
    from pynamit import Simulation

    xp = get_array_module()
    basis = GlobalCSBasis(6)
    grid = basis.native_grid
    geometry = SimulationGeometry.from_bases(
        SHBasis(3, 2, mean_free=False),
        horizontal_basis=basis,
        model_grid=grid,
        main_field_kind="dipole",
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=50,
        area_weighted_least_squares=True,
    )
    simulation = Simulation.from_geometry(geometry, least_squares_solver="svd")
    simulation.inputs.set_conductance(
        pedersen=xp.full(grid.size, 5.0), hall=xp.full(grid.size, 3.0), grid=grid
    )
    # Mean-free non-conjugate input wholly inside the coupled region.
    current = np.zeros(grid.size)
    low = (grid.lat > 0) & (grid.lat < 20)
    current[low] = np.sin(np.deg2rad(grid.phi[low]))
    current[low] -= np.average(current[low], weights=grid.area_weights[low])
    current = xp.asarray(current * 1e-6)
    assert np.linalg.norm(geometry.radial_current_constraint_operator(current)) > 1e-7
    np.testing.assert_allclose(geometry.prescribed_radial_current_operator(current), 0, atol=1e-20)
    E, jr = simulation.response.solve_noninductive_response(boundary_jr=current)
    np.testing.assert_allclose(E, 0, atol=1e-18)
    np.testing.assert_allclose(jr, 0, atol=1e-20)
    np.testing.assert_allclose(
        simulation.response.boundary_jr_to_toroidal_potential_operator(current), 0, atol=1e-18
    )


@pytest.mark.parametrize("max_degree", [2, 4, 6])
@pytest.mark.parametrize("area_weighted_projection", [False, True])
def test_constraint_norm_converges_independently_of_sh_degree(
    max_degree, area_weighted_projection
):
    """Coupled area quadrature is independent of E-projection policy."""
    energies = []
    for sampling_degree in (7, 15, 31):
        geometry = SimulationGeometry.from_bases(
            SHBasis(max_degree, 0, mean_free=False),
            model_grid=gauss_legendre_grid(sampling_degree),
            main_field_kind="dipole",
            enable_pfac_coupling=False,
            enable_interhemispheric_coupling=True,
            area_weighted_least_squares=area_weighted_projection,
        )
        basis = geometry.horizontal_basis
        coefficients = (basis.n == 2).astype(float)
        residual = geometry.radial_current_constraint_operator(
            get_array_module().asarray(coefficients)
        )
        energies.append(float(np.sum(np.asarray(residual) ** 2)))
    # Both caps and the even paired residual integrate the same P2².
    exact = 4 * np.pi / 5
    assert abs(energies[0] - exact) < 2e-4
    np.testing.assert_allclose(energies[1:], exact, rtol=2e-13)


@pytest.mark.parametrize("kind", ["dipole", "igrf"])
def test_coupled_induction_converges_with_quadrature(kind):
    """Refining quadrature converges the complete coupled response."""
    from pynamit import Simulation
    from pynamit.simulation.electrodynamics.induction import induced_Br_time_derivative

    xp = get_array_module()
    rates = []
    # Aligning Apex gradients with IGRF exposes narrow variations near
    # its true dip equator. Resolve the constraint quadrature without
    # needlessly increasing the already converged product quadrature.
    degrees = (7, 15, 31, 63) if kind == "dipole" else (63, 127, 255, 511)
    for degree in degrees:
        geometry = SimulationGeometry.from_bases(
            SHBasis(3, 2, mean_free=False),
            model_grid=gauss_legendre_grid(degree if kind == "dipole" else 31),
            main_field_kind=kind,
            enable_pfac_coupling=False,
            enable_interhemispheric_coupling=True,
            area_weighted_least_squares=True,
        )
        if kind == "igrf":
            geometry.constraint_grids = constraint_grids(
                geometry.main_field,
                geometry.interhemispheric_coupling_latitude,
                (degree + 1) * (2 * degree + 1),
            )
        simulation = Simulation.from_geometry(geometry)
        grid = geometry.model_grid
        simulation.inputs.set_conductance(
            pedersen=xp.full(grid.size, 5.0), hall=xp.full(grid.size, 3.0), grid=grid
        )
        rates.append(
            np.asarray(
                induced_Br_time_derivative(
                    simulation.response,
                    xp.linspace(1e-9, 2e-9, geometry.poloidal_basis.coefficient_count),
                    xp.zeros((2, geometry.horizontal_basis.coefficient_count)),
                )
            )
        )
    errors = [np.linalg.norm(rate - rates[-1]) / np.linalg.norm(rates[-1]) for rate in rates[:-1]]
    assert errors[1] < 0.1 * errors[0]
    assert errors[2] < 0.1 * errors[1]
    assert errors[2] < 1e-6


@pytest.mark.parametrize("latitude", [0.0, 50.0, 90.0])
@pytest.mark.parametrize("pfac", [False, True])
def test_coupled_evolution_and_empty_constraint_regions(latitude, pfac, monkeypatch):
    """Exercise GL evolution, PFAC and empty constraint regions."""
    from pynamit import Simulation

    # PFAC tracing needs a hemisphere at a dipole apex. Without PFAC,
    # also exercise a model grid with an exact equatorial ring.
    grid = gauss_legendre_grid(7 if pfac else 8)
    assert bool(np.any(grid.theta == 90)) == (not pfac)
    geometry = SimulationGeometry.from_bases(
        SHBasis(2, 1, mean_free=False),
        model_grid=grid,
        enable_pfac_coupling=pfac,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=latitude,
        area_weighted_least_squares=True,
    )

    def forbidden_inverse(*args):
        pytest.fail("Evolution must not use the singular apex inverses.")

    monkeypatch.setattr(geometry.main_field, "horizontal_to_apex_array", forbidden_inverse)
    monkeypatch.setattr(geometry.main_field, "radial_to_apex_scale", forbidden_inverse)
    simulation = Simulation.from_geometry(geometry, integrator="exponential")
    xp = get_array_module()
    simulation.inputs.set_conductance(
        pedersen=xp.full(grid.size, 5.0), hall=xp.full(grid.size, 3.0), grid=grid
    )
    simulation.set_state(xp.linspace(1e-9, 2e-9, geometry.poloidal_basis.coefficient_count))
    simulation.evolve_to_time(0.1, output_times=[], quiet=True)
    assert bool(xp.all(xp.isfinite(simulation.induced_Br)))


def test_full_vector_closure_converges_to_regular_axisymmetric_steady_solution():
    """Refine a smooth confined wind against analytic E and jr.

    All latitude rules are independent of each other. One longitude
    suffices because the basis and forcing are exactly axisymmetric.
    There is no current prior, equatorial shift, or iterative cutoff.
    """
    from pynamit import Simulation
    from pynamit.simulation.electrodynamics.induction import equilibrium_induced_Br

    def grid(mu, weights):
        return SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=0, area_weights=weights)

    def envelope(mu):
        x = mu / 0.5
        inside = np.abs(x) < 1
        chi, derivative = np.zeros_like(mu), np.zeros_like(mu)
        chi[inside] = np.exp(1 - 1 / (1 - x[inside] ** 2))
        derivative[inside] = -4 * x[inside] * chi[inside] / (1 - x[inside] ** 2) ** 2
        return chi, derivative

    field = MainField(kind="dipole")
    B0 = -float(np.asarray(field.field_components(RADIUS, 90.0, 0.0))[1])
    mu, weights = np.polynomial.legendre.leggauss(512)
    query = grid(mu, 2 * np.pi * weights)
    chi, chi_prime = envelope(mu)
    delta = np.sqrt(1 + 3 * mu**2)
    F, F_prime = 600 * delta - 750 * delta**2, 1800 * mu / delta - 4500 * mu
    exact_jr = (
        B0 / RADIUS * (((1 - mu**2) * F_prime - 2 * mu * F) * chi + (1 - mu**2) * F * chi_prime)
    )
    exact_E = np.stack(
        (200 * B0 * mu * np.sqrt(1 - mu**2) * chi * (1 - 1.2 * mu**2 / delta), np.zeros_like(mu))
    )
    errors = []
    xp = get_array_module()
    for degree in (64, 128):
        nodes, area = np.polynomial.legendre.leggauss(2 * degree + 8)
        model = grid(nodes, 2 * np.pi * area)
        geometry = SimulationGeometry.from_bases(
            SHBasis(degree, 0, mean_free=False),
            conductance_basis=SHBasis(0, 0, mean_free=False),
            model_grid=model,
            main_field_kind="dipole",
            enable_pfac_coupling=False,
            enable_interhemispheric_coupling=True,
            interhemispheric_coupling_latitude=35,
            area_weighted_least_squares=True,
        )
        x, w = np.polynomial.legendre.leggauss(160)
        edge = np.sin(np.deg2rad(35))
        cap, low = (1 + edge + (1 - edge) * x) / 2, edge * (1 + x) / 2
        geometry.constraint_grids = (
            grid(np.r_[cap, -cap], np.tile(np.pi * (1 - edge) * w, 2)),
            grid(low, np.pi * edge * w),
            grid(-low, np.pi * edge * w),
        )
        simulation = Simulation.from_geometry(
            geometry, least_squares_solver="svd", least_squares_tolerance=1e-13
        )
        simulation.inputs.set_conductance(
            pedersen=np.full(model.size, 5.0), hall=np.full(model.size, 3.0), grid=model
        )
        u = (
            np.stack(
                (
                    200 * np.sqrt(1 - nodes**2) * (1 + 0.5 * nodes),
                    (100 + 300 * nodes) * np.sqrt(1 - nodes**2),
                )
            )
            * envelope(nodes)[0]
        )
        response = simulation.response
        E0, j0 = response.solve_noninductive_response(
            u=geometry.helmholtz_analysis_operator(xp.asarray(u))
        )
        Br = equilibrium_induced_Br(response, E0)
        E_induced, j_induced = response.solve_induced_response(Br)
        # With constant resistances and aligned axisymmetry, meridional
        # and azimuthal current sectors are orthogonal in the full-E
        # norm: induced current cannot produce a toroidal response.
        np.testing.assert_allclose(j_induced, 0, atol=1e-18)
        evaluation = SphericalTransform(geometry.horizontal_basis, query)
        E = evaluation.synthesize_helmholtz(E0 + E_induced)
        jr = evaluation.synthesize_scalar(j0 + j_induced)
        errors.append(
            (
                np.sqrt(np.sum(weights * (jr - exact_jr) ** 2) / np.sum(weights * exact_jr**2)),
                np.sqrt(np.sum(weights * (E - exact_E) ** 2) / np.sum(weights * exact_E**2)),
            )
        )
    assert errors[0][0] < 0.06 and errors[0][1] < 0.003
    assert errors[1][0] < 0.015 and errors[1][1] < 0.0002
    assert np.all(np.asarray(errors[1]) < 0.3 * np.asarray(errors[0]))
