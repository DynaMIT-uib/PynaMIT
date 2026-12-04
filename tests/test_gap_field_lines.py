"""Field-aligned currents through gap reconstruction and ribbon flux."""

from types import SimpleNamespace

import numpy as np
import pytest
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import EARTH_RADIUS_M, MU0
from kompe.math import get_array_module
from scripts.tools.check_current_potential import (
    current_potential_field_operator,
    current_potential_source,
)

from pynamit.geomagnetism.main_field import MainField
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.gap_field import (
    gap_boundary_field_operator,
    gap_current_projection_operators,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)
from pynamit.simulation.electrodynamics.magnetic_boundary import (
    boundary_jr_to_current_density_operator,
    boundary_jr_to_gap_Br_matrix,
)


@pytest.fixture
def dipole_gap():
    """Construct a mean-free dipole space sampled away from the apex."""
    main_field = MainField(kind="dipole", B0=3e-5)
    inner_radius = EARTH_RADIUS_M + 110e3
    outer_radius = 2 * inner_radius
    reference_grid = SphericalGrid(theta=[45], phi=[0])
    moment = float(main_field.evaluate(reference_grid, inner_radius)[0, 0]) * (
        inner_radius**3 / (2 * np.cos(np.pi / 4))
    )
    basis = SHBasis(max_degree=3, max_order=0)
    transform = SphericalTransform(basis, gauss_legendre_grid(3), area_weighted=True)
    solid = SolidHarmonicOperators(basis)
    # Two upper-boundary crossings and one closed line below RM.
    theta_cap = np.rad2deg(np.arcsin(np.sqrt(2) * np.sin(np.deg2rad(35))))
    theta_start = np.array([35, 145, 65])
    theta_end = np.array([theta_cap, 180 - theta_cap, 115])
    psi = moment * np.sin(np.deg2rad(theta_start)) ** 2 / inner_radius
    ribbon = dipole_ribbon_quadrature(
        psi, [10, 90, 210], theta_start, theta_end, dipole_moment=moment, quadrature_order=96
    )
    grid = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    return {
        "main_field": main_field,
        "basis": basis,
        "transform": transform,
        "solid": solid,
        "inner_radius": inner_radius,
        "outer_radius": outer_radius,
        "moment": moment,
        "psi": psi,
        "ribbon": ribbon,
        "grid": grid,
    }


def test_dipole_fac_to_magnetic_field_and_ribbon_flux_are_exact(dipole_gap):
    """Constant j_parallel/B0 has independently known magnetic twist."""
    xp = get_array_module()
    gap = dipole_gap
    basis, ribbon, grid = gap["basis"], gap["ribbon"], gap["grid"]
    inner_radius, outer_radius, moment = (gap["inner_radius"], gap["outer_radius"], gap["moment"])
    alpha = 0.02  # A/(T m²); j=alpha B0 on both conjugate branches.
    jr_coefficients = np.zeros(basis.coefficient_count)
    jr_coefficients[(basis.n == 1) & (basis.m == 0)] = 2 * alpha * moment / inner_radius**3
    jr_coefficients = xp.asarray(jr_coefficients)
    r, theta = ribbon["r"].ravel(), xp.deg2rad(grid.theta)
    expected_B = xp.stack(
        (xp.zeros_like(r), xp.zeros_like(r), MU0 * alpha * moment * xp.sin(theta) / r**2)
    )
    expected_flux = (
        MU0
        * alpha
        * moment
        / gap["psi"]
        * (
            np.cos(np.deg2rad(np.asarray(ribbon["endpoint_theta"][0])))
            - np.cos(np.deg2rad(np.asarray(ribbon["endpoint_theta"][1])))
        )
    )
    ribbon_map = ribbon_flux_operator(ribbon["area_weights"])
    for cell_count in (1, 4, 17):
        edges = np.linspace(inner_radius, outer_radius, cell_count + 1)
        radial_current, horizontal_current = gap_current_projection_operators(
            lambda radius: boundary_jr_to_current_density_operator(
                gap["main_field"],
                basis,
                gap["transform"].grid,
                radius,
                ionosphere_radius=inner_radius,
            ),
            gap["transform"],
            shell_edges=edges,
        )
        B = (
            gap_shell_current_field_operator(gap["solid"], grid, r, edges) @ horizontal_current
            + gap_radial_current_field_operator(gap["solid"], grid, r, edges) @ radial_current
        )
        flux_map = ribbon_map @ B
        actual_B, flux = B(jr_coefficients), flux_map(jr_coefficients)
        # r²jr is linear in 1/r: even one radial cell is exact.
        np.testing.assert_allclose(actual_B, expected_B, rtol=3e-13, atol=1e-20)
        np.testing.assert_allclose(flux[0], expected_flux, rtol=3e-13)
        np.testing.assert_allclose(flux[1], 0, atol=1e-12)

    # Precomputed flux is unchanged by materialization and dense reuse.
    lazy_flux = flux_map(jr_coefficients)
    matrix = flux_map.to_matrix()
    np.testing.assert_allclose(
        matrix @ jr_coefficients, lazy_flux.reshape(-1), rtol=2e-13, atol=1e-12
    )
    np.testing.assert_allclose(flux_map(jr_coefficients), lazy_flux, rtol=2e-13, atol=1e-12)


def test_prescribed_potential_field_contributes_to_complete_ribbon_flux(dipole_gap):
    """Both Br traces determine the uniform vertical potential field."""
    xp = get_array_module()
    gap = dipole_gap
    basis, ribbon, grid = gap["basis"], gap["ribbon"], gap["grid"]
    strength = 2e-8
    boundary_Br = np.zeros((2, basis.coefficient_count))
    boundary_Br[:, (basis.n == 1) & (basis.m == 0)] = strength
    boundary_Br = xp.asarray(boundary_Br)
    boundary_field = gap_boundary_field_operator(
        gap["solid"],
        grid,
        ribbon["r"].ravel(),
        inner_radius=gap["inner_radius"],
        outer_radius=gap["outer_radius"],
    )
    theta = xp.deg2rad(grid.theta)
    expected_B = strength * xp.stack((xp.cos(theta), -xp.sin(theta), xp.zeros_like(theta)))
    np.testing.assert_allclose(boundary_field(boundary_Br), expected_B, rtol=2e-13, atol=1e-22)
    flux = (ribbon_flux_operator(ribbon["area_weights"]) @ boundary_field)(boundary_Br)
    endpoint_theta = np.deg2rad(np.asarray(ribbon["endpoint_theta"]))
    expected_flux = (
        strength
        * (gap["moment"] / gap["psi"]) ** 2
        / 2
        * (np.sin(endpoint_theta[1]) ** 6 - np.sin(endpoint_theta[0]) ** 6)
    )
    np.testing.assert_allclose(flux[1], expected_flux, rtol=2e-13, atol=2e-7)
    np.testing.assert_allclose(flux[0], 0, atol=1e-12)

    for radius in (gap["inner_radius"], gap["outer_radius"]):
        at_boundary = gap_boundary_field_operator(
            gap["solid"],
            gap["transform"].grid,
            radius,
            inner_radius=gap["inner_radius"],
            outer_radius=gap["outer_radius"],
        )(boundary_Br)
        expected_Br = strength * np.cos(np.deg2rad(gap["transform"].grid.theta))
        np.testing.assert_allclose(at_boundary[0], expected_Br, rtol=2e-13, atol=1e-22)


def test_gap_poloidal_current_matches_existing_pfac_boundary_response():
    """Twisted radial lines connect the full field and PFAC integral."""
    xp = get_array_module()
    twist = 0.3
    inner_radius, outer_radius = 1.0, 3.0

    def evaluate(grid, radius):
        return xp.stack(
            (
                xp.full(grid.size, radius**-2),
                xp.zeros(grid.size),
                twist * xp.sin(xp.deg2rad(grid.theta)) / radius,
            )
        )

    def footpoint(*, r_dest, r, theta, phi):
        return theta, phi - np.rad2deg(twist * (r - r_dest))

    main_field = SimpleNamespace(evaluate=evaluate, map_along_field_lines=footpoint)
    source_basis = SHBasis(max_degree=1, max_order=0)
    basis = SHBasis(max_degree=2, max_order=0)
    solid = SolidHarmonicOperators(basis)
    transform = SphericalTransform(basis, gauss_legendre_grid(3), area_weighted=True)
    source = xp.ones(source_basis.coefficient_count)
    errors = []
    for cell_count in (8, 16, 32):
        edges = np.linspace(inner_radius, outer_radius, cell_count + 1)
        _, horizontal_current = gap_current_projection_operators(
            lambda radius: boundary_jr_to_current_density_operator(
                main_field, source_basis, transform.grid, radius, ionosphere_radius=inner_radius
            ),
            transform,
            shell_edges=edges,
        )
        current_B = gap_shell_current_field_operator(solid, transform.grid, inner_radius, edges)
        current_B = (current_B @ horizontal_current)(source)
        # Br at RI is zero by construction. Its tangential field must
        # equal the old effective-incident Br times the boundary load:
        # Btheta(RI) = (2n+1)/(n(n+1)) * dY/dtheta * incident_Br.
        incident = (
            boundary_jr_to_gap_Br_matrix(
                main_field,
                source_basis,
                transform,
                solid,
                ionosphere_radius=inner_radius,
                integration_radii=edges,
                boundary_radius=outer_radius,
            )
            @ source
        )
        degree = np.asarray(basis.n)
        expected = basis.surface_gradient_operator(transform.grid)(
            xp.asarray((2 * degree + 1) / (degree * (degree + 1))) * incident
        )
        errors.append(float(xp.linalg.norm(current_B[1:] - expected) / xp.linalg.norm(expected)))
        np.testing.assert_allclose(current_B[0], 0, atol=1e-21)
    assert errors[-1] < 2e-3
    assert np.all(np.asarray(errors[:-1]) / errors[1:] > 3.5)


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_pfac_dipole_response_converges_to_exact_smooth_current_field():
    """Radial midpoint convergence against an independent Poisson solve.

    beta=f^(5/2)*cos(phi) is smooth and identical on conjugate branches.
    Degree six resolves its angular source; only PFAC's radial cells
    change. Its effective incident Br represents the surface-gradient
    part of the exact zero-normal magnetic field, not its toroidal part.
    """
    a, R = 1.0, 2.0
    basis = SHBasis(6, 1)
    grid = gauss_legendre_grid(12)
    transform = SphericalTransform(basis, grid, area_weighted=True)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    jr = 2 * np.cos(theta) * np.sin(theta) ** 5 * np.cos(phi) / MU0
    source = transform.analyze_scalar(jr)

    def evaluate(points, radius):
        angle = np.deg2rad(points.theta)
        return np.stack((2 * np.cos(angle), np.sin(angle), np.zeros_like(angle))) / radius**3

    def footpoint(*, r_dest, r, theta, phi):
        angle = np.rad2deg(np.arcsin(np.sqrt(r_dest / r) * np.sin(np.deg2rad(theta))))
        return np.where(np.asarray(theta) > 90, 180 - angle, angle), phi

    main_field = SimpleNamespace(evaluate=evaluate, map_along_field_lines=footpoint)
    modes = [(1, 2)]
    exact = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        grid,
        a,
        inner_radius=a,
        outer_radius=R,
    )(np.ones(1))
    gradient = basis.surface_gradient_array(grid)
    norms = np.einsum("cpn,cpn,p->n", gradient, gradient, grid.area_weights)
    potential = np.einsum("cpn,cp,p->n", gradient, exact[1:], grid.area_weights) / norms
    expected = basis.n * (basis.n + 1) / (2 * basis.n + 1) * potential
    errors = []
    for count in (8, 16, 32, 64):
        actual = (
            boundary_jr_to_gap_Br_matrix(
                main_field,
                basis,
                transform,
                SolidHarmonicOperators(basis),
                ionosphere_radius=a,
                integration_radii=np.linspace(a, R, count + 1),
                boundary_radius=R,
            )
            @ source
        )
        errors.append(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert np.all(np.asarray(errors[:-1]) / errors[1:] > 3.5)
    assert errors[-1] < 4e-4


def test_nonaxisymmetric_dipole_fac_satisfies_ampere_and_solenoidal_field():
    """Recover j=alpha B0 from independent differences of the full B."""
    xp = get_array_module()
    main_field = MainField(kind="dipole", B0=3e-5)
    inner_radius = EARTH_RADIUS_M + 110e3
    outer_radius = 2 * inner_radius
    basis = SHBasis(max_degree=3, max_order=1)
    solid = SolidHarmonicOperators(basis)
    transform = SphericalTransform(basis, gauss_legendre_grid(5), area_weighted=True)
    alpha_scale = 0.02
    # alpha = scale*sqrt(RI/r)*sin(theta)*cos(phi) is constant along
    # either branch of a dipole line. Its jr(RI) is pure l=2, m=1.
    theta = np.deg2rad(transform.grid.theta)
    phi = np.deg2rad(transform.grid.phi)
    alpha = alpha_scale * xp.asarray(np.sin(theta) * np.cos(phi))
    jr = alpha * main_field.evaluate(transform.grid, inner_radius)[0]
    coefficients = transform.analyze_scalar(jr)
    theta = np.deg2rad([30, 55, 105, 140])
    phi = np.deg2rad([20, 70, 170, 250])
    angular_step, radial_step = 1e-5, inner_radius * 1e-5
    errors = []
    for cells in (16, 32):
        edges = np.linspace(inner_radius, outer_radius, cells + 1)
        radial_current, horizontal_current = gap_current_projection_operators(
            lambda radius: boundary_jr_to_current_density_operator(
                main_field, basis, transform.grid, radius, ionosphere_radius=inner_radius
            ),
            transform,
            shell_edges=edges,
        )
        # The nonaxisymmetric dipole current has both DF and radial
        # components, unlike the constant-alpha axisymmetric benchmark.
        assert float(xp.linalg.norm(horizontal_current(coefficients))) > 0
        assert float(xp.linalg.norm(radial_current(coefficients))) > 0
        cell_indices = np.array([2, 5, 9, 13]) * (cells // 16)
        radius = (edges[cell_indices] + edges[cell_indices + 1]) / 2
        # One center and six displaced evaluations; no stencil crosses
        # a radial-cell boundary. Angular offsets are in radians here.
        r_sample = np.broadcast_to(radius, (7, radius.size)).copy()
        theta_sample = np.broadcast_to(theta, r_sample.shape).copy()
        phi_sample = np.broadcast_to(phi, r_sample.shape).copy()
        r_sample[1] += radial_step
        r_sample[2] -= radial_step
        theta_sample[3] += angular_step
        theta_sample[4] -= angular_step
        phi_sample[5] += angular_step
        phi_sample[6] -= angular_step
        grid = SphericalGrid(theta=np.rad2deg(theta_sample), phi=np.rad2deg(phi_sample))
        magnetic_map = (
            gap_shell_current_field_operator(solid, grid, r_sample, edges) @ horizontal_current
            + gap_radial_current_field_operator(solid, grid, r_sample, edges) @ radial_current
        )
        B = np.asarray(magnetic_map(coefficients)).reshape(3, 7, radius.size)
        dr_rB = (r_sample[1] * B[:, 1] - r_sample[2] * B[:, 2]) / (2 * radial_step)
        dtheta_B = (B[:, 3] - B[:, 4]) / (2 * angular_step)
        dphi_B = (B[:, 5] - B[:, 6]) / (2 * angular_step)
        dtheta_sinB = (np.sin(theta_sample[3]) * B[:, 3] - np.sin(theta_sample[4]) * B[:, 4]) / (
            2 * angular_step
        )
        curl_B = np.stack(
            (
                (dtheta_sinB[2] - dphi_B[1]) / (radius * np.sin(theta)),
                (dphi_B[0] / np.sin(theta) - dr_rB[2]) / radius,
                (dr_rB[1] - dtheta_B[0]) / radius,
            )
        )
        center_grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
        alpha = alpha_scale * np.sqrt(inner_radius / radius) * np.sin(theta) * np.cos(phi)
        expected_j = (
            alpha
            * np.asarray(main_field.evaluate(center_grid, inner_radius))
            * (inner_radius / radius) ** 3
        )
        errors.append(np.linalg.norm(curl_B / MU0 - expected_j) / np.linalg.norm(expected_j))
        dr_r2Br = (r_sample[1] ** 2 * B[0, 1] - r_sample[2] ** 2 * B[0, 2]) / (2 * radial_step)
        divergence = dr_r2Br / radius**2 + (dtheta_sinB[1] + dphi_B[2]) / (radius * np.sin(theta))
        relative_divergence = np.linalg.norm(divergence) / np.linalg.norm(B[:, 0] / radius)
        assert relative_divergence < 1e-8
    assert errors[0] / errors[1] > 3.5
    assert errors[-1] < 5e-4
