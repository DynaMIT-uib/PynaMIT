"""Nonaxisymmetric ideal-field benchmark for the full boundary."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid, SphericalTransform
from kompe.constants import MU0
from kompe.math import get_array_module, pointwise_component_map
from scipy.linalg import eigh
from scripts.tools.check_dipole_gap import (
    interior_faraday_residual,
    sheet_faraday_residual,
    sheet_resistance,
)
from scripts.tools.check_gap_impedance import (
    check_nonaxisymmetric_impedance,
    impedance_ribbon_residuals,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_apex_radial_cells_resolve_a_spurious_energy_growth_direction():
    """Moving radial edges changes neither states nor boundary physics.

    This fixed example deliberately exposes nonconforming reconstruction
    error: negative modal rates alone cannot exclude energy growth.
    Cosine spacing in the dipole apex coordinate resolves the offending
    direction with the same number of cells. This is not a universal
    stability assertion for larger current spaces or a ribbon test.
    """
    a, R, M = 6.5e6, 9567149.797516344, -7684585057622637.0
    currents = DipoleCurrentBasis(16, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    grid = dipole_boundary_grid(currents, 96, 3)
    theta = np.deg2rad(grid.theta)
    B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    direction = B0 / np.linalg.norm(B0, axis=0)
    # Sigma_P=5 S, Sigma_H=3 S, at the native-like dipole radii.
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(5 / 34, 3 / 34, direction)[1:, 1:]
    )
    impedance = alfven_impedance_operator(
        B0, 6.1103702238154e-18, np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape), boris_speed=1e6
    )
    c = (1 + np.cos(np.pi * np.linspace(0, 1, 17))) / 2
    growth = []
    for power in (1, 2):
        gap = DipoleGap(
            currents,
            SHBasis(48, 1),
            grid,
            R - (R - a) * c**power,
            current_quadrature_order=96,
            radial_quadrature_order=12,
            current_field_basis=SHBasis(96, 1),
            include_junction_current=True,
            outer_normal="dynamic",
        )
        H = gap.energy_metric.to_matrix()
        A = gap.impedance_evolution_operators(resistance, impedance)["state"].to_matrix()
        value, vectors = eigh(A.T @ H + H @ A, H, subset_by_index=[H.shape[0] - 1] * 2)
        state = vectors[:, 0]
        np.testing.assert_allclose(2 * state @ H @ A @ state / (state @ H @ state), value[0])
        growth.append(value[0])
    assert growth[0] > 0.08
    assert growth[1] < -0.01


def test_rigid_dipole_rotation_induces_only_the_exact_potential_field():
    """Rigid rotation gives an independent volume Faraday solution.

    At this instant B0 is the aligned dipole and v=omega*ey cross x.
    E=-v cross B0 is ideal; -curl(E) is the dipole field with moment
    derivative M*omega*ex. Both normal traces are degree one, and the
    connected-current rate is exactly zero. The regular potential field
    below the sheet shares the inner normal trace, not the singular
    exterior dipole's tangential field.

    This tests an instantaneous derivative at zero perturbation, not a
    finite-duration rotating solution under fixed additive drives.
    """
    xp = get_array_module()
    a, R, M, omega = 6.5e6, 13e6, 8e15, 1e-4
    currents = DipoleCurrentBasis(2, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    grid = dipole_boundary_grid(currents, 24, 7)
    basis = SHBasis(1, 1)
    gap = DipoleGap(
        currents,
        basis,
        grid,
        np.linspace(a, R, 5),
        current_field_basis=SHBasis(8, 1),
        current_quadrature_order=24,
        # Resolve the cap-current endpoint contribution to volume work.
        radial_quadrature_order=32,
        outer_normal="dynamic",
    )

    def rotating_dipole(points, radius):
        """Resolve Cartesian rigid rotation in spherical components."""
        theta = xp.deg2rad(xp.asarray(points.theta))
        phi = xp.deg2rad(xp.asarray(points.phi))
        st, ct, sp, cp = xp.sin(theta), xp.cos(theta), xp.sin(phi), xp.cos(phi)
        frame = xp.stack(
            (
                xp.stack((st * cp, st * sp, ct)),
                xp.stack((ct * cp, ct * sp, -st)),
                xp.stack((-sp, cp, xp.zeros_like(phi))),
            )
        )
        n = frame[0]
        B0 = M / radius**3 * (3 * n[2] * n - xp.asarray([[0.0], [0.0], [1.0]]))
        velocity = xp.cross(xp.asarray([[0.0], [omega], [0.0]]), radius * n, axis=0)
        electric = -xp.cross(velocity, B0, axis=0)
        field_rate = M * omega / radius**3 * (3 * n[0] * n - xp.asarray([[1.0], [0.0], [0.0]]))
        np.testing.assert_allclose(xp.sum(electric * B0, axis=0), 0, atol=2e-21)
        return (
            xp.einsum("icp,cp->ip", frame, electric),
            xp.einsum("icp,cp->ip", frame, field_rate),
        )

    theta = xp.deg2rad(xp.asarray(grid.theta))
    B0 = M / R**3 * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    impedance = alfven_impedance_operator(
        B0,
        xp.sum(B0**2, axis=0) / (MU0 * 1e12),
        xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape),
    )
    resistance = pointwise_component_map(
        xp.broadcast_to(0.1 * xp.eye(2)[:, :, None], (2, 2, grid.size))
    )
    operators = gap.impedance_evolution_operators(resistance, impedance)
    inner_E, inner_rate = rotating_dipole(grid, a)
    outer_E, outer_rate = rotating_dipole(grid, R)
    rate = operators["electric"](inner_E[1:]) + operators["boundary_electric"](outer_E)
    analysis = SphericalTransform(basis, grid, area_weighted=True).analyze_scalar
    inner_coefficients, outer_coefficients = analysis(inner_rate[0]), analysis(outer_rate[0])
    expected = gap.inner_Br_operator.adjoint()(inner_coefficients)
    expected = expected + gap.outer_Br_operator.adjoint()(outer_coefficients)
    error = rate - expected
    relative_energy_error = xp.sqrt(
        xp.vdot(error, gap.energy_metric(error)) / xp.vdot(expected, gap.energy_metric(expected))
    )
    assert float(relative_energy_error) < 1e-9
    np.testing.assert_allclose(gap.volume_current_coordinates(rate), 0, atol=1e-18)
    np.testing.assert_allclose(gap.inner_Br_operator(rate), inner_coefficients, atol=1e-18)
    np.testing.assert_allclose(gap.outer_Br_operator(rate), outer_coefficients, atol=1e-18)
    probes = SphericalGrid(theta=[23, 44, 72, 110, 139, 163], phi=[13, 49, 81, 135, 248, 311])
    _, expected_field = rotating_dipole(probes, 0.5 * (a + R))
    np.testing.assert_allclose(
        gap.field_operator(probes, 0.5 * (a + R))(rate), expected_field, rtol=1e-9, atol=1e-18
    )

    # Deliberately mismatch the magnetic rate: the new boundary audit
    # must recover the signed 30% Faraday defect, not merely reproduce
    # the model's projected surface equation or a near-zero residual.
    diagnostic = impedance_ribbon_residuals(
        gap,
        xp.zeros(gap.state_shape),
        0.7 * expected,
        sheet_electric=lambda points, _: rotating_dipole(points, a)[0],
        boundary_electric=lambda points, _: rotating_dipole(points, R)[0],
        order=6,
        derivative_step=5e-4,
    )
    flux = np.asarray(diagnostic["flux_labels"])
    closed = flux > a / R
    start = np.arcsin(np.sqrt(flux))
    end = np.where(closed, np.pi - start, np.arcsin(np.sqrt(np.minimum(flux * R / a, 1))))
    start[3:6], end[3:6] = np.pi - start[3:6], np.pi - end[3:6]
    theta = np.stack((start, end))
    phi = np.deg2rad(diagnostic["longitudes_deg"])
    radius = np.stack((np.full(flux.size, a), np.where(closed, a, R)))
    analytic_radial_rate = 2 * M * omega * np.sin(theta) * np.cos(phi) / radius**3
    faraday = diagnostic["boundary_faraday"]
    assert faraday["endpoint_order"] == ["start", "end"]
    for name, factor in (
        ("radial_rate_T_per_s", 0.7),
        ("radial_curl_E_T_per_s", -1),
        ("radial_residual_T_per_s", -0.3),
    ):
        np.testing.assert_allclose(
            faraday[name], factor * analytic_radial_rate, rtol=2e-9, atol=2e-23
        )
    for region, selected in (("caps", ~closed), ("closed", closed)):
        rms = np.sqrt(np.mean(analytic_radial_rate[:, selected] ** 2, axis=1))
        np.testing.assert_allclose(faraday[region]["residual_rms_T_per_s"], 0.3 * rms, rtol=2e-9)
        np.testing.assert_allclose(faraday[region]["curl_rms_T_per_s"], rms, rtol=2e-9)
        np.testing.assert_allclose(faraday[region]["rate_rms_T_per_s"], 0.7 * rms, rtol=2e-9)
        np.testing.assert_allclose(faraday[region]["relative_rms"], 0.3, rtol=2e-9)


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_nonaxisymmetric_magnetic_refinement_reduces_local_equation_residuals():
    """Refine magnetic reconstruction while holding current space fixed.

    A smooth initial current, independent normal fields, Hall resistance
    and both open-cap/conjugate loads produce a nonaxisymmetric rate.
    Check local current and complete endpoint electric fields, not only
    discrete energy. This focused refinement uses the CPU; individual
    field and operator identities also exercise JAX elsewhere.
    """
    coarse = check_nonaxisymmetric_impedance(8, 2, 16)
    fine = check_nonaxisymmetric_impedance(16, 2, 32)
    for region in ("caps", "closed"):
        assert fine[region]["electric_relative_rms"] < coarse[region]["electric_relative_rms"]
    for result, tolerance in ((coarse, 0.06), (fine, 0.03)):
        current = np.asarray(result["current_reconstruction"]["projection_relative_rms"])
        assert np.max(current[:, 1]) < tolerance


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_current_refinement_resolves_the_inductive_endpoint_change():
    """Refine currents at fixed magnetic resolution and physical data.

    Normalize by the required induction, not the larger total E.
    These fixed off-interface probes are not a global error bound.
    """
    coarse = check_nonaxisymmetric_impedance(24, 2, 48, order=32)
    fine = check_nonaxisymmetric_impedance(24, 6, 48, order=32)
    for region, tolerance in (("caps", 0.002), ("closed", 5e-5)):
        error = fine[region]["inductive_relative_rms"]
        assert error < 0.3 * coarse[region]["inductive_relative_rms"]
        assert error < tolerance


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_interior_faraday_error_follows_the_resolved_sheet_source():
    """Separate normal-trace projection from interior transport error.

    Hold the connected-current and auxiliary magnetic spaces fixed.
    Refine only normal harmonics for the smooth current/normal initial
    data used by check_nonaxisymmetric_impedance, with its actual Hall
    sheet law and full upper impedance. Independent differences sample
    both cap branches and closed apices; no endpoint fit is made.
    """
    a, R, M, speed = 6.5e6, 13e6, 8e15, 1e6
    currents = DipoleCurrentBasis(6, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    grid = dipole_boundary_grid(currents, 36, 5)
    theta = np.deg2rad(grid.theta)
    B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    impedance = alfven_impedance_operator(
        B0,
        np.sum(B0**2, axis=0) / (MU0 * speed**2),
        np.broadcast_to(np.array([[1.0], [0.0], [0.0]]), B0.shape),
    )
    resistance = pointwise_component_map(sheet_resistance(grid)[1:, 1:])
    raw = np.zeros(currents.raw_shape)
    raw[0, 1, 0] = 1e-9
    raw[1:, 1, :2] = 1e-9 * np.array([1 / (3 * np.sqrt(2)), 1 / 6])
    coefficients = currents.embedding.adjoint()(raw.ravel())
    sheet_errors, interior_errors = [], []
    for degree in (24, 32):
        basis = SHBasis(degree, 1)
        gap = DipoleGap(
            currents,
            basis,
            grid,
            np.linspace(a, R, 25),
            current_field_basis=SHBasis(24, 1),
            current_quadrature_order=32,
            radial_quadrature_order=4,
            include_junction_current=True,
            outer_normal="dynamic",
        )
        state = gap.volume_current_coordinates.adjoint()(coefficients)
        state += gap.inner_Br_operator.adjoint()(((basis.n == 2) & (basis.m == 1)) * 0.3e-9)
        state += gap.outer_Br_operator.adjoint()(((basis.n == 3) & (basis.m == 1)) * -0.2e-9)
        rate = gap.impedance_evolution_operators(resistance, impedance)["state"](state)
        assert np.linalg.norm(gap.junction_amplitude_operator(rate)) > 1e-12
        sheet = sheet_faraday_residual(gap, state, rate, derivative_step=2.5e-5)
        interior = interior_faraday_residual(
            gap, state, rate, ribbon_order=8, derivative_step=2.5e-5
        )
        # Real nonzero physical scales, not denominator floors. The
        # residual left after transporting the measured sheet error is
        # smaller than the actual finite-normal-space Faraday residual.
        assert sheet["curl_rms_T_per_s"] > 1e-12
        assert interior["rate_rms_T_per_s"] > 1e-12
        assert interior["probe_count"] == 18
        assert interior["E_parallel_relative_rms"] < 2e-14
        assert interior["perpendicular_relative_rms"] < 2e-10
        assert interior["sheet_error_transport_relative_rms"] < 2e-10
        assert interior["sheet_error_transport_relative_rms"] < 0.1 * interior["relative_rms"]
        sheet_errors.append(sheet["relative_rms"])
        interior_errors.append(interior["relative_rms"])
    assert sheet_errors[0] > 1e-7
    assert sheet_errors[1] < 0.1 * sheet_errors[0]
    assert sheet_errors[1] < 1e-7
    assert interior_errors[0] > 1e-8
    assert interior_errors[1] < 0.1 * interior_errors[0]
    assert interior_errors[1] < 5e-9


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_inductive_error_uses_the_required_physical_endpoint_change():
    """Derive transport and ribbon induction in spherical components.

    e_psi=-r*E_r/psi and e_phi=r*sin(theta)*E_phi. Ideal E supplies
    E_theta=-2*cot(theta)*E_r. These explicit dipole relations give
    the transported field and the physical inductive change without
    using the ribbon tangent/gradient operators under test.
    """
    result = check_nonaxisymmetric_impedance(6, 1, 4, order=12, ribbon_order=3, junction=False)
    a, R, M = 6.5e6, 13e6, 8e15
    flux = np.asarray(result["flux_labels"])
    closed = flux > a / R
    start = np.arcsin(np.sqrt(flux))
    end = np.where(closed, np.pi - start, np.arcsin(np.sqrt(np.minimum(flux * R / a, 1))))
    start[3:6], end[3:6] = np.pi - start[3:6], np.pi - end[3:6]
    r = np.where(closed, a, R)
    psi = M / a * flux
    E = np.asarray(result["endpoint_E_V_m"])
    magnetic_flux_rate = np.asarray(result["ribbon_flux_rate"])
    transported_r = a / r * E[0, 0]
    transported = np.stack(
        (
            transported_r,
            -2 / np.tan(end) * transported_r,
            a * np.sin(start) / (r * np.sin(end)) * E[0, 2],
        )
    )
    predicted = np.stack(
        (
            psi / r * magnetic_flux_rate[0],
            -2 * psi / (r * np.tan(end)) * magnetic_flux_rate[0],
            -magnetic_flux_rate[1] / (r * np.sin(end)),
        )
    )
    required = E[1] - transported
    np.testing.assert_allclose(result["transported_endpoint_E_V_m"], transported, rtol=2e-12)
    np.testing.assert_allclose(result["required_inductive_change_V_m"], required, rtol=2e-12)
    np.testing.assert_allclose(result["reconstructed_inductive_change_V_m"], predicted, rtol=2e-12)
    np.testing.assert_allclose(
        result["reconstructed_endpoint_E_V_m"], transported + predicted, rtol=2e-12
    )
    for name, selected in (("caps", ~closed), ("closed", closed)):
        count = np.sqrt(np.sum(selected))
        error = np.linalg.norm((predicted - required)[:, selected])
        required_norm = np.linalg.norm(required[:, selected])
        predicted_norm = np.linalg.norm(predicted[:, selected])
        endpoint_norm = np.linalg.norm(E[1][:, selected])
        np.testing.assert_allclose(
            result[name]["required_inductive_change_rms_V_m"], required_norm / count
        )
        np.testing.assert_allclose(
            result[name]["reconstructed_inductive_change_rms_V_m"], predicted_norm / count
        )
        np.testing.assert_allclose(result[name]["electric_residual_rms_V_m"], error / count)
        np.testing.assert_allclose(result[name]["inductive_relative_rms"], error / required_norm)
        np.testing.assert_allclose(result[name]["electric_relative_rms"], error / endpoint_norm)


@pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])
def test_zero_ribbon_fields_have_no_relative_scale():
    """A zero physical scale gives None, without a denominator floor."""
    currents = DipoleCurrentBasis(0, 0, inner_radius=6.5e6, outer_radius=13e6, dipole_moment=8e15)
    gap = DipoleGap(
        currents,
        SHBasis(2, 0),
        dipole_boundary_grid(currents, 4, 1),
        [6.5e6, 13e6],
        current_quadrature_order=4,
        radial_quadrature_order=4,
        outer_normal="dynamic",
    )
    result = impedance_ribbon_residuals(
        gap,
        np.zeros(gap.state_shape),
        np.zeros(gap.state_shape),
        sheet_electric=lambda grid, _current: np.zeros((3, grid.size)),
        boundary_electric=lambda grid, _field: np.zeros((3, grid.size)),
        order=2,
    )
    for region in ("caps", "closed"):
        assert result[region]["inductive_relative_rms"] is None
        assert result[region]["electric_relative_rms"] is None
        assert result[region]["covector_relative_rms"] == [None, None]
        assert result[region]["required_inductive_change_rms_V_m"] == 0
        assert result[region]["electric_residual_rms_V_m"] == 0
        assert result["boundary_faraday"][region]["relative_rms"] == [None, None]
        np.testing.assert_array_equal(
            result["boundary_faraday"][region]["residual_rms_T_per_s"], 0
        )
    np.testing.assert_array_equal(result["boundary_faraday"]["radial_residual_T_per_s"], 0)


@pytest.mark.parametrize("polarity,junction", [(-1, False), (1, True)])
def test_field_line_constant_nonaxisymmetric_voltage_does_not_induce_field(polarity, junction):
    """An explicit three-dimensional ideal gradient has zero curl.

    V=V0*sqrt(a/r)*sin(theta)*cos(phi) is V0*sqrt(f)*cos(phi),
    so B0 dot grad(V)=0. Its exact E=-grad(V), given below without
    spherical/ribbon differentiation helpers, must induce no magnetic
    field anywhere. Both tangent components vary with longitude; both
    cap orientations and closed-line connectivity are represented.
    Apply its actual surface traces, not a scalar FAC/voltage load.

    This exact identity is not a convergence certificate for general
    evolving currents. The separate check_gap_impedance diagnostic
    measures their local force-free and ribbon residuals.
    """
    xp = get_array_module()
    a, R, M, speed = 6.5e6, 13e6, polarity * 8e15, 1e6
    currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    grid = dipole_boundary_grid(currents, 12, 5)
    gap = DipoleGap(
        currents,
        SHBasis(3, 1),
        grid,
        np.linspace(a, R, 5),
        current_quadrature_order=12,
        radial_quadrature_order=4,
        include_junction_current=junction,
        outer_normal="dynamic",
    )
    theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
    B0 = M / R**3 * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction = B0 / xp.linalg.norm(B0, axis=0)
    impedance = alfven_impedance_operator(
        B0,
        xp.sum(B0**2, axis=0) / (MU0 * speed**2),
        xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape),
    )
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(0.1, 0.03, direction)[1:, 1:]
    )
    operators = gap.impedance_evolution_operators(resistance, impedance)
    inner_E = (
        1e3
        / a
        * xp.stack((xp.sin(theta) * xp.cos(phi) / 2, -xp.cos(theta) * xp.cos(phi), xp.sin(phi)))
    )
    outer_E = inner_E * (a / R) ** 1.5
    np.testing.assert_allclose(xp.sum(B0 * inner_E, axis=0), 0, atol=1e-24)
    inner_drive = operators["electric"](inner_E[1:])
    outer_drive = operators["boundary_electric"](outer_E)
    assert float(xp.linalg.norm(inner_drive)) > 1e-12
    rate = inner_drive + outer_drive
    assert float(xp.linalg.norm(rate) / xp.linalg.norm(inner_drive)) < 2e-11
    # The full magnetic derivative vanishes, not just its energy pairing
    # with the zero state. No boundary-normal constraint is used.
    np.testing.assert_allclose(gap.inner_Br_operator(rate), 0, atol=2e-22)
    np.testing.assert_allclose(gap.outer_Br_operator(rate), 0, atol=2e-22)
    np.testing.assert_allclose(gap.field_operator(grid, 1.3 * a)(rate), 0, atol=2e-21)
