"""Free outer magnetic flux and a full tangential boundary load."""

from types import SimpleNamespace

import numpy as np
import pytest
from kompe import SHBasis, SphericalTransform, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, get_backend, pointwise_component_map
from scipy.linalg import expm
from scripts.tools.check_dipole_gap import interior_faraday_residual, sheet_faraday_residual
from scripts.tools.check_gap_impedance import impedance_work_balance

from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import dipole_gap_segments
from pynamit.simulation.electrodynamics.induction import prepare_magnetic_correction
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


@pytest.mark.parametrize("corrected", [False, True])
def test_work_report_retains_signed_volume_induction_separately(corrected):
    """Signed volume work must not become positive dissipation."""
    xp = get_array_module()
    H = xp.diag(xp.asarray([2.0, 3.0]))
    C = xp.asarray([[0.0, 0.0], [1.0, 0.0]]) if corrected else xp.zeros((2, 2))
    state = xp.asarray([[1.0, 1.0], [1.0, -1.0]])
    rate = xp.asarray([[1.0, 1.0], [0.0, 0.0]])
    gap = SimpleNamespace(
        inner_radius=1.0,
        outer_radius=2.0,
        grid=SimpleNamespace(area_weights=xp.ones(1)),
        energy_metric=as_linear_map(H),
        volume_induction=as_linear_map(C) if corrected else None,
        sheet_current=as_linear_map(xp.eye(2)[:, None, :], input_shape=(2,)),
        outer_magnetic_load=as_linear_map(xp.zeros((3, 1, 2)), input_shape=(2,)),
    )
    budget = impedance_work_balance(
        gap, state, rate, sheet_E=-((H + C) @ rate)[:, None, :], upper_E=xp.zeros((3, 1, 2))
    )
    expected_volume = [1.0, -1.0] if corrected else [0.0, 0.0]
    np.testing.assert_allclose(budget["volume_induction_work_W"], expected_volume)
    np.testing.assert_allclose(budget["magnetic_energy_rate_W"], [2.0, 2.0])
    np.testing.assert_allclose(
        budget["boundary_only_energy_residual_W"], -np.asarray(expected_volume)
    )
    np.testing.assert_allclose(budget["energy_balance_residual_W"], 0, atol=1e-14)
    assert budget["energy_balance_relative_error"] < 1e-14
    assert budget["induction_equation_relative_error"] < 1e-14


@pytest.fixture
def gap():
    """Build a curved space with outer-flux and FAC coordinates."""
    segments = dipole_gap_segments(
        np.array([0, 0.25, 0.5, 0.75, 1]),
        np.array([0, 180, 360]),
        inner_radius=6.5e6,
        outer_radius=13e6,
        dipole_moment=8e15,
    )
    return DipoleGap(
        segments,
        SHBasis(4, 1),
        gauss_legendre_grid(7),
        np.linspace(6.5e6, 13e6, 9),
        current_quadrature_order=10,
        radial_quadrature_order=3,
        outer_normal="dynamic",
    )


def _loads(gap, *, hall=0.03):
    """Physical sheet tensor and a passive, grazing-compatible load."""
    xp = get_array_module()
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    direction = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction /= xp.linalg.norm(direction, axis=0)
    sheet = pointwise_component_map(
        perpendicular_resistance_tensor(
            xp.full(gap.grid.size, 0.1), xp.full(gap.grid.size, hall), direction
        )[1:, 1:]
    )
    # This is an explicit constitutive choice, not an exact transparent
    # exterior. Its meridional resistance vanishes at grazing incidence.
    impedance = pointwise_component_map(
        MU0
        * 1e6
        * xp.eye(3)[:, :, None]
        * xp.stack((xp.zeros_like(theta), xp.abs(direction[0]), xp.ones_like(theta)))[:, None]
    )
    return sheet, impedance


def test_full_magnetic_metric_matches_independent_solid_harmonic_energy(gap):
    """Integrate solid-harmonic energy, including below RI."""
    xp = get_array_module()
    count = gap.basis.coefficient_count
    states = np.zeros((gap.state_shape[0], 3))
    rng = np.random.default_rng(394)
    q, z = rng.normal(size=(2, count, 3)) * 1e-9
    states[:count], states[-count:] = q, z
    n = np.asarray(gap.basis.n)[:, None]
    a, ratio = gap.inner_radius, gap.outer_radius / gap.inner_radius
    # Br = [A*(r/a)**(n-1) + B*(r/a)**(-n-2)] Y_nm.
    A = (z - q * ratio ** (-n - 2)) / (ratio ** (n - 1) - ratio ** (-n - 2))
    B = q - A
    Y = np.asarray(gap.basis.scalar_evaluation_array(gap.grid))
    norm = np.einsum("p,pi,pi->i", gap.grid.area_weights, Y, Y)
    # The angular integral cancels the regular/irregular volume cross
    # term. The q-z cross term remains because both determine A and B.
    weights = norm[:, None] * a**3 / MU0
    expected = q.T @ (weights / n * q)
    expected += A.T @ (weights / n * (ratio ** (2 * n + 1) - 1) * A)
    expected += B.T @ (weights / (n + 1) * (1 - ratio ** (-2 * n - 1)) * B)
    actual = states.T @ np.asarray(gap.energy_metric(xp.asarray(states)))
    np.testing.assert_allclose(actual, expected, rtol=3e-12)
    H = np.asarray(gap.energy_metric.to_matrix())
    np.testing.assert_allclose(H, H.T, rtol=0, atol=0)
    assert np.linalg.eigvalsh(H)[0] > 0
    assert np.linalg.norm(H[:count, -count:]) > 0


def test_dynamic_field_has_both_independent_normal_traces(gap):
    """Retain independent inner and outer magnetic flux."""
    xp = get_array_module()
    state = xp.asarray(np.random.default_rng(253).normal(size=gap.state_shape + (2, 3)) * 1e-9)
    Y = gap.basis.scalar_evaluation_operator(gap.grid)
    for radius, trace in (
        (gap.inner_radius, gap.inner_Br_operator),
        (gap.outer_radius, gap.outer_Br_operator),
    ):
        field = gap.field_operator(gap.grid, radius)(state)
        np.testing.assert_allclose(field[0], Y(trace(state)), rtol=5e-13, atol=1e-22)
    field = gap.outer_field(state)
    expected_load = xp.stack((xp.zeros_like(field[0]), field[2], -field[1])) / MU0
    np.testing.assert_allclose(
        gap.outer_magnetic_load(state), expected_load, rtol=5e-13, atol=1e-20
    )


@pytest.mark.parametrize("hall", [0, 0.03])
def test_full_boundary_obeys_both_surface_faraday_equations_and_power(gap, hall):
    """Check both surface curls and the full Poynting flux."""
    xp = get_array_module()
    resistance, impedance = _loads(gap, hall=hall)
    operators = gap.impedance_evolution_operators(resistance, impedance)
    rng = np.random.default_rng(2538)
    state = xp.asarray(rng.normal(size=gap.state_shape) * 1e-9)
    forcing = xp.asarray(rng.normal(size=(2, gap.grid.size)) * 1e-4)
    boundary_drive = xp.asarray(rng.normal(size=(3, gap.grid.size)) * 1e-4)
    rate = (
        operators["state"](state)
        + operators["electric"](forcing)
        + operators["boundary_electric"](boundary_drive)
    )
    K, B = gap.sheet_current(state), gap.outer_field(state)
    E_inner = resistance(K) + forcing
    E_outer = impedance(gap.outer_magnetic_load(state)) + boundary_drive
    analysis = SphericalTransform(
        gap.basis, gap.grid, area_weighted=True
    ).helmholtz_analysis_operator
    n = xp.asarray(gap.basis.n)
    expected_qdot = n * (n + 1) / gap.inner_radius * analysis(E_inner)[1]
    expected_zdot = n * (n + 1) / gap.outer_radius * analysis(E_outer[1:])[1]
    np.testing.assert_allclose(gap.inner_Br_operator(rate), expected_qdot, rtol=2e-11, atol=1e-22)
    np.testing.assert_allclose(gap.outer_Br_operator(rate), expected_zdot, rtol=2e-11, atol=1e-22)
    area = xp.asarray(gap.grid.area_weights)
    sheet_power = gap.inner_radius**2 * xp.sum(area * xp.sum(K * E_inner, axis=0))
    boundary_power = gap.outer_radius**2 / MU0 * xp.sum(area * xp.cross(E_outer, B, axis=0)[0])
    np.testing.assert_allclose(
        state @ gap.energy_metric(rate), -sheet_power - boundary_power, rtol=3e-12
    )


def test_hall_changes_induction_without_changing_instantaneous_dissipation(gap):
    """The antisymmetric Hall tensor couples modes without heating."""
    xp = get_array_module()
    rng = np.random.default_rng(99)
    state = xp.asarray(rng.normal(size=gap.state_shape) * 1e-9)
    rates = []
    for hall in (0, 0.07):
        R, Z = _loads(gap, hall=hall)
        rates.append(gap.impedance_evolution_operators(R, Z)["state"](state))
    difference = rates[1] - rates[0]
    assert float(xp.linalg.norm(difference)) > 1e-12
    power = float(state @ gap.energy_metric(rates[0]))
    assert power < 0
    assert abs(float(state @ gap.energy_metric(difference)) / power) < 3e-14


def test_poloidal_boundary_rate_matches_independent_radial_power_solution(gap):
    """Uniform loads recover modal curl equations for arbitrary q,z."""
    xp = get_array_module()
    count, a, R = gap.basis.coefficient_count, gap.inner_radius, gap.outer_radius
    n = xp.asarray(gap.basis.n)
    state = xp.zeros(gap.state_shape)
    # Only the degree-one axisymmetric potential mode is excited.
    mode = int(np.flatnonzero((gap.basis.n == 1) & (gap.basis.m == 0))[0])
    q = np.zeros(count)
    q[mode] = 1e-9
    state = gap.inner_Br_operator.adjoint()(xp.asarray(q))
    eta, speed = 0.1, 1e6
    resistance = pointwise_component_map(xp.eye(2)[:, :, None] * xp.full(gap.grid.size, eta))
    impedance = pointwise_component_map(
        MU0 * speed * xp.diag(xp.asarray([0.0, 1.0, 1.0]))[:, :, None] * xp.ones(gap.grid.size)
    )
    rate = gap.impedance_evolution_operators(resistance, impedance)["state"](state)
    A = -xp.asarray(q) * (R / a) ** (-n - 2) / ((R / a) ** (n - 1) - (R / a) ** (-n - 2))
    B = xp.asarray(q) - A
    sheet_jump = -B * (2 * n + 1) / (n * (n + 1))
    outer_tangential = A / n * (R / a) ** (n - 1) - B / (n + 1) * (R / a) ** (-n - 2)
    expected_inner = eta / MU0 * n * (n + 1) / a * sheet_jump
    expected_outer = -speed * n * (n + 1) / R * outer_tangential
    np.testing.assert_allclose(gap.inner_Br_operator(rate), expected_inner, rtol=3e-12, atol=1e-22)
    np.testing.assert_allclose(gap.outer_Br_operator(rate), expected_outer, rtol=3e-12, atol=1e-22)
    assert abs(float(gap.outer_Br_operator(rate)[mode])) > 1e-11


def test_off_grid_faraday_diagnostics_include_dynamic_outer_flux(gap):
    """Transport the full magnetic rate, including its outer trace."""
    xp = get_array_module()
    outer = np.zeros(gap.basis.coefficient_count)
    mode = int(np.flatnonzero((gap.basis.n == 1) & (gap.basis.m == 0))[0])
    outer[mode] = 1e-9
    state = gap.outer_Br_operator.adjoint()(xp.asarray(outer))
    resistance, impedance = _loads(gap)
    rate = gap.impedance_evolution_operators(resistance, impedance)["state"](state)
    sheet = sheet_faraday_residual(gap, state, rate)
    assert sheet["curl_rms_T_per_s"] > 1e-12
    assert sheet["relative_rms"] < 1e-8
    interior = interior_faraday_residual(gap, state, rate, ribbon_order=8, derivative_step=5e-5)
    assert interior["E_parallel_relative_rms"] < 1e-13
    assert interior["perpendicular_relative_rms"] < 2e-6
    assert interior["sheet_error_transport_relative_rms"] < 2e-6


def test_dynamic_maps_retain_batch_adjoint_and_jax_contracts(gap):
    """Prepared maps preserve the portable LinearMap interface."""
    xp = get_array_module()
    resistance, impedance = _loads(gap)
    operators = gap.impedance_evolution_operators(resistance, impedance)
    rng = np.random.default_rng(124)
    for op in (
        *operators.values(),
        gap.field_operator(gap.grid, 9e6),
        gap.outer_Br_operator,
        gap.outer_magnetic_load,
    ):
        state = xp.asarray(rng.normal(size=op.input_shape + (2, 3)))
        dual = xp.asarray(rng.normal(size=op.output_shape + (2, 3)))
        result = op(state)
        np.testing.assert_allclose(
            xp.vdot(result, dual), xp.vdot(state, op.adjoint()(dual)), rtol=2e-11, atol=1e-12
        )
        if get_backend() == "jax":
            import jax

            np.testing.assert_allclose(jax.jit(op)(state), result, rtol=3e-12, atol=1e-12)


def test_one_way_reference_correction_includes_outer_flux(gap):
    """A changing prescribed reference does not clamp its correction."""
    xp = get_array_module()
    resistance, impedance = _loads(gap)
    operators = gap.impedance_evolution_operators(resistance, impedance)
    rng = np.random.default_rng(349)
    reference = xp.asarray(rng.normal(size=gap.state_shape) * 1e-9)
    reference_rate = xp.asarray(rng.normal(size=gap.state_shape) * 1e-11)
    initial = xp.asarray(rng.normal(size=gap.state_shape) * 1e-10)
    forcing = xp.asarray(rng.normal(size=gap.state_shape) * 1e-11)
    A = operators["state"]
    times = np.array([0, 0.01, 0.03])
    advance = prepare_magnetic_correction(A, forcing, reference, reference_rate=reference_rate)
    correction = np.concatenate(list(advance(initial, times, batch_size=2)), axis=-1)
    matrix = np.asarray(A.to_matrix())
    augmented = np.zeros((matrix.shape[0] + 1,) * 2)
    augmented[:-1, :-1], augmented[:-1, -1] = matrix, forcing
    total = np.stack(
        [(expm(t * augmented) @ np.r_[reference + initial, 1])[:-1] for t in times], axis=-1
    )
    expected = total - np.asarray(reference)[:, None] - np.asarray(reference_rate)[:, None] * times
    np.testing.assert_allclose(correction, expected, rtol=2e-10, atol=2e-22)
    count = gap.basis.coefficient_count
    assert np.linalg.norm(correction[-count:, -1] - correction[-count:, 0]) > 1e-12
