"""Independent radial-gap equations, energy, and two-state evolution."""

import numpy as np
import pytest
from kompe import gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module, prepare_linear_evolution
from scipy.linalg import expm

from pynamit import Simulation
from pynamit.geomagnetism import MainField
from pynamit.simulation.config import SimulationConfig
from pynamit.simulation.electrodynamics.alfven import alfven_reference_operators
from pynamit.simulation.electrodynamics.induction import (
    equilibrium_state,
    induced_Br_time_derivative,
    prepare_magnetic_correction,
    radial_alfven_evolution_operators,
)


def _radial_simulation(*, shielding=False, pedersen=5.0, hall=3.0, **settings):
    simulation = Simulation(
        Nmax=3,
        Mmax=2,
        Ncs=6,
        RI=6.5e6,
        RM=1e7,
        main_field_kind="radial",
        magnetic_boundary_shielding=shielding,
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=False,
        **settings,
    )
    grid = simulation.model_grid
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, pedersen), hall=np.full(grid.size, hall), grid=grid
    )
    return simulation


def _modal_equation(response, speed, *, pedersen=5.0, hall=3.0, polarity=1):
    """Derive the sheet jump and ribbon equation for each harmonic."""
    geometry = response.geometry
    a, R = geometry.RI, geometry.RM
    n = np.asarray(geometry.poloidal_basis.n)
    N = n * (n + 1)
    # Potential regular below RI and decaying above, optionally with
    # an outer regular image that enforces Br(RM)=0.
    C = (2 * n + 1) / N
    if geometry.magnetic_boundary_shielding:
        C = C / (1 - (a / R) ** (2 * n + 1))
    etaP, etaH = pedersen / (pedersen**2 + hall**2), hall / (pedersen**2 + hall**2)
    matrices = np.empty((n.size, 2, 2))
    matrices[:, 0, 0] = -N * C * etaP / (MU0 * a)
    matrices[:, 0, 1] = polarity * N * etaH / (MU0 * a)
    matrices[:, 1, 0] = -polarity * C * etaH / (MU0 * (R - a))
    matrices[:, 1, 1] = -(speed + etaP / MU0) / (R - a)
    return matrices, N, C, etaP


def _exact_affine(matrix, forcing, initial, times):
    """Augment an independent 2x2 system for its constant drive."""
    augmented = np.zeros((3, 3))
    augmented[:2, :2] = matrix
    augmented[:2, 2] = forcing
    return np.stack([(expm(t * augmented) @ np.r_[initial, 1])[:2] for t in times], axis=-1)


def _samples(A, forcing, initial, times, *, method="exponential"):
    xp = get_array_module()
    advance = prepare_linear_evolution(
        A,
        xp.asarray(forcing),
        method=method,
        dt=1e-3 if method == "euler" else None,
        rtol=1e-10,
        atol=1e-20,
    )
    batches = list(advance(xp.asarray(initial), times, batch_size=2))
    assert (
        type(batches[0]).__module__.split(".")[0] == type(xp.asarray(0)).__module__.split(".")[0]
    )
    return np.concatenate(batches, axis=-1)


@pytest.mark.parametrize("shielding", [False, True])
@pytest.mark.parametrize("polarity", [-1, 1])
def test_radial_equations_match_uniform_sheet_modes_without_static_fac_fit(
    monkeypatch, shielding, polarity
):
    """Check modal rates and the independent energy balance."""
    original_field = MainField.field_components

    def signed_field(self, *args, **kwargs):
        return tuple(polarity * value for value in original_field(self, *args, **kwargs))

    monkeypatch.setattr(MainField, "field_components", signed_field)
    response = _radial_simulation(shielding=shielding).response

    def forbidden_static_fit(*args, **kwargs):
        raise AssertionError("Dynamic FAC must not be eliminated by the old static fit.")

    monkeypatch.setattr(
        type(response), "_toroidal_potential_problem", property(forbidden_static_fit)
    )
    monkeypatch.setattr(response, "_solve_electric_closure", forbidden_static_fit)
    speed = 8e5
    A, electric_rate, incoming_rate = radial_alfven_evolution_operators(response, speed)
    matrices, N, C, etaP = _modal_equation(response, speed, polarity=polarity)
    count = N.size
    expected = np.block([[np.diag(matrices[:, i, j]) for j in range(2)] for i in range(2)])
    xp = get_array_module()
    batch = xp.asarray(np.random.default_rng(341).normal(size=(2 * count, 2, 3)) * 1e-9)
    expected_batch = np.einsum("ij,jkl->ikl", expected, np.asarray(batch))
    np.testing.assert_allclose(A(batch), expected_batch, rtol=3e-12, atol=3e-23)
    np.testing.assert_allclose(A.to_matrix(), expected, rtol=3e-12, atol=3e-15)
    np.testing.assert_allclose(A(batch), expected_batch, rtol=3e-12, atol=3e-23)
    assert electric_rate.input_shape == (2, count)
    assert incoming_rate.input_shape == (count,)

    # One normalized harmonic suffices for magnetic energy and source
    # work. An arbitrary harmonic's common integral of Y**2 cancels.
    mode = 3
    a, d = response.geometry.RI, response.geometry.RM - response.geometry.RI
    state = np.zeros(2 * count)
    state[[mode, count + mode]] = q, T = 3e-9, -2e-9
    electric = np.zeros((2, count))
    electric[:, mode] = phi, W = 1e-3, -0.5e-3
    chi = np.zeros(count)
    chi[mode] = 17000.0
    rate = np.asarray(
        A(xp.asarray(state)) + electric_rate(xp.asarray(electric)) + incoming_rate(xp.asarray(chi))
    )
    energy_gradient = np.array([a**3 * C[mode] * q, a**2 * d * N[mode] * T]) / MU0
    energy_rate = energy_gradient @ rate[[mode, count + mode]]
    sheet_loss = a**2 * N[mode] * etaP * ((C[mode] * q) ** 2 + T**2) / MU0**2
    outgoing_flux = a**2 * N[mode] * speed * T**2 / MU0
    source_work = (
        a**2 * N[mode] * (C[mode] * q * W - T * phi) + a * N[mode] * T * chi[mode]
    ) / MU0
    np.testing.assert_allclose(energy_rate, source_work - sheet_loss - outgoing_flux, rtol=3e-12)


def test_nonuniform_sheet_dissipates_magnetic_energy_with_surface_quadrature():
    """Hall work cancels even when the conductance varies spatially."""
    grid = gauss_legendre_grid(12)
    simulation = _radial_simulation(
        alfven_speed=8e5, shielding=True, model_grid=grid, area_weighted_least_squares=True
    )
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    simulation.inputs.set_conductance(
        pedersen=5 * np.exp(0.8 * np.sin(theta) * np.cos(phi)),
        hall=3 * np.exp(-0.4 * np.cos(theta)),
        grid=grid,
    )
    response, basis = simulation.response, simulation.geometry.horizontal_basis
    _, N, C, _ = _modal_equation(response, 8e5)
    a, d = simulation.config.RI, simulation.config.RM - simulation.config.RI
    Y = np.asarray(basis.scalar_evaluation_array(grid))
    weights = grid.area_weights
    norms = np.einsum("p,pi,pi->i", weights, Y, Y)
    energy_metric = np.r_[a**3 * C * norms, a**2 * d * N * norms] / MU0

    # Derive the sheet current directly from the magnetic jump:
    # mu0*K = -grad(T) - rhat x grad(C*q).
    gradient = np.asarray(basis.surface_gradient_array(grid))
    rotated_gradient = np.stack([-gradient[1], gradient[0]])
    current = -np.concatenate([rotated_gradient * C, gradient], axis=-1) / MU0
    etaP, _ = response._resistance_values(grid)
    sheet_loss = a**2 * np.einsum("cpi,p,cpj->ij", current, weights * np.asarray(etaP), current)
    radiation_loss = np.diag(np.r_[np.zeros_like(N), a**2 * 8e5 * N * norms / MU0])
    A, _, _ = response.radial_alfven_operators
    energy_rate = energy_metric[:, None] * np.asarray(A.to_matrix())
    dissipation = -0.5 * (energy_rate + energy_rate.T)
    np.testing.assert_allclose(
        dissipation,
        sheet_loss + radiation_loss,
        rtol=2e-12,
        atol=2e-14 * np.max(np.diag(dissipation)),
    )
    assert np.linalg.eigvalsh(dissipation).min() > 0


@pytest.mark.parametrize("method", ["exponential", "euler", "RK45"])
def test_full_radial_trajectory_matches_independent_two_by_two_solution(method):
    """All integrators evolve the two magnetic degrees of freedom."""
    response = _radial_simulation(shielding=True).response
    speed = 8e5
    A, electric_rate, incoming_rate = radial_alfven_evolution_operators(response, speed)
    matrices, N, _, _ = _modal_equation(response, speed)
    count, mode = N.size, 3
    a, d = response.geometry.RI, response.geometry.RM - response.geometry.RI
    initial = np.zeros(2 * count)
    initial[[mode, count + mode]] = 3e-9, -1e-9
    electric = np.zeros((2, count))
    electric[:, mode] = 2e-4, -3e-4
    chi = np.zeros(count)
    chi[mode] = 1e4
    forcing = electric_rate(electric) + incoming_rate(chi)
    expected_forcing = np.array(
        [N[mode] * electric[1, mode] / a, (chi[mode] / a - electric[0, mode]) / d]
    )
    times = np.array([0, 0.13, 0.6, 1.7])
    samples = _samples(A, forcing, initial, times, method=method)
    expected = np.zeros_like(samples)
    expected[[mode, count + mode]] = _exact_affine(
        matrices[mode], expected_forcing, initial[[mode, count + mode]], times
    )
    np.testing.assert_allclose(
        samples,
        expected,
        rtol=3e-4 if method == "euler" else 3e-9,
        atol=2e-13 if method == "euler" else 2e-20,
    )


def test_restart_retains_both_states_and_new_forcing_does_not_anticipate_its_event():
    """Preserve both states through a restart and forcing change."""
    response = _radial_simulation().response
    speed = 8e5
    A, _, incoming_rate = radial_alfven_evolution_operators(response, speed)
    matrices, N, _, _ = _modal_equation(response, speed)
    count, mode = N.size, 2
    initial = np.zeros(2 * count)
    initial[[mode, count + mode]] = -2e-9, 4e-9
    chi = np.zeros(count)
    chi[mode] = 12000
    before = _samples(A, np.zeros_like(initial), initial, [0, 0.2, 0.4])
    restart = _samples(A, np.zeros_like(initial), before[:, 1], [0.2])
    np.testing.assert_allclose(restart[:, -1], before[:, -1], rtol=2e-12, atol=1e-22)

    after = _samples(A, incoming_rate(chi), before[:, -1], [0, 0.15, 0.6])
    np.testing.assert_array_equal(after[:, 0], before[:, -1])
    a, d = response.geometry.RI, response.geometry.RM - response.geometry.RI
    expected_before = _exact_affine(
        matrices[mode], np.zeros(2), initial[[mode, count + mode]], [0, 0.2, 0.4]
    )
    expected_after = _exact_affine(
        matrices[mode], [0, chi[mode] / (a * d)], expected_before[:, -1], [0, 0.15, 0.6]
    )
    np.testing.assert_allclose(
        before[[mode, count + mode]], expected_before, rtol=3e-12, atol=1e-22
    )
    np.testing.assert_allclose(after[[mode, count + mode]], expected_after, rtol=3e-12, atol=1e-22)


def test_reference_correction_retains_the_reference_residual_when_sheet_load_changes():
    """Reference plus correction equals the driven total solution."""
    old = _radial_simulation().response
    changed = _radial_simulation(pedersen=8.0, hall=2.0).response
    A_old, _, _ = radial_alfven_evolution_operators(old, 8e5)
    A_changed, _, _ = radial_alfven_evolution_operators(changed, 8e5)
    xp = get_array_module()
    reference = xp.asarray(np.linspace(-2e-9, 3e-9, A_old.shape[0]))
    # Manufacture a stationary reference with b=-A_old*x_ref. The
    # prescribed drive remains fixed when the ionospheric load changes.
    forcing = -A_old(reference)
    times = [0, 0.2, 0.7]
    advance = prepare_magnetic_correction(
        A_old, forcing, reference, reference_rate=xp.zeros_like(reference)
    )
    zero_correction = np.concatenate(list(advance(xp.zeros_like(reference), times)), axis=-1)
    np.testing.assert_array_equal(zero_correction, 0)
    advance = prepare_magnetic_correction(
        A_changed, forcing, reference, reference_rate=xp.zeros_like(reference)
    )
    correction = np.concatenate(list(advance(xp.zeros_like(reference), times)), axis=-1)
    total = _samples(A_changed, forcing, reference, times)
    np.testing.assert_allclose(
        correction + np.asarray(reference)[:, None], total, rtol=3e-12, atol=1e-22
    )
    assert np.linalg.norm(correction[:, -1]) > 1e-11


def test_reference_boundary_fields_drive_the_same_corrected_radial_simulation():
    """Reference E/B drive the same correction and total evolution."""
    xp = get_array_module()
    speed = 8e5
    old = _radial_simulation(alfven_speed=speed, shielding=True)
    basis = old.geometry.horizontal_basis
    count = basis.coefficient_count
    a, R = old.geometry.RI, old.geometry.RM
    chi = xp.linspace(2000.0, 12000.0, count)
    reference = equilibrium_state(old.response, xp.zeros((2, count)), chi)
    q, T = reference[:count], reference[count:]
    electric_coeffs = old.response.induced_Br_to_E_coeffs_operator(
        q
    ) + old.response.toroidal_potential_to_E_coeffs_operator(T)

    grid = gauss_legendre_grid(7)
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
    gradient = as_linear_map(
        xp.concatenate((xp.zeros((1, grid.size, count)), basis.surface_gradient_array(grid) / R)),
        input_shape=(count,),
        output_shape=(3, grid.size),
    )
    # At equilibrium the voltage a*Phi_I maps unchanged to RM.
    # Reconstruct both magnetic parts there: the toroidal field and
    # potential continuation with zero Br, from r^l and r^(-l-1).
    E_ref = -a * gradient(electric_coeffs[0])
    n = xp.asarray(basis.n)
    potential_scale = (
        (a / R) ** (n + 2) * (2 * n + 1) / (n * (n + 1) * (1 - (a / R) ** (2 * n + 1)))
    )
    b_ref = a * xp.cross(normal, gradient(T), axis=0) - R * gradient(potential_scale * q)
    boundary = alfven_reference_operators(
        gradient, 4e-5 * normal, (4e-5 / speed) ** 2 / MU0, normal, R**2 * grid.area_weights
    )
    incoming = boundary["incoming_voltage"](xp.stack((E_ref, b_ref)))
    np.testing.assert_allclose(incoming, chi, rtol=3e-12, atol=1e-8)
    np.testing.assert_allclose(boundary["electric_remainder"](E_ref), 0, atol=1e-16)

    changed = _radial_simulation(
        alfven_speed=speed, shielding=True, pedersen=8.0, hall=2.0, integrator="exponential"
    )
    changed.inputs.set_coefficients("incoming_alfven_voltage", incoming)
    changed.set_state(q, toroidal_magnetic_potential=T)
    A, _, incoming_rate = changed.response.radial_alfven_operators
    advance = prepare_magnetic_correction(
        A, incoming_rate(incoming), reference, reference_rate=xp.zeros_like(reference)
    )
    correction = xp.concatenate(list(advance(xp.zeros_like(reference), [0, 0.2, 0.7])), axis=-1)
    changed.evolve_to_time(
        0.7,
        output_times=[],
        initialize_from_equilibrium=False,
        sample_equilibrium=False,
        quiet=True,
    )
    total = xp.concatenate((changed.induced_Br, changed.toroidal_magnetic_potential))
    np.testing.assert_allclose(reference + correction[:, -1], total, rtol=3e-12, atol=1e-20)
    assert float(xp.linalg.norm(correction[:, -1])) > 1e-11


def test_radial_factory_rejects_unsupported_geometry_and_nonuniform_speed():
    """Reject unsupported geometry and load coefficients."""
    dipole = Simulation(Nmax=3, Mmax=2, Ncs=4, main_field_kind="dipole", RM=1e7)
    with pytest.raises(NotImplementedError, match="radial"):
        radial_alfven_evolution_operators(dipole.response, 8e5)
    response = _radial_simulation().response
    for speed in (0, -1, np.nan, np.inf, True, [8e5]):
        with pytest.raises(ValueError, match="positive scalar"):
            radial_alfven_evolution_operators(response, speed)
    constant_mode = Simulation(
        Nmax=3, Mmax=2, Ncs=2, horizontal_basis_kind="CS", main_field_kind="radial", RM=1e7
    )
    with pytest.raises(NotImplementedError, match="constant-free"):
        radial_alfven_evolution_operators(constant_mode.response, 8e5)


@pytest.mark.parametrize("method", ["exponential", "euler", "RK45"])
@pytest.mark.parametrize("storage", ["netcdf", "zarr"])
def test_simulation_evolves_fac_across_input_events_and_checkpoints(
    method, storage, tmp_path, monkeypatch
):
    """Advance both states without the old FAC fit."""
    simulation = _radial_simulation(
        alfven_speed=8e5, integrator=method, shielding=True, save_equilibria=False
    )
    response = simulation.response
    matrices, N, _, _ = _modal_equation(response, 8e5)
    count, mode = N.size, 3
    initial = np.zeros((2, count))
    initial[:, mode] = 3e-9, -2e-9
    simulation.set_state(initial[0], toroidal_magnetic_potential=initial[1])
    chi = np.zeros(count)
    chi[mode] = 12000
    simulation.inputs.set_coefficients("incoming_alfven_voltage", chi, time=0.3)
    simulation.inputs.set_conductance(
        pedersen=np.full(simulation.model_grid.size, 8.0),
        hall=np.full(simulation.model_grid.size, 2.0),
        grid=simulation.model_grid,
        time=0.55,
    )

    # Neither evolution nor optional equilibrium diagnostics may call
    # the old static FAC elimination or its minimum-norm equilibrium.
    def forbidden(*args, **kwargs):
        pytest.fail("Dynamic FAC must use its own complete magnetic equations.")

    monkeypatch.setattr(type(response), "_solve_electric_closure", forbidden)
    monkeypatch.setattr(
        type(response), "noninductive_W_to_equilibrium_induced_Br_operator", property(forbidden)
    )
    options = dict(rtol=1e-10, atol=1e-20, sample_equilibrium=True)
    if method == "euler":
        options["dt"] = 0.001
    simulation.evolve_to_time(0.45, output_times=[0, 0.3, 0.30001], quiet=True, **options)
    simulation.save(tmp_path, artifact_storage=storage)
    reopened = Simulation.from_directory(tmp_path)
    np.testing.assert_array_equal(reopened.induced_Br, simulation.induced_Br)
    np.testing.assert_array_equal(
        reopened.toroidal_magnetic_potential, simulation.toroidal_magnetic_potential
    )
    reopened.evolve_to_time(0.8, output_times=[0.55], quiet=True, **options)
    series = reopened.results.output_series
    times = reopened.outputs["dynamic"].time.values
    fields = series.get_entry("dynamic", times)
    a, d = simulation.config.RI, simulation.config.RM - simulation.config.RI
    at_event = _exact_affine(matrices[mode], [0, 0], initial[:, mode], [0.3])[:, 0]
    expected = np.empty((2, times.size))
    before = times <= 0.3
    expected[:, before] = _exact_affine(matrices[mode], [0, 0], initial[:, mode], times[before])
    drive = [0, chi[mode] / (a * d)]
    middle = (times > 0.3) & (times <= 0.55)
    expected[:, middle] = _exact_affine(matrices[mode], drive, at_event, times[middle] - 0.3)
    changed_matrices, _, _, _ = _modal_equation(response, 8e5, pedersen=8.0, hall=2.0)
    after = times > 0.55
    at_sheet_change = _exact_affine(matrices[mode], drive, at_event, [0.25])[:, 0]
    expected[:, after] = _exact_affine(
        changed_matrices[mode], drive, at_sheet_change, times[after] - 0.55
    )
    for index, name in enumerate(("induced_Br", "toroidal_magnetic_potential")):
        expected_field = np.zeros_like(fields[name])
        expected_field[mode] = expected[index]
        np.testing.assert_allclose(
            fields[name],
            expected_field,
            rtol=3e-4 if method == "euler" else 1e-8,
            atol=2e-13 if method == "euler" else 3e-20,
        )
    np.testing.assert_allclose(
        fields["boundary_jr"],
        -N[:, None] / (MU0 * a) * fields["toroidal_magnetic_potential"],
        rtol=3e-13,
        atol=1e-24,
    )
    equilibrium = reopened.equilibrium_coefficients([0.3, 0, 0.3])
    exact_equilibrium = np.linalg.solve(matrices[mode], [0, -chi[mode] / (a * d)])
    np.testing.assert_allclose(equilibrium["induced_Br"][mode, [0, 2]], exact_equilibrium[0])
    np.testing.assert_allclose(
        equilibrium["toroidal_magnetic_potential"][mode, [0, 2]], exact_equilibrium[1]
    )
    np.testing.assert_array_equal(equilibrium["induced_Br"][:, 1], 0)


def test_radial_stream_reuses_operator_and_retains_both_states_when_closed(monkeypatch):
    """Device-native streaming retains the FAC checkpoint too."""
    simulation = _radial_simulation(alfven_speed=8e5, integrator="exponential")
    count = simulation.geometry.horizontal_basis.coefficient_count
    xp = get_array_module()
    simulation.set_state(xp.full(count, 1e-9), toroidal_magnetic_potential=xp.full(count, 2e-9))
    operator = simulation.response.radial_alfven_operators[0]
    simulation.inputs.set_coefficients("incoming_alfven_voltage", xp.full(count, 10000), time=0.3)

    def unexpected(*args, **kwargs):
        pytest.fail("State-only streaming should not reconstruct output or rebuild the operator.")

    monkeypatch.setattr(type(simulation.response), "output_coefficients", unexpected)
    monkeypatch.setattr(
        "pynamit.simulation.electrodynamics.induction.radial_alfven_evolution_operators",
        unexpected,
    )
    names = ("induced_Br", "toroidal_magnetic_potential")
    stream = simulation.iter_evolve_to_time(0.8, output_times=[0.1, 0.2, 0.5], field_names=names)
    times, fields = next(stream)
    stream.close()
    assert simulation.current_time == times[-1] == 0.2
    for name in names:
        np.testing.assert_array_equal(getattr(simulation, name), fields["dynamic"][name][:, -1])
        assert get_array_module(fields["dynamic"][name]) is xp
    for times, _fields in simulation.iter_evolve_to_time(0.8, output_times=[], field_names=names):
        assert simulation.current_time == times[-1]
    assert simulation.response.radial_alfven_operators[0] is operator
    assert not simulation.outputs
    assert times[-1] == 0.8


def test_radial_state_validation_is_atomic_and_requires_fac():
    """Do not infer missing FAC from the old algebraic closure."""
    simulation = _radial_simulation(alfven_speed=8e5)
    count = simulation.geometry.horizontal_basis.coefficient_count
    with pytest.raises(ValueError, match="toroidal_magnetic_potential"):
        simulation.set_state(np.ones(count))
    simulation.set_state(np.ones(count), toroidal_magnetic_potential=np.ones(count))
    with pytest.raises(ValueError, match="finite"):
        simulation.set_state(np.zeros(count), toroidal_magnetic_potential=np.full(count, np.nan))
    np.testing.assert_array_equal(simulation.induced_Br, 1)
    np.testing.assert_array_equal(simulation.toroidal_magnetic_potential, 1)
    with pytest.raises(ValueError, match="not an input"):
        simulation.inputs.set_coefficients("boundary_jr", np.zeros(count))


@pytest.mark.parametrize("onset", [0, 0.2])
def test_radial_normal_field_changes_fail_before_evolution(onset):
    """Do not evolve through an unmodeled normal-field impulse."""
    simulation = _radial_simulation(alfven_speed=8e5, integrator="exponential")
    count = simulation.geometry.poloidal_basis.coefficient_count
    simulation.inputs.set_coefficients("boundary_Br", np.ones(count) * 1e-9, time=onset)
    if onset == 0:
        simulation.inputs.set_coefficients("boundary_Br", np.zeros(count), time=0.2)
    with pytest.raises(NotImplementedError, match="time-independent"):
        simulation.evolve_to_time(0.5, initialize_from_equilibrium=False, quiet=True)
    assert simulation.current_time == 0
    assert simulation.induced_Br is None
    assert simulation.toroidal_magnetic_potential is None


def test_radial_incoming_voltage_projection_and_equilibrium_initialization():
    """Sample and coefficient inputs use the same voltage units."""
    simulation = _radial_simulation(alfven_speed=8e5, integrator="exponential")
    basis = simulation.geometry.horizontal_basis
    coefficients = np.arange(basis.coefficient_count) * 1000.0
    samples = basis.scalar_evaluation_operator(simulation.model_grid)(coefficients)
    simulation.inputs.set_incoming_alfven_voltage(samples, grid=simulation.model_grid)
    stored = simulation.inputs.input_series.get_entry("incoming_alfven_voltage", 0)
    np.testing.assert_allclose(stored["incoming_alfven_voltage"], coefficients, atol=1e-10)
    expected = simulation.equilibrium_coefficients()
    simulation.evolve_to_time(0.5, output_times=[0], quiet=True)
    for name in ("induced_Br", "toroidal_magnetic_potential"):
        np.testing.assert_allclose(
            getattr(simulation, name), expected[name], rtol=1e-12, atol=1e-22
        )


def test_dynamic_fac_source_maps_use_the_magnetic_state(monkeypatch):
    """Diagnostics and Faraday evolution use the same state and E."""
    simulation = _radial_simulation(alfven_speed=8e5)
    response, geometry = simulation.response, simulation.geometry

    def forbidden(*args, **kwargs):
        pytest.fail("Dynamic FAC diagnostics must not use the algebraic FAC fit.")

    monkeypatch.setattr(type(response), "_toroidal_potential_problem", property(forbidden))
    W_maps = response.source_to_W_operators(include_Q_eff=False, include_E_neutral_wind=False)
    rate_maps = response.source_to_induced_Br_rate_operators(
        include_Q_eff=False, include_E_neutral_wind=False
    )
    assert set(W_maps) == {"induced_Br", "toroidal_magnetic_potential", "boundary_Br", "u"}
    xp = get_array_module()
    count = geometry.poloidal_basis.coefficient_count
    rng = np.random.default_rng(147)
    Br, T = xp.asarray(rng.normal(size=(2, count, 2, 3)) * 1e-9)
    u = xp.asarray(rng.normal(size=(2, count, 2, 3)))
    boundary_Br = xp.asarray(rng.normal(size=(count, 2, 3)) * 1e-9)
    sources = dict(induced_Br=Br, toroidal_magnetic_potential=T, boundary_Br=boundary_Br, u=u)
    E, _ = response.solve_noninductive_response(u=u, boundary_Br=boundary_Br)
    E_induced, _ = response.solve_induced_response(Br, toroidal_magnetic_potential=T)
    expected_W = (E + E_induced)[1]
    W = sum(W_maps[name](value) for name, value in sources.items())
    rate = sum(rate_maps[name](value) for name, value in sources.items())
    expected_rate = induced_Br_time_derivative(response, Br, E, toroidal_magnetic_potential=T)
    np.testing.assert_allclose(W, expected_W, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(rate, expected_rate, rtol=1e-12, atol=1e-24)


def test_radial_equilibrium_broadcasts_forcing_batches_without_mixing_modes():
    """Electric and incoming-voltage batches retain coefficient axes."""
    response = _radial_simulation(alfven_speed=8e5).response
    xp = get_array_module()
    count = response.geometry.horizontal_basis.coefficient_count
    rng = np.random.default_rng(772)
    electric = xp.asarray(rng.normal(size=(2, count, 3)) * 1e-4)
    voltage = xp.asarray(rng.normal(size=(count, 2, 1)) * 1e4)
    state = equilibrium_state(response, electric, voltage)
    assert state.shape == (2 * count, 2, 3)
    assert get_array_module(state) is xp
    matrices, N, _, _ = _modal_equation(response, 8e5)
    a, d = response.geometry.RI, response.geometry.RM - response.geometry.RI
    forcing = np.empty((count, 2, 2, 3))
    forcing[:, 0] = N[:, None, None] * np.asarray(electric[1])[:, None, :] / a
    forcing[:, 1] = (np.asarray(voltage) / a - np.asarray(electric[0])[:, None, :]) / d
    expected = np.linalg.solve(matrices, -forcing.reshape(count, 2, -1))
    expected = expected.reshape(count, 2, 2, 3).transpose(1, 0, 2, 3).reshape(state.shape)
    np.testing.assert_allclose(state, expected, rtol=2e-12, atol=1e-22)
    single_electric = equilibrium_state(response, electric[..., 0], voltage)
    np.testing.assert_allclose(single_electric[..., 0], state[..., 0], rtol=1e-12, atol=1e-22)


def test_boundary_model_conversion_rejects_incompatible_inputs_before_writing(tmp_path):
    """A prepared FAC history is not an incoming characteristic."""
    original = _radial_simulation()
    count = original.geometry.horizontal_basis.coefficient_count
    original.inputs.set_coefficients("boundary_jr", np.zeros(count))
    target = tmp_path / "dynamic"
    with pytest.raises(ValueError, match="Replace prescribed boundary_jr"):
        Simulation.from_inputs(original.inputs, alfven_speed=8e5, simulation_directory=target)
    assert not target.exists()

    dynamic = _radial_simulation(alfven_speed=8e5)
    dynamic.inputs.set_coefficients("incoming_alfven_voltage", np.ones(count))
    for speed in (None, 9e5):
        with pytest.raises(ValueError, match="alfven_speed"):
            Simulation.from_inputs(dynamic.inputs, alfven_speed=speed, simulation_directory=target)
        assert not target.exists()


def test_prepared_radial_workflow_inherits_the_load_and_resumes_both_states(tmp_path):
    """Preserve the load and both states through the script workflow."""
    import json

    from pynamit.workflows.prepared_inputs import SIMULATION_MANIFEST_FILENAME, run_from_inputs

    original = _radial_simulation(alfven_speed=8e5, integrator="exponential")
    count = original.geometry.horizontal_basis.coefficient_count
    original.inputs.set_coefficients("incoming_alfven_voltage", np.full(count, 1e4))
    original.inputs.save(tmp_path / "inputs")
    original.inputs.write_manifest()
    settings = dict(
        simulation_directory=tmp_path / "run",
        integrator="exponential",
        initialize_from_equilibrium=False,
        sample_equilibrium=False,
        output_times=[],
    )
    first = run_from_inputs(original.inputs.input_directory, final_time=0.1, **settings)
    resumed = run_from_inputs(original.inputs.input_directory, final_time=0.2, **settings)
    original.evolve_to_time(
        0.2,
        output_times=[],
        initialize_from_equilibrium=False,
        sample_equilibrium=False,
        quiet=True,
    )
    for name in ("induced_Br", "toroidal_magnetic_potential"):
        np.testing.assert_allclose(
            getattr(resumed, name), getattr(original, name), rtol=1e-12, atol=1e-22
        )
    assert first.config.alfven_speed == resumed.config.alfven_speed == 8e5
    manifest = json.loads((tmp_path / "run" / SIMULATION_MANIFEST_FILENAME).read_text())
    assert manifest["simulation_settings"]["alfven_speed"] == 8e5
    assert (
        run_from_inputs(
            original.inputs.input_directory, final_time=0.2, skip_completed=True, **settings
        )
        is None
    )


@pytest.mark.parametrize(
    "settings, error, message",
    [
        ({"main_field_kind": "dipole"}, NotImplementedError, "radial"),
        ({"RM": None}, ValueError, "finite RM"),
        ({"enable_interhemispheric_coupling": True}, ValueError, "no conjugate"),
        ({"toroidal_potential_regularization_lambda": 0.1}, ValueError, "regularization"),
    ],
)
def test_dynamic_fac_configuration_enforces_its_physical_scope(settings, error, message):
    """Do not replace unsupported physics by radial equations."""
    options = dict(main_field_kind="radial", RM=1e7, alfven_speed=8e5)
    options.update(settings)
    with pytest.raises(error, match=message):
        SimulationConfig(**options)


def test_dynamic_fac_normalizes_regularization_before_checking_it():
    """Normalize a saved zero before checking dynamic-FAC settings."""
    config = SimulationConfig(
        main_field_kind="radial",
        RM=1e7,
        alfven_speed=8e5,
        toroidal_potential_regularization_lambda="0.0",
    )
    assert config.toroidal_potential_regularization_lambda == 0
