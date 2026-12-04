"""Boundary input and exact-time evolution for gap experiments."""

import h5py
import numpy as np
import pytest
from kompe import SHBasis, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import LinearMap, as_linear_map, get_array_module, pointwise_component_map
from scripts.tools.check_dipole_gap import boundary_quadrature
from scripts.tools.check_mage_gap import embed_incoming_voltage, run_case

from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import dipole_gap_segments
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from pynamit.workflows.mage import gap as gap_workflow
from pynamit.workflows.mage.gap import evolve_gap_history, project_gap_reference
from pynamit.workflows.mage.remix import read_remix_boundary


def test_magnetic_reference_uses_ampere_moments_without_differentiating_data(gap):
    """Pair boundary voltage with the same magnetic current moments."""
    xp = get_array_module()
    grid = gauss_legendre_grid(2 * gap.basis.max_degree + 3)
    basis, R = gap.basis, gap.outer_radius
    rng = np.random.default_rng(853)
    current_coefficients = xp.asarray(rng.normal(size=(basis.coefficient_count, 3)) * 1e-8)
    potential = xp.asarray(rng.normal(size=(grid.size, 3)) * 1e3)
    current = basis.scalar_evaluation_operator(grid)(current_coefficients)
    Bdf = -MU0 * R * current_coefficients / xp.asarray(basis.n * (basis.n + 1))[:, None]
    gradient = basis.surface_gradient_operator(grid)(Bdf)
    B = xp.stack((xp.zeros_like(current), -gradient[1], gradient[0]))
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    from_current = project_gap_reference(gap, boundary, potential, current, grid=grid)
    from_B = project_gap_reference(gap, boundary, potential, magnetic_field=B, grid=grid)
    for name in ("voltage", "current_moments", "incoming_voltage"):
        np.testing.assert_allclose(from_B[name], from_current[name], rtol=3e-12, atol=1e-9)
    np.testing.assert_array_equal(from_B["net_current"], 0)

    # A scalar magnetic potential and a normal field carry no radial
    # current. Keep them as a remainder, not another imposed shear wave.
    gradient = basis.surface_gradient_operator(grid)(Bdf)
    inactive = xp.concatenate((current[None], gradient))
    shifted = project_gap_reference(
        gap, boundary, potential, magnetic_field=B + inactive, grid=grid
    )
    np.testing.assert_allclose(shifted["incoming_voltage"], from_B["incoming_voltage"], rtol=3e-12)
    np.testing.assert_allclose(
        shifted["magnetic_remainder"] - from_B["magnetic_remainder"],
        inactive,
        rtol=3e-12,
        atol=1e-20,
    )
    with pytest.raises(ValueError, match="either magnetic_field or radial_current"):
        project_gap_reference(gap, boundary, potential, current, magnetic_field=B, grid=grid)


@pytest.mark.parametrize("current_degree", [None, 2])
def test_mage_benchmark_retains_the_highest_cosine_current_phase(current_degree):
    """An m=M incoming wave must not vanish on an even 2*M partition."""
    xp = get_array_module()
    grid, basis = gauss_legendre_grid(8), SHBasis(4, 2)
    mode = list(basis.cosine_index_pairs).index((2, 2))
    coefficient = xp.zeros(basis.coefficient_count)
    coefficient = xp.where(xp.arange(basis.coefficient_count) == mode, 1.0, coefficient)
    potential = basis.scalar_evaluation_operator(grid)(coefficient)[:, None] * xp.asarray(
        [[1000, 1100, 1200]]
    )
    gradient = basis.surface_gradient_operator(grid)(coefficient)
    magnetic = xp.stack((xp.zeros(grid.size), -gradient[1], gradient[0]))[..., None] * xp.full(
        (1, 1, 3), 1e-9
    )
    times = np.array([0.0, 2.0, 5.0])
    native = {
        "inner_radius_m": 6.5e6,
        "outer_radius_m": 13e6,
        "dipole_moment_T_m3": -8e15,
        "load_mass_density_kg_m3": 1e-18,
        "boris_speed_m_s": None,
        "time_seconds": times,
        "mjd": 55000 + times / 86400,
    }
    source = {
        "grid": grid,
        "potential": potential,
        "magnetic_field": {"linear": magnetic},
        "time_seconds": times,
        "mjd": native["mjd"],
    }
    report, fields, _, _ = run_case(
        native,
        (6, 2, 1, 4, 8),
        grid,
        source,
        magnetic_order=2,
        voltage_basis=basis,
        current_degree=current_degree,
        current_field_degree=10,
        check_weak=True,
        weak_test_degree=1,
        samples_per_interval=1,
    )
    assert report["longitude_sectors"] == (5 if current_degree is None else None)
    assert report["current_degree"] == current_degree
    assert report["settings"]["degree"] == 6
    assert report["settings"]["current_field_degree"] == 10
    assert np.max(np.abs(fields["linear/correction/K"])) > 1e-8
    assert fields["linear/input/incoming_voltage"].shape[-1] == times.size
    assert fields["linear/response/rate"].shape == fields["linear/response/state"].shape
    assert fields["linear/correction/jr"].shape == (grid.size, times.size)
    assert fields["linear/response/voltage"].shape == fields["linear/input/voltage"].shape
    diagnostics = report["diagnostics"]["linear"]
    assert diagnostics["energy_balance_relative_error"] < 1e-11
    for name in (
        "magnetic_energy_rate_W",
        "sheet_power_W",
        "upper_boundary_power_W",
        "volume_induction_work_W",
        "boundary_only_energy_residual_W",
        "energy_balance_residual_W",
    ):
        assert np.shape(diagnostics[name]) == times.shape
    np.testing.assert_allclose(
        diagnostics["energy_balance_residual_W"],
        np.asarray(diagnostics["boundary_only_energy_residual_W"])
        + diagnostics["volume_induction_work_W"],
    )
    if current_degree is None:
        np.testing.assert_array_equal(diagnostics["volume_induction_work_W"], 0)
    else:
        assert np.max(np.abs(diagnostics["volume_induction_work_W"])) > 0
    assert diagnostics["adaptive_relative_error"] < 1e-9
    weak = diagnostics["weak_faraday"]
    assert weak["history_axes"] == ["output_time", "solution"]
    assert weak["solutions"] == ["response", "correction"]
    assert np.shape(weak["balance_relative_residual"]) == (times.size, 2)
    assert np.all(np.isfinite(weak["balance_relative_residual"]))
    volume = np.asarray(weak["energy_dual_norms"]["volume"])
    rate_relative = np.asarray(weak["rate_relative_residual"], dtype=float)
    np.testing.assert_array_equal(np.isnan(rate_relative), volume == 0)
    np.testing.assert_allclose(
        rate_relative[volume != 0] * volume[volume != 0],
        np.asarray(weak["energy_dual_norms"]["residual"])[volume != 0],
    )
    assert weak["by_order"]["2"]["energy_dual_norms"]["sheet"][0][0] > 0
    caps = diagnostics["regional_weak_faraday"]
    assert caps["solutions"] == ["response", "correction"]
    assert set(caps["by_region"]) == {"north", "south", "closed"}
    assert np.all(np.isfinite(caps["balance_relative_residual"]))
    current_check = diagnostics["current_reconstruction"]
    if current_degree is not None:
        assert "not a current L2 norm" in current_check["sampling"]
        assert "angular_unresolved_energy_fraction" not in current_check


@pytest.fixture
def remix_history(tmp_path):
    """Hemispheric fields with nonuniform times and explicit units."""
    path = tmp_path / "reference.mix.h5"
    radius, longitude = np.meshgrid(
        np.linspace(0.1, 0.9, 5), np.deg2rad(np.arange(-22.5, 360, 45)), indexing="ij"
    )
    with h5py.File(path, "w") as source:
        source.attrs["UnitsID"] = "ReMIX"
        for name, values in (("X", radius * np.cos(longitude)), ("Y", radius * np.sin(longitude))):
            source.create_dataset(name, data=values).attrs["Units"] = "Ri"
        for index, (step, seconds) in enumerate(((17, 60.125), (18, 62.625), (20, 66.0))):
            history = source.create_group(f"Step#{step}")
            history.attrs.update(time=seconds, MJD=55_000 + seconds / 86_400)
            for hemisphere, voltage, fac in (("NORTH", 2.0, 3.0), ("SOUTH", -4.0, 5.0)):
                history.create_dataset(
                    f"Potential {hemisphere}", data=np.full((4, 8), voltage + index)
                ).attrs["Units"] = "kV"
                history.create_dataset(
                    f"Field-aligned current {hemisphere}", data=np.full((4, 8), fac + index)
                ).attrs["Units"] = "muA/m**2"
    return path


def test_remix_boundary_retains_potential_and_maps_parallel_current_to_radial(remix_history):
    """Check signs, j/B conservation, radial projection and clocks."""
    theta = np.array([20.0, 70.0, 110.0, 160.0])
    result = read_remix_boundary(
        remix_history,
        [17, 18, 20],
        theta,
        [30, 170, -120, -20],
        ionosphere_radius=6.5e6,
        boundary_radius=13e6,
    )
    expected_potential = np.array([2, 2, -4, -4])[:, None] + np.arange(3)
    np.testing.assert_allclose(result["potential"], expected_potential * 1e3, rtol=2e-15)
    # A negative terrestrial dipole points inward in the north and
    # outward in the south. Saved ReMIX FAC is parallel-positive.
    colatitude_I = np.arcsin(np.sqrt(0.5) * np.sin(np.deg2rad(theta)))
    B_I = np.sqrt(1 + 3 * np.cos(colatitude_I) ** 2) / (6.5e6) ** 3
    Br_M = -2 * np.cos(np.deg2rad(theta)) / (13e6) ** 3
    parallel = (np.array([3, 3, 5, 5])[:, None] + np.arange(3)) * 1e-6
    np.testing.assert_allclose(
        result["radial_current"], parallel * (Br_M / B_I)[:, None], rtol=2e-15
    )
    np.testing.assert_array_equal(result["time_seconds"], [60.125, 62.625, 66.0])
    np.testing.assert_array_equal(result["mjd"], 55_000 + result["time_seconds"] / 86_400)
    np.testing.assert_array_equal(result["steps"], [17, 18, 20])


def test_remix_boundary_does_not_extrapolate_unobserved_footpoints(remix_history):
    """A missing equatorial belt is not a zero-current observation."""
    with pytest.raises(ValueError, match="does not cover"):
        read_remix_boundary(
            remix_history, [17], [80, 100], [0, 0], ionosphere_radius=6.5e6, boundary_radius=7e6
        )


def test_potential_mapping_uses_native_zero_extension_without_reading_fac(remix_history):
    """Zero outside Kaiju's voltage map is not a FAC assumption."""
    with h5py.File(remix_history, "r+") as source:
        for hemisphere in ("NORTH", "SOUTH"):
            del source[f"Step#17/Field-aligned current {hemisphere}"]
    result = read_remix_boundary(
        remix_history,
        [17],
        [20, 80, 100, 160],
        [0, 0, 0, 0],
        ionosphere_radius=6.5e6,
        boundary_radius=7e6,
        fields=("potential",),
    )
    np.testing.assert_array_equal(result["potential_coverage"], [True, False, False, True])
    np.testing.assert_allclose(result["potential"].ravel(), [2000, 0, 0, -4000], atol=2e-12)
    assert "radial_current" not in result


def test_remix_boundary_requires_declared_voltage_units(remix_history):
    """Never silently treat a stored voltage as kilovolts."""
    with h5py.File(remix_history, "r+") as source:
        source["Step#17/Potential NORTH"].attrs["Units"] = "V"
    with pytest.raises(ValueError, match="kV units"):
        read_remix_boundary(
            remix_history, [17], [20], [0], ionosphere_radius=6.5e6, boundary_radius=13e6
        )


def test_belt_quadrature_retains_the_actual_missing_area():
    """Even coarse quadrature includes the unobserved belt exactly."""
    for order in (3, 8, 12):
        grid = boundary_quadrature([-1, -0.137, 0, 0.137, 1], order, 16)
        mu = np.cos(np.deg2rad(grid.theta))
        weights = grid.area_weights
        np.testing.assert_allclose(np.sum(weights), 4 * np.pi, rtol=2e-15)
        np.testing.assert_allclose(
            np.sum(weights[np.abs(mu) < 0.137]), 4 * np.pi * 0.137, rtol=2e-15
        )
        np.testing.assert_allclose(weights @ mu**2, 4 * np.pi / 3, rtol=2e-15)
        assert not np.any(mu == 0)


@pytest.fixture
def gap():
    """Resolve a small open/closed dipole-current space."""
    segments = dipole_gap_segments(
        [0, 0.25, 0.5, 0.75, 1],
        [0, 180, 360],
        inner_radius=6.5e6,
        outer_radius=13e6,
        dipole_moment=-8e15,
    )
    return DipoleGap(
        segments,
        SHBasis(6, 1),
        gauss_legendre_grid(11),
        np.linspace(6.5e6, 13e6, 9),
        current_quadrature_order=10,
        radial_quadrature_order=3,
    )


def test_reference_projection_has_one_gauge_and_preserves_the_scalar_drive(gap):
    """A correction obeying the scalar load leaves its drive fixed."""
    xp = get_array_module()
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    values = gap.voltage_basis.scalar_evaluation_operator(gap.grid) @ gap.voltage_embedding
    Y = values.to_matrix()
    area = gap.outer_radius**2 * xp.asarray(gap.grid.area_weights)
    gram = Y.T @ (area[:, None] * Y)
    admittance = boundary["admittance"].to_matrix()
    voltage = xp.asarray(np.random.default_rng(1).normal(size=values.input_shape + (3,))) * 1e3
    current_coefficients = xp.asarray(np.random.default_rng(2).normal(size=voltage.shape)) * 1e-8
    potential = values(voltage) + xp.asarray([1e4, -2e4, 5e3])
    current = values(current_coefficients)
    result = project_gap_reference(gap, boundary, potential, current)
    assert get_array_module(result["incoming_voltage"]) is xp
    expected = voltage - xp.linalg.solve(admittance, gram @ current_coefficients)
    np.testing.assert_allclose(result["incoming_voltage"], expected, rtol=2e-13, atol=2e-11)
    np.testing.assert_allclose(result["potential_remainder"], 0, atol=2e-11)
    np.testing.assert_allclose(result["current_remainder"], 0, atol=3e-22)
    delta_voltage = voltage / 3
    load_current = values(xp.linalg.solve(gram, admittance @ delta_voltage))
    changed = project_gap_reference(
        gap, boundary, potential + values(delta_voltage) + 2e4, current + load_current
    )
    np.testing.assert_allclose(changed["incoming_voltage"], expected, rtol=3e-13, atol=2e-11)

    unbalanced = project_gap_reference(gap, boundary, potential, current + 1e-8)
    np.testing.assert_allclose(unbalanced["net_current"], xp.sum(area) * 1e-8, rtol=1e-14)
    np.testing.assert_allclose(unbalanced["current_remainder"], 1e-8, rtol=1e-13)


def test_boundary_input_quadrature_is_independent_of_gap_resolution(gap):
    """Unresolved input harmonics must not alias into retained modes."""
    xp = get_array_module()
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    source_grid = gauss_legendre_grid(19)
    values = gap.voltage_basis.scalar_evaluation_operator(source_grid) @ gap.voltage_embedding
    voltage = xp.arange(1, values.input_shape[0] + 1)[:, None] * 50.0
    potential, current = values(voltage), values(voltage * 1e-11)
    reference = project_gap_reference(gap, boundary, potential, current, grid=source_grid)
    # P_13 is analytically orthogonal to every retained SH mode.
    high = xp.asarray(
        np.polynomial.legendre.Legendre.basis(13)(np.cos(np.deg2rad(source_grid.theta)))
    )[:, None]
    projected = project_gap_reference(
        gap, boundary, potential + 700 * high, current + 1e-7 * high, grid=source_grid
    )
    np.testing.assert_allclose(projected["voltage"], voltage, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(
        projected["incoming_voltage"], reference["incoming_voltage"], rtol=2e-12, atol=1e-9
    )
    np.testing.assert_allclose(projected["current_remainder"], 1e-7 * high, rtol=1e-11, atol=1e-21)


@pytest.mark.parametrize("fixed_load", [False, True])
def test_fixed_voltage_space_preserves_driver_under_magnetic_refinement(gap, fixed_load):
    """Magnetic refinement must not also change input fitting."""
    xp = get_array_module()
    refined = DipoleGap(
        gap.segments,
        SHBasis(8, 1),
        gap.grid,
        gap.shell_edges,
        current_quadrature_order=10,
        radial_quadrature_order=3,
        voltage_basis=gap.voltage_basis if fixed_load else None,
    )
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    potential = (1e3 * xp.cos(theta) ** 3)[:, None]
    current = (1e-8 * xp.cos(theta))[:, None]
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    projected = project_gap_reference(gap, boundary, potential, current)
    if fixed_load:
        boundary = refined.boundary_operators(xp.full(gap.grid.size, 1e-18))
        actual = project_gap_reference(refined, boundary, potential, current)
        for name in projected:
            np.testing.assert_allclose(projected[name], actual[name], rtol=1e-13, atol=1e-20)
    else:
        incoming = projected["incoming_voltage"]
        coefficients = gap.voltage_embedding(incoming)
        embedded = embed_incoming_voltage(gap.voltage_basis, coefficients, refined)
        values = gap.voltage_basis.scalar_evaluation_operator(gap.grid)(coefficients)
        refined_values = refined.voltage_basis.scalar_evaluation_operator(gap.grid)(
            refined.voltage_embedding(embedded)
        )
        np.testing.assert_allclose(refined_values, values, rtol=2e-12, atol=1e-9)
        np.testing.assert_allclose(
            refined.voltage_gradient(embedded),
            gap.voltage_gradient(incoming),
            rtol=3e-12,
            atol=1e-16,
        )


@pytest.mark.parametrize("method", ["exponential", "euler", "DOP853"])
@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("state_shape", [(1,), (2, 3)])
def test_gap_history_keeps_nonuniform_input_events_independent_of_output_times(
    method, materialized, state_shape
):
    """Full-shape forcing changes at input knots, not output times."""
    xp = get_array_module()
    size = int(np.prod(state_shape))
    if materialized:
        A = as_linear_map(
            xp.zeros((size, size)), input_shape=state_shape, output_shape=state_shape
        )
    else:
        A = LinearMap(
            (size, size),
            dtype=xp.float64,
            matvec=lambda x: 0 * x,
            rmatvec=lambda x: 0 * x,
            input_shape=state_shape,
            output_shape=state_shape,
        )
    inputs = np.array([60.125, 60.425, 61.25, 62.0])
    channels = xp.arange(1, size + 1).reshape(state_shape)
    forcing = channels[..., None] * xp.asarray([2, -3, 4, 999.0]) * 1e-9
    initial = channels * 7e-9
    times = np.array([60.125, 60.3, 60.425, 60.426, 61.0, 61.25, 61.8, 62.0])
    expected = np.broadcast_to(np.asarray(initial)[..., None], state_shape + (times.size,)).copy()
    for i, duration in enumerate(np.diff(inputs)):
        expected += np.asarray(forcing[..., i, None]) * np.clip(times - inputs[i], 0, duration)
    options = {"method": method}
    if method == "euler":
        options["dt"] = 0.07
    fine = evolve_gap_history(A, inputs, forcing, initial, times, **options)
    coarse = evolve_gap_history(A, inputs, forcing, initial, times[[2, 5, 7]], **options)
    np.testing.assert_allclose(fine, expected, rtol=2e-13, atol=1e-22)
    np.testing.assert_allclose(coarse, fine[..., [2, 5, 7]], rtol=2e-13, atol=1e-22)
    assert get_array_module(fine) is xp
    initial_only = evolve_gap_history(A, inputs, forcing, initial, inputs[:1], **options)
    np.testing.assert_array_equal(initial_only, initial[..., None])
    with pytest.raises(ValueError, match="within"):
        evolve_gap_history(A, inputs, forcing, initial, [inputs[-1] + 1], **options)
    with pytest.raises(ValueError, match="match the state operator"):
        evolve_gap_history(A, inputs, forcing[..., :-1], initial, times, **options)


@pytest.mark.parametrize("method", ["exponential", "euler", "DOP853"])
def test_gap_history_output_refinement_preserves_nonzero_state_feedback(method):
    """Output times do not restart steps or move input changes."""
    xp = get_array_module()
    rates = xp.arange(1, 7, dtype=float).reshape(2, 3) / 10
    A = as_linear_map(-xp.diag(rates.ravel()), input_shape=(2, 3), output_shape=(2, 3))
    inputs = np.array([3.1, 3.47, 4.21])
    forcing = rates[..., None] * xp.asarray([2, -3, 999.0]) * 1e-9
    initial = rates * 7e-9
    times = np.array([3.1, 3.3, 3.47, 3.475, 3.71, 4.21])
    options = {"method": method, "rtol": 1e-12, "atol": 1e-23}
    if method == "euler":
        options["dt"] = 0.073
    fine = evolve_gap_history(A, inputs, forcing, initial, times, **options)
    coarse = evolve_gap_history(A, inputs, forcing, initial, times[[1, 3, 5]], **options)
    truncated = evolve_gap_history(A, inputs, forcing, initial, times[:-1], **options)
    np.testing.assert_allclose(coarse, fine[..., [1, 3, 5]], rtol=2e-12, atol=1e-22)
    np.testing.assert_allclose(truncated, fine[..., :-1], rtol=2e-12, atol=1e-22)
    if method != "euler":
        duration = np.diff(inputs)
        equilibrium = xp.asarray([2, -3]) * 1e-9
        expected = initial
        for i in range(duration.size):
            expected = equilibrium[i] + (expected - equilibrium[i]) * xp.exp(-rates * duration[i])
        np.testing.assert_allclose(fine[..., -1], expected, rtol=2e-12, atol=1e-22)


@pytest.mark.parametrize("method", ["exponential", "euler", "DOP853"])
def test_gap_history_stops_at_last_requested_time(method, monkeypatch):
    """Advance through needed input events, not the unused tail."""
    xp = get_array_module()
    A = as_linear_map(xp.zeros((1, 1)))
    visited = []
    prepare = gap_workflow.prepare_linear_evolution

    def record_intervals(*args, **kwargs):
        advance = prepare(*args, **kwargs)

        def record_offsets(state, offsets):
            visited.append(np.asarray(offsets))
            return advance(state, offsets)

        return record_offsets

    monkeypatch.setattr(gap_workflow, "prepare_linear_evolution", record_intervals)
    values = evolve_gap_history(
        A,
        [0, 2, 10000],
        xp.asarray([[2.0, 3.0, 999.0]]),
        xp.asarray([5.0]),
        [1, 2.25],
        method=method,
        dt=0.1 if method == "euler" else None,
    )
    np.testing.assert_allclose(values, [[7.0, 9.75]], rtol=2e-14)
    assert len(visited) == 2
    np.testing.assert_array_equal(visited[0], [1, 2])
    np.testing.assert_array_equal(visited[1], [0.25])


def test_gap_history_changed_sheet_has_passive_scalar_load(gap, remix_history):
    """Read, project and evolve one fixed incoming boundary history."""
    xp = get_array_module()
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    direction = -xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    direction /= xp.linalg.norm(direction, axis=0)
    tensor = perpendicular_resistance_tensor(
        xp.full(gap.grid.size, 0.1), xp.full(gap.grid.size, 0.03), direction
    )
    resistance = pointwise_component_map(tensor[1:, 1:])
    boundary = gap.boundary_operators(xp.full(gap.grid.size, 1e-18))
    baseline = gap.evolution_operators(resistance, boundary)
    changed = gap.evolution_operators(1.25 * resistance, boundary)
    # Both the volume energy and the boundary traces must resolve
    # the current patches before choosing a unique equilibrium.
    assert np.linalg.cond(baseline["state"].to_matrix()) < 1e3
    samples = read_remix_boundary(
        remix_history,
        [17, 18, 20],
        gap.grid.theta,
        gap.grid.phi,
        ionosphere_radius=gap.inner_radius,
        boundary_radius=gap.outer_radius,
    )
    projected = project_gap_reference(
        gap, boundary, samples["potential"], samples["radial_current"]
    )
    chi = projected["incoming_voltage"]
    inputs = samples["time_seconds"]
    initial = xp.linalg.solve(baseline["state"].to_matrix(), -baseline["incoming"](chi[:, 0]))
    times = np.array([inputs[0], 61, inputs[1], 64, inputs[2]])
    forcing = baseline["incoming"](chi)
    reference = evolve_gap_history(baseline["state"], inputs, forcing, initial, times)
    identical = evolve_gap_history(
        baseline["state"], inputs, forcing, initial, times, method="DOP853", rtol=1e-12, atol=1e-21
    )
    result = evolve_gap_history(changed["state"], inputs, changed["incoming"](chi), initial, times)
    np.testing.assert_allclose(identical, reference, rtol=2e-10, atol=1e-20)
    assert np.linalg.norm(np.asarray(result - reference)) > 1e-12
    J = boundary["current_moments"](gap.outer_field(result))
    delta_J = boundary["current_moments"](gap.outer_field(result - reference))
    admittance = boundary["admittance"].to_matrix()
    load_power = xp.einsum("it,it->t", delta_J, xp.linalg.solve(admittance, delta_J))
    assert bool(xp.all(load_power >= 0))
    held = chi[:, np.searchsorted(inputs[1:], times, side="right").clip(max=1)]
    rate = changed["state"](result) + changed["incoming"](held)
    K = gap.sheet_current(result)
    sheet_power = xp.sum(
        gap.inner_radius**2
        * xp.asarray(gap.grid.area_weights)[None, :, None]
        * K
        * (1.25 * resistance)(K),
        axis=(0, 1),
    )
    boundary_power = xp.sum(J * (xp.linalg.solve(admittance, J) + held), axis=0)
    energy_rate = xp.sum(result * gap.energy_metric(rate), axis=0)
    np.testing.assert_allclose(energy_rate, -sheet_power - boundary_power, rtol=2e-11, atol=2e-7)
