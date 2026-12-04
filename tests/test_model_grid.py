"""Coefficient spaces and physical evaluation points are independent."""

import numpy as np
import pytest
from kompe import GlobalCSBasis, SHBasis, SphericalGrid, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import get_array_module

from pynamit import InputPreparation, Simulation
from pynamit.simulation.geometry import SimulationGeometry
from pynamit.workflows.prepared_inputs import load_prepared_inputs_into_simulation, run_from_inputs


def make_geometry(grid, **bases):
    """Construct a small radial-field experiment on explicit points."""
    return SimulationGeometry.from_bases(
        SHBasis(3, 2, mean_free=False),
        model_grid=grid,
        main_field_kind="radial",
        enable_pfac_coupling=False,
        area_weighted_least_squares=True,
        **bases,
    )


@pytest.mark.parametrize("storage", ["netcdf", "zarr"])
def test_sh_simulation_uses_and_restores_an_independent_model_grid(tmp_path, storage):
    """Uniform conductance gives the analytic harmonic decay rate."""
    grid = gauss_legendre_grid(7)
    geometry = make_geometry(grid)
    simulation = Simulation.from_geometry(geometry, integrator="exponential")
    simulation.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    initial = get_array_module().linspace(1e-9, 2e-9, geometry.poloidal_basis.coefficient_count)
    simulation.set_state(initial)
    for _, _ in simulation.iter_evolve_to_time(0.2, output_times=[], field_names=("induced_Br",)):
        pass
    degree = geometry.poloidal_basis.n
    decay = (5 / 34) * (2 * degree + 1) / (MU0 * simulation.config.RI)
    np.testing.assert_allclose(simulation.induced_Br, initial * np.exp(-0.2 * decay), rtol=2e-11)
    simulation.record_state()
    simulation.save(tmp_path, artifact_storage=storage)
    restored = Simulation.from_directory(tmp_path)
    assert restored.model_grid.shape == grid.shape
    assert restored.model_grid.analysis_signature == grid.analysis_signature
    assert restored.geometry.basis_definitions() == geometry.basis_definitions()
    for item in (simulation, restored):
        item.evolve_to_time(0.3, output_times=[], quiet=True)
    np.testing.assert_allclose(restored.induced_Br, simulation.induced_Br, rtol=1e-13)


def test_cs_conductance_is_projected_to_its_native_nodes():
    """Nodal coefficients belong to their basis, not the model grid."""
    cs = GlobalCSBasis(4)
    geometry = make_geometry(gauss_legendre_grid(7), conductance_basis=cs)
    inputs = InputPreparation.from_geometry(geometry)
    grid = cs.native_grid
    pedersen = 5 + 0.2 * np.cos(np.deg2rad(grid.theta))
    hall = 3 + 0.1 * np.sin(np.deg2rad(grid.phi))
    inputs.set_conductance(pedersen=pedersen, hall=hall, grid=grid)
    actual = inputs.input_series.get_entry("conductance", 0)
    np.testing.assert_allclose(
        actual["log_conductance_magnitude"], np.log(np.hypot(pedersen, hall))
    )
    np.testing.assert_allclose(actual["log_hall_to_pedersen_ratio"], np.log(hall / pedersen))
    assert inputs._input_projector.projection_transform("conductance").grid is grid


def test_default_cs_projection_reuses_the_physical_transform(tmp_path):
    """Matching native/model grids share fits after reload too."""
    original = InputPreparation(Nmax=2, Mmax=1, Ncs=4, horizontal_basis_kind="CS")
    original.save(tmp_path)
    for inputs in (original, InputPreparation.from_directory(tmp_path)):
        assert (
            inputs._input_projector.projection_transform("boundary_jr")
            is inputs.geometry.horizontal_transform
        )
        assert (
            inputs._input_projector.projection_transform("conductance")
            is inputs.geometry.horizontal_transform
        )


def test_prepared_coefficients_can_drive_a_different_model_grid(tmp_path):
    """Reuse coefficients independently of physical sampling points."""
    inputs = InputPreparation.from_geometry(make_geometry(gauss_legendre_grid(5)))
    grid = inputs.model_grid
    inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    inputs.save(tmp_path / "inputs")
    inputs.write_manifest()
    simulation = Simulation.from_geometry(make_geometry(gauss_legendre_grid(8)))
    assert load_prepared_inputs_into_simulation(simulation, inputs.input_directory) == [
        "conductance"
    ]
    simulation.evolve_to_time(0, initialize_from_equilibrium=False, quiet=True)
    options = dict(
        simulation_directory=tmp_path / "run", integrator="exponential", sample_equilibrium=False
    )
    run = run_from_inputs(inputs.input_directory, final_time=0.01, **options)
    assert run.model_grid.analysis_signature == inputs.model_grid.analysis_signature
    assert (
        run_from_inputs(inputs.input_directory, final_time=0.01, skip_completed=True, **options)
        is None
    )


def test_saved_model_grid_weights_are_part_of_trajectory_identity(tmp_path):
    """Reopening a trajectory must retain its quadrature rule."""
    grid = gauss_legendre_grid(5)
    inputs = InputPreparation.from_geometry(make_geometry(grid), input_directory=tmp_path)
    changed = SphericalGrid(theta=grid.theta, phi=grid.phi, area_weights=2 * grid.area_weights)
    with pytest.raises(ValueError, match="model grid"):
        InputPreparation.from_geometry(
            make_geometry(changed), input_directory=inputs.input_directory
        )


@pytest.mark.parametrize("old_norm", [None, "physical_surface_v1"])
def test_old_constraint_norm_is_readable_but_not_silently_resumed(tmp_path, old_norm):
    """Old histories remain readable and their inputs reusable."""
    from pynamit import SimulationResults

    inputs = InputPreparation.from_geometry(make_geometry(gauss_legendre_grid(5)))
    inputs.save(tmp_path)
    stored = inputs.artifact_store.load_dataset("settings")
    if old_norm is None:
        del stored.attrs["electrodynamic_constraint_norm"]
    else:
        stored.attrs["electrodynamic_constraint_norm"] = old_norm
    inputs.artifact_store.save_dataset(stored, "settings")
    old_results = SimulationResults.from_directory(tmp_path)
    assert old_results.settings.attrs["electrodynamic_constraint_norm"] == (old_norm or "apex")
    old_results.save()
    with pytest.raises(ValueError, match="older electrodynamic constraint norm"):
        Simulation.from_directory(tmp_path)
    fresh = Simulation.from_inputs(InputPreparation.from_directory(tmp_path))
    assert fresh.inputs.settings.attrs["electrodynamic_constraint_norm"] == "physical_vector_v1"


def test_cs_horizontal_fields_evolve_on_an_independent_model_grid(tmp_path):
    """Nodal fields and poloidal state keep their own axes."""
    from pynamit.simulation.electrodynamics.induction import induced_Br_time_derivative

    cs = GlobalCSBasis(4)
    geometry = make_geometry(gauss_legendre_grid(7), horizontal_basis=cs)
    simulation = Simulation.from_geometry(geometry, least_squares_solver="normal_pinv")
    simulation.inputs.set_conductance(
        pedersen=np.full(cs.coefficient_count, 5.0),
        hall=np.full(cs.coefficient_count, 3.0),
        grid=cs.native_grid,
    )
    simulation.inputs.set_boundary_jr(np.zeros(cs.coefficient_count), grid=cs.native_grid)
    assert simulation.model_grid.size != cs.coefficient_count
    assert (
        simulation.inputs._input_projector.projection_transform("boundary_jr").grid
        is cs.native_grid
    )
    xp = get_array_module()
    initial = xp.linspace(1e-9, 2e-9, geometry.poloidal_basis.coefficient_count)
    simulation.set_state(initial)
    rate = induced_Br_time_derivative(
        simulation.response, initial, xp.zeros((2, cs.coefficient_count))
    )
    simulation.evolve_to_time(0.001, dt=0.001, output_times=[], quiet=True)
    np.testing.assert_allclose(simulation.induced_Br, initial + 0.001 * rate, rtol=1e-12)
    simulation.save(tmp_path)
    restored = Simulation.from_directory(tmp_path)
    assert restored.geometry.horizontal_basis.coefficient_count == cs.coefficient_count
    assert restored.model_grid.analysis_signature == simulation.model_grid.analysis_signature


def test_nonlinear_conductance_converges_with_model_grid_oversampling():
    """Nonlinear resistance converges with denser model sampling."""
    from pynamit.simulation.electrodynamics.induction import induced_Br_time_derivative

    rates = []
    xp = get_array_module()
    for degree in (6, 10, 16, 32):
        geometry = make_geometry(gauss_legendre_grid(degree))
        simulation = Simulation.from_geometry(geometry)
        basis = geometry.conductance_basis
        magnitude = np.where(basis.n == 0, np.log(np.hypot(5, 3)), 0.0)
        magnitude[(basis.n == 3) & (basis.m == 2)] = 0.8
        ratio = np.where(basis.n == 0, np.log(3 / 5), 0.0)
        simulation.inputs.set_coefficients(
            "conductance",
            {"log_conductance_magnitude": magnitude, "log_hall_to_pedersen_ratio": ratio},
        )
        initial = xp.linspace(1e-9, 2e-9, geometry.poloidal_basis.coefficient_count)
        rates.append(
            np.asarray(
                induced_Br_time_derivative(
                    simulation.response,
                    initial,
                    xp.zeros((2, geometry.horizontal_basis.coefficient_count)),
                )
            )
        )
    errors = [np.linalg.norm(rate - rates[-1]) / np.linalg.norm(rates[-1]) for rate in rates[:-1]]
    assert errors[1] < errors[0] * 0.05
    assert errors[2] < errors[1] * 0.05
    assert errors[2] < 1e-9
