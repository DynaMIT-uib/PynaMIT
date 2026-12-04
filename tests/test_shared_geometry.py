"""Reusable numerical objects with independent experiment histories."""

import numpy as np
import pytest
from kompe import GlobalCSBasis, SHBasis
from kompe.basis import BasisSubset
from kompe.cache import PersistentArrayCache
from kompe.math import backend_context

from pynamit import InputPreparation, Simulation, SimulationConfig, SimulationGeometry
from pynamit.results import OutputEvaluation, SimulationResults, evaluate_projected_input
from pynamit.simulation.config import SIMULATION_SCHEMA_VERSION


def _version_four_settings(config):
    """Construct the historical SH/CS recipe for archive tests."""
    settings = config.to_dataset()
    settings.attrs.update(
        simulation_schema_version=4,
        Nmax=2,
        Mmax=1,
        Ncs=4,
        horizontal_basis_kind="SH",
        conductance_projection_basis="SH",
    )
    for key in ("boundary_jr", "boundary_Br", "u", "Q_eff", "E_neutral_wind"):
        mapping = settings.attrs.pop(f"{key}_remapping")
        settings.attrs[f"{key}_projection_basis"] = "SH" if mapping == "direct" else mapping
    return settings


@pytest.mark.parametrize("horizontal", ["SH", "CS"])
@pytest.mark.parametrize("mean_free", [False, True])
def test_existing_bases_define_the_geometry_and_saved_spaces(tmp_path, horizontal, mean_free):
    """Both construction paths define identical field spaces."""
    sh = SHBasis(
        2, 1, mean_free=mean_free, operator_cache=PersistentArrayCache(tmp_path / "cache")
    )
    cs = GlobalCSBasis(4)
    geometry = SimulationGeometry.from_bases(
        sh,
        model_grid=cs.native_grid,
        horizontal_basis=cs if horizontal == "CS" else None,
        main_field_kind="radial",
        enable_pfac_coupling=False,
    )
    simulation = Simulation.from_geometry(geometry)
    reference = Simulation.from_config(
        simulation.config, Nmax=2, Mmax=1, Ncs=4, horizontal_basis_kind=horizontal
    )
    assert simulation.geometry is geometry
    assert geometry.model_grid is cs.native_grid
    assert geometry.poloidal_basis is sh.with_mean_free(True)
    assert simulation.operator_cache is sh.operator_cache
    assert "surface_to_poloidal_operator" not in geometry.__dict__
    for key, names in simulation.inputs.schema.input_variables.items():
        for name in names:
            assert (
                simulation.inputs.input_series.get_field_space(key, name).signature
                == reference.inputs.input_series.get_field_space(key, name).signature
            )
    coeffs = np.linspace(-1e-6, 1e-6, geometry.horizontal_basis.coefficient_count)
    for run in (simulation, reference):
        run.inputs.set_coefficients("boundary_jr", coeffs)
    np.testing.assert_allclose(
        evaluate_projected_input(simulation.results, "boundary_jr", 0)["boundary_jr"],
        evaluate_projected_input(reference.results, "boundary_jr", 0)["boundary_jr"],
    )
    simulation.save(tmp_path / "saved", artifact_storage="netcdf")
    reopened = SimulationResults.from_directory(tmp_path / "saved")
    for key, names in simulation.inputs.schema.input_variables.items():
        for name in names:
            assert (
                simulation.inputs.input_series.get_field_space(key, name).signature
                == reopened.input_series.get_field_space(key, name).signature
            )


def test_shared_geometry_reuses_operators_not_histories_or_run_controls():
    """An integrator change leaves sibling experiments untouched."""
    geometry = SimulationGeometry.from_config(SimulationConfig(), Nmax=2, Mmax=1, Ncs=4)
    preparation = InputPreparation.from_geometry(geometry)
    preparation.set_coefficients(
        "boundary_jr", np.ones(geometry.horizontal_basis.coefficient_count)
    )
    first = Simulation.from_inputs(preparation, integrator="exponential")
    second = Simulation.from_inputs(first.inputs, save_equilibria=False)
    assert first.geometry is second.geometry is preparation.geometry
    assert (
        first.geometry.horizontal_transform
        is preparation._input_projector.projection_transform("boundary_jr")
    )
    operator = first.geometry.surface_to_poloidal_operator
    operator.to_array()
    assert second.geometry.surface_to_poloidal_operator is operator
    assert second.config.integrator == "exponential"
    assert first.config.save_equilibria and not second.config.save_equilibria
    assert second.results is not first.results
    first.inputs["boundary_jr"]["SH_boundary_jr"].values[:] = 5
    np.testing.assert_allclose(second.inputs["boundary_jr"]["SH_boundary_jr"], 1)


@pytest.mark.parametrize("setting", ["RI", "main_field_B0", "area_weighted_least_squares"])
def test_changed_physics_reuses_bases_but_not_physical_operators(setting):
    """Changed assumptions start fresh physical caches."""
    geometry = SimulationGeometry.from_config(
        SimulationConfig(main_field_kind="radial", main_field_B0=4e-5), Nmax=2, Mmax=1, Ncs=4
    )
    original = geometry.surface_laplacian_operator
    value = {"RI": geometry.RI * 1.1, "main_field_B0": 5e-5, "area_weighted_least_squares": True}[
        setting
    ]
    config = SimulationConfig.from_geometry(
        geometry, fac_integration_radii=None, **{setting: value}
    )
    changed = geometry.with_config(config)
    assert changed is not geometry
    assert changed.poloidal_basis is geometry.poloidal_basis
    assert changed.model_grid is geometry.model_grid
    assert "surface_laplacian_operator" not in changed.__dict__
    reference = SimulationGeometry.from_config(config, Nmax=2, Mmax=1, Ncs=4)
    np.testing.assert_allclose(
        changed.surface_laplacian_operator.to_matrix(),
        reference.surface_laplacian_operator.to_matrix(),
    )
    assert geometry.surface_laplacian_operator is original
    assert (changed.horizontal_transform is geometry.horizontal_transform) == (
        setting != "area_weighted_least_squares"
    )


def test_basis_objects_reject_conflicting_storage_descriptions():
    """The on-disk metadata cannot reinterpret supplied coefficients."""
    sh, cs = SHBasis(2, 1), GlobalCSBasis(4)
    with pytest.raises(ValueError, match="Resolution"):
        SimulationGeometry.from_bases(sh, model_grid=cs.native_grid, Nmax=3)
    geometry = SimulationGeometry.from_bases(sh, model_grid=cs.native_grid)
    with pytest.raises(TypeError, match="Ncs"):
        Simulation.from_geometry(geometry, Ncs=8)


@pytest.mark.parametrize("variant", ["unnormalized_SH", "permuted_horizontal_SH"])
@pytest.mark.parametrize("storage", ["netcdf", "zarr"])
def test_alternative_bases_preserve_evolution_and_saved_coordinates(tmp_path, variant, storage):
    """Save and reopen the actual basis, not its resolution alone."""
    cs = GlobalCSBasis(4)
    sh = SHBasis(3, 2, schmidt_quasi_normalized=variant != "unnormalized_SH")
    horizontal = sh.with_mean_free(True)
    if variant == "permuted_horizontal_SH":
        horizontal = BasisSubset(horizontal, np.arange(horizontal.coefficient_count)[::-1])
    geometry = SimulationGeometry.from_bases(
        sh,
        model_grid=cs.native_grid,
        horizontal_basis=horizontal,
        main_field_kind="radial",
        enable_pfac_coupling=False,
    )
    experiment = Simulation.from_geometry(geometry, integrator="exponential")
    reference = Simulation.from_config(experiment.config, Nmax=3, Mmax=2, Ncs=4)
    grid = cs.native_grid
    theta = np.deg2rad(grid.theta)
    phi = np.deg2rad(grid.phi)
    current = 1e-7 * np.sin(theta) * np.cos(phi)
    Br = 1e-9 * np.cos(theta)
    for simulation in (experiment, reference):
        simulation.inputs.set_conductance(
            pedersen=5.0 + np.zeros(grid.size), hall=8.0 + np.zeros(grid.size), grid=grid
        )
        simulation.inputs.set_boundary_jr(current, grid=grid)
        initial = simulation.geometry.horizontal_transform.with_basis(
            simulation.geometry.poloidal_basis
        ).analyze_scalar(Br)
        simulation.set_state(initial)
        simulation.evolve_to_time(0.002, output_interval=0.001, quiet=True)
    fields = OutputEvaluation(geometry).evaluate(experiment.output_coefficients())
    expected = OutputEvaluation(reference.geometry).evaluate(reference.output_coefficients())
    for name in fields:
        np.testing.assert_allclose(fields[name], expected[name], rtol=2e-10, atol=1e-15)
    experiment.save(tmp_path, artifact_storage=storage)
    reopened = Simulation.from_directory(tmp_path)
    assert reopened.geometry.basis_definitions() == geometry.basis_definitions()
    if variant == "permuted_horizontal_SH":
        assert reopened.geometry.horizontal_basis.parent_basis is reopened.geometry.poloidal_basis
    else:
        assert reopened.geometry.horizontal_basis is reopened.geometry.poloidal_basis
    for name, values in experiment.output_coefficients().items():
        np.testing.assert_array_equal(reopened.output_coefficients()[name], values)
    for simulation in (experiment, reopened):
        simulation.evolve_to_time(0.003, output_interval=0.001, quiet=True)
    np.testing.assert_array_equal(reopened.induced_Br, experiment.induced_Br)


def test_geometry_does_not_inherit_experiment_controls():
    """One spatial context can seed independent experiment policies."""
    source = SimulationConfig(integrator="exponential", t0="2001-05-12")
    geometry = SimulationGeometry.from_config(source, Nmax=2, Mmax=1, Ncs=4)
    first = Simulation.from_geometry(geometry, t0=source.t0, integrator="RK45")
    second = Simulation.from_geometry(geometry, t0="2001-05-13", integrator="euler")
    assert first.geometry is second.geometry is geometry
    assert first.config.t0 != second.config.t0
    assert (
        first.config.main_field_epoch == second.config.main_field_epoch == source.main_field_epoch
    )
    assert first.config.integrator == "RK45"
    assert second.config.integrator == "euler"
    settings = geometry.physical_settings
    settings["RI"] *= 1.1
    assert SimulationConfig.from_geometry(geometry).RI == source.RI
    with pytest.raises(ValueError, match="experiment controls"):
        SimulationGeometry.from_bases(
            SHBasis(2, 1), model_grid=GlobalCSBasis(4).native_grid, integrator="euler"
        )


def test_prepared_workflow_preserves_custom_bases_and_rejects_wrong_coordinates(tmp_path):
    """The script workflow must preserve actual coefficient bases."""
    from pynamit import InputPreparation
    from pynamit.workflows.prepared_inputs import (
        load_prepared_inputs_into_simulation,
        run_from_inputs,
    )

    geometry = SimulationGeometry.from_bases(
        SHBasis(2, 1, mean_free=False, schmidt_quasi_normalized=False),
        model_grid=GlobalCSBasis(4).native_grid,
        main_field_kind="radial",
        enable_pfac_coupling=False,
    )
    inputs = InputPreparation.from_geometry(geometry, input_directory=tmp_path / "inputs")
    grid = inputs.model_grid
    inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    inputs.write_manifest()
    simulation = run_from_inputs(
        inputs.input_directory,
        simulation_directory=tmp_path / "simulation",
        final_time=0.001,
        integrator="exponential",
        sample_equilibrium=False,
    )
    assert simulation.geometry.basis_definitions() == geometry.basis_definitions()
    wrong = Simulation.from_config(inputs.config, Nmax=2, Mmax=1, Ncs=4)
    with pytest.raises(ValueError, match="basis"):
        load_prepared_inputs_into_simulation(wrong, inputs.input_directory)
    with pytest.raises(ValueError, match="bases"):
        InputPreparation.from_geometry(wrong.geometry, input_directory=inputs.input_directory)


def test_equivalent_basis_objects_can_reopen_the_same_archive(tmp_path):
    """Canonical SH subsets retain the same coefficient coordinates."""
    from pynamit import InputPreparation

    original = InputPreparation(Nmax=2, Mmax=1, Ncs=4, input_directory=tmp_path)
    geometry = SimulationGeometry.from_bases(
        SHBasis(2, 1),
        model_grid=GlobalCSBasis(4).native_grid,
        **original.geometry.physical_settings,
    )
    # One geometry uses a standalone mean-free SH basis, the other a
    # subset of the full basis. Both can read the same archive.
    assert geometry.basis_definitions() != original.geometry.basis_definitions()
    reopened = InputPreparation.from_geometry(geometry, input_directory=tmp_path)
    reopened.save()
    assert (
        InputPreparation.from_directory(tmp_path).geometry.basis_definitions()
        == geometry.basis_definitions()
    )


def test_legacy_prepared_inputs_keep_standard_coordinates_and_can_resume(tmp_path):
    """Legacy recipes retain their coefficient coordinates on resume."""
    import json

    from pynamit import InputPreparation
    from pynamit.simulation.input_manifest import INPUT_MANIFEST_FILENAME, prepared_input_contract
    from pynamit.storage import ArtifactStore
    from pynamit.workflows.prepared_inputs import (
        load_prepared_inputs_into_simulation,
        run_from_inputs,
    )

    inputs = InputPreparation.from_config(
        SimulationConfig(main_field_kind="radial", enable_pfac_coupling=False),
        Nmax=2,
        Mmax=1,
        Ncs=4,
        input_directory=tmp_path / "inputs",
    )
    grid = inputs.model_grid
    inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    legacy = _version_four_settings(inputs.config)
    ArtifactStore(inputs.input_directory).save_dataset(legacy, "settings")
    (tmp_path / "inputs" / INPUT_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "kind": "pynamit_prepared_inputs",
                "version": 7,
                "input_contract": prepared_input_contract(legacy, ["conductance"]),
            }
        )
    )
    geometry = SimulationGeometry.from_bases(
        SHBasis(2, 1, mean_free=False, schmidt_quasi_normalized=False),
        model_grid=GlobalCSBasis(4).native_grid,
        **inputs.geometry.physical_settings,
    )
    wrong = Simulation.from_geometry(geometry)
    with pytest.raises(ValueError, match="basis"):
        load_prepared_inputs_into_simulation(wrong, inputs.input_directory)
    options = dict(
        simulation_directory=tmp_path / "simulation",
        integrator="exponential",
        sample_equilibrium=False,
    )
    first = run_from_inputs(inputs.input_directory, final_time=0.001, **options)
    continued = run_from_inputs(inputs.input_directory, final_time=0.002, **options)
    assert continued.current_time == 0.002
    assert continued.geometry.basis_definitions() == first.geometry.basis_definitions()
    assert (
        run_from_inputs(inputs.input_directory, final_time=0.002, skip_completed=True, **options)
        is None
    )


@pytest.mark.parametrize("storage", ["netcdf", "zarr"])
@pytest.mark.parametrize("version", [4, 5, 6])
def test_legacy_archive_is_readable_and_upgrades_explicitly(tmp_path, storage, version):
    """Read old files unchanged; save with actual basis metadata."""
    from pynamit import InputPreparation
    from pynamit.simulation.input_manifest import validate_input_manifest
    from pynamit.storage import ArtifactStore

    original = Simulation(
        Nmax=2, Mmax=1, Ncs=4, main_field_kind="radial", enable_pfac_coupling=False
    )
    grid = original.model_grid
    original.inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 3.0), grid=grid
    )
    original.evolve_to_time(0, initialize_from_equilibrium=False, quiet=True)
    original.save(tmp_path, artifact_storage=storage)
    store = ArtifactStore(tmp_path, preferred_dataset_storage=storage)
    legacy = _version_four_settings(original.config)
    if version == 5:
        import json

        from kompe.basis_io import bases_to_dict

        legacy.attrs["simulation_schema_version"] = 5
        legacy.attrs["basis_definitions"] = json.dumps(
            bases_to_dict(
                {
                    "sh_basis": original.geometry.conductance_basis,
                    "cs_basis": GlobalCSBasis(4),
                    "poloidal_basis": original.geometry.poloidal_basis,
                    "horizontal_basis": original.geometry.horizontal_basis,
                }
            )
        )
    elif version == 6:
        legacy = original.inputs.settings
        legacy.attrs["simulation_schema_version"] = 6
        # The archive's older physical constraint norm is independent
        # of its versioned basis/storage layout.
        legacy.attrs.pop("electrodynamic_constraint_norm")
    legacy.attrs.pop("alfven_speed")
    store.save_dataset(legacy, "settings")
    reopened = SimulationResults.from_directory(tmp_path)
    assert reopened.config.alfven_speed is None
    assert store.load_dataset("settings").attrs["simulation_schema_version"] == version
    np.testing.assert_array_equal(
        reopened.output_series.get_entry("dynamic", 0)["induced_Br"], original.induced_Br
    )
    inputs = InputPreparation.from_directory(tmp_path)
    inputs.write_manifest()
    saved = store.load_dataset("settings")
    assert saved.attrs["simulation_schema_version"] == SIMULATION_SCHEMA_VERSION
    assert "basis_definitions" in saved.attrs
    validate_input_manifest(tmp_path, saved, require=True)
    reopened.save()
    with pytest.raises(ValueError, match="older electrodynamic constraint norm"):
        Simulation.from_directory(tmp_path)
    assert (
        Simulation.from_inputs(inputs).geometry.basis_definitions()
        == original.geometry.basis_definitions()
    )


@pytest.mark.requires_jax
def test_geometry_reuse_across_backends_retains_bases_not_array_caches():
    """The new backend gets fresh physical and transform operators."""
    import jax

    with backend_context("numpy"):
        geometry = SimulationGeometry.from_config(SimulationConfig(), Nmax=2, Mmax=1, Ncs=4)
        original = geometry.induced_Br_to_poloidal_potential_operator.to_matrix()
        _ = geometry.horizontal_transform.scalar_synthesis_array
    with backend_context("jax"):
        changed = geometry.with_config(SimulationConfig.from_geometry(geometry))
        assert changed.poloidal_basis is geometry.poloidal_basis
        assert changed.horizontal_transform is not geometry.horizontal_transform
        values = changed.induced_Br_to_poloidal_potential_operator.to_matrix()
        assert isinstance(values, jax.Array)
        assert isinstance(changed.horizontal_transform.scalar_synthesis_array, jax.Array)
        np.testing.assert_array_equal(values, original)


@pytest.mark.requires_jax
def test_lazy_physical_operators_do_not_capture_stepper_tracers():
    """Independent JIT kernels may safely share a fresh geometry."""
    import jax

    from pynamit.simulation.electrodynamics import induction

    with backend_context("jax"):
        simulation = Simulation(
            Nmax=2, Mmax=1, Ncs=4, main_field_kind="radial", enable_pfac_coupling=False
        )
        shape = simulation.results.schema.input_field_spaces["conductance"].shape
        simulation.inputs.set_coefficients(
            "conductance",
            {
                "log_conductance_magnitude": np.zeros(shape),
                "log_hall_to_pedersen_ratio": np.zeros(shape),
            },
        )
        response = simulation.response
        xp = jax.numpy
        values = xp.ones(simulation.geometry.poloidal_basis.coefficient_count) * 1e-9
        forcing = xp.zeros((2, simulation.geometry.horizontal_basis.coefficient_count))
        step = induction.build_induction_stepper(response, forcing, dt=1e-4)
        actual = next(step(values, [2e-4]))[..., 0]
        single = jax.jit(
            lambda values: induction.evolve_induced_Br(response, values, 1e-4, forcing, dt=1e-4)
        )
        expected = single(single(values))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-22)
