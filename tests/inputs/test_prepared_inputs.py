"""Tests for prepared input package helpers."""

import json
import shutil

import numpy as np
import pytest
import xarray as xr
from kompe.constants import EARTH_RADIUS_M
from kompe.math import content_fingerprint
from tests import example_scenario

import pynamit
from pynamit.coordinates import decimal_year
from pynamit.external_inputs.coordinates import PYNAMIT_CENTERED_DIPOLE_110KM
from pynamit.external_inputs.provider_definitions import (
    BOUNDARY_JR_PROVIDER_SPEC,
    CONDUCTANCE_PROVIDER_SPEC,
    NEUTRAL_WIND_PROVIDER_SPEC,
)
from pynamit.geomagnetism import MainField
from pynamit.simulation.config import SimulationConfig
from pynamit.simulation.input_manifest import (
    INPUT_MANIFEST_FILENAME,
    available_prepared_inputs,
    clear_prepared_input_package,
    input_dataset_requirements,
    prepared_input_contract,
    read_input_manifest,
    validate_input_manifest,
    validate_prepared_input_compatibility,
    write_input_manifest,
)
from pynamit.simulation.simulation import Simulation
from pynamit.storage import ArtifactStore
from pynamit.workflows import example_inputs as example_inputs_module
from pynamit.workflows.prepared_inputs import (
    SIMULATION_MANIFEST_FILENAME,
    load_prepared_inputs_into_simulation,
    run_from_inputs,
)

prepare_example_inputs = example_scenario.prepare_example_inputs


def test_saved_cap_current_domain_is_inherited_and_enforced(tmp_path, backend):
    """File and in-memory workflows agree on where current is data."""
    config = SimulationConfig(
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=45.0,
    )
    preparation = pynamit.InputPreparation.from_config(config, Nmax=2, Mmax=1, Ncs=4)
    space = preparation.schema.input_field_spaces["boundary_jr"]
    preparation.set_coefficients("boundary_jr", np.zeros(space.shape))
    preparation["boundary_jr"].attrs["minimum_magnetic_latitude_deg"] = 45.0
    preparation.set_conductance(
        pedersen=np.full(preparation.model_grid.size, 5.0),
        hall=np.full(preparation.model_grid.size, 3.0),
        grid=preparation.model_grid,
    )
    preparation.save(tmp_path / "inputs", artifact_storage="netcdf")
    preparation.write_manifest(source="test")
    simulation = run_from_inputs(
        preparation.input_directory,
        simulation_directory=tmp_path / "inherited",
        final_time=0.0,
        run_dynamic=False,
        artifact_storage="netcdf",
    )
    assert simulation.config.enable_interhemispheric_coupling
    assert simulation.config.interhemispheric_coupling_latitude == 45.0
    assert simulation.inputs["boundary_jr"].attrs["minimum_magnetic_latitude_deg"] == 45.0

    with pytest.raises(ValueError, match="prescribed only poleward"):
        run_from_inputs(
            preparation.input_directory,
            simulation_directory=tmp_path / "global",
            final_time=0.0,
            enable_interhemispheric_coupling=False,
            artifact_storage="netcdf",
        )
    uncoupled = Simulation(Nmax=2, Mmax=1, Ncs=4, enable_pfac_coupling=False)
    with pytest.raises(ValueError, match="prescribed only poleward"):
        load_prepared_inputs_into_simulation(uncoupled, preparation.input_directory)


def test_saved_fit_policy_is_inherited_or_explicitly_overridden(tmp_path):
    """Saved inputs and response fits retain their solver settings."""
    preparation = pynamit.InputPreparation(
        tmp_path / "inputs",
        Nmax=2,
        Mmax=1,
        Ncs=4,
        main_field_kind="radial",
        least_squares_solver="lsmr",
        least_squares_tolerance=1e-9,
        least_squares_preconditioner="jacobi",
        artifact_storage="netcdf",
    )
    preparation.set_coefficients(
        "boundary_jr", np.zeros(preparation.schema.input_field_spaces["boundary_jr"].shape)
    )
    conductance_shape = preparation.schema.input_field_spaces["conductance"].shape
    preparation.set_coefficients(
        "conductance",
        {
            "log_conductance_magnitude": np.zeros(conductance_shape),
            "log_hall_to_pedersen_ratio": np.zeros(conductance_shape),
        },
    )
    preparation.write_manifest(source="test")
    for name, overrides in (
        ("inherited", {}),
        (
            "overridden",
            {
                "least_squares_solver": "svd",
                "least_squares_tolerance": 1e-8,
                "least_squares_preconditioner": "none",
            },
        ),
    ):
        simulation = run_from_inputs(
            preparation.input_directory,
            simulation_directory=tmp_path / name,
            final_time=0.0,
            run_dynamic=True,
            sample_equilibrium=False,
            initialize_from_equilibrium=False,
            **overrides,
        )
        expected_algorithm = overrides.get("least_squares_solver", "lsmr")
        expected_tolerance = overrides.get("least_squares_tolerance", 1e-9)
        assert simulation.config.least_squares_solver == expected_algorithm
        assert simulation.config.least_squares_tolerance == expected_tolerance
        assert simulation.config.least_squares_preconditioner == (
            "jacobi" if name == "inherited" else None
        )
        saved = SimulationConfig.from_settings(simulation.results.settings)
        assert saved.least_squares_tolerance == expected_tolerance


def test_geographic_wind_is_rotated_into_model_coordinates():
    """Prepared dipole winds transform positions and components."""
    main_field = MainField(kind="dipole", epoch=2020)
    lat = np.array([20.0, 60.0])
    lon = np.array([-30.0, 80.0])
    u_theta = np.array([[10.0, 20.0], [30.0, 40.0]])
    u_phi = np.array([[5.0, 6.0], [7.0, 8.0]])

    theta_model, phi_model, model_lat, model_lon = (
        example_inputs_module._wind_to_model_coordinates(main_field, u_theta, u_phi, lat, lon)
    )
    expected_lat, expected_lon = main_field.geo_to_model_coordinates(lat, lon)
    vector_lat = np.broadcast_to(lat, u_theta.shape)
    vector_lon = np.broadcast_to(lon, u_theta.shape)
    _, _, expected_east, expected_north = main_field.geo_to_model_coordinates(
        vector_lat, vector_lon, east=u_phi, north=-u_theta
    )

    np.testing.assert_allclose(model_lat, expected_lat)
    np.testing.assert_allclose(model_lon, expected_lon)
    np.testing.assert_allclose(theta_model, -expected_north)
    np.testing.assert_allclose(phi_model, expected_east)


def test_default_inputs_share_one_provider_coordinate_cache(tmp_path, monkeypatch):
    """Hardy, AMPS, and HWM receive one shared coordinate set."""
    captured = {"coordinate_sets": []}
    original_set_conductance = example_inputs_module.InputPreparation.set_conductance
    original_set_boundary_jr = example_inputs_module.InputPreparation.set_boundary_jr
    original_set_neutral_wind = example_inputs_module.InputPreparation.set_neutral_wind

    def fake_conductance(_date, lat=None, lon=None, *, coordinates, kp, starlight):
        assert lat is None and lon is None
        assert kp == example_scenario.KP
        assert starlight == example_scenario.STARLIGHT_CONDUCTANCE_S
        captured["coordinate_sets"].append(coordinates)
        geographic_grid = coordinates.geographic_grid
        values = np.ones(geographic_grid.size)
        return values, values, geographic_grid.lat, geographic_grid.lon

    def fake_boundary_jr(_date, lat=None, lon=None, *, coordinates, v, By, Bz, tilt, f107, minlat):
        assert lat is None and lon is None
        assert v == example_scenario.SOLAR_WIND_SPEED_KM_S
        assert By == example_scenario.IMF_BY_NT
        assert Bz == example_scenario.IMF_BZ_NT
        assert tilt == example_scenario.DIPOLE_TILT_DEG
        assert f107 == example_scenario.F107_SFU
        assert minlat == example_scenario.AMPS_MIN_LATITUDE_DEG
        captured["coordinate_sets"].append(coordinates)
        geographic_grid = coordinates.geographic_grid
        return np.zeros(geographic_grid.size), geographic_grid.lat, geographic_grid.lon

    def fake_wind(_date, lat=None, lon=None, *, coordinates, ap):
        assert lat is None and lon is None
        assert ap == example_scenario.HWM_AP
        captured["coordinate_sets"].append(coordinates)
        geographic_grid = coordinates.geographic_grid
        return (
            np.zeros(geographic_grid.size),
            np.ones(geographic_grid.size),
            geographic_grid.lat,
            geographic_grid.lon,
            None,
        )

    def capture_set_conductance(self, *, grid, **kwargs):
        captured["conductance_storage"] = (grid.lat.copy(), grid.lon.copy())
        return original_set_conductance(self, grid=grid, **kwargs)

    def capture_set_boundary_jr(self, *args, grid, **kwargs):
        captured["boundary_jr_storage"] = (grid.lat.copy(), grid.lon.copy())
        return original_set_boundary_jr(self, *args, grid=grid, **kwargs)

    def capture_set_neutral_wind(self, *args, grid, **kwargs):
        captured["wind_storage"] = (grid.lat.copy(), grid.lon.copy())
        return original_set_neutral_wind(self, *args, grid=grid, **kwargs)

    monkeypatch.setattr(example_inputs_module, "get_conductance_inputs", fake_conductance)
    monkeypatch.setattr(example_inputs_module, "get_boundary_jr_inputs", fake_boundary_jr)
    monkeypatch.setattr(example_inputs_module, "get_wind_inputs", fake_wind)
    monkeypatch.setattr(
        example_inputs_module.InputPreparation, "set_conductance", capture_set_conductance
    )
    monkeypatch.setattr(
        example_inputs_module.InputPreparation, "set_boundary_jr", capture_set_boundary_jr
    )
    monkeypatch.setattr(
        example_inputs_module.InputPreparation, "set_neutral_wind", capture_set_neutral_wind
    )

    prepared = prepare_example_inputs(
        tmp_path / "inputs",
        Nmax=2,
        Mmax=1,
        Ncs=8,
        use_boundary_jr=True,
        use_wind=True,
        artifact_storage="netcdf",
    )
    assert isinstance(prepared, pynamit.InputPreparation)
    assert not hasattr(prepared, "_time_evolution")
    assert not hasattr(prepared, "outputs")
    assert not hasattr(prepared, "response")
    assert len(captured["coordinate_sets"]) == 3
    assert (
        captured["coordinate_sets"][0]
        is captured["coordinate_sets"][1]
        is captured["coordinate_sets"][2]
    )
    coordinates = captured["coordinate_sets"][0]
    assert (
        coordinates.sample_grid(CONDUCTANCE_PROVIDER_SPEC.request_coordinate_convention)
        is coordinates.sample_grid(BOUNDARY_JR_PROVIDER_SPEC.request_coordinate_convention)
        is coordinates.sample_grid(NEUTRAL_WIND_PROVIDER_SPEC.request_coordinate_convention)
    )

    model_grid = prepared.model_grid
    expected_geo = prepared.main_field.model_to_geo_coordinates(model_grid.lat, model_grid.lon)
    np.testing.assert_allclose(coordinates.geographic_grid.lat, expected_geo[0])
    np.testing.assert_allclose(coordinates.geographic_grid.lon, expected_geo[1])
    assert coordinates.model_grid.coordinate_convention is PYNAMIT_CENTERED_DIPOLE_110KM
    assert coordinates.model_epoch == pytest.approx(prepared.main_field.epoch)
    np.testing.assert_allclose(coordinates.model_grid.lat, model_grid.lat)
    np.testing.assert_allclose(coordinates.model_grid.lon, model_grid.lon)

    for name in ("conductance_storage", "boundary_jr_storage", "wind_storage"):
        np.testing.assert_allclose(captured[name][0], model_grid.lat)
        np.testing.assert_allclose(captured[name][1], model_grid.lon)
    assert "surface_to_poloidal_operator" not in prepared.geometry.__dict__


def test_adapter_cannot_return_another_geographic_grid(tmp_path, monkeypatch):
    """An adapter cannot silently remap the geographic grid."""

    def wrong_conductance(_date, lat=None, lon=None, *, coordinates, kp, starlight):
        assert lat is None and lon is None
        assert kp == example_scenario.KP
        assert starlight == example_scenario.STARLIGHT_CONDUCTANCE_S
        geographic_grid = coordinates.geographic_grid
        values = np.ones(geographic_grid.size)
        return values, values, geographic_grid.lat + 0.5, geographic_grid.lon

    monkeypatch.setattr(example_inputs_module, "get_conductance_inputs", wrong_conductance)

    with pytest.raises(ValueError, match="shared geocentric_geographic grid"):
        prepare_example_inputs(
            tmp_path / "inputs",
            Nmax=2,
            Mmax=1,
            Ncs=8,
            use_boundary_jr=False,
            artifact_storage="netcdf",
        )


def test_prepared_input_compatibility_ignores_simulation_only_settings():
    """Run-only settings can change without invalidating inputs."""
    input_config = SimulationConfig()
    simulation_config = SimulationConfig(
        RM=8.0e6,
        enable_pfac_coupling=False,
        enable_interhemispheric_coupling=True,
        interhemispheric_coupling_latitude=60,
        magnetic_boundary_shielding=True,
        integrator="exponential",
    )

    validate_prepared_input_compatibility(input_config, simulation_config)
    validate_prepared_input_compatibility(input_config, simulation_config, input_datasets=("u",))


def test_prepared_input_compatibility_catches_projection_mismatch():
    """Projection settings remain part of the input package boundary."""
    input_config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8)
    simulation_config = pynamit.InputPreparation(Nmax=5, Mmax=3, Ncs=8)

    with pytest.raises(ValueError, match="basis"):
        validate_prepared_input_compatibility(input_config.settings, simulation_config.settings)


def test_input_manifest_records_projection_settings(tmp_path):
    """The manifest records the projection-space input contract."""
    config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8, horizontal_basis_kind="CS")

    manifest = write_input_manifest(
        tmp_path, config.settings, input_datasets=("conductance", "boundary_jr"), source="test"
    )

    loaded = read_input_manifest(tmp_path)
    assert loaded == manifest
    assert loaded["kind"] == "pynamit_prepared_inputs"
    assert loaded["version"] == 10
    assert "input_contract" not in loaded
    assert loaded["input_datasets"] == ["conductance", "boundary_jr"]
    assert loaded["settings_fingerprint"] == content_fingerprint(
        prepared_input_contract(config.settings, ["conductance", "boundary_jr"])
    )
    assert (
        validate_input_manifest(
            tmp_path, config.settings, available_inputs=("conductance", "boundary_jr")
        )
        == loaded
    )


def test_input_manifest_records_geometry_bound_dataset_requirements(tmp_path):
    """Boundary Br declares the extra run geometry it requires."""
    config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8, RM=7.0e6, main_field_kind="igrf")

    write_input_manifest(
        tmp_path,
        config.settings,
        input_datasets=("boundary_Br", "Q_eff", "E_neutral_wind"),
        source="test",
    )

    loaded = read_input_manifest(tmp_path)
    contract = prepared_input_contract(config.settings, ["boundary_Br", "Q_eff", "E_neutral_wind"])
    assert loaded["settings_fingerprint"] == content_fingerprint(contract)
    assert contract["dataset_requirements"] == {"boundary_Br": ["RM"]}
    assert loaded["input_datasets"] == ["boundary_Br", "Q_eff", "E_neutral_wind"]
    assert input_dataset_requirements(("conductance", "u")) == {}


def test_input_manifest_validation_catches_stale_dataset_lists(tmp_path):
    """Manifest datasets should match the stored artifacts."""
    config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8)
    write_input_manifest(tmp_path, config.settings, input_datasets=("boundary_jr",), source="test")

    with pytest.raises(ValueError, match="listed but missing"):
        validate_input_manifest(tmp_path, config.settings, available_inputs=())

    with pytest.raises(ValueError, match="stored but not listed"):
        validate_input_manifest(
            tmp_path, config.settings, available_inputs=("boundary_jr", "conductance")
        )
    validate_input_manifest(
        tmp_path,
        config.settings,
        available_inputs=("boundary_jr", "conductance"),
        allow_unlisted=True,
    )


def test_input_manifest_validation_can_require_manifest(tmp_path):
    """Run paths can reject input directories without a contract."""
    assert validate_input_manifest(tmp_path, available_inputs=()) is None

    with pytest.raises(ValueError, match=INPUT_MANIFEST_FILENAME):
        validate_input_manifest(tmp_path, available_inputs=(), require=True)


def test_clear_prepared_input_package_removes_only_pynamit_artifacts(tmp_path):
    """Repreparing inputs must not retain old PynaMIT artifacts."""
    (tmp_path / "boundary_jr.ncdf").write_text("stale", encoding="utf-8")
    (tmp_path / "dynamic.zarr").mkdir()
    (tmp_path / INPUT_MANIFEST_FILENAME).write_text("{}", encoding="utf-8")
    notes = tmp_path / "notes.txt"
    notes.write_text("keep", encoding="utf-8")

    removed = clear_prepared_input_package(tmp_path, artifact_storage="netcdf")

    assert removed == ("boundary_jr", "dynamic")
    assert not (tmp_path / "boundary_jr.ncdf").exists()
    assert not (tmp_path / "dynamic.zarr").exists()
    assert not (tmp_path / INPUT_MANIFEST_FILENAME).exists()
    assert notes.read_text(encoding="utf-8") == "keep"


def test_available_prepared_inputs_follows_schema_order(tmp_path):
    """Package inspection reports only stored input streams."""
    preparation = pynamit.InputPreparation(
        input_directory=tmp_path, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf"
    )
    shape = preparation.schema.input_field_spaces["boundary_jr"].shape
    preparation.set_coefficients("boundary_jr", np.zeros(shape), time=0.0)

    assert available_prepared_inputs(tmp_path, artifact_storage="netcdf") == ("boundary_jr",)


def test_input_manifest_validation_catches_contract_mismatch(tmp_path):
    """Manifest contracts should describe the settings artifact."""
    config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8)
    changed_config = pynamit.InputPreparation(Nmax=5, Mmax=3, Ncs=8)
    write_input_manifest(tmp_path, config.settings, input_datasets=("boundary_jr",), source="test")

    with pytest.raises(ValueError, match="does not match the settings artifact"):
        validate_input_manifest(
            tmp_path, changed_config.settings, available_inputs=("boundary_jr",)
        )


def test_prepared_inputs_require_matching_main_field():
    """Projected packages cannot be reused with another main field."""
    input_config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8, main_field_kind="igrf")
    simulation_config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8, main_field_kind="dipole")

    with pytest.raises(ValueError, match="main_field_kind"):
        validate_prepared_input_compatibility(input_config.settings, simulation_config.settings)


def test_prepared_inputs_require_matching_input_time_origin():
    """Projected packages retain their physical input time origin."""
    input_config = pynamit.InputPreparation(
        Nmax=4, Mmax=3, Ncs=8, main_field_kind="kaiju_dipole", t0="2011-10-24 18:00:10"
    )
    simulation_config = pynamit.InputPreparation(
        Nmax=4, Mmax=3, Ncs=8, main_field_kind="kaiju_dipole", t0="2011-10-24 18:10:10"
    )

    with pytest.raises(ValueError, match="input_time_origin"):
        validate_prepared_input_compatibility(input_config.settings, simulation_config.settings)


def test_br_inputs_require_matching_magnetosphere_radius():
    """Boundary Br inputs are tied to their projection radius."""
    input_config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8, RM=7.0e6)
    simulation_config = pynamit.InputPreparation(Nmax=4, Mmax=3, Ncs=8, RM=8.0e6)

    validate_prepared_input_compatibility(input_config.settings, simulation_config.settings)

    with pytest.raises(ValueError, match="RM"):
        validate_prepared_input_compatibility(
            input_config.settings, simulation_config.settings, input_datasets=("boundary_Br",)
        )


def test_prepare_and_run_from_inputs_smoke(tmp_path):
    """A tiny prepared package can drive a self-contained run."""
    input_directory = tmp_path / "inputs"
    simulation_directory = tmp_path / "simulation"
    selected_simulation_directory = tmp_path / "selected_simulation"

    prepared = prepare_example_inputs(
        input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf"
    )
    assert prepared.input_directory == str(input_directory.resolve())
    assert prepared.config.t0 == "2001-05-12 21:45:00"
    assert prepared.config.main_field_epoch == pytest.approx(
        decimal_year(example_scenario.EVENT_TIME)
    )
    assert (input_directory / INPUT_MANIFEST_FILENAME).exists()
    manifest = read_input_manifest(input_directory)
    assert manifest["settings_fingerprint"] == content_fingerprint(
        prepared_input_contract(prepared.settings, manifest["input_datasets"])
    )
    assert manifest["metadata"]["external_input_source"] in {"auto", "fallback", "native"}
    assert manifest["metadata"]["empirical_input_conditions"] == {
        "event_time": "2001-05-12T21:45:00",
        "kp": 5,
        "starlight_conductance_S": 1.0,
        "solar_wind_speed_km_s": 300.0,
        "imf_By_nT": 0.0,
        "imf_Bz_nT": -4.0,
        "dipole_tilt_deg": 20.0,
        "f107_sfu": 100.0,
        "amps_min_latitude_deg": 50.0,
        "hwm_ap": [-1, 35],
    }

    simulation = run_from_inputs(
        input_directory,
        simulation_directory=simulation_directory,
        final_time=0.0,
        dt=0.01,
        RM=2 * EARTH_RADIUS_M,
        output_interval=0.02,
        samples_per_write=1,
        artifact_storage="netcdf",
    )

    assert simulation.results.simulation_directory == str(simulation_directory.resolve())
    assert simulation.config.fac_integration_radii[-1] == pytest.approx(simulation.config.RM)
    assert "dynamic" in simulation.results.output_series.datasets
    assert "conductance" in simulation.results.input_series.datasets
    assert (simulation_directory / "conductance.ncdf").exists()
    assert (simulation_directory / SIMULATION_MANIFEST_FILENAME).exists()
    simulation_manifest = json.loads(
        (simulation_directory / SIMULATION_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert simulation_manifest["version"] == 7
    assert simulation_manifest["input_manifest"] == manifest
    assert simulation_manifest["time_evolution"]["output_interval"] == 0.02
    assert simulation_manifest["time_evolution"]["sample_equilibrium"] is True

    selected_simulation = run_from_inputs(
        input_directory,
        simulation_directory=selected_simulation_directory,
        enabled_inputs=("conductance",),
        final_time=0.0,
        dt=0.01,
        RM=2 * EARTH_RADIUS_M,
        samples_per_write=1,
        artifact_storage="netcdf",
    )

    assert set(selected_simulation.results.input_series.datasets) == {"conductance"}
    assert not (selected_simulation_directory / "boundary_jr.ncdf").exists()


def test_manual_input_preparation_writes_a_reusable_package(tmp_path):
    """Store interactively prepared coefficients without evolution."""
    input_directory = tmp_path / "inputs"
    preparation = pynamit.InputPreparation(
        input_directory=input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf"
    )
    assert not hasattr(preparation, "simulation_directory")
    shape = preparation.schema.input_field_spaces["conductance"].shape
    preparation.set_coefficients(
        "conductance",
        {
            "log_conductance_magnitude": np.zeros(shape),
            "log_hall_to_pedersen_ratio": np.zeros(shape),
        },
        time=0.0,
    )

    manifest = preparation.write_manifest(source="test")
    reopened = pynamit.InputPreparation.from_directory(input_directory, artifact_storage="netcdf")

    assert manifest["source"] == "test"
    assert manifest["input_datasets"] == ["conductance"]
    assert set(reopened) == {"conductance"}
    assert not hasattr(reopened, "_time_evolution")


def test_run_from_inputs_rejects_changed_input_identity(tmp_path):
    """A trajectory cannot silently change its input selection."""
    input_directory = tmp_path / "inputs"
    simulation_directory = tmp_path / "simulation"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")
    run_from_inputs(
        input_directory,
        simulation_directory=simulation_directory,
        final_time=0.0,
        RM=2 * EARTH_RADIUS_M,
        artifact_storage="netcdf",
    )

    with pytest.raises(ValueError, match="different trajectory identity"):
        run_from_inputs(
            input_directory,
            simulation_directory=simulation_directory,
            enabled_inputs=("conductance",),
            final_time=0.0,
            RM=2 * EARTH_RADIUS_M,
            artifact_storage="netcdf",
        )

    assert (simulation_directory / "boundary_jr.ncdf").exists()


def test_run_from_inputs_allows_prepared_package_relocation(tmp_path):
    """The input manifest identifies a relocated package."""
    input_directory = tmp_path / "inputs"
    relocated_directory = tmp_path / "relocated-inputs"
    simulation_directory = tmp_path / "simulation"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")
    run_from_inputs(
        input_directory,
        simulation_directory=simulation_directory,
        final_time=0.0,
        RM=2 * EARTH_RADIUS_M,
        artifact_storage="netcdf",
    )
    shutil.copytree(input_directory, relocated_directory)

    result = run_from_inputs(
        relocated_directory,
        simulation_directory=simulation_directory,
        final_time=0.0,
        RM=2 * EARTH_RADIUS_M,
        artifact_storage="netcdf",
        skip_completed=True,
    )

    assert result is None


def test_run_from_inputs_skips_completed_simulation_before_geometry(monkeypatch, tmp_path):
    """Batch sweeps do not rebuild completed simulation geometry."""
    input_directory = tmp_path / "inputs"
    simulation_directory = tmp_path / "simulation"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")
    run_from_inputs(
        input_directory,
        simulation_directory=simulation_directory,
        final_time=0.0,
        RM=2 * EARTH_RADIUS_M,
        artifact_storage="netcdf",
    )

    monkeypatch.setattr(
        Simulation,
        "from_config",
        lambda *_args, **_kwargs: pytest.fail("completed simulation rebuilt geometry"),
    )
    result = run_from_inputs(
        input_directory,
        simulation_directory=simulation_directory,
        final_time=0.0,
        RM=2 * EARTH_RADIUS_M,
        artifact_storage="netcdf",
        skip_completed=True,
    )

    assert result is None


def test_explicit_output_requests_can_extend_a_prepared_trajectory(tmp_path):
    """Extend output requests without changing the input identity."""
    input_directory = tmp_path / "inputs"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")
    options = dict(
        simulation_directory=tmp_path / "simulation",
        artifact_storage="netcdf",
        integrator="exponential",
        initialize_from_equilibrium=False,
    )
    run_from_inputs(input_directory, final_time=0.02, output_times=[0.02], **options)
    extended = run_from_inputs(
        input_directory, final_time=0.04, output_times=[0.02, 0.03, 0.04], **options
    )
    np.testing.assert_allclose(extended.outputs["dynamic"].time, [0.02, 0.03, 0.04])
    assert (
        run_from_inputs(
            input_directory,
            final_time=0.04,
            output_times=[0.02, 0.03, 0.04],
            skip_completed=True,
            **options,
        )
        is None
    )
    with pytest.raises(ValueError, match="Cannot add output"):
        run_from_inputs(
            input_directory,
            final_time=0.04,
            output_times=[0.01, 0.04],
            skip_completed=True,
            **options,
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"final_time": -1.0}, "finite, non-negative"),
        ({"skip_completed": "yes"}, "skip_completed"),
        ({"run_dynamic": False, "sample_equilibrium": False}, "At least one"),
    ],
)
def test_run_from_inputs_validates_batch_options_before_skipping(tmp_path, kwargs, match):
    """Completion preflight cannot bypass evolution validation."""
    input_directory = tmp_path / "inputs"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")

    with pytest.raises(ValueError, match=match):
        run_from_inputs(
            input_directory,
            simulation_directory=tmp_path / "simulation",
            RM=2 * EARTH_RADIUS_M,
            artifact_storage="netcdf",
            **kwargs,
        )


def test_run_from_inputs_requires_a_separate_simulation_directory(tmp_path):
    """A simulation cannot overwrite its prepared-input package."""
    input_directory = tmp_path / "inputs"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")

    with pytest.raises(ValueError, match="must differ from input_directory"):
        run_from_inputs(
            input_directory,
            simulation_directory=input_directory,
            final_time=0.0,
            artifact_storage="netcdf",
        )


@pytest.mark.parametrize("artifact_storage", ["netcdf", "zarr"])
def test_loading_prepared_inputs_transfers_simulation_ownership(tmp_path, artifact_storage):
    """The simulation owns copied inputs and removes stale data."""
    if artifact_storage == "zarr":
        pytest.importorskip("zarr")
    input_directory = tmp_path / "inputs"
    simulation_directory = tmp_path / "simulation"
    prepared = prepare_example_inputs(
        input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage=artifact_storage, use_wind=False
    )
    simulation = Simulation.from_config(
        prepared.config,
        geometry=prepared.geometry,
        simulation_directory=simulation_directory,
        artifact_storage=artifact_storage,
    )
    wind_shape = simulation.results.schema.input_field_spaces["u"].shape
    simulation.inputs.set_coefficients("u", np.zeros(wind_shape), time=0.0)
    previous = simulation.response

    loaded = load_prepared_inputs_into_simulation(
        simulation,
        input_directory,
        artifact_storage=artifact_storage,
        enabled_inputs=("conductance",),
    )

    assert loaded == ["conductance"]
    assert set(simulation.results.input_series.datasets) == {"conductance"}
    assert simulation.inputs.datasets is simulation.results.input_series.datasets
    assert set(simulation.inputs) == {"conductance"}
    assert simulation.response is not previous
    assert simulation.response.log_conductance_magnitude is not None
    store = simulation.results.artifact_store
    assert store.get_dataset_storage_kind("conductance") == artifact_storage
    assert store.existing_artifact_path("u") is None
    assert (
        simulation.results.input_series.datasets["conductance"]
        is not prepared.input_series.datasets["conductance"]
    )

    expected = prepared.input_series.get_entry("conductance", 0.0)
    ArtifactStore(input_directory).remove_artifact("conductance")
    copied = simulation.results.input_series.get_entry("conductance", 0.0)
    for variable in expected:
        np.testing.assert_array_equal(copied[variable], expected[variable])

    # New streams need the simulation's metadata too, not only the
    # attributes carried by the copied conductance dataset.
    simulation.inputs.set_coefficients("u", np.zeros(wind_shape), time=0.0)
    wind = simulation.inputs["u"]
    variable = simulation.results.input_series.get_data_var_name("u", "u")
    assert wind[variable].attrs["units"] == "m s-1"
    assert wind.time.attrs["time_origin"] == simulation.config.t0


def test_run_from_inputs_errors_on_requested_missing_dataset(tmp_path):
    """Explicitly enabled inputs must exist in the prepared package."""
    input_directory = tmp_path / "inputs"
    simulation_directory = tmp_path / "simulation"

    prepare_example_inputs(
        input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf", use_wind=False
    )

    with pytest.raises(ValueError, match="Requested prepared input"):
        run_from_inputs(
            input_directory,
            simulation_directory=simulation_directory,
            enabled_inputs=("u",),
            final_time=0.0,
            dt=0.01,
            samples_per_write=1,
            artifact_storage="netcdf",
        )

    assert not (simulation_directory / "settings.ncdf").exists()


def test_continuation_can_change_output_cadence_and_write_batch(tmp_path):
    """Storage policy does not change past samples or identity."""
    input_directory = tmp_path / "inputs"
    prepare_example_inputs(input_directory, Nmax=2, Mmax=1, Ncs=8, artifact_storage="netcdf")
    options = dict(
        simulation_directory=tmp_path / "simulation",
        artifact_storage="netcdf",
        integrator="exponential",
        initialize_from_equilibrium=False,
    )
    first = run_from_inputs(
        input_directory, final_time=0.02, output_interval=0.02, samples_per_write=1, **options
    )
    original = first.outputs["dynamic"].copy(deep=True)
    extended = run_from_inputs(
        input_directory, final_time=0.04, output_interval=0.005, samples_per_write=10, **options
    )
    np.testing.assert_allclose(
        extended.outputs["dynamic"].time, [0, 0.02, 0.025, 0.03, 0.035, 0.04]
    )
    xr.testing.assert_identical(extended.outputs["dynamic"].sel(time=original.time), original)
