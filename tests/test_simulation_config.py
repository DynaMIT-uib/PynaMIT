"""Tests for simulation configuration normalization."""

import datetime as dt
from dataclasses import replace

import numpy as np
import pytest
import xarray as xr
from kompe.constants import EARTH_RADIUS_M
from kompe.math import LEAST_SQUARES_SOLVER_ENV

from pynamit import InputPreparation, Simulation, SimulationGeometry
from pynamit.coordinates import decimal_year
from pynamit.simulation.config import (
    SimulationConfig,
    dipole_coupling_latitude,
    dipole_fac_integration_radii,
)


@pytest.mark.parametrize("factory", ["simulation", "inputs", "geometry", "config"])
def test_construction_respects_session_backend_without_changing_environment(
    backend, monkeypatch, factory
):
    """Workflow construction leaves the process configuration alone."""
    import os

    from kompe.math import get_array_module, get_backend

    monkeypatch.delenv("KOMPE_USE_JAX", raising=False)
    settings = dict(Nmax=2, Mmax=1, Ncs=4, main_field_kind="radial")
    if factory == "simulation":
        item = Simulation(**settings)
    elif factory == "inputs":
        item = InputPreparation(**settings)
    elif factory == "geometry":
        geometry = SimulationGeometry.from_config(
            SimulationConfig(main_field_kind="radial"), Nmax=2, Mmax=1, Ncs=4
        )
        item = Simulation.from_geometry(geometry)
    else:
        item = Simulation.from_config(
            SimulationConfig(main_field_kind="radial"), Nmax=2, Mmax=1, Ncs=4
        )
    assert get_backend() == backend
    assert "KOMPE_USE_JAX" not in os.environ
    assert item.geometry.backend == backend
    assert isinstance(
        item.geometry.horizontal_transform.scalar_synthesis_array, get_array_module().ndarray
    )


def test_fit_tolerance_rejects_boolean_values():
    """Boolean settings are not a numeric accuracy request."""
    with pytest.raises(TypeError, match="least_squares_tolerance"):
        SimulationConfig(least_squares_tolerance=True)


def test_saved_projection_settings_preserve_basis_and_remapping():
    """Reopen artifacts with their original numerical choices."""
    saved = {
        "horizontal_basis_kind": "SH",
        "conductance_projection_basis": "CS",
        "boundary_jr_projection_basis": "CS",
        "boundary_Br_projection_basis": "SH",
        "u_projection_basis": "SH",
    }
    config = SimulationConfig.from_settings(saved)
    assert config.boundary_jr_remapping == "CS"
    assert config.boundary_Br_remapping == "direct"
    assert config.u_remapping == "direct"
    assert config.to_attrs()["boundary_jr_remapping"] == "CS"
    assert not set(saved).intersection(config.to_attrs())


def test_simulation_constructs_from_normalized_config(tmp_path):
    """A public config can construct a simulation directly."""
    config = SimulationConfig(main_field_kind="radial", enable_pfac_coupling=False)

    simulation = Simulation.from_config(
        config, Nmax=2, Mmax=1, Ncs=4, simulation_directory=tmp_path, artifact_storage="netcdf"
    )

    resolved = SimulationConfig.from_geometry(simulation.geometry, **config.to_kwargs())
    assert simulation.config.to_dataset().identical(resolved.to_dataset())
    assert simulation.results.simulation_directory == str(tmp_path)


def test_simulation_from_config_requires_normalized_config():
    """Reject settings-like objects at the explicit config boundary."""
    with pytest.raises(TypeError, match="requires a SimulationConfig"):
        Simulation.from_config({"Nmax": 2})


def test_operator_cache_is_a_nonphysical_runtime_preference(tmp_path):
    """Restart can change or omit the disposable operator-cache path."""
    simulation_directory = tmp_path / "run"
    first_cache = tmp_path / "first-cache"
    config = SimulationConfig(main_field_kind="radial", enable_pfac_coupling=False)
    original = Simulation.from_config(
        config,
        Nmax=2,
        Mmax=1,
        Ncs=4,
        simulation_directory=simulation_directory,
        artifact_storage="netcdf",
        operator_cache_directory=first_cache,
    )
    assert original.operator_cache.directory == first_cache.resolve()
    _ = original.geometry.horizontal_transform.scalar_synthesis_array
    assert list(first_cache.rglob("*.npy"))

    reloaded = Simulation.from_directory(
        simulation_directory,
        artifact_storage="netcdf",
        operator_cache_directory=tmp_path / "second-cache",
    )

    assert reloaded.config.to_dataset().identical(original.config.to_dataset())
    assert "operator_cache_directory" not in reloaded.config.to_kwargs()


def test_preparation_resolves_projection_defaults_from_actual_bases():
    """Projection settings inherit from basis and wind route."""
    inputs = InputPreparation(Nmax=2, Mmax=1, Ncs=4, u_remapping="CS")
    config = inputs.config

    assert inputs.geometry.horizontal_basis.kind == "SH"
    assert config.boundary_jr_remapping == "direct"
    assert config.boundary_Br_remapping == "direct"
    assert inputs.geometry.conductance_basis.kind == "SH"
    assert config.u_remapping == "CS"
    assert config.Q_eff_remapping == "CS"
    assert config.E_neutral_wind_remapping == "direct"


def test_simulation_config_cs_mode_requires_cs_horizontal_projection_routes():
    """Require CS projection only for CS horizontal fields."""
    inputs = InputPreparation(Nmax=2, Mmax=1, Ncs=4, horizontal_basis_kind="cs")
    config = inputs.config

    assert inputs.geometry.horizontal_basis.kind == "CS"
    assert config.boundary_jr_remapping == "CS"
    assert config.boundary_Br_remapping == "CS"
    assert inputs.geometry.conductance_basis.kind == "CS"
    assert config.u_remapping == "CS"
    assert config.Q_eff_remapping == "CS"
    assert config.E_neutral_wind_remapping == "CS"

    with pytest.raises(ValueError, match="boundary_jr_remapping"):
        InputPreparation(
            Nmax=2, Mmax=1, Ncs=4, horizontal_basis_kind="CS", boundary_jr_remapping="direct"
        )

    mixed = InputPreparation(
        Nmax=2,
        Mmax=1,
        Ncs=4,
        horizontal_basis_kind="CS",
        boundary_Br_remapping="direct",
        conductance_basis="SH",
    )
    assert mixed.config.boundary_Br_remapping == "direct"
    assert mixed.geometry.conductance_basis.kind == "SH"


def test_simulation_config_chooses_solver_default_for_horizontal_basis(monkeypatch):
    """Choose defaults suited to dense SH and structured CS systems."""
    monkeypatch.delenv(LEAST_SQUARES_SOLVER_ENV, raising=False)
    assert SimulationConfig().least_squares_solver is None
    for kind, solver in [("SH", "normal_pinv"), ("CS", "lsmr")]:
        inputs = InputPreparation(Nmax=2, Mmax=1, Ncs=4, horizontal_basis_kind=kind)
        assert inputs.config.least_squares_solver == solver


def test_simulation_config_dataset_roundtrip_preserves_stored_sentinels():
    """The settings dataset is the canonical serialized config."""
    config = SimulationConfig(
        RM=None,
        magnetic_boundary_shielding=False,
        main_field_B0=None,
        enable_pfac_coupling=False,
        area_weighted_least_squares=True,
        least_squares_solver="lsmr",
        least_squares_tolerance=1e-9,
        least_squares_preconditioner="pinv",
        reuse_preconditioner=True,
        toroidal_potential_regularization_lambda=1e-3,
    )

    settings = config.to_dataset()
    restored = SimulationConfig.from_settings(settings)

    assert settings.attrs["RM"] == 0
    assert settings.attrs["main_field_B0"] == 0
    assert settings.attrs["enable_pfac_coupling"] == 0
    assert restored.RM is None
    assert not restored.magnetic_boundary_shielding
    assert restored.main_field_B0 is None
    assert not restored.enable_pfac_coupling
    assert restored.area_weighted_least_squares
    assert restored.least_squares_solver == "lsmr"
    assert restored.least_squares_tolerance == 1e-9
    assert restored.least_squares_preconditioner == "pinv"
    assert restored.reuse_preconditioner
    assert restored.toroidal_potential_regularization_lambda == pytest.approx(1e-3)
    np.testing.assert_allclose(restored.fac_integration_radii, config.fac_integration_radii)


def test_simulation_config_from_minimal_settings_accepts_missing_defaults():
    """Minimal settings are expanded through the same default path."""
    settings = xr.Dataset(attrs={"Nmax": 3, "Mmax": 2, "Ncs": 4})

    config = SimulationConfig.from_settings(settings)

    assert config.least_squares_preconditioner is None
    assert config.least_squares_solver is None
    assert not {"Nmax", "Mmax", "Ncs", "horizontal_basis_kind", "conductance_basis"}.intersection(
        config.to_kwargs()
    )


def test_simulation_config_preserves_decimal_main_field_epoch():
    """Main-field epochs can be decimal years."""
    config = SimulationConfig(main_field_epoch=2011.813014015728)
    restored = SimulationConfig.from_settings(config.to_dataset())

    assert config.main_field_epoch == pytest.approx(2011.813014015728)
    assert restored.main_field_epoch == pytest.approx(config.main_field_epoch)


def test_simulation_config_derives_main_field_epoch_from_start_time():
    """The physical event time supplies the default field epoch."""
    config = SimulationConfig(t0="2001-05-12 21:45:00")

    assert config.main_field_epoch == pytest.approx(
        decimal_year(dt.datetime.fromisoformat(config.t0))
    )
    assert config.to_dataset().attrs["main_field_epoch"] == pytest.approx(config.main_field_epoch)

    explicit = SimulationConfig(t0=config.t0, main_field_epoch=2000.0)
    assert explicit.main_field_epoch == pytest.approx(2000.0)


def test_simulation_config_normalizes_start_time_to_utc():
    """Equivalent start-time spellings share one persisted identity."""
    config = SimulationConfig(t0="2020-01-01T01:30:00+01:00")

    assert config.t0 == "2020-01-01 00:30:00"
    with pytest.raises(ValueError, match="t0"):
        SimulationConfig(t0="not a time")


def test_simulation_config_normalizes_and_validates_main_field_kind():
    """Main-field model names are canonical persisted configuration."""
    config = SimulationConfig(main_field_kind=" IGRF ")
    assert config.main_field_kind == "igrf"
    assert config.horizontal_coordinate_system == "geocentric_geographic"
    assert config.to_dataset().attrs["horizontal_coordinate_system"] == "geocentric_geographic"

    dipole_config = SimulationConfig(main_field_kind="dipole")
    assert dipole_config.horizontal_coordinate_system == "centered_dipole"

    with pytest.raises(ValueError, match="main_field_kind"):
        SimulationConfig(main_field_kind="unknown")


def test_simulation_config_rejects_stale_persisted_coordinate_frame():
    """The persisted frame cannot disagree with its main-field kind."""
    settings = SimulationConfig(main_field_kind="dipole").to_dataset()
    settings.attrs["horizontal_coordinate_system"] = "geocentric_geographic"

    with pytest.raises(ValueError, match="does not match main_field_kind"):
        SimulationConfig.from_settings(settings)


def test_simulation_config_normalizes_executable_policies():
    """Canonicalize algorithms before building runtime objects."""
    config = SimulationConfig(
        integrator=" dop853 ", least_squares_solver=" LSMR ", least_squares_preconditioner=" NONE "
    )

    assert config.integrator == "DOP853"
    assert config.least_squares_solver == "lsmr"
    assert config.least_squares_preconditioner is None
    assert config.to_dataset().attrs["least_squares_preconditioner"] == "none"
    assert SimulationConfig.from_settings(config.to_dataset()).least_squares_preconditioner is None


def test_simulation_config_parses_persisted_boolean_values_explicitly():
    """String booleans do not inherit Python's truthiness semantics."""
    config = SimulationConfig(enable_pfac_coupling="false", enable_interhemispheric_coupling="yes")

    assert not config.enable_pfac_coupling
    assert config.enable_interhemispheric_coupling

    with pytest.raises(ValueError, match="save_equilibria"):
        SimulationConfig(save_equilibria="sometimes")


def test_simulation_config_from_settings_is_a_reader_not_an_override_api():
    """Reading settings does not combine two configuration sources."""
    settings = xr.Dataset(attrs={"Nmax": 3, "Mmax": 2, "Ncs": 4, "horizontal_basis_kind": "CS"})

    with pytest.raises(TypeError, match="horizontal_basis_kind"):
        SimulationConfig.from_settings(settings, horizontal_basis_kind="SH")


def test_simulation_config_changes_use_dataclass_replace():
    """Deliberate changes construct and validate a new configuration."""
    settings = xr.Dataset(attrs={"RI": 7.0e6})
    config = SimulationConfig.from_settings(settings)
    changed = replace(config, RI=7.1e6, fac_integration_radii=None)
    assert changed.RI == 7.1e6
    assert config.RI == 7.0e6
    assert SimulationConfig.from_settings(config) is config


@pytest.mark.parametrize("representation", ["mapping", "attrs", "data_vars"])
def test_simulation_config_reads_scalar_settings_at_one_boundary(representation):
    """Mappings and stored datasets use the same normalization."""
    values = {"RI": np.array(7.0e6), "RM": np.array(8.0e6), "main_field_epoch": np.array(2011.5)}
    settings = values
    if representation == "attrs":
        settings = xr.Dataset(attrs=values)
    elif representation == "data_vars":
        settings = xr.Dataset({name: ((), value) for name, value in values.items()})
    config = SimulationConfig.from_settings(settings)
    assert (config.RI, config.RM, config.main_field_epoch) == (7.0e6, 8.0e6, 2011.5)


def test_simulation_config_enforces_radial_boundary_invariants():
    """Outer-boundary options and FAC samples share a radial domain."""
    with pytest.raises(ValueError, match="magnetic_boundary_shielding requires"):
        SimulationConfig(magnetic_boundary_shielding=True)
    with pytest.raises(ValueError, match="greater than RI"):
        SimulationConfig(RI=7.0e6, RM=6.9e6)
    with pytest.raises(ValueError, match="strictly increasing"):
        SimulationConfig(fac_integration_radii=[7.0e6, 7.1e6, 7.05e6])


def test_simulation_config_owns_immutable_fac_integration_radii():
    """Frozen configuration owns its FAC radial grid."""
    source = np.array([7.0e6, 7.1e6, 7.2e6])
    config = SimulationConfig(fac_integration_radii=source)
    source[0] = 8.0e6

    assert config.fac_integration_radii[0] == pytest.approx(7.0e6)
    with pytest.raises(ValueError, match="read-only"):
        config.fac_integration_radii[0] = 8.0e6


def test_simulation_config_defaults_fac_grid_to_outer_boundary():
    """An RM run receives a compatible default FAC integration grid."""
    config = SimulationConfig(RI=7.0e6, RM=8.0e6)

    assert config.fac_integration_radii[0] == pytest.approx(config.RI)
    assert config.fac_integration_radii[-1] == pytest.approx(config.RM)


def test_dipole_fac_integration_radii_use_uniform_magnetic_latitude():
    """Dipole sampling should include both radial endpoints."""
    inner_radius = 7.0e6
    outer_radius = 9.0e6

    radii = dipole_fac_integration_radii(inner_radius, outer_radius, n_points=5)

    np.testing.assert_allclose(radii[[0, -1]], [inner_radius, outer_radius])
    magnetic_latitude = np.arccos(np.sqrt(inner_radius / radii))
    np.testing.assert_allclose(np.diff(magnetic_latitude), np.diff(magnetic_latitude)[0])


@pytest.mark.parametrize("radius_ratio", [1.01, 2.0, 4.0, 10.0])
def test_dipole_coupling_boundary_separates_internal_and_external_field_lines(radius_ratio):
    """The limiting dipole line has its apex exactly at RM."""
    RI = 6.5e6
    RM = radius_ratio * RI
    latitude = dipole_coupling_latitude(RI, RM)
    apex_radius = RI / np.cos(np.deg2rad([latitude - 0.01, latitude, latitude + 0.01])) ** 2
    assert apex_radius[0] < RM < apex_radius[2]
    assert apex_radius[1] == pytest.approx(RM)


@pytest.mark.parametrize(
    "RI, RM", [(0, 7e6), (7e6, 7e6), (8e6, 7e6), (np.nan, 8e6), (7e6, np.inf)]
)
def test_dipole_coupling_requires_a_finite_gap(RI, RM):
    """The model requires a nonempty, finite radial gap."""
    with pytest.raises(ValueError, match="finite radii"):
        dipole_coupling_latitude(RI, RM)


@pytest.mark.parametrize("n_points", [1, 2.5, np.nan])
def test_dipole_fac_integration_radii_require_an_integer_point_count(n_points):
    """FAC integration requires an integral number of points."""
    with pytest.raises(ValueError, match="integer points"):
        dipole_fac_integration_radii(7.0e6, 9.0e6, n_points)


def test_simulation_config_derives_missing_fac_grid_from_loaded_radii():
    """Legacy settings derive radial samples from their own domain."""
    settings = xr.Dataset(attrs={"Nmax": 3, "Mmax": 2, "Ncs": 4, "RI": 7.0e6, "RM": 8.0e6})

    config = SimulationConfig.from_settings(settings)

    assert config.fac_integration_radii[0] == pytest.approx(7.0e6)
    assert config.fac_integration_radii[-1] == pytest.approx(8.0e6)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"RI": EARTH_RADIUS_M}, "reference radius"),
        ({"interhemispheric_coupling_latitude": 91}, "interhemispheric_coupling_latitude"),
        (
            {"interhemispheric_electric_field_weight": np.inf},
            "interhemispheric_electric_field_weight",
        ),
        ({"main_field_epoch": np.nan}, "main_field_epoch"),
        ({"main_field_B0": 0.0}, "main_field_B0"),
        ({"main_field_kind": "igrf", "main_field_B0": 3e-5}, "main_field_B0"),
        ({"integrator": "leapfrog"}, "integrator"),
        ({"least_squares_solver": "inverse"}, "least_squares_solver"),
        ({"least_squares_tolerance": -1.0}, "least_squares_tolerance"),
        ({"least_squares_tolerance": np.nan}, "least_squares_tolerance"),
        ({"least_squares_tolerance": np.inf}, "least_squares_tolerance"),
        ({"least_squares_preconditioner": "ilu"}, "least_squares_preconditioner"),
        (
            {"toroidal_potential_regularization_lambda": np.nan},
            "toroidal_potential_regularization_lambda",
        ),
    ],
)
def test_simulation_config_rejects_invalid_space_and_physical_settings(kwargs, message):
    """Reject values that cannot define the numerical domain."""
    with pytest.raises(ValueError, match=message):
        SimulationConfig(**kwargs)


@pytest.mark.parametrize(
    ("spatial_options", "message"),
    [
        ({"Nmax": 0, "Mmax": 0}, "nonconstant harmonic"),
        ({"Mmax": -1}, "max_order"),
        ({"Nmax": 2, "Mmax": 3}, "max_order"),
        ({"Ncs": 3, "horizontal_basis_kind": "CS"}, "even"),
    ],
)
def test_spatial_construction_rejects_invalid_bases(spatial_options, message):
    """Validate resolutions where the actual basis is constructed."""
    with pytest.raises(ValueError, match=message):
        InputPreparation(**(dict(Nmax=2, Mmax=1, Ncs=4) | spatial_options))
