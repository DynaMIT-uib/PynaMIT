"""Linkage evolution from prepared fields to saved histories."""

import numpy as np
import pytest
import xarray as xr
from kompe import GlobalCSBasis, SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit import InputPreparation, Simulation, SimulationGeometry, SimulationResults
from pynamit.simulation import inductive_gap

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def _prepared():
    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=4, RI=6500e3, RM=9567.15e3, main_field_B0=3e-5)
    grid = inputs.model_grid
    ones = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * ones, hall=8 * ones, grid=grid)
    return inputs


@pytest.mark.parametrize("wind_order", [1, 5])
def test_wind_order_selection(wind_order):
    """A uniform axial dipole cannot couple different orders."""
    grid = GlobalCSBasis(6).native_grid
    wind = SHBasis(5, 5, mean_free=True)
    geometry = SimulationGeometry.from_bases(
        SHBasis(4, 1),
        model_grid=grid,
        horizontal_basis=wind,
        RI=6500e3,
        RM=9567.15e3,
        main_field_B0=3e-5,
    )
    inputs = InputPreparation.from_geometry(geometry)
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    coeffs = np.zeros((2, wind.coefficient_count))
    coeffs[0, np.flatnonzero((wind.n == 5) & (wind.m == wind_order))[0]] = 10
    inputs.set_coefficients("u", coeffs)
    fields = Simulation.from_inputs(inputs).evolve_inductive_gap(
        [0, 1], alfven_speed=1e6, cap_degree=3, closed_count=3, load_degree=8
    )
    assert abs(fields.E_phi[0]).max() > 1e-4
    assert fields.longitudes > 2 * wind_order
    assert fields.shell_longitudes == 6
    if wind_order == 5:
        # m=5 aliases to m=-1 on the six shell longitudes.
        np.testing.assert_allclose(fields.joule_power, 0, atol=1e-15)
        np.testing.assert_allclose(fields.ground_Br, 0, atol=1e-22)
    else:
        assert fields.joule_power[-1] > 0


@pytest.mark.parametrize("degree", [81, 160])
def test_latitude_wind_selection(degree):
    """Resolve the two neighbouring degrees of a zonal wind EMF."""
    grid = GlobalCSBasis(6).native_grid
    wind = SHBasis(degree, 0, min_degree=degree)
    geometry = SimulationGeometry.from_bases(
        SHBasis(80, 0),
        model_grid=grid,
        horizontal_basis=wind,
        conductance_basis=SHBasis(1, 0, mean_free=False),
        RI=6500e3,
        RM=9567.15e3,
        main_field_B0=3e-5,
    )
    inputs = InputPreparation.from_geometry(geometry)
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    inputs.set_coefficients("u", np.array([[10.0], [0.0]]))
    fields = Simulation.from_inputs(inputs).evolve_inductive_gap(
        [0, 1], alfven_speed=1e6, cap_degree=3, closed_count=3, load_degree=8
    )
    # Multiplication by the dipole Br adds or subtracts one degree.
    # The zonal FAC closures are meridional and do no work here.
    assert abs(fields.E_phi[0]).max() > 1e-3
    if degree == 160:
        np.testing.assert_allclose(fields.joule_power, 0, atol=1e-10)
        np.testing.assert_allclose(fields.ground_Br, 0, atol=1e-18)
    else:
        assert fields.joule_power[-1] > 1e6


@pytest.mark.parametrize("coordinate", ["magnitude", "ratio"])
def test_conductance_rotation_and_refinement(coordinate):
    """Preserve heating under a quarter turn and zero padding."""
    grid = GlobalCSBasis(6).native_grid
    basis = SHBasis(4, 1)
    results = []
    for size, rotated, refinement in ((2, False, 1), (2, True, 1), (11, False, 1), (2, False, 2)):
        conductance = SHBasis(size, size, mean_free=False)
        geometry = SimulationGeometry.from_bases(
            basis,
            model_grid=grid,
            horizontal_basis=basis,
            conductance_basis=conductance,
            RI=6500e3,
            RM=9567.15e3,
            main_field_B0=3e-5,
        )
        inputs = InputPreparation.from_geometry(geometry)
        magnitude = np.zeros(conductance.coefficient_count)
        ratio = np.zeros_like(magnitude)
        magnitude[conductance.n == 0] = np.log(np.hypot(5, 8))
        ratio[conductance.n == 0] = np.log(8 / 5)
        # A quarter turn flips cos(2 phi) and maps cos(phi) to sin(phi).
        variation = magnitude if coordinate == "magnitude" else ratio
        mode = np.flatnonzero((conductance.n == 2) & (conductance.m == 2))[0]
        variation[mode] = -1 if rotated else 1
        inputs.set_coefficients(
            "conductance",
            dict(log_conductance_magnitude=magnitude, log_hall_to_pedersen_ratio=ratio),
        )
        wind = np.zeros((2, basis.coefficient_count))
        pair = np.flatnonzero((basis.n == 2) & (basis.m == 1))
        wind[0, pair[int(rotated)]] = 100
        inputs.set_coefficients("u", wind)
        fields = Simulation.from_inputs(inputs).evolve_inductive_gap(
            [0, 1, 30],
            alfven_speed=1e6,
            cap_degree=3,
            closed_count=3,
            load_degree=8,
            ionosphere_refinement=refinement,
        )
        results.append(fields)

    base, turned, padded, fine = results
    assert base.joule_power[-1] > 0
    for other in (turned, padded, fine):
        np.testing.assert_allclose(base.joule_power, other.joule_power, rtol=1e-7)
        np.testing.assert_allclose(base.magnetic_energy, other.magnetic_energy, rtol=1e-7)
    for name in ("longitudes", "cap_rows", "closed_rows"):
        assert fine.attrs[name] == 2 * base.attrs[name]
    assert fine.shell_longitudes == base.shell_longitudes
    assert fine.upper_cap_rows == base.upper_cap_rows
    np.testing.assert_allclose(base.ground_Br, padded.ground_Br, atol=1e-18)
    np.testing.assert_allclose(base.ground_Br, fine.ground_Br, atol=1e-15, rtol=1e-7)


def test_zonal_resistance_work():
    """Resolve latitude structure even for order-zero conductance."""
    basis = SHBasis(4, 1)
    conductance = SHBasis(32, 0, mean_free=False)
    geometry = SimulationGeometry.from_bases(
        basis,
        model_grid=GlobalCSBasis(6).native_grid,
        conductance_basis=conductance,
        RI=6500e3,
        RM=9567.15e3,
        main_field_B0=3e-5,
    )
    inputs = InputPreparation.from_geometry(geometry)
    inputs.set_coefficients(
        "conductance",
        dict(
            log_conductance_magnitude=np.log(np.hypot(5, 8)) * (conductance.n == 0),
            log_hall_to_pedersen_ratio=np.log(8 / 5) * (conductance.n == 0)
            + (conductance.n == 32),
        ),
    )
    wind = np.zeros((2, basis.coefficient_count))
    wind[0, np.flatnonzero((basis.n == 2) & (basis.m == 1))[0]] = 100
    inputs.set_coefficients("u", wind)
    base, fine = [
        Simulation.from_inputs(inputs).evolve_inductive_gap(
            [0, 1, 30],
            alfven_speed=1e6,
            cap_degree=3,
            closed_count=3,
            load_degree=8,
            ionosphere_refinement=factor,
        )
        for factor in (1, 2)
    ]
    assert base.cap_rows > 64 and base.closed_rows > 48
    assert base.longitudes == base.shell_longitudes
    np.testing.assert_allclose(base.joule_power, fine.joule_power, rtol=1e-9)


def test_interactive_memory_budget(monkeypatch):
    """Reject large histories before even constructing the circuits."""
    sim = Simulation.from_inputs(_prepared())
    monkeypatch.delenv("PYNAMIT_GAP_RSS_LIMIT", raising=False)
    monkeypatch.setattr(inductive_gap, "gap_current_items", lambda *args: pytest.fail("assembly"))
    with pytest.raises(MemoryError, match="768 MiB budget"):
        sim.evolve_inductive_gap(np.arange(10000), alfven_speed=1e6)
    with pytest.raises(MemoryError, match="768 MiB budget"):
        sim.evolve_inductive_gap([1], alfven_speed=1e6, ionosphere_refinement=100)
    with pytest.raises(MemoryError, match="768 MiB budget"):
        sim.evolve_inductive_gap([1], alfven_speed=1e6, radial_nodes_per_piece=10000)
    with pytest.raises(ValueError, match="ionosphere_refinement"):
        sim.evolve_inductive_gap([1], alfven_speed=1e6, ionosphere_refinement=1.5)


@pytest.mark.parametrize("conductance", [SHBasis(6, 6, mean_free=False), GlobalCSBasis(4)])
def test_independent_conductance_sampling(conductance):
    """Sample the conductivity at its own longitudinal resolution."""
    geometry = SimulationGeometry.from_bases(
        SHBasis(4, 1),
        model_grid=GlobalCSBasis(6).native_grid,
        conductance_basis=conductance,
        RI=6500e3,
        RM=9567.15e3,
    )
    inputs = InputPreparation.from_geometry(geometry)
    one = np.ones(inputs.model_grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=inputs.model_grid)
    fields = Simulation.from_inputs(inputs).evolve_inductive_gap(
        [0, 1], alfven_speed=1e6, cap_degree=3, closed_count=3, load_degree=8
    )
    assert fields.longitudes == (14 if conductance.kind == "SH" else 16)
    np.testing.assert_array_equal(fields.joule_power, 0)


def test_motional_field_and_history(tmp_path):
    """A rigid rotation has a known initial motional field."""
    inputs = _prepared()
    grid = inputs.model_grid
    east = 80 * np.sin(np.deg2rad(grid.theta))
    samples = np.stack([east, -east, east])
    inputs.set_neutral_wind(0 * samples, samples, grid=grid, time=[0, 5, 10])
    inputs.save(tmp_path / "prepared", artifact_storage="netcdf")
    sim = Simulation.from_inputs(InputPreparation.from_directory(tmp_path / "prepared"))
    assert not sim.outputs
    fields = sim.evolve_inductive_gap([0, 2, 10], alfven_speed=1e6, cap_degree=3, closed_count=3)
    nodes = SphericalGrid(theta=fields.theta.values, phi=fields.phi.values)
    Br, Bt, Bp = np.asarray(inputs.main_field.evaluate(nodes, inputs.config.RI))
    expected = -Br * 80 * np.sin(np.deg2rad(nodes.theta))
    np.testing.assert_allclose(fields.E_theta[0], expected, atol=1e-12)
    np.testing.assert_allclose(fields.E_phi[0], 0, atol=1e-12)
    # Independent wind-frame check, Sigma_P |E + u x B|².
    # All Gauss nodes are off the dip equator. At 2 s the east
    # wind is one fifth of its initial value.
    Et = fields.E_theta.values - np.array([1, 0.2, 1])[:, None] * expected
    Ep = fields.E_phi.values
    Er = -(Bt * Et + Bp * Ep) / Br
    heat = 5.0 * (Er**2 + Et**2 + Ep**2)
    np.testing.assert_allclose(fields.joule_heating, heat, rtol=5e-9, atol=1e-18)
    np.testing.assert_allclose(fields.area.sum(), 4 * np.pi * inputs.config.RI**2, rtol=1e-10)
    np.testing.assert_allclose(
        (fields.joule_heating * fields.area).sum("point"), fields.joule_power
    )
    assert fields.joule_heating.min() >= 0 and fields.joule_power[-1] > 0
    assert fields.magnetic_energy[0] == 0 and fields.magnetic_energy[-1] > 0
    assert fields.minimum_scaled_eigenvalue > 0
    assert sim.current_time == 10
    assert sim.results.inductive_gap is fields
    assert sim.outputs["inductive_gap"] is sim.results.outputs["inductive_gap"] is fields
    assert "outputs=[inductive_gap]" in repr(sim)
    assert not sim.results.output_series.datasets
    assert "inductive_gap" not in inputs
    sim.save(tmp_path / "results", artifact_storage="netcdf")
    results = SimulationResults.from_directory(tmp_path / "results")
    assert "inductive_gap" not in results.datasets
    assert results.outputs["inductive_gap"] is results.inductive_gap
    np.testing.assert_array_equal(results.times, [0, 2, 5, 10])
    xr.testing.assert_identical(results.inductive_gap, fields)
    with pytest.raises(ValueError, match="fresh simulation"):
        sim.evolve_inductive_gap([11], alfven_speed=1e6)
    reopened = Simulation.from_directory(tmp_path / "results")
    xr.testing.assert_identical(reopened.outputs["inductive_gap"], fields)
    with pytest.raises(ValueError, match="evolve_inductive_gap"):
        reopened.evolve_to_time(12)


@pytest.mark.parametrize(("height", "refinement"), [(3000e3, 1), (5.0, 4)])
def test_open_magnetic_response_as_gap_shrinks(height, refinement):
    """A zonal induction current retains its open-sphere decay time."""
    RI = 6500e3
    RM = RI + height
    inputs = InputPreparation(Nmax=3, Mmax=0, Ncs=4, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    # Approach the Hall-free limit in positive log coordinates.
    pedersen = 5.0
    inputs.set_conductance(pedersen=pedersen * one, hall=1e-9 * one, grid=grid)
    n = inputs.geometry.poloidal_basis.n
    incident = np.zeros((2, n.size))
    strength, ramp = 10e-9, 1.0  # T, s
    incident[1, n == 1] = strength
    inputs.set_coefficients(
        "gap_boundary",
        dict(external_Br=incident, incoming_potential=np.zeros_like(incident)),
        time=[0, ramp],
    )

    # The eastward current has zero divergence. The degree-one
    # incident field is uniform and the induced field decays as
    # r^-3 outside the ionosphere, even at the upper boundary.
    tau = MU0 * RI * pedersen / 3
    elapsed = tau * np.arange(3)
    induced = strength * (tau / ramp) * np.expm1(-ramp / tau) * np.exp(-elapsed / tau)
    fields = Simulation.from_inputs(inputs).evolve_inductive_gap(
        ramp + elapsed,
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=3,
        load_degree=8,
        ionosphere_refinement=refinement,
    )
    assert fields.circuit_basis == "rim_slopes"
    for field, factor in ((fields.Br, 1.0), (fields.upper_Br, (RI / RM) ** 3)):
        expected = (strength + factor * induced)[:, None] * (n == 1)
        np.testing.assert_allclose(field, expected, rtol=0, atol=1e-9 * strength)


def test_external_freezing_and_incoming_potential(tmp_path):
    """A rapid magnetic ramp freezes the inner radial field."""
    inputs = _prepared()
    basis = inputs.geometry.poloidal_basis
    n = basis.n
    e = np.zeros((3, n.size))
    e[1:, (n == 2) & (basis.m == 0)] = 1e-8
    g = np.zeros_like(e)
    # A sectoral generator has zero meridional slope at grazing.
    g[-1, np.flatnonzero((n == 1) & (basis.m == 1))[0]] = 1e3
    inputs.set_coefficients(
        "gap_boundary", {"external_Br": e, "incoming_potential": g}, time=[0, 1e-7, 2]
    )
    sim = Simulation.from_inputs(inputs, simulation_directory=tmp_path / "results")
    with pytest.raises(ValueError, match="evolve_inductive_gap"):
        sim.evolve_to_time(1)
    with pytest.raises(ValueError, match="RM"):
        Simulation.from_inputs(inputs, RM=10e6)
    fields = sim.evolve_inductive_gap([1e-7, 1, 2], alfven_speed=1e6)
    assert fields.upper_closure == "shear"
    assert fields.cap_profile == "primitive"
    assert fields.grazing_treatment == "cap_edges"
    assert fields.upper_Br.units == "T"
    assert fields.magnetic_energy[0] > 0
    assert np.linalg.norm(fields.Br[0]) < 1e-13
    assert np.linalg.norm(fields.Br[-1]) > 1e-10
    expected = fields.Br.values * (EARTH_RADIUS_M / inputs.config.RI) ** (n - 1)
    np.testing.assert_allclose(fields.ground_Br, expected, atol=1e-22)
    restored = SimulationResults.from_directory(tmp_path / "results")
    assert restored.inductive_gap.ground_Br.units == "T"
    xr.testing.assert_identical(restored.inductive_gap, fields)
    restored.save(tmp_path / "copy")
    assert restored.outputs["inductive_gap"] is restored.inductive_gap
    xr.testing.assert_identical(
        SimulationResults.from_directory(tmp_path / "copy").inductive_gap, fields
    )


def test_reject_inconsistent_gap_inputs(monkeypatch):
    """Fail before expensive assembly or ignoring a supplied drive."""
    inputs = _prepared()
    sim = Simulation.from_inputs(inputs)
    with pytest.raises(ValueError, match="increasing"):
        sim.evolve_inductive_gap([1, 1], alfven_speed=1e6)
    monkeypatch.setenv("PYNAMIT_GAP_RSS_LIMIT", "1024")
    for name in ("max_order", "load_order", "stream_order"):
        with pytest.raises(ValueError, match=name):
            sim.evolve_inductive_gap([1], alfven_speed=1e6, stream_degree=6, **{name: True})
    with pytest.raises(MemoryError, match="Dense gap"):
        sim.evolve_inductive_gap([1], alfven_speed=1e6)
    inputs.set_coefficients("boundary_Br", np.zeros(inputs.geometry.poloidal_basis.n.size))
    with pytest.raises(ValueError, match="boundary_Br"):
        Simulation.from_inputs(inputs).evolve_inductive_gap([1], alfven_speed=1e6)


def test_potential_step_and_free_decay():
    """Remove the incoming potential and check passivity."""
    inputs = _prepared()
    basis = inputs.geometry.poloidal_basis
    voltage = np.zeros((4, basis.n.size))
    # A smooth zonal generator with zero slope at the dipole rim.
    voltage[:2, (basis.n == 2) & (basis.m == 0)] = 1000
    inputs.set_coefficients(
        "gap_boundary",
        {"external_Br": 0 * voltage, "incoming_potential": voltage},
        time=[0, 1, 2, 50],
    )
    sim = Simulation.from_inputs(inputs)
    ds = sim.evolve_inductive_gap([0, 1, 2, 3, 20, 50], alfven_speed=1e6, max_order=0)
    assert ds.magnetic_energy[1] > 0
    assert np.all(np.diff(ds.magnetic_energy.values[2:]) < 0)
    twice_energy = (ds.amplitude * ds.linkage).sum("circuit")
    np.testing.assert_allclose(twice_energy, 2 * ds.magnetic_energy, rtol=1e-10)
    np.testing.assert_allclose(ds.jr[0], 0.0)


def test_gap_ground_field_live_and_saved(tmp_path):
    """Continue the total perturbation once to each site."""
    from pynamit.plotting.plot_data import PlotData
    from pynamit.results.output_fields import evaluate_ground_magnetic_field

    inputs = _prepared()
    basis = inputs.geometry.poloidal_basis
    external = np.zeros((2, basis.coefficient_count))
    external[:, 1] = [2e-8, -1e-8]
    inputs.set_coefficients(
        "gap_boundary",
        {"external_Br": external, "incoming_potential": np.zeros_like(external)},
        time=[0, 20],
    )
    sim = Simulation.from_inputs(inputs, simulation_directory=tmp_path / "sites")
    fields = sim.evolve_inductive_gap([0, 5, 20], alfven_speed=1e6, cap_degree=3, closed_count=3)
    grid = SphericalGrid(lat=[51.0, -42.0], lon=[80.0, 20.0])
    selected = [2, 0]
    ground = fields.ground_Br.values[selected].T
    radial = basis.scalar_evaluation_operator(grid).to_array() @ ground
    tangential = basis.surface_gradient_array(grid) @ (ground / basis.n[:, None])
    saved = SimulationResults.from_directory(tmp_path / "sites")
    for results in (sim.results, saved):
        evaluated = evaluate_ground_magnetic_field(
            results, [20, 0], grid=grid, key="inductive_gap", coordinate_system="model"
        )
        np.testing.assert_allclose(evaluated["radial"], radial, atol=1e-22)
        np.testing.assert_allclose(evaluated["tangential"], tangential, atol=1e-22)
        with pytest.raises(ValueError, match="requested times"):
            evaluate_ground_magnetic_field(results, 2, grid=grid, key="inductive_gap")
        view = PlotData.from_results(results, nlat=8, nlon=12)
        assert view.n_time == 3
        sites = view.ground_magnetic_fields(grid.lat, grid.lon)
        assert list(sites) == ["inductive_gap"]
        direct = evaluate_ground_magnetic_field(results, grid=grid, key="inductive_gap")
        for name, values in direct.items():
            np.testing.assert_allclose(sites["inductive_gap"][name], values, atol=1e-22)
