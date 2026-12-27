"""Dipole coupling sphere, electrical ports and linkage balance."""

import numpy as np
import pytest
import xarray as xr

from pynamit import InputPreparation, Simulation, SimulationResults
from pynamit.geomagnetism.field_lines import polar_cap_flux
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    evolve_gap,
    gap_interface_forcing,
    gap_interface_state,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, RM = 6.5e6, 9.75e6, 19.5e6
OPTIONS = dict(alfven_speed=1e6, cap_degree=2, closed_count=3, load_degree=7, max_order=1)


def _inputs():
    inputs = InputPreparation(Nmax=3, Mmax=1, Ncs=4, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    inputs.set_neutral_wind(100 * one, 20 * one, grid=grid)
    return inputs


def test_explicit_last_apex_is_the_standard_solver():
    """Explicit RM leaves the standard trajectory unchanged."""
    inputs = _inputs()
    times = [0, 1, 10]
    standard = evolve_gap(inputs, times, **OPTIONS)
    same = evolve_gap(inputs, times, coupling_radius=RM, **OPTIONS)
    assert same.identical(standard)
    for key in standard.variables:
        assert standard[key].values.tobytes() == same[key].values.tobytes()


@pytest.mark.parametrize(("interval", "patches"), [(0, 3), (5, 4), (100, 2)])
def test_charge_gauges_energy_and_edge_transfer(interval, patches):
    """Test neutrality and power with unequal incident OCB voltages."""
    system = assemble_gap(
        _inputs(),
        [0, 10],
        **OPTIONS,
        coupling_radius=RC,
        arc_speed=1e6,
        coupling_interval=interval,
        load_order=2,
        reconstruct=True,
    )
    port = system["interface"]
    top = system["upper"]
    Q = system["Q"][: len(system["items"])]
    assert len(top["net"]) == patches
    assert np.max(abs(top["net"] @ Q)) < 2e-14 * np.max(abs(top["net"]))
    assert system["attrs"]["minimum_scaled_eigenvalue"] > 0
    assert top["band"].any() == (interval < 100)
    if interval:
        assert np.all(port["tau"] > port["tau_tie"])
    # No net current crosses a gauge. Test separately for every
    # connected component, including both its line contributions.
    band, edges = port["band"], port["edge_name"] != "cap"
    for active in (True, False):
        for sign in [0] if active and not interval else [1, -1]:
            r, e = band == active, edges == active
            if sign:
                r &= port["branch"] == sign
                e &= port["edge_branch"] == sign
            work = gap_interface_forcing(system, r.astype(float), e.astype(float))
            assert np.max(abs(work)) < 2e-14 * np.max(abs(top["net"]))

    if not interval:
        inner = port["edge_name"] == "inner"
        with pytest.raises(ValueError, match="grazing fold"):
            gap_interface_forcing(system, np.zeros_like(port["area"]), inner * port["edge_branch"])

    rng = np.random.default_rng(322)
    g = rng.normal(size=(len(port["K"]), 2))
    reference = dict(potential=port["values"].T @ g, edge_potential=port["edge_values"].T @ g)
    # Excite the full circuit space with comparable energies.
    y = rng.normal(size=(len(system["H"]), 2)) / np.sqrt(system["H"].diagonal()[:, None])
    drive = gap_interface_forcing(system, **reference)
    state = gap_interface_state(system, y, **reference)
    phi = state["coefficients"]
    power = (state["current"] * state["potential"]).T @ port["area"]
    power += (state["edge_current"] * state["edge_potential"]).T @ port["edge_weight"]
    loss = Q.T @ system["upper_loss"] @ Q
    expected = np.sum(y * (loss @ y - drive), axis=0)
    np.testing.assert_allclose(power, expected, rtol=2e-11, atol=1e-10)
    np.testing.assert_allclose(
        phi,
        np.linalg.solve(
            port["K"],
            port["J"] @ Q @ y
            + (port["edge_values"] * port["edge_weight"])
            @ (state["edge_current"] - port["edge_current"].T @ Q @ y),
        ),
        atol=2e-10,
    )
    # A pure edge transfer can scatter a wave even at zero linkage.
    # It carries neither net current down the line nor net power.
    if band.any():
        state = gap_interface_state(system, 0 * y, **reference)
        tests = port["neutral_edge_tests"]
        assert np.max(abs(tests @ reference["edge_potential"])) > 1
        np.testing.assert_allclose(tests @ state["edge_potential"], 0, atol=1e-10)
        current = state["edge_current"]
        assert np.max(abs(current)) > 0.1
        np.testing.assert_allclose(current[~edges] + current[port["edge_name"] == "band"], 0)
        np.testing.assert_allclose(
            (current * state["edge_potential"]).T @ port["edge_weight"], 0, atol=1e-10
        )
        np.testing.assert_allclose(tests @ port["edge_inductive_voltage"], 0, atol=0.1)


def test_sampled_and_modal_driving_and_power_balance(tmp_path):
    """Two ways to prescribe the same incoming flux and voltages."""
    inputs = _inputs()
    times = np.array([0, 1, 3, 10])
    options = dict(
        **OPTIONS,
        coupling_radius=RC,
        coupling_interval=5,
        arc_speed=1e6,
        stream_degree=4,
        load_order=2,
    )
    model = assemble_gap(inputs, times, **options)
    port = model["interface"]
    rng = np.random.default_rng(123)
    g = rng.normal(size=(len(port["K"]), 3)) * 100
    flux = rng.normal(size=(len(model["F"].T), 3)) * 1e4
    flux[:, 0] = 0
    sample = dict(potential=port["values"].T @ g, edge_potential=port["edge_values"].T @ g)
    runs = [
        Simulation.from_inputs(
            inputs, simulation_directory=tmp_path / "cut" if drive is sample else None
        ).evolve_inductive_gap(
            times,
            driver_times=[0, 5, 10],
            generator=drive,
            incident_flux=flux,
            ocb_half_widths=[0, 0.1],
            **options,
        )
        for drive in (g, sample)
    ]
    modal, sampled = runs
    restored = SimulationResults.from_directory(tmp_path / "cut")
    xr.testing.assert_identical(restored.inductive_gap, sampled)
    assert sampled.reference_radius_m == RC and sampled.RM_m == RM
    assert sampled.crossing_band.any()
    assert sampled.footprint_band.any()
    assert not (sampled.footprint_band & ~sampled.closed_line).any()
    np.testing.assert_array_equal(sampled.edge_band, port["edge_name"] != "cap")
    np.testing.assert_array_equal(sampled.edge_inner, port["edge_name"] == "inner")
    for name in ("upper_jr", "upper_potential", "edge_current", "ground_Br", "magnetic_energy"):
        np.testing.assert_allclose(modal[name], sampled[name], atol=1e-12, rtol=1e-9)
    for fields in runs:
        assert fields.closed_line.any()
        np.testing.assert_array_equal(
            fields.ocb_line_current, fields.ocb_band_current.isel(ocb_half_width=0)
        )
        scale = float(abs(fields.wind_power).max())
        error = (
            fields.magnetic_energy_rate
            + fields.joule_power
            + fields.net_alfven_power
            - fields.wind_power
            - fields.incident_magnetic_power
        )
        assert float(abs(error).max()) < 1e-12 * scale
        np.testing.assert_allclose(
            fields.upper_potential, fields.incoming_potential + fields.outgoing_potential
        )
    np.testing.assert_allclose(
        modal.outgoing_power - modal.incoming_power, modal.net_alfven_power, atol=1e-4
    )


def test_voltage_step_has_no_instantaneous_physical_line_current():
    """Only the algebraic split jumps at fixed magnetic linkage."""
    system = assemble_gap(
        _inputs(), [0, 30], **OPTIONS, coupling_radius=RC, arc_speed=1e6, coupling_interval=5
    )
    port = system["interface"]
    # A step of 1 kV in the band generator, m=1. No wind or dB.
    cap = port["edge_name"] == "cap"
    band = port["edge_name"] == "band"
    bulk = 1000 * port["band"] * port["branch"] * np.cos(port["longitude"])
    edge = 1000 * ~cap * port["edge_branch"] * np.cos(port["edge_longitude"])
    f = gap_interface_forcing(system, bulk, edge)
    times = np.array([0, 1e-6, 1, 10, 30])
    state = gap_linkage_evolution(
        system["H"],
        system["F"],
        system["D"],
        [0, 30],
        system["external"],
        np.column_stack((f, f)),
        times,
        initial_amplitudes=np.zeros(len(f)),
    )
    split = gap_interface_state(
        system,
        state["amplitudes"],
        potential=np.tile(bulk[:, None], len(times)),
        edge_potential=np.tile(edge[:, None], len(times)),
    )["edge_current"]
    line = split[cap] + split[band]
    assert np.max(abs(split[cap, 0])) > 100
    np.testing.assert_allclose(line[:, 0], 0, atol=1e-12)
    both = port["edge_current"][:, cap] + port["edge_current"][:, band]
    readout = both.T @ system["Q"][: len(system["items"])]
    slope = readout @ np.linalg.solve(system["H"], f)
    steady = readout @ np.linalg.solve(system["D"], f)
    np.testing.assert_allclose(line[:, 1] / times[1], slope, rtol=1e-5)
    assert np.linalg.norm(line[:, 2]) < 0.5 * np.linalg.norm(steady)
    np.testing.assert_allclose(line[:, -1], steady, rtol=0.02)


def test_open_flux_selects_the_apex_above_the_cut():
    """The independent radius is the voltage and flux reference."""
    inputs = _inputs()
    flux = polar_cap_flux(inputs.main_field, RM)
    options = dict(**OPTIONS, coupling_radius=RC, current_basis="flux", stream_degree=4)
    direct = evolve_gap(inputs, [0, 1], **options)
    selected = evolve_gap(inputs, [0, 1], open_flux=flux, **options)
    np.testing.assert_allclose(selected.last_returning_apex, RM)
    assert selected.reference_radius_m == RC
    for name in ("upper_jr", "upper_flux", "ground_Br", "net_alfven_power"):
        np.testing.assert_allclose(selected[name], direct[name], atol=1e-17, rtol=1e-10)
    profile = flux * (1 + 0.1 * np.cos(np.radians(np.arange(36) * 10))) / (2 * np.pi)
    shaped = evolve_gap(inputs, [0, 1], open_flux=profile, **options)
    np.testing.assert_allclose(shaped.last_returning_apex, RM * flux / (2 * np.pi * profile))
    assert shaped.reference_radius_m == RC
    assert shaped.joule_power[-1] > 0


def test_invalid_cut_or_unspecified_arc_speed():
    """Reject incompatible or incomplete coupling data."""
    inputs = _inputs()
    for rc in (RI, RM + 1, np.nan):
        with pytest.raises(ValueError, match="coupling_radius"):
            assemble_gap(inputs, [0, 1], coupling_radius=rc, **OPTIONS)
    with pytest.raises(ValueError, match="arc_speed"):
        assemble_gap(inputs, [0, 1], coupling_radius=RC, coupling_interval=1, **OPTIONS)
    with pytest.raises(ValueError, match="below RM"):
        assemble_gap(inputs, [0, 1], coupling_interval=1, arc_speed=1e6, **OPTIONS)
    with pytest.raises(ValueError, match="shear"):
        assemble_gap(inputs, [0, 1], coupling_radius=RC, upper_closure="common", **OPTIONS)
