"""Traced 2020 IGRF cut with incoming waves and magnetic flux.

Run python -m experiments.gap_native.crossing_igrf for the five
output times and the fold limit. Add --refine for independent
magnetic, load and current refinements. All amplitudes in the
harmonic experiment are peak phasors, with no factor of one half.
"""

import argparse
import time

import numpy as np

from pynamit import InputPreparation, Simulation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)

RI = 6500e3
OPTIONS = dict(
    alfven_speed=1e6,
    coupling_radius=1.5 * RI,
    arc_speed=1e6,
    cap_degree=2,
    closed_count=3,
    max_order=1,
    load_order=2,
    load_degree=8,
    stream_degree=4,
    radial_pieces=5,
    radial_nodes_per_piece=4,
)


def prepared(n):
    """Stationary conductance in S, no wind."""
    inputs = InputPreparation(
        Nmax=n,
        Mmax=n,
        Ncs=max(4, n + 1),
        RI=RI,
        RM=3 * RI,
        main_field_kind="igrf",
        main_field_epoch=2020.0,
    )
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    return inputs


def incoming(port, *, band_only):
    """Open-circuit voltage in V, antisymmetric in the leg label."""
    drive = {}
    for prefix in ("", "edge_"):
        tau = port[prefix + "tau"]
        voltage = 1000 * port[prefix + "branch"] * tau**2 * np.cos(port[prefix + "longitude"])
        if band_only:
            voltage *= port["edge_name"] != "cap" if prefix else port["band"]
        else:
            voltage *= np.sqrt(1 - tau**2)
        drive[prefix + "potential"] = voltage
    return drive


def transient():
    """Ramp both wave and incident regular flux from rest in 5 s."""
    times = np.array([0.0, 1.0, 5.0, 10.0, 100.0])
    inputs = prepared(3)
    start = time.perf_counter()
    system = assemble_gap(inputs, times, coupling_interval=5, **OPTIONS)
    chart = system["crossing_chart"]
    print("Assembly (s)", time.perf_counter() - start)
    print(
        "Circuit count, scaled minimum eigenvalue",
        len(system["H"]),
        system["attrs"]["minimum_scaled_eigenvalue"],
    )
    ramp = np.minimum(times / 5, 1)
    generator = {
        key: np.outer(v, ramp) for key, v in incoming(system["interface"], band_only=False).items()
    }
    flux = np.outer(1000 * np.cos(np.arange(system["F"].shape[1])), ramp)
    start = time.perf_counter()
    result = Simulation.from_inputs(inputs).evolve_inductive_gap(
        times,
        driver_times=times,
        generator=generator,
        incident_flux=flux,
        coupling_interval=5,
        chart=chart,
        ocb_half_widths=[0, 0.5],
        **OPTIONS,
    )
    print("Reassembly and evolution with chart (s)", time.perf_counter() - start)
    print("Tied apex range (km)", np.percentile(result.last_tied_apex, [0, 100]) / 1000)
    balance = (
        result.joule_power
        + result.net_alfven_power
        + result.magnetic_energy_rate
        - result.incident_magnetic_power
        - result.wind_power
    )
    print("Time (s)", times)
    print("Joule (W)", result.joule_power.values)
    print("North OCB at zero longitude (A/rad)", result.ocb_line_current.values[:, 0, 0])
    print("Max power residual / peak Joule", float(abs(balance).max() / result.joule_power.max()))


def harmonic(system, omega=0.1):
    """Band-only input at angular frequency omega (rad/s)."""
    port = system["interface"]
    generator = incoming(port, band_only=True)
    forcing = gap_interface_forcing(system, **generator)
    impedance = system["D"] + 1j * omega * system["H"]
    scale = np.sqrt(abs(impedance.diagonal()))
    y = np.linalg.solve(impedance / np.outer(scale, scale), forcing / scale) / scale
    aligned = system["Q"][: len(system["items"])] @ y
    line = system["tubes"]["lines"][1, "cap"] @ aligned
    voltage = gap_interface_state(system, y, **generator)["coefficients"]
    current = system["currents"]
    sheet = current["current"].transpose(0, 2, 1) @ (system["lift"] @ system["Q"] @ y)
    electric = np.einsum("ijp,jp->ip", system["resistance"], sheet)
    joule = np.vdot(sheet, electric * current["area"]).real
    wave = np.vdot(voltage, port["K"] @ voltage).real
    energy = np.vdot(y, system["H"] @ y).real
    return np.array([joule, wave, energy, np.sqrt(np.mean(abs(line) ** 2))])


def sweep(n, *, refine, columns=32):
    """Resolve the external ribbon and refine the lower fields."""
    inputs = prepared(n)
    field = IGRFTraceField(inputs.main_field, RI)
    chart = traced_tube_chart(field, RI, np.arange(columns) * 360 / columns)
    print(
        "N  m  wave  load  cap  closed  stream  pieces  T(s)  Joule(W)  wave(W)  y*Hy(J)  OCB(A/rad)"
    )
    settings = [(1, 3, 8, 2, 3, 4, 5)]
    intervals = [0, 0.05, 0.005, 0.001, 5]
    if refine:
        intervals = [5]
        settings = [(1, 3, 8, 2, 3, 6, 5)]
        if n == 5:
            settings += [
                (1, 3, 8, 2, 3, 6, 10),
                (1, 3, 12, 2, 3, 6, 5),
                (1, 3, 12, 4, 5, 8, 5),
                (2, 4, 12, 4, 5, 8, 5),
                (3, 5, 12, 4, 5, 8, 5),
            ]
    for m, wave, load, cap, closed, stream, pieces in settings:
        options = dict(
            OPTIONS,
            load_degree=load,
            max_order=m,
            load_order=wave,
            cap_degree=cap,
            closed_count=closed,
            stream_degree=stream,
            radial_pieces=pieces,
        )
        for interval in intervals:
            s = assemble_gap(inputs, [0, 1], coupling_interval=interval, chart=chart, **options)
            print(
                n,
                m,
                wave,
                load,
                cap,
                closed,
                stream,
                pieces,
                interval,
                *(f"{v:.10g}" for v in harmonic(s)),
                flush=True,
            )
            del s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true")
    if parser.parse_args().refine:
        for n in (3, 5, 7, 9, 11, 13, 15):
            sweep(n, refine=True)
        print("Longitude check with 48 columns")
        sweep(13, refine=True, columns=48)
    else:
        transient()
        sweep(3, refine=False)
