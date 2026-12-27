"""Recover the axial dipole with the traced crossing calculation.

Run with python -m experiments.gap_native.crossing_traced_limit.
Within each sweep vary magnetic harmonic degree at fixed current,
wave and free stream resolution. The axial geometry and uniform
conductance decouple longitude orders, so m = 1 suffices. Double
the radial resolution at the end of each sweep. Repeat N=32 to
check the effect of increasing the stream degree from 12 to 20.
Keeping only 12 slopes through N=64 makes the moment projection
ill-conditioned and spoils the independent power check.

A generator confined to the untied band has a jump at the OCB.
Also drive a smooth generator on both band and caps. Its small
residual line can make relative line errors misleading. Compare
absolute complex current errors as well as bulk heating and wave
work. Agreement between methods at a given degree does not measure
the change with degree of either solution.
"""

import numpy as np

from experiments.gap_native.crossing_limit import RC, RI, RM, SPEED, generator
from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_crossing_currents import crossing_strips
from pynamit.simulation.electrodynamics.gap_currents import gap_current_primitives
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)


def dipole(degree, stream, radial_pieces):
    """Use radial_pieces=None for the analytic dipole geometry."""
    inputs = InputPreparation(
        Nmax=degree, Mmax=1, Ncs=max(5, degree + 1), RI=RI, RM=RM, main_field_B0=3e-5
    )
    one = np.ones(inputs.model_grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=inputs.model_grid)
    geometry = dict(radial_nodes_per_piece=16)
    if radial_pieces:
        geometry = dict(
            chart=traced_tube_chart(inputs.main_field, RI, np.arange(8) * 45.0),
            radial_pieces=radial_pieces,
            radial_nodes_per_piece=4,
        )
    return assemble_gap(
        inputs,
        [0, 1],
        **geometry,
        coupling_radius=RC,
        coupling_interval=5,
        arc_speed=SPEED,
        alfven_speed=SPEED,
        current_basis="flux",
        max_order=1,
        load_order=1,
        cap_degree=3,
        closed_count=4,
        load_degree=10,
        stream_degree=stream,
    )


def northern_current(system):
    """Return m=1 cosine and sine maps of line and strip in A/rad."""
    widths = [0.5]
    if "crossing_chart" in system:
        chart = system["crossing_chart"]
        current = crossing_strips(chart, system["tubes"], widths)
        phi = np.radians(chart["phi"])
    else:
        edge = np.degrees(np.arccos(np.sqrt(RI / RM)))
        bottom = system["currents"]
        current = gap_current_primitives(bottom, system["items"], edge, widths)
        phi = bottom["sheet_longitude"][: current["line"].shape[1]]
    # The two geometries use different numbers of longitude samples.
    # Normalize for spatial RMS, retaining the complex time phase.
    fourier = np.stack([np.cos(phi), np.sin(phi)]) * np.sqrt(2) / len(phi)
    line = current["line"][0]
    strip = line + current["closed"][0, 0] + current["open"][0, 0]
    return fourier @ np.stack([line, strip])


def response(system, ocb, band_only, omega):
    """Compute phasor powers in W without the peak factor of 1/2."""
    drive = generator(system, 1, band_only=band_only)
    rhs = gap_interface_forcing(system, **drive)
    A = system["D"] + 1j * omega * system["H"]
    scale = np.sqrt(abs(A.diagonal()))
    y = np.linalg.solve(A / np.outer(scale, scale), rhs / scale) / scale

    current = system["Q"] @ y
    bottom = system["currents"]
    K = bottom["current"].transpose(0, 2, 1) @ (system["lift"] @ current)
    E = np.einsum("ijp,jp->ip", system["resistance"], K)
    joule = np.vdot(K, E * bottom["area"]).real
    port = system["interface"]
    wave = gap_interface_state(system, y, **drive)
    phi = wave["coefficients"]
    loss = np.vdot(phi, port["K"] @ phi).real
    source = -np.vdot(wave["current"], drive["potential"] * port["area"]).real
    source -= np.vdot(wave["edge_current"], drive["edge_potential"] * port["edge_weight"]).real
    defect = abs(joule + loss - source) / abs(source)
    assert joule > 0 and loss > 0 and defect < 1e-9
    return np.array([joule, loss]), ocb @ current[: len(system["items"])], defect


def scan(degree, stream, pieces):
    """Keep only the physical observables at each resolution."""
    system = dipole(degree, stream, pieces)
    ocb = northern_current(system)
    return {
        (band, w): response(system, ocb, band, w) for band in (True, False) for w in (0, 0.1, 1)
    }


def main():
    """Compare traced and analytic geometry at each degree."""
    print(
        "stream N pieces drive omega[rad/s] native_Joule[W] native_wave[W] "
        "native_line[A/rad] native_strip[A/rad] rel_Joule rel_wave "
        "err_line[A/rad] err_strip[A/rad] max_rel_work_defect"
    )
    for stream, degrees in ((12, (3, 6, 10, 16, 24, 32)), (20, (32, 48, 64))):
        for n in degrees:
            native = scan(n, stream, None)
            for pieces in (6, 12) if n == degrees[-1] else (6,):
                traced = scan(n, stream, pieces)
                for (band, w), (power, current, defect) in native.items():
                    p, c, d = traced[band, w]
                    amplitude = np.linalg.norm(current, axis=1)
                    error = np.linalg.norm(c - current, axis=1)
                    values = (*power, *amplitude, *(p / power - 1), *error, max(defect, d))
                    print(
                        stream,
                        n,
                        pieces,
                        "jump" if band else "smooth",
                        w,
                        *(f"{x:.8g}" for x in values),
                    )


if __name__ == "__main__":
    main()
