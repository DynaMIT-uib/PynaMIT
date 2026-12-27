"""Move an all-tied IGRF cut and separately expose the absorbing band.

Run with the ppigrf provider. All radii below are multiples of RI.
Keep the cap apex label RM/L and the prescribed wind fixed. At
zero frequency the arc contributes no voltage. To reproduce the
reference operating point on the second cut, impose the difference
of wave voltages computed for the *reference* current. This is a
load-matching experiment specific to this drive.
"""

import numpy as np

from pynamit import InputPreparation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_crossing_currents import crossing_density
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart
from pynamit.simulation.inductive_gap import assemble_gap

RI = 6500e3
SPEED = 1e6


def grazing_strips(system, aligned):
    """Northern regular FAC amplitudes in A per apex radian.

    Integrate either side of L = rc over half a degree of apex
    latitude (cos² lambda = RI/L). Extract m=1 after integration
    of the signed outward current. Exclude all line currents.
    """
    chart = system["crossing_chart"]
    phi, r0 = chart["phi"], chart["r0"]
    grazing = np.arccos(np.sqrt(1 / r0))
    lo, hi = grazing + np.radians([-0.5, 0.5])
    q_lo = np.sin(lo) ** 2 / np.sin(grazing) ** 2
    tau = np.sqrt(1 - r0 * np.cos(hi) ** 2)
    if chart["tau_tie"]:
        region, q_hi = "tied", (tau / chart["tau_tie"]) ** 2
    else:
        region, q_hi = "band", tau / chart["tau_o"]

    def amplitude(region, a, b):
        density = crossing_density(system["items"], phi, 1, region, [a, b], integral=True)
        outward = (density[0] - density[1]) @ aligned
        return 2 * abs(np.fft.rfft(outward)[1]) / len(phi)

    return np.array([amplitude("closed", q_lo, 1.0), amplitude(region, 0.0, q_hi)])


def steady(system, voltage=None):
    """Wind-driven DC solution with optional modal cap voltage."""
    Q = system["Q"]
    aligned_map = Q[: len(system["items"])]
    rhs = system["forcing"][:, 0]
    if voltage is not None:
        rhs = rhs - aligned_map.T @ (system["interface"]["J"].T @ voltage)
    y = np.linalg.solve(system["D"], rhs)
    aligned = aligned_map @ y
    sheet = system["lift"] @ (Q @ y) + system["offset"][:, 0]
    bottom = system["currents"]
    current = bottom["current"].transpose(0, 2, 1) @ sheet
    electric = np.einsum("ijp,jp->ip", system["resistance"], current)
    joule = np.sum(current * electric * bottom["area"])
    wind = sheet @ system["wind"][:, 0]
    outward = aligned @ system["upper_loss"] @ aligned
    if voltage is not None:
        outward += voltage @ system["interface"]["J"] @ aligned
    np.testing.assert_allclose(wind - outward, joule, rtol=1e-11, atol=0)
    line = system["tubes"]["lines"][1, "cap"] @ aligned
    return aligned, line, joule


def compare(inputs, chart, n):
    """Compare northern OCB profiles, global heating and grazing FAC."""

    def cut(radius, interval):
        return assemble_gap(
            inputs,
            [0.0, 1.0],
            chart=chart,
            alfven_speed=SPEED,
            cap_degree=n,
            closed_count=n,
            load_degree=2 * n + 3,
            max_order=1,
            load_order=2,
            stream_degree=n + 3,
            coupling_radius=radius * RI,
            arc_speed=SPEED,
            coupling_interval=interval,
            radial_pieces=5,
            radial_nodes_per_piece=4,
        )

    reference = cut(1.5, 100)
    aligned, line, joule = steady(reference)
    tied = grazing_strips(reference, aligned)
    left = reference["interface"]
    del reference
    shifted = cut(2.0, 100)
    right = shifted["interface"]
    assert not (left["band"].any() or right["band"].any())
    # Identical Jacobi tests in RM/L and identical current labels.
    np.testing.assert_allclose(left["J"], right["J"], atol=1e-12, rtol=0)
    voltage = np.linalg.solve(left["K"], left["J"] @ aligned) - np.linalg.solve(
        right["K"], right["J"] @ aligned
    )

    def error(solution):
        _, other, power = solution
        return np.linalg.norm(other - line) / np.linalg.norm(line), power / joule - 1

    raw = error(steady(shifted))
    matched = error(steady(shifted, voltage))
    del shifted
    control = cut(1.5, 0)
    absorbing = grazing_strips(control, steady(control)[0])
    values = (
        np.sqrt(np.mean(line**2)),
        joule,
        *raw,
        *matched,
        *absorbing,
        absorbing[0] / absorbing[1],
        *tied,
        tied[0] / tied[1],
    )
    print(n, *(f"{v:.8g}" for v in values), flush=True)


def main():
    """Apply the m=1 wind in geographic south and east (m/s)."""
    inputs = InputPreparation(
        Nmax=3, Mmax=3, Ncs=4, RI=RI, RM=3 * RI, main_field_kind="igrf", main_field_epoch=2020.0
    )
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    theta, phi = np.radians(grid.theta), np.radians(grid.phi)
    u = 100 * np.sqrt(15 / (8 * np.pi))
    inputs.set_neutral_wind(
        u * np.cos(2 * theta) * np.cos(phi), -u * np.cos(theta) * np.sin(phi), grid=grid
    )
    chart = traced_tube_chart(IGRFTraceField(inputs.main_field, RI), RI, np.arange(32) * 360 / 32)
    print(
        "degree line_rms_A_per_rad joule_W raw_line_rel raw_joule_rel matched_line_rel "
        "matched_joule_rel absorbing_lo absorbing_hi absorbing_ratio tied_lo tied_hi tied_ratio"
    )
    for n in (3, 6, 9, 12):
        compare(inputs, chart, n)


if __name__ == "__main__":
    main()
