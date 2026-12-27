"""Harmonic response at both ends of the dipole connector range.

Run with python -m experiments.gap_native.crossing_limit. The first
control drives only the untied band, allowing a generator jump at
the OCB. The second extends a smooth generator across the OCB onto
the caps, so the drive stays nonzero as the band disappears.

Real phasor work below omits the usual factor 1/2 for peak phasors.
The wave term is the positive load work of the voltage drop.
Subtracting the generator work gives net outward wave power.
"""

import numpy as np

from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_connector import dipole_arc_length
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)

RI, RC, RM = 6.5e6, 9.75e6, 19.5e6
SPEED = 1e6
TAU_O = np.sqrt(1 - RC / RM)


def dipole_case(interval):
    """Use fixed conductance, negligible Hall and no wind."""
    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=5, RI=RI, RM=RM, main_field_B0=3e-5)
    one = np.ones(inputs.model_grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=1e-7 * one, grid=inputs.model_grid)
    return assemble_gap(
        inputs,
        [0, 1],
        coupling_radius=RC,
        coupling_interval=interval,
        arc_speed=SPEED,
        alfven_speed=SPEED,
        cap_degree=4,
        closed_count=4,
        load_degree=14,
        max_order=1,
        current_basis="flux",
        radial_nodes_per_piece=16,
    )


def ribbon_circuit(system):
    """Select a unit cos(longitude) arc current in A per radian.

    The independent coordinate already includes the opposite
    edge currents that cancel both legs below the cut.
    """
    i = next(
        i
        for i, (kind, _, m, phase) in enumerate(system["items"])
        if (kind, m, phase) == ("sheet_tied", 1, "cos")
    )
    return system["Q"][i]


def generator(system, m, band_only):
    """Sample the same voltage on the active patches and their edges."""
    port = system["interface"]
    # The band drive vanishes quadratically at the grazing fold.
    # The extended drive also has the regular polar factor.
    drive = {}
    for prefix in ("", "edge_"):
        tau = port[prefix + "tau"]
        g = 1e3 * port[prefix + "branch"] * tau**2 * np.cos(m * port[prefix + "longitude"])
        if band_only:
            g *= port["edge_name"] != "cap" if prefix else port["band"]
        else:
            g *= (1 - tau**2) ** (m / 2)
        drive[prefix + "potential"] = g

    return drive


def harmonic_work(system, m, omega, *, band_only):
    """Return Joule, wave and generator work in W at omega in rad/s."""
    port = system["interface"]
    drive = generator(system, m, band_only)
    # Dividing by the diagonal scales avoids mixing the amplitudes
    # of thin current sheets and broad volume profiles.
    rhs = gap_interface_forcing(system, **drive)
    A = system["D"] + 1j * omega * system["H"]
    scale = np.sqrt(abs(A.diagonal()))
    y = np.linalg.solve(A / np.outer(scale, scale), rhs / scale) / scale

    # Independent integrals on the ionosphere and the wave ports.
    bottom = system["currents"]
    K = bottom["current"].transpose(0, 2, 1) @ (system["Q"] @ y)
    E = np.einsum("ijp,jp->ip", system["resistance"], K)
    joule = np.vdot(K, E * bottom["area"]).real
    wave = gap_interface_state(system, y, **drive)
    if m == 1 and port["tau_tie"]:
        # Faraday on the ribbon. The wave work voltage is already
        # corrected for the path integral on the cut.
        side = "inner" if port["band"].any() else "cap"
        weight = port["edge_weight"] * port["edge_branch"] * np.cos(port["edge_longitude"])
        drop = (weight * (port["edge_name"] == side)) @ wave["edge_potential"]
        emf = 1j * omega * ribbon_circuit(system) @ system["H"] @ y
        # Normalize even a zero DC drop by the applied voltage.
        scale = np.max(abs(drive["edge_potential"])) * np.sum(
            abs(weight[port["edge_name"] == side])
        )
        assert abs(drop - emf) < 1e-10 * scale
    phi = wave["coefficients"]
    loss = np.vdot(phi, port["K"] @ phi).real
    source = -np.vdot(wave["current"], drive["potential"] * port["area"]).real
    source -= np.vdot(wave["edge_current"], drive["edge_potential"] * port["edge_weight"]).real
    return joule, loss, source


def step_response(system):
    """Return Joule power and energy after a band voltage step."""
    f = gap_interface_forcing(system, **generator(system, 1, True))
    H, D, F = (system[k] for k in ("H", "D", "F"))
    state = gap_linkage_evolution(
        H,
        F,
        D,
        [0, 100],
        np.zeros((F.shape[1], 2)),
        np.column_stack((f, f)),
        [1, 10, 100],
        initial_amplitudes=np.zeros_like(f),
        return_rates=True,
        resolve_fast_modes=bool(system["interface"]["tau_tie"]),
    )
    y = state["amplitudes"]
    loss = np.sum(y * (D @ y), axis=0)
    storage = np.sum(y * (H @ state["amplitude_rate"]), axis=0)
    np.testing.assert_allclose(loss + storage, f @ y, rtol=1e-9)
    fac = system["Q"][: len(system["items"])] @ y
    joule = loss - np.sum(fac * (system["upper_loss"] @ fac), axis=0)
    return np.stack((joule, state["energy"]))


def main():
    """Approach each endpoint from a partially tied band."""
    short = (1, 0.2, 0.05, 0.02, 0.005, 0.001, 0)
    remaining = np.array([2e-2, 2e-3, 2e-4, 2e-5])
    long = dipole_arc_length(RC, TAU_O * (1 - remaining)) / SPEED
    # Deliberately exceed the last transit time for the all-tied case.
    for band_only, intervals in ((True, short), (False, [*long, 100])):
        print("Band-only generator" if band_only else "Generator on band and caps")
        print("m, omega [rad/s], Joule [W], wave [W], generator [W], relative work defect")
        for dt in intervals:
            system = dipole_case(dt)
            tau = system["attrs"]["tau_tie"]
            print("Interval [s], tau_tie, untied fraction", dt, tau, 1 - tau / TAU_O)
            if tau:
                z = ribbon_circuit(system)
                H = z @ system["H"] @ z
                D = z @ system["D"] @ z
                print("Ribbon H [H], H/tau³ [H], D [ohm], H/D [s]", H, H / tau**3, D, H / D)
            if band_only:
                heat, energy = step_response(system)
                print("Step at 1, 10 and 100 s, Joule [W], energy [J]", heat, energy)
            for m in (0, 1):
                for omega in (0, 0.1, 1):
                    j, w, g = harmonic_work(system, m, omega, band_only=band_only)
                    defect = abs(j + w - g) / g
                    assert j > 0 and w > 0 and g > 0 and defect < 1e-7
                    print(m, omega, j, w, g, defect)


if __name__ == "__main__":
    main()
