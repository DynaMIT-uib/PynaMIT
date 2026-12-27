"""Return outgoing band voltages to the opposite dipole crossing.

Run with python -m experiments.gap_native.crossing_echo. This is a
linear impulse-response experiment. Term zero is the wind response
with no incoming wave. Term k+1 is the response to the delayed
outgoing wave of term k, with the wind off. No cap wave returns.
Compare three controls. A common delay preserves the load norm.
Delaying the wave field separately on each tube and projecting
onto gradients is contractive in that norm. Delaying the scalar
voltage directly need not be. These are prescribed echo tests,
with no dynamical magnetosphere.
"""

import numpy as np
from kompe.constants import MU0

from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_connector import dipole_arc_length
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)

RI = 6500e3
RC = RI * 4
RM = RI / np.cos(np.radians(70.0)) ** 2
SPEED = 1e6


def wind_system(degree):
    """Switch on a zonal wind with a 20 s ramp and negligible Hall."""
    inputs = InputPreparation(Nmax=5, Mmax=1, Ncs=5, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=1e-5 * one, grid=grid)
    x = np.cos(np.radians(grid.theta))
    inputs.set_neutral_wind(0 * one, 60 * x * np.cos(np.radians(grid.phi)), grid=grid)
    return assemble_gap(
        inputs,
        [0, 400],
        alfven_speed=SPEED,
        cap_degree=degree,
        closed_count=degree,
        load_degree=2 * degree + 4,
        max_order=1,
        coupling_radius=RC,
        arc_speed=SPEED,
        coupling_interval=5,
        current_basis="flux",
        stream_degree=degree + 3,
        radial_nodes_per_piece=max(12, 2 * degree),
        radial_pieces=3,
        reconstruct=True,
    )


def flight_time(tau):
    """Return the time between cut crossings in seconds."""
    return dipole_arc_length(RC, tau) / SPEED


def field_return(system, times, outgoing):
    """Delay conjugate electric fields before projecting to voltage.

    In a dipole meridional and zonal gradients carry weights
    proportional to 1/|b_r| and |b_r|. Reflect the branch labels
    before differentiation to include the meridional sign change.
    A.T A = K on the band. Delay A v and project with K^-1 A.T.
    The same construction returns the conjugate voltage exactly
    at zero frequency and never increases integrated wave energy.
    """
    top, load = system["upper"], system["load"]
    use = top["band"]
    n = load["band_count"]
    labels = load["labels"][:n]
    opposite = []
    for m, phase, name in labels:
        other = "south" if name.startswith("north") else "north"
        opposite.append(labels.index((m, phase, other + name[5:])))
    tau = top["tau"][use]
    cosine = 2 * tau / np.sqrt(1 + 3 * tau**2)
    area = top["area"][use] / (MU0 * SPEED * RC**2)
    weight = np.stack((area / cosine, area * cosine))
    gradient = load["gradient"][:, use, :n]
    A = (np.sqrt(weight)[:, :, None] * gradient).reshape(-1, n)
    K = load["K"][:n, :n]
    np.testing.assert_allclose(A.T @ A, K, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(K[np.ix_(opposite, opposite)], K, rtol=1e-11, atol=1e-10)
    wave = A @ outgoing[opposite]
    delays = np.tile(flight_time(tau), 2)
    for row, delay in zip(wave, delays, strict=True):
        row[:] = np.interp(times - delay, times, row, left=0)
    incoming = np.zeros_like(outgoing)
    incoming[:n] = np.linalg.solve(K, A.T @ wave)
    received = np.sum(incoming[:n] * (K @ incoming[:n]))
    sent = np.sum(outgoing[:n] * (K @ outgoing[:n]))
    assert received <= (1 + 1e-11) * sent
    return incoming


def echo_currents(system, times, *, transport, returns=3):
    """Measure each return on the north OCB at longitude zero, mA/m."""
    port = system["interface"]
    columns = system["attrs"]["upper_longitudes"]
    time_ocb = flight_time(port["tau_o"])
    # Conjugation reverses the latitude rows and preserves longitude.
    # Edge order is inner band, outer band, cap, each south then north.
    opposite = np.arange(len(port["area"])).reshape(-1, columns)[::-1].ravel()
    edges = np.arange(len(port["edge_weight"])).reshape(-1, 2, columns)[:, ::-1].ravel()
    active = np.flatnonzero(port["band"])
    rim = np.flatnonzero(port["edge_name"] != "cap")
    delay = flight_time(port["tau"][active])
    rim_delay = flight_time(port["edge_tau"][rim])
    if transport == "common":
        delay.fill(time_ocb)
        rim_delay.fill(time_ocb)
    forcing = system["forcing"][:, :1] * np.minimum(times / 20, 1)
    potential = np.zeros((len(opposite), len(times)))
    edge = np.zeros((len(edges), len(times)))
    current = []
    incident = np.zeros((len(port["K"]), len(times)))
    for k in range(returns + 1):
        if k:
            forcing = gap_interface_forcing(system, potential, edge)
        state = gap_linkage_evolution(
            system["H"],
            system["F"],
            system["D"],
            times,
            np.zeros((len(system["F"].T), len(times))),
            forcing,
            times,
            initial_amplitudes=np.zeros(len(system["H"])),
        )
        at = gap_interface_state(
            system, state["amplitudes"], potential=potential, edge_potential=edge
        )
        # Sum coincident electrical edges before conversion to A/m.
        line = at["edge_current"].reshape(3, 2, columns, -1)[1:, 1, 0].sum(axis=0)
        current.append(line * 1e3 / (RI * np.cos(np.radians(70.0))))
        if k == returns:
            break
        # The open-circuit voltage is twice the incoming wave. The
        # support before launch is zero. Never extrapolate a wave.
        if transport == "field":
            incident = field_return(system, times, incident + at["coefficients"])
            potential = 2 * (port["values"].T @ incident)
            edge = 2 * (port["edge_values"].T @ incident)
            continue
        for i, t in zip(active, delay, strict=True):
            potential[i] = 2 * np.interp(times - t, times, at["outgoing"][opposite[i]], left=0)
        for i, t in zip(rim, rim_delay, strict=True):
            edge[i] = 2 * np.interp(times - t, times, at["edge_outgoing"][edges[i]], left=0)
    return np.array(current)


def voltage_step(system):
    """Contrast a sudden band voltage with immediate DC equilibrium."""
    p = system["interface"]
    b = p["band"]
    e = p["edge_name"] != "cap"
    g = 1e3 * b * p["branch"] * (p["tau"] / p["tau_o"]) ** 2 * np.cos(p["longitude"])
    h = (
        1e3
        * e
        * p["edge_branch"]
        * (p["edge_tau"] / p["tau_o"]) ** 2
        * np.cos(p["edge_longitude"])
    )
    f = gap_interface_forcing(system, g, h)
    ydc = np.linalg.solve(system["D"], f)
    t = np.array([0.0, 0.1, 1.0, 5.0, 20.0, 100.0, 1000.0])
    sol = gap_linkage_evolution(
        system["H"],
        system["F"],
        system["D"],
        [0, 1000],
        np.zeros((len(system["F"].T), 2)),
        np.stack((f, f), 1),
        t,
        initial_amplitudes=np.zeros_like(f),
    )
    x = np.c_[sol["amplitudes"], ydc]
    state = gap_interface_state(
        system,
        x,
        potential=g[:, None] + np.zeros(x.shape[1]),
        edge_potential=h[:, None] + np.zeros(x.shape[1]),
    )
    sel = (p["edge_name"] != "inner") & (p["edge_branch"] > 0) & (p["edge_longitude"] == 0)
    currents = state["edge_current"][sel]
    print("Voltage step, initial edges [A/rad]", currents[:, 0])
    print("t [s]", t, "then DC")
    print("North OCB [A/rad]", currents.sum(axis=0))


def main():
    """Check causality, timing and resolution of the first returns."""
    for degree in (4, 8, 12):
        system = wind_system(degree)
        T = flight_time(system["attrs"]["tau_o"])
        print(f"Degree {degree}, OCB travel time {T:.3f} s")
        voltage_step(system)
        print("Transport, dt (s), return, peak (mA/m), time (s), peak before k(T-dt) (mA/m)")
        for transport, dt in (("common", 1.0), ("voltage", 1.0), ("field", 2.0), ("field", 1.0)):
            times = np.arange(0, 3.5 * T, dt)
            lines = echo_currents(system, times, transport=transport)
            for k, signal in enumerate(abs(lines)):
                early = signal[times < k * (T - dt)].max(initial=0)
                if transport == "common" and k:
                    assert early < 1e-10 * signal.max()
                print(transport, dt, k, signal.max(), times[signal.argmax()], early)


if __name__ == "__main__":
    main()
