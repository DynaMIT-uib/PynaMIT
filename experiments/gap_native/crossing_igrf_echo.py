"""A reciprocal delay experiment on mismatched IGRF wave ports.

Run with python -m experiments.gap_native.crossing_igrf_echo.
Each band tube has a traced transit time at constant speed.
Split it equally around a common junction in voltage space.
That junction can mix tubes. It is a prescribed scattering law,
not a model of distributed reflection or wave conversion above
the cut. The cap waves escape and never return.

At DC the junction must join the two resolved voltages and
conserve their conjugate currents. Joining electric one-forms
pointwise is lossless before projection but the common field
need not be a gradient. We measure that error separately.

With the settings below, swapping voltage modes can amplify
power by a factor 1.285 at DC. Projecting the local field law
can lose 6.09% at DC. The joined voltage conserves DC power.
At dt = 0.125 s the first three returns peak at 4951.2, 3073.5
and 1341.4 A/rad on the north OCB. The full 40 s response (wind
and nineteen returns) peaks at 8460.4 A/rad. Halving dt from
0.25 s changes the summed waveform by 0.0384% of that peak.
By 40 s, 233.27 MJ of the 346.04 MJ sent on the band has
returned. Energy can remain in transit or be lost on projection.
This is a low spatial resolution experiment. Convergence in
time alone does not establish physical accuracy.
"""

import numpy as np
from kompe.constants import MU0
from scipy.linalg import block_diag, eigvalsh

from experiments.gap_native.igrf_trajectory import RI, wind_inputs
from pynamit.simulation.electrodynamics.gap_crossing_chart import _transit
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)

SPEED = 1e6
INTERVAL = 2.0


def wind_system():
    """Assemble a small native 2020 IGRF wind case with a lower cut."""
    return assemble_gap(
        wind_inputs(degree=3),
        [0, 40],
        coupling_radius=1.35 * RI,
        coupling_interval=INTERVAL,
        arc_speed=SPEED,
        alfven_speed=SPEED,
        cap_degree=2,
        closed_count=3,
        max_order=1,
        load_degree=7,
        load_order=2,
        stream_degree=4,
        reconstruct=True,
    )


def _branch(system, points, modes, side):
    """Pull physical work back to one northern label frame.

    The meridional derivative changes sign under conjugation.
    Lift the tangent electric field with E_r = -B_t.E_t/B_r.
    Thus metric includes dS |b_r|/(mu0 v_A r_c²), both factors
    of the gradient map and the squared norm of this lift.
    """
    top, load = system["upper"], system["load"]
    mapping = np.moveaxis(top["gradient_map"][:, :, points], -1, 0) * [side, 1]
    physical = load["gradient"][:, points][:, :, modes].transpose(1, 0, 2)
    gradient = np.linalg.solve(mapping, physical)
    field = top["field"][:, points].T
    tangent = field[:, 1:] / field[:, :1]
    cosine = np.abs(field[:, 0]) / np.linalg.norm(field, axis=1)
    weight = top["area"][points] * cosine / (MU0 * SPEED * top["radius"] ** 2)
    lift = np.eye(2) + tangent[:, :, None] * tangent[:, None, :]
    metric = weight[:, None, None] * (mapping.transpose(0, 2, 1) @ lift @ mapping)
    K = load["K"][np.ix_(modes, modes)]
    direct = (gradient.transpose(0, 2, 1) @ metric @ gradient).sum(axis=0)
    np.testing.assert_allclose(direct, K, rtol=1e-11, atol=1e-10)
    return gradient, metric, K


def band_transport(system):
    """Match band voltage modes and trace each exterior flight time.

    With power v.T K v the lossless junction S is the reflection
    in the common-voltage subspace for the block metric K. Both
    outgoing plus incoming voltages equal the joined voltage,
    and the sum of the currents K_i (out_i - in_i) vanishes.
    """
    top, load = system["upper"], system["load"]
    labels = load["labels"][: load["band_count"]]
    north = [j for j, (_, _, name) in enumerate(labels) if name.startswith("north")]
    south = []
    for index in north:
        m, phase, name = labels[index]
        south.append(labels.index((m, phase, "south" + name[5:])))
    columns = system["attrs"]["upper_longitudes"]
    i = np.flatnonzero(top["band"] & (top["branch"] > 0))
    j = np.flatnonzero(top["band"] & (top["branch"] < 0)).reshape(-1, columns)[::-1].ravel()
    for key in ("physical_tau", "longitude"):
        np.testing.assert_allclose(top[key][i], top[key][j])
    G, N, Kn = _branch(system, i, north, 1)
    Gs, S, Ks = _branch(system, j, south, -1)
    np.testing.assert_allclose(Gs, G, atol=1e-11)
    mode = np.array(north + south)
    K = load["K"][np.ix_(mode, mode)]
    joined = 2 * np.linalg.solve(Kn + Ks, np.hstack([Kn, Ks]))
    junction = np.vstack([joined, joined]) - np.eye(len(K))

    # Control: a pointwise junction in the two-component field.
    # After separate voltage projections its two traces can differ.
    common = 2 * np.linalg.solve(N + S, np.concatenate([N @ G, S @ G], axis=-1))
    Gt = G.transpose(0, 2, 1)
    local_n = np.linalg.solve(Kn, (Gt @ N @ common).sum(axis=0))
    local_s = np.linalg.solve(Ks, (Gt @ S @ common).sum(axis=0))
    local = np.vstack([local_n, local_s]) - np.eye(len(K))
    flight = _transit(
        system["crossing_chart"]["field"],
        top["radius"],
        np.degrees(top["longitude"][i]),
        top["physical_tau"][i],
        SPEED,
    )
    return dict(
        mode=mode,
        K=K,
        junction=junction,
        local=local,
        flight=flight,
        work=(Gt @ N @ G, Gt @ S @ G),
    )


def half_delay(transport, step):
    """Delay the field half a flight, then project in the load norm.

    Linear interpolation yields nonnegative weights at integer
    lags. Each K D_l is symmetric positive semidefinite and they
    sum to K. Thus D is reciprocal and a contraction in wave
    energy, with D(0) = I at zero frequency. D S D inherits both
    reciprocity and passivity with the exact DC junction S.
    """
    # Align the first possible return exactly to the time grid.
    if not 0 < step or not (INTERVAL / (2 * step)).is_integer():
        raise ValueError("Use a step dividing the half-interval.")
    lag = transport["flight"] / (2 * step)
    weights = np.maximum(1 - np.abs(np.arange(np.ceil(lag.max()) + 1)[:, None] - lag), 0)
    north, south = (np.einsum("lp,pij->lij", weights, w) for w in transport["work"])
    work = np.array([block_diag(n, s) for n, s in zip(north, south, strict=True)])
    return np.linalg.solve(transport["K"], work)


def _delay(wave, operators):
    """Apply the causal lag matrices to a sampled modal voltage."""
    delayed = np.zeros_like(wave)
    for lag, matrix in enumerate(operators[: wave.shape[1]]):
        delayed[:, lag:] += matrix @ wave[:, : wave.shape[1] - lag]
    return delayed


def _response(system, times, incident, *, wind):
    """Drive the gap and read all outgoing modes and north OCB.

    Twice the incident voltage supplies the bulk and edge samples
    of the open-circuit driver. Only the zeroth term sees the
    wind, which ramps linearly to its final value over 4 s.
    """
    port = system["interface"]
    potential = port["values"].T @ (2 * incident)
    edge = port["edge_values"].T @ (2 * incident)
    generator = gap_interface_forcing(system, potential, edge)
    forcing = generator
    if wind:
        forcing = generator + system["forcing"][:, :1] * np.minimum(times / 4, 1)
    state = gap_linkage_evolution(
        system["H"],
        system["F"],
        system["D"],
        times,
        np.zeros((system["F"].shape[1], len(times))),
        forcing,
        times,
        initial_amplitudes=np.zeros(len(system["H"])),
        resolve_fast_modes=True,
    )
    y = state["amplitudes"]
    at = gap_interface_state(system, y, potential=potential, edge_potential=edge)

    # The coincident electrical edges include opposite transfers.
    # Sum them before comparing with the physical OCB line.
    columns = system["attrs"]["upper_longitudes"]
    line = at["edge_current"].reshape(3, 2, columns, -1)[1:, 1].sum(axis=0)
    aligned = system["Q"][: len(system["items"])] @ y
    direct = system["tubes"]["lines"][1, "cap"] @ aligned
    np.testing.assert_allclose(line, direct, rtol=1e-10, atol=1e-10)

    # Include the cap waves, transfers and interference between
    # echoes in the instantaneous circuit work test.
    outgoing = incident + at["coefficients"]
    net = np.sum(outgoing * (port["K"] @ outgoing) - incident * (port["K"] @ incident), axis=0)
    load = np.sum(aligned * (system["upper_loss"] @ aligned), axis=0)
    load -= np.sum(y * generator, axis=0)
    np.testing.assert_allclose(net, load, rtol=1e-9, atol=1e-8)
    return line, outgoing


def _energy(wave, K, step):
    """Cumulative wave energy in joule by trapezoidal quadrature."""
    power = np.sum(wave * (K @ wave), axis=0)
    return np.r_[0, np.cumsum((power[1:] + power[:-1]) * (step / 2))]


def echo_currents(system, transport, step):
    """Sum every causal term through 40 s on the sampled grid.

    Each round trip delays the first possible signal by at least
    INTERVAL. The wind ramps from zero, so the term delayed by
    exactly 40 s still vanishes on the last sample. The series
    therefore terminates without a convergence threshold.

    Re-solve the gap once with the complete incident wave to
    check superposition, the delayed recurrence and net work.
    For passivity use the energies of the summed characteristics,
    retaining all cross terms. Energy still in flight at the
    end of the window is counted only on the outgoing side.
    """
    modes, K = transport["mode"], transport["K"]
    delay = half_delay(transport, step)
    times = np.arange(0, 40 + step / 2, step)
    stride = round(INTERVAL / step)
    port = system["interface"]
    incident = np.zeros((len(port["K"]), len(times)))
    incoming, outgoing = np.zeros_like(incident), np.zeros_like(incident)
    terms, gain = [], []
    for first in range(0, len(times) - 1, stride):
        # Drop the exactly silent prefix of this term.
        line, wave = _response(system, times[first:], incident[:, first:], wind=first == 0)
        terms.append(np.pad(line, ((0, 0), (first, 0))))
        incoming[:, first:] += incident[:, first:]
        outgoing[:, first:] += wave
        returned = _delay(transport["junction"] @ _delay(wave[modes], delay), delay)
        np.testing.assert_array_equal(returned[:, : stride + 1], 0)
        incident[modes, first:] = returned
        if len(terms) <= 3:
            gain.append(_energy(returned, K, step)[-1] / _energy(wave[modes], K, step)[-1])

    total, wave = _response(system, times, incoming, wind=True)
    np.testing.assert_allclose(total, np.sum(terms, axis=0), rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(wave, outgoing, rtol=1e-9, atol=1e-8)
    returned = _delay(transport["junction"] @ _delay(wave[modes], delay), delay)
    np.testing.assert_allclose(incoming[modes], returned, rtol=1e-9, atol=1e-8)
    recurrence = abs(incoming[modes] - returned).max() / abs(returned).max()
    received = _energy(incoming, port["K"], step)
    sent = _energy(wave[modes], K, step)
    emitted = _energy(wave, port["K"], step)
    assert np.all(received <= sent) and np.all(sent <= emitted)
    return dict(
        times=times,
        terms=np.array(terms),
        gain=np.array(gain),
        total=total,
        recurrence=recurrence,
        received=received,
        sent=sent,
        emitted=emitted,
    )


def main():
    """Report junction controls, echo amplitudes and energy ratios."""
    system = wind_system()
    transport = band_transport(system)
    K, times = transport["K"], transport["flight"]
    print("Flight times (s)", times.min(), times.max())
    swap = np.roll(np.eye(len(K)), len(K) // 2, axis=0)
    for name, R in [
        ("swap", swap),
        ("local", transport["local"]),
        ("joined", transport["junction"]),
    ]:
        gain = eigvalsh(R.T @ K @ R, K)
        print(name, "DC power gains", gain.min(), gain.max())
    previous = None
    for step in (0.5, 0.25, 0.125):
        result = echo_currents(system, transport, step)
        t, line = result["times"], result["terms"][:4]
        peak = abs(line).max(axis=(1, 2))
        print("Step (s)", step, "peak north OCB current (A/rad)", peak)
        print("First nonzero (s)", t[np.argmax(abs(line).max(axis=1) > 1e-10, axis=1)])
        print("Received / sent band energy for the first three returns", result["gain"])
        total = result["total"]
        print("Total peak (A/rad)", abs(total).max())
        print("Relative recurrence residual", result["recurrence"])
        print(
            "Total received, sent band and emitted all ports (J)",
            *[result[key][-1] for key in ("received", "sent", "emitted")],
        )
        if previous is not None:
            print("Relative max change", abs(previous - total[:, ::2]).max() / abs(total).max())
        previous = total


if __name__ == "__main__":
    main()
