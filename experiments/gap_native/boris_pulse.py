"""Wind pulse on the traced IGRF gap with two exterior light speeds.

Use a positive Laplace contour to suppress periodic wraparound.
Undo its exponential factor after inversion. There is no damping
added to the plasma. All physical inputs and the cut are fixed.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.constants import c

from experiments.gap_native.boris_density import mass_density
from experiments.gap_native.boris_igrf import (
    RE,
    port_maps,
    profile,
    response,
    shear_admittance,
    traced_rays,
    wind_gap,
)
from experiments.gap_native.boris_sound import prepare_sound, pressure_admittance
from experiments.gap_native.mage_return_pulse import pulse_transform

OUT = Path(__file__).resolve().parents[2] / "output/gap-boris-igrf-2026-12-26"


def pulse_spectrum(s, duration=60.0):
    """Transform the compact sin^6 envelope.

    Integrating by parts twice relates the transform of sin^6 to
    that of sin^4. The Laplace contour has strictly positive s.real.
    """
    k = np.pi / duration
    return pulse_transform(s, duration) * (30 * k**2) / (s**2 + 36 * k**2)


def invert(s, transfer, time):
    """Invert a transfer function driven by the 60 s pulse.

    Evaluate at common output times in seconds relative to onset.
    Use the positive frequencies and the conjugate negative half
    with trapezoidal weights on both ends. This allows finer peak
    sampling without adding frequency solves.
    """
    spectrum = pulse_spectrum(s)
    spectrum[[0, -1]] *= 0.5
    df = (s[1] - s[0]).imag / (2 * np.pi)
    return 2 * df * ((np.exp(time[:, None] * s) * spectrum) @ transfer).real


def experiment(system, ray, maps, line, sound, time, *, window, step, exponent):
    """Return the complete current and power histories from rest."""
    s = exponent / window + 2j * np.pi * np.fft.rfftfreq(round(window / step), step)
    current = np.empty((len(s), len(ray["K"])), complex)
    voltage = np.empty_like(current)
    amplitudes = np.empty((len(s), len(system["H"])), complex)
    worst = 0
    for i, w in enumerate(s):
        shear = shear_admittance(ray, line, w)
        pressure = pressure_admittance(ray, sound, w)
        result = response(system, ray, maps, shear, pressure, w)
        worst = max(worst, result["defect"], result["residual"])
        current[i] = result["current"]
        voltage[i] = result["voltage"]
        amplitudes[i] = result["y"]
    band = invert(s, current, time)
    volts = invert(s, voltage, time)
    y = invert(s, amplitudes, time)
    rate = invert(s, s[:, None] * amplitudes, time)
    wind = np.sin(np.pi * np.clip(time / 60, 0, 1)) ** 6
    envelope_error = np.max(np.abs(invert(s, np.ones(len(s)), time) - wind))
    # The algebraic stream offset follows the wind instantaneously.
    state = y @ (system["lift"] @ system["Q"]).T + wind[:, None] * system["offset"][:, 0]
    sheet = system["currents"]["current"].transpose(0, 2, 1) @ state.T
    E = np.einsum("ijp,jpt->ipt", system["resistance"], sheet)
    joule = np.einsum("ipt,ipt,p->t", sheet, E, system["currents"]["area"])
    work = (state @ system["wind"][:, 0]) * wind
    exchange = (band * volts).sum(axis=1)
    stored = (rate * (y @ system["H"])).sum(axis=1)
    _, free, edge = maps
    n = len(ray["K"])
    drop = np.linalg.solve(ray["K"], band.T).T
    generator = volts - drop
    cap = y @ free[n:].T + generator @ edge[n:].T
    escape = (cap * (cap @ system["interface"]["K"][n:, n:])).sum(axis=1)
    defect = abs(work - stored - joule - escape - exchange).max() / work.max()
    whitened = np.linalg.solve(np.linalg.cholesky(ray["K"]), band.T).T
    amplitude = np.linalg.norm(whitened, axis=1)
    print(
        "peak times",
        time[amplitude.argmax()],
        time[joule.argmax()],
        "peak sqrt W, MW",
        amplitude.max(),
        joule.max() / 1e6,
        "pre",
        amplitude[time < 0].max() / amplitude.max(),
        abs(joule[time < 0]).max() / joule.max(),
        "envelope",
        envelope_error,
        "frequency",
        worst,
        "energy",
        defect,
        "Joule GJ",
        np.trapezoid(joule, time) / 1e9,
        flush=True,
    )
    return whitened, joule


def main():
    """Change only the numerical speed entering transverse inertia."""
    from experiments.gap_native.boris_study import CASES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spatial",
        choices=("reference", "fine", "higher"),
        help="Check one spatial grid on the coarse contour, preserving pulse.csv.",
    )
    args = parser.parse_args()
    grid = args.spatial or "reference"
    system = wind_gap(**CASES[grid])
    ray = traced_rays(system, 32)
    print(grid, "rays", len(ray["tau"]), "modes per terminal", len(ray["north"]), flush=True)
    maps = port_maps(system)
    radius = ray["radius"] / RE
    rho = mass_density(radius.max(axis=1, keepdims=True), radius, ion_mass_amu=1.0)
    sound = prepare_sound(ray, rho, 0.5e-9)
    time = np.arange(-20, 240.125, 0.25)
    active = time >= 0

    def compare(trial, reference):
        diff = []
        for a, b in zip(trial, reference, strict=True):
            diff.append(np.linalg.norm((a - b)[active]) / np.linalg.norm(b[active]))
        return diff

    out = {}
    for speed in (c, 1e6):
        print("c*", speed, flush=True)
        line = profile(ray, rho, speed)
        print("flight s", np.percentile(line[0].sum(axis=1), [0, 50, 100]), flush=True)
        coarse = experiment(
            system, ray, maps, line, sound, time, window=512.0, step=2.0, exponent=16.0
        )
        if args.spatial:
            out[speed] = coarse
            continue
        fine = experiment(
            system, ray, maps, line, sound, time, window=640.0, step=1.0, exponent=21.0
        )
        out[speed] = fine
        print("convergence", compare(coarse, fine), flush=True)
    print("relative to c", compare(out[1e6], out[c]))
    current, joule = out[c]
    capped, power = out[1e6]
    rows = np.column_stack(
        (
            time,
            np.linalg.norm(current, axis=1),
            np.linalg.norm(capped, axis=1),
            np.linalg.norm(current - capped, axis=1),
            joule / 1e6,
            power / 1e6,
        )
    )
    OUT.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        OUT / (f"pulse-{grid}.csv" if args.spatial else "pulse.csv"),
        rows,
        delimiter=",",
        fmt="%.11g",
        comments="",
        header="time_s,current_c_sqrt_W,current_boris_sqrt_W,difference_sqrt_W,joule_c_MW,joule_boris_MW",
    )


if __name__ == "__main__":
    main()
