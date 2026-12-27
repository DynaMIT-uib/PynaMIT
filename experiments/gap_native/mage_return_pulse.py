"""Close the zonal gap with MAGE shear paths for a finite wind pulse.

The imposed wind has a sin^4 envelope from t=0 to 60 s. Invert
the *coupled* continuous-time response, including all reflections.
Use a vertical Laplace contour to suppress wrap-around. Undo its
exponential weight after inversion. No physical damping is added.
"""

import json

import numpy as np
from scipy.integrate import cumulative_trapezoid

from experiments.gap_native.mage_return import scattering, sections
from experiments.gap_native.mage_return_modes import (
    PATHS,
    bundle,
    dipole,
    driven_gap,
    modal_return,
)


def pulse_transform(s, duration):
    """Transform sin^4(pi t / duration) on its finite support."""
    a = 2 * np.pi / duration
    return -np.expm1(-s * duration) * (1.5 * a**4) / (s * (s**2 + a**2) * (s**2 + 4 * a**2))


def pulse(system, strip, model, *, dt=1.0, window=1024.0, exponent=16.0):
    """Recover Joule power and the complete band current over 240 s."""
    tau, Y, gradient, weight, K = strip
    ends = Y[:, [0, -1]]
    count = round(window / dt)
    omega = 2 * np.pi * np.fft.rfftfreq(count, dt) - 1j * exponent / window
    s = 1j * omega
    t = np.arange(round(240 / dt) + 1) * dt
    transform = pulse_transform(s, 60.0)

    def invert(transfer):
        f = transform[:, None] * transfer
        return (np.fft.irfft(f, n=count, axis=0)[: len(t)] / dt) * np.exp(
            exponent * t[:, None] / window
        )

    envelope = np.sin(np.pi * np.minimum(t / 60, 1)) ** 4
    window_error = np.max(abs(invert(np.ones((len(s), 1)))[:, 0] - envelope))
    if model == "escape":
        R = np.zeros_like(K)
    elif model == "delay":
        dc = scattering(*sections(tau, Y, None), ends, 0)
    else:
        times, adm = sections(tau, Y, None if model == "fine" else int(model))
    a = np.empty((len(s), len(K)), complex)
    x = np.empty((len(s), len(system["H"])), complex)
    for first in range(0, len(s), 32):
        group = slice(first, first + 32)
        if model == "delay":
            S = dc * np.exp(-s[group, None] * tau[:, -1])[..., None, None]
        elif model != "escape":
            S = scattering(times, adm, ends, omega[group, None])
        for j, w in enumerate(omega[group]):
            if model != "escape":
                R = modal_return(K, gradient, weight, ends, S[j])
            solution = driven_gap(system, w, R)
            a[first + j] = solution["incoming"]
            x[first + j] = solution["amplitudes"]
    y = invert(x)
    rate = invert(s[:, None] * x)
    incoming = invert(a)
    port = system["interface"]
    J = port["J"] @ system["Q"][: len(system["items"])]
    current = y @ J.T
    drop = np.linalg.solve(port["K"], current.T).T
    m = len(K)
    band = current[:, :m]
    exchange = np.sum(band * (2 * incoming + drop[:, :m]), axis=1)
    cap = np.sum(current[:, m:] * drop[:, m:], axis=1)
    wind = (y @ system["forcing"][:, 0]) * envelope
    # Remove both matched wave loads from the quadratic form.
    joule = np.sum(y * (y @ system["D"].T), axis=1) - np.sum(current * drop, axis=1)
    magnetic_rate = np.sum(rate * (y @ system["H"]), axis=1)
    balance = wind - magnetic_rate - joule - cap - exchange
    energy = cumulative_trapezoid(exchange, t, initial=0)
    total = np.trapezoid(wind, t)
    whitened = np.linalg.solve(np.linalg.cholesky(K), band.T).T
    summary = dict(
        peak_MW=float(joule.max() / 1e6),
        joule_MJ=float(np.trapezoid(joule, t) / 1e6),
        wind_MJ=float(total / 1e6),
        cap_MJ=float(np.trapezoid(cap, t) / 1e6),
        band_MJ=float(energy[-1] / 1e6),
        min_band_over_input=float(energy.min() / total),
        remaining_gap_MJ=float(0.5 * y[-1] @ system["H"] @ y[-1] / 1e6),
        balance=float(abs(balance).max() / wind.max()),
        drive_error=float(window_error),
    )
    return summary, whitened, joule


def main():
    """Compare identical forcing on three snapshots."""
    with np.load(PATHS) as f:
        paths = dict(f)
    result = {}
    series = {"time_s": np.arange(241)}
    system = dipole(paths["re_m"][0])
    for step in (1458, 1099, 1320):
        strip = bundle(paths, step, system)
        result[step] = {}
        for model in ("fine", "8", "16", "32", "delay", "escape", "refine"):
            if model == "refine" and step != 1458:
                continue
            if model == "refine":
                args = dict(dt=0.5, window=1536, exponent=20)
                data, current, joule = pulse(system, strip, "fine", **args)
                current, joule = current[::2], joule[::2]
            else:
                data, current, joule = pulse(system, strip, model)
            if model == "fine":
                j0, p0 = current, joule
            data["rel_current"] = float(np.linalg.norm(current - j0) / np.linalg.norm(j0))
            data["rel_power"] = float(np.linalg.norm(joule - p0) / np.linalg.norm(p0))
            print(step, model, *(f"{k}={v:.5g}" for k, v in data.items()), flush=True)
            result[step][model] = data
            series[f"power_W_{step}_{model}"] = joule
            series[f"current_{step}_{model}"] = current
            assert data["balance"] < 1e-6 and data["min_band_over_input"] > -1e-6
        # Hold the interior and the cap load fixed. Change the
        # displacement current on the resolved exterior arcs only.
        uncapped = bundle(paths, step, system, speed="physical")
        data, current, joule = pulse(system, uncapped, "fine")
        data["rel_current"] = float(np.linalg.norm(current - j0) / np.linalg.norm(j0))
        data["rel_power"] = float(np.linalg.norm(joule - p0) / np.linalg.norm(p0))
        result[step]["physical"] = data
        series[f"power_W_{step}_physical"] = joule
        series[f"current_{step}_physical"] = current
        print(step, "physical", data, flush=True)
        if step == 1458:
            for degree in (8, 10, 12):
                other = dipole(paths["re_m"][0], degree)
                data, _, joule = pulse(other, bundle(paths, step, other), "fine")
                # Compare heating across different voltage spaces.
                data["rel_power"] = float(np.linalg.norm(joule - p0) / np.linalg.norm(p0))
                key = f"degree{degree}"
                result[step][key] = data
                series[f"power_W_{step}_{key}"] = joule
                print(step, degree, data, flush=True)
    np.savez_compressed(PATHS.parent / "pulse.npz", **series)
    (PATHS.parent / "pulse.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
