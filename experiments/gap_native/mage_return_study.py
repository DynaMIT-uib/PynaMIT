"""Test reduced shear paths against frozen profiles from both archives.

Run after mage_return_paths. Numerical errors compare discretizations
of the same shear equations. They cannot measure the fidelity of those
equations to a driven magnetic storm.
"""

import json
from pathlib import Path

import numpy as np
from scipy.constants import c, mu_0

from experiments.gap_native.mage_return import junctions, profile, scattering, sections

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-return-2026-12-26"
PERIODS = np.array([30.0, 60.0, 120.0, 300.0, 600.0])
LAYERS = (4, 8, 16, 32, 64)


def magnitude(A):
    """Largest amplitude error over all two-ended unit inputs."""
    return np.linalg.svd(A, compute_uv=False)[..., 0]


def stats(x):
    """Median, 90th percentile and max across labelled paths."""
    return np.percentile(x, [50, 90, 100]).tolist()


def prompt(tau, Y, count, step=10.0):
    """First-bin reflection with no incident history on long paths.

    Compute both diagonal responses by propagating unit pulses.
    Cross-transmission is exactly zero before a full transit.
    """
    delays, y = sections(tau, Y, count)
    ratio = delays[:, 0] / step
    if np.any(ratio * count < 1 - 1e-12):
        raise ValueError("Evaluate only paths at least one interval long.")
    # Independent 2x2 local junctions, with ray and source axes.
    r, h = map(
        np.array,
        zip(*(junctions(v, p) for v, p in zip(y, Y[:, [0, -1]], strict=True)), strict=True),
    )
    state = np.zeros((count, 2, len(y), 2))
    pulse = np.broadcast_to(np.eye(2)[:, None, :], (2, len(y), 2)).copy()
    total = np.zeros_like(pulse)
    r, h = r.T[..., None], h.T[..., None]
    for j in range(count):
        active = np.maximum(1 - j * ratio, 0)
        if not np.any(active):
            break
        right = np.concatenate((pulse[:1], state[:, 0]))
        left = np.concatenate((state[:, 1], pulse[1:]))
        north, south = r * right + h * left, h * right - r * left
        total += np.stack((north[0], south[-1])) * active[:, None]
        state[:, 0], state[:, 1] = south[:-1], north[1:]
        pulse.fill(0)
    np.testing.assert_array_equal(total[0, :, 1], 0.0)
    np.testing.assert_array_equal(total[1, :, 0], 0.0)
    return total.transpose(1, 0, 2)


def compare(paths, run, speed):
    """Measure frequency errors, early return and applicability."""
    mask = (paths["run"] == run) & paths["valid"] & (paths["open_flags"] == 0)
    idx = np.flatnonzero(mask)
    tau, Y = profile(paths, idx, speed)
    T = tau[:, -1]
    ports = Y[:, [0, -1]]
    fine, ay = sections(tau, Y, None)
    L = np.sum(fine / ay, axis=1)
    C = np.sum(fine * ay, axis=1)
    weighted_T = np.sqrt(L * C)
    omega = 2 * np.pi / PERIODS[:, None]
    exact = scattering(fine, ay, ports, omega)
    dc = scattering(fine, ay, ports, 0.0)
    unit = exact.swapaxes(-1, -2).conj() @ exact
    defect = np.max(abs(unit - np.eye(2)))
    assert defect < 1e-9
    alternatives = {
        "delay": dc * np.exp(-1j * omega * T)[..., None, None],
        "one": scattering(weighted_T[:, None], np.sqrt(C / L)[:, None], ports, omega),
    }
    # Retain the frozen flight times but drop spatial variation
    # of the transverse metric. Anchor its value at the northern
    # port. Use the original physical ports for every comparison.
    speed_limit = c if speed == "physical" else paths["ca_m_s"][idx, None]
    slow = np.hypot(1 / paths["va_m_s"][idx], 1 / speed_limit)
    flat = slow * (Y[:, :1] / slow[:, :1])
    alternatives["speed_only"] = scattering(*sections(tau, flat, None), ports, omega)
    # Reintegrate on alternating arc-length samples to check
    # gridding, including the change of the integrated flight time.
    ds = np.diff(paths["s_m"][idx, ::2], axis=1)
    coarse = np.cumsum(ds * (slow[:, :-2:2] + slow[:, 2::2]) / 2, axis=1)
    rough = np.column_stack((np.zeros(len(T)), coarse))
    alternatives["half_grid"] = scattering(*sections(rough, Y[:, ::2], None), ports, omega)
    moment_error = 0.0
    for n in LAYERS:
        d, y = sections(tau, Y, n)
        alternatives[str(n)] = scattering(d, y, ports, omega)
        moment_error = max(
            moment_error,
            float(np.max(abs(np.sum(d * y, axis=1) / C - 1))),
            float(np.max(abs(np.sum(d / y, axis=1) / L - 1))),
        )
    errors = {k: magnitude(v - exact) for k, v in alternatives.items()}
    # Compare equal-time midpoint layers with the matched pairs at
    # the same cost. They also transmit DC, but have different slopes.
    for n in (8, 16):
        mid = np.stack(
            [
                np.interp((np.arange(n) + 0.5) * t[-1] / n, t, v)
                for t, v in zip(tau, Y, strict=True)
            ]
        )
        d = np.broadcast_to(T[:, None] / n, mid.shape)
        errors["mid" + str(n)] = magnitude(scattering(d, mid, ports, omega) - exact)
    assert moment_error < 1e-10
    long = T >= 10
    early = prompt(tau[long], Y[long], 256)
    amplitude = magnitude(early)
    finer = prompt(tau[long], Y[long], 512)
    latency = dict(
        count=int(long.sum()),
        same_bin_amplitude=stats(amplitude),
        fraction_over_1pct=float(np.mean(amplitude > 0.01)),
        fraction_over_10pct=float(np.mean(amplitude > 0.1)),
        difference_256_vs_512=stats(magnitude(early - finer)),
    )
    for n in (8, 16, 32):
        other = prompt(tau[long], Y[long], n)
        latency["error_" + str(n)] = stats(magnitude(early - other))
    B = paths["B_T"][idx]
    beta = 2 * mu_0 * paths["pressure_Pa"][idx] / B**2
    u = np.hypot(paths["u_parallel_m_s"][idx], paths["u_perp_m_s"][idx])
    lat = paths["lat_deg"][idx]
    summary = dict(
        paths=len(idx),
        flight_s=stats(T),
        max_beta=stats(beta.max(axis=1)),
        max_speed_ratio=stats((u * slow).max(axis=1)),
        superluminal_classical=int(np.sum(np.max(paths["va_m_s"][idx], axis=1) > c)),
        one_section_lateness=stats(weighted_T / T - 1),
        unitarity=float(defect),
        moments=moment_error,
        latency=latency,
        groups={},
    )
    for label, sel in {
        "all": np.ones_like(long),
        "interior": lat <= 50,
        "outer": lat > 50,
        "long": long,
        "high_beta": beta.max(axis=1) > 1,
    }.items():
        if not sel.any():
            continue
        result = dict(count=int(sel.sum()), travel=stats(T[sel]), errors={})
        for key, value in errors.items():
            result["errors"][key] = [stats(v[sel]) for v in value]
        summary["groups"][label] = result
    # Inspect the change of transit time across the density drop.
    summary["slices"] = {}
    for step in np.unique(paths["step"][idx]):
        rows = []
        for latitude in np.unique(lat):
            use = (lat == latitude) & (paths["step"][idx] == step)
            if use.any():
                rows.append(
                    [
                        float(latitude),
                        int(use.sum()),
                        float(np.median(T[use])),
                        float(np.median(paths["rho_kg_m3"][idx[use], 0] / 1.67e-21)),
                        float(np.median(abs(exact[2, use, 0, 0]) ** 2)),
                    ]
                )
        summary["slices"][str(step)] = rows
    print(
        run,
        speed,
        len(T),
        "T",
        summary["flight_s"],
        "beta",
        summary["max_beta"],
        "speed ratio",
        summary["max_speed_ratio"],
        "early",
        latency,
        flush=True,
    )
    for key in errors:
        print(
            key,
            "all p90",
            np.round(np.percentile(errors[key], 90, axis=1), 6),
            "inner p90",
            np.round(np.percentile(errors[key][:, lat <= 50], 90, axis=1), 6),
        )
    # Keep the measured reference and the two speed sensitivities
    # distinguishable even for the same path. Store numerical errors
    # on individual lines as the percentiles hide narrow resonances.
    bank = {k: paths[k][idx] for k in ("run", "step", "time_s", "lat_deg", "lon_deg", "re_m")}
    bank.update(
        path_index=idx,
        speed=np.full(len(idx), speed),
        speed_limit_m_s=np.broadcast_to(speed_limit, slow.shape)[:, 0],
        transit_s=T,
        layer_Y=sections(tau, Y, 32)[1],
        port_Y=ports,
        L_H=L,
        C_F=C,
        beta_max=beta.max(axis=1),
        flow_over_speed_max=(u * slow).max(axis=1),
        amplitude_error=errors["32"].T,
    )
    return summary, bank


def main():
    """Reproduce the six-quantity and frequency controls."""
    with np.load(ROOT / "paths.npz") as f:
        paths = dict(f)
    result = {
        "period_s": PERIODS.tolist(),
        "statistics": ["median", "p90", "max"],
        "slice_columns": [
            "north_lat_deg",
            "count",
            "median_transit_s",
            "median_north_density_cm3",
            "median_reflected_power_120s",
        ],
    }
    banks = []
    for case in (("dong", "boris"), ("dong", "physical"), ("control", "physical")):
        result["_".join(case)], bank = compare(paths, *case)
        banks.append(bank)
    values = {k: np.concatenate([b[k] for b in banks]) for k in banks[0]}
    np.savez_compressed(ROOT / "return32.npz", period_s=PERIODS, **values)
    (ROOT / "response.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
