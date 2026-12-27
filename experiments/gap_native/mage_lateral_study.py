"""Pressure and acoustic sensitivity of the coupled dipole gap."""

import json
from pathlib import Path

import numpy as np

from experiments.gap_native.mage_lateral import GAMMA, tube_background
from experiments.gap_native.mage_lateral_gap import (
    LATITUDE,
    legs,
    pressure_admittance,
    response,
    shear_admittance,
    wind_gap,
)
from experiments.gap_native.mage_return_modes import PATHS

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-exchange-2026-12-26"
PERIODS = (60, 180, 600, 1800, 3600)


def aperture(system, line):
    """Test W=(1-x²)² cos(phi) across both ends. Result in A."""
    port = system["interface"]
    tau = port["tau"]
    x = 2 * (tau - port["tau_tie"]) / (port["tau_o"] - port["tau_tie"]) - 1
    W = np.where(port["band"], (1 - x * x) ** 2 * np.cos(port["longitude"]), 0.0)
    weight = np.linalg.lstsq(port["values"].T, W, rcond=None)[0]
    np.testing.assert_allclose(port["values"].T @ weight, W, atol=1e-10)
    return weight[: len(line["K"])]


def characterize(paths, tubes):
    """Check the equilibrium and asymmetry assumptions."""
    shape = len(LATITUDE), 12
    V = tubes["volume"].reshape(shape)
    P = tubes["pressure"].reshape(shape)
    dV = np.diff(np.log(V), axis=0)
    dS = np.diff(np.log(P) + GAMMA * np.log(V), axis=0)
    k = tubes["stiffness"]
    i = tubes["index"]
    T = np.trapezoid(
        np.hypot(1 / paths["va_m_s"][i], 1 / paths["ca_m_s"][i, None]), paths["s_m"][i], axis=1
    )
    interior = paths["lat_deg"][i] <= 45
    return dict(
        sampled_rays=len(k),
        negative_individual_slopes=int(np.sum(dV * dS < 0)),
        tested_slopes=dV.size,
        negative_ring_springs=int(np.sum(k[::12] < 0)),
        max_beta=float(tubes["beta"].max()),
        min_effective_to_mean_pressure=float(tubes["pressure_ratio"].min()),
        median_inner_flights=[float(np.median(x[interior])) for x in (T, tubes["sound_s"])],
        spring_S_per_s=np.mean((k / tubes["flux"]).reshape(shape), axis=1).tolist(),
    )


def study(
    system,
    paths,
    step,
    *,
    stride=1,
    split=0.5,
    count=16,
    speed="boris",
    quadrature=6,
    compare=True,
):
    """Use a wind proportional to exp(t/T) cos(2 pi t/T) up to t=0."""
    tubes = tube_background(paths, step, LATITUDE, stride=stride)
    stats = characterize(paths, tubes)
    if stats["negative_ring_springs"]:
        raise ValueError("Unstable ring. Do not assume a passive continuation.")
    line = legs(system, paths, tubes, count, split=split, speed=speed, quadrature=quadrature)
    test = aperture(system, line)
    K = line["K"]
    root = np.linalg.cholesky(K)
    results = []
    for period in PERIODS:
        s = (1 + 2j * np.pi) / period
        shear = shear_admittance(line, s)
        G = line["pressure_gradient"]
        full = pressure_admittance(tubes, G, s, sound=tubes["mass"].shape[-1])
        loads = {"full": full}
        if compare:
            loads.update(
                shear=np.zeros_like(full),
                static=pressure_admittance(tubes, G, s),
                balanced=pressure_admittance(tubes, G, s, balanced=True),
                eight=pressure_admittance(tubes, G, s, sound=8),
            )
        for model, load in loads.items():
            r = response(system, line, shear, load, s)
            cur = np.linalg.solve(root, r["current"])
            if model == "full":
                reference = cur
                power = r["joule"]
            flux = test @ r["current"]
            shift = -(line["azimuth_gradient"] @ r["center"]) / (s * tubes["flux"][:, None])
            entropy = tubes["entropy_slope"][:, None] * shift
            results.append(
                dict(
                    period=period,
                    peak_displacement_deg=float(np.degrees(abs(shift).max())),
                    peak_relative_entropy=float(abs(entropy).max()),
                    model=model,
                    aperture_A=[float(flux.real), float(flux.imag)],
                    joule_MW=float(r["joule"] / 1e6),
                    wind_MW=float(r["wind"] / 1e6),
                    work_ratio=float(r["pressure_work"] / r["wind"]),
                    work_defect=float(r["defect"]),
                    current_defect=float(r["residual"]),
                    current_relative=float(
                        np.linalg.norm(cur - reference) / np.linalg.norm(reference)
                    ),
                    power_relative=float(r["joule"] / power - 1),
                )
            )
    return dict(conditions=stats, results=results)


def main():
    """Save full, reduced and physical-assumption controls."""
    with np.load(PATHS) as f:
        paths = dict(f)
    system = wind_gap(paths["re_m"][0])
    runs = {}
    for step in (1099, 1320, 1458):
        data = study(system, paths, step)
        runs[str(step)] = data
        print(step, data["conditions"], flush=True)
        for model in ("shear", "static", "eight"):
            print(
                model,
                [round(x["current_relative"], 5) for x in data["results"] if x["model"] == model],
                flush=True,
            )
    for key, args in (
        ("angular6", dict(degree=6)),
        ("angular8", dict(degree=8)),
        ("angular10", dict(degree=10)),
        ("angular12", dict(degree=12)),
        ("angular16", dict(degree=16)),
        ("angular18", dict(degree=18)),
        ("midpoint", dict(quadrature=1)),
        ("quad8", dict(quadrature=8)),
        ("near", dict(split=0.375)),
        ("far", dict(split=0.625)),
        ("sound64", dict(stride=4)),
        ("sound128", dict(stride=2)),
        ("shear32", dict(count=32)),
        ("shear_fine", dict(count=None)),
        ("physical", dict(speed="physical")),
    ):
        print(key, flush=True)
        gap = wind_gap(paths["re_m"][0], **args) if "degree" in args else system
        runs[key] = study(gap, paths, 1099, compare=False, **({} if gap is not system else args))
    (ROOT / "coupled.json").write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
