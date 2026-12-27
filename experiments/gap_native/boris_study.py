"""Sensitivity and numerical controls for the IGRF closed-band return.

Run python -m experiments.gap_native.boris_study [case ...]. The
controlled wind starts exponentially in the past. No incoming signal
or fitted coefficients from the archived ionosphere enter the solve.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c, mu_0
from scipy.interpolate import RegularGridInterpolator

from experiments.gap_native.boris_density import flr_mass_density, mass_density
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
from pynamit.simulation.electrodynamics.gap_crossing_chart import _transit

ROOT = Path(__file__).resolve().parents[2] / "output/gap-boris-igrf-2026-12-26"
PERIODS = [10, 30, 60, 120, 600]
CASES = dict(
    reference={},
    fine=dict(n=4, order=2, cap=3, closed=4, degree=9),
    higher=dict(n=5, order=3, cap=4, closed=5, degree=10, columns=48),
    longitude=dict(columns=48),
    load=dict(degree=11),
    magnetic=dict(n=5),
    cap_fast=dict(speed=2e6),
    cap_slow=dict(speed=5e5),
    tie5=dict(interval=5),
    tie2=dict(interval=2),
    tie1=dict(interval=1),
)


def donor(ray, paths, step=1099):
    """Transport only Dong's longitude-mean mass to the IGRF rays.

    Match by dipole apex label and fractional path length. Require
    a complete ring. This is a frozen control with no MLT mapping.
    """
    use = (
        (paths["run"] == "dong")
        & (paths["step"] == step)
        & paths["valid"]
        & (paths["lat_deg"] <= 47.5)
    )
    lat, lon, rho = [paths[k][use] for k in ("lat_deg", "lon_deg", "rho_kg_m3")]
    i = np.lexsort((lon, lat))
    phi = np.arange(15, 360, 30)
    p = np.arange(2.5, 50, 2.5)
    if not (
        np.array_equal(lat[i], np.repeat(p, len(phi)))
        and np.array_equal(lon[i], np.tile(phi, len(p)))
    ):
        raise ValueError("Need the full Dong control rings.")
    length = paths["s_m"][use]
    fraction = np.linspace(0, 1, rho.shape[1])
    np.testing.assert_allclose(length / length[:, [-1]], np.broadcast_to(fraction, length.shape))
    mean = rho[i].reshape(len(p), len(phi), -1).mean(axis=1)
    L = 1.5 / np.cos(np.radians(p)) ** 2
    cumulative = np.column_stack((np.zeros(len(ray["ds"])), ray["ds"].cumsum(axis=1)))
    return RegularGridInterpolator((L, fraction), mean)(
        (ray["radius"].max(axis=1, keepdims=True) / RE, cumulative / cumulative[:, [-1]])
    )


def paired_measure(ray, period_results, reference):
    """Compare phasors in K^-1 current and area sheet norms."""
    root = np.linalg.cholesky(ray["K"])

    def norm(x):
        return np.linalg.norm(np.linalg.solve(root, x))

    def paired_norm(pair):
        both = np.empty(len(root), complex)
        both[ray["north"]] = pair
        both[ray["south"]] = pair
        return norm(both)

    out = {}
    for name, run in period_results.items():
        ref = period_results[reference]
        out[name] = dict(
            band=norm(run["current"] - ref["current"]) / norm(ref["current"]),
            pair=paired_norm(run["pair"] - ref["pair"]) / paired_norm(ref["pair"]),
            sheet=np.linalg.norm(run["weighted"] - ref["weighted"])
            / np.linalg.norm(ref["weighted"]),
            joule_ratio=run["joule"] / ref["joule"],
        )
    return out


def measure(system, ray, paths, extended):
    """Compare responses holding the partition, caps and wind fixed."""
    maps = port_maps(system)
    area = system["currents"]["area"]
    r = ray["radius"] / RE
    L = r.max(axis=1, keepdims=True)
    image = mass_density(L, r, extrapolate=bool(L.min() < 1.6))
    densities = {"image": image}
    if extended:
        densities.update(dong=donor(ray, paths), heavy=2 * image, flr=flr_mass_density(L, r))
    models = dict(image=("image", c), limited=("image", 1e6))
    if extended:
        models.update(
            dong=("dong", c),
            dong_limited=("dong", 1e6),
            heavy=("heavy", c),
            flr=("flr", c),
            twice=("image", 2e6),
            four=("image", 4e6),
            ten=("image", 1e7),
        )
    gas = {k: prepare_sound(ray, rho, 5e-10) for k, rho in densities.items()}
    if extended:
        gas["high"] = prepare_sound(ray, image, 2e-9)
    lines = {k: profile(ray, densities[key], speed) for k, (key, speed) in models.items()}
    info = ray["diagnostics"].copy()
    info.update(
        rays=len(L),
        modes=len(ray["north"]),
        L_range=[L.min(), L.max()],
        max_beta=2 * mu_0 * 5e-10 / ray["B"].min() ** 2,
        travel={
            k: np.percentile(line[0].sum(axis=1), [5, 50, 95]).tolist()
            for k, line in lines.items()
        },
    )
    residual, defect = 0, 0
    report = {}
    for T in PERIODS:
        s = (1 + 2j * np.pi) / T
        values = {}
        for k, (key, _) in models.items():
            shear = shear_admittance(ray, lines[k], s)
            P = pressure_admittance(ray, gas[key], s)
            values[k] = response(system, ray, maps, shear, P, s)
            if k == "image":
                values["cold"] = response(system, ray, maps, shear, np.zeros_like(P), s)
                if extended:
                    values["high"] = response(
                        system, ray, maps, shear, pressure_admittance(ray, gas["high"], s), s
                    )
                    values["spring"] = response(
                        system,
                        ray,
                        maps,
                        shear,
                        pressure_admittance(ray, gas[key], s, spring_only=True),
                        s,
                    )
        for x in values.values():
            x["weighted"] = x["sheet"] * np.sqrt(area)
            residual = max(residual, x["residual"])
            defect = max(defect, x["defect"])
        rel = paired_measure(ray, values, "image")
        if extended:
            rel["dong_self"] = paired_measure(
                ray, {k: values[k] for k in ("dong", "dong_limited")}, "dong"
            )["dong_limited"]
        report[T] = dict(
            relative=rel,
            joule_MW=values["image"]["joule"] / 1e6,
            wind_MW=values["image"]["wind"] / 1e6,
            current_norm=np.linalg.norm(
                np.linalg.solve(np.linalg.cholesky(ray["K"]), values["image"]["current"])
            ),
        )
    info.update(defect=defect, residual=residual)
    return dict(checks=info, periods=report)


def study(case):
    """Run the speed sweep for one specified geometry."""
    system = wind_gap(**CASES[case])
    chart = system["crossing_chart"]
    ray = traced_rays(system, 32)
    cols = len(chart["phi"])
    idx = np.arange(0, len(ray["tau"]), max(1, len(ray["tau"]) // 51))
    length = _transit(
        chart["field"], system["upper"]["radius"], chart["phi"][idx % cols], ray["tau"][idx], 1.0
    )
    ray["diagnostics"]["length_error"] = abs(ray["ds"][idx].sum(axis=1) / length - 1).max()
    with np.load(ROOT.parent / "gap-mage-return-2026-12-26/paths.npz") as paths:
        out = measure(system, ray, paths, case in ("reference", "fine", "higher"))
        if case == "reference":
            for count in [16, 64, 128]:
                out[str(count)] = measure(system, traced_rays(system, count), paths, False)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / f"igrf-{case}.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(case, out["checks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    for case in parser.parse_args().cases or CASES:
        study(case)
