"""A wind pulse with and without material inertia below 1.5 RE."""

import argparse
import json

import numpy as np
from scipy.linalg import solve_triangular

from experiments.gap_native.boris_pulse import invert
from experiments.gap_native.lower_coupling import (
    RE,
    load_matrix,
    paths,
    plasma,
    reduced_load,
    sheet_port,
    solve,
    wind_system,
)
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.lower_study import CASES, ROOT
from experiments.gap_native.lower_tensor import reduce_leg


def pulse(
    system,
    ray,
    legs,
    port,
    medium,
    time,
    *,
    vacuum=False,
    cut=1.5 * RE,
    models=None,
    window=384,
    dt=2.0,
    sigma=15.0,
):
    """Invert the causal response to a 60 s sin^6 wind envelope."""
    if models is not None and vacuum is not False:
        raise ValueError("Whole-leg modes require the unmodified plasma profile.")
    freq = sigma / window + 2j * np.pi * np.fft.rfftfreq(round(window / dt), dt)
    y = np.empty((len(freq), len(system["H"])), complex)
    v = np.empty((len(freq), len(port["P"])), complex)
    i = np.empty_like(v)
    for k, s in enumerate(freq):
        if models is None:
            Y, _ = load_matrix(system, ray, legs, medium, s, cut, vacuum_below=vacuum)
        else:
            Y = reduced_load(system, ray, legs, medium, models, s)
        x = solve(system, port, Y, s)
        y[k], v[k], i[k] = x["y"], x["voltage"], x["current"]
    rate = invert(freq, freq[:, None] * y, time)
    y = invert(freq, y, time)
    v = invert(freq, v, time)
    i = invert(freq, i, time)
    wind = np.sin(np.pi * np.clip(time / 60, 0, 1)) ** 6
    state = y @ (system["lift"] @ system["Q"]).T + wind[:, None] * system["offset"][:, 0]
    # Evaluate heat as a quadratic form in the same fixed currents.
    bottom = system["currents"]
    basis = bottom["current"]
    field = np.einsum("ijp,jkp->ikp", system["resistance"], basis)
    heat = sum((j * bottom["area"]) @ e.T for j, e in zip(basis, field, strict=True))
    power = np.sum((state @ heat) * state, axis=1)
    work = wind * (state @ system["wind"][:, 0])
    storage = np.sum(rate * (y @ system["H"]), axis=1)
    flow = np.sum(v * i, axis=1)
    defect = np.max(abs(work - power - storage - flow)) / work.max()
    current = solve_triangular(port["root"], i.T, lower=True).T
    n = system["load"]["band_count"]
    return dict(
        closed=current[:, :n],
        caps=current[:, n:],
        joule=power,
        work=work,
        storage=storage,
        flow=flow,
        error=defect,
        pre=np.max(abs(power[time < 0])) / power.max(),
    )


def run(case, refine=False, orders=(), regions=False):
    """Compare two responses at the first TIE snapshot."""
    system = wind_system(**CASES[case])
    port = sheet_port(system)
    ray, legs = paths(system, 32)
    med = plasma(ray, legs, snapshot=tie_snapshot())
    time = np.arange(-15.0, 181.0, 0.5)
    active = time >= 0
    controls = dict(window=480, dt=1.0, sigma=19.0) if refine else {}
    runs = [pulse(system, ray, legs, port, med, time, vacuum=v, **controls) for v in (False, True)]

    def rms(x):
        return np.linalg.norm(x[active])

    full, limited = runs
    result = dict(
        relative={k: rms(full[k] - limited[k]) / rms(full[k]) for k in ("closed", "caps", "joule")}
    )

    def compare(x):
        return dict(
            relative={k: rms(full[k] - x[k]) / rms(full[k]) for k in ("closed", "caps", "joule")},
            error=x["error"],
            energy_GJ=np.trapezoid(x["joule"], time) / 1e9,
            peak_MW=x["joule"].max() / 1e6,
            peak_s=time[x["joule"].argmax()],
        )

    for order in orders:
        models = [reduce_leg(wave, order) for wave in med[0]]
        result[f"order{order}"] = compare(
            pulse(system, ray, legs, port, med, time, models=models, **controls)
        )
    if regions:
        # Suppress one part of the plasma at a time. Hold the other
        # rays and all pressure and magnetic terms fixed.
        masks = {
            "inside": [(leg["apex"] <= 1.5 * RE) & (not leg["opened"]) for leg in legs],
            "crossing": [(leg["apex"] > 1.5 * RE) & (not leg["opened"]) for leg in legs],
            "open": [leg["opened"] for leg in legs],
        }
        for name, mask in masks.items():
            result[name] = compare(
                pulse(system, ray, legs, port, med, time, vacuum=mask, **controls)
            )
        for km in (200, 500):
            result[f"below{km}"] = compare(
                pulse(
                    system, ray, legs, port, med, time, vacuum=True, cut=RE + 1e3 * km, **controls
                )
            )
    rows = [time]
    for key, r in zip(("full", "omit"), runs, strict=True):
        result[key] = dict(
            error=r["error"],
            pre=r["pre"],
            energy_GJ=np.trapezoid(r["joule"], time) / 1e9,
            peak_MW=r["joule"].max() / 1e6,
            peak_s=time[r["joule"].argmax()],
        )
        rows.extend(
            [
                r["joule"] / 1e6,
                np.linalg.norm(r["closed"], axis=1),
                np.linalg.norm(r["caps"], axis=1),
            ]
        )
    name = "pulse-" + case + ("-refined" if refine else "")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savetxt(
        ROOT / f"{name}.csv",
        np.column_stack(rows),
        delimiter=",",
        fmt="%.11g",
        comments="",
        header="time_s,full_MW,full_closed_sqrtW,full_cap_sqrtW,omit_MW,omit_closed_sqrtW,omit_cap_sqrtW",
    )
    print(name, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES, default="base", nargs="?")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--orders", type=int, nargs="+", default=[])
    parser.add_argument("--regions", action="store_true")
    args = parser.parse_args()
    run(args.case, args.refine, args.orders, args.regions)
