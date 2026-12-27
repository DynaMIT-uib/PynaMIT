"""Measure flux and FAC at both joins and the remote rim."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.gap_native.continuity_return import (
    RM,
    SEP,
    differences,
    null_time,
    rms,
    sample_radii,
    traces,
    transient,
)
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.lower_density import tie_snapshot

ROOT = Path(__file__).resolve().parents[2] / "output/gap-matched-2026-12-27"
TOP = 4 * RE
FILL = (3 * RE, 4 * RE)
TIMES = np.array([-10.0, 60.0, 120.0, 180.0, 240.0, 300.0])
CASES = ("dipole", "light", "filled", "fine", "contour", "delay", "extent", "open", "partial")


def smooth_wave(side, q, phi, *, rm=RM):
    """Gradient of a cap potential that starts cubically in L-RM."""
    a = 0.5 * np.pi * q
    # Refer the source to a fixed L even when the sphere moves.
    v = np.minimum(1.0, np.sqrt(RM / rm) * np.cos(a))
    u2 = 1 - v**2
    return 1e4 * np.column_stack(
        (
            0.5 * np.pi * np.tan(a) * u2**2 * v * (6 * v**2 - u2) * np.cos(phi),
            -(u2**3) * v * np.sin(phi),
        )
    )


def settings(name):
    """Share a single trial basis on both sides of RM."""
    fine = name == "fine"
    light = name in ("dipole", "light", "delay")
    return dict(
        degree=6 if fine else 4,
        max_order=3 if fine else 2,
        radial=4,
        rows=24 if fine else 12,
        cells=64 if fine else 32,
        order=10 if fine else 6,
        travel_time=True,
        light_background=light,
        plasmapause=None if light else FILL,
        arc_top=None if name in ("delay", "open") else TOP if name != "extent" else 3.5 * RE,
    )


def delays(model):
    """Only the angular part beyond the end of the two retained legs."""
    leg = model["legs"][2]
    return null_time(
        leg["apex"], end_angle=leg["end_angle"] if "arc_top" in model["space"] else None
    )


def frequency(model, time, T):
    """Evaluate both traces for a damped harmonic wind."""
    s = (1 + 2j * np.pi) / T
    t = perf_counter()
    x = solve(model, s, return_time=time)
    elapsed = perf_counter() - t
    v = diagnose(model, x, s)
    out = dict(work=v["error"], div=v["div"], power=v["open"], joule=v["joule"], elapsed=elapsed)
    if model["cut"] is not None:
        out["trace"] = max(np.max(a["error"]) for a in exchange(model, x, s) if a["error"].size)
    for label, b in [("join", RM), ("top", model["space"].get("arc_top", TOP)), ("outer", SEP)]:
        a = differences(traces(model, v["sheet"], s, b))
        out[label] = dict(
            flux=rms(a["flux"]).tolist(),
            tangent=rms(a["tangent"]).tolist(),
            fac=rms(a["fac"][:, 0] - a["fac"][:, 1]).tolist(),
        )
    return out


def study(chart, snap, name):
    """Save the three transfer tests and the direct ramp inversion."""
    opts = settings(name)
    boundaries = [RM, opts["arc_top"] or TOP, SEP]
    probes = np.concatenate([sample_radii(b).ravel() for b in boundaries])
    start = perf_counter()
    model = assemble(chart, snapshot=snap, sample_apex=probes, **opts)
    t = delays(model)
    if name == "partial":
        # Negative control. Deliberately count the full delay again.
        t = null_time(model["legs"][2]["apex"])
    result = dict(assembly=perf_counter() - start, unknowns=len(model["H"]))
    for T in (60, 10, 5):
        result[T] = frequency(model, t, T)
    print(name, result["assembly"], result[60]["join"]["fac"], flush=True)
    start = perf_counter()
    other = dict(window=640, count=161) if name == "contour" else {}
    v = transient(model, t, TIMES, boundary=boundaries, **other)
    result.update(seconds=perf_counter() - start, work=v["work"], min_power=v["min_power"])
    np.savez_compressed(ROOT / f"history-{name}.npz", **v)
    (ROOT / f"study-{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    y = v["fac"][-1, 0]
    print(name, result["seconds"], rms(y[:, 0] - y[:, 1]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    charts = {}
    snap = tie_snapshot()
    for name in args.cases:
        key = ("dipole" if name == "dipole" else "igrf", 24 if name == "fine" else 16)
        if key not in charts:
            charts[key] = background(*key)
        study(charts[key], snap, name)
