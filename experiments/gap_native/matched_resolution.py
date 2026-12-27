"""Check local FAC amplitudes as well as continuity across RM."""

import argparse
import json
from time import perf_counter

import numpy as np

from experiments.gap_native.continuity_return import RM, differences, rms, sample_radii, traces
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import ROOT, delays, settings, smooth_wave
from experiments.gap_native.matched_work import relative


def response(chart, snap, grid, wave):
    """Sample the closest two secants on a common longitude grid."""
    driver = dict(incoming=smooth_wave, speed=0) if wave else {}
    start = perf_counter()
    model = assemble(chart, snapshot=snap, sample_apex=sample_radii(RM).ravel(), **grid, **driver)
    time = delays(model)
    d = {}
    for T in (60, 10, 5):
        s = (1 + 2j * np.pi) / T
        v = diagnose(model, solve(model, s, return_time=time), s)
        j = differences(traces(model, v["sheet"], s, RM))["fac"]
        d[T] = dict(
            fac=j[:, :, -1],
            difference=rms(j[:, 0] - j[:, 1]).tolist(),
            heat=v["joule"],
            work=v["error"],
            open=v["open"],
        )
    return dict(values=d, seconds=perf_counter() - start)


def study(chart, snap, wave):
    """Vary the line grid and the global and line trial orders."""
    fine = settings("fine")
    grids = {
        "compact": settings("filled"),
        "line": dict(settings("filled"), cells=64, order=10),
        "fine": fine,
        "line_order": dict(fine, order=16),
        "radial": dict(fine, radial=6),
        "combined": dict(fine, order=16, radial=6),
        "reference": dict(fine, order=16, radial=6, cells=96),
        "rows": dict(fine, order=16, radial=6, cells=96, rows=36),
        "angular": dict(fine, order=16, radial=6, cells=96, degree=8, max_order=4),
        "higher": dict(fine, order=20, radial=7, cells=112),
    }
    runs = {}
    for key, grid in grids.items():
        runs[key] = response(chart, snap, grid, wave)
        print(wave, key, runs[key]["seconds"], flush=True)
    for run in runs.values():
        for T, row in run["values"].items():
            ref = runs["reference"]["values"][T]
            j = row["fac"]
            row["relative_fac"] = relative(j, ref["fac"])
            row["rms"] = float(np.sqrt(np.mean(abs(j) ** 2)))
            row["relative_heat"] = abs(row["heat"] / ref["heat"] - 1)
    for run in runs.values():
        for row in run["values"].values():
            del row["fac"]
    return runs


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    snapshot = tie_snapshot()
    traced = background("igrf", 24)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("signals", nargs="*", default=["wind", "wave"])
    for signal in parser.parse_args().signals:
        if signal not in ("wind", "wave"):
            parser.error("Use wind or wave.")
        result = study(traced, snapshot, signal == "wave")
        (ROOT / f"resolution-{signal}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
