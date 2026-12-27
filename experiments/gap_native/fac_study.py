"""Convergence of outward parallel current on fixed footprints."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.gap_native.fac_map import current_integrals, footprint_grid
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot

ROOT = Path(__file__).resolve().parents[2] / "output/gap-fac-2026-12-27"
CASES = {
    "compact": (8, 3, 16, 24, 48, 8),
    "refined": (10, 3, 32, 48, 48, 10),
    "line": (8, 3, 16, 24, 64, 12),
    "mesh": (8, 3, 28, 36, 48, 8),
    "medium": (12, 3, 20, 32, 48, 10),
    "large": (16, 5, 22, 36, 48, 10),
    "latitude": (20, 5, 26, 40, 48, 10),
    "radial": (16, 5, 22, 36, 48, 10),
    "caps": (12, 3, 20, 32, 48, 10),
    "depth": (8, 3, 16, 24, 48, 8),
    "angular": (12, 10, 22, 36, 48, 10),
    "grid": (8, 3, 28, 48, 48, 8),
    "degree": (8, 3, 22, 36, 48, 10),
    "fine": (16, 5, 30, 48, 64, 12),
    "low": (4, 4, 16, 24, 32, 6),
    "polar": (12, 3, 28, 48, 48, 10),
    "wind": (12, 3, 20, 32, 48, 10),
    "wind-fine": (16, 5, 22, 36, 48, 10),
    "recut": (8, 3, 16, 24, 48, 8),
}


def setup(chart, snap, name):
    """Hold physical coefficients fixed across all numerical changes."""
    n, m, rows, cols, cells, order = CASES[name]
    options = dict(
        degree=n,
        max_order=m,
        rows=rows,
        cells=cells,
        order=order,
        travel_time=True,
        cap_modes=3 if name == "caps" else 2,
        radial=8 if name in ("depth", "radial") else 5,
        vacuum_degree=32,
    )
    if not name.startswith("wind"):
        options.update(incoming=cap_signal, speed=0.0)
    if name == "recut":
        options.update(cut=1.5 * RE)
    return assemble(chart, snapshot=snap, **options)


def study(model):
    """Compare three footprint sizes on the same solution."""
    results = {}
    data = {}
    grids = {n: footprint_grid(model, n, j) for n, j in [(13, 12), (37, 24), (73, 24)]}
    for n, g in grids.items():
        data[f"area{n}"] = g["normal_area"]
    for T in (60, 10, 5):
        s = (1 + 2j * np.pi) / T
        t = perf_counter()
        x = solve(model, s)
        elapsed = perf_counter() - t
        v = diagnose(model, x, s)
        values = dict(seconds=elapsed, work=v["error"], joule=v["joule"], div=v["div"])
        for n, g in grids.items():
            radial, polar = current_integrals(g, v["sheet"])
            values[f"balance{n}"] = abs(radial.sum()) / np.abs(radial).sum()
            data[f"radial{n}_{T}"] = radial
            data[f"perp{n}_{T}"] = s * polar
        results[T] = values
        print(T, elapsed, values["work"], np.max(abs(radial)), flush=True)
    return data, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    charts = {}
    snap = tie_snapshot()
    for name in args.cases:
        cols = CASES[name][3]
        if cols not in charts:
            charts[cols] = background(columns=cols)
        start = perf_counter()
        model = setup(charts[cols], snap, name)
        summary = dict(
            settings=CASES[name], setup=perf_counter() - start, unknowns=len(model["H"])
        )
        print(name, summary, flush=True)
        data, summary["periods"] = study(model)
        np.savez_compressed(ROOT / f"map-{name}.npz", **data)
        (ROOT / f"map-{name}.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        del model
