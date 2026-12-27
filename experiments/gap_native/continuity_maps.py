"""Separate angular quadrature from sampling of local footprint maps."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.gap_native.fac_map import current_integrals, footprint_grid
from experiments.gap_native.fac_pulse import experiment
from experiments.gap_native.fac_study import CASES
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot

ROOT = Path(__file__).resolve().parents[2] / "output/gap-continuity-2026-12-27"


def edge_apices(rows=37):
    """Apex radii in metres on internal edges of the footprint map."""
    latitude = np.linspace(-np.pi / 2, np.pi / 2, rows + 1)
    return RI / np.cos(latitude[rows // 2 + 1 : -1]) ** 2


def parameters(case, wind=False):
    """Use the same medium, leg basis and forcing as the FAC study."""
    n, m, rows, _, cells, order = CASES[case]
    return dict(
        degree=n,
        max_order=m,
        rows=rows,
        cells=cells,
        order=order,
        cap_modes=2,
        radial=5,
        travel_time=True,
        incoming=None if wind else cap_signal,
        speed=100.0 if wind else 0.0,
    )


def wind_maps(model):
    """Recover outward FAC with a ray on every latitude edge."""
    grid = footprint_grid(model)
    data = dict(area=grid["normal_area"], latitude=grid["latitude"])
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        state = solve(model, s)
        v = diagnose(model, state, s)
        radial, polar = current_integrals(grid, v["sheet"])
        data[f"radial{period}"] = radial
        data[f"perp{period}"] = s * polar
        data[f"fac{period}"] = (radial - s * polar) / grid["normal_area"]
        data[f"work{period}"] = v["error"]
        data[f"power{period}"] = v["joule"]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--wind", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    snap = tie_snapshot()
    charts = {}
    for name in args.cases:
        cols = CASES[name][3]
        if cols not in charts:
            charts[cols] = background(columns=cols)
        begin = perf_counter()
        model = assemble(
            charts[cols], snapshot=snap, sample_apex=edge_apices(), **parameters(name, args.wind)
        )
        elapsed = perf_counter() - begin
        print(name, "assembly", elapsed, flush=True)
        if args.wind:
            data = wind_maps(model)
            np.savez_compressed(ROOT / f"wind-{name}.npz", **data)
        else:
            info, data, rom = experiment(model)
            info["assembly"] = elapsed
            (ROOT / f"pulse-{name}.json").write_text(
                json.dumps(info, indent=2, allow_nan=False) + "\n"
            )
            np.savez_compressed(ROOT / f"pulse-{name}.npz", **data)
            np.savez_compressed(ROOT / f"response-{name}.npz", **rom)
        print(name, "total", perf_counter() - begin, flush=True)
        del model
