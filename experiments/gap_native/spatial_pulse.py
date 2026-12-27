"""Check the 60 s pulse using the same mass, load and incoming wave."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble
from experiments.gap_native.global_pulse import experiment
from experiments.gap_native.lower_density import tie_snapshot

ROOT = Path(__file__).resolve().parents[2] / "output/gap-spatial-2026-12-27"
FINE = dict(rows=16, cells=32, order=6, radial=5)
CASES = {
    "first": dict(degree=4, cap_modes=1),
    "second": dict(degree=4, cap_modes=2),
    "third": dict(degree=4, cap_modes=3),
    "six": dict(degree=6, cap_modes=2),
    "eight": dict(degree=8, cap_modes=2),
    "ten": dict(degree=10, cap_modes=2),
    "twelve": dict(degree=12, cap_modes=2),
    "trace": dict(degree=4, cap_modes=2, vacuum_degree=52),
    "mesh": dict(degree=4, cap_modes=2, rows=24, cells=48, order=10, radial=7),
    "wind": dict(degree=4, cap_modes=2),
}
for key in ("second", "six", "mesh"):
    CASES[f"omit-{key}"] = dict(CASES[key], omit_below=1.5 * RE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    snap = tie_snapshot()
    charts = {}
    for name in args.cases:
        cols = 32 if name in ("mesh", "omit-mesh", "twelve") else 24
        if cols not in charts:
            charts[cols] = background(columns=cols)
        drive = {} if name == "wind" else dict(incoming=cap_signal, speed=0.0)
        options = FINE | CASES[name]
        start = perf_counter()
        model = assemble(charts[cols], snapshot=snap, **options, **drive)
        setup = perf_counter() - start
        stats, values = experiment(model, direct=name == "first")
        stats.update(settings=options, columns=cols, unknowns=len(model["H"]), assembly_s=setup)
        print(name, stats, flush=True)
        (ROOT / f"pulse-{name}.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False) + "\n"
        )
        np.savetxt(
            ROOT / f"pulse-{name}.csv",
            values,
            delimiter=",",
            fmt="%.12g",
            header="time_s,drive_W,joule_W,terminal_W,storage_rate_W",
            comments="",
        )
        del model
