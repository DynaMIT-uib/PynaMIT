"""Incoming-wave transfer, conservative maps and close rim probes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.continuity_return import SEP
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import delays, settings, smooth_wave

ROOT = Path(__file__).resolve().parents[2] / "output/gap-angular-2026-12-27"
TIMES = (60, 10, 5)
# Global n,m, profiles, cap m, rows, cells, line and radial orders.
GRIDS = {
    "base": (6, 3, 0, 0, 24, 64, 12, 5),
    "base8": (8, 4, 0, 0, 24, 64, 12, 5),
    "split": (6, 3, 0, 0, 24, 64, 12, 5),
    "one": (6, 3, 1, 1, 24, 64, 12, 5),
    "two": (6, 3, 2, 2, 24, 64, 12, 5),
    "three": (6, 3, 3, 2, 24, 64, 12, 5),
    "compact": (4, 2, 2, 1, 24, 64, 12, 5),
    "cheap": (4, 2, 1, 1, 18, 48, 10, 4),
    "rows": (6, 3, 2, 2, 48, 64, 12, 5),
    "angular": (8, 4, 2, 2, 24, 64, 12, 5),
    "direct": (6, 3, 2, 2, 24, 64, 16, 6),
    "equal": (6, 3, 1, 1, 24, 64, 16, 6),
    "compare": (6, 3, 0, 0, 24, 64, 16, 6),
    "cheap2": (4, 2, 2, 1, 24, 64, 16, 6),
    "medium": (6, 3, 2, 1, 36, 64, 16, 6),
    "high": (10, 3, 2, 1, 36, 64, 16, 6),
    "latitude": (8, 4, 3, 2, 54, 72, 16, 6),
    "richer": (10, 4, 3, 2, 36, 72, 16, 6),
    "degree12": (12, 4, 3, 2, 36, 72, 16, 6),
    "line": (8, 4, 3, 2, 36, 96, 20, 7),
    "longitude": (8, 4, 3, 2, 36, 72, 16, 6),
    "small": (8, 2, 2, 2, 30, 48, 12, 5),
    "balanced": (8, 3, 2, 2, 30, 56, 12, 5),
    "tail": (8, 3, 3, 2, 30, 56, 12, 5),
    "vacuum": (6, 3, 2, 2, 24, 64, 12, 5),
    "quadrature": (6, 3, 2, 2, 24, 64, 12, 5),
    "budget": (4, 2, 2, 2, 24, 64, 12, 5),
    "pair": (4, 2, 3, 1, 24, 64, 12, 5),
    "lean": (4, 2, 2, 2, 24, 48, 10, 4),
    "cap3": (4, 2, 3, 2, 24, 48, 10, 4),
    "cap4": (4, 2, 4, 2, 30, 48, 10, 4),
    "cap6": (6, 2, 3, 2, 30, 48, 10, 4),
    "refined": (8, 4, 3, 2, 36, 72, 16, 6),
}


def northern_wave(side, q, phi):
    """Drive one end with a different profile and longitude order 2."""
    a = np.pi * q / 2
    u = np.cos(a) ** 2
    t = 1 - u
    U = 1e4 * t**3 * u * np.exp(-u)
    dq = 1e4 * np.pi * np.tan(a) * t**2 * u * np.exp(-u) * (3 * u - t * t)
    return (side > 0) * np.column_stack((dq * np.cos(2 * phi), -2 * U * np.sin(2 * phi)))


def grid_options(name):
    """Use fixed mass and time laws for all angular comparisons."""
    degree, m, count, az, rows, cells, order, radial = GRIDS[name]
    return dict(
        settings("filled"),
        degree=degree,
        max_order=m,
        rows=rows,
        cells=cells,
        order=order,
        radial=radial,
        flux_modes=(count, az) if count else None,
        separatrix=None if name.startswith("base") or name == "quadrature" else SEP,
        vacuum_degree=48 if name == "vacuum" else 32,
    )


def calculate(chart, snapshot, name, *, northern=False):
    """Record identical physical probes across numerical spaces."""
    options = grid_options(name)
    t = perf_counter()
    model = assemble(
        chart,
        **options,
        speed=0,
        incoming=northern_wave if northern else smooth_wave,
        snapshot=snapshot,
        sample_apex=probes(),
    )
    time = delays(model)
    build = perf_counter() - t
    data = []
    for T in TIMES:
        s = (1 + 2j * np.pi) / T
        start = perf_counter()
        state = solve(model, s, return_time=time)
        elapsed = perf_counter() - start
        v = diagnose(model, state, s)
        measured = map_values(model, state, s)
        data.append(
            dict(
                **measured,
                heat=v["joule"],
                power=v["open"],
                div=v["div"],
                work=v["error"],
                elapsed=elapsed,
            )
        )
    result = {k: np.array([row[k] for row in data]) for k in data[0]}
    result.update(grid=GRIDS[name], unknowns=len(model["H"]), build=build)
    if northern:
        name = "north-" + name
    np.savez_compressed(ROOT / f"{name}.npz", **result)
    print(
        name,
        len(model["H"]),
        round(build, 2),
        result["heat"].round(),
        np.sqrt(np.mean(abs(result["rim"][:, :, :, -1]) ** 2, axis=(1, 2, 3))),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=GRIDS)
    parser.add_argument("--north", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    snap = tie_snapshot()
    chart = background("igrf", 24)
    for name in args.cases:
        calculate(
            background("igrf", 48) if name == "longitude" else chart,
            snap,
            name,
            northern=args.north,
        )
