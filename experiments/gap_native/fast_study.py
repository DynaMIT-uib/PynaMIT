"""Test sensitivity to resolving the outgoing fast polarization."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.angular_study import TIMES, grid_options, northern_wave
from experiments.gap_native.continuity_return import RM, differences, traces
from experiments.gap_native.fast_exterior import fast_channels
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.weak_fold import match_fold
from experiments.gap_native.weak_study import COARSE, FINE

ROOT = Path(__file__).resolve().parents[2] / "output/gap-fast-2026-12-27"


def study(chart, snapshot, options, *, north=False):
    """Vary the terminal space independently of the plasma grid."""
    model = assemble(
        chart,
        **options,
        speed=0,
        snapshot=snapshot,
        incoming=northern_wave if north else smooth_wave,
        sample_apex=probes(),
    )
    time = delays(model)
    data = {}
    lat = np.abs((np.arange(37) - 18) * 180 / 37)
    for count, order, factor in [
        (0, 0, 1),
        (2, 1, 1),
        (3, 2, 1),
        (5, 3, 1),
        (7, 4, 1),
        (9, 4, 1),
        (7, 4, 2),
    ]:
        key = f"{count}-{order}-{factor}"
        if count:
            model["fast"] = fast_channels(model["legs"][2:], (count, order))
        heat, fac, elapsed, error, div, flux, load = [], [], [], [], [], [], []
        for T in TIMES:
            s = (1 + 2j * np.pi) / T
            start = perf_counter()
            x = solve(model, s, return_time=time * factor)
            elapsed.append(perf_counter() - start)
            v = diagnose(model, x, s)
            heat.append(v["joule"])
            error.append(v["error"])
            div.append(v["div"])
            load.append(v["open"])
            a = map_values(model, x, s, sample_rim=False)
            fac.append(a["fac"])
            rim = differences(traces(model, v["sheet"], s, RM))
            flux.append(np.sqrt(np.mean(abs(rim["flux"]) ** 2, axis=(0, 2))))
        fac = np.stack(fac)
        heat = np.array(heat)
        if not data:
            baseline = heat
            original = previous = fac
        if factor == 1 and (count, order) == (7, 4):
            nominal = fac
        if factor != 1:
            # Isolate the delay change at fixed fast resolution.
            previous = nominal
        result = dict(
            joule=heat,
            ratio=heat / baseline,
            seconds=elapsed,
            work=error,
            div=div,
            load=load,
            flux=np.stack(flux),
        )
        for name, mask in (("cap", lat > 56), ("closed", lat < 50), ("all", lat < 90)):
            w = a["area"][mask]

            def norm(y, w=w, mask=mask):
                return np.sqrt(np.sum(w * abs(y[:, mask]) ** 2, axis=(1, 2)) / np.sum(w))

            result[name] = dict(
                rms=norm(fac),
                change=norm(fac - original) / norm(original),
                step=norm(fac - previous) / norm(previous),
            )
        print(
            key,
            np.round(result["cap"]["change"], 4),
            np.round(result["cap"]["step"], 4),
            np.round(result["ratio"], 5),
            np.round(elapsed, 2),
            max(error),
            flush=True,
        )
        data[key] = result
        previous = fac
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("compact", "fine", "north", "dipole", "high"))
    case = parser.parse_args().case
    options = (
        dict(grid_options("cap6"), sheet_panels=COARSE)
        if case in ("compact", "dipole", "north")
        else dict(
            grid_options("degree12" if case == "high" else "refined"),
            rows=48,
            vacuum_degree=48,
            sheet_panels=FINE,
        )
    )
    chart = background("dipole" if case == "dipole" else "igrf", 24)
    if case != "dipole":
        chart = match_fold(chart)
    data = study(
        chart, None if case == "dipole" else tie_snapshot(), options, north=case == "north"
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / f"{case}.json").write_text(
        json.dumps(data, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )
