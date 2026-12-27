"""Changing the Pedersen load at a fixed reference pair, IGRF 2020."""

import json
from pathlib import Path

import numpy as np

from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.angular_study import TIMES, grid_options
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_induction import (
    assemble,
    diagnose,
    solve,
    terminal_fields,
    with_reference,
)
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.weak_fold import match_fold
from experiments.gap_native.weak_study import COARSE

ROOT = Path(__file__).resolve().parents[2] / "output/gap-fast-2026-12-27"


def reference_experiment(chart, snapshot):
    """Compare total response and changes relative to the replay."""
    opts = dict(
        grid_options("cap6"),
        sheet_panels=COARSE,
        speed=0,
        snapshot=snapshot,
        sample_apex=probes(),
        fast_modes=(7, 4),
    )
    data = {T: {} for T in TIMES}
    pairs = {}
    baseline = {}
    cap = np.abs((np.arange(37) - 18) * 180 / 37) > 56
    for pedersen in (5, 7):
        driven = assemble(chart, **opts, pedersen=pedersen, incoming=smooth_wave)
        delay = delays(driven)
        direct = {}
        for T in TIMES:
            s = (1 + 2j * np.pi) / T
            x = solve(driven, s, return_time=delay)
            if pedersen == 5:
                pairs[T] = terminal_fields(driven, x)
            a = map_values(driven, x, s, sample_rim=False)
            if pedersen == 5:
                baseline[T] = a["fac"][cap]
            direct[T] = (x["z"], a["fac"][cap])
        del driven
        base = assemble(chart, **opts, pedersen=pedersen)
        for T in TIMES:
            s = (1 + 2j * np.pi) / T
            ref = with_reference(base, *pairs[T])
            results = []
            for factor in (1, 2):
                x = solve(ref, s, return_time=delay * factor)
                v = diagnose(ref, x, s)
                a = map_values(ref, x, s, sample_rim=False)
                z, target = direct[T]
                w = np.sqrt(a["area"][cap])
                change = a["fac"][cap] - target
                perturbed = target - baseline[T]
                diff = np.linalg.norm(w * change)
                norm = np.linalg.norm(w * target)
                delta = np.linalg.norm(w * perturbed)
                results.append(
                    dict(
                        delay=factor,
                        state=np.linalg.norm(x["z"] - z) / np.linalg.norm(z),
                        map=diff / norm,
                        perturbation=delta / np.linalg.norm(w * baseline[T]),
                        change_fraction=diff / delta if pedersen != 5 else None,
                        work=v["error"],
                        incremental_loss=v["open"],
                        joule=v["joule"],
                    )
                )
            data[T][pedersen] = results
            print(
                pedersen,
                T,
                results[0]["map"],
                results[1]["map"],
                results[1]["change_fraction"],
                flush=True,
            )
        del ref, base
    return data


if __name__ == "__main__":
    result = reference_experiment(match_fold(background("igrf", 24)), tie_snapshot())
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "reference.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
