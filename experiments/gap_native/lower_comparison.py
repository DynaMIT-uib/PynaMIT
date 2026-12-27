"""Cross-check the cut traces and the cost of eliminating whole legs."""

import json
from time import perf_counter

import numpy as np

from experiments.gap_native.lower_coupling import (
    RE,
    exchange,
    load_matrix,
    paths,
    plasma,
    reduced_load,
    sheet_port,
    solve,
    wind_system,
)
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.lower_study import PERIODS, ROOT, difference, observables
from experiments.gap_native.lower_tensor import reduce_leg


def study(system):
    """Test a fixed IGRF mesh with two pressure and current closures."""
    ray, legs = paths(system, cells=32)
    port = sheet_port(system)
    medium = plasma(ray, legs, snapshot=tie_snapshot())
    reference = {}
    report = {}
    for T in PERIODS:
        s = (1 + 2j * np.pi) / T
        t = perf_counter()
        direct, _ = load_matrix(system, ray, legs, medium, s)
        step = perf_counter() - t
        solved = solve(system, port, direct, s)
        ref = observables(solved, system, port)
        reference[T] = (direct, ref)
        result = dict(load_ms=1e3 * step, total_ms=1e3 * (perf_counter() - t), cuts={})
        for rc in (1.05, 1.1, 1.25, 1.5, 2.0, 2.5, 2.98):
            Y, spans = load_matrix(system, ray, legs, medium, s, rc * RE)
            x = solve(system, port, Y, s)
            samples = exchange(x, ray, legs, medium, spans)
            result["cuts"][rc] = dict(
                band_pairs=len(samples[0]["ix"]),
                lower_W=sum(z["lower_work"] for z in samples),
                upper_W=sum(z["upper_work"] for z in samples),
                through_W=sum(z["through_W"] for z in samples),
                trace_error=np.max([z["error"] for z in samples], axis=0).tolist(),
                projected_work_error=abs(sum(z["input_work"] for z in samples) - x["flow"])
                / x["wind"],
                state_error=max(difference(observables(x, system, port), ref).values()),
            )
        report[T] = result
    for order in [1, 2, 3, 4, 5]:
        tic = perf_counter()
        models = [reduce_leg(wave, order) for wave in medium[0]]
        setup = perf_counter() - tic
        for T in PERIODS:
            s = (1 + 2j * np.pi) / T
            Y, ref = reference[T]
            tic = perf_counter()
            y = reduced_load(system, ray, legs, medium, models, s)
            step = perf_counter() - tic
            x = solve(system, port, y, s)
            elapsed = perf_counter() - tic
            report[T][order] = dict(
                setup_s=setup,
                total_ms=elapsed * 1e3,
                load_ms=step * 1e3,
                load=np.linalg.norm(y - Y) / np.linalg.norm(Y),
                work_error=x["error"],
                **difference(observables(x, system, port), ref),
            )
        print(order, setup, [float(report[T][order]["sheet"]) for T in PERIODS], flush=True)
    return report


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "comparison.json").write_text(
        json.dumps(study(wind_system()), indent=2, allow_nan=False) + "\n"
    )
