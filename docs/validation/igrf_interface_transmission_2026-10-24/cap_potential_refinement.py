"""Prepare nested cap meridional potentials for a coupled re-solve.

Insert spline knots, retaining every old physical field exactly.
Currents, interface traces and the upper boundary law are unchanged;
their amplitudes remain free in the subsequent coupled solve. Knots
change spatial approximation, not a physical smoothing length.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_work_fields import digest
from potential_refinement import refine_regional_trial
from steady_check import read_steady, tube_jacobian


def refined_trial(h, knots):
    """Retain old amplitudes and append independent cap potentials."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    fine = refine_regional_trial(trial, knots, region="cap")
    lower = int(trial["upper_interface_start"])
    count = int(fine["upper_interface_start"]) - lower
    retained = np.r_[:lower, lower + count : len(h["steady"]) + count]
    added = np.arange(lower, lower + count)
    state = np.zeros(len(h["steady"]) + count)
    state[retained] = h["steady"]
    return dict(h, **{"trial_" + k: v for k, v in fine.items()}, steady=state), retained, added


def main():
    """Prepare coordinates and check the retained physical field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--knots", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve preparations; choose a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *(Path(f.__code__.co_filename) for f in (refine_regional_trial, lower_potential_traces)),
    ]
    provenance = {str(p): digest(p) for p in paths}
    started = perf_counter()
    fine, retained, added = refined_trial(h, args.knots)
    trials = [
        {k.removeprefix("trial_"): v for k, v in a.items() if k.startswith("trial_")}
        for a in (h, fine)
    ]
    coefficients = [
        lower_potential_coefficients(
            t, t["projection"], a["steady"][: int(t["upper_interface_start"]), None]
        )
        for a, t in zip((h, fine), trials, strict=True)
    ]
    errors = []
    a = np.linspace(0.001, 1.56, 31)
    labels = np.column_stack((a, (np.arange(len(a)) * 1.317) % (2 * np.pi), np.ones_like(a)))
    for region, name in enumerate(("closed", "cap")):
        x, J = tube_jacobian(geometry[name], labels)
        for leg in (0, 1):
            table = dict(
                points=x[:, leg],
                labels=labels,
                surface_jacobian=J[:, :2, leg],
                region=np.full(len(a), region),
                leg=np.full(len(a), leg),
            )
            values = [
                lower_potential_traces(t, geometry, table, t["projection"], coefficients=c)
                for t, c in zip(trials, coefficients, strict=True)
            ]
            for old, new in zip(*values, strict=True):
                error = np.linalg.norm(new - old) / np.linalg.norm(old)
                if error > 2e-12:
                    raise ArithmeticError("Meridional insertion changed a retained field.")
                errors.append(float(error))
    for name, expected in provenance.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed preparation input: {name}")
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(
        arrays,
        **fine,
        retained=retained,
        added_lower_potential=added,
        added_current=np.array([], dtype=int),
        added_upper_potential=np.array([], dtype=int),
    )
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        preparation_only=True,
        steady=str(args.steady),
        steady_sha256=parent["sha256"],
        geometry=parent["geometry"],
        knots=args.knots,
        old_count=len(h["steady"]),
        new_count=len(fine["steady"]),
        counts=dict(current=0, lower_potential=len(added), upper_potential=0),
        retained_field_relative_errors=errors,
        provenance=provenance,
        arrays_sha256=digest(arrays),
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        report["counts"],
        "preservation",
        max(errors),
        "seconds",
        report["elapsed_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
