"""Change only the spatial trial in a boundary-loaded dynamic solve.

Restrict both axes of the unchanged magnetic and work forms, solve
each coupled equilibrium, and evolve from it with the original drive.
Embed the resulting states AND ODE rates in the original coordinates
for identical physical observers. Do not truncate a saved trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_current_refinement import closed_degree_indices
from dynamic_history import evolve
from energy_conditioning import (
    change_current_coordinates,
    current_source_factor,
    trajectory_energy_balance,
)
from magnetic_fields import read_arrays
from potential_space_check import coarser_trial
from scipy.linalg import solve_triangular
from scripts.tools.check_igrf_loaded import drive_amplitude
from steady_check import read_steady
from steady_spatial_check import coupled_steady_state, embedding_errors


def restrict_form(matrix, keep, lower):
    """Apply the exact lower spline embedding and current selection."""
    if lower is None:
        return matrix[np.ix_(keep, keep)]
    old = lower.shape[0]
    rem = keep[keep >= old]
    return np.block(
        [
            [lower.T @ matrix[:old, :old] @ lower, lower.T @ matrix[:old, rem]],
            [matrix[rem, :old] @ lower, matrix[np.ix_(rem, rem)]],
        ]
    )


def main():
    """Restrict one spatial axis at a time and evolve each trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output prefix.")
    provenance = {}
    fine, hr = read_arrays(args.history, provenance)
    ref, energy = (Path(hr["options"][k]) for k in ("reference", "energy"))
    h, g, parent = read_steady(ref)
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Different physical trial.")
    with energy.open("rb") as stream:
        provenance[str(energy)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if provenance[str(energy)] != hr["provenance"][str(energy)]:
        parser.error("Different magnetic assembly.")
    provenance[str(ref)] = parent["sha256"]
    with np.load(ref) as a:
        D, f = a["D"], a["f"]
    with np.load(energy) as a:
        H = a["H"]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    first = int(trial["upper_interface_start"]) + trial["upper_potential_coordinates"].shape[-1]
    count = h["current_amplitudes"].shape[1]
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    if int(trial["lower_interface_intervals"]) != 16 or len(closed_degree_indices(h, 7)) != len(f):
        parser.error("This comparison is specified for the 16-interval, degree-7 trial.")
    times = fine["times"]
    cases = [(8, 7), (16, 3), (16, 5), (16, 6), (16, 7)]
    states, rates, reports = [], [], []
    for intervals, degree in cases[:-1]:
        keep = closed_degree_indices(h, degree)
        lower = None
        errors = None
        if intervals != 16:
            coarse, lower = coarser_trial(trial, intervals)
            errors = embedding_errors(trial, coarse, lower, g)
        force = (
            f[keep]
            if lower is None
            else np.r_[lower.T @ f[: lower.shape[0]], f[keep[keep >= lower.shape[0]]]]
        )
        d = restrict_form(D, keep, lower)
        mass = restrict_form(H, keep, lower)
        initial, eq = coupled_steady_state(d, force)
        current_ids = keep[(keep >= first) & (keep < first + count)] - first
        offset = first if lower is None else first - lower.shape[0] + lower.shape[1]
        factor = current_source_factor(h["current_amplitudes"][:, current_ids], P, M)
        block = slice(offset, offset + len(factor))
        force[block] = solve_triangular(factor.T, force[block], lower=True)
        initial[block] = factor @ initial[block]
        mass = change_current_coordinates(mass, factor, offset)
        d = change_current_coordinates(d, factor, offset)
        x, dx, gate = evolve(mass, d, force, initial, times)
        budget = trajectory_energy_balance(mass, d, force, x, dx, drive_amplitude(times))
        for values, dest in ((x, states), (dx, rates)):
            values[:, block] = solve_triangular(factor, values[:, block].T).T
            embedded = np.zeros((len(times), len(f)))
            embedded[:, keep] = (
                values
                if lower is None
                else np.column_stack(
                    (values[:, : lower.shape[1]] @ lower.T, values[:, lower.shape[1] :])
                )
            )
            dest.append(embedded)
        reports.append(
            dict(
                case=[intervals, degree],
                coordinates=len(force),
                equilibrium_residual=eq,
                embedding_errors=errors,
                energy_gate=gate,
                assembled_energy_balance={k: v.tolist() for k, v in budget.items()},
            )
        )
        print("Resolved nested trial", intervals, degree, len(force), eq, flush=True)
    states.append(fine["state"])
    rates.append(fine["rate"])
    for path in (
        Path(__file__),
        Path(evolve.__code__.co_filename),
        Path(closed_degree_indices.__code__.co_filename),
        Path(coarser_trial.__code__.co_filename),
        Path(current_source_factor.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(args.output, cases=cases, state=states, rate=rates, times=times)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                history_sha256=hr["sha256"],
                reference_sha256=parent["sha256"],
                options=hr["options"],
                cases=cases,
                solves=reports,
                provenance=provenance,
                full_model_accepted=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
