"""Check a full-size work inverse before rebuilding magnetic energy.

Reuse a saved direction's magnetic product only as a right-hand side.
Rebuild both complete physical boundary laws, compare their action
with the saved work product, and solve to the original tolerance.
No time trajectory or magnetic product is imported into a new run.
This is a solver control, not Faraday or full-model validation.
"""

# ruff: noqa: E402

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

AUDIT = (
    Path(__file__).resolve().parents[2] / "docs/validation/igrf_interface_transmission_2026-10-24"
)
sys.path.insert(0, str(AUDIT))

# isort: split
from coupled_work import assemble_work, prepare_boundary, solve_boundary_work
from current_basis import CurrentBasis
from current_preconditioning import current_schur_inverse
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import igrf_snapshot


def main():
    """Preserve inputs and save the independently checked solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or args.output.with_suffix(".npz").exists() or parts.exists():
        parser.error("Preserve previous evidence; choose a fresh output.")
    metadata = json.loads(args.direction.with_suffix(".json").read_text())
    if hashlib.sha256(args.direction.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Changed saved response direction.")
    old_inputs_path = args.direction.parent / "inputs.json"
    old_inputs = json.loads(old_inputs_path.read_text())
    solve_path = Path(old_inputs["solve"]).with_suffix(".json")
    report = json.loads(solve_path.read_text())
    state_path, geometry_path = solve_path.with_suffix(".npz"), Path(report["geometry"])
    if hashlib.sha256(state_path.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Changed steady state.")
    expected_changes = {
        str((AUDIT / name).resolve())
        for name in (
            "current_preconditioning.py",
            "coupled_work.py",
            "coupled_dynamics.py",
            "coupled_current_solve.py",
        )
    }
    changed = [
        p
        for p, digest in old_inputs["provenance"].items()
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest
    ]
    if {str(Path(p).resolve()) for p in changed} - expected_changes:
        raise ValueError("Changed inputs outside the declared solver repair: " + str(changed))
    paths = [Path(p) for p in old_inputs["provenance"]]
    paths += [Path(__file__), args.direction, args.direction.with_suffix(".json"), old_inputs_path]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    parts.mkdir()
    (parts / "inputs.json").write_text(
        json.dumps(
            dict(
                direction=str(args.direction),
                old_inputs=str(old_inputs_path),
                changed_sources=changed,
                provenance=provenance,
                work_solver=old_inputs["controls"]["work_solver"],
            ),
            indent=2,
        )
        + "\n"
    )
    options = report["options"]
    with np.load(options["steady"]) as preparation:
        lower_geometry = {
            key: preparation[key].copy()
            for key in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if key in preparation
        }
    started = perf_counter()
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    basis = CurrentBasis(geometry, **report["current_basis"])
    boundaries, scalars, tensors, drives = [], [], [], []
    for upper, name in enumerate(("lower", "upper")):
        b, s, R, drive = prepare_boundary(
            lower_geometry,
            geometry,
            basis.coordinates(primitive=True),
            field,
            upper=bool(upper),
            source_rule=options[name + "_source"],
            scalar_rule=options[name + "_scalar"],
        )
        boundaries.append(b)
        scalars.append(s)
        tensors.append(R)
        drives.append(drive)
        print("Prepared boundary", name, perf_counter() - started, flush=True)
    current_inverse, current_scale, conditions = current_schur_inverse(basis, boundaries, tensors)
    for b in boundaries:
        b.transform(basis.embedding)
    W, forcing, inverse, scale = assemble_work(
        boundaries, scalars, tensors, drives, current_inverse, current_scale
    )
    with np.load(args.direction) as direction:
        V, rhs, previous_work = (direction[key].copy() for key in ("V", "HV", "WV"))
    work_difference = np.linalg.norm((W @ V - previous_work) / scale) / np.linalg.norm(
        previous_work / scale
    )
    if work_difference > 1e-10:
        raise ArithmeticError("The rebuilt physical work differs from the saved product.")
    baseline = dict(
        state_count=len(scale),
        current_count=basis.count,
        relative_physical_work_change=float(work_difference),
        maximum_whitened_schur_condition=max(conditions),
        preparation_seconds=perf_counter() - started,
    )
    (parts / "prepared.json").write_text(json.dumps(baseline, indent=2) + "\n")
    print("Verified unchanged full work", baseline, flush=True)
    before, iterations = perf_counter(), 0

    def progress(error):
        nonlocal iterations
        iterations += 1
        if iterations == 1 or iterations % 10 == 0:
            status = dict(
                status="running",
                iterations=iterations,
                iterative_relative_residual=error,
                seconds=perf_counter() - before,
            )
            (parts / "progress.json").write_text(json.dumps(status, indent=2) + "\n")
            print("Full work inverse", status, flush=True)

    value, solved = solve_boundary_work(
        W, inverse, scale, rhs, **old_inputs["controls"]["work_solver"], callback=progress
    )
    solved["seconds"] = perf_counter() - before
    residual = W @ value - rhs
    solved["independent_scaled_residual"] = float(
        np.linalg.norm(residual / scale) / np.linalg.norm(rhs / scale)
    )
    passed = (
        not solved["info"]
        and solved["independent_scaled_residual"] <= old_inputs["controls"]["work_solver"]["rtol"]
    )
    (parts / "progress.json").write_text(
        json.dumps(dict(solved, status="finished" if passed else "failed"), indent=2) + "\n"
    )
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays, solution=value, rhs=rhs, residual=residual, scale=scale)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                baseline=baseline,
                solve=solved,
                provenance=provenance,
                array_sha256=hashlib.sha256(arrays.read_bytes()).hexdigest(),
                full_model_accepted=False,
                reused_as_evolution=False,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "Completed inverse control",
        {k: v for k, v in solved.items() if k != "iterative_residuals"},
        flush=True,
    )
    if not passed:
        raise ArithmeticError(
            "The full-size inverse did not meet the unchanged physical residual target."
        )


if __name__ == "__main__":
    main()
