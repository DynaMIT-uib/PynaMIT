"""Re-solve audited steady rows with independent physical work.

Use either a partial lower-work audit or a complete boundary-work
audit. Keep all unknowns free. In partial mode other rows retain their
original quadrature, NOT a claim that their errors vanish. Complete
mode reuses the fixed upper form and re-evaluates all lower work.
Iterative refinement uses the saved matrix only as a preconditioner.
No ribbon value, fitted field, smoothing or regularization enters it.

Neither mode is a dynamic energy validation.
The output saves physical fields without labelling the old matrix as
their operator. Independent path checks can read that exact state.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from lower_work_fields import digest
from scipy.linalg import lu_factor, lu_solve, qr, solve_triangular
from sheet_source_work import lower_source_work
from steady_check import read_steady
from steady_work import assemble_upper_work


def minimum_residual_state(states, work, scale):
    """Minimize physical work over the affine span of saved iterates.

    This is a small QR residual minimization, not regularization of
    the physical operator. Keep every supplied independent direction.
    Columns are iterates; work contains the retained equations,
    including the unchanged drive. Return the state, predicted work
    and affine weights. Independently re-evaluate the physical work
    before accepting the prediction. No observer values enter it.
    """
    changes = work[:, 1:] - work[:, :1]
    weighted = changes / scale[:, None]
    norms = np.linalg.norm(weighted, axis=0)
    if np.any(norms == 0):
        raise ValueError("Residual minimization requires distinct work directions.")
    Q, R = qr(weighted / norms, mode="economic")
    coefficients = solve_triangular(R, -Q.T @ (work[:, 0] / scale)) / norms
    return (
        states[:, 0] + (states[:, 1:] - states[:, :1]) @ coefficients,
        work[:, 0] + changes @ coefficients,
        np.r_[1 - coefficients.sum(), coefficients],
    )


def refined_states(D, f, state, rows, physical_work, initial_work, iterations):
    """Yield re-evaluated states of a mixed-quadrature linear problem.

    On selected rows use W(x)+f; elsewhere use D x+f. A complete
    affine work W already includes its drive and uses f=0. LU of the
    equilibrated D supplies a correction, not the physical residual.
    Every yielded state has its work independently evaluated, including
    the final one. No convergence is inferred from the update alone.
    """
    scale = np.sqrt(np.diag(D))
    factor = lu_factor(D / scale[:, None] / scale)
    x = state.copy()
    for step in range(iterations + 1):
        work = initial_work if step == 0 else physical_work(x)
        residual = D @ x + f
        residual[rows] = work[rows] + f[rows]
        yield x.copy(), work, residual
        if step < iterations:
            x -= lu_solve(factor, residual / scale) / scale


def main():
    """Checkpoint physical re-evaluations, not just matrix updates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-check", type=Path, required=True)
    parser.add_argument(
        "--preconditioner",
        type=Path,
        help="Required for complete work: a matrix in the identical physical coordinates.",
    )
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.iterations < 1:
        parser.error("Use at least one correction and re-evaluation.")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed physical states; choose a fresh output.")
    report = json.loads(args.work_check.read_text())
    complete = bool(report.get("complete_work_action", False))
    if complete != bool(args.preconditioner):
        parser.error("Supply --preconditioner for a complete work audit, not a partial one.")
    arrays = args.work_check.with_suffix(".npz")
    if digest(arrays) != report["sha256" if complete else "arrays_sha256"]:
        parser.error("Changed independent work arrays.")
    path = Path(report["options"]["steady"])
    h, geometry, parent = read_steady(path)
    if parent["sha256"] != report["steady_sha256"]:
        parser.error("The work must describe this exact initial state.")
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    preconditioner = args.preconditioner if complete else path
    if complete:
        old, _, _ = read_steady(preconditioner)
        if set(old) != set(h):
            parser.error("The preconditioner must use the same physical trial.")
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(h[key], old[key], err_msg=key)
        del old
    with np.load(preconditioner) as saved:
        D, f = saved["D"], saved["f"]
    upper_rule = report["options"]["upper_rule"] if complete else None
    rule = report["options"]["lower_rule"] if complete else report["rule"]
    with np.load(arrays) as saved:
        upper_cache = None
        if complete:
            np.testing.assert_array_equal(saved["state"], h["steady"])
            rows = np.arange(len(h["steady"]))
            initial_work, forcing = saved["work"], saved["forcing"]
            f = np.zeros_like(f)  # Independent work already includes the drive.
            if "upper_D" in saved:
                upper_cache = tuple(saved[k] for k in ("upper_indices", "upper_D", "upper_f"))
        else:
            rows = np.r_[np.arange(lower), saved["tested"]]
            initial_work = np.zeros(len(h["steady"]))
            initial_work[:lower] = saved["lower_potential_work"]
            initial_work[first:] = saved["lower_work"]
            forcing = f
            # These tests have no upper load or imposed lower drive.
            np.testing.assert_array_equal(f[rows], 0)
    dependencies = [
        path,
        path.with_suffix(".json"),
        args.work_check,
        arrays,
        Path(parent["geometry"]),
        Path(__file__),
        Path(lower_source_work.__code__.co_filename),
    ]
    if complete:
        dependencies += [
            preconditioner,
            preconditioner.with_suffix(".json"),
            Path(assemble_upper_work.__code__.co_filename),
        ]
    dependencies += [Path(p) for p in report["provenance"]]
    provenance = {str(p): digest(p) for p in dependencies}
    signature = dict(
        initial_sha256=parent["sha256"],
        rule=rule,
        upper_rule=upper_rule,
        iterations=args.iterations,
        provenance=provenance,
    )
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest = directory / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed refinement inputs or implementation.")
    elif any(directory.iterdir()):
        parser.error("Unidentified refinement checkpoint.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = perf_counter()
    if complete:
        upper_path = directory / "upper-work.npz"
        if not upper_path.exists():
            # New audits save this fixed operator. Older evidence has
            # only its action; assemble the identical declared rule.
            upper_indices, upper_D, upper_f = (
                assemble_upper_work(h, geometry, upper_rule)
                if upper_cache is None
                else upper_cache
            )
            pending = upper_path.with_suffix(".pending.npz")
            np.savez_compressed(pending, indices=upper_indices, D=upper_D, f=upper_f)
            pending.replace(upper_path)
        with np.load(upper_path) as saved:
            upper_indices, upper_D, upper_f = saved["indices"], saved["D"], saved["f"]
    count = 0

    def physical_work(x):
        nonlocal count
        count += 1
        checkpoint = directory / f"step-{count}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                np.testing.assert_array_equal(saved["state"], x)
                return saved["work"]
        work, power, potentials, charge = lower_source_work(h, geometry, x[:, None], rule)
        if complete:
            work[upper_indices, 0] += upper_D @ x[upper_indices] + upper_f
        pending = checkpoint.with_suffix(".pending.npz")
        np.savez_compressed(
            pending, state=x, work=work[:, 0], power=power, potentials=potentials, charge=charge
        )
        pending.replace(checkpoint)
        return work[:, 0]

    history, states = [], []
    scale = np.sqrt(np.diag(D))
    forcing_norm = np.linalg.norm(forcing / scale)
    for step, (x, _work, residual) in enumerate(
        refined_states(D, f, h["steady"], rows, physical_work, initial_work, args.iterations)
    ):
        record = dict(
            step=step,
            scaled_residual_relative_to_drive=float(
                np.linalg.norm(residual / scale) / forcing_norm
            ),
            max_scaled_audited_residual=float(
                np.max(abs(residual[rows] / scale[rows])) / forcing_norm
            ),
            elapsed_seconds=perf_counter() - started,
        )
        states.append(x)
        history.append(record)
        print("Re-evaluated work refinement", record, flush=True)
    for name, expected in provenance.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed physical-work input: {name}")
    history_path = directory / "states.npz"
    np.savez_compressed(history_path, states=np.column_stack(states), audited_rows=rows)
    # Do not attach D or f: they are not the new state's full operator.
    pending = args.output.with_suffix(".pending.npz")
    np.savez_compressed(pending, **dict(h, steady=x))
    pending.replace(args.output)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        complete_work_reassembly=False,
        complete_work_action=complete,
        sha256=digest(args.output),
        geometry=parent["geometry"],
        provenance=provenance,
        preconditioner_state=str(preconditioner),
        initial_work_check=str(args.work_check),
        independently_replaced_rows=rows.tolist(),
        physical_work_rule=rule,
        physical_upper_work_rule=upper_rule,
        upper_work_sha256=digest(upper_path) if complete else None,
        history=history,
        states=str(history_path),
        states_sha256=digest(history_path),
        work_checkpoints={
            str(directory / f"step-{i}.npz"): digest(directory / f"step-{i}.npz")
            for i in range(1, args.iterations + 1)
        },
        preparation=signature,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
