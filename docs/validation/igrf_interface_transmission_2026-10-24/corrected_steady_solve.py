"""Solve complete steady boundary work in the recorded magnetic space.

The saved factorization is only a preconditioner. Reconstruct lower
currents, apply the physical Hall/Pedersen law, and pair every work
test using one inverse space. The upper load uses its source inverse
and exact discrete adjoint. Neither observed ribbons nor fitted residual
corrections enter these equations. Checkpoint each physical action;
re-evaluate the final total state before independent path validation.

For a joined upper potential, solve its weighted Poisson block before
each current/lower-potential correction (static condensation). This is
block elimination of the SAME steady equations, not a new constraint
on magnetic evolution. Save all upper coefficients and independently
check their work rows. No old upper coordinate conversion is reused.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from balanced_steady_solve import correction_minimum, lower_potential_inverse, read_preconditioner
from check_blas_concurrency import verify_worker_environment
from joined_steady_prepare import equilibrate_upper, refined_lower_guess
from lower_work_fields import digest
from scipy.sparse import csc_array
from sheet_source_work import lower_source_work
from steady_check import read_steady
from upper_source_work import upper_boundary_work


def main():
    """Correct both boundary operators with all state variables free."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--preparation",
        type=Path,
        help="Original same-space preparation; joined trials carry their own definition.",
    )
    parser.add_argument("--preconditioner", type=Path, required=True)
    parser.add_argument(
        "--lower-preconditioner",
        type=Path,
        help="Verified nested lower control; its inverse accelerates, but does not define, work.",
    )
    parser.add_argument("--upper-rule", type=int, nargs=4, default=[192, 72, 160, 12])
    parser.add_argument("--upper-inverse-degree", type=int, default=7)
    parser.add_argument("--lower-rule", type=int, nargs=4, default=[192, 64, 192, 16])
    parser.add_argument("--lower-inverse-degree", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1e-13)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed solutions; choose a new output.")
    for rule, degree in (
        (args.lower_rule, args.lower_inverse_degree),
        (args.upper_rule, args.upper_inverse_degree),
    ):
        k, m, nv, q = rule
        if min(k, q, degree) < 1 or m < 0 or nv <= 2 * m:
            parser.error("Use positive inverse orders and resolved Fourier quadrature.")
    if args.iterations < 0 or args.tolerance <= 0:
        parser.error("Use nonnegative iterations and positive tolerance.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    condensed = "trial_upper_spline_intervals" in h
    preparation_paths = []
    lower_solve, lower_work = None, None
    parent_trial = h
    if args.lower_preconditioner is not None:
        if not condensed:
            parser.error("Nested lower preconditioning requires a joined upper trial.")
        control = json.loads(args.lower_preconditioner.read_text())
        validation_path = Path(control["options"]["validation"])
        if digest(validation_path) != control["provenance"][str(validation_path)]:
            raise ValueError("Changed lower-control validation record.")
        baseline = Path(json.loads(validation_path.read_text())["options"]["steady"])
        parent_trial, _, baseline_report = read_steady(baseline)
        refined, checked_paths = refined_lower_guess(
            parent_trial, baseline_report, args.lower_preconditioner
        )
        if digest(Path(parent["geometry"])) != digest(Path(baseline_report["geometry"])):
            raise ValueError("The lower preconditioner requires the verified refined geometry.")
        for key in h:
            if key.startswith("trial_lower_") or key in (
                "trial_projection",
                "trial_upper_interface_start",
            ):
                np.testing.assert_array_equal(h[key], refined[key], err_msg=key)
        del refined
        work_path = args.lower_preconditioner.with_suffix(".parts") / "work.npy"
        if digest(work_path) != control["checkpoints"][str(work_path)]:
            raise ValueError("Changed lower-potential preconditioner.")
        lower_work = np.load(work_path, mmap_mode="r")
        lower_solve = lower_potential_inverse(lower_work, h["trial_lower_interface_coordinates"])
        print("Refined lower preconditioner prepared", perf_counter() - started, flush=True)
        preparation_paths += [
            *checked_paths,
            validation_path,
            baseline,
            baseline.with_suffix(".json"),
            work_path,
        ]
    if not condensed:
        if args.preparation is None:
            parser.error("The historical mixed trial needs its same-space preparation.")
        prepared = json.loads(args.preparation.read_text())
        arrays = args.preparation.with_suffix(".npz")
        if digest(arrays) != prepared["arrays_sha256"]:
            raise ValueError("Changed prepared physical coordinates.")
        with np.load(arrays) as saved:
            for key in h:
                if key != "steady":
                    np.testing.assert_array_equal(h[key], saved[key], err_msg=key)
            np.testing.assert_equal(h["steady"].shape, saved["steady"].shape)
        preparation_paths = [args.preparation, arrays]
    prec = json.loads(args.preconditioner.read_text())
    if not condensed and prec["state_sha256"] != parent["sha256"]:
        raise ValueError("Use the preconditioner of the exact starting state.")
    solve, old_scale, norm, preconditioner_paths = read_preconditioner(args.preconditioner)
    rows = np.arange(len(h["steady"]))
    scale, upper_norm = old_scale, None
    if condensed:
        if not (parent.get("upper_initialized") or parent.get("upper_static_condensation")):
            raise ValueError("Initialize the joined upper boundary before the coupled solve.")
        # Only retain the old inverse on matching current/lower axes.
        # Rebalanced current functions differ with geometry: this is
        # an approximate preconditioner, never a physical work map.
        old_path = Path(prec["coordinates"])
        if digest(old_path) != prec["provenance"][str(old_path)]:
            raise ValueError("Changed preconditioner coordinate definition.")
        with np.load(old_path) as old:
            lower = int(h["trial_upper_interface_start"])
            old_lower = int(parent_trial["trial_upper_interface_start"])
            old_first = old_lower + old["trial_upper_potential_coordinates"].shape[-1]
            first = lower + h["trial_upper_potential_coordinates"].shape[-1]
            for key in parent_trial:
                if key.startswith("trial_lower_") or key in (
                    "trial_upper_interface_start",
                    "trial_projection",
                    "current_degree",
                    "current_longitude_degree",
                    "cap_degree",
                    "cap_longitude_degree",
                    "closed_log_amplitudes",
                    "closed_log_longitude_degree",
                    "closed_log_steady_lifting",
                ):
                    np.testing.assert_array_equal(parent_trial[key], old[key], err_msg=key)
            for key in ("coordinates", "cap_coordinates", "current_amplitudes"):
                np.testing.assert_equal(h[key].shape, old[key].shape, err_msg=key)
            np.testing.assert_equal(len(old_scale), len(old["steady"]))
        old_rows = np.r_[np.arange(old_lower), np.arange(old_first, len(old_scale))]
        retained = np.r_[np.arange(old_lower), np.arange(first, len(h["steady"]))]
        rows = np.r_[np.arange(lower), np.arange(first, len(h["steady"]))]
        np.testing.assert_equal(retained.size, old_rows.size)
        scale = np.ones(len(h["steady"]))
        scale[retained] = old_scale[old_rows]
        if lower_solve is not None:
            # Sparse embedding, not a dense C.T A C. New raw scalar
            # rows are interleaved by knot insertion, not appended.
            added = csc_array(h["trial_lower_interface_coordinates"][:, old_lower:])
            diagonal = np.asarray(added.multiply(lower_work @ added).sum(axis=0)).ravel()
            if np.any(diagonal <= 0):
                raise ArithmeticError("An added lower coordinate has nonpositive load power.")
            scale[old_lower:lower] = np.sqrt(diagonal)
            del lower_work
        upper_drive = upper_boundary_work(
            h,
            geometry,
            np.zeros((len(scale), 1)),
            args.upper_rule,
            degree=args.upper_inverse_degree,
            driven=True,
        )[0]
        upper_norm = float(np.linalg.norm(upper_drive[lower:first]))
        if upper_norm == 0:
            raise ValueError("This driven benchmark requires a nonzero upper work normalization.")
        preparation_paths.append(old_path)
    else:
        np.testing.assert_equal(scale.shape, h["steady"].shape)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        *preparation_paths,
        args.preconditioner,
        Path(parent["geometry"]),
        Path(__file__),
        *(Path(p) for p in preconditioner_paths),
    ]
    # These define the physical action, not the historical producer
    # of a factorization used only for numerical acceleration.
    paths += [
        Path(__file__).with_name(name + ".py")
        for name in (
            "balanced_steady_solve",
            "sheet_source_work",
            "circuit_sheet_work",
            "closed_hodge_check",
            "volume_sources",
            "steady_check",
            "upper_source_work",
            "upper_current_poisson",
            "upper_current_integrity",
            "joined_steady_prepare",
            "upper_chart_closure",
        )
    ]
    paths += [
        Path(name)
        for name in (
            "experiments/igrf/boundary_geometry.py",
            "experiments/igrf/surface_scalar.py",
            "scripts/tools/check_igrf_boundary_field.py",
            "scripts/tools/check_igrf_tube_field.py",
            "scripts/tools/check_igrf_source_solve.py",
        )
    ]
    provenance = {str(path): digest(path) for path in paths}
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    signature = dict(
        provenance=provenance,
        physical_work_rule=args.lower_rule,
        lower_inverse_degree=args.lower_inverse_degree,
        upper_rule=args.upper_rule,
        upper_inverse_degree=args.upper_inverse_degree,
        tolerance=args.tolerance,
        iterations=args.iterations,
        upper_static_condensation=condensed,
        lower_preconditioner=str(args.lower_preconditioner),
    )
    inputs = parts / "inputs.json"
    if inputs.exists():
        if json.loads(inputs.read_text()) != signature:
            raise ValueError("Resume only unchanged physical inputs and numerical controls.")
    else:
        inputs.write_text(json.dumps(signature, indent=2) + "\n")
    checkpoints = {}

    def relative_work(work):
        """Check both retained and independent upper equations."""
        value = float(np.linalg.norm(work[rows] / scale[rows]) / norm)
        if condensed:
            value = max(value, float(np.linalg.norm(work[lower:first]) / upper_norm))
        return value

    def physical(state, name, *, driven):
        path = parts / (name + ".npz")
        checksum = path.with_suffix(".json")
        if path.exists():
            if digest(path) != json.loads(checksum.read_text())["sha256"]:
                raise ValueError("Changed physical-work checkpoint.")
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["state"], state)
                if bool(saved["driven"]) != driven:
                    raise ValueError("A homogeneous action cannot replace driven work.")
                work = saved["work"]
        else:
            work, power, potentials, charge = lower_source_work(
                h, geometry, state[:, None], args.lower_rule, degree=args.lower_inverse_degree
            )
            print("Lower work complete", name, perf_counter() - started, flush=True)
            upper, upper_power, drive_power, upper_potentials, upper_charge = upper_boundary_work(
                h,
                geometry,
                state[:, None],
                args.upper_rule,
                degree=args.upper_inverse_degree,
                driven=driven,
            )
            work += upper
            work = work[:, 0]
            np.savez_compressed(
                path,
                state=state,
                work=work,
                power=power,
                potentials=potentials,
                charge=charge,
                upper_power=upper_power[0],
                drive_power=drive_power[0],
                upper_potentials=upper_potentials,
                upper_charge=upper_charge,
                driven=driven,
            )
            checksum.write_text(json.dumps(dict(sha256=digest(path))) + "\n")
        checkpoints[str(path)] = digest(path)
        print("Physical work", name, relative_work(work), perf_counter() - started, flush=True)
        return work

    seed = h["steady"]
    initial = physical(seed, "seed", driven=True)
    state, work = seed, initial
    directions, actions, history = [], [], []
    for step in range(args.iterations + 1):
        coefficients = np.empty(0)
        if step:
            state, work, coefficients = correction_minimum(
                seed, initial, directions, actions, rows, scale
            )
        residual = relative_work(work)
        history.append(
            dict(
                step=step,
                predicted_relative_residual=residual,
                correction_coefficients=coefficients.tolist(),
            )
        )
        (parts / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if residual < args.tolerance or step == args.iterations:
            actual = physical(state, "final-audit", driven=True)
            history[-1].update(
                physical_relative_residual=relative_work(actual),
                prediction_error_relative=relative_work(actual - work),
            )
            break
        if condensed:
            rhs = np.zeros_like(old_scale)
            rhs[old_rows] = -work[retained] / scale[retained]
            direction = np.zeros_like(seed)
            direction[retained] = solve(rhs)[old_rows] / scale[retained]
            if lower_solve is not None:
                # Additive subspace inverse: all lower fields and all
                # old coupled directions remain free. Only the fresh
                # complete work action determines their combination.
                direction[:lower] += lower_solve(-work[:lower])
            direction = equilibrate_upper(
                h,
                geometry,
                direction[:, None],
                args.upper_rule,
                inverse_degree=args.upper_inverse_degree,
                driven=False,
            )[0][:, 0]
        else:
            direction = solve(-work / scale) / scale
        directions.append(direction)
        actions.append(physical(direction, f"direction-{step + 1}", driven=False))
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed active numerical input: {path}")
    np.savez_compressed(args.output.with_suffix(".npz"), **dict(h, steady=state))
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        work_converged=history[-1]["physical_relative_residual"] < args.tolerance,
        complete_work_action=True,
        geometry=parent["geometry"],
        physical_work_rule=args.lower_rule,
        lower_inverse_degree=args.lower_inverse_degree,
        physical_upper_work_rule=args.upper_rule,
        upper_inverse_degree=args.upper_inverse_degree,
        upper_work_representation="source-inverse",
        residual_drive_norm=norm,
        residual_normalization=(
            "Maximum of retained work in historical preconditioner units and upper work relative to its direct drive."
            if condensed
            else parent["residual_normalization"]
        ),
        upper_static_condensation=condensed,
        upper_drive_work_norm=upper_norm,
        tolerance=args.tolerance,
        history=history,
        preconditioner_only=str(args.preconditioner),
        lower_preconditioner_only=str(args.lower_preconditioner),
        final_work_checkpoint=str(parts / "final-audit.npz"),
        seed_work_checkpoint=str(parts / "seed.npz"),
        work_checkpoints=checkpoints,
        sha256=digest(args.output.with_suffix(".npz")),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed corrected steady solve", history[-1], flush=True)


if __name__ == "__main__":
    main()
