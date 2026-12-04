"""Crossed current/potential solves using complete physical work.

All cases retain the parent solution space. Only the added coordinates
differ: currents, boundary potentials, or both. A bordered LU supplies
search directions; it does not define the equations or an energy.
The physical action retains both lower Hall directions and the passive
upper sample factor. Every final state receives a fresh work audit.
Independent boundary paths, magnetic energy and dynamics remain separate
validation requirements, not consequences of a small work residual.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from lower_work_fields import digest
from scipy.linalg import lu_factor, lu_solve, qr, solve_triangular
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from sheet_source_work import lower_source_work


def bordered_solve(parent_solve, response, reverse, schur_lu, parent_rhs, added_rhs):
    """Solve [A B; C D] using A^-1 B and S=D-C A^-1 B.

    C is independent of B.T: Hall work is not symmetric. All inputs
    use equilibrated coordinates, with no small-mode truncation.
    """
    parent = parent_solve(parent_rhs)
    added = lu_solve(schur_lu, added_rhs - reverse @ parent)
    return parent - response @ added, added


def lower_potential_inverse(work, coordinates):
    """Factor the lower work inverse in its declared scalar coordinates.

    Raw scalar amplitudes are C x, so the state work is C.T A C.
    Apply its inverse as C^-1 A^-1 C^-T without forming that dense
    congruence. Positive diagonal equilibration preserves A's Hall
    asymmetry; no mode truncation or change of resistance is made.
    The saved coordinate map is sparse (often a scaled permutation).
    Reuse both factorizations for all subsequent right-hand sides.
    """
    scale = np.sqrt(np.diag(work))
    factor = lu_factor(work / scale[:, None] / scale)
    coordinate_factor = splu(csc_array(coordinates))

    def solve(rhs):
        raw = coordinate_factor.solve(rhs, trans="T")
        divisor = scale.reshape((-1,) + (1,) * (raw.ndim - 1))
        raw = lu_solve(factor, raw / divisor) / divisor
        return coordinate_factor.solve(raw)

    return solve


def correction_minimum(seed, residual, directions, actions, rows, scale):
    """Minimize homogeneous actions, without subtracting totals."""
    Z, AZ = np.column_stack(directions), np.column_stack(actions)
    weighted = AZ[rows] / scale[rows, None]
    norms = np.linalg.norm(weighted, axis=0)
    if np.any(norms == 0):
        raise ValueError("A supplied correction has exactly zero retained work.")
    Q, R = qr(weighted / norms, mode="economic")
    coefficients = solve_triangular(R, -Q.T @ (residual[rows] / scale[rows])) / norms
    return seed + Z @ coefficients, residual + AZ @ coefficients, coefficients


def prepare_border(kept, added, parent_solve, parent_scale, forward, reverse):
    """Equilibrate added work, preserving Hall asymmetry."""
    diagonal = forward[added, np.arange(len(added))]
    if np.any(diagonal <= 0):
        raise ArithmeticError("An added coordinate has nonpositive preconditioner power.")
    scale = np.empty(len(kept) + len(added))
    scale[kept], scale[added] = parent_scale, np.sqrt(diagonal)
    B = forward[kept] / scale[kept, None] / scale[added]
    C = reverse[kept].T / scale[added, None] / scale[kept]
    response = parent_solve(B)
    schur = forward[added] / scale[added, None] / scale[added] - C @ response
    return scale, response, C, schur


def write_bordered_preconditioner(path, state_sha256, parent, border, coordinates):
    """Record an exact block solve without rebuilding a dense factor."""
    if path.exists():
        raise ValueError("Preserve existing preconditioner evidence.")
    inputs = (parent, border, border.with_suffix(".json"), coordinates)
    path.write_text(
        json.dumps(
            dict(
                representation="bordered",
                preconditioner_only=True,
                state_sha256=state_sha256,
                parent_preconditioner=str(parent),
                border=str(border),
                coordinates=str(coordinates),
                provenance={str(p): digest(p) for p in inputs},
            ),
            indent=2,
        )
        + "\n"
    )


def read_preconditioner(path):
    """Load a saved LU or its exact nested Schur-complement extension.

    Return the normalized solve, coordinate scales, drive norm and
    verified artifacts. Neither factorization defines physical work.
    """
    report = json.loads(path.read_text())
    provenance = {str(path): digest(path)}
    if report.get("representation", "lu") == "lu":
        for suffix, key in ((".npy", "factor_sha256"), (".npz", "scale_sha256")):
            p = path.with_suffix(suffix)
            if digest(p) != report[key]:
                raise ValueError("Changed parent preconditioner.")
            provenance[str(p)] = report[key]
        with np.load(path.with_suffix(".npz")) as saved:
            scale, pivot, norm = saved["scale"], saved["pivot"], float(saved["drive_norm"])
        factor = np.load(path.with_suffix(".npy"), mmap_mode="r")

        def solve(rhs):
            return lu_solve((factor, pivot), rhs)

        return solve, scale, norm, provenance
    if report["representation"] != "bordered":
        raise ValueError("Unsupported preconditioner representation.")
    for name, expected in report["provenance"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed bordered preconditioner: {name}")
    provenance.update(report["provenance"])
    parent, _, norm, dependencies = read_preconditioner(Path(report["parent_preconditioner"]))
    provenance.update(dependencies)
    border = Path(report["border"])
    if digest(border) != json.loads(border.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed saved Schur complement.")
    with np.load(border) as saved:
        scale, response, reverse = (saved[k] for k in ("scale", "response", "reverse"))
        schur = lu_factor(saved["schur"])
    with np.load(report["coordinates"]) as saved:
        kept = saved["retained"]
        added = np.sort(np.concatenate([saved[k] for k in saved.files if k.startswith("added_")]))
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(scale)))

    def solve(rhs):
        old, new = bordered_solve(parent, response, reverse, schur, rhs[kept], rhs[added])
        result = np.empty_like(rhs)
        result[kept], result[added] = old, new
        return result

    return solve, scale, norm, provenance


def main():
    """Prepare a shared border and solve the requested nested case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--lower-work", type=Path, required=True)
    parser.add_argument("--upper-work", type=Path, required=True)
    parser.add_argument("--parent-preconditioner", type=Path, required=True)
    parser.add_argument("--border", type=Path, required=True)
    parser.add_argument("--case", choices=("current", "potential", "joint"), required=True)
    parser.add_argument("--seed-solve", type=Path)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=1e-13)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".parts").exists():
        parser.error("Preserve existing solve evidence; choose a new output.")
    started = perf_counter()
    prepared = json.loads(args.preparation.read_text())
    arrays = args.preparation.with_suffix(".npz")
    if digest(arrays) != prepared["arrays_sha256"]:
        raise ValueError("Changed prepared coordinates.")
    with np.load(arrays) as z:
        kept = z["retained"]
        groups = {
            name: z["added_" + name] for name in ("current", "lower_potential", "upper_potential")
        }
        h = {k: z[k] for k in z.files if k != "retained" and not k.startswith("added_")}
    added = np.sort(np.concatenate(list(groups.values())))
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(h["steady"])))
    lower_manifest = json.loads((args.lower_work / "inputs.json").read_text())
    upper_manifest = json.loads((args.upper_work / "inputs.json").read_text())
    for manifest in (lower_manifest, upper_manifest):
        if manifest["provenance"][str(arrays)] != prepared["arrays_sha256"]:
            raise ValueError("Work and solve must use the same prepared coordinates.")
        for path, expected in manifest["provenance"].items():
            if digest(Path(path)) != expected:
                raise ValueError(f"Changed boundary preparation input: {path}")
    geometry_path = Path(prepared["geometry"])
    if digest(geometry_path) != prepared["provenance"][str(geometry_path)]:
        raise ValueError("Changed solve geometry.")
    geometry = load_tube_geometry(geometry_path)
    parent_state = Path(prepared["steady"])
    if digest(parent_state) != prepared["steady_sha256"]:
        raise ValueError("Changed parent state.")
    parent_path = parent_state.with_suffix(".json")
    parent = json.loads(parent_path.read_text())
    parent_factor = json.loads(args.parent_preconditioner.read_text())
    if parent_factor["state_sha256"] != prepared["steady_sha256"]:
        raise ValueError("The preconditioner must describe the prepared parent state.")
    parent_solve, parent_scale, norm, preconditioner_sources = read_preconditioner(
        args.parent_preconditioner
    )
    paths = [
        args.preparation,
        arrays,
        geometry_path,
        parent_state,
        parent_path,
        *(Path(p) for p in preconditioner_sources),
        args.lower_work / "inputs.json",
        args.upper_work / "inputs.json",
        args.upper_work / "upper-indices.npz",
        Path(__file__),
    ]
    # Fingerprint current physical dependencies, not obsolete producers
    # of already verified, immutable numerical artifacts.
    paths += [Path(p) for p in lower_manifest["provenance"] if p.endswith(".py")]
    paths += [Path(p) for p in upper_manifest["provenance"] if p.endswith(".py")]
    with np.load(args.upper_work / "upper-indices.npz") as z:
        upper_indices = z["indices"]
    samples = []
    for index in range(upper_manifest["upper_rule"][1]):
        path = args.upper_work / f"upper-{index:03d}.npy"
        if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError(f"Changed upper factor {path}.")
        samples.append(np.load(path, mmap_mode="r"))
        paths.append(path)
    lower_columns = np.r_[groups["current"], groups["lower_potential"]]
    batch = lower_manifest["batch_size"]
    for index in range((len(lower_columns) + batch - 1) // batch):
        path = args.lower_work / f"lower-{index:03d}.npz"
        if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError(f"Changed lower border {path}.")
        paths.append(path)
    provenance = {str(p): digest(p) for p in paths}
    signature = dict(provenance=provenance, preconditioner_only=True)
    if args.border.exists():
        if json.loads(args.border.with_suffix(".json").read_text())["inputs"] != signature:
            raise ValueError("Changed shared border inputs.")
        with np.load(args.border) as z:
            scale, response, reverse, schur = (
                z[k] for k in ("scale", "response", "reverse", "schur")
            )
    else:
        forward = np.zeros((len(h["steady"]), len(added)))
        reverse = np.zeros_like(forward)
        for index in range((len(lower_columns) + batch - 1) // batch):
            with np.load(args.lower_work / f"lower-{index:03d}.npz") as z:
                np.testing.assert_array_equal(
                    z["indices"], lower_columns[index * batch : (index + 1) * batch]
                )
                columns = np.searchsorted(added, z["indices"])
                forward[:, columns], reverse[:, columns] = z["forward"], z["reverse"]
        active = np.intersect1d(upper_indices, added)
        where_upper, where_added = (
            np.searchsorted(upper_indices, active),
            np.searchsorted(added, active),
        )
        for block in samples:
            F = block[:, :-1]
            value = F.T @ F[:, where_upper]
            forward[np.ix_(upper_indices, where_added)] += value
            reverse[np.ix_(upper_indices, where_added)] += value
        np.testing.assert_allclose(
            forward[added], reverse[added].T, rtol=1e-8, atol=1e-12 * np.max(abs(forward[added]))
        )
        scale, response, reverse, schur = prepare_border(
            kept, added, parent_solve, parent_scale, forward, reverse
        )
        del forward
        np.savez_compressed(
            args.border, scale=scale, response=response, reverse=reverse, schur=schur
        )
        args.border.with_suffix(".json").write_text(
            json.dumps(dict(inputs=signature, sha256=digest(args.border)), indent=2) + "\n"
        )
    border_report = json.loads(args.border.with_suffix(".json").read_text())
    if digest(args.border) != border_report["sha256"]:
        raise ValueError("Changed shared border arrays.")
    selected = (
        groups["current"]
        if args.case == "current"
        else np.r_[groups["lower_potential"], groups["upper_potential"]]
        if args.case == "potential"
        else added
    )
    positions = np.searchsorted(added, selected)
    rows = np.r_[kept, selected]
    response = response[:, positions]
    reverse = reverse[positions]
    schur_lu = lu_factor(schur[np.ix_(positions, positions)])
    del schur
    parts = args.output.with_suffix(".parts")
    parts.mkdir()
    rule = parent["physical_work_rule"]
    checkpoints = {}
    seed_path = None
    if args.seed_solve is not None:
        seed_report = json.loads(args.seed_solve.read_text())
        if (
            seed_report["provenance"][str(args.preparation)] != digest(args.preparation)
            or seed_report["physical_work_rule"] != rule
            or seed_report["upper_factor_directory"] != str(args.upper_work)
        ):
            raise ValueError("Reuse seed work only for the identical physical trial and rules.")
        seed_path = Path(seed_report["seed_work_checkpoint"])
        if digest(seed_path) != seed_report["work_checkpoints"][str(seed_path)]:
            raise ValueError("Changed shared seed work.")
        provenance[str(args.seed_solve)] = digest(args.seed_solve)
        provenance[str(seed_path)] = digest(seed_path)
    np.savez_compressed(
        parts / "normalization.npz", scale=scale, retained_rows=rows, drive_norm=norm
    )
    (parts / "inputs.json").write_text(
        json.dumps(
            dict(
                provenance=provenance,
                case=args.case,
                physical_work_rule=rule,
                tolerance=args.tolerance,
                iterations=args.iterations,
            ),
            indent=2,
        )
        + "\n"
    )

    def physical(x, name, *, driven=True):
        if name == "seed" and seed_path is not None:
            with np.load(seed_path) as saved:
                np.testing.assert_array_equal(saved["state"], x)
                if not saved["driven"]:
                    raise ValueError("The shared seed must include the physical drive.")
                work = saved["work"]
            checkpoints[str(seed_path)] = digest(seed_path)
            print("Reusing identical physical seed work", flush=True)
            return work
        work, power, potentials, charge = lower_source_work(h, geometry, x[:, None], rule)
        upper_power = drive_power = 0.0
        for block in samples:
            F, d = block[:, :-1], block[:, -1]
            value = F @ x[upper_indices]
            work[upper_indices, 0] += F.T @ (value + d if driven else value)
            upper_power += value @ value
            if driven:
                drive_power += value @ d
        path = parts / (name + ".npz")
        np.savez_compressed(
            path,
            state=x,
            work=work[:, 0],
            power=power,
            potentials=potentials,
            charge=charge,
            upper_power=upper_power,
            drive_power=drive_power,
            driven=driven,
        )
        checkpoints[str(path)] = digest(path)
        print(
            "Physical work",
            args.case,
            name,
            np.linalg.norm(work[rows, 0] / scale[rows]) / norm,
            perf_counter() - started,
            flush=True,
        )
        return work[:, 0]

    x0 = h["steady"]
    r0 = physical(x0, "seed")
    x, work = x0, r0
    directions, actions, history = [], [], []
    for step in range(args.iterations + 1):
        coefficients = np.empty(0)
        if step:
            x, work, coefficients = correction_minimum(x0, r0, directions, actions, rows, scale)
        residual = float(np.linalg.norm(work[rows] / scale[rows]) / norm)
        history.append(
            dict(
                step=step,
                predicted_relative_residual=residual,
                correction_coefficients=coefficients.tolist(),
            )
        )
        (parts / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if residual < args.tolerance or step == args.iterations:
            actual = physical(x, "final-audit")
            history[-1].update(
                physical_relative_residual=float(
                    np.linalg.norm(actual[rows] / scale[rows]) / norm
                ),
                prediction_error_relative=float(
                    np.linalg.norm((actual - work)[rows] / scale[rows]) / norm
                ),
                full_extended_relative_residual=float(np.linalg.norm(actual / scale) / norm),
            )
            break
        old_step, new_step = bordered_solve(
            parent_solve,
            response,
            reverse,
            schur_lu,
            -work[kept] / scale[kept],
            -work[selected] / scale[selected],
        )
        direction = np.zeros_like(x)
        direction[kept], direction[selected] = old_step / scale[kept], new_step / scale[selected]
        directions.append(direction)
        actions.append(physical(direction, f"direction-{step + 1}", driven=False))
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed active solve input: {path}")
    np.savez_compressed(args.output.with_suffix(".npz"), **dict(h, steady=x))
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        case=args.case,
        work_converged=history[-1]["physical_relative_residual"] < args.tolerance,
        complete_work_action=True,
        tolerance=args.tolerance,
        geometry=str(geometry_path),
        physical_work_rule=rule,
        physical_upper_work_rule=upper_manifest["upper_rule"],
        upper_work_representation="sample-factor",
        upper_factor_directory=str(args.upper_work),
        residual_drive_norm=norm,
        residual_normalization=parent["residual_normalization"],
        history=history,
        final_work_checkpoint=str(parts / "final-audit.npz"),
        seed_work_checkpoint=str(seed_path if seed_path is not None else parts / "seed.npz"),
        work_checkpoints=checkpoints,
        sha256=digest(args.output.with_suffix(".npz")),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.case == "joint":
        write_bordered_preconditioner(
            args.output.with_name(args.output.stem + "-preconditioner.json"),
            result["sha256"],
            args.parent_preconditioner,
            args.border,
            arrays,
        )
    print("Completed", args.case, history[-1], flush=True)


if __name__ == "__main__":
    main()
