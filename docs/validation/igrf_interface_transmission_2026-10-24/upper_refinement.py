"""Enlarge the upper potential space and re-solve all coordinates.

The upper potential is a regular whole-ball field: it adds no lower
sheet load. Only its upper work and cross terms need new integration.
All old work entries, FACs, separating sheets and lower potentials are
retained. The upper impedance is symmetric; the old lower Hall form
is not symmetrized. No energy matrix or dynamic trajectory is built.

With --preconditioner, continue the supplied physically audited state
using its residual, not the approximate matrix solution. The output
is a coupled seed, its separate preconditioner and complete upper form.
Audit all physical work and converge it before observing new ribbons.

Use --prepare 0 to benchmark one longitude, then omit --prepare to
resume the remaining parts and solve the requested nested spaces.
With --patch-report, independently check both boundaries, currents
and ribbons on those states automatically after solving. Use one
native numerical thread per Python worker.
"""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import upper_potential_parameters, upper_potential_traces
from kompe import SHBasis
from scipy.linalg import cho_factor, qr, solve, solve_triangular
from sources import upper_current_fields
from steady_check import boundary_electric, chart_quadrature, igrf_snapshot, read_steady
from steady_spatial_check import coupled_steady_state


def upper_embedding(coarse, fine):
    """Raw row indices embedding the same SH and interface functions."""
    degree, radial, longitude = upper_potential_parameters(coarse)
    large_degree, large_radial, large_longitude = upper_potential_parameters(fine)
    if degree > large_degree or longitude > large_longitude or radial != large_radial:
        raise ValueError(
            "Upper embedding requires nested SH/Fourier spaces at fixed radial order."
        )
    small = SHBasis(degree, degree, legendre_method="scipy")
    large = SHBasis(large_degree, large_degree, legendre_method="scipy")
    native = np.flatnonzero(np.asarray(large.n) <= degree)
    np.testing.assert_array_equal(np.asarray(large.n)[native], small.n)
    np.testing.assert_array_equal(np.asarray(large.m)[native], small.m)
    regional = (
        large.coefficient_count
        + (
            np.arange(radial + 2)[:, None] * (2 * large_longitude + 1)
            + np.arange(2 * longitude + 1)
        ).ravel()
    )
    return np.r_[native, regional]


def extended_coordinates(gradient, weights, old_coordinates, retained_rows):
    """Keep old columns exactly; condition added directions by QR.

    Orthogonalization changes coordinates, not the physical span.
    No pivot selection, singular-value truncation or regularization
    is used. Check the actual reconstructed orthonormal gradients.
    """
    size = gradient.shape[-1]
    old = np.zeros((size, old_coordinates.shape[1]))
    old[retained_rows] = old_coordinates
    samples = (gradient * np.sqrt(weights)[:, None, None]).reshape(-1, size)
    # Factor physical columns BEFORE applying the old coordinate map.
    # Factoring [samples@old, added raw columns] can magnify roundoff
    # in that first product when new harmonics nearly overlap the old
    # regional shapes. Rotate only inside the orthonormal image, then
    # solve back to raw coordinates. No singular direction is dropped.
    Q, R = qr(samples, mode="economic")
    rotation, _ = qr(R @ old, mode="full")
    count = old.shape[1]
    new = solve_triangular(R, rotation[:, count:])
    error = float(np.linalg.norm(samples @ new - Q @ rotation[:, count:]) / np.sqrt(size - count))
    if error > 1e-7:
        raise ArithmeticError(f"Added upper coordinates are numerically unresolved: {error}")
    return np.column_stack((old, new)), error


def upper_work_extension(field, table, old_field, new_field):
    """Symmetric upper-load work, cross terms and prescribed forcing."""
    old_load, _, _ = boundary_electric(field, table["points"], old_field)
    load, electric, drive = boundary_electric(field, table["points"], new_field)
    weights = table["weights"]
    cross = np.einsum("pci,pcj,p->ij", old_load, electric, weights, optimize=True)
    block = np.einsum("pci,pcj,p->ij", load, electric, weights, optimize=True)
    forcing = np.einsum("pci,pc,p->i", load, drive, weights)
    return cross, block, forcing


def preparation_signature(source):
    """Identify the numerical preparation, independently of solving.

    Explicit checkpoint reuse requires the original executed source.
    Compare its numerical functions, trial construction, coordinate
    preparation and complete work assembly syntactically. Only the
    CLI/provenance handling and post-assembly solve may differ.
    """
    functions = {
        node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
    }
    main = functions["main"].body

    def assignment(name):
        return next(
            i
            for i, node in enumerate(main)
            if isinstance(node, ast.Assign)
            and name
            in {
                n.id
                for target in node.targets
                for n in ast.walk(target)
                if isinstance(n, ast.Name)
            }
        )

    nodes = [
        functions[k] for k in ("upper_embedding", "extended_coordinates", "upper_work_extension")
    ]
    nodes += main[assignment("h") : assignment("paths")]
    nodes += main[assignment("started") : assignment("scale")]
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def main():
    """Checkpoint new work, solve nested spaces and check boundaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--preconditioner",
        type=Path,
        help="Continue a physically audited state; use this matrix only for a coupled correction.",
    )
    parser.add_argument(
        "--spaces", nargs="+", default=["16:12", "24:12", "16:20", "20:16", "24:20"]
    )
    parser.add_argument("--prepare", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patch-report", type=Path)
    parser.add_argument(
        "--preparation-source",
        type=Path,
        help="Original producer source for verified reuse after solve-only changes.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    preconditioner_output = args.output.with_name(args.output.stem + "-preconditioner.npz")
    if args.preconditioner and (
        preconditioner_output.exists() or preconditioner_output.with_suffix(".json").exists()
    ):
        parser.error("Preserve the existing preconditioner; use a fresh output.")
    spaces = [tuple(map(int, item.split(":"))) for item in args.spaces]
    if any(len(s) != 2 or min(s) < 1 for s in spaces) or len(set(spaces)) != len(spaces):
        parser.error("Use distinct positive SH-degree:longitude-degree spaces.")
    h, geometry, parent = read_steady(args.steady)
    continuation = args.preconditioner is not None
    if continuation:
        old, _, _ = read_steady(args.preconditioner)
        if set(old) != set(h):
            parser.error("The preconditioner must use the same physical space.")
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(h[key], old[key], err_msg=key)
        del old
        if not parent.get("complete_work_action", False) or len(spaces) != 2:
            parser.error("Continuation requires an audited state and the old/new upper spaces.")
        if args.patch_report:
            parser.error("Audit and converge the new work before checking its physical paths.")
        parent_work = (
            args.steady.with_suffix(".parts") / f"step-{parent['history'][-1]['step']}.npz"
        )
        parent_upper = args.steady.with_suffix(".parts") / "upper-work.npz"
        if (
            hashlib.sha256(parent_work.read_bytes()).hexdigest()
            != parent["work_checkpoints"][str(parent_work)]
            or hashlib.sha256(parent_upper.read_bytes()).hexdigest() != parent["upper_work_sha256"]
        ):
            parser.error("Changed parent physical work.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    degree, radial, longitude = upper_potential_parameters(trial)
    maximum = tuple(map(max, zip(*spaces, strict=True)))
    if spaces[0] != (degree, longitude) or spaces[-1] != maximum or maximum == spaces[0]:
        parser.error("Start with the saved space and end with the enlarged joint maximum.")
    if any(d < degree or m < longitude for d, m in spaces):
        parser.error("This control enlarges, rather than coarsens, the saved space.")
    fine = dict(
        trial, upper_potential_degree=maximum[0], upper_interface_longitude_degree=maximum[1]
    )
    retained_rows = upper_embedding(trial, fine)
    old_C = trial["upper_potential_coordinates"]
    if old_C.shape != (len(retained_rows), len(retained_rows)):
        parser.error("This refinement requires the complete saved upper potential space.")
    if continuation:
        q, nv, source = parent["physical_upper_work_rule"]
        rule = dict(upper_order=q, longitudes=nv, source_order=source)
    else:
        rule = parent["work_rule"]
    count, source_order = rule["longitudes"], rule["source_order"]
    indices = list(range(count)) if args.prepare is None else args.prepare
    if args.workers < 1 or any(i < 0 or i >= count for i in indices):
        parser.error("Invalid worker count or preparation index.")
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted(Path(upper_potential_traces.__code__.co_filename).parent.glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if continuation:
        paths += [
            args.preconditioner,
            args.preconditioner.with_suffix(".json"),
            parent_work,
            parent_upper,
        ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest = dict(provenance=provenance, spaces=spaces, work_rule=rule)
    manifest = json.loads(json.dumps(manifest))
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            allowed = {str(Path(__file__)), str(Path(coupled_steady_state.__code__.co_filename))}
            changed = {
                p
                for p in previous["provenance"].keys() | provenance.keys()
                if previous["provenance"].get(p) != provenance.get(p)
            }
            if (
                args.preparation_source is None
                or not changed <= allowed
                or {k: v for k, v in previous.items() if k != "provenance"}
                != {k: v for k, v in manifest.items() if k != "provenance"}
            ):
                raise ValueError("Changed preparation inputs; use a fresh checkpoint directory.")
            original = args.preparation_source.read_text()
            digest = hashlib.sha256(args.preparation_source.read_bytes()).hexdigest()
            if digest != previous["provenance"][str(Path(__file__))] or preparation_signature(
                original
            ) != preparation_signature(Path(__file__).read_text()):
                raise ValueError("The original work producer or numerical preparation differs.")
            provenance[str(args.preparation_source)] = digest
            print(
                "Verified unchanged preparation; reusing work with the revised solver.", flush=True
            )
        provenance[str(manifest_path)] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    elif any(directory.iterdir()):
        raise ValueError("Unidentified checkpoints; use a fresh output.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    started = perf_counter()
    coordinate_path = directory / "coordinates.npz"
    if coordinate_path.exists():
        with np.load(coordinate_path) as saved:
            C, coordinate_error = saved["coordinates"], float(saved["error"])
    else:
        # This rule conditions coordinates; it does not assemble work.
        sample = chart_quadrature(
            geometry, "upper", order=24, longitudes=128, coordinate="endpoint_mu"
        )
        _, gradient = upper_potential_traces(fine, geometry, sample)
        C, coordinate_error = extended_coordinates(
            gradient, sample["weights"], old_C, retained_rows
        )
        np.savez_compressed(coordinate_path, coordinates=C, error=coordinate_error)
        del gradient, sample
    fine["upper_potential_coordinates"] = C
    lower, old_count, new_count = int(trial["upper_interface_start"]), old_C.shape[1], C.shape[1]
    added_count = new_count - old_count
    print(
        "Upper coordinates", old_count, "->", new_count, "QR error", coordinate_error, flush=True
    )
    table = chart_quadrature(
        geometry, "upper", order=rule["upper_order"], longitudes=count, coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    field = igrf_snapshot()

    def integrate(index):
        path = directory / f"longitude-{index:03d}.npz"
        if path.exists():
            return
        local = {k: v[membership == index] for k, v in table.items()}
        _, raw_gradient = upper_potential_traces(fine, geometry, local)
        gradient = raw_gradient @ C
        currents = upper_current_fields(
            geometry,
            local,
            h,
            order=source_order,
            cap_longitude_degree=int(h["cap_longitude_degree"]),
        )
        old_field = np.concatenate((gradient[..., :old_count], currents), axis=-1)
        cross, block, forcing = upper_work_extension(
            field, local, old_field, gradient[..., old_count:]
        )
        pending = path.with_suffix(".pending.npz")
        np.savez_compressed(pending, cross=cross, block=block, forcing=forcing)
        pending.replace(path)
        print(
            "Upper added work",
            index + 1,
            "/",
            count,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(indices), args.workers):
            list(pool.map(integrate, indices[start : start + args.workers]))
    if args.prepare is not None:
        return
    # Insert new upper coordinates before currents. Old physical columns
    # and every old D entry retain their definition, including Hall.
    split = lower + old_count
    kept = np.r_[np.arange(split), np.arange(split, len(h["steady"])) + added_count]
    added = np.arange(split, split + added_count)
    size = len(kept) + added_count
    D, f = np.zeros((size, size)), np.zeros(size)
    with np.load(args.preconditioner if continuation else args.steady) as saved:
        D[np.ix_(kept, kept)], f[kept] = saved["D"], saved["f"]
    active = kept[lower : split + h["current_amplitudes"].shape[1]]
    for index in range(count):
        path = directory / f"longitude-{index:03d}.npz"
        with np.load(path) as saved:
            D[np.ix_(active, added)] += saved["cross"]
            D[np.ix_(added, active)] += saved["cross"].T
            D[np.ix_(added, added)] += saved["block"]
            f[added] += saved["forcing"]
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    scale = np.sqrt(np.diag(D))
    balanced = D / scale[:, None] / scale
    cho_factor((balanced + balanced.T) / 2)
    if continuation:
        # Preserve the converged physical residual on all old rows.
        # D is only a preconditioner, not the new model's operator.
        residual = np.zeros(size)
        with np.load(parent_work) as saved:
            np.testing.assert_array_equal(saved["state"], h["steady"])
            residual[kept] = saved["work"]
        residual[added] = D[np.ix_(added, kept)] @ h["steady"] + f[added]
        correction, error = coupled_steady_state(D, residual)
        state = correction.copy()
        state[kept] += h["steady"]
        refined = dict(h, **{"trial_" + k: np.asarray(v) for k, v in fine.items()}, steady=state)
        # Only the upper boundary changed. Carry its exact old block
        # into the extended form; every lower Hall entry is untouched.
        with np.load(parent_upper) as saved:
            indices = np.sort(np.r_[kept[saved["indices"]], added])
            local_old = np.searchsorted(indices, kept[saved["indices"]])
            local_new = np.searchsorted(indices, added)
            upper_D, upper_f = np.zeros((len(indices), len(indices))), np.zeros(len(indices))
            upper_D[np.ix_(local_old, local_old)], upper_f[local_old] = saved["D"], saved["f"]
        upper_D[:, local_new] = D[np.ix_(indices, added)]
        upper_D[np.ix_(local_new, local_old)] = D[np.ix_(added, indices[local_old])]
        upper_f[local_new] = f[added]
        upper_path = directory / "upper-work.npz"
        np.savez_compressed(upper_path, indices=indices, D=upper_D, f=upper_f)
        provenance[str(coordinate_path)] = hashlib.sha256(coordinate_path.read_bytes()).hexdigest()
        for path, expected in provenance.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed continuation input: {path}")
        np.savez_compressed(args.output, **refined)
        report = dict(
            scope="Coupled upper-space seed: complete physical-work re-evaluation is still required.",
            full_model_accepted=False,
            dynamic_solve=False,
            complete_work_action=False,
            geometry=parent["geometry"],
            parent_steady_sha256=parent["sha256"],
            physical_upper_work_rule=parent["physical_upper_work_rule"],
            upper_work_sha256=hashlib.sha256(upper_path.read_bytes()).hexdigest(),
            dimension=size,
            upper_spaces=spaces,
            coordinate_error=coordinate_error,
            algebraic_correction_residual=error,
            provenance=provenance,
            sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            elapsed_seconds=perf_counter() - started,
            executed_source=Path(__file__).read_text(),
        )
        args.output.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        preconditioner = preconditioner_output
        np.savez_compressed(preconditioner, **refined, D=D, f=f)
        preconditioner.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    report,
                    preconditioner_only=True,
                    sha256=hashlib.sha256(preconditioner.read_bytes()).hexdigest(),
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        print("Saved coupled upper seed; physical work audit required", args.output, flush=True)
        return
    states, solves = [], []
    for d, m in spaces:
        if (d, m) == spaces[0]:
            transform = np.eye(new_count)[:, :old_count]
        elif (d, m) == maximum:
            transform = np.eye(new_count)
        else:
            rows = upper_embedding(
                dict(fine, upper_potential_degree=d, upper_interface_longitude_degree=m), fine
            )
            # QR changes coordinates only; retain the entire span.
            transform = qr(solve(C, np.eye(new_count)[:, rows]), mode="economic")[0]
        state, residual = coupled_steady_state(D, f, transform, block_start=lower)
        if (d, m) == spaces[0]:
            np.testing.assert_allclose(state[kept], h["steady"], rtol=2e-8, atol=1e-14)
            np.testing.assert_array_equal(state[added], 0)
        states.append(state)
        solves.append(
            dict(
                case=f"{d}:{m}",
                coordinate_count=size - new_count + transform.shape[1],
                retained_relative_residual=residual,
            )
        )
        print("Coupled upper solve", solves[-1], flush=True)
    refined = dict(
        h, **{"trial_" + k: np.asarray(v) for k, v in fine.items()}, D=D, f=f, steady=states[-1]
    )
    provenance[str(coordinate_path)] = hashlib.sha256(coordinate_path.read_bytes()).hexdigest()
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed during refinement: {path}")
    np.savez_compressed(args.output, **refined)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent["geometry"],
        parent_steady_sha256=parent["sha256"],
        physical_options=parent["physical_options"],
        work_rule=rule,
        dimension=size,
        upper_spaces=spaces,
        coordinate_error=coordinate_error,
        scaled_symmetric_work_cholesky=True,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    batch_path = args.output.with_suffix(".states.npz")
    np.savez_compressed(batch_path, states=np.column_stack(states), cases=args.spaces)
    batch = dict(
        sha256=hashlib.sha256(batch_path.read_bytes()).hexdigest(),
        reference_sha256=report["sha256"],
        source_reference_sha256=parent["sha256"],
        cases=args.spaces,
        solves=solves,
    )
    batch_path.with_suffix(".json").write_text(json.dumps(batch, indent=2, allow_nan=False) + "\n")
    print("Saved upper refinement", args.output, flush=True)
    if args.patch_report is not None:
        del D, f, balanced, refined
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("steady_spatial_check.py")),
                "--steady",
                str(args.output),
                "--state-batch",
                str(batch_path),
                "--patch-report",
                str(args.patch_report),
                "--workers",
                str(args.workers),
                "--output",
                str(args.output.with_suffix(".checks.json")),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
