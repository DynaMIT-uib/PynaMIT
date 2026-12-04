"""Enlarge the upper potential space and re-solve all coordinates.

The upper potential is a regular whole-ball field: it adds no lower
sheet load. Only its upper work and cross terms need new integration.
All old work entries, FACs, separating sheets and lower potentials are
retained. The upper impedance is symmetric; the old lower Hall form
is not symmetrized. No energy matrix or dynamic trajectory is built.

Use --prepare 0 to benchmark one longitude, then omit --prepare to
resume the remaining parts and solve the requested nested spaces.
With --patch-report, independently check both boundaries, currents
and ribbons on those states automatically after solving. Use one
native numerical thread per Python worker.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.linalg import cho_factor, qr, solve, solve_triangular
from sources import upper_current_fields
from steady_check import boundary_electric, chart_quadrature, igrf_snapshot, read_steady
from steady_geometry import upper_potential_parameters, upper_potential_traces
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
    added_rows = np.setdiff1d(np.arange(size), retained_rows)
    added = np.eye(size)[:, added_rows]
    samples = (gradient * np.sqrt(weights)[:, None, None]).reshape(-1, size)
    Q, R = qr(np.column_stack((samples @ old, samples[:, added_rows])), mode="economic")
    count = old.shape[1]
    overlap = solve_triangular(R[:count, :count], R[:count, count:])
    new = (added - old @ overlap) @ solve_triangular(R[count:, count:], np.eye(len(added_rows)))
    error = float(np.linalg.norm(samples @ new - Q[:, count:]) / np.sqrt(len(added_rows)))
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


def main():
    """Checkpoint new work, solve nested spaces and check boundaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--spaces", nargs="+", default=["16:12", "24:12", "16:20", "20:16", "24:20"]
    )
    parser.add_argument("--prepare", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patch-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    spaces = [tuple(map(int, item.split(":"))) for item in args.spaces]
    if any(len(s) != 2 or min(s) < 1 for s in spaces) or len(set(spaces)) != len(spaces):
        parser.error("Use distinct positive SH-degree:longitude-degree spaces.")
    h, geometry, parent = read_steady(args.steady)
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
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest = dict(provenance=provenance, spaces=spaces, work_rule=rule)
    manifest = json.loads(json.dumps(manifest))
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Changed experiment inputs; use a fresh checkpoint directory.")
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
    with np.load(args.steady) as saved:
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
