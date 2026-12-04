"""Re-solve nested FAC spaces from one common boundary assembly.

Select whole balanced current coordinates, never individual parts of
their mean subtraction. Keep every potential, closed current and sheet.
All cases use the parent's identical source and work quadrature. This
holds assembly settings fixed; separate source-accuracy and integration
controls are needed before interpreting approximation convergence.
Each re-solve is checked at the same off-grid physical boundary probes.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor
from steady_check import read_steady


def nested_cap_space(h, degree, longitude_degree):
    """Select whole balanced columns inside the requested band.

    Exact zero rows describe the constructed basis, not a numerical
    threshold or a truncation of small coefficients. This also retains
    low-radial-degree modes added beyond the original longitude band.
    """
    p, m = int(h["cap_degree"]), int(h["cap_longitude_degree"])
    if not (3 < degree <= p and 0 <= longitude_degree <= m):
        raise ValueError("Choose cap degrees inside the saved assembly.")
    cap_rows = np.arange((p + 1) * (2 * m + 1)).reshape(p + 1, 2 * m + 1)
    rows = cap_rows[: degree + 1, : 2 * longitude_degree + 1].ravel()
    outside = np.ones(cap_rows.size, dtype=bool)
    outside[rows] = False
    columns = np.flatnonzero(np.all(h["cap_coordinates"][outside] == 0, axis=0))
    cap_count = h["cap_coordinates"].shape[1]
    first_cap = h["current_amplitudes"].shape[1] - 2 * cap_count
    current_indices = np.r_[
        np.arange(first_cap), first_cap + columns, first_cap + cap_count + columns
    ]
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    end = first + h["current_amplitudes"].shape[1]
    logs = h["closed_log_amplitudes"].shape[1] if "closed_log_amplitudes" in h else 0
    state_indices = np.r_[np.arange(first), first + current_indices, np.arange(end, end + logs)]
    if len(h["steady"]) != end + logs:
        raise ValueError("Expected potentials, regular currents, then logarithmic currents.")
    reduced = dict(h)
    if str(h.get("lower_source_representation", "")) != "direct-green":
        for key in ("values", "slopes", "endpoints", "footprint_derivatives"):
            name = "lower_current_" + key
            reduced[name] = h[name][..., current_indices]
    cap = h["cap_coordinates"][np.ix_(rows, columns)]
    # Retain the common raw layout (including its zero rows). Actual
    # approximation degrees are recorded separately for each region.
    reduced.update(
        cap_coordinates=cap,
        cap_degree=np.array(degree),
        cap_longitude_degree=np.array(longitude_degree),
        current_amplitudes=h["current_amplitudes"][:, current_indices],
        steady=h["steady"][state_indices],
    )
    if "cap_balance" in h:
        reduced["cap_balance"] = h["cap_balance"][rows]
    return reduced, state_indices


def main():
    """Save complete steady subspace solves and fixed-probe checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--assembled-work",
        type=Path,
        help="Use a completed direct assembly, even if its largest-space solve failed.",
    )
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--source-order", type=int, default=40)
    parser.add_argument(
        "--solve-only",
        action="store_true",
        help="Save re-solves; run independent probes separately.",
    )
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    h, _, parent = read_steady(args.steady)
    assembly_files = []
    if args.assembled_work is not None:
        manifest_path = (
            args.assembled_work.with_name(
                args.assembled_work.name.removesuffix(".work.npz") + ".parts"
            )
            / "inputs.json"
        )
        manifest = json.loads(manifest_path.read_text())
        if (
            Path(manifest["options"]["steady"]) != args.steady
            or Path(manifest["options"]["output"]).with_suffix(".work.npz") != args.assembled_work
        ):
            parser.error("The direct assembly must use this exact parent trial.")
        for path, digest in manifest["provenance"].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                parser.error(f"Changed assembly input or source: {path}")
        # The parent supplies physical coordinates, not its surrogate
        # scalar fields or energy. Every retained system is re-solved.
        keys = {
            "coordinates",
            "lifting",
            "cap_coordinates",
            "cap_degree",
            "cap_longitude_degree",
            "current_amplitudes",
            "current_degree",
            "current_longitude_degree",
            "balance",
            "cap_balance",
            "steady",
        }
        h = {k: v for k, v in h.items() if k in keys or k.startswith(("trial_", "closed_log_"))}
        h["lower_source_representation"] = np.array("direct-green")
        assembly_files = [args.assembled_work, manifest_path]
    with np.load(args.assembled_work or args.steady) as saved:
        D, f = saved["D"], saved["f"]
    for degree in args.degrees:
        started = perf_counter()
        path = args.output_prefix.with_name(
            args.output_prefix.name + f"-p{degree}-m{args.longitude_degree}.npz"
        )
        if path.exists() or path.with_suffix(".json").exists():
            parser.error("Choose fresh output names; existing evidence is not overwritten.")
        reduced, kept = nested_cap_space(h, degree, args.longitude_degree)
        block, force = D[np.ix_(kept, kept)], f[kept]
        scale = np.sqrt(np.diag(block))
        balanced = block / (scale[:, None] * scale[None, :])
        cho_factor((balanced + balanced.T) / 2)
        state = np.linalg.solve(balanced, -force / scale) / scale
        reduced.update(D=block, f=force, steady=state)
        np.savez_compressed(path, **reduced)
        files = [
            args.steady,
            args.steady.with_suffix(".json"),
            Path(parent["geometry"]),
            Path(__file__),
            Path(__file__).with_name("cap_refinement.py"),
            *assembly_files,
            Path("experiments/igrf/boundary_checks.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        metadata = dict(
            scope=__doc__,
            full_model_accepted=False,
            dynamic_solve=False,
            geometry=parent["geometry"],
            parent_steady_sha256=parent["sha256"],
            physical_options=dict(
                parent["physical_options"],
                cap_degree=degree,
                cap_longitude_degree=args.longitude_degree,
            ),
            options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            dimension=len(state),
            lower_source_representation=str(
                h.get("lower_source_representation", "saved scalar interpolant")
            ),
            scaled_symmetric_work_cholesky=True,
            relative_steady_residual=float(
                np.linalg.norm(block @ state + force) / np.linalg.norm(force)
            ),
            executed_source=Path(__file__).read_text(),
            provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            elapsed_seconds=perf_counter() - started,
        )
        path.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        print("Saved nested solve", path, flush=True)
        if args.solve_only:
            continue
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("steady_check.py")),
                "--steady",
                str(path),
                "--source-order",
                str(args.source_order),
                "--steps",
                "0.00005",
                "--closed-angles",
                "0.8",
                "1.54",
                "1.5670463267948967",
                "--cap-angles",
                "0.00375",
                "0.03",
                "0.4",
                "--longitudes",
                "0.7",
                "2.7",
                "--output",
                str(path.with_name(path.stem + "-boundaries.json")),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
