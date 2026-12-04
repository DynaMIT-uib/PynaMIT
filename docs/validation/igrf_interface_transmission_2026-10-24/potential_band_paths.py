"""Compare fixed physical paths before and after spatial enrichment.

Embed the old state exactly in the new potential or interface space.
Evaluate it and
every saved work-correction iterate with independent Green fields:
upper/lower
loops, both endpoint voltages, FAC flux and separating-sheet current.
The same quadrature and physical paths apply to every state. These
iterates are numerical corrections, NOT time samples. No
observed electric field or ribbon value enters either solve.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from coordinated_steady_check import physical_path_checks
from lower_work_fields import digest
from potential_band_refinement import extend_potential_band
from sources import boundary_values
from steady_check import read_steady


def main():
    """Compare spatial enrichment and iterative-solve error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument(
        "--enrichment", choices=("potential", "interface-current"), default="potential"
    )
    parser.add_argument(
        "--radial-degree",
        type=int,
        help="Match a targeted bubble enrichment; omit for the complete native band.",
    )
    parser.add_argument("--perimeter-order", type=int, default=12)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--flux-order", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    if args.output.exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    old, _, old_report = read_steady(args.before)
    h, geometry, parent = read_steady(args.after)
    if (
        old_report["provenance"][old_report["geometry"]]
        != parent["provenance"][parent["geometry"]]
    ):
        parser.error("Compare states in identical geometry.")
    if args.enrichment == "interface-current":
        from interface_current_refinement import extend_interface_currents

        if args.radial_degree is not None:
            parser.error("Interface enrichment changes only its Fourier band.")
        embedding_function = extend_interface_currents
        m = (h["coordinates"].shape[0] // 14 - 1) // 2
        embedded, _, _, _ = extend_interface_currents(geometry, old, m)
    else:
        embedding_function = extend_potential_band
        embedded, _, _ = extend_potential_band(
            old, int(h["trial_lower_interface_longitude_degree"]), args.radial_degree
        )
    if set(h) != set(embedded):
        parser.error("Compare the same physical model with only the stated enrichment.")
    for key in h:
        if key != "steady":
            np.testing.assert_array_equal(h[key], embedded[key], err_msg=key)
    if not parent.get("complete_work_action", False):
        parser.error("Observe a work-corrected state with its saved iteration history.")
    if "states" in parent:
        iteration_paths = [Path(parent["states"])]
        if digest(iteration_paths[0]) != parent["states_sha256"]:
            parser.error("Changed work-correction history.")
        with np.load(iteration_paths[0]) as saved:
            iterations = saved["states"]
    else:
        iteration_paths, columns = [], []
        for row in parent["history"]:
            path = args.after.with_suffix(".parts") / f"step-{row['step']}.npz"
            if digest(path) != parent["work_checkpoints"][str(path)]:
                parser.error("Changed physical-work iterate.")
            iteration_paths.append(path)
            with np.load(path) as saved:
                columns.append(saved["state"])
        iterations = np.column_stack(columns)
    np.testing.assert_array_equal(iterations[:, -1], h["steady"])
    if iterations.shape[1] != len(parent["history"]):
        parser.error("The saved iteration columns must match the work history.")
    states = np.column_stack((embedded["steady"], iterations))
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    options["steady"] = str(args.after)
    paths = [
        args.before,
        args.before.with_suffix(".json"),
        args.after,
        args.after.with_suffix(".json"),
        *iteration_paths,
        Path(parent["geometry"]),
        Path(__file__),
        Path(embedding_function.__code__.co_filename),
        Path(physical_path_checks.__code__.co_filename),
        Path(boundary_values.__code__.co_filename),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path(__file__).with_name("patch_grid.py"),
        Path(__file__).with_name("steady_patch_checks.py"),
        Path(__file__).with_name("steady_ribbon_checks.py"),
        Path(__file__).with_name("potential_space_check.py"),
    ]
    signature = dict(options=options, provenance={str(p): digest(p) for p in paths})
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed physical observations; use a new checkpoint directory.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoint directory.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = perf_counter()
    rows, records = physical_path_checks(
        h,
        geometry,
        states,
        parts,
        longitudes=[0.7, 4.6],
        perimeter_order=args.perimeter_order,
        source_order=args.source_order,
        flux_order=args.flux_order,
        workers=args.workers,
    )
    cases = [dict(name="before")] + [
        dict(
            name=f"after-work-step{row['step']}",
            work_relative_residual=row["scaled_residual_relative_to_drive"],
        )
        for row in parent["history"]
    ]
    state_path = parts / "states.npz"
    np.savez_compressed(state_path, states=states, cases=json.dumps(cases))
    for path, expected in signature["provenance"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed observation input: {path}")
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        reference_sha256=parent["sha256"],
        before_sha256=old_report["sha256"],
        options=options,
        preparation=signature,
        cases=cases,
        rows=rows,
        observations=records,
        states=str(state_path),
        states_sha256=digest(state_path),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for index, case in enumerate(cases):
        print(
            case["name"],
            {
                kind: 1000
                * max(
                    abs(r.get("circulation_V", r.get("ribbon_defect_V")))
                    for r in rows
                    if r["case"] == index and r["kind"] == kind
                )
                for kind in ("lower_patch", "upper_loop", "closed_ribbon", "cap_ribbon")
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
