"""Profile the full-column Green action without assembling a trajectory.

Use the candidate's unchanged source/observation rules at eight points,
covering both legs and both sides of the footprints. An optional saved
reference also checks cancellation after the retained coordinate map.
This is performance/equivalence evidence, not physical acceptance.
"""

import argparse
import cProfile
import hashlib
import json
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import surface_energy
from kompe import SHBasis


def main():
    """Benchmark fixed probes with every candidate source column."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--contracted", action="store_true", help="Profile the independent state/rate check."
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--observation-indices", type=int, nargs="+")
    parser.add_argument("--near-order", type=int, default=16)
    args = parser.parse_args()
    if any(args.output.with_suffix(suffix).exists() for suffix in (".json", ".npz", ".prof")):
        parser.error("Refusing to overwrite a completed benchmark.")
    action = surface_energy.surface_green_action

    def benchmark(geometry, rule, values, gradient, evaluate, **options):
        indices = []
        for region, angle in ((0, 0.7), (0, 1.55), (1, 0.05), (1, 0.7)):
            for leg in (0, 1):
                rows = np.flatnonzero((rule["region"] == region) & (rule["leg"] == leg))
                distance = (rule["labels"][rows, 0] - angle) ** 2
                distance += (rule["labels"][rows, 1] - 1.2) ** 2
                indices.append(rows[np.argmin(distance)])
        indices = np.asarray(indices)
        if args.observation_indices is not None:
            indices = np.asarray(args.observation_indices)
        print("Profiling indices", indices, "columns", values.shape[1], flush=True)
        profile = cProfile.Profile()
        started = time.monotonic()
        with profile:
            normal = action(
                geometry, rule, values, gradient, evaluate, observation_indices=indices, **options
            )
        elapsed = time.monotonic() - started
        np.savez_compressed(args.output.with_suffix(".npz"), indices=indices, normal=normal)
        profile.dump_stats(str(args.output.with_suffix(".prof")))
        pstats.Stats(profile).strip_dirs().sort_stats("cumtime").print_stats(25)
        result = dict(
            seconds=elapsed,
            indices=indices.tolist(),
            columns=values.shape[1],
            options={k: str(v) if v is not None else None for k, v in vars(args).items()},
            full_model_accepted=False,
        )
        paths = [
            args.history,
            Path(__file__),
            Path(surface_energy.__file__),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/energy_checks.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        paths += [
            Path("scripts/tools") / name
            for name in (
                "check_igrf_boundary_work.py",
                "check_igrf_interface_potential.py",
                "check_igrf_boundary_field.py",
                "check_igrf_source_solve.py",
                "check_igrf_tube_field.py",
            )
        ]
        if args.reference:
            paths.append(args.reference)
            with np.load(args.reference) as reference:
                np.testing.assert_array_equal(reference["indices"], indices)
                before = reference["normal"]
            delta = normal - before
            result["raw_relative_difference"] = float(
                np.linalg.norm(delta) / np.linalg.norm(before)
            )
            if args.contracted:
                result["contracted_relative_difference"] = result["raw_relative_difference"]
            else:
                # Reconstruct the SAME map used after the source
                # integral, including overlapping harmonics.
                with np.load(args.history) as h:
                    degree = int(h["trial_lower_potential_degree"])
                    size = SHBasis(degree, degree).coefficient_count
                    ell = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
                    lower = int(h["trial_upper_interface_start"])
                    first = lower + len(h["trial_upper_potential_coordinates"])
                    count = h["coordinates"].shape[1]
                    active = np.r_[np.arange(size, lower), first + np.arange(count)]
                    coordinates = h["trial_lower_interface_coordinates"]
                    regional = np.column_stack((coordinates, np.zeros((len(coordinates), count))))
                    harmonics = (
                        -h["trial_projection"] @ regional
                        - h["lower_jump"][ell <= degree][:, active]
                    )
                    if "lower_lifting_values" not in h:
                        raise ValueError("Mapped comparison requires paired scalar sources.")
                    transform = np.vstack(
                        (
                            harmonics,
                            regional,
                            np.column_stack((np.zeros((count, lower - size)), np.eye(count))),
                        )
                    )
                    reference_action = before @ transform
                    action_delta = delta @ transform
                    result["remainder_action_relative_difference"] = float(
                        np.linalg.norm(action_delta) / np.linalg.norm(reference_action)
                    )
                    rates = h["rate"][1:, active].T
                    result["times"] = h["times"][1:].tolist()
                    result["remainder_rate_relative_differences"] = (
                        np.linalg.norm(action_delta @ rates, axis=0)
                        / np.linalg.norm(reference_action @ rates, axis=0)
                    ).tolist()
        result["provenance"] = {}
        for path in paths:
            with path.open("rb") as stream:
                result["provenance"][str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print("Saved benchmark", args.output, flush=True)
        # Deliberately stop before any matrix assembly or re-solve.
        raise SystemExit(0)

    if args.contracted:
        import surface_energy_check

        surface_energy_check.surface_green_action = benchmark
        sys.argv = [
            str(Path(surface_energy_check.__file__)),
            "--history",
            str(args.history),
            "--order",
            "12",
            "--longitudes",
            "128",
            "--near-order",
            str(args.near_order),
            "--split-harmonics",
            "--output",
            str(args.output.with_suffix(".unused.json")),
        ]
        surface_energy_check.main()
        return
    surface_energy.surface_green_action = benchmark
    sys.argv = [
        str(Path(surface_energy.__file__)),
        "--history",
        str(args.history),
        "--order",
        "8",
        "--longitudes",
        "128",
        "--moment-order",
        "32",
        "--near-order",
        "12",
        "--output",
        str(args.output.with_suffix(".unused.json")),
    ]
    surface_energy.main()


if __name__ == "__main__":
    main()
