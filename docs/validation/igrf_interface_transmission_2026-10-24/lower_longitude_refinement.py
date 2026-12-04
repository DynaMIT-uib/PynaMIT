"""Extend lower potential Fourier support and re-solve every amplitude.

Keep radial shapes, FACs, sheets, upper potentials and both boundary
laws fixed. Embed the old lower scalars exactly. Only added work and
both Hall cross directions are integrated at the original work nodes.
New coordinates are scaled by their own positive diagonal work; no
projection, mode removal, regularization or energy rebuild is used.

Reuse verified older unit-current samples and cache the later source
extensions that were not saved by their producers. One accumulated
work checkpoint bounds disk use. --stop-after 1 benchmarks the first
longitude; omit it to resume, finish the coupled solves and run the
optional independent boundary/current/ribbon and mapping checks.
Use one native numerical thread per Python worker.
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
from cap_longitude_refinement import (
    extend_cap_currents,
    regional_source_block,
    regional_source_lineage,
)
from closed_current_refinement import lower_cross_work
from closed_longitude_refinement import extend_closed_longitudes
from experiments.igrf.boundary_geometry import lower_surface_jacobian, regional_traces
from potential_refinement import added_lower_load, lower_fourier_rows, refine_longitude_trial
from scipy.linalg import cho_factor, solve
from scripts.tools.check_igrf_tube_field import lower_current_potential
from steady_check import igrf_snapshot, read_steady
from steady_spatial_check import embedding_errors


def lower_source_layout(path, h, parent):
    """Interpret the saved cap/closed source extensions once at input.

    The present source lineage predates the larger upper potential
    space. Match physical source coordinates and geometry, not whole
    state sizes. Older field samples retain their recorded hashes;
    all later cap/closed source columns are reevaluated, never inferred
    from work matrices or interpolated from different sample points.
    """
    current, geometry, report = read_steady(path)
    cap_path = Path(report["options"]["steady"])
    base_path = Path(report["options"]["regional_source"])
    cap, _, cap_report = read_steady(cap_path)
    base, _, base_report = read_steady(base_path)
    if (
        report["parent_steady_sha256"] != cap_report["sha256"]
        or cap_report["parent_steady_sha256"] != base_report["sha256"]
    ):
        raise ValueError("Changed cap/closed source lineage.")
    for saved in (report, cap_report, base_report):
        if (
            saved["geometry"] != parent["geometry"]
            or saved["provenance"][saved["geometry"]] != parent["provenance"][parent["geometry"]]
            or saved["work_rule"] != parent["work_rule"]
        ):
            raise ValueError(
                "Source samples and retained work require identical geometry and rule."
            )
    reproduced_cap, _, _, cap_kept, cap_added = extend_cap_currents(
        geometry, base, int(base["cap_degree"]), int(cap["cap_longitude_degree"])
    )
    reproduced, _, kept, added, _, _ = extend_closed_longitudes(
        cap, int(current["current_longitude_degree"])
    )
    for key in (
        "current_amplitudes",
        "cap_coordinates",
        "coordinates",
        "lifting",
        "closed_log_amplitudes",
    ):
        np.testing.assert_array_equal(reproduced_cap[key], cap[key])
        np.testing.assert_array_equal(reproduced[key], current[key])
        np.testing.assert_array_equal(current[key], h[key])
    for key in (
        "current_degree",
        "current_longitude_degree",
        "cap_degree",
        "cap_longitude_degree",
        "closed_log_longitude_degree",
        "closed_log_steady_lifting",
    ):
        np.testing.assert_array_equal(current[key], h[key])
    first = (
        int(current["trial_upper_interface_start"])
        + current["trial_upper_potential_coordinates"].shape[-1]
    )
    current_kept = kept[first:] - first
    old_indices = current_kept[cap_kept[first:] - first]
    new_indices = np.r_[current_kept[cap_added - first], added - first]
    source_count = h["current_amplitudes"].shape[1] + h["closed_log_amplitudes"].shape[1]
    np.testing.assert_array_equal(
        np.sort(np.r_[old_indices, new_indices]), np.arange(source_count)
    )
    lineage = regional_source_lineage(base, base_report)
    paths = [
        path,
        path.with_suffix(".json"),
        cap_path,
        cap_path.with_suffix(".json"),
        base_path,
        base_path.with_suffix(".json"),
        *lineage["paths"],
    ]
    return base, lineage, old_indices, new_indices, paths


def main():
    """Assemble an extension, solve nested spaces, then observe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--current-source", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[24, 28, 32])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stop-after", type=int, help="Stop after this many longitude blocks.")
    parser.add_argument("--patch-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    old_degree = int(trial["lower_interface_longitude_degree"])
    if (
        sorted(set(args.degrees)) != args.degrees
        or args.degrees[0] != old_degree
        or len(args.degrees) < 2
    ):
        parser.error("Use increasing degrees starting with the saved lower degree.")
    if "lower_potential_harmonics" in trial or "lower_current_potential_indices" in h:
        parser.error("This extension uses the source-defined regional potential trial.")
    if str(h.get("lower_source_representation", "")) != "direct-green":
        parser.error("This control requires direct Green source fields.")
    base, lineage, old_sources, new_sources, source_paths = lower_source_layout(
        args.current_source, h, parent
    )
    rule = parent["work_rule"]
    longitudes = rule["longitudes"]
    stop = longitudes if args.stop_after is None else args.stop_after
    if args.workers < 1 or not 1 <= stop <= longitudes:
        parser.error("Use positive workers and a stop within the longitude rule.")
    if longitudes <= 2 * args.degrees[-1]:
        parser.error("The retained longitude rule must resolve the added work products.")
    fine, raw_rows = refine_longitude_trial(trial, args.degrees[-1])
    lc, extra = int(trial["upper_interface_start"]), len(raw_rows)
    old_count = trial["lower_interface_coordinates"].shape[1]
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    size = len(h["steady"])
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        *source_paths,
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted(Path(regional_traces.__code__.co_filename).parent.glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("workers", "stop_after")
    }
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest = dict(options=options, provenance=provenance, work_rule=rule)
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error("Changed inputs or code; use a fresh checkpoint directory.")
    elif any(directory.iterdir()):
        parser.error("Unidentified work checkpoints; use a fresh output.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    checkpoint = directory / "work.npz"
    consumed = {}
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            completed = int(saved["completed"])
            forward, reverse, diagonal, forcing = (
                saved[k] for k in ("forward", "reverse", "diagonal", "forcing")
            )
            consumed = json.loads(str(saved["provenance"]))
        for path, digest in consumed.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Changed consumed source sample: {path}")
    else:
        completed = 0
        forward, reverse = np.zeros((size, extra)), np.zeros((extra, size))
        diagonal, forcing = np.zeros((extra, extra)), np.zeros(extra)
    field, started = igrf_snapshot(), perf_counter()
    source_amplitudes = h["current_amplitudes"][:, new_sources]
    print(
        "Lower Fourier extension",
        old_degree,
        "->",
        args.degrees[-1],
        "added",
        extra,
        "resume",
        completed,
        "/",
        longitudes,
        flush=True,
    )

    def integrate(index):
        table, old, digests = regional_source_block(base, lineage, index, lower=True)
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        source_path = directory / f"sources-{index:03d}.npz"
        if source_path.exists():
            with np.load(source_path) as saved:
                for key, value in table.items():
                    np.testing.assert_array_equal(saved[key], value)
                new = saved["current"]
        else:
            _, new = lower_current_potential(
                geometry,
                table,
                source_amplitudes,
                order=rule["source_order"],
                radial_degree=int(h["current_degree"]),
                longitude_degree=int(h["current_longitude_degree"]),
            )
            pending = source_path.with_suffix(".pending.npz")
            np.savez_compressed(pending, **table, current=new)
            pending.replace(source_path)
        digests[str(source_path)] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        current = np.empty((*old.shape[:2], size - first))
        current[..., old_sources], current[..., new_sources] = old, new
        added = added_lower_load(fine, geometry, table, raw_rows)
        work = lower_cross_work(h, geometry, table, current, added, field)
        return work, digests

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(completed, stop, args.workers):
            end = min(start + args.workers, stop)
            for terms, digests in pool.map(integrate, range(start, end)):
                for target, value in zip(
                    (forward, reverse, diagonal, forcing), terms, strict=True
                ):
                    target += value
                consumed.update(digests)
            pending = checkpoint.with_suffix(".pending.npz")
            np.savez_compressed(
                pending,
                forward=forward,
                reverse=reverse,
                diagonal=diagonal,
                forcing=forcing,
                completed=end,
                provenance=np.array(json.dumps(consumed)),
            )
            pending.replace(checkpoint)
            completed = end
            print(
                "Lower added work",
                completed,
                "/",
                longitudes,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    if completed < longitudes:
        return
    # Normalize only added columns. This diagonal congruence is an
    # invertible coordinate change, not a changed constitutive law.
    normalizer = np.sqrt(np.diag(diagonal))
    if np.any(~np.isfinite(normalizer)) or np.any(normalizer <= 0):
        raise ArithmeticError("An added potential has nonpositive or nonfinite physical work.")
    fine["lower_interface_coordinates"][:, old_count:] /= normalizer
    forward /= normalizer
    reverse /= normalizer[:, None]
    diagonal = diagonal / normalizer[:, None] / normalizer
    forcing /= normalizer
    kept = np.r_[np.arange(lc), np.arange(lc, size) + extra]
    added = lc + np.arange(extra)
    D, f = np.zeros((size + extra, size + extra)), np.zeros(size + extra)
    with np.load(args.steady) as saved:
        D[np.ix_(kept, kept)], f[kept] = saved["D"], saved["f"]
    D[np.ix_(kept, added)], D[np.ix_(added, kept)] = forward, reverse
    D[np.ix_(added, added)], f[added] = diagonal, forcing
    del forward, reverse, diagonal, forcing
    scale = np.sqrt(np.diag(D))
    balanced = D / scale[:, None] / scale
    cho_factor((balanced + balanced.T) / 2)
    del balanced
    states, solves = [], []
    old_map = np.eye(lc + extra)[:, :lc]
    errors = embedding_errors(fine, trial, old_map, geometry)
    for degree in args.degrees:
        rows = lower_fourier_rows(fine, degree)
        selected = np.r_[np.arange(lc), lc + np.flatnonzero(np.isin(raw_rows, rows))]
        # The new columns are independent normalized Fourier modes.
        # Select them directly; a dense identity congruence would do
        # cubic work without changing a single matrix entry.
        indices = np.r_[selected, np.arange(lc + extra, len(f))]
        matrix, forcing = D[np.ix_(indices, indices)], f[indices]
        scale = np.sqrt(np.diag(matrix))
        solution = solve(matrix / scale[:, None] / scale, -forcing / scale) / scale
        residual = np.linalg.norm((matrix @ solution + forcing) / scale) / np.linalg.norm(
            forcing / scale
        )
        state = np.zeros_like(f)
        state[indices] = solution
        if degree == old_degree:
            np.testing.assert_allclose(state[kept], h["steady"], rtol=2e-8, atol=1e-14)
            np.testing.assert_array_equal(state[added], 0)
        states.append(state)
        solves.append(
            dict(
                case=str(degree),
                coordinate_count=size - lc + len(selected),
                retained_relative_residual=float(residual),
            )
        )
        print("Coupled lower solve", solves[-1], flush=True)
    provenance.update(consumed)
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed during refinement: {path}")
    refined = dict(
        h, **{"trial_" + k: np.asarray(v) for k, v in fine.items()}, D=D, f=f, steady=states[-1]
    )
    np.savez_compressed(args.output, **refined)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent["geometry"],
        parent_steady_sha256=parent["sha256"],
        physical_options=dict(parent["physical_options"], lower_longitude_degree=args.degrees[-1]),
        work_rule=rule,
        lower_longitude_degrees=args.degrees,
        dimension=len(f),
        retained_embedding_errors=errors,
        scaled_symmetric_work_cholesky=True,
        normalization="Added physical work diagonal; old coordinates unchanged; no discarded modes.",
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    batch_path = args.output.with_suffix(".states.npz")
    cases = list(map(str, args.degrees))
    np.savez_compressed(batch_path, states=np.column_stack(states), cases=cases)
    batch_path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(batch_path.read_bytes()).hexdigest(),
                reference_sha256=report["sha256"],
                source_reference_sha256=parent["sha256"],
                cases=cases,
                solves=solves,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved lower Fourier refinement", args.output, flush=True)
    if args.patch_report is not None:
        del D, f, refined, h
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
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("steady_mapping_spectrum.py")),
                "--steady",
                str(args.output),
                "--apex-offset",
                "-0.0125",
                "--samples",
                "256",
                "--workers",
                str(args.workers),
                "--output",
                str(args.output.with_suffix(".spectrum.json")),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
