"""Nested closed-FAC refinement with independent source controls.

Keep both potential spaces, caps, sheets and boundary laws fixed.
Append global Legendre modes, with all old work entries unchanged.
Use two prepared Poisson resolutions for the added sheet currents;
compare their retained P6/P7 control against the original Green loads.
Both Hall cross directions are assembled. Solve all retained unknowns,
not a correction with frozen old currents. The saved full reference
lets the existing spatial checker evaluate every state with direct
Green sources, independently of this Poisson work approximation.
No dynamic energy or trajectory is assembled here.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_current_refinement import added_closed_modes, closed_degree_indices, lower_cross_work
from closed_local_comparison import replacement_indices
from closed_local_sources import sheet_gradients
from lower_longitude_refinement import lower_source_layout
from lower_work_fields import digest, lower_current_samples
from scipy.linalg import cho_factor
from steady_check import igrf_snapshot, read_steady
from steady_spatial_check import coupled_steady_state


def main():
    """Assemble added work once, then solve nested physical spaces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs=2, required=True, metavar=("COARSE", "FINE"))
    parser.add_argument("--degrees", type=int, nargs="+", default=[7, 11, 15])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed references; use a fresh output.")
    if args.workers < 1 or args.degrees != sorted(set(args.degrees)):
        parser.error("Use positive workers and increasing degrees.")
    h, geometry, parent = read_steady(args.steady)
    added, insertion, previous = added_closed_modes(h, args.degrees[-1])
    if previous != 7 or args.degrees[0] != previous:
        parser.error("This control extends the retained P7 space, with a P6/P7 source check.")
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    control = replacement_indices(h, first) - first
    source_parts = args.steady.with_suffix(".parts")
    source_path = Path(
        json.loads((source_parts / "inputs.json").read_text())["options"]["current_source"]
    )
    base, lineage, old, new, _ = lower_source_layout(source_path, h, parent)
    sources, rules = [], []
    for path in args.sources:
        report = json.loads(path.with_suffix(".json").read_text())
        if (
            digest(path) != report["sha256"]
            or report["geometry_sha256"] != parent["provenance"][parent["geometry"]]
            or report["current_m"] != int(h["current_longitude_degree"])
            or report["degrees"] != list(range(6, args.degrees[-1] + 1))
        ):
            parser.error("Source controls must match geometry and physical FAC coordinates.")
        with np.load(path) as saved:
            sources.append(saved["coeff"])
        rules.append(report["rule"])
    count, size = added.shape[1], len(h["steady"])
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    signature = dict(
        reference_sha256=parent["sha256"],
        degrees=args.degrees,
        sources={str(p): digest(p) for p in args.sources},
        code={
            str(Path(f)): digest(Path(f))
            for f in (
                __file__,
                sheet_gradients.__code__.co_filename,
                lower_cross_work.__code__.co_filename,
                lower_current_samples.__code__.co_filename,
                lower_source_layout.__code__.co_filename,
            )
        },
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed preparation inputs; use a fresh output.")
    elif any(parts.iterdir()):
        parser.error("Unidentified preparation files.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    checkpoint = parts / "work.npz"
    keys = ("forward", "reverse", "diagonal", "forcing", "control_error")
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            done = int(saved["done"])
            totals = [saved[k] for k in keys]
    else:
        done = 0
        totals = [
            np.zeros((2, *shape))
            for shape in ((size, count), (count, size), (count, count), (count,), (2,))
        ]
    field = igrf_snapshot()

    def integrate(index):
        table, retained, extra = lower_current_samples(base, lineage, source_parts, parent, index)
        current = np.empty((*retained.shape[:2], size - first))
        current[..., old], current[..., new] = retained, extra
        results = []
        for coefficients, rule in zip(sources, rules, strict=True):
            gradient = sheet_gradients(coefficients, rule, table)
            difference = gradient[..., : len(control)] - current[..., control]
            weights = table["weights"][:, None, None]
            check = np.array(
                [np.sum(weights * difference**2), np.sum(weights * current[..., control] ** 2)]
            )
            work = lower_cross_work(
                h, geometry, table, current, gradient[..., len(control) :], field
            )
            results.append((*work, check))
        return [np.stack(pair) for pair in zip(*results, strict=True)]

    longitudes = parent["work_rule"]["longitudes"]
    stop = longitudes if args.stop_after is None else args.stop_after
    if not done <= stop <= longitudes:
        parser.error("Stop must lie between the checkpoint and the full work rule.")
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for begin in range(done, stop, 4 * args.workers):
            end = min(begin + 4 * args.workers, stop)
            for i in range(begin, end, args.workers):
                for values in pool.map(integrate, range(i, min(i + args.workers, end))):
                    for total, value in zip(totals, values, strict=True):
                        total += value
            pending = checkpoint.with_suffix(".pending.npz")
            np.savez(pending, done=end, **dict(zip(keys, totals, strict=True)))
            pending.replace(checkpoint)
            print(
                "Closed work strips",
                end,
                "/",
                longitudes,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    if stop < longitudes:
        return
    with np.load(args.steady) as saved:
        old_D, old_f = saved["D"], saved["f"]
    split = first + insertion
    kept = np.r_[:split, split + count : size + count]
    inserted = np.arange(split, split + count)
    raw = h["current_amplitudes"]
    h["current_amplitudes"] = np.column_stack((raw[:, :insertion], added, raw[:, insertion:]))
    h["steady"] = np.zeros(size + count)
    states, cases, solves = [], [], []
    for source_index, label in enumerate(("coarse", "fine")):
        D, f = np.zeros((size + count, size + count)), np.zeros(size + count)
        D[np.ix_(kept, kept)], f[kept] = old_D, old_f
        D[np.ix_(kept, inserted)] = totals[0][source_index]
        D[np.ix_(inserted, kept)] = totals[1][source_index]
        D[np.ix_(inserted, inserted)] = totals[2][source_index]
        f[inserted] = totals[3][source_index]
        scale = np.sqrt(np.diag(D))
        cho_factor((D + D.T) / (2 * scale[:, None] * scale))
        for degree in [args.degrees[-1]] if source_index == 0 else args.degrees:
            keep = closed_degree_indices(h, degree)
            x = np.zeros(len(f))
            x[keep], residual = coupled_steady_state(D[np.ix_(keep, keep)], f[keep])
            if degree == previous:
                with np.load(args.steady) as saved:
                    np.testing.assert_array_equal(x[kept], saved["steady"])
            case = f"P{degree}-{label}"
            states.append(x)
            cases.append(case)
            solves.append(
                dict(case=case, coordinate_count=len(keep), retained_relative_residual=residual)
            )
            print("Solved", solves[-1], flush=True)
    h.update(D=D, f=f, steady=states[-1])
    np.savez_compressed(args.output, **h)
    metadata = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        sha256=digest(args.output),
        geometry=parent["geometry"],
        provenance={parent["geometry"]: parent["provenance"][parent["geometry"]]},
        parent_steady_sha256=parent["sha256"],
        work_rule=parent["work_rule"],
        physical_options=parent.get("physical_options", {}),
        preparation=signature,
        source_rules=rules,
        control_source_relative_rms=np.sqrt(totals[-1][:, 0] / totals[-1][:, 1]).tolist(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    state_path = args.output.with_suffix(".states.npz")
    np.savez_compressed(state_path, states=np.column_stack(states), cases=cases)
    state_path.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(state_path),
                reference_sha256=metadata["sha256"],
                cases=cases,
                solves=solves,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Completed", args.output, flush=True)


if __name__ == "__main__":
    main()
