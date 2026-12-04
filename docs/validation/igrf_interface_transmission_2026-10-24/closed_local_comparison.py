"""Replace two closed FAC shapes per longitude and re-solve all fields.

Keep all lower and upper free potentials, both cap currents, sheets,
log FACs and the nonsymmetric Hall law. The original P7 state, a P7
Poisson control and two source resolutions of the same local space
distinguish basis changes from inverse-Laplacian errors. A work block
is changed only where the physical unit load changes.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_current_refinement import closed_degree_indices, lower_cross_work
from closed_local_sources import sheet_gradients
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_longitude_refinement import lower_source_layout
from lower_work_fields import digest, lower_current_samples
from scipy.linalg import solve
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import INNER, igrf_snapshot, read_steady


def replacement_indices(h, first):
    """Order pure closed P6/P7 columns by physical Fourier label."""
    cols = np.setdiff1d(np.arange(len(h["steady"])), closed_degree_indices(h, 5))
    raw = h["current_amplitudes"][:, cols - first]
    width = 2 * int(h["current_longitude_degree"]) + 1
    if not np.all(np.count_nonzero(raw, axis=0) == 1) or not np.all(raw.max(axis=0) == 1):
        raise ValueError("Expected pure unit closed P6/P7 modes.")
    rows = np.argmax(raw, axis=0)
    np.testing.assert_array_equal(np.sort(rows), np.arange(6 * width, 8 * width))
    return cols[np.argsort(rows)]


def replace_loads(D, f, columns, forward, reverse, self_work, drive):
    """Replace test and trial work; preserve all other equations."""
    A = D.copy()
    A[:, columns] = forward
    A[columns, :] = reverse
    A[np.ix_(columns, columns)] = self_work
    rhs = f.copy()
    rhs[columns] = drive
    scale = np.sqrt(np.diag(A))
    x = solve(A / scale[:, None] / scale, -rhs / scale) / scale
    residual = np.linalg.norm((A @ x + rhs) / scale) / np.linalg.norm(rhs / scale)
    return x, float(residual)


def main():
    """Re-solve equilibria and record their surface electric fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs=2, required=True, metavar=("COARSE", "FINE"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(exist_ok=True)
    if (directory / "results.json").exists():
        parser.error("Preserve completed evidence; use a fresh directory.")
    h, geometry, parent = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    columns = replacement_indices(h, first)
    size = len(columns)
    parts = args.steady.with_suffix(".parts")
    source_path = Path(
        json.loads((parts / "inputs.json").read_text())["options"]["current_source"]
    )
    base, lineage, old, new, _ = lower_source_layout(source_path, h, parent)
    coeff, rules = [], []
    for path in args.sources:
        meta = json.loads(path.with_suffix(".json").read_text())
        if (
            meta["geometry_sha256"] != parent["provenance"][parent["geometry"]]
            or meta["current_m"] != int(h["current_longitude_degree"])
            or digest(path) != meta["sha256"]
        ):
            parser.error("Changed source coordinates, geometry or file.")
        with np.load(path) as z:
            coeff.append(z["coeff"])
        rules.append(meta["rule"])
    coeff[0] = coeff[0][..., size:].copy()  # Only the fine P7 control is needed.
    names = ["global-direct", "local-coarse", "global-control", "local-fine"]
    signature = dict(
        steady=str(args.steady),
        reference_sha256=parent["sha256"],
        cases=names,
        sources={str(p): digest(p) for p in args.sources},
        source_rules=rules,
        code={
            str(p): digest(p)
            for p in [
                Path(__file__),
                Path(sheet_gradients.__code__.co_filename),
                Path(lower_current_samples.__code__.co_filename),
                Path(lower_cross_work.__code__.co_filename),
            ]
        },
    )
    metadata = directory / "inputs.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != signature:
            parser.error("Changed inputs; use a fresh output.")
    elif any(directory.iterdir()):
        parser.error("Unidentified output directory.")
    else:
        metadata.write_text(json.dumps(signature, indent=2) + "\n")
    field = igrf_snapshot()

    def loads(i):
        table, retained, extra = lower_current_samples(base, lineage, parts, parent, i)
        current = np.empty((*retained.shape[:2], len(h["steady"]) - first))
        current[..., old], current[..., new] = retained, extra
        variants = np.concatenate(
            [sheet_gradients(c, r, table) for c, r in zip(coeff, rules, strict=True)], axis=-1
        )
        return table, current, variants

    def work(i):
        table, current, variants = loads(i)
        reference = current[..., columns - first]
        diff = variants[..., size : 2 * size] - reference
        weight = table["weights"][:, None, None]
        check = np.array([np.sum(weight * diff**2), np.sum(weight * reference**2)])
        return (*lower_cross_work(h, geometry, table, current, variants, field), check)

    count = parent["work_rule"]["longitudes"]
    checkpoint = directory / "work.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as s:
            done = int(s["done"])
            totals = [s[k] for k in ("forward", "reverse", "diagonal", "f", "check")]
    else:
        done = 0
        totals = [
            np.zeros(shape)
            for shape in [
                (len(h["steady"]), 3 * size),
                (3 * size, len(h["steady"])),
                (3 * size, 3 * size),
                (3 * size,),
                (2,),
            ]
        ]
    stop = count if args.stop_after is None else min(count, args.stop_after)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for begin in range(done, stop, 4 * args.workers):
            end = min(begin + 4 * args.workers, stop)
            # Bound live work blocks to the active worker count.
            for i in range(begin, end, args.workers):
                for result in pool.map(work, range(i, min(i + args.workers, end))):
                    for total, value in zip(totals, result, strict=True):
                        total += value
            pending = directory / "work.pending.npz"
            np.savez(
                pending,
                done=end,
                **dict(zip(("forward", "reverse", "diagonal", "f", "check"), totals, strict=True)),
            )
            pending.replace(checkpoint)
            print(
                "Work strips",
                end,
                "/",
                count,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    if stop < count:
        return
    forward, reverse, diag, forcing, check = totals
    states = [h["steady"]]
    residuals = []
    with np.load(args.steady) as z:
        D, f = z["D"], z["f"]
    for j in range(3):
        sel = slice(j * size, (j + 1) * size)
        x, residual = replace_loads(
            D, f, columns, forward[:, sel], reverse[sel], diag[sel, sel], forcing[sel]
        )
        states.append(x)
        residuals.append(residual)
    states = np.column_stack(states)
    np.savez_compressed(directory / "states.npz", states=states, columns=columns)
    del D, f
    free = lower_potential_coefficients(trial, trial["projection"], states[:lower])

    def fields(i):
        table, current, variants = loads(i)
        sources = states[first:].copy()
        sources[columns - first, 1:] = 0
        K = current @ sources
        for j in range(3):
            K[..., j + 1] += variants[..., j * size : (j + 1) * size] @ states[columns, j + 1]
        _, grad = lower_potential_traces(
            trial, geometry, table, trial["projection"], coefficients=free, include_scalar=False
        )
        K += np.cross(table["points"][..., None] / INNER, grad, axis=1)
        _, E, drive = boundary_electric(field, table["points"], K, sheet_current=K)
        np.testing.assert_array_equal(drive, 0)
        return dict(labels=table["labels"], region=table["region"], leg=table["leg"], electric=E)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(fields, range(count)))
    surface = directory / "surface.npz"
    np.savez_compressed(surface, **{k: np.stack([b[k] for b in blocks]) for k in blocks[0]})
    report = dict(
        **signature,
        dimension=len(states),
        replaced_per_case=size,
        scaled_residuals=residuals,
        global_source_relative_rms=float(np.sqrt(check[0] / check[1])),
        work_rule=parent["work_rule"],
        geometry=parent["geometry"],
        geometry_sha256=parent["provenance"][parent["geometry"]],
        surface_sha256=digest(surface),
        states_sha256=digest(directory / "states.npz"),
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    (directory / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Solved and evaluated", names, flush=True)


if __name__ == "__main__":
    main()
