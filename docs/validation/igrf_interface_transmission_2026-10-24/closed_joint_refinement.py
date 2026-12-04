"""Refine closed FAC degree and longitude together using source work.

Keep both potentials, cap currents, separating sheets and load laws.
New closed currents follow the same two physical footpoints. Their
curl-free sheet fields are prepared by surface Poisson inversion;
source reciprocity supplies every old/new coupling, including both
Hall directions. No unit-current Green table or fitted ribbon enters.

The inherited old work block is only a preconditioner approximation.
After this assembly, re-evaluate EVERY equation before interpreting
spatial convergence. No energy matrix or trajectory is inherited.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import chart_gradients, lower_source_rings
from closed_current_refinement import added_closed_modes
from closed_hodge_check import CHARTS, fourier, splines, surface_poisson
from closed_longitude_refinement import extend_closed_longitudes
from experiments.igrf.boundary_geometry import regional_traces
from lower_work_fields import digest
from scipy.linalg import cho_factor
from sheet_source_work import current_work_moments, lower_cross_work
from steady_check import INNER, read_steady
from steady_spatial_check import coupled_steady_state

from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def extend_closed_trial(h, degree, longitude_degree):
    """Embed old fields and add the Legendre/Fourier rectangle."""
    fine, _, kept, angular, _, _ = extend_closed_longitudes(h, longitude_degree)
    state = np.zeros(len(h["steady"]) + len(angular))
    state[kept] = h["steady"]
    fine["steady"] = state
    extra, insertion, _ = added_closed_modes(fine, degree)
    # Cap coordinates can require wider raw Fourier storage. Add only
    # the requested closed-current rectangle, not its padded columns.
    width = 2 * int(fine["current_longitude_degree"]) + 1
    extra = extra[:, extra.argmax(axis=0) % width <= 2 * longitude_degree]
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    split = first + insertion
    count = extra.shape[1]
    intermediate = np.r_[:split, split + count : len(state) + count]
    radial = split + np.arange(count)
    raw = fine["current_amplitudes"]
    fine["current_amplitudes"] = np.column_stack((raw[:, :insertion], extra, raw[:, insertion:]))
    fine["steady"] = np.zeros(len(state) + count)
    fine["steady"][intermediate] = state
    kept, added = intermediate[kept], np.r_[intermediate[angular], radial]
    # Prepared sources use radial-major interleaved real Fourier rows.
    modes = fine["current_amplitudes"][:, added - first]
    np.testing.assert_array_equal(np.count_nonzero(modes, axis=0), 1)
    rows = modes.argmax(axis=0)
    np.testing.assert_array_equal(modes[rows, np.arange(len(rows))], 1)
    # Cap storage may have a larger Fourier width than these closed
    # sources. Translate physical labels, not padded row numbers.
    source_rows = (rows // width) * (2 * longitude_degree + 1) + rows % width
    return fine, kept, added, source_rows


def closed_cross_work(h, geometry, coefficients, source_rule, rule):
    """Pair new closed-current gradients with all lower tests."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    basis = splines(source_rule[0])
    V, Vv = fourier(2 * np.pi * np.arange(rule[2]) / rule[2], source_rule[1])

    def samples():
        for chart in CHARTS:
            for _, _, q, dual, W, table in lower_source_rings(
                trial, geometry, chart, rule[0], rule[2], rule[3]
            ):
                n = table["points"] / INNER
                K = chart_gradients(coefficients, chart, basis, q, dual, V, Vv)
                yield chart, q, dual, n, W, table, K

    return lower_cross_work(h, geometry, samples(), rule)


def main():
    """Checkpoint added columns and solve the enlarged coupled form."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--preconditioner", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--rule", type=int, nargs=4, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed states; choose a fresh output.")
    if args.batch_size < 1 or min(args.rule) < 2 or args.rule[2] <= 2 * args.rule[1]:
        parser.error("Use positive batch sizes and resolved work quadrature.")
    h, geometry, parent = read_steady(args.steady)
    old, _, operator = read_steady(args.preconditioner)
    if set(old) != set(h) or (
        parent["provenance"][parent["geometry"]] != operator["provenance"][operator["geometry"]]
    ):
        parser.error("The old matrix must use the identical physical trial and geometry.")
    for key in h:
        if key != "steady":
            np.testing.assert_array_equal(h[key], old[key], err_msg=key)
    fine, kept, added, rows = extend_closed_trial(h, args.degree, args.longitude_degree)
    meta = json.loads(args.sources.with_suffix(".json").read_text())
    if (
        digest(args.sources) != meta["sha256"]
        or meta["geometry_sha256"] != parent["provenance"][parent["geometry"]]
        or meta["degrees"] != list(range(args.degree + 1))
        or meta["current_m"] != args.longitude_degree
        or args.rule[2] <= 2 * meta["rule"][1]
        or args.rule[1] < args.longitude_degree
    ):
        parser.error("Resolve the matching closed source coordinates and their Fourier fields.")
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.preconditioner,
        args.preconditioner.with_suffix(".json"),
        args.sources,
        args.sources.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(chart_gradients.__code__.co_filename),
        Path(surface_poisson.__code__.co_filename),
        Path(current_work_moments.__code__.co_filename),
        Path(regional_traces.__code__.co_filename),
        Path(perpendicular_resistance_tensor.__code__.co_filename),
        Path(extend_closed_longitudes.__code__.co_filename),
        Path(added_closed_modes.__code__.co_filename),
    ]
    signature = dict(
        degree=args.degree,
        longitude_degree=args.longitude_degree,
        rule=args.rule,
        batch_size=args.batch_size,
        provenance={str(p): digest(p) for p in paths},
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed work preparation; choose a fresh output.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoint directory.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    with np.load(args.sources) as saved:
        sources = saved["coeff"][..., rows].copy()
    stop = len(added) if args.stop_after is None else args.stop_after
    if not 0 < stop <= len(added):
        parser.error("Stop must be within the added source columns.")
    started = perf_counter()
    for start in range(0, stop, args.batch_size):
        end = min(start + args.batch_size, len(added))
        path = parts / f"work-{start:04d}-{end:04d}.npz"
        if path.exists():
            continue
        forward, reverse = closed_cross_work(
            fine, geometry, sources[..., start:end], meta["rule"], args.rule
        )
        pending = path.with_suffix(".pending.npz")
        np.savez_compressed(pending, columns=added[start:end], forward=forward, reverse=reverse)
        pending.replace(path)
        print(
            "Closed coupled work",
            end,
            "/",
            len(added),
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    if stop < len(added):
        return
    size = len(fine["steady"])
    D, f = np.zeros((size, size)), np.zeros(size)
    with np.load(args.preconditioner) as saved:
        D[np.ix_(kept, kept)], f[kept] = saved["D"], saved["f"]
    diagonal, transpose = np.zeros((len(added), len(added))), np.zeros((len(added), len(added)))
    for start in range(0, len(added), args.batch_size):
        end = min(start + args.batch_size, len(added))
        with np.load(parts / f"work-{start:04d}-{end:04d}.npz") as saved:
            forward, reverse = saved["forward"], saved["reverse"]
        columns = added[start:end]
        D[np.ix_(kept, columns)] = forward[kept]
        D[np.ix_(columns, kept)] = reverse[kept].T
        diagonal[:, start:end], transpose[start:end] = forward[added], reverse[added].T
    D[np.ix_(added, added)] = diagonal
    scale = np.sqrt(np.diag(D))
    positive = (D + D.T) / (2 * scale[:, None] * scale)
    cho_factor(positive, overwrite_a=True)
    del positive
    state, residual = coupled_steady_state(D, f)
    fine.update(steady=state, D=D, f=f)
    for path, expected in signature["provenance"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Input changed during preparation: {path}")
    np.savez_compressed(args.output, **fine)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        complete_work_reassembly=False,
        requires_complete_work_refinement=True,
        geometry=parent["geometry"],
        provenance=signature["provenance"],
        sha256=digest(args.output),
        preparation=signature,
        source_rule=meta["rule"],
        added_work_rule=args.rule,
        added_currents=len(added),
        scaled_residual=residual,
        added_reciprocity_relative=float(
            np.linalg.norm(diagonal - transpose) / np.linalg.norm(diagonal)
        ),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Saved enlarged coupled preconditioner", args.output, flush=True)


if __name__ == "__main__":
    main()
