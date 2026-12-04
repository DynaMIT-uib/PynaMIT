"""Prepare boundary-work extensions without forming unit volumes.

Lower source reciprocity retains both Hall work directions. Upper work
is stored as sampled passive factors. The lower border is a numerical
preconditioner; final physical work must be re-evaluated after solving.
Preparations resume only with unchanged numerical inputs and sources.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import chart_gradients, lower_source_rings, sheet_current_potentials
from closed_hodge_check import CHARTS, fourier, splines
from experiments.igrf.boundary_geometry import potential_boundary_modes, regional_traces
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from sheet_source_work import lower_cross_work
from sources import upper_current_fields
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot


def lower_added_samples(h, geometry, indices, rule):
    """Physical K for added current or potential coordinates."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[1]
    current = np.flatnonzero(indices >= first)
    potential = np.flatnonzero(indices < lower)
    basis = splines(rule[0])
    V, Vv = fourier(2 * np.pi * np.arange(rule[2]) / rule[2], rule[1])
    if len(current):
        states = np.zeros((len(h["steady"]), len(current)))
        states[indices[current], np.arange(len(current))] = 1
        C, _, rings, tables = sheet_current_potentials(
            h, geometry, states, *rule, qtest=np.zeros(len(h["steady"]) - first)
        )
        samples = (
            (chart, q, dual, n, W, table)
            for (chart, q, dual, n, W, _), table in zip(rings, tables, strict=True)
        )
    else:
        samples = (
            (
                chart,
                q,
                dual,
                table["points"] / np.linalg.norm(table["points"], axis=1)[:, None],
                W,
                table,
            )
            for chart in CHARTS
            for _, _, q, dual, W, table in lower_source_rings(
                trial, geometry, chart, rule[0], rule[2], rule[3]
            )
        )
    amplitudes = trial["lower_interface_coordinates"][:, indices[potential]]
    for chart, q, dual, n, W, table in samples:
        K = np.zeros((len(n), 3, len(indices)))
        if len(current):
            G = chart_gradients(C, chart, basis, q, dual, V, Vv)
            K[..., current] = G[..., 1 : 1 + len(current)] + np.cross(
                n[..., None], G[..., 1 + len(current) :], axis=1
            )
        if len(potential):
            _, G = regional_traces(
                table,
                geometry,
                int(trial["lower_interface_order"]),
                logarithmic=bool(trial["lower_interface_logarithmic"]),
                shared_footprints=bool(trial["lower_interface_shared_footprints"]),
                radial_intervals=int(trial["lower_interface_intervals"]),
                longitude_degree=int(trial["lower_interface_longitude_degree"]),
                hermite_traces=bool(trial["lower_interface_hermite_traces"]),
                closed_log_remainder=bool(trial.get("lower_closed_log_remainder", False)),
                closed_knots=trial.get("lower_closed_knots", ()),
                closed_spline_coefficients=trial.get("lower_closed_spline_coefficients"),
            )
            K[..., potential] = np.cross(n[..., None], G @ amplitudes, axis=1)
            table = dict(table, potential_gradient=G)
        yield chart, q, dual, n, W, table, K


def main():
    """Resume checkpointed lower borders or upper factors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--stage", choices=("lower", "upper"), required=True)
    parser.add_argument("--lower-rule", type=int, nargs=4, default=[128, 48, 192, 6])
    parser.add_argument("--upper-rule", type=int, nargs=3, default=[96, 128, 32])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--batches", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    prepared = json.loads(args.preparation.read_text())
    arrays = args.preparation.with_suffix(".npz")
    if digest(arrays) != prepared["arrays_sha256"]:
        raise ValueError("Changed prepared coordinates.")
    geometry_path = Path(prepared["geometry"])
    if digest(geometry_path) != prepared["provenance"][str(geometry_path)]:
        raise ValueError("Changed prepared geometry.")
    geometry = load_tube_geometry(geometry_path)
    with np.load(arrays) as z:
        added = np.r_[z["added_current"], z["added_lower_potential"]]
        h = {k: z[k] for k in z.files if k != "retained" and not k.startswith("added_")}
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[1]
    base = h["coordinates"].shape[1]
    count = h["current_amplitudes"].shape[1]
    cap = 2 * h["cap_coordinates"].shape[1]
    upper_indices = np.r_[
        np.arange(lower, first + base), np.arange(first + count - cap, first + count)
    ]
    paths = [
        args.preparation,
        arrays,
        geometry_path,
        Path(__file__),
        *(
            Path(fn.__code__.co_filename)
            for fn in (
                lower_cross_work,
                sheet_current_potentials,
                regional_traces,
                upper_current_fields,
                upper_work_factor,
                chart_quadrature,
                boundary_electric,
                splines,
            )
        ),
    ]
    signature = dict(
        provenance={str(p): digest(p) for p in paths},
        lower_rule=args.lower_rule,
        upper_rule=args.upper_rule,
        batch_size=args.batch_size,
    )
    args.output.mkdir(exist_ok=True)
    manifest = args.output / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError("Changed numerical preparation inputs.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = perf_counter()
    if args.stage == "lower":
        batches = (
            args.batches
            if args.batches is not None
            else range((len(added) + args.batch_size - 1) // args.batch_size)
        )
        for index in batches:
            path = args.output / f"lower-{index:03d}.npz"
            if path.exists():
                if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                    raise ValueError("Changed lower work checkpoint.")
                continue
            columns = added[index * args.batch_size : (index + 1) * args.batch_size]
            if not len(columns):
                raise ValueError("Requested lower batch is outside the new coordinates.")
            forward, reverse = lower_cross_work(
                h,
                geometry,
                lower_added_samples(h, geometry, columns, args.lower_rule),
                args.lower_rule,
            )
            np.testing.assert_allclose(
                forward[columns],
                reverse[columns].T,
                rtol=1e-8,
                atol=1e-12 * np.max(abs(forward[columns])),
            )
            np.savez_compressed(path, indices=columns, forward=forward, reverse=reverse)
            path.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(path))) + "\n")
            print("Lower border", index, len(columns), perf_counter() - started, flush=True)
    else:
        order, nv, source_order = args.upper_rule
        table = chart_quadrature(
            geometry, "upper", order=order, longitudes=nv, coordinate="endpoint_mu"
        )
        _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
        field = igrf_snapshot()

        def evaluate(index):
            path = args.output / f"upper-{index:03d}.npy"
            if path.exists():
                if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                    raise ValueError("Changed upper factor checkpoint.")
                return
            local = {k: v[membership == index] for k, v in table.items()}
            B = np.concatenate(
                (
                    potential_boundary_modes(
                        trial, geometry, local, trial["projection"], lower=False
                    ),
                    upper_current_fields(
                        geometry,
                        local,
                        h,
                        order=source_order,
                        cap_longitude_degree=int(h["cap_longitude_degree"]),
                    ),
                ),
                axis=-1,
            )
            B = B[..., upper_indices - lower]
            n = local["points"] / OUTER
            B0 = field(local["points"])[0]
            magnitude = np.linalg.norm(B0, axis=1)
            rate = (
                MAGNETIC_SCALE_T
                * magnitude
                / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
                / REFERENCE_RADIUS_M
            )
            g, _, drive = boundary_electric(field, local["points"], B)
            F, d = upper_work_factor(n, B0 / magnitude[:, None], rate, local["weights"], g, drive)
            np.save(path, np.column_stack((F, d)))
            path.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(path))) + "\n")

        batches = args.batches if args.batches is not None else list(range(nv))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, len(batches), args.workers):
                for index, _ in zip(
                    batches[start : start + args.workers],
                    pool.map(evaluate, batches[start : start + args.workers]),
                    strict=True,
                ):
                    print("Upper factor", index, perf_counter() - started, flush=True)
        index_path = args.output / "upper-indices.npz"
        if index_path.exists():
            with np.load(index_path) as saved:
                np.testing.assert_array_equal(saved["indices"], upper_indices)
        else:
            np.savez_compressed(index_path, indices=upper_indices)
    for path, expected in signature["provenance"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed active numerical source: {path}")


if __name__ == "__main__":
    main()
