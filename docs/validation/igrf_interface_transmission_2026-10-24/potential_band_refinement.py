"""Extend potential longitudes without changing FACs or load laws.

By default retain the complete native radial and interface space at
each new longitude order. Optional --radial-degree instead adds only
closed-leg q^2(1-q)^2 P_l(2q-1) F_m(v), for a targeted diagnostic.
Both embed every old scalar exactly and leave all amplitudes free.

The inherited matrix is only a preconditioner. Save the embedded
parent state, then use potential_band_audit.py for the coupled seed
and complete physical-work audit. Do not solve the approximate matrix
as though it were the final equations. No observed voltage, field
fit, regularization or magnetic energy is imported.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import lower_source_rings
from closed_hodge_check import CHARTS, dual_vectors, meridian
from lower_work_fields import digest
from numpy.polynomial.legendre import legder, legval, legvander
from potential_refinement import added_lower_load, lower_fourier_rows, refine_longitude_trial
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor
from steady_check import INNER, read_steady


def extend_potential_band(h, longitude_degree, radial_degree=None):
    """Embed old scalars; add the full band or specified bubbles."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    old_m = int(trial["lower_interface_longitude_degree"])
    p, intervals = int(trial["lower_interface_order"]), int(trial["lower_interface_intervals"])
    if longitude_degree <= old_m or (
        radial_degree is not None and not 0 <= radial_degree <= p - 4
    ):
        raise ValueError("Add longitudes with radial bubbles representable by the native splines.")
    if int(trial["lower_potential_degree"]) or "lower_potential_harmonics" in trial:
        raise ValueError("This diagnostic uses regional-only lower potentials.")
    old = trial["lower_interface_coordinates"]
    lower, size = int(trial["upper_interface_start"]), len(h["steady"])
    if old.shape[1] != lower:
        raise ValueError("The saved lower coordinates must specify all regional amplitudes.")
    if radial_degree is None:
        fine, raw_rows = refine_longitude_trial(trial, longitude_degree)
        count = len(raw_rows)
        kept = np.r_[np.arange(lower), np.arange(lower, size) + count]
        state = np.zeros(size + count)
        state[kept] = h["steady"]
        return (
            dict(h, **{"trial_" + k: v for k, v in fine.items()}, steady=state),
            kept,
            lower + np.arange(count),
        )
    gauge = bool(
        trial["lower_interface_hermite_traces"] and trial["lower_interface_shared_footprints"]
    )
    width = 2 * longitude_degree + 1
    rows = (len(old) + gauge) // (2 * old_m + 1) * width - gauge
    count = 4 * (longitude_degree - old_m) * (radial_degree + 1)
    coordinates = np.zeros((rows, lower + count))
    fine = dict(
        trial,
        lower_interface_longitude_degree=np.array(longitude_degree),
        lower_interface_coordinates=coordinates,
        projection=np.zeros((len(trial["projection"]), rows)),
        upper_interface_start=np.array(lower + count),
    )
    embedding = lower_fourier_rows(fine, old_m)
    coordinates[embedding, :lower] = old
    fine["projection"][:, embedding] = trial["projection"]

    knots = np.r_[np.zeros(p), np.linspace(0, 1, intervals + 1), np.ones(p)]
    spline = BSpline(knots, np.eye(intervals + p), p)
    q = np.array([np.mean(knots[i + 1 : i + p + 1]) for i in range(intervals + p)])[2:-2]
    values = (q * q * (1 - q) ** 2)[:, None] * legvander(2 * q - 1, radial_degree)
    coefficients = np.linalg.solve(spline(q)[:, 2:-2], values)
    radial_count = len(coefficients)
    modes = np.arange(2 * old_m + 1, width)
    column = lower
    for leg in (0, 1):
        for degree in range(radial_degree + 1):
            for mode in modes:
                raw = (leg * radial_count + np.arange(radial_count)) * width + mode
                coordinates[raw, column] = coefficients[:, degree]
                column += 1
    kept = np.r_[np.arange(lower), np.arange(lower, size) + count]
    added = lower + np.arange(count)
    state = np.zeros(size + count)
    state[kept] = h["steady"]
    result = dict(h, **{"trial_" + k: v for k, v in fine.items()}, steady=state)
    return result, kept, added


def band_gradients(table, first_order, last_order, radial_degree):
    """Analytic gradients of the same native polynomial enrichment."""
    orders = np.arange(first_order, last_order + 1)
    count = 4 * len(orders) * (radial_degree + 1)
    result = np.zeros((len(table["points"]), 3, count))
    take = table["region"] == 0
    if not np.any(take):
        return result
    a, v = table["labels"][take, :2].T
    q, dq = meridian(a, "closed")
    phase = v[:, None] * orders
    F = np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape(len(v), -1)
    Fv = np.stack((-orders * np.sin(phase), orders * np.cos(phase)), axis=-1).reshape(len(v), -1)
    P = legvander(2 * q - 1, radial_degree)
    dP = 2 * legval(2 * q - 1, legder(np.eye(radial_degree + 1))).T
    f = (q * q * (1 - q) ** 2)[:, None] * P
    df = (2 * q * (1 - q) * (1 - 2 * q))[:, None] * P + (q * q * (1 - q) ** 2)[:, None] * dP
    da = (dq[:, None, None] * df[:, :, None] * F[:, None]).reshape(len(v), -1)
    dv = (f[:, :, None] * Fv[:, None]).reshape(len(v), -1)
    dual = dual_vectors(table["surface_jacobian"][take])[0]
    gradient = dual[:, 0, :, None] * da[:, None] + dual[:, 1, :, None] * dv[:, None]
    for leg in (0, 1):
        result[take, :, leg * gradient.shape[-1] : (leg + 1) * gradient.shape[-1]] = (
            gradient * (table["leg"][take] == leg)[:, None, None]
        )
    return result


def main():
    """Checkpoint both Hall directions for a coupled work correction."""
    from sheet_source_work import lower_cross_work

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--preconditioner", type=Path, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument(
        "--radial-degree",
        type=int,
        help="Targeted closed polynomial bubbles only; omit for the complete native band.",
    )
    parser.add_argument("--rule", nargs=4, type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    if (
        min(args.rule) < 2
        or args.rule[1] < args.longitude_degree
        or args.rule[2] <= 2 * args.rule[1]
    ):
        parser.error("Resolve the new Fourier band and its work quadrature.")
    h, geometry, parent = read_steady(args.steady)
    old, _, operator = read_steady(args.preconditioner)
    if set(h) != set(old) or parent["geometry"] != operator["geometry"]:
        parser.error("Use a preconditioner in the same geometry and physical coordinates.")
    for key in h:
        if key != "steady":
            np.testing.assert_array_equal(h[key], old[key], err_msg=key)
    fine, kept, added = extend_potential_band(h, args.longitude_degree, args.radial_degree)
    trial = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    first_order = int(h["trial_lower_interface_longitude_degree"]) + 1
    if args.radial_degree is None:
        retained = lower_fourier_rows(trial, first_order - 1)
        raw_rows = np.setdiff1d(np.arange(len(trial["lower_interface_coordinates"])), retained)
        # One Fourier order per checkpoint bounds working memory.
        # This batches linear algebra, not the physical coupled solve.
        batches = []
        for m in range(first_order, args.longitude_degree + 1):
            rows = np.setdiff1d(lower_fourier_rows(trial, m), lower_fourier_rows(trial, m - 1))
            batches.append((f"m{m}", np.flatnonzero(np.isin(raw_rows, rows))))
    else:
        batches = [("bubbles", np.arange(len(added)))]
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.preconditioner,
        args.preconditioner.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(lower_cross_work.__code__.co_filename),
        Path(lower_source_rings.__code__.co_filename),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("src/pynamit/simulation/electrodynamics/ionospheric_closure.py"),
        Path(__file__).with_name("closed_hodge_check.py"),
        Path(__file__).with_name("potential_refinement.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("steady_spatial_check.py"),
        Path(__file__).with_name("volume_sources.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    provenance = {str(p): digest(p) for p in paths}
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    signature = dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed assembly inputs; use a new checkpoint directory.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoint directory.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")

    started = perf_counter()

    def samples(columns):
        for chart in CHARTS:
            for _, _, q, dual, W, table in lower_source_rings(
                trial, geometry, chart, args.rule[0], args.rule[2], args.rule[3]
            ):
                n = table["points"] / INNER
                if args.radial_degree is None:
                    K = added_lower_load(trial, geometry, table, raw_rows[columns])
                else:
                    G = band_gradients(
                        table, first_order, args.longitude_degree, args.radial_degree
                    )
                    K = np.cross(n[..., None], G[..., columns], axis=1)
                yield chart, q, dual, n, W, table, K
            print(
                "Integrated potential band",
                chart,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )

    checkpoint = parts / "work.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            forward, reverse = saved["forward"], saved["reverse"]
    else:
        forward = np.empty((len(fine["steady"]), len(added)))
        reverse = np.empty_like(forward)
        print("Added potential coordinates", len(added), "batches", len(batches), flush=True)
        for label, columns in batches:
            part = parts / f"work-{label}.npz"
            if part.exists():
                with np.load(part) as saved:
                    np.testing.assert_array_equal(saved["columns"], columns)
                    forward[:, columns], reverse[:, columns] = saved["forward"], saved["reverse"]
            else:
                a, b = lower_cross_work(fine, geometry, samples(columns), args.rule)
                pending = part.with_suffix(".pending.npz")
                np.savez_compressed(pending, columns=columns, forward=a, reverse=b)
                pending.replace(part)
                forward[:, columns], reverse[:, columns] = a, b
            print(
                "Saved potential work",
                label,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
        pending = checkpoint.with_suffix(".pending.npz")
        np.savez_compressed(pending, forward=forward, reverse=reverse)
        pending.replace(checkpoint)
    block = forward[added]
    reciprocity = np.linalg.norm(block - reverse[added].T) / np.linalg.norm(block)
    np.testing.assert_allclose(block, reverse[added].T, rtol=1e-9, atol=1e-12 * np.max(abs(block)))
    count = len(fine["steady"])
    D, f = np.zeros((count, count)), np.zeros(count)
    with np.load(args.preconditioner) as saved:
        D[np.ix_(kept, kept)], f[kept] = saved["D"], saved["f"]
    D[:, added], D[np.ix_(added, kept)] = forward, reverse[kept].T
    scale = np.sqrt(np.diag(D))
    cho_factor((D + D.T) / (2 * scale[:, None] * scale[None]))
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed numerical input: {p}")
    np.savez_compressed(args.output, **fine, D=D, f=f)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        complete_work_reassembly=False,
        requires_complete_work_refinement=True,
        sha256=digest(args.output),
        geometry=parent["geometry"],
        options=signature["options"],
        provenance=provenance,
        added_coordinates=len(added),
        reciprocity_relative=float(reciprocity),
        initial_state="Exact parent embedding, not a new steady solution.",
        elapsed_seconds=perf_counter() - started,
        work_sha256=digest(checkpoint),
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Saved coupled preconditioner and parent embedding", args.output, len(added), flush=True)


if __name__ == "__main__":
    main()
