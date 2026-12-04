"""Measure sensitivity to independently observed work errors.

For each fixed-state check, form r=(observed work)-(assembled work)
in its tested rows and solve D delta_x=-r with every unknown free.
Other rows have zero imposed perturbation, NOT certified zero error.
Observe the response with direct Green fields on the original worst
closed ribbon. This is a linear sensitivity diagnostic, not a corrected
equilibrium: the independently integrated operator is not reassembled.
No equation, source family, regularization or boundary law is changed.
Upper-closure reports instead supply consecutive quadrature differences
on the SAME physical state. These isolate integration sensitivity,
without assuming the inherited assembly is wrong or more accurate.
Complete work reports supply the remaining physical residual directly;
their response measures unfinished iteration, not a spatial error.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from check_blas_concurrency import verify_worker_environment
from lower_work_fields import digest
from patch_grid import patch_grid
from scipy.linalg import lu_factor, lu_solve
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady


def upper_rule_differences(report, h, state_hash):
    """Embed upper-potential quadrature differences in all rows."""
    if not report["complete"] or report["reference_sha256"] != state_hash:
        raise ValueError("Use completed upper work on the identical physical state.")
    checks = report["work"]
    if len(checks) < 2:
        raise ValueError("Compare at least two upper quadrature rules.")
    lower = int(h["trial_upper_interface_start"])
    count = h["trial_upper_potential_coordinates"].shape[-1]
    residuals, cases = [], []
    for a, b in zip(checks[:-1], checks[1:], strict=True):
        before, after = np.asarray(a["moments"]), np.asarray(b["moments"])
        if before.shape != (count,) or after.shape != (count,):
            raise ValueError("Upper work must retain every upper-potential coordinate.")
        residual = np.zeros(len(h["steady"]))
        residual[lower : lower + count] = after - before
        residuals.append(residual)
        cases.append(
            dict(
                family="upper_potential",
                from_rule=[a[k] for k in ("order", "longitudes", "source_order")],
                to_rule=[b[k] for k in ("order", "longitudes", "source_order")],
            )
        )
    return residuals, cases


def main():
    """Propagate measured row errors, without replacing any solution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-checks", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--preconditioner",
        type=Path,
        help="Approximate response operator in identical coordinates when the state has no matrix.",
    )
    path = parser.add_mutually_exclusive_group(required=True)
    path.add_argument("--spatial-check", type=Path, help="Reuse the saved worst-ribbon geometry.")
    path.add_argument(
        "--longitude", type=float, help="Observe a fresh closed ribbon at this longitude."
    )
    parser.add_argument("--apex-bounds", type=float, nargs=2, default=[1.425, 1.4875])
    parser.add_argument("--edge", type=int, choices=range(4), default=3)
    parser.add_argument("--perimeter-order", type=int, default=12)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument(
        "--split-current-families",
        action="store_true",
        help="Separate regular/logarithmic current rows and, when audited, lower-potential rows.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    reports = [json.loads(p.read_text()) for p in args.work_checks]
    steady = Path(reports[0]["options"]["steady"])
    h, geometry, parent = read_steady(steady)
    paths = [steady, steady.with_suffix(".json"), Path(__file__), *args.work_checks]
    matrix = args.preconditioner or steady
    if args.preconditioner:
        other, _, original = read_steady(matrix)
        if set(h) != set(other) or (
            parent["provenance"][parent["geometry"]]
            != original["provenance"][original["geometry"]]
        ):
            parser.error("The response operator must use identical physical coordinates.")
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(h[key], other[key], err_msg=key)
        paths += [matrix, matrix.with_suffix(".json")]
    with np.load(matrix) as saved:
        D, f = saved["D"], saved["f"]
    residuals, cases = [], []
    for i, (path, report) in enumerate(zip(args.work_checks, reports, strict=True)):
        if "work" in report:
            if args.split_current_families:
                parser.error("Upper quadrature differences have no lower-current row split.")
            columns, labels = upper_rule_differences(report, h, parent["sha256"])
            residuals.extend(columns)
            cases.extend(dict(work_check=str(path), **label) for label in labels)
            continue
        if report["steady_sha256"] != parent["sha256"]:
            parser.error("All work checks must use the same solved state.")
        path = path.with_suffix(".npz")
        if report.get("complete_work_action", False):
            if args.split_current_families:
                parser.error("Keep the complete remaining work residual coupled.")
            if digest(path) != report["sha256"]:
                parser.error("Changed complete physical-work arrays.")
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["state"], h["steady"])
                residuals.append(saved["work"])
            paths.append(path)
            cases.append(
                dict(work_check=str(args.work_checks[i]), family="remaining_complete_work")
            )
            continue
        if digest(path) != report["arrays_sha256"]:
            parser.error("Changed independent work arrays.")
        paths.append(path)
        with np.load(path) as saved:
            tested = saved["tested"]
            remainder = saved["moments"] - saved["assembled"]
            families = ("regular", "logarithmic") if args.split_current_families else ("all",)
            if args.split_current_families:
                logarithmic = saved["logarithmic"][tested - saved["current_indices"][0]]
            columns = []
            for family in families:
                selected = (
                    np.ones(len(tested), dtype=bool)
                    if family == "all"
                    else logarithmic
                    if family == "logarithmic"
                    else ~logarithmic
                )
                column = np.zeros(len(h["steady"]))
                column[tested[selected]] = remainder[selected]
                columns.append(column)
                cases.append(dict(work_check=str(args.work_checks[i]), family=family))
            if "lower_potential_work" in saved:
                n = len(saved["lower_potential_work"])
                potential = saved["lower_potential_work"] - (D[:n] @ h["steady"] + f[:n])
                if args.split_current_families:
                    columns.append(np.r_[potential, np.zeros(len(h["steady"]) - n)])
                    cases.append(
                        dict(work_check=str(args.work_checks[i]), family="lower_potential")
                    )
                else:
                    columns[0][:n] = potential
            residuals.extend(columns)
    residuals = np.column_stack(residuals)
    scale = np.sqrt(np.diag(D))
    factor = lu_factor(D / scale[:, None] / scale[None, :])
    response = lu_solve(factor, -residuals / scale[:, None]) / scale[:, None]
    defect = (D @ response + residuals) / scale[:, None]
    relative_residual = np.linalg.norm(defect, axis=0) / np.linalg.norm(
        residuals / scale[:, None], axis=0
    )
    response_work = np.einsum("ij,ij->j", response, D @ response)
    if np.any(response_work < 0):
        raise ArithmeticError("Negative response dissipation; do not clip its norm.")
    norm = np.sqrt(response_work / (h["steady"] @ D @ h["steady"]))
    del D, factor
    print("Work sensitivity solved", relative_residual.tolist(), norm.tolist(), flush=True)
    footpoints, fields, observations = {}, {}, []
    field, unit = igrf_snapshot(), MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    if args.spatial_check is not None:
        spatial = json.loads(args.spatial_check.read_text())
        state_file = args.spatial_check.with_suffix(".npz")
        if (
            not spatial["complete"]
            or spatial["reference_sha256"] != parent["sha256"]
            or digest(state_file) != spatial["states_sha256"]
        ):
            parser.error("Use complete physical observations of this unchanged state.")
        paths += [args.spatial_check, state_file]
        with np.load(state_file) as saved:
            selected = np.flatnonzero(np.all(saved["states"] == h["steady"][:, None], axis=0))
        if len(selected) != 1:
            parser.error("Identify one exact saved physical state.")
        case = spatial["cases"][int(selected[0])]
        worst = max(
            (r for r in spatial["ribbons"] if r["case"] == case and r["region"] == "closed"),
            key=lambda r: abs(r["ribbon_defect_V"]),
        )
        for strip in spatial["strips"]:
            if strip["longitude"] != worst["longitude"]:
                continue
            path = Path(strip["field_file"])
            if digest(path) != strip["field_sha256"]:
                parser.error("Changed physical ribbon samples.")
            paths.append(path)
            with np.load(path) as saved:
                patches = [r["apex_bounds"] for r in strip["rows"] if r["case"] == case]
                patch = patches.index(worst["apex_bounds"])
                mask = saved["incidence"][:, patch] != 0
                a, v = saved["labels"][:, :2].T
                sides = (
                    v == v[mask].min(),
                    v == v[mask].max(),
                    a == a[mask].min(),
                    a == a[mask].max(),
                )
                mask &= sides[worst["side"]]
                table = {
                    k: saved[k][mask]
                    for k in ("points", "labels", "region", "leg", "surface_jacobian")
                }
                dl = saved["tangent"][mask] * saved["incidence"][mask, patch, None]
            observations.append((strip["leg"], table, dl))
        amplitudes = response
    else:
        # Re-evaluate the original state AND its response on identical
        # physical paths. No rounded Schur state substitutes for it.
        native = np.arange(1, int(h["trial_lower_interface_intervals"])) / int(
            h["trial_lower_interface_intervals"]
        )
        knots = (
            np.union1d(native, h.get("trial_lower_closed_knots", [])),
            np.union1d(native, h.get("trial_lower_cap_knots", ())),
        )
        for leg in (0, 1):
            table, dl, signs, _ = patch_grid(
                geometry,
                leg,
                args.apex_bounds,
                [args.longitude - np.pi / 48, args.longitude + np.pi / 48],
                knots,
                order=args.perimeter_order,
            )
            a, v = table["labels"][:, :2].T
            mask = (v == v.min(), v == v.max(), a == a.min(), a == a.max())[args.edge]
            observations.append(
                (leg, {k: x[mask] for k, x in table.items()}, (dl * signs[:, :1])[mask])
            )
        amplitudes = np.column_stack((h["steady"], response))
        worst = dict(longitude=args.longitude, side=args.edge, apex_bounds=args.apex_bounds)
        paths += [Path(parent["geometry"]), Path(patch_grid.__code__.co_filename)]
    for leg, table, dl in observations:
        _, electric, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=args.source_order,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=amplitudes,
        )
        footpoints[leg] = unit * np.einsum("pcf,pc->f", electric, dl)
        fields.update({f"leg{leg}_" + k: x for k, x in table.items()})
        fields[f"leg{leg}_tangent"] = dl
        fields[f"leg{leg}_electric"] = electric
        print("Observed work sensitivity on leg", leg, flush=True)
    change = footpoints[0] - footpoints[1]
    if args.longitude is not None:
        worst["ribbon_defect_V"], change = float(change[0]), change[1:]
    np.savez_compressed(
        args.output.with_suffix(".npz"), response=response, residuals=residuals, **fields
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        reference_sha256=parent["sha256"],
        work_checks=[str(p) for p in args.work_checks],
        response_operator=str(matrix),
        response_cases=cases,
        source_order=args.source_order,
        perimeter_order=args.perimeter_order if args.longitude is not None else None,
        linear_solve_relative_residual=relative_residual.tolist(),
        relative_dissipation_norm=norm.tolist(),
        original_ribbon=worst,
        ribbon_change_V=change.tolist(),
        linear_prediction_V=(worst["ribbon_defect_V"] + change).tolist(),
        provenance={str(p): digest(p) for p in paths},
        responses_sha256=digest(args.output.with_suffix(".npz")),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Ribbon sensitivity (V)", change.tolist(), flush=True)


if __name__ == "__main__":
    main()
