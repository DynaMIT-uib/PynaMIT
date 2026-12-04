"""Measure whether the saved scalar trial is needlessly fine.

Fit the free scalar or the actual total magnetic-potential trace in
nested spline spaces, keeping every FAC, sheet and longitude mode.
The total-trace option tests whether absorbing the known current-tied
part into a coarser scalar could help; it changes no current amplitude.
Then measure changes to physical electric fields and circulations on
the unchanged validation paths. A coefficient fit is not an equilibrium
or dynamic solve. Its errors must be small before any coupled coarser
trial can be considered, and that trial must be re-solved and checked.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import CHARTS, UNIT, hodge_fields, meridian
from experiments.igrf.surface_scalar import splines
from magnetic_fields import read_arrays
from scipy.linalg import lstsq, solve
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import INNER, OUTER, igrf_snapshot
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def nested_scalar_fit(coefficients, intervals, coarse_intervals, degree, charts):
    """Fit coefficients after exact nested-spline prolongation.

    This diagnostic uses an ordinary full-rank least-squares fit, not
    a magnetic-energy projection. It keeps the poles and shared chart
    nodes. Values and derivatives of the prolongation are independently
    checked; physical field/path errors decide whether it is useful.
    """
    if intervals % coarse_intervals:
        raise ValueError("Coarse knots must be nested in the saved scalar grid.")
    fine, coarse = splines(intervals, degree), splines(coarse_intervals, degree)
    n, nc = len(fine.c), len(coarse.c)
    greville = np.array([np.mean(fine.t[i + 1 : i + degree + 1]) for i in range(n)])
    local = solve(fine(greville), coarse(greville))
    E = np.zeros((charts * (n - 1) + 1, charts * (nc - 1) + 1))
    for patch in range(charts):
        rows, columns = patch * (n - 1) + np.arange(n), patch * (nc - 1) + np.arange(nc)
        E[np.ix_(rows, columns)] = local[::-1, ::-1] if patch < charts // 2 else local
    coarse_values = np.zeros((E.shape[1], *coefficients.shape[1:]))
    coarse_values[[0, -1]] = coefficients[[0, -1]]
    rhs = (coefficients - np.einsum("ij,j...->i...", E, coarse_values)).reshape(len(E), -1)
    interior, _, rank, _ = lstsq(E[:, 1:-1], rhs, lapack_driver="gelsy")
    if rank != E.shape[1] - 2:
        raise ArithmeticError("The nested scalar fit must retain every coarse direction.")
    coarse_values[1:-1] = interior.reshape(coarse_values[1:-1].shape)
    prolonged = np.einsum("ij,j...->i...", E, coarse_values)
    q = np.linspace(0, 1, 301)
    identity_errors = [
        float(
            np.linalg.norm(fine(q, nu=d) @ local - coarse(q, nu=d))
            / np.linalg.norm(coarse(q, nu=d))
        )
        for d in (0, 1)
    ]
    return coarse_values, prolonged - coefficients, identity_errors


def main():
    """Observe scalar errors without changing the saved solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--intervals", type=int, nargs="+", required=True)
    parser.add_argument(
        "--quantity",
        choices=("free_scalar", "total_potential"),
        default="free_scalar",
        help="Fit free coordinates, or the actual lower jump / upper scalar trace.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    provenance = {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    path_report = json.loads(args.checks.read_text())
    path_arrays = args.checks.with_suffix(".npz")
    provenance[str(args.checks)] = hashlib.sha256(args.checks.read_bytes()).hexdigest()
    provenance[str(path_arrays)] = hashlib.sha256(path_arrays.read_bytes()).hexdigest()
    if provenance[str(path_arrays)] != path_report["fields_sha256"]:
        parser.error("Changed saved path fields.")
    with np.load(path_arrays) as archive:
        paths = dict(archive)
    if path_report["state_sha256"] != report["sha256"]:
        parser.error("The paths must observe the same solved state.")
    for path in (
        Path(__file__),
        Path(hodge_fields.__code__.co_filename),
        Path(boundary_electric.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    projected, errors, identity, coefficient_errors, rules = {}, {}, {}, {}, {}
    for name, charts in (("lower", CHARTS), ("upper", UPPER_CHARTS)):
        k, m, p = report["options"][name + "_scalar"]
        old = saved[name + "_scalar"]
        if args.quantity == "total_potential":
            ks, ms, _, _, ps = report["options"][name + "_source"]
            if (ks, ps) != (k, p) or ms < m:
                parser.error(
                    "Exact scalar/source addition requires matching knots/degree and sufficient source Fourier order."
                )
            # Lower chi=psi_DF+chi_free, upper U=psi_DF-chi_free.
            # Embed cosine/sine blocks separately, not by array padding.
            total = saved[name + "_source"][..., 1:].copy()
            sign = 1 if name == "lower" else -1
            total[:, : m + 1] += sign * old[:, : m + 1]
            total[:, ms + 1 : ms + 1 + m] += sign * old[:, m + 1 :]
            old, m = total, ms
        rules[name] = (k, m, p)
        changes = []
        identity[name], coefficient_errors[name] = [], []
        for intervals in args.intervals:
            value, difference, checks = nested_scalar_fit(old, k, intervals, p, len(charts))
            projected[name + "_" + str(intervals)] = value
            changes.append(difference)
            identity[name].append(checks)
            coefficient_errors[name].append(
                float(np.linalg.norm(difference) / np.linalg.norm(old))
            )
        errors[name] = np.concatenate(changes, axis=-1)
    prefixes = sorted(
        {
            key.removesuffix("points")
            for key in paths
            if key.endswith("points") and "upper_" not in key
        }
    )
    field, rows = igrf_snapshot(), []
    for prefix in prefixes:
        incidence = paths[prefix + "incidence"]
        for upper in (False, True):
            name, radius = ("upper", OUTER) if upper else ("lower", INNER)
            start = prefix + ("upper_" if upper else "")
            table = {
                key: paths[start + key]
                for key in ("points", "labels", "region", "leg", "surface_jacobian")
            }
            tangent, electric = paths[start + "tangent"], paths[start + "electric"]
            k, m, p = rules[name]
            difference = errors[name]
            _, _, current = hodge_fields(
                np.concatenate((np.zeros_like(difference), difference), axis=-1),
                table,
                k,
                m,
                degree=p,
                charts=UPPER_CHARTS if upper else CHARTS,
                coordinate=upper_meridian if upper else meridian,
                radius=radius,
            )
            if upper:
                if args.quantity == "total_potential":
                    current = -current  # g=-grad(psi_CF)-n cross grad(U).
                magnetic = np.cross(table["points"][..., None] / radius, current, axis=1)
                _, change, _ = boundary_electric(field, table["points"], magnetic)
                selected = paths[prefix + "region"] == 1
                loops = incidence[selected]
                loops = loops[:, np.all(incidence[~selected] == 0, axis=0)]
            else:
                _, change, _ = boundary_electric(
                    field, table["points"], current, sheet_current=current
                )
                loops = incidence
            dl = np.linalg.norm(tangent, axis=1)
            voltage = np.einsum("pcf,pc->pf", change, tangent)
            rows.append(
                dict(
                    path=prefix,
                    boundary=name,
                    circulation_change_V=(UNIT * loops.T @ voltage).tolist(),
                    electric_relative_rms=(
                        np.sqrt(
                            np.einsum("pcf,pcf,p->f", change, change, dl)
                            / np.einsum("pc,pc,p->", electric, electric, dl)
                        )
                    ).tolist(),
                    maximum_electric_change_audit=np.max(
                        np.linalg.norm(change, axis=1), axis=0
                    ).tolist(),
                )
            )
        print("Observed scalar-space control", prefix, flush=True)
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed scalar-space input: " + path)
    np.savez_compressed(args.output.with_suffix(".npz"), **projected)
    result = dict(
        scope=__doc__,
        intervals=args.intervals,
        quantity=args.quantity,
        scalar_rules=rules,
        state_sha256=report["sha256"],
        provenance=provenance,
        coefficient_relative=coefficient_errors,
        prolongation_value_gradient_relative=identity,
        paths=rows,
        coupled_solve=False,
        full_model_accepted=False,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name in ("lower", "upper"):
        circulation = np.concatenate(
            [row["circulation_change_V"] for row in rows if row["boundary"] == name]
        )
        print(name, "maximum circulation change V", np.max(abs(circulation), axis=0), flush=True)


if __name__ == "__main__":
    main()
