"""Fixed-space integration convergence of the steady IGRF reference.

Compare re-solved states, not merely evaluations of an old state.
Use the fine symmetric work form as a norm; also retain
individual field/current probes, finite-patch balances and their
independent diagnostic quadrature uncertainty. Neither this norm nor
these steady checks are the magnetic energy of a dynamic trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, solve_triangular
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_position
from scripts.tools.check_igrf_mapping import igrf_snapshot


def work_changes(coarse, fine):
    """Measure state, operator and forcing changes in the work norm."""
    A, rhs, x = (fine[k] for k in ("A", "rhs", "state"))
    L = cholesky((A + A.T) / 2, lower=True)
    dx = x - coarse["state"]
    dual_rhs = solve_triangular(L, rhs, lower=True)
    difference = solve_triangular(L, A - coarse["A"], lower=True)
    difference = solve_triangular(L, difference.T, lower=True).T
    return dict(
        relative_state_work_norm=float(np.linalg.norm(L.T @ dx) / np.linalg.norm(L.T @ x)),
        work_normalized_operator_change=float(np.linalg.norm(difference, ord=2)),
        relative_forcing_dual_norm=float(
            np.linalg.norm(solve_triangular(L, rhs - coarse["rhs"], lower=True))
            / np.linalg.norm(dual_rhs)
        ),
        coarse_state_residual_on_fine_work=float(
            np.linalg.norm(solve_triangular(L, A @ coarse["state"] - rhs, lower=True))
            / np.linalg.norm(dual_rhs)
        ),
    )


def probe_changes(coarse, fine):
    """Compare matching electric and current observations."""
    keys = ("region", "leg", "lower", "angle", "longitude")
    if [tuple(r[k] for k in keys) for r in coarse] != [tuple(r[k] for k in keys) for r in fine]:
        raise ValueError("Field comparisons require the same observation labels and geometry.")
    result = {}
    for name in ("electric", "current"):
        a, b = (np.array([r[name] for r in rows]) for rows in (coarse, fine))
        result[name] = dict(
            relative_aggregate=float(np.linalg.norm(b - a) / np.linalg.norm(b)),
            maximum_relative_pointwise=float(
                np.max(np.linalg.norm(b - a, axis=1) / np.linalg.norm(b, axis=1))
            ),
        )
    return result


def patch_checks(rows):
    """Separate current defects from perimeter-quadrature error."""
    orders = sorted({r["order"] for r in rows})
    if len(orders) < 2:
        raise ValueError("At least two diagnostic perimeter orders are required.")
    if any(r["normalized_current_defect"] is None for r in rows):
        raise ValueError("This driven benchmark requires nonzero-current observations.")
    tables = []
    for order in orders[-2:]:
        tables.append(
            {
                (r["region"], r["leg"], tuple(r["angle_bounds"]), r["longitude"]): np.copysign(
                    r["normalized_current_defect"], r["current_defect"]
                )
                for r in rows
                if r["order"] == order
            }
        )
    low, high = tables
    if low.keys() != high.keys():
        raise ValueError("Patch comparisons require matching nonzero-current observations.")
    return dict(
        patches=[
            dict(
                region=k[0],
                leg=k[1],
                angle_bounds=list(k[2]),
                longitude=k[3],
                signed_defect=float(high[k]),
            )
            for k in sorted(high)
        ],
        maximum_normalized_current_defect=float(max(abs(v) for v in high.values())),
        maximum_diagnostic_quadrature_change=float(max(abs(high[k] - low[k]) for k in high)),
    )


def equatorial_current_residue(field, state, space, *, longitudes=64, step=1e-4):
    """Diagnose the zero-wind lower inverse law at the closed equator.

    At c=h.n=0 let w=n cross h. A nonzero
        N0/SigmaP = E_n + (SigmaH/SigmaP)*E_w
    leaves a 1/c term in the tangential current. This is a diagnostic,
    NOT an imposed bounded-current assumption or removal of modes.

    Phi_u follows from the exact first spline's second derivative:
    u-INNER=(OUTER-INNER)*a^2+O(a^4). The actual apex derivatives give
    E_w=-Phi_v/(w.X_v), E_n=-Phi_u-E_w*(w.X_u). No near-zero Br is
    divided and no sampled electric derivative supplies this limit.
    """
    k, p, m = (space[q] for q in ("intervals", "radial_degree", "longitude_degree"))
    count, width = k + p - 1, 2 * m + 1
    # The closed block is independent of the chosen cap representation.
    C = np.r_[0.0, state[: count * width - 1]].reshape(count, width)
    raw = np.vstack((C[0], C))  # Equal first two raw coefficients.
    knots = np.r_[np.zeros(p + 1), np.arange(1, k) / k, np.ones(p + 1)]
    d2 = BSpline(knots, raw, p)(0, nu=2)
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    F = np.column_stack(
        [np.ones(len(v))] + [f(j * v) for j in range(1, m + 1) for f in (np.cos, np.sin)]
    )
    Fv = np.column_stack(
        [np.zeros(len(v))]
        + [q for j in range(1, m + 1) for q in (-j * np.sin(j * v), j * np.cos(j * v))]
    )
    Phi_u = OUTER / (2 * INNER * (OUTER - INNER)) * (F @ d2)
    Phi_v = Fv @ C[0]
    points = apex_position(field, INNER, v)
    n = points / INNER
    B = field(points)[0]
    h = B / np.linalg.norm(B, axis=1)[:, None]
    w = np.cross(n, h)
    Xu = np.einsum(
        "k,kpc->pc",
        [1, -8, 8, -1],
        np.array([apex_position(field, INNER + q * step, v) for q in (-2, -1, 1, 2)]),
    ) / (12 * step)
    Xv = np.einsum(
        "k,kpc->pc",
        [1, -8, 8, -1],
        np.array([apex_position(field, INNER, v + q * step) for q in (-2, -1, 1, 2)]),
    ) / (12 * step)
    Ew = -Phi_v / np.einsum("pc,pc->p", w, Xv)
    En = -Phi_u - Ew * np.einsum("pc,pc->p", w, Xu)
    # The explicitly declared fixed benchmark conductances, in siemens.
    SigmaP, SigmaH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
    residue = En + (SigmaH / SigmaP) * Ew
    return dict(
        longitude=v.tolist(),
        electric_normal=En.tolist(),
        electric_across_field=Ew.tolist(),
        residue=residue.tolist(),
        relative_rms=float(np.linalg.norm(residue) / np.linalg.norm(np.column_stack((En, Ew)))),
    )


def main():
    """Save the study with checked source and solution hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite validation evidence.")
    reports, data = [], []
    for path in args.reports:
        report = json.loads(path.read_text())
        if hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest() != report["sha256"]:
            parser.error(f"Changed solution evidence: {path}")
        if (
            report["options"]["case"] != "benchmark"
            or report["options"]["geometry_evaluation"] != "traced"
        ):
            parser.error("This study requires the original benchmark on traced geometry.")
        if reports and any(
            report[k] != reports[0][k]
            for k in (
                "space",
                "geometry_sha256",
                "voltage_representation",
                "magnetic_steady_sha256",
            )
        ):
            parser.error(
                "Keep the physical problem, solution space and magnetic comparison fixed."
            )
        reports.append(report)
        with np.load(path.with_suffix(".npz")) as saved:
            data.append({k: saved[k] for k in ("A", "rhs", "state")})
    # Declared before examining this study. These are sampled quadrature
    # accuracy criteria, not tolerances on the physical residual.
    criteria = dict(
        state_work_norm=1e-4,
        operator_work_norm=1e-3,
        sampled_field_relative=1e-3,
        patch_defect_change=1e-4,
        patch_diagnostic_change=1e-5,
    )
    patches = [patch_checks(r["current_patches"]) for r in reports]
    comparisons = []
    for i in range(1, len(reports)):
        old, new = reports[i - 1 : i + 1]
        work = work_changes(data[i - 1], data[i])
        probes = probe_changes(old["probes"], new["probes"])
        before, after = ([r["options"][k] for k in ("order", "longitudes")] for r in (old, new))
        changed = [
            k
            for k, a, b in zip(("cross_field", "longitude"), before, after, strict=True)
            if a != b
        ]
        old_patches, new_patches = (patches[j]["patches"] for j in (i - 1, i))
        identity = ("region", "leg", "angle_bounds", "longitude")
        if [[r[k] for k in identity] for r in old_patches] != [
            [r[k] for k in identity] for r in new_patches
        ]:
            parser.error("Compare the same finite current patches.")
        patch_change = max(
            abs(a["signed_defect"] - b["signed_defect"])
            for a, b in zip(old_patches, new_patches, strict=True)
        )
        passed = (
            len(changed) == 1
            and work["relative_state_work_norm"] < criteria["state_work_norm"]
            and work["work_normalized_operator_change"] < criteria["operator_work_norm"]
            and all(
                p["maximum_relative_pointwise"] < criteria["sampled_field_relative"]
                for p in probes.values()
            )
            and patch_change < criteria["patch_defect_change"]
            and max(patches[j]["maximum_diagnostic_quadrature_change"] for j in (i - 1, i))
            < criteria["patch_diagnostic_change"]
        )
        comparisons.append(
            dict(
                coarse=str(args.reports[i - 1]),
                fine=str(args.reports[i]),
                changed_integrations=changed,
                work=work,
                probes=probes,
                maximum_patch_defect_change=patch_change,
                sampled_quadrature_gate_passed=bool(passed),
            )
        )
    field = igrf_snapshot()
    runs = [
        dict(
            path=str(path),
            order=r["options"]["order"],
            longitudes=r["options"]["longitudes"],
            patches=p,
            equatorial_residue=equatorial_current_residue(field, d["state"], r["space"]),
        )
        for path, r, d, p in zip(args.reports, reports, data, patches, strict=True)
    ]
    paths = [Path(__file__), *args.reports, *(p.with_suffix(".npz") for p in args.reports)]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        criteria=criteria,
        space=reports[0]["space"],
        runs=runs,
        comparisons=comparisons,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for c in comparisons:
        print(
            c["changed_integrations"],
            c["work"],
            c["probes"],
            "gate",
            c["sampled_quadrature_gate_passed"],
            flush=True,
        )


if __name__ == "__main__":
    main()
