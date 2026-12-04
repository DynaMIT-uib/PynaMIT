"""Isolate lower curl closure with FACs, sheets and upper state fixed.

Rebuild A_ij = integral K_i.R K_j and r_i = integral K_i.E_original
from physical fields, where K_i = n cross grad(chi_i). Solve A dc=-r
in nested lower-potential spaces. The added current is divergence-free;
source currents stay fixed and scalar interface continuity is preserved.

This is a diagnostic, NOT a coupled steady solution: changing the lower
potential generally disturbs the FAC-test equations. Compare analytic
load corrections on the saved independent Green paths, not a fitted
electric field or the old assembled work matrix.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from circuit_sheet_work import chart_gradients, lower_source_rings, sheet_current_potentials
from closed_hodge_check import CHARTS, fourier, splines
from experiments.igrf.boundary_geometry import regional_traces
from kompe.constants import MU0
from lower_work_fields import digest
from patch_grid import patch_grid
from potential_refinement import refine_regional_trial
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_spatial_check import coupled_steady_state


def regional_gradients(trial, geometry, table):
    """Raw regional scalar gradients, without a coefficient refit."""
    return regional_traces(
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
        cap_knots=trial.get("lower_cap_knots", ()),
        cap_spline_coefficients=trial.get("lower_cap_spline_coefficients"),
    )[1]


def lower_curl_work(h, geometry, fine, inverse_rule, work_rule, *, inverse_degree=3):
    """Complete lower potential work and the fixed-state residual.

    Source inversion and outer work integration have independent rules.
    Accumulate only the locally supported raw spline columns, keeping
    both Hall cross directions. No old matrix block enters this form.
    """
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    if int(trial["lower_potential_degree"]) != 0:
        raise ValueError("This isolation uses a regional-only lower space.")
    # Knot insertion retains the original state columns, not necessarily
    # the original raw row positions. Use its exact scalar embedding.
    raw = fine["lower_interface_coordinates"][:, :lower] @ h["steady"][:lower]
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    C, charge, _, _ = sheet_current_potentials(
        h,
        geometry,
        h["steady"][:, None],
        *inverse_rule,
        qtest=np.zeros(len(h["steady"]) - first),
        degree=inverse_degree,
    )
    print("Fixed-current source inverse prepared", flush=True)
    k, m, _, _ = inverse_rule
    nv, order = work_rule
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    basis, field = splines(k, inverse_degree), igrf_snapshot()
    count = len(fine["lower_interface_coordinates"])
    A, r = np.zeros((count, count)), np.zeros(count)
    started = perf_counter()
    for chart in CHARTS:
        for ring, (_, _, q, dual, W, table) in enumerate(
            lower_source_rings(fine, geometry, chart, k, nv, order)
        ):
            n = table["points"] / INNER
            G = regional_gradients(fine, geometry, table)
            grad = chart_gradients(C, chart, basis, q, dual, V, Vv)
            K0 = grad[..., 1] + np.cross(n, grad[..., 2] + G @ raw)
            active = np.flatnonzero(np.any(G != 0, axis=(0, 1)))
            K = np.cross(n[..., None], G[..., active], axis=1)
            currents = np.concatenate((K0[..., None], K), axis=-1)
            E = boundary_electric(field, table["points"], currents, sheet_current=currents)[1]
            work = K.reshape(-1, len(active)).T @ (E * W[:, None, None]).reshape(
                -1, 1 + len(active)
            )
            r[active] += work[:, 0]
            A[np.ix_(active, active)] += work[:, 1:]
            if ring % 256 == 0:
                print("Lower work:", chart, ring, perf_counter() - started, flush=True)
        print("Lower work assembled:", chart, flush=True)
    return A, r, C, charge


def potential_path_integrals(geometry, trial, corrections, apex_edges, longitude_bounds, order):
    """Integrate load corrections, splitting every new potential knot.

    The original Green integral is independent of the new spline mesh.
    Only this analytic correction needs new nodes. Its closed current
    outflow must vanish because n cross grad(chi) is divergence-free.
    Return both legs' four signed electric edges and current outflows.
    """
    native = np.arange(1, int(trial["lower_interface_intervals"])) / int(
        trial["lower_interface_intervals"]
    )
    knots = (
        np.union1d(native, trial.get("lower_closed_knots", ())),
        np.union1d(native, trial.get("lower_cap_knots", ())),
    )
    voltage, outflow = [], []
    field = igrf_snapshot()
    for leg in (0, 1):
        table, dl, incidence, _ = patch_grid(
            geometry, leg, apex_edges, longitude_bounds, knots, order=order
        )
        dl *= incidence[:, :1]
        n = table["points"] / INNER
        K = np.cross(
            n[..., None], regional_gradients(trial, geometry, table) @ corrections, axis=1
        )
        E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
        # The chart angle jumps at the footprint. Edge labels must use
        # the continuous apex radius, including on crossing rectangles.
        voltage.append(edge_voltages(dict(table, tangent=dl), E))
        outflow.append(
            np.einsum("pcf,pc->f", K, np.cross(dl, n))
            * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0)
        )
    return np.array(voltage), np.array(outflow)


def corrected_boundary_checks(geometry, fine, delta, observed):
    """Add an analytic load change to saved independent Green paths.

    Retain their signed edges and split the correction at its own knots.
    This can observe a freshly solved or saved raw-potential correction;
    it does not require or reuse the work operator.
    """
    field, checks, path_controls, corrections = igrf_snapshot(), [], {}, delta[:, None]
    provenance = {}
    for record in observed["observations"]:
        path = Path(record["path"])
        if digest(path) != record["sha256"]:
            raise ValueError("Changed independent physical path.")
        provenance[str(path)] = record["sha256"]
        with np.load(path) as saved:
            table = dict(saved)
        dK = np.cross(table["points"] / INNER, regional_gradients(fine, geometry, table) @ delta)
        dE = boundary_electric(field, table["points"], dK[..., None], sheet_current=dK[..., None])[
            1
        ][..., 0]
        original = edge_voltages(table, table["electric"][..., -1])
        change = edge_voltages(table, dE)
        a, v = table["labels"][:, :2].T
        u = np.where(
            table["region"] == 0, INNER + (OUTER - INNER) * np.sin(a) ** 2, OUTER / np.cos(a) ** 2
        )
        key = (float(u.min()), float(u.max()), float(v.min()), float(v.max()))
        if key not in path_controls:
            path_controls[key] = [
                potential_path_integrals(geometry, fine, corrections, key[:2], key[2:], order)
                for order in (12, 24)
            ]
        leg = int(table["leg"][0])
        row = dict(
            path=str(path),
            leg=leg,
            original_edges_V=original.tolist(),
            correction_edges_V=change.tolist(),
            original_loop_V=float(original.sum()),
            corrected_loop_V=float((original + change).sum()),
            knot_split_controls=[
                dict(
                    order=order,
                    correction_edges_V=voltage[leg, :, 0].tolist(),
                    corrected_loop_V=float(original.sum() + voltage[leg, :, 0].sum()),
                    current_outflow_correction_A=float(outflow[leg, 0]),
                )
                for order, (voltage, outflow) in zip((12, 24), path_controls[key], strict=True)
            ],
        )
        if "upper_electric" in table:
            upper = edge_voltages(table, table["upper_electric"][..., -1], upper=True)
            row["original_ribbon_V"] = (upper - original).tolist()
            row["corrected_ribbon_V"] = (upper - original - change).tolist()
        checks.append(row)
        print(path.name, row["original_loop_V"], row["corrected_loop_V"], flush=True)
    return checks, provenance


def main():
    """Solve the lower equation on the completed physical paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument(
        "--knots", type=float, nargs="*", default=[], help="Append regional potential knots."
    )
    parser.add_argument("--region", choices=("closed", "cap"), default="closed")
    parser.add_argument("--inverse-rule", type=int, nargs=4)
    parser.add_argument("--work-rule", type=int, nargs=2, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve evidence; choose a fresh output.")
    observed = json.loads(args.validation.read_text())
    state_path = Path(observed["options"]["steady"])
    h, geometry, parent = read_steady(state_path)
    if (
        not observed["checks_complete"]
        or observed["dynamic_solve"]
        or observed["reference_sha256"] != parent["sha256"]
    ):
        parser.error("Use completed observations of this exact steady state.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    fine = (
        refine_regional_trial(
            trial,
            np.r_[trial.get(f"lower_{args.region}_knots", []), args.knots],
            region=args.region,
        )
        if args.knots
        else trial
    )
    inverse_rule = args.inverse_rule or parent["physical_work_rule"]
    inverse_degree = parent["lower_inverse_degree"]
    if min(inverse_rule) < 2 or inverse_rule[2] <= 2 * inverse_rule[1]:
        parser.error("Use positive source orders and resolved Fourier sampling.")
    if args.work_rule[0] <= 2 * max(
        inverse_rule[1], int(trial["lower_interface_longitude_degree"])
    ):
        parser.error("Resolve the source and potential Fourier orders in the work quadrature.")
    dependencies = [
        args.validation,
        state_path,
        state_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(f.__code__.co_filename)
            for f in (
                sheet_current_potentials,
                splines,
                regional_traces,
                refine_regional_trial,
                coupled_steady_state,
                patch_grid,
                edge_voltages,
                boundary_electric,
                read_steady,
            )
        ],
    ]
    provenance = {str(p): digest(p) for p in dependencies}
    parts.mkdir()
    started = perf_counter()
    A, r, C, charge = lower_curl_work(
        h, geometry, fine, inverse_rule, args.work_rule, inverse_degree=inverse_degree
    )
    # Preserve this independent operator before factorization or checks.
    np.save(parts / "work.npy", A)
    np.savez_compressed(parts / "source.npz", residual=r, source_coefficients=C, charge=charge)
    delta, residual = coupled_steady_state(A, r)
    print("Lower solve complete", residual, perf_counter() - started, flush=True)
    np.savez_compressed(parts / "correction.npz", correction=delta, residual=r + A @ delta)
    del A
    checks, observed_paths = corrected_boundary_checks(geometry, fine, delta, observed)
    provenance.update(observed_paths)
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed input during the control.")
    report = dict(
        scope=__doc__,
        complete=True,
        full_model_accepted=False,
        coupled_solve=False,
        dynamic_solve=False,
        steady_sha256=parent["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        inverse_rule=inverse_rule,
        inverse_degree=inverse_degree,
        coordinates=len(delta),
        linear_residual=residual,
        checks=checks,
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        executed_source={str(p): p.read_text() for p in dependencies if p.suffix == ".py"},
        checkpoints={str(p): digest(p) for p in parts.iterdir()},
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
