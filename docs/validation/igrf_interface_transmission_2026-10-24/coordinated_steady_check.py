"""Vary closed FAC and potential resolution in the SAME coupled form.

Restrict one assembled operator to nested physical spaces. All retained
lower/upper potentials, FACs and sheets respond in each solve. Schur
elimination reuses the unchanged block; it changes no equation and
discards no small direction. The inherited work still needs independent
checks: small algebraic residuals are not physical validation.
With --work-audit, re-evaluate every retained equation using the same
independent lower rule and cached upper form. The old matrix then
supplies only numerical preconditioning. Batch the physical fields
across all spaces so a balanced study does not repeat their geometry.

At steady state, Faraday requires zero electric circulation and equal
mapped endpoint voltages, without a displacement-current term. Observe
both from direct Green fields. Independently integrate the FAC volume
and separating-sheet line measures for current continuity. Crossing
patches have a well-defined surface loop, but NOT a single mapped
ribbon topology. No dynamic trajectory or energy metric is implied.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from closed_current_refinement import closed_degree_indices
from lower_work_fields import digest
from patch_grid import patch_grid, potential_knots
from potential_space_check import normal_current_flux
from scipy.linalg import lu_factor, lu_solve
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady
from steady_patch_checks import patch_balances
from steady_ribbon_checks import ribbon_balance, upper_endpoint_samples
from steady_spatial_check import coupled_steady_state


def nested_states(h, D, f, degrees, knot_counts, *, longitude_degrees=None):
    """Solve retained equations using exact block elimination."""
    knots = h["trial_lower_closed_knots"]
    width = 2 * int(h["trial_lower_interface_longitude_degree"]) + 1
    lower = int(h["trial_upper_interface_start"])
    coordinates = h["trial_lower_interface_coordinates"]
    if coordinates.shape[1] != lower:
        raise ValueError("This restriction uses a regional-only lower potential space.")
    base = len(coordinates) - 2 * len(knots) * width
    new = np.flatnonzero(np.any(coordinates[base:] != 0, axis=0))
    # Successive extensions retain old coefficient order, not raw
    # leg-major order. Select physical knots through their actual map.
    support = coordinates[:, new] != 0
    if not len(knots) or np.any(support.sum(axis=0) != 1):
        raise ValueError("Restrict individually represented closed-knot coordinates.")
    knot_number = ((support.argmax(axis=0) - base) // width) % len(knots)
    cases, states = [], []
    scales = np.sqrt(np.diag(D))
    raw = h["current_amplitudes"]
    current_width = 2 * int(h["current_longitude_degree"]) + 1
    closed = (int(h["current_degree"]) + 1) * current_width
    supported = np.any(raw[:closed].reshape(-1, current_width, raw.shape[1]) != 0, axis=(0, 2))
    actual_m = (int(np.flatnonzero(supported)[-1]) + 1) // 2
    orders = [actual_m] if longitude_degrees is None else longitude_degrees
    if not orders or min(orders) < 0 or max(orders) > actual_m:
        raise ValueError("Restrict closed longitudes within their actual retained support.")
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    for degree, order in product(degrees, orders):
        retained = closed_degree_indices(h, degree)
        high = np.zeros(len(raw), dtype=bool)
        high[:closed] = np.arange(closed) % current_width > 2 * order
        removed = np.flatnonzero(np.any(raw[high] != 0, axis=0))
        if np.any(raw[~high][:, removed] != 0):
            raise ValueError("High closed longitudes are mixed with retained source directions.")
        retained = np.setdiff1d(retained, first + removed)
        old = np.setdiff1d(retained, new)
        scale = scales[old]
        factor = lu_factor(D[np.ix_(old, old)] / scale[:, None] / scale)
        initial = lu_solve(factor, -f[old] / scale) / scale
        response = lu_solve(factor, D[np.ix_(old, new)] / scale[:, None]) / scale[:, None]
        reverse = D[np.ix_(new, old)]
        schur = D[np.ix_(new, new)] - reverse @ response
        forcing = f[new] + reverse @ initial
        for count in knot_counts:
            if not 0 <= count <= len(knots):
                raise ValueError("Restrict to a prefix of the prepared knot sequence.")
            if (
                "trial_lower_closed_refinement_counts" in h
                and count not in h["trial_lower_closed_refinement_counts"]
            ):
                raise ValueError("Retain complete stored spline-complement blocks.")
            take = np.flatnonzero(knot_number < count)
            x = np.zeros_like(f)
            x[old] = initial
            if len(take):
                y, _ = coupled_steady_state(schur[np.ix_(take, take)], forcing[take])
                x[old] -= response[:, take] @ y
                x[new[take]] = y
            active = np.r_[old, new[take]]
            residual = np.linalg.norm((D[active] @ x + f[active]) / scales[active])
            residual /= np.linalg.norm(f[active] / scales[active])
            cases.append(
                dict(
                    name=f"P{degree}-knots{count}"
                    if longitude_degrees is None
                    else f"P{degree}-M{order}-knots{count}",
                    closed_degree=degree,
                    closed_longitude_degree=order,
                    knots=knots[:count].tolist(),
                    coordinates=len(active),
                    retained_relative_residual=float(residual),
                    retained_indices=active.tolist(),
                )
            )
            states.append(x)
            print(
                "Coupled solve:",
                {k: v for k, v in cases[-1].items() if k != "retained_indices"},
                flush=True,
            )
    return np.column_stack(states), cases


def refine_nested_states(D, forcing, states, cases, physical_work, *, iterations, parts):
    """Refine all coupled subspaces against one physical work form.

    Keep omitted coordinates zero, not their equations. Each retained
    potential, current and sheet remains free. Saved work belongs to
    the exact batch of states; no observed ribbon enters the update.
    Retain its already computed electric Hodge potentials and power,
    so a subsequent attribution need not repeat the physical work.
    """
    scale = np.sqrt(np.diag(D))
    active = [np.asarray(case["retained_indices"]) for case in cases]
    factors = [lu_factor(D[np.ix_(i, i)] / scale[i, None] / scale[i]) for i in active]
    states = states.copy()
    history = []
    for step in range(iterations + 1):
        path = parts / f"physical-work-{step}.npz"
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(states, saved["states"])
                work = saved["work"]
        else:
            work, power, potentials, charge = physical_work(states)
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(
                pending,
                states=states,
                work=work,
                power=power,
                potentials=potentials,
                charge=charge,
            )
            pending.replace(path)
        residuals = [
            float(np.linalg.norm(work[i, j] / scale[i]) / np.linalg.norm(forcing[i] / scale[i]))
            for j, i in enumerate(active)
        ]
        history.append(dict(step=step, relative_work_residuals=residuals))
        print("Re-evaluated coupled work", history[-1], flush=True)
        if step < iterations:
            for j, (i, factor) in enumerate(zip(active, factors, strict=True)):
                states[i, j] -= lu_solve(factor, work[i, j] / scale[i]) / scale[i]
    return states, history


def physical_path_checks(
    h, geometry, states, parts, *, longitudes, perimeter_order, source_order, flux_order, workers
):
    """Observe fixed physical paths for a saved batch, without solving.

    The caller verifies the checkpoint inputs before reuse. All states
    use these exact coordinates. Keep magnetic source and perimeter
    quadrature independent of the model resolution.
    """
    started = perf_counter()
    knots = potential_knots(h)
    field, rows, records = igrf_snapshot(), [], []
    regions = (
        ("closed", [1.425, 1.4875]),
        ("cap", [1.5125, 1.575]),
        ("crossing", [1.4875, 1.5125]),
    )

    def prepare(job):
        """Share source geometry between the two endpoint paths."""
        region, bounds, vi, longitude = job
        v_bounds = (longitude - np.pi / 48, longitude + np.pi / 48)
        missing = []
        for leg in (0, 1):
            path = parts / f"{region}-v{vi}-leg{leg}.npz"
            if path.exists():
                continue
            table, dl, incidence, _ = patch_grid(
                geometry, leg, bounds, v_bounds, knots, order=perimeter_order
            )
            table["tangent"] = dl * incidence[:, :1]
            missing.append((leg, path, table))
        if not missing:
            return
        table = {key: np.concatenate([t[key] for _, _, t in missing]) for key in missing[0][2]}
        K, E, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=source_order,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states,
        )
        table.update(current=K, electric=E)
        if region == "cap":
            upper = upper_endpoint_samples(
                h, geometry, field, table, source_order=source_order, amplitudes=states
            )
            table.update({"upper_" + k: v for k, v in upper.items()})
        start = 0
        for leg, path, original in missing:
            stop = start + len(original["points"])
            endpoint = {key: value[start:stop] for key, value in table.items()}
            endpoint["flux"] = np.array(
                [
                    normal_current_flux(
                        dict(h, steady=x), geometry, leg, bounds, v_bounds, order=flux_order
                    )
                    for x in states.T
                ]
            )
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(pending, **endpoint)
            pending.replace(path)
            start = stop
            print(
                "Prepared", region, longitude, leg, round(perf_counter() - started, 1), flush=True
            )

    jobs = [
        (region, bounds, vi, longitude)
        for region, bounds in regions
        for vi, longitude in enumerate(longitudes)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prepare, jobs))
    for region, _bounds in regions:
        for vi, longitude in enumerate(longitudes):
            pair = []
            for leg in (0, 1):
                path = parts / f"{region}-v{vi}-leg{leg}.npz"
                with np.load(path) as saved:
                    table = dict(saved)
                pair.append(table)
                records.append(dict(path=str(path), sha256=digest(path)))
                for case in range(states.shape[1]):
                    rows.append(
                        dict(
                            case=case,
                            region=region,
                            longitude=longitude,
                            leg=leg,
                            kind="lower_patch",
                            **patch_balances(
                                table["points"],
                                table["tangent"],
                                table["electric"][..., case],
                                table["current"][..., case],
                                table["flux"][[case]],
                            ),
                        )
                    )
                    if region == "cap":
                        rows.append(
                            dict(
                                case=case,
                                region=region,
                                longitude=longitude,
                                leg=leg,
                                kind="upper_loop",
                                circulation_V=float(
                                    np.einsum(
                                        "pc,pc->",
                                        table["upper_electric"][..., case],
                                        table["upper_tangent"],
                                    )
                                    * MAGNETIC_SCALE_T
                                    * REFERENCE_RADIUS_M**2
                                ),
                            )
                        )
                print(
                    "Observed",
                    region,
                    longitude,
                    leg,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
            if region == "crossing":
                continue  # Different connection topologies: no fictitious conjugate ribbon.
            a, v = pair[0]["labels"][:, :2].T
            masks = (v == v.min(), v == v.max(), a == a.min(), a == a.max())
            for edge, mask in enumerate(masks):
                for case in range(states.shape[1]):
                    if region == "closed":
                        ends = [
                            dict(
                                points=t["points"][mask],
                                tangent=t["tangent"][mask],
                                electric=t["electric"][mask, :, case],
                            )
                            for t in pair
                        ]
                        rows.append(
                            dict(
                                case=case,
                                kind="closed_ribbon",
                                longitude=longitude,
                                edge=edge,
                                **ribbon_balance(*ends),
                            )
                        )
                    else:
                        for leg, table in enumerate(pair):
                            ends = [
                                dict(
                                    points=table[p + "points"][mask],
                                    tangent=table[p + "tangent"][mask],
                                    electric=table[p + "electric"][mask, :, case],
                                )
                                for p in ("upper_", "")
                            ]
                            rows.append(
                                dict(
                                    case=case,
                                    kind="cap_ribbon",
                                    longitude=longitude,
                                    leg=leg,
                                    edge=edge,
                                    **ribbon_balance(*ends),
                                )
                            )
    return rows, records


def main():
    """Save coupled refinements and independent physical checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--closed-longitudes", type=int, nargs="+")
    parser.add_argument("--knot-counts", type=int, nargs="+", required=True)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument("--perimeter-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--flux-order", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--work-audit",
        type=Path,
        help="Complete state audit with cached upper work in this space.",
    )
    parser.add_argument("--work-iterations", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    if args.output.exists():
        parser.error("Preserve completed checks; choose a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    if args.work_iterations < 1:
        parser.error("Re-evaluate at least one physical-work update.")
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(__file__).with_name(name + ".py")
            for name in (
                "closed_current_refinement",
                "patch_grid",
                "potential_space_check",
                "sources",
                "steady_check",
                "steady_patch_checks",
                "steady_ribbon_checks",
                "steady_spatial_check",
            )
        ],
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    if args.work_audit:
        from sheet_source_work import lower_source_work

        audit = json.loads(args.work_audit.read_text())
        source = Path(audit["options"]["steady"])
        other, _, original = read_steady(source)
        if not audit["complete_work_action"] or audit["steady_sha256"] != original["sha256"]:
            parser.error("Use a complete physical-work audit of its identified state.")
        if set(h) != set(other) or (
            parent["provenance"][parent["geometry"]]
            != original["provenance"][original["geometry"]]
        ):
            parser.error("The audit must use the same physical coordinates and geometry.")
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(h[key], other[key], err_msg=key)
        arrays = args.work_audit.with_suffix(".npz")
        if digest(arrays) != audit["sha256"]:
            parser.error("Changed physical-work arrays.")
        with np.load(arrays) as saved:
            upper_indices, upper_D, upper_f, forcing = (
                saved[k] for k in ("upper_indices", "upper_D", "upper_f", "forcing")
            )
        paths += [args.work_audit, arrays, source, source.with_suffix(".json")]
        paths += [Path(p) for p in audit["provenance"]]

        def physical_work(states):
            work, power, potentials, charge = lower_source_work(
                h, geometry, states, audit["options"]["lower_rule"]
            )
            work[upper_indices] += upper_D @ states[upper_indices] + upper_f[:, None]
            return work, power, potentials, charge

    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    signature = dict(options=options, provenance={str(p): digest(p) for p in paths})
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("The checkpoint belongs to different inputs or numerical code.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoint directory.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = perf_counter()
    state_path = parts / "states.npz"
    if state_path.exists():
        with np.load(state_path) as saved:
            states, cases = saved["states"], json.loads(str(saved["cases"]))
            history = json.loads(str(saved["work_history"])) if args.work_audit else []
    else:
        with np.load(args.steady) as saved:
            D, f = saved["D"], saved["f"]
        states, cases = nested_states(
            h, D, f, args.degrees, args.knot_counts, longitude_degrees=args.closed_longitudes
        )
        history = []
        if args.work_audit:
            states, history = refine_nested_states(
                D,
                forcing,
                states,
                cases,
                physical_work,
                iterations=args.work_iterations,
                parts=parts,
            )
            for case, residual in zip(cases, history[-1]["relative_work_residuals"], strict=True):
                case["initial_assembled_relative_residual"] = case["retained_relative_residual"]
                case["retained_relative_residual"] = residual
        del D, f
        np.savez_compressed(
            state_path, states=states, cases=json.dumps(cases), work_history=json.dumps(history)
        )
    rows, records = physical_path_checks(
        h,
        geometry,
        states,
        parts,
        longitudes=args.longitudes,
        perimeter_order=args.perimeter_order,
        source_order=args.source_order,
        flux_order=args.flux_order,
        workers=args.workers,
    )
    for path, expected in signature["provenance"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed coordinated-work input: {path}")
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        inherited_work=not bool(args.work_audit),
        physical_work_history=history,
        reference_sha256=parent["sha256"],
        options=options,
        cases=cases,
        rows=rows,
        observations=records,
        states=str(state_path),
        states_sha256=digest(state_path),
        preparation=signature,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for i, case in enumerate(cases):
        own = [r for r in rows if r["case"] == i]
        print(
            case["name"],
            {
                kind: max(
                    abs(r["circulation_V"] if "circulation_V" in r else r["ribbon_defect_V"])
                    for r in own
                    if r["kind"] == kind
                )
                for kind in ("lower_patch", "upper_loop", "closed_ribbon", "cap_ribbon")
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
