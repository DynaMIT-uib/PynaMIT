"""Separate tracing, interpolation and load-direction errors.

Retrace the SAME apex-labelled arcs independently of the cached
geometry. At displaced endpoints, invert the existing source chart
before evaluating its magnetic field: coefficients, currents and sheets
are held fixed. Compare old/new positions and old/new weighted tangents
as a two-factor experiment. Their cross term is retained explicitly.

Changing only the background direction in the load is a separate
sensitivity diagnostic, not a divergence-free replacement background.
It never enters the physical retraced voltage or the running solve.
These are steady observations, not a reassembled model or energy audit.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from field_line_geometry import endpoint_labels, traced_tube_map
from lower_work_fields import digest
from observe_steady_iterate import iterate_fields
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady

VOLTAGE_UNIT = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def voltage_changes(old_electric, new_electric, old_tangent, new_tangent):
    """Exact two-factor decomposition, retaining all field columns.

    E arrays have axes (point, Cartesian, state); tangents are weighted
    line elements (point, Cartesian). No projected or fitted E is used.
    """
    difference_e = new_electric - old_electric
    difference_dl = new_tangent - old_tangent

    def integrate(e, dl):
        return VOLTAGE_UNIT * np.einsum("pcs,pc->s", e, dl)

    return dict(
        original_V=integrate(old_electric, old_tangent),
        retraced_V=integrate(new_electric, new_tangent),
        position_change_V=integrate(difference_e, old_tangent),
        tangent_change_V=integrate(old_electric, difference_dl),
        interaction_V=integrate(difference_e, difference_dl),
    )


def retrace_endpoint(geometry, labels, leg, coordinate_weights, mapping):
    """Retain source-field meaning at independently traced positions."""
    points, J = mapping(geometry, labels)
    points, J = points[:, leg], J[:, :2, leg]
    inverted = [
        endpoint_labels(tube_jacobian, geometry, point, leg, label)
        for point, label in zip(points, labels, strict=True)
    ]
    source_labels = np.array([label for label, _ in inverted])
    source_J = tube_jacobian(geometry, source_labels)[1][:, :, leg]
    table = dict(
        points=points,
        labels=source_labels,
        region=np.full(len(points), int(geometry["region"] == "cap")),
        leg=np.full(len(points), leg),
        surface_jacobian=source_J[:, :2],
    )
    tangent = np.einsum("pac,pa->pc", J, coordinate_weights)
    return table, tangent, source_J, max(error for _, error in inverted)


def load_direction_control(field, points, load, chart_tangent, leg, *, lower):
    """Hold currents and prescribed drive fixed; vary B direction.

    Return the physical E, its change from only the load direction,
    and the additional change if one ALSO changed the prescribed drive.
    The latter is not included in the held-drive comparison.
    """
    B = field(points)[0]
    magnitude = np.linalg.norm(B, axis=1)
    direction = B / magnitude[:, None]
    chart = (2 * leg - 1) * chart_tangent / np.linalg.norm(chart_tangent, axis=1)[:, None]
    if np.min(np.einsum("pc,pc->p", direction, chart)) <= 0:
        raise ValueError("The chart tangent must follow the same oriented field.")
    n = points / np.linalg.norm(points, axis=1)[:, None]
    magnetic = load if lower else np.cross(n[..., None], load, axis=1)
    options = dict(sheet_current=load) if lower else {}
    _, original, drive = boundary_electric(field, points, magnetic, **options)
    _, changed, changed_drive = boundary_electric(
        lambda _: (chart * magnitude[:, None],), points, magnetic, **options
    )
    return (
        original + drive[..., None],
        changed - original,
        changed_drive - drive,
        np.linalg.norm(chart - direction, axis=1),
    )


def coupled_checks(args):
    """Retrace fixed fields without reinterpreting their coefficients.

    Global Gauss rules control the *geometry change*, not the original
    knot-split observer's absolute voltage accuracy. Both are reported.
    The tighter tracer recomputes positions, tangents and the physical
    field; its voltage difference includes every tracing contribution.
    No retraced geometry is substituted into the solved model.
    """
    from coupled_current_checks import fields
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_tube_field import load_tube_geometry

    report = json.loads(args.coupled_solve.read_text())
    state_path = args.coupled_solve.with_suffix(".npz")
    geometry_path = Path(report["geometry"])
    if digest(state_path) != report["sha256"]:
        raise ValueError("Changed solved state.")
    if digest(geometry_path) != report["provenance"][str(geometry_path)]:
        raise ValueError("Changed solved geometry.")
    with np.load(state_path) as z:
        saved = dict(z)
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    paths = [args.coupled_solve, state_path, geometry_path, Path(__file__)]
    paths += [
        Path(__file__).with_name(name + ".py")
        for name in (
            "field_line_geometry",
            "coupled_current_checks",
            "closed_hodge_check",
            "upper_chart_hodge",
            "steady_check",
        )
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (tube_jacobian, boundary_electric, load_tube_geometry)
    ]
    provenance = {str(path): digest(path) for path in paths}
    result = dict(
        scope=coupled_checks.__doc__,
        solve=str(args.coupled_solve),
        state_sha256=report["sha256"],
        geometry_sha256=digest(geometry_path),
        checks_complete=False,
        full_model_accepted=False,
        changes_solved_fields=False,
        orders=args.orders,
        longitudes=args.longitudes,
        tracing=dict(rtol=2e-12, derivative_step=1e-4),
        tracing_control=dict(rtol=2e-13, derivative_step=5e-5),
        provenance=provenance,
        rows=[],
    )
    parts = args.output.with_suffix(".parts")
    parts.mkdir()
    started = perf_counter()
    for order in args.orders:
        z, w = roots_legendre(order)
        for longitude in args.longitudes:
            for region, bounds in (
                ("closed", OUTER + np.array([-0.075, -0.0125])),
                ("cap", OUTER + np.array([0.0125, 0.075])),
            ):
                angles = np.arcsin(
                    np.sqrt(
                        (bounds - INNER) / (OUTER - INNER)
                        if region == "closed"
                        else 1 - OUTER / bounds
                    )
                )
                a0, a1 = angles
                angle = (a0 + a1) / 2 + (a1 - a0) / 2 * z
                dq = np.column_stack(((a1 - a0) / 2 * w, np.zeros(order)))
                # Reuse each traced line for both ends and both legs.
                traced = traced_tube_map(field, **result["tracing"])
                tighter = traced_tube_map(field, **result["tracing_control"])
                ends, arrays = {}, {}
                for leg in (0, 1):
                    for upper in (False, True) if region == "cap" else (False,):
                        name = f"{'upper' if upper else 'lower'}{leg}"
                        labels = np.column_stack(
                            (angle, np.full(order, longitude), np.full(order, int(not upper)))
                        )
                        points, J = tube_jacobian(geometry[region], labels)
                        old = dict(
                            points=points[:, leg],
                            labels=labels,
                            region=np.full(order, int(region == "cap")),
                            leg=np.full(order, leg),
                            surface_jacobian=J[:, :2, leg],
                        )
                        old_dl = np.einsum("pac,pa->pc", J[:, :2, leg], dq)
                        new, dl, _, error = retrace_endpoint(
                            geometry[region], labels, leg, dq, traced
                        )
                        tight, tight_dl, _, tight_error = retrace_endpoint(
                            geometry[region], labels, leg, dq, tighter
                        )
                        table = {k: np.concatenate((old[k], new[k], tight[k])) for k in old}
                        _, E = fields(saved, report["options"], table, field, upper=upper)
                        old_E, new_E, tight_E = np.split(E[..., None], 3)
                        changes = voltage_changes(old_E, new_E, old_dl, dl)
                        tracer_changes = voltage_changes(new_E, tight_E, dl, tight_dl)
                        ends[name] = dict(
                            **{k: float(v[0]) for k, v in changes.items()},
                            tracer_voltage_change_V=float(
                                (tracer_changes["retraced_V"] - tracer_changes["original_V"])[0]
                            ),
                            max_displacement_m=float(
                                REFERENCE_RADIUS_M
                                * np.linalg.norm(new["points"] - old["points"], axis=1).max()
                            ),
                            max_inverse_error_m=REFERENCE_RADIUS_M * max(error, tight_error),
                            tracer_displacement_m=float(
                                REFERENCE_RADIUS_M
                                * np.linalg.norm(tight["points"] - new["points"], axis=1).max()
                            ),
                        )
                        arrays.update(
                            {
                                name + "_" + k: value
                                for k, value in dict(
                                    labels=labels,
                                    source_labels=new["labels"],
                                    points=old["points"],
                                    traced_points=new["points"],
                                    tangent=old_dl,
                                    traced_tangent=dl,
                                    electric=old_E,
                                    traced_electric=new_E,
                                    tight_points=tight["points"],
                                    tight_tangent=tight_dl,
                                    tight_electric=tight_E,
                                ).items()
                            }
                        )
                ribbons = []
                pairs = (
                    [(f"upper{leg}", f"lower{leg}", leg) for leg in (0, 1)]
                    if region == "cap"
                    else [("lower1", "lower0", None)]
                )
                for first, second, leg in pairs:
                    ribbons.append(
                        dict(
                            leg=leg,
                            **{
                                k: ends[first][k] - ends[second][k]
                                for k in (*changes, "tracer_voltage_change_V")
                            },
                        )
                    )
                path = parts / f"q{order}-v{longitude}-{region}.npz"
                np.savez_compressed(path, **arrays)
                result["rows"].append(
                    dict(
                        order=order,
                        longitude=longitude,
                        region=region,
                        apex_bounds=bounds.tolist(),
                        endpoints=ends,
                        ribbons=ribbons,
                        arrays=str(path),
                        sha256=digest(path),
                    )
                )
                result["elapsed_seconds"] = perf_counter() - started
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print("Retraced coupled ribbons", order, longitude, region, ribbons, flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed geometry observation input: " + path)
    result.update(checks_complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    """Observe fixed states with independently traced paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--observation", type=Path)
    source.add_argument("--coupled-solve", type=Path)
    parser.add_argument("--solve-parts", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument(
        "--samples", nargs="+", help="Selected observation filenames; default all cap arcs."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve existing observations; choose a fresh output.")
    if args.workers < 1 or args.source_order < 2:
        parser.error("Use positive workers and source order at least two.")
    verify_worker_environment(1)
    if args.coupled_solve:
        if min(args.orders) < 2:
            parser.error("Use path quadrature orders at least two.")
        coupled_checks(args)
        return
    if args.solve_parts is None or args.step is None:
        parser.error("Historical observations require --solve-parts and --step.")
    observation = json.loads(args.observation.read_text())
    if not observation["checks_complete"]:
        raise ValueError("Use completed independent observations.")
    state_path = Path(observation["starting_state"])
    h, geometry, parent = read_steady(state_path)
    observed_arrays = args.observation.with_suffix(".npz")
    if digest(observed_arrays) != observation["arrays_sha256"]:
        raise ValueError("Changed observed state arrays.")
    with np.load(observed_arrays) as saved:
        observed = saved["state"]
    np.testing.assert_array_equal(observed[:, 0], h["steady"])
    inputs_path = args.solve_parts / "inputs.json"
    inputs = json.loads(inputs_path.read_text())
    if inputs["provenance"][str(state_path)] != parent["sha256"]:
        raise ValueError("Use the identical starting state and physical coordinates.")
    current, snapshot, checkpoints = iterate_fields(args.solve_parts, args.step, h["steady"])
    states = np.column_stack((observed, current["state"][:, 1]))
    del current
    paths = [
        args.observation,
        observed_arrays,
        state_path,
        state_path.with_suffix(".json"),
        inputs_path,
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(__file__).with_name(n + ".py")
            for n in ("field_line_geometry", "sources", "steady_check", "observe_steady_iterate")
        ],
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    provenance = dict(inputs["provenance"], **checkpoints)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed active input: {path}")
    provenance.update({str(p): digest(p) for p in paths})
    parts.mkdir()
    np.savez_compressed(parts / "states.npz", states=states)
    result = dict(
        scope=__doc__,
        checks_complete=False,
        full_model_accepted=False,
        changes_running_solve=False,
        cases=["seed", f"step{observation['snapshot']['step']}", f"step{args.step}"],
        snapshot=snapshot,
        source_order=args.source_order,
        selected_samples=args.samples,
        tracing=dict(rtol=2e-12, derivative_step=1e-4),
        tracing_control=dict(rtol=2e-13, derivative_step=5e-5),
        states_sha256=digest(parts / "states.npz"),
        provenance=provenance,
        rows=[],
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    started = perf_counter()
    entries = [e for e in observation["observations"] if Path(e["path"]).name.startswith("cap-")]
    if args.samples is not None:
        if not set(args.samples) <= {Path(e["path"]).name for e in entries}:
            raise ValueError("Choose existing cap observation filenames.")
        entries = [e for e in entries if Path(e["path"]).name in args.samples]

    def check(entry):
        path = Path(entry["path"])
        if digest(path) != entry["sha256"]:
            raise ValueError("Changed independent field samples.")
        with np.load(path) as saved:
            table = dict(saved)
        selected = table["labels"][:, 0] == table["labels"][:, 0].min()
        table = {k: v[selected] for k, v in table.items() if k != "flux"}
        leg = int(table["leg"][0])
        J = table["surface_jacobian"]
        dq = np.linalg.solve(
            J @ J.transpose(0, 2, 1), np.einsum("pac,pc->pa", J, table["tangent"])[..., None]
        )[..., 0]
        field = igrf_snapshot()
        traced = traced_tube_map(field, **result["tracing"])
        tighter = traced_tube_map(field, **result["tracing_control"])
        ends = {}
        for lower in (False, True):
            name = "lower" if lower else "upper"
            labels = table["labels"].copy()
            labels[:, 2] = int(lower)
            points, J = tube_jacobian(geometry["cap"], labels)
            original = dict(
                points=points[:, leg],
                labels=labels,
                region=table["region"],
                leg=table["leg"],
                surface_jacobian=J[:, :2, leg],
            )
            old_dl = table["tangent" if lower else "upper_tangent"]
            np.testing.assert_allclose(
                np.einsum("pac,pa->pc", J[:, :2, leg], dq), old_dl, rtol=2e-12, atol=2e-14
            )
            new, new_dl, new_source_J, inverse_error = retrace_endpoint(
                geometry["cap"], labels, leg, dq, traced
            )
            tight_x, tight_J = tighter(geometry["cap"], labels)
            tight_dl = np.einsum("pac,pa->pc", tight_J[:, :2, leg], dq)
            full = {key: np.concatenate((original[key], new[key])) for key in original}
            load, electric, _ = boundary_values(
                h,
                geometry,
                field,
                full,
                lower=lower,
                source_order=args.source_order,
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=states,
            )
            count = len(labels)
            before, after = electric[:count], electric[count:]
            baseline = table["electric" if lower else "upper_electric"]
            # Replay the two saved states against their own fields.
            if args.source_order == 32:
                np.testing.assert_allclose(before[..., :2], baseline, rtol=3e-9, atol=2e-21)
            changes = voltage_changes(before, after, old_dl, new_dl)
            original_E, direction_delta, drive_delta, direction_error = load_direction_control(
                field,
                full["points"],
                load,
                np.concatenate((J[:, 2, leg], new_source_J[:, 2])),
                leg,
                lower=lower,
            )
            np.testing.assert_allclose(original_E, electric, rtol=3e-12, atol=2e-21)
            controls = dict(
                max_displacement_m=float(
                    REFERENCE_RADIUS_M
                    * np.linalg.norm(new["points"] - original["points"], axis=1).max()
                ),
                max_source_inverse_error_m=float(REFERENCE_RADIUS_M * inverse_error),
                tracer_refinement_position_m=float(
                    REFERENCE_RADIUS_M
                    * np.linalg.norm(tight_x[:, leg] - new["points"], axis=1).max()
                ),
                tracer_refinement_tangent_relative=float(
                    np.max(
                        np.linalg.norm(tight_dl - new_dl, axis=1)
                        / np.linalg.norm(tight_dl, axis=1)
                    )
                ),
                tighter_tangent_voltage_change_V=(
                    VOLTAGE_UNIT * np.einsum("pcs,pc->s", after, tight_dl - new_dl)
                ).tolist(),
                maximum_chart_direction_error=float(direction_error.max()),
                original_load_direction_change_V=(
                    VOLTAGE_UNIT * np.einsum("pcs,pc->s", direction_delta[:count], old_dl)
                ).tolist(),
                retraced_load_direction_change_V=(
                    VOLTAGE_UNIT * np.einsum("pcs,pc->s", direction_delta[count:], new_dl)
                ).tolist(),
                original_drive_direction_change_V=float(
                    VOLTAGE_UNIT * np.einsum("pc,pc->", drive_delta[:count], old_dl)
                ),
            )
            endpoint_path = parts / f"{path.stem}-{name}.npz"
            np.savez_compressed(
                endpoint_path,
                labels=labels,
                source_labels=new["labels"],
                points=original["points"],
                traced_points=new["points"],
                tangent=old_dl,
                traced_tangent=new_dl,
                electric=before,
                traced_electric=after,
                coordinate_weights=dq,
                load_direction_delta=direction_delta,
                drive_direction_delta=drive_delta,
            )
            ends[name] = dict(
                **{k: v.tolist() for k, v in changes.items()},
                **controls,
                arrays=str(endpoint_path),
                sha256=digest(endpoint_path),
            )
            print(f"Endpoint {path.stem} {name}: {controls}", flush=True)
        balance = {
            key: (np.array(ends["upper"][key]) - ends["lower"][key]).tolist()
            for key in (
                "original_V",
                "retraced_V",
                "position_change_V",
                "tangent_change_V",
                "interaction_V",
            )
        }
        row = dict(path=str(path), source_sha256=entry["sha256"], endpoints=ends, ribbon=balance)
        print(f"Ribbon {path.stem}: {balance}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(check, entry) for entry in entries]):
            result["rows"].append(future.result())
            result["elapsed_seconds"] = perf_counter() - started
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed immutable geometry-control input: {path}")
    result.update(checks_complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed fixed-state geometry checks", args.output, flush=True)


if __name__ == "__main__":
    main()
