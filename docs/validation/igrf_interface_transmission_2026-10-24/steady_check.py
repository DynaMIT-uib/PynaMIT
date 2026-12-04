"""Independent local equations on the rebuilt steady boundary solution.

At steady state, curl_S(E)=0 and ideal electric covectors agree at
the two ends of a field line. Independently differentiate the physical
loads to check div_S(K)+j_r=0 below and div_S(g)-j_r=0 above. No H,
magnetic time differencing, fitted residual or old trajectory is used.
Finite-difference stencils are diagnostics, not the evolution scheme.
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_igrf_boundary_work import interpolate_lower_potential_gradient
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    lower_current_potential,
    tube_jacobian,
    tube_sheet_geometry,
)

DIRECTORY = Path(__file__).parent

sys.path.insert(0, str(DIRECTORY))
from check import paired_table  # noqa: E402
from experiments.igrf.boundary_checks import (  # noqa: E402
    surface_curl_at_probe,
    surface_loop_quadrature,
)
from experiments.igrf.boundary_geometry import (  # noqa: E402
    lower_surface_jacobian,
    potential_work_moments,
    refined_lower_potential_traces,
)
from experiments.igrf.scalar_sources import lower_scalar_source  # noqa: E402
from sources import boundary_values, radial_current  # noqa: E402


def read_steady(path):
    """Read this solve's geometry and scalar sources, not its matrix."""
    report = json.loads(path.with_suffix(".json").read_text())
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
            raise ValueError("Changed steady solution.")
    geometry_path = Path(report["geometry"])
    if (
        hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        != report["provenance"][str(geometry_path)]
    ):
        raise ValueError("Changed steady geometry.")
    with np.load(path) as saved:
        h = {k: saved[k] for k in saved.files if k not in ("D", "f")}
    if (
        "lower_source_representation" in h
        and str(h["lower_source_representation"]) != "direct-green"
    ):
        raise ValueError("Unsupported saved lower-source representation.")
    geometry = load_tube_geometry(geometry_path)
    return h, geometry, report


def lower_weak_tests(
    h,
    geometry,
    field,
    *,
    order,
    longitudes,
    closed_knots,
    source_order,
    cap_m,
    cap_scalar_tests=True,
    workers=1,
):
    """Test one steady field inside and outside its trial space.

    For a continuous lower scalar chi, its test current is n cross
    grad_S(chi). Its work is -integral(chi curl_S(E)) on the closed
    sphere. Retained test moments should reproduce the solved rows.
    Additional C1 knot functions and bounded-cap current scalars test
    free-potential directions the solve never used. The latter reuse
    the CF source scalar as a DF test, not as extra FAC. Neither group
    changes the state, sources or boundary laws.

    Reintegrate split source/spline pieces independently. Return signed
    moments and their dissipative test norms, not a fitted correction.
    The optional cap-scalar test family requires additional Green
    integrals; omitting those tests does not omit any physical current
    from the evaluated solution. Longitude batches can be independent
    workers, with deterministic accumulation in longitude order.
    """
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    count = 2 * len(closed_knots) * (2 * int(trial["lower_interface_longitude_degree"]) + 1)
    retained = np.zeros(int(trial["upper_interface_start"]))
    added, norm = np.zeros(count), np.zeros(count)
    cap_count = 2 * h["cap_coordinates"].shape[1] if cap_scalar_tests else 0
    cap_moments, cap_norm = np.zeros(cap_count), np.zeros(cap_count)
    current_count = h["current_amplitudes"].shape[1]
    direct = str(h.get("lower_source_representation", "")) == "direct-green"
    if cap_count and not direct:
        cap_scalar, cap_grid, cap_interpolation = lower_scalar_source(
            h, {}, kind="current", columns=slice(current_count - cap_count, None)
        )
    first = int(trial["upper_interface_start"]) + trial["upper_potential_coordinates"].shape[-1]
    current = h["steady"][first : first + current_count, None]
    base = h["coordinates"].shape[1]
    lower_sources = (
        None
        if direct
        else {
            kind: lower_scalar_source(h, {}, kind=kind, amplitudes=amplitudes)
            for kind, amplitudes in (("current", current), ("lifting", current[:base]))
        }
    )
    power = 0.0
    source_breakpoints = () if direct else h["lower_source_breakpoints"]
    breakpoints = dict(
        closed=np.unique(
            np.r_[
                source_breakpoints,
                trial.get("lower_closed_knots", ()),
                closed_knots,
                h.get("closed_log_breakpoints", ()),
            ]
        ),
        cap=np.union1d(source_breakpoints, trial.get("lower_cap_knots", ())),
    )
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=breakpoints,
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)

    def longitude_moments(index):
        table = {k: v[membership == index] for k, v in rule.items()}
        jacobian = lower_surface_jacobian(geometry, table)
        table["surface_jacobian"] = jacobian
        load, E, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=source_order,
            cap_m=cap_m,
            lower_sources=lower_sources,
        )
        retained_work = potential_work_moments(
            trial, geometry, table, trial["projection"], E, lower=True
        )
        dissipation = np.einsum("pc,pc,p->", load, E, table["weights"])
        cap_work, cap_squared_norm = np.zeros(cap_count), np.zeros(cap_count)
        if cap_count:
            if direct:
                _, cap_gradient = lower_current_potential(
                    geometry,
                    table,
                    h["current_amplitudes"][:, current_count - cap_count :],
                    order=source_order,
                    radial_degree=int(h["current_degree"]),
                    longitude_degree=int(h["current_longitude_degree"]),
                )
            else:
                cap_gradient = interpolate_lower_potential_gradient(
                    cap_scalar, cap_grid, table, jacobian, **cap_interpolation
                )
            cap_tests = np.cross(table["points"][..., None] / INNER, cap_gradient, axis=1)
            _, cap_E, _ = boundary_electric(
                field, table["points"], cap_tests, sheet_current=cap_tests
            )
            cap_work = np.einsum("pci,pc,p->i", cap_tests, E, table["weights"], optimize=True)
            cap_squared_norm = np.einsum(
                "pci,pci,p->i", cap_tests, cap_E, table["weights"], optimize=True
            )
        added_work, added_squared_norm = np.zeros(count), np.zeros(count)
        if count:
            _, gradient = refined_lower_potential_traces(
                trial,
                table,
                jacobian,
                closed_knots=closed_knots,
                longitude_degree=int(trial["lower_interface_longitude_degree"]),
            )
            tests = np.cross(table["points"][..., None] / INNER, gradient, axis=1)
            _, test_E, _ = boundary_electric(field, table["points"], tests, sheet_current=tests)
            added_work = np.einsum("pci,pc,p->i", tests, E, table["weights"], optimize=True)
            added_squared_norm = np.einsum(
                "pci,pci,p->i", tests, test_E, table["weights"], optimize=True
            )
        return (
            retained_work,
            added_work,
            added_squared_norm,
            cap_work,
            cap_squared_norm,
            dissipation,
        )

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, longitudes, workers):
            indices = range(start, min(start + workers, longitudes))
            for index, values in zip(indices, pool.map(longitude_moments, indices), strict=True):
                retained += values[0]
                added += values[1]
                norm += values[2]
                cap_moments += values[3]
                cap_norm += values[4]
                power += values[5]
                print(
                    "Lower weak tests",
                    order,
                    index + 1,
                    "/",
                    longitudes,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
    return dict(
        kind="lower_weak_tests",
        order=order,
        longitudes=longitudes,
        closed_knots=list(closed_knots),
        cap_scalar_tests=cap_scalar_tests,
        added_ordering="leg, inserted knot, Fourier [1, cos(v), sin(v), ...]",
        source_evaluation="direct Green fields" if direct else "saved scalar and its derivatives",
        lower_dissipation=float(power),
        retained_moments=retained.tolist(),
        added_moments=added.tolist(),
        added_dissipative_norm_squared=norm.tolist(),
        cap_scalar_moments=cap_moments.tolist(),
        cap_scalar_dissipative_norm_squared=cap_norm.tolist(),
        cap_scalar_ordering="same as final bounded-cap columns of current_amplitudes",
    )


def interface_checks(
    h, geometry, field, *, angles, longitudes, source_order, cap_m, direct_lower=False
):
    """Check electric transmission and physical sheet endpoint flux."""
    longitude = np.arange(longitudes) * 2 * np.pi / longitudes
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    count = h["current_amplitudes"].shape[1]
    raw = h["current_amplitudes"] @ h["steady"][first : first + count]
    m = int(h["current_longitude_degree"])
    sheets = raw[-2 * (2 * m + 1) :].reshape(2, 2 * m + 1)
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * longitude[:, None] * sheet["orders"]) @ sheet["flux"]).real
    density = source_profile("sheet", np.full_like(longitude, OUTER), longitude, 0, m) @ sheets.T
    results = []
    for lower in (True, False):
        table, jacobian = paired_table(geometry, np.asarray(angles), longitude, lower=lower)
        table["surface_jacobian"] = jacobian[:, :2]
        load, E, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=lower,
            source_order=source_order,
            cap_m=cap_m,
            direct_lower=direct_lower,
        )
        shape = (2, 2, len(angles), longitudes, 3) if lower else (2, len(angles), longitudes, 3)
        E, K, x = E.reshape(shape), load.reshape(shape), table["points"].reshape(shape)
        labels = np.column_stack((np.zeros(longitudes), longitude, np.full(longitudes, lower)))
        seam, J = tube_jacobian(geometry["cap"], labels)
        length = np.linalg.norm(J[:, 1], axis=-1)
        tangent = J[:, 1] / length[..., None]
        for leg in (0, 1) if lower else (0,):
            pair = E[:, leg] if lower else E
            t = tangent[:, leg]
            jump = np.einsum("vc,avc->av", t, pair[1] - pair[0])
            scale = float(np.max(np.linalg.norm(pair, axis=-1)))
            row = dict(
                kind="interface",
                lower=lower,
                leg=leg if lower else None,
                angles=list(angles),
                electric_scale=scale,
                max_electric_jump=np.max(abs(jump), axis=1).tolist(),
                relative_electric_jump=(np.max(abs(jump), axis=1) / scale).tolist(),
            )
            if lower:
                nu = np.cross(t, seam[:, leg] / INNER)
                nu *= np.sign(np.einsum("vc,vc->v", nu, x[1, leg, 0] - seam[:, leg]))[:, None]
                current_jump = np.einsum("vc,avc->av", nu, K[1, leg] - K[0, leg])
                endpoint = (1 - 2 * leg) * flux * density[:, leg] / length[:, leg]
                row["max_sheet_continuity_defect"] = np.max(
                    abs(current_jump + endpoint), axis=1
                ).tolist()
                row["current_scale"] = float(np.max(np.linalg.norm(K[:, leg], axis=-1)))
            results.append(row)
            print(
                "Interface",
                "lower" if lower else "upper",
                leg,
                row["relative_electric_jump"],
                flush=True,
            )
    return results


def steady_loop(
    h,
    geometry,
    field,
    *,
    region,
    angle,
    longitude,
    leg,
    lower,
    order,
    source_order,
    cap_m,
    direct_lower=False,
):
    """Integrate E.dx; steady Faraday requires zero circulation."""
    widths = (min(0.02, angle / 4, (np.pi / 2 - angle) / 4), 0.025)
    breaks = np.array([])
    if lower:
        mu = np.union1d(
            []
            if str(h.get("lower_source_representation", "")) == "direct-green"
            else h["lower_source_breakpoints"],
            np.linspace(0, 1, int(h["trial_lower_interface_intervals"]) + 1),
        )
        if "closed_log_breakpoints" in h:
            mu = np.union1d(mu, h["closed_log_breakpoints"])
        breaks = np.arcsin(
            mu if region == "cap" else mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2))
        )
    labels, weights, interior, area_weights = surface_loop_quadrature(
        angle, longitude, widths, order, angle_breakpoints=breaks
    )
    labels[:, 2] = interior[:, 2] = float(lower)
    x, J = tube_jacobian(geometry[region], labels)
    x, J = x[:, leg], J[:, :, leg]
    table = dict(
        points=x,
        labels=labels,
        region=np.full(len(x), region == "cap"),
        leg=np.full(len(x), leg),
        surface_jacobian=J[:, :2],
    )
    _, E, _ = boundary_values(
        h,
        geometry,
        field,
        table,
        lower=lower,
        source_order=source_order,
        cap_m=cap_m,
        direct_lower=direct_lower,
    )
    dx = np.einsum("pa,pac->pc", weights, J[:, :2])
    circulation = float(np.einsum("pc,pc->", E, dx))
    points, jac = tube_jacobian(geometry[region], interior)
    normal = points[:, leg] / (INNER if lower else OUTER)
    area = float(
        area_weights @ np.einsum("pc,pc->p", normal, np.cross(jac[:, 0, leg], jac[:, 1, leg]))
    )
    electric = float(np.max(np.linalg.norm(E, axis=1)))
    perimeter = float(np.sum(np.linalg.norm(dx, axis=1)))
    return dict(
        kind="loop",
        region=region,
        angle=angle,
        longitude=longitude,
        leg=leg,
        lower=lower,
        order=order,
        half_widths=list(widths),
        circulation=circulation,
        oriented_area=area,
        perimeter=perimeter,
        electric_scale=electric,
        relative_circulation=abs(circulation) / (electric * perimeter),
        mean_curl=circulation / area,
    )


def main():
    """Test one saved steady solution without changing its fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument("--steps", type=float, nargs="+", default=[2e-4, 1e-4])
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 2.7])
    parser.add_argument("--closed-angles", type=float, nargs="*", default=[0.35, 0.8, 1.3, 1.54])
    parser.add_argument("--cap-angles", type=float, nargs="*", default=[0.03, 0.4, 1.1])
    parser.add_argument("--interface-angles", type=float, nargs="+", default=[])
    parser.add_argument("--interface-longitudes", type=int, default=16)
    parser.add_argument("--loop-orders", type=int, nargs="+", default=[])
    parser.add_argument("--weak-orders", type=int, nargs="+", default=[])
    parser.add_argument("--weak-longitudes", type=int, default=128)
    parser.add_argument("--weak-workers", type=int, default=1)
    parser.add_argument(
        "--weak-cap-tests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also integrate the additional cap-source scalar test family.",
    )
    parser.add_argument("--closed-test-knots", type=float, nargs="*", default=[])
    parser.add_argument("--direct-lower", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite equation evidence.")
    if args.weak_workers < 1:
        parser.error("Use at least one weak-test worker.")
    if min(args.steps) <= 0 or any(
        not 2 * max(args.steps) < a < np.pi / 2 - 2 * max(args.steps)
        for a in args.closed_angles + args.cap_angles
    ):
        parser.error("Use positive diagnostic steps and stencils inside each chart.")
    h, geometry, report = read_steady(args.steady)
    if (
        args.direct_lower
        and args.weak_orders
        and str(h.get("lower_source_representation", "")) != "direct-green"
    ):
        parser.error("Weak trial-space checks use the saved scalar, not a different Green trial.")
    field, results, started = igrf_snapshot(), [], perf_counter()
    if args.weak_orders:
        with np.load(args.steady) as saved:
            count = int(h["trial_upper_interface_start"])
            diagonal = np.diag(saved["D"])[:count].copy()
    for order in args.weak_orders:
        row = lower_weak_tests(
            h,
            geometry,
            field,
            order=order,
            longitudes=args.weak_longitudes,
            closed_knots=args.closed_test_knots,
            source_order=args.source_order,
            cap_m=report["physical_options"]["cap_longitude_degree"],
            cap_scalar_tests=args.weak_cap_tests,
            workers=args.weak_workers,
        )
        # Norms use the physical Pedersen dissipation. Hall work is
        # skew and contributes zero on the diagonal. These ratios are
        # dimensionless weak-work residuals, NOT pointwise E errors.
        for kind, norm in (
            ("retained", diagonal),
            ("added", np.asarray(row["added_dissipative_norm_squared"])),
            ("cap_scalar", np.asarray(row["cap_scalar_dissipative_norm_squared"])),
        ):
            relative = np.asarray(row[kind + "_moments"]) / np.sqrt(
                norm * row["lower_dissipation"]
            )
            row[kind + "_relative_work"] = relative.tolist()
            row[kind + "_maximum_relative_work"] = float(np.max(abs(relative), initial=0))
        results.append(row)
        print(
            "Lower weak tests complete",
            order,
            "retained",
            row["retained_maximum_relative_work"],
            "added",
            row["added_maximum_relative_work"],
            "cap scalar",
            row["cap_scalar_maximum_relative_work"] if args.weak_cap_tests else "not requested",
            flush=True,
        )
    for step in args.steps:
        offsets = np.vstack(
            (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
        )
        for region, angles in (("closed", args.closed_angles), ("cap", args.cap_angles)):
            for angle in angles:
                for longitude in args.longitudes:
                    for endpoint_leg in (0,) if region == "closed" else (0, 1):
                        ends = []
                        for leg, lower in (
                            ((0, True), (1, True))
                            if region == "closed"
                            else ((endpoint_leg, False), (endpoint_leg, True))
                        ):
                            labels = np.array([angle, longitude, float(lower)]) + offsets
                            x, J = tube_jacobian(geometry[region], labels)
                            points, jacobian = x[:, leg], J[:, :, leg]
                            table = dict(
                                points=points,
                                labels=labels,
                                region=np.full(len(points), int(region == "cap")),
                                leg=np.full(len(points), leg),
                                surface_jacobian=jacobian[:, :2],
                            )
                            load, E, components = boundary_values(
                                h,
                                geometry,
                                field,
                                table,
                                lower=lower,
                                source_order=args.source_order,
                                cap_m=report["physical_options"]["cap_longitude_degree"],
                                direct_lower=args.direct_lower,
                            )
                            curl = surface_curl_at_probe(points, jacobian, E, step)
                            normal = points / np.linalg.norm(points, axis=1)[:, None]
                            divergence = surface_curl_at_probe(
                                points, jacobian, np.cross(normal, load), step
                            )
                            jr = radial_current(h, field, table)[0]
                            continuity = divergence + (jr if lower else -jr)
                            b0 = field(points[:1])[0][0]
                            b0 /= np.linalg.norm(b0)
                            radius = np.linalg.norm(points[0])
                            electric_scale, current_scale = (
                                np.linalg.norm(E[0]) / radius,
                                np.linalg.norm(load[0]) / radius,
                            )
                            results.append(
                                dict(
                                    kind="boundary",
                                    region=region,
                                    angle=angle,
                                    longitude=longitude,
                                    leg=leg,
                                    lower=lower,
                                    step=step,
                                    electric=E[0].tolist(),
                                    curl=float(curl),
                                    curl_scale=float(electric_scale),
                                    relative_curl=float(abs(curl) / electric_scale),
                                    curl_components=surface_curl_at_probe(
                                        points, jacobian, components, step
                                    ).tolist(),
                                    radial_current=float(jr),
                                    divergence=float(divergence),
                                    current_defect=float(continuity),
                                    current_scale=float(current_scale),
                                    relative_current_defect=float(abs(continuity) / current_scale),
                                    relative_ideality=float(abs(b0 @ E[0]) / np.linalg.norm(E[0])),
                                )
                            )
                            ends.append((E[0], jacobian[0], b0))
                        E0, J0, _ = ends[0]
                        E1, J1, b1 = ends[1]
                        defect = np.linalg.solve(
                            np.vstack((J1[:2], b1)), np.r_[J1[:2] @ E1 - J0[:2] @ E0, 0]
                        )
                        relative = np.linalg.norm(defect) / max(
                            np.linalg.norm(E1), np.linalg.norm(E1 - defect)
                        )
                        results.append(
                            dict(
                                kind="mapping",
                                region=region,
                                angle=angle,
                                longitude=longitude,
                                leg=endpoint_leg,
                                step=step,
                                defect=defect.tolist(),
                                relative_defect=float(relative),
                            )
                        )
                        print(
                            "Steady check",
                            region,
                            angle,
                            longitude,
                            endpoint_leg,
                            "curl",
                            [r["relative_curl"] for r in results[-3:-1]],
                            "mapping",
                            relative,
                            flush=True,
                        )
    for order in args.loop_orders:
        for region, angles in (("closed", args.closed_angles), ("cap", args.cap_angles)):
            for angle in angles:
                for longitude in args.longitudes:
                    for lower in (True,) if region == "closed" else (True, False):
                        for leg in (0, 1):
                            row = steady_loop(
                                h,
                                geometry,
                                field,
                                region=region,
                                angle=angle,
                                longitude=longitude,
                                leg=leg,
                                lower=lower,
                                order=order,
                                source_order=args.source_order,
                                cap_m=report["physical_options"]["cap_longitude_degree"],
                                direct_lower=args.direct_lower,
                            )
                            results.append(row)
                            print(
                                "Steady loop",
                                region,
                                angle,
                                leg,
                                lower,
                                order,
                                row["relative_circulation"],
                                flush=True,
                            )
    if args.interface_angles:
        results.extend(
            interface_checks(
                h,
                geometry,
                field,
                angles=args.interface_angles,
                longitudes=args.interface_longitudes,
                source_order=args.source_order,
                cap_m=report["physical_options"]["cap_longitude_degree"],
                direct_lower=args.direct_lower,
            )
        )
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=report["sha256"],
        lower_source_evaluation="direct-green"
        if args.direct_lower or str(h.get("lower_source_representation", "")) == "direct-green"
        else "saved scalar interpolant",
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        results=results,
        elapsed_seconds=perf_counter() - started,
    )
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(report["geometry"]),
        Path(__file__),
        DIRECTORY / "sources.py",
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    output["provenance"] = {}
    for path in paths:
        with path.open("rb") as stream:
            output["provenance"][str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("Saved independent steady checks", args.output, flush=True)


if __name__ == "__main__":
    main()
