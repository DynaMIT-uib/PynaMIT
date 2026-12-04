"""Isolate potential projection quadrature on one fixed history.

Reintegrate analytic potential gradients with the saved amplitudes
already contracted. Keep the currents, source lifting, boundary
electric fields and ODE rates fixed. Changes in normal Faraday probes
then measure continuation error, not a better re-solved trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    lower_surface_jacobian,
    potential_boundary_modes,
)
from experiments.igrf.scalar_sources import lower_scalar_source
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import endpoint_panels, endpoint_rule
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    scalar_jump_field,
    scalar_jump_normal_field,
)
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def lower_normal_control(h, trial, geometry, rows, orders, source):
    """Integrate the complete lower scalar-jump normal rates directly.

    Include free potentials AND the current-tied scalar lifting. The
    state, particular-current field, upper regular correction and
    electric curl remain fixed. Integrate the identical scalar jump
    with its actual spline knots and an observation-aligned Duffy rule.
    There is no magnetic cutoff, displaced observation or smoothing
    radius in this contribution. The prepared lifting interpolant is
    unchanged, not replaced by fresh nested Green integrations. Its
    source error remains a separate check. This evaluates the saved
    trajectory; it does not repair the evolution by fitting its curl.
    """
    degree = int(h["energy_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    count, nt = int(trial["upper_interface_start"]), len(h["times"])
    amplitudes = h["rate"][:, :count].T
    coefficients = lower_potential_coefficients(trial, trial["projection"], amplitudes)
    first = count + len(trial["upper_potential_coordinates"])
    conforming = str(h.get("lower_lifting_interpolation", "")).startswith("conforming-")
    amplitudes = h["rate"][:, first : first + h["coordinates"].shape[1]].T
    if conforming:
        scalar, source, interpolation = lower_scalar_source(h, source, amplitudes=amplitudes)
        lifting = scalar[:, None]
    else:
        lifting = source["footprint_potential"][:, 3:7] @ (h["lifting"] @ amplitudes)
    chi = h["lower_jump"] @ h["rate"].T
    eigenvalue = -ell * (ell + 1) / (INNER * (2 * ell + 1))
    check = SHBasis(3, 3, legendre_method="scipy")
    knots = np.union1d(
        np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1),
        h.get("lower_source_breakpoints", ()),
    )

    def fields(table, *, include_gradient):
        value, gradient = lower_potential_traces(
            trial,
            geometry,
            table,
            trial["projection"],
            coefficients=coefficients,
            include_gradient=include_gradient,
        )
        if conforming:
            value += evaluate_lower_source_interpolant(
                lifting[:, 0],
                source,
                table["labels"],
                table["region"],
                table["leg"],
                **interpolation,
            )
            if include_gradient:
                gradient += interpolate_lower_potential_gradient(
                    lifting[:, 0],
                    source,
                    table,
                    lower_surface_jacobian(geometry, table),
                    **interpolation,
                )
            return value, gradient
        particular = evaluate_lower_source_interpolant(
            lifting if include_gradient else lifting[:, :1],
            source,
            table["labels"],
            table["region"],
            table["leg"],
        )
        return value + particular[:, 0], (
            gradient + particular[:, 1:4] if include_gradient else None
        )

    results = []
    for row in rows:
        if not row["lower"] or row["degree"] != degree:
            continue
        region, leg = row["region"], row["leg"]
        labels = np.array([[row["angle"], row["longitude"], 1.0]])
        point = tube_jacobian(geometry[region], labels)[0][0, leg]
        table = dict(
            points=point[None],
            labels=labels,
            region=np.array([int(region == "cap")]),
            leg=np.array([leg]),
        )
        value, gradient = fields(table, include_gradient=True)
        _, _, Ycheck, Gcheck = spherical_arrays(point[None], check)
        observation_value = np.r_[value[0], Ycheck[0]]
        observation_gradient = np.column_stack((gradient[0], Gcheck[0] / INNER))
        exact_check = (
            -np.asarray(check.n)
            * (np.asarray(check.n) + 1)
            / (INNER * (2 * np.asarray(check.n) + 1))
            * Ycheck[0]
        )
        harmonic = (spherical_arrays(point[None], basis)[2][0] * eigenvalue) @ chi
        for order in orders:
            integral = np.zeros(nt + check.coefficient_count)
            area = 0.0
            for source_region, chart in geometry.items():
                edges = np.arcsin(
                    knots
                    if source_region == "cap"
                    else knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2))
                )
                edges[0], edges[-1] = 0, np.pi / 2
                split = (
                    row["angle"]
                    if source_region == region
                    else (0.0 if source_region == "cap" else np.pi / 2)
                )
                if source_region != region:
                    footprint = tube_jacobian(chart, np.array([[split, row["longitude"], 1.0]]))[
                        0
                    ][0]
                    separation = np.min(np.linalg.norm(footprint - point, axis=-1)) / INNER
                for left, right in zip(edges[:-1], edges[1:], strict=True):
                    divisions = (
                        endpoint_panels(
                            (left, right), cap=source_region == "cap", separation=separation
                        )
                        if source_region != region
                        else ()
                    )
                    q, weights = endpoint_rule(
                        np.clip(split, left, right),
                        row["longitude"],
                        order=order,
                        normal_coordinate="cos" if source_region == "cap" else "sin",
                        angle_bounds=(left, right),
                        angle_breakpoints=divisions,
                        longitude_order=max(64, 2 * int(trial["lower_potential_degree"])),
                    )
                    q = np.column_stack((q, np.ones(len(q))))
                    for begin in range(0, len(q), 128):
                        part = slice(begin, begin + 128)
                        positions, jac = tube_jacobian(chart, q[part])
                        for source_leg in (0, 1):
                            points, J = positions[:, source_leg], jac[:, :, source_leg]
                            table = dict(
                                points=points,
                                labels=q[part],
                                region=np.full(len(points), int(source_region == "cap")),
                                leg=np.full(len(points), source_leg),
                            )
                            value = fields(table, include_gradient=False)[0]
                            value = np.column_stack(
                                (value, spherical_arrays(points, check, include_gradient=False)[2])
                            )
                            measure = weights[part] * np.linalg.norm(
                                np.cross(J[:, 0], J[:, 1]), axis=-1
                            )
                            integral += scalar_jump_normal_field(
                                point,
                                observation_value,
                                observation_gradient,
                                points,
                                value,
                                measure,
                            )
                            area += measure.sum()
            change = integral[:nt] - harmonic
            rate = np.asarray(row["normal_rate"]) + change
            defect = rate + row["electric_curl"]
            results.append(
                dict(
                    region=region,
                    angle=row["angle"],
                    longitude=row["longitude"],
                    leg=leg,
                    order=order,
                    complete_lower_potential_rate=integral[:nt].tolist(),
                    harmonic_lower_potential_rate=harmonic.tolist(),
                    corrected_total_rate=rate.tolist(),
                    faraday_defect=defect.tolist(),
                    relative_dynamic_rate_norm=float(
                        np.linalg.norm(defect[1:]) / np.linalg.norm(rate[1:])
                    ),
                    relative_rate_change=float(
                        np.linalg.norm(change[1:]) / np.linalg.norm(rate[1:])
                    ),
                    sphere_area_relative_error=float(abs(area / (4 * np.pi * INNER**2) - 1)),
                    manufactured_harmonic_max_error=float(
                        np.max(abs(integral[nt:] - exact_check))
                    ),
                )
            )
            print(
                "Direct lower potential normal",
                region,
                row["angle"],
                leg,
                order,
                results[-1]["relative_dynamic_rate_norm"],
                flush=True,
            )
    return results


def lower_ribbon_control(h, trial, geometry, checks, orders, source):
    """Restore the complete lower potential in the ribbon integral.

    All currents, the upper reflection, endpoints and ODE rates remain
    unchanged. Replace only the free-space lower-potential contribution
    by its direct double-layer field. Source patches follow the lower
    footpoint and actual spline knots. Compare source orders; a smooth
    manufactured harmonic field checks all three components.
    """
    degree, nt = int(h["energy_degree"]), len(h["times"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    coefficients = lower_potential_coefficients(trial, trial["projection"], h["rate"][:, :lc].T)
    conforming = str(h.get("lower_lifting_interpolation", "")).startswith("conforming-")
    amplitudes = h["rate"][:, first : first + h["coordinates"].shape[1]].T
    if conforming:
        scalar, source, interpolation = lower_scalar_source(h, source, amplitudes=amplitudes)
        lifting = scalar[:, None]
    else:
        lifting = source["footprint_potential"][:, 3:7] @ (h["lifting"] @ amplitudes)
    chi = h["lower_jump"] @ h["rate"].T
    manufactured = SHBasis(3, 3, legendre_method="scipy")
    check_ell = np.asarray(manufactured.n)
    knots = np.union1d(
        np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1),
        h.get("lower_source_breakpoints", ()),
    )
    field = igrf_snapshot()

    def values(table, *, gradient=False):
        scalar, derivative = lower_potential_traces(
            trial,
            geometry,
            table,
            trial["projection"],
            coefficients=coefficients,
            include_gradient=gradient,
        )
        if conforming:
            scalar += evaluate_lower_source_interpolant(
                lifting[:, 0],
                source,
                table["labels"],
                table["region"],
                table["leg"],
                **interpolation,
            )
            if gradient:
                derivative += interpolate_lower_potential_gradient(
                    lifting[:, 0],
                    source,
                    table,
                    lower_surface_jacobian(geometry, table),
                    **interpolation,
                )
        else:
            particular = evaluate_lower_source_interpolant(
                lifting if gradient else lifting[:, :1],
                source,
                table["labels"],
                table["region"],
                table["leg"],
            )
            scalar += particular[:, 0]
            if gradient:
                derivative += particular[:, 1:4]
        _, _, Y, G = spherical_arrays(table["points"], manufactured, include_gradient=gradient)
        scalar = np.column_stack((scalar, Y))
        derivative = np.concatenate((derivative, G / INNER), axis=2) if gradient else None
        return scalar, derivative

    results = []
    for row in checks["ribbons"]:
        if row["degree"] != degree:
            continue
        region, leg = row["region"], row["leg"]
        angle, longitude = row["angle"], row["longitude"]
        q, w = roots_legendre(row["ribbon_order"])
        labels = np.column_stack((np.full(len(q), angle), np.full(len(q), longitude), (q + 1) / 2))
        positions, jac = tube_jacobian(geometry[region], labels)
        ends, end_jac = tube_jacobian(geometry[region], np.array([[angle, longitude, 1.0]]))
        legs = ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),)
        reference = {}
        harmonic_flux = np.zeros((2, nt))
        exact_check = np.zeros((2, len(check_ell)))
        for source_leg, sign in legs:
            table = dict(
                points=ends[:, source_leg],
                labels=np.array([[angle, longitude, 1.0]]),
                region=np.array([int(region == "cap")]),
                leg=np.array([source_leg]),
            )
            value, gradient = values(table, gradient=True)
            reference[source_leg] = (value[0], gradient[0])
            for i, point in enumerate(positions[:, source_leg]):
                radius, n, Y, G = spherical_arrays(point[None], basis)
                radial = radius[0]
                factor = ell / (2 * ell + 1) / radial * (INNER / radial) ** (ell + 1)
                B = (G[0] - n[0, :, None] * ((ell + 1) * Y[0])) @ (factor[:, None] * chi)
                area = sign * w[i] / 2 * np.cross(jac[i, 2, source_leg], jac[i, :2, source_leg])
                harmonic_flux += area @ B
                _, _, Y, G = spherical_arrays(point[None], manufactured)
                factor = (
                    check_ell / (2 * check_ell + 1) / radial * (INNER / radial) ** (check_ell + 1)
                )
                B = (G[0] - n[0, :, None] * ((check_ell + 1) * Y[0])) * factor
                exact_check += area @ B
        for order in orders:
            points, scalars, weights = [], [], []
            for source_region, chart in geometry.items():
                edges = np.arcsin(
                    knots
                    if source_region == "cap"
                    else knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2))
                )
                edges[0], edges[-1] = 0, np.pi / 2
                split = (
                    angle
                    if source_region == region
                    else (0 if source_region == "cap" else np.pi / 2)
                )
                if source_region != region:
                    footprint = tube_jacobian(chart, np.array([[split, longitude, 1.0]]))[0]
                    # The lower endpoints give the vanishing separation
                    # scale as the ribbon approaches the lower sphere.
                    # Keep the same source rule for both physical legs.
                    separation = np.min(np.linalg.norm(footprint - ends, axis=-1)) / INNER
                for left, right in zip(edges[:-1], edges[1:], strict=True):
                    divisions = (
                        endpoint_panels(
                            (left, right), cap=source_region == "cap", separation=separation
                        )
                        if source_region != region
                        else ()
                    )
                    q_source, area = endpoint_rule(
                        np.clip(split, left, right),
                        longitude,
                        order=order,
                        normal_coordinate="cos" if source_region == "cap" else "sin",
                        angle_bounds=(left, right),
                        angle_breakpoints=divisions,
                        longitude_order=max(64, 2 * int(trial["lower_potential_degree"])),
                    )
                    q_source = np.column_stack((q_source, np.ones(len(q_source))))
                    for start in range(0, len(q_source), 256):
                        labels_source = q_source[start : start + 256]
                        x, J = tube_jacobian(chart, labels_source)
                        for side in (0, 1):
                            table = dict(
                                points=x[:, side],
                                labels=labels_source,
                                region=np.full(len(x), int(source_region == "cap")),
                                leg=np.full(len(x), side),
                            )
                            points.append(table["points"])
                            scalars.append(values(table)[0])
                            weights.append(
                                area[start : start + 256]
                                * np.linalg.norm(np.cross(J[:, 0, side], J[:, 1, side]), axis=1)
                            )
            points, scalars, weights = map(np.concatenate, (points, scalars, weights))
            direct_flux = np.zeros((2, scalars.shape[1]))
            for source_leg, sign in legs:
                value, gradient = reference[source_leg]
                for i, point in enumerate(positions[:, source_leg]):
                    B = scalar_jump_field(
                        point,
                        points,
                        scalars,
                        weights,
                        reference_point=ends[0, source_leg],
                        value=value,
                        gradient=gradient,
                    )
                    area = (
                        sign * w[i] / 2 * np.cross(jac[i, 2, source_leg], jac[i, :2, source_leg])
                    )
                    direct_flux += area @ B
            flux = np.asarray(row["ribbon_flux_rate"]) + direct_flux[:, :nt] - harmonic_flux
            covector = flux + row["endpoint_covector_difference"]
            endpoint_leg = 1 if region == "closed" else leg
            b = field(ends[:, endpoint_leg])[0][0]
            b /= np.linalg.norm(b)
            J = end_jac[0, :, endpoint_leg]
            defect = np.linalg.solve(np.vstack((J[:2], b)), np.vstack((covector, np.zeros(nt))))
            endpoint = next(
                p
                for p in checks["boundaries"]
                if p["region"] == region
                and p["angle"] == angle
                and p["longitude"] == longitude
                and p["leg"] == endpoint_leg
                and p["lower"]
                and p["degree"] == degree
            )
            electric = np.asarray(endpoint["electric"]).T
            scale = np.maximum(
                np.linalg.norm(electric, axis=0), np.linalg.norm(electric - defect, axis=0)
            )
            results.append(
                dict(
                    region=region,
                    angle=angle,
                    longitude=longitude,
                    leg=leg,
                    source_order=order,
                    ribbon_order=row["ribbon_order"],
                    complete_lower_potential_flux_rate=direct_flux[:, :nt].tolist(),
                    harmonic_lower_potential_flux_rate=harmonic_flux.tolist(),
                    corrected_ribbon_flux_rate=flux.tolist(),
                    relative_electric_defect=(np.linalg.norm(defect, axis=0) / scale).tolist(),
                    manufactured_harmonic_max_error=float(
                        np.max(abs(direct_flux[:, nt:] - exact_check))
                    ),
                )
            )
            print(
                "Complete lower ribbon",
                region,
                angle,
                leg,
                order,
                results[-1]["relative_electric_defect"],
                flush=True,
            )
    return results


def main():
    """Reproject free potentials; do not alter or refit a trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="*", default=[48, 64])
    parser.add_argument("--normal-orders", type=int, nargs="+", default=[])
    parser.add_argument("--ribbon-source-orders", type=int, nargs="+", default=[])
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.orders and not args.normal_orders and not args.ribbon_source_orders:
        parser.error("Choose projection, normal-trace or ribbon source orders.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite projection evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    checks = json.loads(args.checks.read_text())
    if (
        hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]
        or checks["history_sha256"] != report["sha256"]
    ):
        parser.error("Projection and boundary checks require the same saved history.")
    h = dict(np.load(args.history))
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc, uc = int(trial["upper_interface_start"]), len(trial["upper_potential_coordinates"])
    first, nt = lc + uc, len(h["times"])
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    ell = np.asarray(basis.n)
    rows, saved = [], {}
    for order in args.orders:
        delta = []
        for lower, name in ((True, "lower_jump"), (False, "upper_trace")):
            r, selected = (INNER, slice(0, lc)) if lower else (OUTER, slice(lc, first))
            rule = chart_quadrature(
                geometry,
                "inner" if lower else "upper",
                order=order,
                longitudes=args.longitudes,
                coordinate="endpoint_mu",
                radial_intervals=int(trial["lower_interface_intervals"]) if lower else None,
            )
            projected = np.zeros((len(ell), 2 * nt))
            for start in range(0, len(rule["points"]), 256):
                table = {k: v[start : start + 256] for k, v in rule.items()}
                gradient = potential_boundary_modes(
                    trial,
                    geometry,
                    table,
                    h["trial_projection"],
                    lower=lower,
                    amplitudes=amplitudes[selected],
                )
                if lower:
                    gradient = -np.cross(
                        table["points"] / INNER, gradient.transpose(2, 0, 1)
                    ).transpose(1, 2, 0)
                G = spherical_arrays(table["points"], basis)[3] / r
                projected += np.einsum(
                    "pck,pct,p->kt", G, gradient, table["weights"], optimize=True
                )
            projected /= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
            difference = projected - h[name][:, selected] @ amplitudes[selected]
            saved[f"{name}_correction_q{order}"] = difference
            delta.append(difference)
            print("Reprojected trajectory potentials", name, order, flush=True)
        for row in checks["boundaries"]:
            if row["degree"] != int(h["energy_degree"]):
                continue
            r = INNER if row["lower"] else OUTER
            labels = np.array([[row["angle"], row["longitude"], float(row["lower"])]])
            x = tube_jacobian(geometry[row["region"]], labels)[0][:, row["leg"]]
            Y = spherical_arrays(x, basis)[2][0]
            change = Y @ potential_modes(ell, r, *delta)[0, :, nt:]
            rate = np.array(row["normal_rate"]) + change
            residual = rate + row["electric_curl"]
            rows.append(
                dict(
                    region=row["region"],
                    angle=row["angle"],
                    leg=row["leg"],
                    lower=row["lower"],
                    order=order,
                    normal_rate=rate.tolist(),
                    faraday_defect=residual.tolist(),
                    relative_dynamic_rate_norm=float(
                        np.linalg.norm(residual[1:]) / np.linalg.norm(rate[1:])
                    ),
                    relative_normal_rate_change=float(
                        np.linalg.norm(change[1:]) / np.linalg.norm(rate[1:])
                    ),
                )
            )
    normal_results, ribbon_results = [], []
    if args.normal_orders or args.ribbon_source_orders:
        source_path = Path(steady["options"]["lower"])
        if (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            != steady["provenance"][str(source_path)]
        ):
            parser.error("Changed lower source traces.")
        with np.load(source_path) as source:
            if args.normal_orders:
                normal_results = lower_normal_control(
                    h, trial, geometry, checks["boundaries"], args.normal_orders, source
                )
            if args.ribbon_source_orders:
                ribbon_results = lower_ribbon_control(
                    h, trial, geometry, checks, args.ribbon_source_orders, source
                )
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        args.checks,
        steady_path,
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.normal_orders or args.ribbon_source_orders:
        paths.append(source_path)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=report["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        results=rows,
        lower_normal_control=normal_results,
        lower_ribbon_control=ribbon_results,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    if saved:
        np.savez_compressed(args.output.with_suffix(".npz"), **saved)
        result["arrays_sha256"] = hashlib.sha256(
            args.output.with_suffix(".npz").read_bytes()
        ).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
