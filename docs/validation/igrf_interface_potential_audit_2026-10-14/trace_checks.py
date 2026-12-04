"""Boundary, current and ribbon checks of one trace-energy history.

Boundary loads follow the saved representation: either analytic Green
traces or traces of the retained magnetic field. The latter is also
checked against the original transported current, not just itself.
Magnetic rates come from the saved ODE. The ribbon includes every
potential and current contribution. Different cutoffs evaluate the
same trajectory; they do not re-solve it or bound the omitted tail.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import (
    boundary_modes,
    cap_current_modes,
    closed_current_modes,
    lower_surface_jacobian,
    potential_boundary_modes,
    potential_work_moments,
)
from experiments.igrf.scalar_sources import lower_scalar_source
from experiments.igrf.spectral_energy import (
    contracted_current_sources,
    potential_modes,
    refined_current_coordinates,
)
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import endpoint_coordinates
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
    interpolate_lower_sources,
    interpolate_upper_sources,
    surface_curl_coefficients,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import drive_amplitude, source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    lower_potential_array,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_jacobian,
    tube_radius,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array
from trace_loads import boundary_load, boundary_rule


def boundary_work_checks(
    h,
    options,
    geometry,
    orders,
    longitudes,
    *,
    normal_rates=None,
    steady_potential_tests=False,
    test_amplitudes=None,
    check_energy=True,
):
    """Reintegrate loads on fixed states, without a dense work matrix.

    Contract current source columns before interpolation, then evaluate
    free potential gradients and constitutive laws on the new rule.
    This refines boundary work, not the prepared source approximation.
    Optionally integrate the weak surface curl against independent SH
    tests and compare with supplied magnetic ODE rates. No residual is
    fitted; integration by parts retains any distributional interface
    curl. With test_amplitudes, also integrate K_test dot E_total on
    each boundary. These are bilinear weak equations, not energies:
    the Hall contribution must not be symmetrized away.
    Set check_energy=False for a steady boundary solve that has no
    magnetic energy assembly yet; only boundary work is then returned.
    """
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc, uc = int(trial["upper_interface_start"]), len(trial["upper_potential_coordinates"])
    first, base_count = lc + uc, h["coordinates"].shape[1]
    closed_count = (options["closed_degree"] + 1) * (
        2 * options["closed_longitude_degree"] + 1
    ) - 100
    nt = len(h["times"])
    all_amplitudes = h["state"].T
    if test_amplitudes is not None:
        all_amplitudes = np.column_stack((all_amplitudes, test_amplitudes))
    amplitudes = all_amplitudes[first:]
    reconstructed = "boundary_trace_coefficients" in h
    if reconstructed:
        basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
        load_coefficients = h["boundary_trace_coefficients"] @ all_amplitudes
    else:
        raw = h["coordinates"] @ amplitudes[:base_count]
        lifting = h["lifting"] @ amplitudes[:base_count]
        cap = dict(np.load(options["cap_current_sources"]))
        closed = dict(np.load(options["closed_current_sources"]))
    field, drive = igrf_snapshot(), drive_amplitude(h["times"])
    result = {order: dict(order=order, longitudes=longitudes) for order in orders}
    if normal_rates is not None:
        basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
        ell = np.asarray(basis.n)
        norm = 4 * np.pi / (2 * ell + 1)
    for lower, domain in ((True, "inner"), (False, "upper")):
        previous_curl = None
        if not reconstructed:
            source = dict(np.load(options["lower" if lower else "upper"]))
            for key in ("points", "labels", "region", "leg"):
                np.testing.assert_array_equal(cap[domain + "_" + key], source[key])
            if lower:
                particular = source["sheet_current"] @ raw
                particular += (
                    closed["closed_current"] @ amplitudes[base_count : base_count + closed_count]
                )
                gradient = source["footprint_potential"][:, 4:7] @ lifting
                conforming = str(h.get("lower_lifting_interpolation", "")).startswith(
                    "conforming-"
                )
                if conforming:
                    scalar, scalar_grid, interpolation = lower_scalar_source(
                        h, source, amplitudes=amplitudes[:base_count]
                    )
                if "lower_current_values" in h:
                    cf_scalar, _, cf_interpolation = lower_scalar_source(
                        h, source, kind="current", amplitudes=amplitudes
                    )
            else:
                particular = upper_boundary_source_field(source) @ raw
            particular += cap[domain + "_cap_current"] @ amplitudes[base_count + closed_count :]
        for order in orders:
            if reconstructed:
                rule = boundary_rule(geometry, lower=lower, order=order, longitudes=longitudes)
            else:
                rule = chart_quadrature(
                    geometry,
                    domain,
                    order=order,
                    longitudes=longitudes,
                    coordinate="endpoint_mu",
                    radial_intervals=int(trial["lower_interface_intervals"]) if lower else None,
                    radial_breakpoints=h.get("lower_source_breakpoints", ()) if lower else (),
                )
                if lower:
                    load = (
                        interpolate_lower_potential_gradient(
                            cf_scalar,
                            scalar_grid,
                            rule,
                            lower_surface_jacobian(geometry, rule),
                            **cf_interpolation,
                        )
                        if "lower_current_values" in h
                        else interpolate_lower_sources(particular, source, rule)
                    )
                    jump = (
                        interpolate_lower_potential_gradient(
                            scalar,
                            scalar_grid,
                            rule,
                            lower_surface_jacobian(geometry, rule),
                            **interpolation,
                        )
                        if conforming
                        else interpolate_lower_sources(gradient, source, rule)
                    )
                    load += np.cross(rule["points"] / INNER, jump.transpose(2, 0, 1)).transpose(
                        1, 2, 0
                    )
                    free_amplitudes = all_amplitudes[:lc]
                else:
                    q, nv = (len(np.unique(source["labels"][:, i])) for i in (0, 1))
                    mu = np.sin(rule["labels"][: order * longitudes : longitudes, 0])
                    load = interpolate_upper_sources(
                        particular.reshape(2, q, nv, 3, -1), mu, longitudes
                    ).reshape(len(rule["points"]), 3, -1)
                    free_amplitudes = all_amplitudes[lc:first]
            loss, work = np.zeros(len(drive)), np.zeros(len(drive))
            if test_amplitudes is not None:
                test_work = np.zeros((test_amplitudes.shape[1], nt))
            if steady_potential_tests:
                steady_residual = np.zeros(lc if lower else uc)
            if normal_rates is not None:
                curl = np.zeros_like(normal_rates[domain])
            for start in range(0, len(rule["points"]), 256):
                table = {k: v[start : start + 256] for k, v in rule.items()}
                if reconstructed:
                    value = boundary_load(
                        basis, load_coefficients[int(not lower)], table["points"]
                    )
                else:
                    value = load[start : start + 256] + potential_boundary_modes(
                        trial,
                        geometry,
                        table,
                        h["trial_projection"],
                        lower=lower,
                        amplitudes=free_amplitudes,
                    )
                K, E, forcing = boundary_electric(
                    field, table["points"], value, sheet_current=value if lower else None
                )
                if test_amplitudes is not None:
                    test_work += np.einsum(
                        "pci,pct,p->it",
                        K[..., nt:],
                        E[..., :nt] + forcing[..., None] * drive,
                        table["weights"],
                    )
                K, E = K[..., :nt], E[..., :nt]
                loss += np.einsum("pct,pct,p->t", K, E, table["weights"])
                work += np.einsum("pct,pc,p->t", K, forcing, table["weights"]) * drive
                if steady_potential_tests:
                    steady_residual += potential_work_moments(
                        trial,
                        geometry,
                        table,
                        h["trial_projection"],
                        E[..., 0] + forcing * drive[0],
                        lower=lower,
                    )
                if normal_rates is not None:
                    curl += surface_curl_coefficients(
                        table["points"], table["weights"], E + forcing[..., None] * drive, basis
                    )
            result[order][domain + "_loss"] = loss.tolist()
            result[order][domain + "_drive_work"] = work.tolist()
            if test_amplitudes is not None:
                result[order][domain + "_test_work"] = test_work.tolist()
            if steady_potential_tests:
                selected = slice(0, lc) if lower else slice(lc, first)
                metric = (h["D"] + h["D"].T)[selected, selected] / 2
                scale = h["state"][0] @ h["D"] @ h["state"][0]
                assembled = (h["D"] @ h["state"][0] + h["f"] * drive[0])[selected]
                difference = steady_residual - assembled
                result[order][domain + "_steady_potential_work_residual"] = dict(
                    relative_dual_work_norm=float(
                        np.sqrt(steady_residual @ np.linalg.solve(metric, steady_residual) / scale)
                    ),
                    relative_assembly_difference_dual_work_norm=float(
                        np.sqrt(difference @ np.linalg.solve(metric, difference) / scale)
                    ),
                    maximum_absolute_moment=float(np.max(abs(steady_residual))),
                    moments=steady_residual.tolist(),
                    assembled_moments=assembled.tolist(),
                    scope="Free-potential tests only; FAC tests and source quadrature are not refined here.",
                )
            if normal_rates is not None:
                rate = normal_rates[domain]
                defect = rate + curl
                scale = np.sqrt(np.sum(norm[:, None] * rate[:, 1:] ** 2))
                # For this linear, fixed-load benchmark, d(t)*x(0)
                # is the instantaneous steady solution. Decompose the
                # measured error, not the evolved fields: subtracting
                # this term is NOT a corrected Faraday diagnostic.
                steady_defect = curl[:, :1] * (drive[1:] / drive[0])
                transient_defect = defect[:, 1:] - steady_defect
                bands = []
                degree_bands = [(1, 16), (17, 24), (25, 32), (33, 48), (49, 64), (1, 64)]
                if int(h["energy_degree"]) > 64:
                    degree_bands += [(65, int(h["energy_degree"])), (1, int(h["energy_degree"]))]
                for low, high in degree_bands:
                    keep = (ell >= low) & (ell <= high)
                    if not np.any(keep):
                        continue
                    bands.append(
                        dict(
                            degrees=[low, min(high, int(h["energy_degree"]))],
                            relative_defect_to_full_dynamic_rate=float(
                                np.sqrt(np.sum(norm[keep, None] * defect[keep, 1:] ** 2)) / scale
                            ),
                            steady_curl_norm=float(
                                np.sqrt(np.sum(norm[keep] * curl[keep, 0] ** 2))
                            ),
                            steady_contribution_to_dynamic_rate_norm=float(
                                np.sqrt(np.sum(norm[keep, None] * steady_defect[keep] ** 2))
                                / scale
                            ),
                            transient_contribution_to_dynamic_rate_norm=float(
                                np.sqrt(np.sum(norm[keep, None] * transient_defect[keep] ** 2))
                                / scale
                            ),
                            steady_transient_cross_term_over_rate_squared=float(
                                2
                                * np.sum(
                                    norm[keep, None] * steady_defect[keep] * transient_defect[keep]
                                )
                                / scale**2
                            ),
                            relative_quadrature_change=None
                            if previous_curl is None
                            else float(
                                np.sqrt(
                                    np.sum(
                                        norm[keep, None]
                                        * (curl[keep, 1:] - previous_curl[keep, 1:]) ** 2
                                    )
                                )
                                / scale
                            ),
                        )
                    )
                result[order][domain + "_weak_faraday"] = bands
                # Preserve signed coefficients: band norms alone cannot
                # locate a defect or distinguish cancellation from
                # convergence. These are measured fields, never a fit.
                result[order][domain + "_weak_fields"] = dict(
                    degree=int(h["energy_degree"]),
                    normal_rate=rate.tolist(),
                    electric_curl=curl.tolist(),
                )
                previous_curl = curl
            print("Integrated trajectory boundary work", domain, order, flush=True)
    if not check_energy:
        return list(result.values())
    reference = energy_check(h, h["state"], h["rate"], h["times"])
    for row in result.values():
        loss = np.array(row["inner_loss"]) + row["upper_loss"]
        drive_work = np.array(row["inner_drive_work"]) + row["upper_drive_work"]
        rate = np.array(reference["energy_rate"])
        row["relative_loss_change_from_assembly"] = (
            (loss - reference["loss"]) / reference["loss"]
        ).tolist()
        row["relative_drive_change_from_assembly"] = (
            (drive_work - reference["drive_work"]) / reference["drive_work"]
        ).tolist()
        row["relative_balance_with_assembled_energy"] = (
            abs(rate + loss + drive_work) / (abs(rate) + abs(loss) + abs(drive_work))
        ).tolist()
    return list(result.values())


def main():
    """Check a completed trajectory; never fit its residuals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[48, 64])
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument(
        "--ribbon-order",
        type=int,
        nargs="*",
        default=[24, 48, 72],
        help="Ribbon integration orders; pass the flag alone for endpoint checks only.",
    )
    parser.add_argument("--green-order", type=int, default=72)
    parser.add_argument("--step", type=float, default=2e-4)
    parser.add_argument(
        "--work-orders",
        type=int,
        nargs="+",
        help="Defaults to 24,48 for analytic work. Weak/reconstructed checks start at max(64/80, harmonic degree), then add 16. Refine independently: these are not error guarantees.",
    )
    parser.add_argument("--work-longitudes", type=int, default=192)
    parser.add_argument("--steady-potential-tests", action="store_true")
    parser.add_argument(
        "--steady-only",
        action="store_true",
        help="Solve D*x=-f and check boundary work without an energy matrix or dynamics.",
    )
    parser.add_argument(
        "--weak-only",
        action="store_true",
        help="Check work and harmonic Faraday moments; omit expensive local and ribbon probes.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite trajectory evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        Path(report["options"]["steady"]),
        Path(report["options"]["sources"]),
    ]
    h = dict(np.load(args.history))
    if args.work_orders is None:
        if "boundary_trace_coefficients" in h or args.weak_only:
            minimum = 80 if "boundary_trace_coefficients" in h else 64
            order = max(minimum, int(h["energy_degree"]))
            args.work_orders = [order, order + 16]
        else:
            args.work_orders = [24, 48]
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("Trajectory differs from its recorded hash.")
    if not args.steady_only and (
        "times" not in h or not report["energy_resolution"]["numerically_resolved"]
    ):
        parser.error("This energy assembly has no resolved dynamic trajectory.")
    steady = json.loads(paths[2].read_text())
    options = steady["options"]
    paths.append(Path(options["geometry"]))
    for path in paths[2:]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    work_paths = [
        Path(options[key])
        for key in ("lower", "upper", "closed_current_sources", "cap_current_sources")
    ]
    for path in work_paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed boundary work input: {path}")
    geometry = {}
    with np.load(paths[-1]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    if args.steady_only:
        paths += [
            *work_paths,
            Path(__file__),
            Path(__file__).with_name("steady_geometry.py"),
            *Path("scripts/tools").glob("check_igrf_*.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        h["times"] = np.array([0.0])
        h["state"] = np.linalg.solve(h["D"], -h["f"])[None]
        work = boundary_work_checks(
            h,
            options,
            geometry,
            args.work_orders,
            args.work_longitudes,
            steady_potential_tests=True,
            check_energy=False,
        )
        result = dict(
            scope="Independent steady boundary work; no magnetic energy or dynamic validation.",
            full_model_accepted=False,
            source_sha256=report["sha256"],
            relative_algebraic_residual=float(
                np.linalg.norm(h["D"] @ h["state"][0] + h["f"]) / np.linalg.norm(h["f"])
            ),
            boundary_work=work,
            options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            provenance=provenance,
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print("Saved independent steady check", args.output, flush=True)
        return
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    S, p, m = refined_current_coordinates(
        h["coordinates"],
        options["closed_degree"],
        options["closed_longitude_degree"],
        h["cap_coordinates"],
        options["cap_longitude_degree"],
    )
    lc, uc = int(trial["upper_interface_start"]), len(trial["upper_potential_coordinates"])
    first, nt = lc + uc, len(h["times"])
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    raw = S @ amplitudes[first:]
    reconstructed = "boundary_trace_coefficients" in h
    conforming = str(h.get("lower_lifting_interpolation", "")).startswith("conforming-")
    if conforming and not args.weak_only:
        # Evaluate the exact source representation used in this solve.
        # Fresh Green-source samples would test a different boundary
        # load; source-refinement studies must keep that distinction.
        lower_source = dict(np.load(options["lower"]))
        current = amplitudes[first:]
        base_count = h["coordinates"].shape[1]
        closed_count = (options["closed_degree"] + 1) * (
            2 * options["closed_longitude_degree"] + 1
        ) - 100
        lower_current = lower_source["sheet_current"] @ (h["coordinates"] @ current[:base_count])
        with np.load(options["closed_current_sources"]) as sources:
            lower_current += (
                sources["closed_current"] @ current[base_count : base_count + closed_count]
            )
        with np.load(options["cap_current_sources"]) as sources:
            lower_current += sources["inner_cap_current"] @ current[base_count + closed_count :]
        lower_scalar, scalar_grid, interpolation = lower_scalar_source(
            h, lower_source, amplitudes=current[:base_count]
        )
        if "lower_current_values" in h:
            cf_scalar, _, cf_interpolation = lower_scalar_source(
                h, lower_source, kind="current", amplitudes=current
            )
    full_current = contracted_current_sources(report, amplitudes, int(h["energy_degree"]))
    np.testing.assert_array_equal(full_current["current_coordinates"], S)
    full = full_current["basis"]
    paths += [Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])]
    field, drive = igrf_snapshot(), drive_amplitude(h["times"])
    step = args.step
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    currents, potentials = {}, {}
    potential_degrees = np.asarray(
        SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy").n
    )
    for degree in args.degrees:
        if degree > int(h["energy_degree"]):
            parser.error("Check cutoff exceeds the saved magnetic continuation.")
        basis = SHBasis(degree, degree, legendre_method="scipy")
        # Contract states/rates before radial reconstruction, exactly.
        currents[degree] = dict(
            basis=basis,
            source="independent-segments",
            current_field="free",
            coefficients=full_current["coefficients"][:, :, np.asarray(full.n) <= degree],
            current_coordinates=S,
        )
        selected = potential_degrees <= degree
        potentials[degree] = (
            h["lower_jump"][selected] @ amplitudes,
            h["upper_trace"][selected] @ amplitudes,
        )
    if reconstructed:
        boundary_basis = SHBasis(
            int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy"
        )
        load_coefficients = h["boundary_trace_coefficients"] @ amplitudes
    paths += [
        *work_paths,
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("trace_loads.py"),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("conforming_sources.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    rows, ribbons = [], []
    probes = (("closed", 0.8, 1.3), ("closed", 1.3, 2.4), ("cap", 0.15, 1.7), ("cap", 0.4, 0.7))
    for region, angle, longitude in () if args.weak_only else probes:
        for cap_leg in (0,) if region == "closed" else (0, 1):
            ends = []
            for leg, lower in (
                ((0, True), (1, True))
                if region == "closed"
                else ((cap_leg, False), (cap_leg, True))
            ):
                labels = np.array([angle, longitude, float(lower)]) + offsets
                x, jac = tube_jacobian(geometry[region], labels)
                x, jac = x[:, leg], jac[:, :, leg]
                table = dict(
                    points=x,
                    labels=labels,
                    region=np.full(len(x), int(region == "cap")),
                    leg=np.full(len(x), leg),
                )
                if reconstructed:
                    load = boundary_load(boundary_basis, load_coefficients[int(not lower)], x)
                elif conforming and lower:
                    load = (
                        interpolate_lower_potential_gradient(
                            cf_scalar, scalar_grid, table, jac[:, :2], **cf_interpolation
                        )
                        if "lower_current_values" in h
                        else evaluate_lower_source_interpolant(
                            lower_current, lower_source, labels, table["region"], table["leg"]
                        )
                    )
                    gradient = interpolate_lower_potential_gradient(
                        lower_scalar, scalar_grid, table, jac[:, :2], **interpolation
                    )
                    load += np.cross(x / INNER, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
                    load += potential_boundary_modes(
                        trial,
                        geometry,
                        table,
                        h["trial_projection"],
                        lower=True,
                        amplitudes=amplitudes[:lc],
                    )
                else:
                    if lower:
                        table["sheet_current"] = lower_sheet_current_array(
                            geometry,
                            table,
                            order=args.source_order,
                            radial_degree=3,
                            longitude_degree=12,
                        )
                        table["footprint_potential"], _ = lower_potential_array(
                            field,
                            geometry,
                            table,
                            order=args.source_order,
                            radial_degree=3,
                            longitude_degree=12,
                            inner_trace=True,
                            transmission_lifting=True,
                            grazing_lifting=True,
                        )
                        table["closed_current"] = closed_current_modes(
                            geometry,
                            table,
                            options["closed_degree"],
                            source_order=args.source_order,
                            longitude_degree=options["closed_longitude_degree"],
                        )
                    else:
                        table["curl_free_current"] = upper_curl_free_current_array(
                            geometry,
                            table,
                            order=args.source_order,
                            radial_degree=3,
                            longitude_degree=12,
                        )
                        table["upper_potential"], _ = grazing_potential_array(
                            tube_sheet_geometry(geometry["cap"]),
                            x,
                            longitude_degree=12,
                            probe_longitudes=np.unique(labels[:, 1]),
                        )
                        table["source_field"] = upper_boundary_source_field(table)
                    table["cap_current"] = cap_current_modes(
                        geometry,
                        table,
                        h["cap_coordinates"],
                        source_order=args.source_order,
                        longitude_degree=options["cap_longitude_degree"],
                        lower=lower,
                    )
                    modes = boundary_modes(
                        trial,
                        geometry,
                        table,
                        h["trial_projection"],
                        h["coordinates"],
                        h["lifting"],
                        lower=lower,
                        closed_degree=options["closed_degree"],
                        closed_longitude_degree=options["closed_longitude_degree"],
                    )
                    active = np.r_[
                        np.arange(lc) if lower else np.arange(lc, first),
                        np.arange(first, len(h["H"])),
                    ]
                    load = modes @ amplitudes[active]
                K, E, forcing = boundary_electric(
                    field, x, load, sheet_current=load if lower else None
                )
                E = E[..., :nt] + forcing[..., None] * drive
                radius = INNER if lower else OUTER
                n, b = x / radius, field(x[:1])[0][0]
                b /= np.linalg.norm(b)
                ja, jv = jac[0, :2]
                area = n[0] @ np.cross(ja, jv)
                derivative = np.einsum(
                    "s,asct->act", [1, -8, 8, -1], E[1:].reshape(2, 4, 3, nt)
                ) / (12 * step)
                curl = (jv @ derivative[0] - ja @ derivative[1]) / area
                rotated = np.cross(n, K.transpose(2, 0, 1)).transpose(1, 2, 0)
                derivative = np.einsum(
                    "s,asct->act", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3, 2 * nt)
                ) / (12 * step)
                divergence = (jv @ derivative[0] - ja @ derivative[1]) / area
                start = 0 if region == "closed" else (1 + leg) * (p + 1) * (2 * m + 1)
                alpha = (
                    source_profile(
                        region,
                        np.array([endpoint_coordinates(region, angle)[0]]),
                        np.array([longitude]),
                        p,
                        m,
                        cap_profile="grazing",
                    )[0]
                    @ raw[start : start + (p + 1) * (2 * m + 1)]
                )
                jr = alpha * (field(x[:1])[0][0] @ n[0])
                continuity = divergence + (jr if lower else -jr)
                for degree, current in currents.items():
                    basis, ell = current["basis"], np.asarray(current["basis"].n)
                    B = magnetic_field_coefficients(
                        current, [radius], quadrature_order=args.green_order
                    )[0]
                    B += potential_modes(ell, radius, *potentials[degree])
                    Y = spherical_arrays(x[:1], basis)[2][0]
                    rate = Y @ B[0, :, nt:]
                    rows.append(
                        dict(
                            region=region,
                            angle=angle,
                            longitude=longitude,
                            leg=leg,
                            lower=lower,
                            degree=degree,
                            normal_rate=rate.tolist(),
                            electric=E[0].T.tolist(),
                            electric_curl=curl.tolist(),
                            faraday_defect=(rate + curl).tolist(),
                            relative_dynamic_rate_norm=float(
                                np.linalg.norm((rate + curl)[1:]) / np.linalg.norm(rate[1:])
                            ),
                            steady_curl_relative=float(
                                abs(curl[0]) * radius / np.linalg.norm(E[0, :, 0])
                            ),
                            current_continuity_state_and_rate=(
                                abs(continuity) * radius / np.linalg.norm(K[0], axis=0)
                            ).tolist(),
                            ideality_relative=(
                                abs(b @ E[0]) / np.linalg.norm(E[0], axis=0)
                            ).tolist(),
                        )
                    )
                ends.append((E[0], jac[0], b))
            e0, j0, _ = ends[0]
            e1, j1, b1 = ends[1]
            for ribbon_order in args.ribbon_order:
                nodes, weights = roots_legendre(ribbon_order)
                labels = np.column_stack(
                    (np.full(len(nodes), angle), np.full(len(nodes), longitude), (nodes + 1) / 2)
                )
                points, jac = tube_jacobian(geometry[region], labels)
                radii = tube_radius(region, labels[:, 0], labels[:, 2])[0]
                legs = ((0, -1), (1, 1)) if region == "closed" else ((cap_leg, 1),)
                for degree, current in currents.items():
                    basis, ell = current["basis"], np.asarray(current["basis"].n)
                    chi, U = (value[:, nt:] for value in potentials[degree])
                    rate_current = dict(current, coefficients=current["coefficients"][..., nt:])
                    flux = np.zeros((2, nt))
                    for leg, sign in legs:
                        _, normal, Y, G = spherical_arrays(points[:, leg], basis)
                        for i, radius in enumerate(radii):
                            B = magnetic_field_coefficients(
                                rate_current, [radius], quadrature_order=args.green_order
                            )[0] + potential_modes(ell, radius, chi, U)
                            value = (
                                normal[i, :, None] * (Y[i] @ B[0])
                                + G[i] @ B[1]
                                + np.cross(normal[i], G[i].T).T @ B[2]
                            )
                            flux += (
                                sign
                                * weights[i]
                                / 2
                                * np.cross(jac[i, 2, leg], jac[i, :2, leg])
                                @ value
                            )
                    covector = j1[:2] @ e1 - j0[:2] @ e0 + flux
                    defect = np.linalg.solve(
                        np.vstack((j1[:2], b1)), np.vstack((covector, np.zeros(nt)))
                    )
                    scale = np.maximum(
                        np.linalg.norm(e1, axis=0), np.linalg.norm(e1 - defect, axis=0)
                    )
                    ribbons.append(
                        dict(
                            region=region,
                            angle=angle,
                            longitude=longitude,
                            leg=cap_leg,
                            degree=degree,
                            ribbon_order=ribbon_order,
                            ribbon_flux_rate=flux.tolist(),
                            endpoint_covector_difference=(j1[:2] @ e1 - j0[:2] @ e0).tolist(),
                            relative_electric_defect=(
                                np.linalg.norm(defect, axis=0) / scale
                            ).tolist(),
                        )
                    )
            print("Checked trajectory", region, angle, cap_leg, flush=True)
    normal_rates = None
    if args.weak_only:
        degree = int(h["energy_degree"])
        if degree not in currents:
            parser.error("Weak checks need the history's full magnetic cutoff in --degrees.")
        ell = np.asarray(currents[degree]["basis"].n)
        normal_rates = {}
        for radius, domain in ((INNER, "inner"), (OUTER, "upper")):
            B = magnetic_field_coefficients(
                currents[degree], [radius], quadrature_order=args.green_order
            )[0] + potential_modes(ell, radius, *potentials[degree])
            normal_rates[domain] = B[0, :, nt:]
    work_checks = boundary_work_checks(
        h,
        options,
        geometry,
        args.work_orders,
        args.work_longitudes,
        normal_rates=normal_rates,
        steady_potential_tests=args.steady_potential_tests,
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                times=h["times"].tolist(),
                history_sha256=report["sha256"],
                boundary_representation=(
                    "reconstructed"
                    if reconstructed
                    else "conforming-lower-scalar"
                    if conforming
                    else "analytic"
                ),
                boundaries=rows,
                ribbons=ribbons,
                boundary_work=work_checks,
                boundary_work_scope=(
                    "Reconstructed magnetic traces, with refined surface quadrature."
                    if reconstructed
                    else "Refined surface quadrature; prepared Green source traces held fixed."
                ),
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
