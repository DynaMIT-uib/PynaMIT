"""Separate lower-current interpolation error from the physical FAC law.

Keep one saved trajectory, its conforming scalar lifting and free
potentials fixed. Compare the prepared Cartesian CF-current interpolant
with fresh, contracted Green integrals. Check div(K_cf) + j_r and the
zero divergence of both rotated scalar gradients separately. Refine
source quadrature and the diagnostic differentiation step independently.
This changes no boundary work, magnetic field, state or evolution.
With --steady-only, solve the prepared D*x=-f instead: local curl(E)
must then vanish without reference to a magnetic-energy matrix. This
separates steady boundary closure from the subsequent dynamic checks.
The optional log-free control restricts that steady trial only and
reports the resulting defect in the original, unrestricted equations.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import (
    steady_logarithmic_control,
    surface_curl_at_probe,
    surface_loop_quadrature,
)
from experiments.igrf.boundary_geometry import potential_boundary_modes
from experiments.igrf.scalar_sources import lower_footprint_derivatives, lower_scalar_source
from experiments.igrf.spectral_energy import refined_current_coordinates
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import endpoint_coordinates
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
    lower_potential_endpoints,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import closed_refinement_traces
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, footprint_transmission_factor
from scripts.tools.check_igrf_tube_field import (
    lower_current_potential,
    tube_jacobian,
    tube_sheet_geometry,
)


def main():
    """Diagnose each source term on the same physical samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--steady-only",
        action="store_true",
        help="Solve the prepared steady load and test local closure without magnetic energy.",
    )
    parser.add_argument(
        "--steady-refinement",
        type=Path,
        help="Check a coupled closed-knot refinement of this preparation; requires --steady-only.",
    )
    parser.add_argument("--orders", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--steps", type=float, nargs="+", default=[2e-4, 1e-4])
    parser.add_argument(
        "--paired-sources",
        type=Path,
        help="Also test an existing scalar/gradient source table; no re-solve.",
    )
    parser.add_argument(
        "--conforming-paired",
        action="store_true",
        help="Join the candidate's scalar traces while retaining its Hermite samples.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--interface-probes",
        action="store_true",
        help="Check the interior of each endpoint extension against fresh source integrals.",
    )
    parser.add_argument(
        "--interpolation-only",
        action="store_true",
        help="Check interpolated div(K)+j against the physical FAC law without repeating Green integrals.",
    )
    parser.add_argument(
        "--probe-grid",
        type=int,
        nargs=2,
        metavar=("ANGLES", "LONGITUDES"),
        help="Independent Gauss-angle and shifted-longitude probes in both regions.",
    )
    parser.add_argument(
        "--probe-indices",
        type=int,
        nargs="+",
        help="Check selected points of the declared probe set.",
    )
    parser.add_argument(
        "--loop-half-widths",
        type=float,
        nargs=2,
        action="append",
        metavar=("ANGLE", "LONGITUDE"),
        help="Also integrate steady E.dx on chart rectangles of these half-widths (radians).",
    )
    parser.add_argument("--loop-orders", type=int, nargs="+", default=[16, 32])
    parser.add_argument(
        "--steady-without-logarithms",
        action="store_true",
        help="Diagnostic only: exclude free logarithmic curvature from the steady trial, not dynamics.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite source-current evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("Supply the unchanged trajectory.")
    h = dict(np.load(args.history))
    if args.steady_only:
        h["times"] = np.array([0.0])
        h["state"] = np.linalg.solve(h["D"], -h["f"])[None]
        h["rate"] = np.zeros_like(h["state"])
    elif not report.get("solved", False) or "state" not in h:
        parser.error("Supply a completed trajectory, or select --steady-only for prepared work.")
    if not str(h.get("lower_lifting_interpolation", "")).startswith("conforming-"):
        parser.error("This check requires the conforming scalar-source trajectory.")
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady input.")
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    paths = [args.history, args.history.with_suffix(".json"), steady_path]
    refinement = None
    if args.steady_refinement is not None:
        if not args.steady_only:
            parser.error("A steady refinement cannot replace a dynamic trajectory.")
        details = json.loads(args.steady_refinement.read_text())
        path = args.steady_refinement.with_suffix(".npz")
        if details["history_sha256"] != digest or not details["coupled_steady"]:
            parser.error("Supply a coupled refinement of this exact preparation.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != details["sha256"]:
            parser.error("Refined steady coefficients differ from their report.")
        refinement = dict(np.load(path))
        if "closed_knots" not in refinement:
            parser.error("This check requires a closed-knot scalar refinement.")
        h["state"] = refinement["state"][None]
        paths += [args.steady_refinement, path]
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        path = Path(options[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed source input: {path}")
        paths.append(path)
    paths += [
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("conforming_sources.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
    log_control = None
    if args.steady_without_logarithms:
        if (
            not args.steady_only
            or refinement is not None
            or not trial["lower_interface_logarithmic"]
            or "lower_potential_harmonics" in trial
        ):
            parser.error(
                "The log control requires an unrefined regional steady trial with log modes."
            )
        state, log_control = steady_logarithmic_control(h["D"], h["f"], trial)
        h["state"] = state[None]
        print("Restricted steady control", log_control, flush=True)
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    count, nt = h["coordinates"].shape[1], len(h["times"])
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    current = amplitudes[first:]
    S, p, m = refined_current_coordinates(
        h["coordinates"],
        options["closed_degree"],
        options["closed_longitude_degree"],
        h["cap_coordinates"],
        options["cap_longitude_degree"],
    )
    raw = S @ current
    source = dict(np.load(options["lower"]))
    # The transmission lifting retains its original p3/m12 cap/sheet
    # source profiles, independently of the enlarged FAC space.
    lifting_amplitudes = np.vstack((np.zeros((100, 2 * nt)), h["lifting"] @ current[:count]))
    saved_current = "lower_current_values" in h
    if args.loop_half_widths and (
        not args.steady_only
        or not args.interpolation_only
        or not saved_current
        or args.paired_sources
    ):
        parser.error(
            "Loop checks require the saved scalar-source steady/interpolation-only solve."
        )
    if saved_current:
        saved_cf, saved_grid, saved_cf_interpolation = lower_scalar_source(
            h, source, kind="current", amplitudes=current
        )
        saved_lifting, _, saved_lifting_interpolation = lower_scalar_source(
            h, source, amplitudes=current[:count]
        )
    else:
        prepared = source["sheet_current"] @ (h["coordinates"] @ current[:count])
        with np.load(options["closed_current_sources"]) as data:
            extra = data["closed_current"].shape[-1]
            prepared += data["closed_current"] @ current[count : count + extra]
        with np.load(options["cap_current_sources"]) as data:
            prepared += data["inner_cap_current"] @ current[count + extra :]
        scalar = source["footprint_potential"][:, 3] @ (h["lifting"] @ current[:count])
        endpoints = lower_potential_endpoints(scalar, source)
    with np.load(options["geometry"]) as data:
        geometry = {}
        for name in ("closed", "cap"):
            g = dict(
                region=name,
                **{k: data[f"{name}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=name,
                    orders=g["orders"],
                    coefficients=data[f"{name}_inner"],
                )
            }
            geometry[name] = g
    paired = None
    field = igrf_snapshot()
    paired_interfaces = []
    if args.paired_sources:
        preparation = json.loads(args.paired_sources.read_text())
        orders = preparation["options"]["scalar_grid_orders"]
        if not preparation["options"]["prepare_operators"] or len(orders) != 1:
            parser.error("Choose a full operator table with one declared scalar grid.")
        paired_path = args.paired_sources.with_suffix(f".scalar{orders[0]}.npz")
        for path in (paired_path, Path(options["geometry"])):
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != preparation["provenance"][str(path)]
            ):
                parser.error(f"Changed paired-source input: {path}")
        with np.load(paired_path) as data:
            np.testing.assert_array_equal(data["current_amplitudes"], S)
            np.testing.assert_array_equal(
                data["transmission_amplitudes"], np.vstack((np.zeros((100, count)), h["lifting"]))
            )
            currents = int(data["current_columns"])
            combination = np.zeros((currents + count, 4 * nt))
            combination[:currents, : 2 * nt] = current
            combination[currents:, 2 * nt :] = current[:count]
            paired = {k: data[k] for k in ("points", "labels", "region", "leg")}
            paired_values = data["potential"] @ combination
            paired_gradient = data["current"] @ combination
        paired_slopes = np.empty_like(paired_values)
        for region in ("closed", "cap"):
            selected = paired["region"] == int(region == "cap")
            a = paired["labels"][selected, 0]
            J = tube_jacobian(geometry[region], paired["labels"][selected])[1]
            dmu = np.cos(a)
            if region == "closed":
                dmu *= INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
            paired_slopes[selected] = (
                np.einsum(
                    "pc,pcf->pf",
                    J[np.arange(len(J)), 0, paired["leg"][selected]],
                    paired_gradient[selected],
                )
                / dmu[:, None]
            )
        paths += [args.paired_sources, paired_path]
        paired_endpoints = (
            lower_potential_endpoints(paired_values, paired, mu_derivatives=paired_slopes)
            if args.conforming_paired
            else None
        )
        paired_footprint_derivatives = None
        if args.conforming_paired:
            paired_footprint_derivatives = np.concatenate(
                (
                    lower_footprint_derivatives(
                        geometry,
                        paired,
                        paired_gradient[..., : 2 * nt],
                        paired_endpoints[..., : 2 * nt],
                        raw[3 * (p + 1) * (2 * m + 1) :].reshape(2, 2 * m + 1, -1),
                    ),
                    lower_footprint_derivatives(
                        geometry,
                        paired,
                        paired_gradient[..., 2 * nt :],
                        paired_endpoints[..., 2 * nt :],
                        lifting_amplitudes[-50:].reshape(2, 25, -1),
                        source_weight=lambda x, xv: footprint_transmission_factor(field, x, xv),
                    ),
                ),
                axis=-1,
            )
        # Accurate interior derivatives do not establish a conforming
        # magnetic source. Check both copies of each physical seam;
        # do not average them or repair the candidate in this audit.
        phi = np.unique(paired["labels"][:, 1])
        traces, grazing_slopes = {}, []
        for region in (0, 1):
            for leg in (0, 1):
                labels = np.column_stack(
                    (np.repeat([0.0, np.pi / 2], len(phi)), np.tile(phi, 2), np.ones(2 * len(phi)))
                )
                value, derivative = evaluate_lower_source_interpolant(
                    paired_values,
                    paired,
                    labels,
                    np.full(len(labels), region),
                    np.full(len(labels), leg),
                    derivatives=True,
                    mu_derivatives=paired_slopes,
                    endpoint_values=paired_endpoints,
                    footprint_derivatives=paired_footprint_derivatives,
                )
                traces[region, leg] = value.reshape(2, len(phi), -1)
                if region:
                    grazing_slopes.append(derivative[: len(phi), 0])
        source_rms = np.sqrt(np.mean(paired_values**2, axis=0))
        for name, jump in (
            ("closed equator", traces[0, 0][0] - traces[0, 1][0]),
            ("footprint leg 0", traces[0, 0][1] - traces[1, 0][0]),
            ("footprint leg 1", traces[0, 1][1] - traces[1, 1][0]),
            ("cap pole leg 0", traces[1, 0][1] - traces[1, 0][1].mean(axis=0)),
            ("cap pole leg 1", traces[1, 1][1] - traces[1, 1][1].mean(axis=0)),
        ):
            paired_interfaces.append(
                dict(name=name, maximum_scalar_mismatch=np.max(abs(jump), axis=0).tolist())
            )
        paired_trace_check = dict(
            columns="CF states, CF rates, lifting states, lifting rates",
            source_rms=source_rms.tolist(),
            interfaces=paired_interfaces,
            maximum_cap_grazing_angle_derivative=[
                np.max(abs(slope), axis=0).tolist() for slope in grazing_slopes
            ],
            scope=(
                "Conforming Hermite endpoint limits; interior values and slopes unchanged."
                if args.conforming_paired
                else "Unmodified Hermite endpoint limits; no joining or fitting."
            ),
        )
        # Across a separating curve, surface continuity also requires
        # [K_cf . nu] = -j_sheet, not just a single scalar value.
        # Keep the physical sheet flux from the transported FAC basis.
        sheet = tube_sheet_geometry(geometry["cap"])
        phase = np.exp(1j * phi[:, None] * sheet["orders"])
        flux = (phase @ sheet["flux"]).real
        profiles = source_profile("sheet", np.full_like(phi, OUTER), phi, 0, m)
        sheet_current = raw[3 * (p + 1) * (2 * m + 1) :].reshape(2, 2 * m + 1, -1)
        sheet_checks = []
        for distance in (1e-3, 1e-4, 1e-5):
            for leg in (0, 1):
                traces, lengths = [], []
                for region, angle in (("closed", np.pi / 2 - distance), ("cap", distance)):
                    labels = np.column_stack((np.full_like(phi, angle), phi, np.ones_like(phi)))
                    points, J = tube_jacobian(geometry[region], labels)
                    points, J = points[:, leg], J[:, :, leg]
                    target = dict(
                        points=points,
                        labels=labels,
                        region=np.full(len(phi), int(region == "cap")),
                        leg=np.full(len(phi), leg),
                    )
                    gradient = interpolate_lower_potential_gradient(
                        paired_values[:, : 2 * nt],
                        paired,
                        target,
                        J,
                        mu_derivatives=paired_slopes[:, : 2 * nt],
                        endpoint_values=paired_endpoints[..., : 2 * nt]
                        if paired_endpoints is not None
                        else None,
                        footprint_derivatives=paired_footprint_derivatives[..., : 2 * nt]
                        if paired_footprint_derivatives is not None
                        else None,
                    )
                    normal = points / INNER
                    tangent = J[:, 1] / np.linalg.norm(J[:, 1], axis=1)[:, None]
                    conormal = np.cross(tangent, normal)
                    conormal *= np.sign(np.einsum("pc,pc->p", conormal, J[:, 0]))[:, None]
                    traces.append(np.einsum("pc,pcf->pf", conormal, gradient))
                    lengths.append(np.linalg.norm(J[:, 1], axis=1))
                expected = (
                    (-1 if leg else 1)
                    * flux[:, None]
                    * (profiles @ sheet_current[leg])
                    / lengths[0][:, None]
                )
                jump = traces[1] - traces[0]
                sheet_checks.append(
                    dict(
                        leg=leg,
                        angle_distance=distance,
                        expected_sheet_density=expected.tolist(),
                        current_jump=jump.tolist(),
                        continuity_defect=(jump + expected).tolist(),
                    )
                )
        paired_trace_check["sheet_current_checks"] = sheet_checks
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    field, rows, interpolation_rows = igrf_snapshot(), [], []
    probes = [("closed", 0.8, 1.3), ("closed", 1.3, 2.4), ("cap", 0.15, 1.7), ("cap", 0.4, 0.7)]
    if args.probe_grid:
        if args.interface_probes:
            parser.error("Choose interface probes or a domain probe grid, not both.")
        na, nv = args.probe_grid
        angles = (roots_legendre(na)[0] + 1) * np.pi / 4
        longitudes = (np.arange(nv) + 0.37) * 2 * np.pi / nv
        probes = [
            (r, float(a), float(v)) for r in ("closed", "cap") for a in angles for v in longitudes
        ]
    if args.interface_probes:
        if paired is None and not saved_current:
            parser.error("Interface probes require a paired scalar source grid.")
        grid = paired if paired is not None else saved_grid
        radial_count = len(grid["points"]) // (4 * len(np.unique(grid["labels"][:, 1])))
        width = (roots_legendre(radial_count)[0][0] + 1) / 2
        probes = []
        for fraction in (0.25, 0.75, 1.25):
            mu = fraction * width
            probes.append(("cap", float(np.arcsin(mu)), 1.7))
            mu = 1 - mu
            probes.append(
                (
                    "closed",
                    float(np.arcsin(mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2)))),
                    1.7,
                )
            )
    if args.probe_indices is not None:
        if any(i < 0 or i >= len(probes) for i in args.probe_indices):
            parser.error("Probe index is outside the declared set.")
        probes = [probes[i] for i in args.probe_indices]

    def free_potential_current(table, jacobian):
        """Evaluate the original or refined free-potential current."""
        normal = table["points"] / INNER
        free = potential_boundary_modes(
            trial, geometry, table, h["trial_projection"], lower=True, amplitudes=amplitudes[:lc]
        )
        if refinement is not None:
            gradient = closed_refinement_traces(
                table["labels"],
                table["region"],
                table["leg"],
                jacobian,
                knots=refinement["closed_knots"],
                radial_degree=int(trial["lower_interface_order"]),
                radial_intervals=int(trial["lower_interface_intervals"]),
                longitude_degree=int(trial["lower_interface_longitude_degree"]),
            )[1]
            free[..., 0] += np.cross(normal, gradient @ refinement["added"])
        return free

    def saved_currents(table, jacobian):
        """Evaluate the three current terms at any lower samples."""
        cf = interpolate_lower_potential_gradient(
            saved_cf, saved_grid, table, jacobian, **saved_cf_interpolation
        )
        gradient = interpolate_lower_potential_gradient(
            saved_lifting, saved_grid, table, jacobian, **saved_lifting_interpolation
        )
        tied = np.cross(table["points"] / INNER, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
        return cf, tied, free_potential_current(table, jacobian)

    for region, angle, longitude in probes:
        for step in args.steps:
            offsets = np.vstack(
                (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
            )
            labels = np.array([angle, longitude, 1.0]) + offsets
            positions, jac = tube_jacobian(geometry[region], labels)
            for leg in (0, 1):
                points, J = positions[:, leg], jac[:, :, leg]
                n = points / INNER
                table = dict(
                    points=points,
                    labels=labels,
                    region=np.full(len(points), int(region == "cap")),
                    leg=np.full(len(points), leg),
                )
                if saved_current:
                    Kcf, Kchi, Kfree = saved_currents(table, J)
                else:
                    Kcf, derivative = evaluate_lower_source_interpolant(
                        prepared, source, labels, table["region"], table["leg"], derivatives=True
                    )
                    gradient = interpolate_lower_potential_gradient(
                        scalar, source, table, J, endpoint_values=endpoints
                    )
                    Kchi = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
                    Kfree = free_potential_current(table, J)
                total = Kcf + Kchi + Kfree
                scale = np.linalg.norm(total[0], axis=0) / INNER
                area = n[0] @ np.cross(J[0, 0], J[0, 1])
                if not saved_current:
                    # Legacy component interpolation has an analytic
                    # first derivative. Do not combine it with the new
                    # scalar-derived current, whose Hessian is tested
                    # by the independent difference stencil below.
                    rotated_derivative = np.cross(
                        J[0, :2] / INNER, Kcf[0].T[:, None, :]
                    ).transpose(1, 2, 0)
                    rotated_derivative += np.cross(
                        n[0], derivative[0].transpose(0, 2, 1)
                    ).transpose(0, 2, 1)
                    analytic_divergence = (
                        J[0, 1] @ rotated_derivative[0] - J[0, 0] @ rotated_derivative[1]
                    ) / area
                width = (p + 1) * (2 * m + 1)
                start = 0 if region == "closed" else (1 + leg) * width
                alpha = (
                    source_profile(
                        region,
                        np.array([endpoint_coordinates(region, angle)[0]]),
                        np.array([longitude]),
                        p,
                        m,
                        cap_profile="grazing",
                    )[0]
                    @ raw[start : start + width]
                )
                jr = alpha * (field(points[:1])[0][0] @ n[0])
                if paired is not None:
                    candidate_gradient = interpolate_lower_potential_gradient(
                        paired_values,
                        paired,
                        table,
                        J,
                        mu_derivatives=paired_slopes,
                        endpoint_values=paired_endpoints,
                        footprint_derivatives=paired_footprint_derivatives,
                    )
                    candidate_cf = candidate_gradient[..., : 2 * nt]
                    candidate_lifting = np.cross(
                        n, candidate_gradient[..., 2 * nt :].transpose(2, 0, 1)
                    ).transpose(1, 2, 0)
                if args.interpolation_only:
                    fields = np.stack(
                        (candidate_cf, candidate_lifting, Kfree)
                        if paired is not None
                        else (Kcf, Kchi, Kfree),
                        axis=-1,
                    )
                    rotated = np.cross(n, fields.transpose(2, 3, 0, 1)).transpose(2, 3, 0, 1)
                    divergence = surface_curl_at_probe(points, J, rotated, step)
                    load = fields.sum(axis=-1)
                    _, electric, _ = boundary_electric(field, points, load, sheet_current=load)
                    electric_curl = surface_curl_at_probe(points, J, electric, step)
                    _, component_electric, _ = boundary_electric(
                        field,
                        points,
                        fields.reshape(len(points), 3, -1),
                        sheet_current=fields.reshape(len(points), 3, -1),
                    )
                    component_curls = surface_curl_at_probe(
                        points, J, component_electric.reshape(fields.shape), step
                    )
                    interpolation_rows.append(
                        dict(
                            region=region,
                            angle=angle,
                            longitude=longitude,
                            leg=leg,
                            step=step,
                            current_over_radius=scale.tolist(),
                            radial_current=jr.tolist(),
                            cf_continuity=(divergence[:, 0] + jr).tolist(),
                            lifting_divergence=divergence[:, 1].tolist(),
                            free_divergence=divergence[:, 2].tolist(),
                            electric=electric[0].T.tolist(),
                            electric_curl=electric_curl.tolist(),
                            electric_over_radius=(
                                np.linalg.norm(electric[0], axis=0) / INNER
                            ).tolist(),
                            component_electric_curls=component_curls.tolist(),
                        )
                    )
                    continue
                for order in args.orders:
                    _, direct = lower_current_potential(
                        geometry, table, raw, order=order, radial_degree=p, longitude_degree=m
                    )
                    _, direct_gradient = lower_current_potential(
                        geometry,
                        table,
                        lifting_amplitudes,
                        order=order,
                        radial_degree=3,
                        longitude_degree=12,
                        source_weight=lambda x, xv: footprint_transmission_factor(field, x, xv),
                    )
                    direct_lifting = np.cross(n, direct_gradient.transpose(2, 0, 1)).transpose(
                        1, 2, 0
                    )
                    # Carry all fields through the same difference
                    # stencil, keeping each identity's defect separate.
                    fields = np.stack((Kcf, direct, Kchi, Kfree, direct_lifting), axis=-1)
                    if paired is not None:
                        fields = np.concatenate(
                            (fields, np.stack((candidate_cf, candidate_lifting), axis=-1)), axis=-1
                        )
                    rotated = np.cross(n, fields.transpose(2, 3, 0, 1)).transpose(2, 3, 0, 1)
                    divergence = surface_curl_at_probe(points, J, rotated, step)
                    alternatives = np.stack(
                        (
                            total,
                            direct + Kchi + Kfree,
                            Kcf + direct_lifting + Kfree,
                            direct + direct_lifting + Kfree,
                        ),
                        axis=-1,
                    )
                    if paired is not None:
                        alternatives = np.concatenate(
                            (alternatives, (candidate_cf + candidate_lifting + Kfree)[..., None]),
                            axis=-1,
                        )
                    _, electric, _ = boundary_electric(
                        field,
                        points,
                        alternatives.reshape(len(points), 3, -1),
                        sheet_current=alternatives.reshape(len(points), 3, -1),
                    )
                    electric = electric.reshape(alternatives.shape)
                    curl = surface_curl_at_probe(points, J, electric, step)
                    rows.append(
                        dict(
                            region=region,
                            angle=angle,
                            longitude=longitude,
                            leg=leg,
                            step=step,
                            order=order,
                            current_over_radius=scale.tolist(),
                            radial_current=jr.tolist(),
                            prepared_continuity=(divergence[:, 0] + jr).tolist(),
                            direct_continuity=(divergence[:, 1] + jr).tolist(),
                            analytic_prepared_continuity=None
                            if saved_current
                            else (analytic_divergence + jr).tolist(),
                            lifting_divergence=divergence[:, 2].tolist(),
                            free_divergence=divergence[:, 3].tolist(),
                            direct_lifting_divergence=divergence[:, 4].tolist(),
                            prepared_normal_current=(n[0] @ Kcf[0]).tolist(),
                            direct_normal_current=(n[0] @ direct[0]).tolist(),
                            current_change_norm=np.linalg.norm(
                                direct[0] - Kcf[0], axis=0
                            ).tolist(),
                            electric_curl_prepared=curl[:, 0].tolist(),
                            electric_curl_direct_cf=curl[:, 1].tolist(),
                            electric_curl_direct_lifting=curl[:, 2].tolist(),
                            electric_curl_direct_both=curl[:, 3].tolist(),
                        )
                    )
                    if paired is not None:
                        rows[-1].update(
                            paired_cf_continuity=(divergence[:, 5] + jr).tolist(),
                            paired_lifting_divergence=divergence[:, 6].tolist(),
                            electric_curl_paired=curl[:, 4].tolist(),
                        )
                    keep = np.arange(2 * nt) != nt
                    relative = np.abs(divergence[keep, 1] + jr[keep]) / (
                        np.abs(jr[keep]) + scale[keep]
                    )
                    print(
                        "Direct continuity",
                        region,
                        angle,
                        leg,
                        "order",
                        order,
                        "max scaled defect",
                        float(np.max(relative)),
                        flush=True,
                    )
                print("Checked lower current source", region, angle, leg, step, flush=True)
    loops = []
    for region, angle, longitude in probes if args.loop_half_widths else ():
        mu = np.unique(
            np.r_[
                h["lower_source_breakpoints"],
                np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1),
                refinement["closed_knots"] if refinement is not None else [],
            ]
        )
        breaks = np.arcsin(
            mu if region == "cap" else mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2))
        )
        for widths in args.loop_half_widths:
            for order in args.loop_orders:
                labels, weights, area_labels, area_weights = surface_loop_quadrature(
                    angle, longitude, widths, order, angle_breakpoints=breaks
                )
                positions, J = tube_jacobian(geometry[region], labels)
                area_points, area_J = tube_jacobian(geometry[region], area_labels)
                for leg in (0, 1):
                    points, jac = positions[:, leg], J[:, :, leg]
                    table = dict(
                        points=points,
                        labels=labels,
                        region=np.full(len(points), int(region == "cap")),
                        leg=np.full(len(points), leg),
                    )
                    K = sum(saved_currents(table, jac))
                    _, E, _ = boundary_electric(field, points, K, sheet_current=K)
                    dx = np.einsum("pa,pac->pc", weights, jac[:, :2])
                    circulation = np.einsum("pc,pcf->f", dx, E)
                    normal = points / INNER
                    Et = E - normal[..., None] * np.einsum("pc,pcf->pf", normal, E)[:, None]
                    scale = np.einsum(
                        "p,pf->f", np.linalg.norm(dx, axis=1), np.linalg.norm(Et, axis=1)
                    )
                    area = area_weights @ np.einsum(
                        "pc,pc->p",
                        area_points[:, leg] / INNER,
                        np.cross(area_J[:, 0, leg], area_J[:, 1, leg]),
                    )
                    loops.append(
                        dict(
                            region=region,
                            angle=angle,
                            longitude=longitude,
                            leg=leg,
                            half_widths=widths,
                            order=order,
                            circulation=circulation.tolist(),
                            electric_line_scale=scale.tolist(),
                            signed_area=float(area),
                            perimeter=float(np.linalg.norm(dx, axis=1).sum()),
                        )
                    )
                    print(
                        "Steady circulation",
                        region,
                        angle,
                        leg,
                        widths,
                        order,
                        float(abs(circulation[0]) / scale[0]),
                        flush=True,
                    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                source_sha256=digest if args.steady_only else None,
                history_sha256=None if args.steady_only else digest,
                refinement_sha256=details["sha256"] if refinement is not None else None,
                times=h["times"].tolist(),
                columns=(
                    "restricted steady control followed by zero rate; not the original steady or dynamic solve"
                    if log_control is not None
                    else (
                        "steady solution followed by exact zero rate; no dynamic validation"
                        if args.steady_only
                        else "states followed by ODE rates; the steady rate is roundoff, not a physical scale"
                    )
                ),
                component_order=["curl_free_current", "transmission_lifting", "free_potential"],
                paired_source_scope="Hermite source control only; no new magnetic field or re-solve is certified.",
                paired_trace_check=paired_trace_check if paired is not None else None,
                steady_logarithmic_control=log_control,
                results=rows,
                interpolation_results=interpolation_rows,
                steady_loop_results=loops,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
