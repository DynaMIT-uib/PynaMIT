"""Separate physical ribbon voltages on a cached coupled boundary state.

Measure E_t = grad(chi) + n cross grad(psi) on each complete sphere.
Neither curl-free electric fields nor endpoint compatibility is imposed.
Re-evaluate both Hodge parts and the physical load on the same ribbons;
retain their reconstruction error explicitly. These observed scalars
are not substituted into a solution or its current work equations.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_current import lower_current, upper_current
from circuit_sheet_work import lower_source_rings
from closed_hodge_check import CHARTS, UNIT, dual_vectors, fourier, hodge_fields, meridian, splines
from coupled_current_checks import fields, map_upper
from current_basis import CurrentBasis
from lower_surface_checks import path_knots
from lower_work_fields import digest
from patch_grid import patch_grid
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import INNER, OUTER, igrf_snapshot
from surface_form import SurfaceForm
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def current_work_parts(coefficients, rules, trial, geometry, field, basis):
    """Pair measured CF/DF electric fields with every current source.

    The source adjoint includes volume FACs, sheets, transmission terms
    and both source means. This is the existing work identity applied
    to separately observed electric scalars, not an independent physical
    check of that identity. Additional tests change no state.
    Values are source-weighted scalar moments in audit work units,
    not pointwise voltages or magnetic-energy error bounds.
    """
    coordinates = basis.coordinates(primitive=True)
    work = np.zeros((basis.count, 2))
    h = {"trial_" + key: value for key, value in trial.items()}
    for upper, (C, rule) in enumerate(zip(coefficients, rules, strict=True)):
        boundary = (
            upper_current(geometry, coordinates, rule[:4], degree=rule[4])
            if upper
            else lower_current(h, geometry, coordinates, field, rule[:4], degree=rule[4])
        )
        boundary.transform(basis.embedding)
        # Observe E_CF alone, then E_DF alone. Hodge batches store all
        # CF scalars followed by all DF scalars.
        parts = np.zeros((*C.shape[:-1], 4))
        parts[..., 0], parts[..., 3] = C[..., 0], C[..., 1]
        work += boundary.sign * boundary.source_adjoint(parts)
        print("Paired observed electric parts", upper, basis.count, flush=True)
    groups = {}
    for name, shape in basis.shapes.items():
        primitive = np.arange(basis.slices[name].start, basis.slices[name].stop)
        selected = np.searchsorted(basis.keep, primitive[primitive != basis.anchor])
        values = np.column_stack((work[selected], work[selected].sum(axis=1)))
        maximum = np.argmax(abs(values), axis=0)
        local = basis.keep[selected[maximum]] - basis.slices[name].start
        groups[name] = dict(
            norm=np.linalg.norm(values, axis=0).tolist(),
            max_abs=np.max(abs(values), axis=0).tolist(),
            max_polynomial=(local // shape[1]).tolist(),
            max_longitude=((local % shape[1] + 1) // 2).tolist(),
        )
    return work, groups


def electric_hodge(saved, options, trial, geometry, field, rule, *, upper):
    """Observe the physical load, including its rotational part.

    Geometry quadrature splits the source, free-scalar and observation
    knots. Only the electric Hodge projection uses the Poisson factor;
    source currents retain their saved coefficients and actual degrees.
    """
    k, m, nv, order, degree = rule
    name, radius, charts = ("upper", OUTER, UPPER_CHARTS) if upper else ("lower", INNER, CHARTS)
    source_rule, scalar_rule = options[name + "_source"], options[name + "_scalar"]
    integration_k = max(k, source_rule[0], scalar_rule[0])
    if any(integration_k % count for count in (k, source_rule[0], scalar_rule[0])):
        raise ValueError("Use nested source, scalar and Hodge knots.")
    if nv <= 2 * max(m, source_rule[1], scalar_rule[1]):
        raise ValueError("Resolve every saved and observed longitude mode.")
    rows = []
    for patch, chart in enumerate(charts):
        if upper:
            z, w = roots_legendre(order)
            edges = np.unique(splines(integration_k, degree).t)
            q = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
            wq = (np.diff(edges)[:, None] * w).ravel() / 2
            v = 2 * np.pi * np.arange(nv) / nv
            for value, weight in zip(q, wq, strict=True):
                labels = np.column_stack((np.full(nv, value * np.pi / 2), v, np.zeros(nv)))
                x, J = tube_jacobian(geometry["cap"], labels)
                jac = J[:, :2, chart[1]].copy()
                jac[:, 0] *= np.pi / 2
                dual, area = dual_vectors(jac)
                rows.append(
                    (patch, value, dual, x[:, chart[1]] / radius, area * weight * 2 * np.pi / nv)
                )
        else:
            for _, _, q, dual, weight, table in lower_source_rings(
                trial, geometry, chart, integration_k, nv, order
            ):
                rows.append((patch, q, dual, table["points"] / radius, weight))
    arrays = tuple(np.array([row[i] for row in rows]) for i in range(5))
    del rows
    source = SurfaceForm(
        *arrays, charts=charts, intervals=source_rule[0], m=source_rule[1], degree=source_rule[4]
    )
    free = SurfaceForm(
        *arrays, charts=charts, intervals=scalar_rule[0], m=scalar_rule[1], degree=scalar_rule[2]
    )
    cf, df = np.split(saved[name + "_source"], 2, axis=-1)
    current = source.gradient(cf) + source.gradient(df, rotated=True)
    current *= -1 if upper else 1
    current += free.gradient(saved[name + "_scalar"], rotated=True)
    n, W = source.normal, source.weights
    points, current = radius * n.reshape(-1, 3), current.reshape(-1, 3, 1)
    magnetic = np.cross(n.reshape(-1, 3, 1), current, axis=1) if upper else current
    _, electric, drive = boundary_electric(
        field, points, magnetic, **({} if upper else dict(sheet_current=current))
    )
    electric = (electric + drive[..., None]).reshape(*W.shape, 3, 1)
    tangential = electric - n[..., None] * np.sum(n[..., None] * electric, axis=2)[..., None, :]
    del source, free, current, magnetic, electric
    form = SurfaceForm(*arrays, charts=charts, intervals=k, m=m, degree=degree)
    form.factor()
    coefficients = form.solve(
        np.concatenate(
            (form.gradient_work(tangential), form.gradient_work(tangential, rotated=True)), axis=-1
        )
    )
    cf, df = np.split(coefficients, 2, axis=-1)
    reconstructed = form.gradient(cf) + form.gradient(df, rotated=True)
    difference = reconstructed - tangential
    norms = [float(np.einsum("qvcf,qvcf,qv->", a, a, W)) for a in (tangential, difference)]
    return coefficients, dict(
        rule=rule,
        sampled_tangential_norm=float(np.sqrt(norms[0])),
        sampled_reconstruction_norm=float(np.sqrt(norms[1])),
        relative_sampled_reconstruction=float(np.sqrt(norms[1] / norms[0])) if norms[0] else None,
    )


def ribbon_parts(saved, options, coefficients, rules, geometry, field, *, order):
    """Split the same six physical ribbons, retaining signed errors."""
    lower_spaces = [(options[k][0], options[k][-1]) for k in ("lower_source", "lower_scalar")]
    knots = list(path_knots(*lower_spaces, (rules[0][0], rules[0][-1])))
    upper_knots = np.unique(
        np.concatenate(
            [splines(options[k][0], options[k][-1]).t for k in ("upper_source", "upper_scalar")]
            + [splines(rules[1][0], rules[1][-1]).t]
        )
    )[1:-1]
    knots[1] = np.union1d(knots[1], np.sin(upper_knots * np.pi / 2))
    records = []
    for longitude in (0.7, 4.6):
        for cap, edges in ((False, [1.425, 1.4875]), (True, [1.5125, 1.575])):
            legs = []
            for leg in (0, 1):
                table, dl, _, _ = patch_grid(
                    geometry, leg, edges, (longitude, longitude + 0.1), knots, order=order
                )
                use = table["labels"][:, 1] == longitude
                table, dl = {key: a[use] for key, a in table.items()}, dl[use]
                endpoints = [(table, dl, False)]
                if cap:
                    top, tangent = map_upper(geometry, table, dl)
                    endpoints.append((top, tangent, True))
                voltages = []
                for tab, tangent, upper in endpoints:
                    _, electric = fields(saved, options, tab, field, upper=upper)
                    k, m, _, _, degree = rules[int(upper)]
                    geometry_options = (
                        dict(charts=UPPER_CHARTS, coordinate=upper_meridian, radius=OUTER)
                        if upper
                        else {}
                    )
                    _, cf, df = hodge_fields(
                        coefficients[int(upper)], tab, k, m, degree=degree, **geometry_options
                    )
                    values = np.column_stack((electric.ravel(), cf.ravel(), df.ravel()))
                    voltages.append(UNIT * (tangent.ravel() @ values))
                if cap:
                    direct, cf, df = voltages[1] - voltages[0]
                    records.append(
                        dict(
                            region="cap",
                            longitude=longitude,
                            leg=leg,
                            direct_V=float(direct),
                            cf_V=float(cf),
                            df_V=float(df),
                            reconstruction_V=float(direct - cf - df),
                        )
                    )
                else:
                    legs.append(voltages[0])
            if not cap:
                direct, cf, df = legs[1] - legs[0]
                records.append(
                    dict(
                        region="closed",
                        longitude=longitude,
                        direct_V=float(direct),
                        cf_V=float(cf),
                        df_V=float(df),
                        reconstruction_V=float(direct - cf - df),
                    )
                )
    return records


def potential_compatibility(coefficients, rules, geometry, *, order, longitudes):
    """Check CF voltage compatibility over every field-line family.

    Closed lines require Phi_1=Phi_0. On both caps Phi_M-Phi_I can
    share ONE additive constant, since the two spheres have independent
    gauges. Removing a separate constant on each cap would hide a real
    incompatibility. No field or solved state is changed here.

    Integrate with the conserved bounded-current flux |B0.dS|, splitting
    at both endpoint scalar knots. Sample the separating trace too.
    This tests observed CF potentials, not the complete physical E;
    rotational E and Hodge reconstruction errors remain separate.
    """
    v = 2 * np.pi * (np.arange(longitudes) + 0.5) / longitudes
    bases = [splines(rule[0], rule[-1]) for rule in rules]
    phases = [fourier(v, rule[1])[0] for rule in rules]

    def potential(upper, region, leg, angle):
        """Evaluate the same scalar coefficients, without gradients."""
        charts = UPPER_CHARTS if upper else CHARTS
        patch = charts.index((region, leg))
        count = len(bases[upper].c)
        block = coefficients[upper][patch * (count - 1) : patch * (count - 1) + count, :, 0]
        if patch < len(charts) // 2:
            block = block[::-1]
        q = upper_meridian(angle, region)[0] if upper else meridian(angle, region)[0]
        return -UNIT * (bases[upper](q) @ block @ phases[upper].T)

    def statistics(value, weight):
        return dict(
            weighted_mean_V=float(np.sum(weight * value) / weight.sum()),
            weighted_rms_V=float(np.sqrt(np.sum(weight * value**2) / weight.sum())),
            sampled_max_abs_V=float(np.max(abs(value))),
        )

    result, grids = {}, {}
    z, w = roots_legendre(order)
    for region in ("closed", "cap"):
        # Insert the exact coordinate endpoints, rather than creating
        # two nearly coincident end knots through inverse roundoff.
        q = np.unique(bases[0].t)[1:-1]
        inside = (
            np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
            if region == "closed"
            else 2 * np.arcsin(np.sqrt(q / 2))
        )
        edges = np.r_[0, inside, np.pi / 2]
        if region == "cap":
            edges = np.union1d(edges, np.unique(bases[1].t) * np.pi / 2)
        half, mid = np.diff(edges) / 2, (edges[1:] + edges[:-1]) / 2
        angle = (mid[:, None] + half[:, None] * z).ravel()
        da = (half[:, None] * w).ravel()
        flux = current_flux_density(
            geometry[region]["boundaries"][INNER],
            angle[:, None],
            v[None],
            radial_degree=0,
            longitude_degree=0,
            cap_profile="bounded",
        )[:, 0].reshape(len(angle), longitudes)
        weight = flux * da[:, None] * (2 * np.pi / longitudes)
        lower = [potential(False, region, leg, angle) for leg in (0, 1)]
        if region == "closed":
            difference = lower[1] - lower[0]
            result[region] = statistics(difference, weight)
            i, j = np.unravel_index(np.argmax(abs(difference)), difference.shape)
            result[region]["sampled_max_location"] = dict(
                angle=float(angle[i]), longitude=float(v[j])
            )
        else:
            difference = np.array(
                [potential(True, region, leg, angle) - lower[leg] for leg in (0, 1)]
            )
            offset = float(np.sum(weight * difference) / (2 * weight.sum()))
            adjusted = difference - offset
            result[region] = dict(
                common_gauge_offset_V=offset,
                legs=[statistics(value, weight) for value in adjusted],
                combined_rms_V=float(np.sqrt(np.sum(weight * adjusted**2) / (2 * weight.sum()))),
            )
            for leg in (0, 1):
                i, j = np.unravel_index(np.argmax(abs(adjusted[leg])), adjusted[leg].shape)
                result[region]["legs"][leg]["sampled_max_location"] = dict(
                    angle=float(angle[i]), longitude=float(v[j])
                )
        grids[region] = dict(angle_points=len(angle), longitudes=longitudes)

    lower = [potential(False, "closed", leg, np.array([np.pi / 2]))[0] for leg in (0, 1)]
    cap = [
        potential(True, "cap", leg, np.array([0.0]))[0]
        - potential(False, "cap", leg, np.array([0.0]))[0]
        - offset
        for leg in (0, 1)
    ]
    result["separating_trace"] = dict(
        closed=statistics(lower[1] - lower[0], np.ones_like(v)),
        cap=[statistics(value, np.ones_like(v)) for value in cap],
    )
    return dict(scope=potential_compatibility.__doc__, order=order, grids=grids, **result)


def main():
    """Save the diagnostic without changing the physical state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--lower-rule", type=int, nargs=5)
    parser.add_argument("--upper-rule", type=int, nargs=5)
    parser.add_argument("--hodge", type=Path, help="Reuse a completed same-state Hodge report.")
    parser.add_argument("--test-closed", type=int, nargs=2, metavar=("DEGREE", "ORDER"))
    parser.add_argument("--test-cap", type=int, nargs=2, metavar=("DEGREE", "ORDER"))
    parser.add_argument("--test-log-order", type=int)
    parser.add_argument(
        "--work-quadrature",
        type=int,
        nargs=2,
        metavar=("ORDER", "LONGITUDES"),
        help="Reintegrate current work without changing the electric Hodge coefficients.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous evidence; choose fresh outputs.")
    if args.hodge and (args.lower_rule or args.upper_rule):
        parser.error("Reused Hodge coefficients retain their original scalar spaces.")
    if bool(args.test_closed) != bool(args.test_cap):
        parser.error("Specify both closed and cap test spaces together.")
    if args.test_log_order is not None and not args.test_closed:
        parser.error("Specify the current test space with its logarithmic order.")
    report = json.loads(args.solve.read_text())
    state_path, preparation = args.solve.with_suffix(".npz"), Path(report["options"]["steady"])
    geometry_path = Path(report["geometry"])
    if digest(state_path) != report["sha256"]:
        parser.error("Changed saved state.")
    for path in (preparation, geometry_path):
        if digest(path) != report["provenance"][str(path)]:
            parser.error("Changed physical input: " + str(path))
    paths = [args.solve, state_path, preparation, geometry_path, Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            fields,
            hodge_fields,
            lower_source_rings,
            SurfaceForm.__init__,
            splines,
            boundary_electric,
            tube_jacobian,
            patch_grid,
            igrf_snapshot,
            lower_current,
            CurrentBasis.__init__,
        )
    ]
    provenance = {str(path): digest(path) for path in paths}
    with np.load(state_path) as z:
        saved = {k: z[k] for k in z.files if k.startswith(("lower_", "upper_"))}
    with np.load(preparation) as z:
        trial = {
            key.removeprefix("trial_"): z[key]
            for key in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if key in z
        }
    options = report["options"]
    rules = [
        args.lower_rule or options["lower_source"],
        args.upper_rule or options["upper_source"],
    ]
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    started, coefficients, diagnostics = perf_counter(), [], []
    if args.hodge:
        observed = json.loads(args.hodge.read_text())
        hodge_path = args.hodge.with_suffix(".npz")
        if (
            observed["state_sha256"] != report["sha256"]
            or digest(hodge_path) != observed["sha256"]
        ):
            parser.error("The Hodge fields must describe this exact saved boundary state.")
        for path in (preparation, geometry_path):
            if observed["provenance"][str(path)] != provenance[str(path)]:
                parser.error("Changed Hodge input: " + str(path))
        provenance.update({str(p): digest(p) for p in (args.hodge, hodge_path)})
        rules, diagnostics, ribbons = observed["rules"], observed["hodge"], observed["ribbons"]
        with np.load(hodge_path) as z:
            coefficients = [z[name] for name in ("lower", "upper")]
    else:
        for upper, rule in enumerate(rules):
            C, summary = electric_hodge(
                saved, options, trial, geometry, field, rule, upper=bool(upper)
            )
            coefficients.append(C)
            diagnostics.append(summary)
            print("Observed electric Hodge", upper, summary, perf_counter() - started, flush=True)
        ribbons = {
            str(order): ribbon_parts(
                saved, options, coefficients, rules, geometry, field, order=order
            )
            for order in (12, 24)
        }
    compatibility = [
        potential_compatibility(
            coefficients, rules, geometry, order=order, longitudes=max(rule[2] for rule in rules)
        )
        for order in (4, 8)
    ]
    work_rules = [list(rule) for rule in rules]
    if args.work_quadrature:
        order, nv = args.work_quadrature
        if order < 1 or nv <= 2 * max(rule[1] for rule in rules):
            parser.error("Use positive quadrature order and resolve the Hodge longitude modes.")
        for rule in work_rules:
            rule[2:4] = [nv, order]
    arrays, current_tests = {}, []
    test_spaces = []
    if args.test_closed or args.work_quadrature:
        test_spaces.append(("retained", report["current_basis"]))
    if args.test_closed:
        test_spaces.append(
            (
                "extended",
                dict(
                    report["current_basis"],
                    closed=args.test_closed,
                    cap=args.test_cap,
                    log_order=(
                        report["current_basis"]["log_order"]
                        if args.test_log_order is None
                        else args.test_log_order
                    ),
                ),
            )
        )
    for name, basis_options in test_spaces:
        basis = CurrentBasis(geometry, **basis_options)
        work, groups = current_work_parts(coefficients, work_rules, trial, geometry, field, basis)
        arrays[name + "_work"] = work
        current_tests.append(
            dict(
                name=name,
                basis=basis_options,
                count=basis.count,
                columns=["CF", "DF", "total"],
                groups=groups,
            )
        )
    np.savez_compressed(
        args.output.with_suffix(".npz"), lower=coefficients[0], upper=coefficients[1], **arrays
    )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed voltage-check input: " + path)
    result = dict(
        scope=__doc__,
        changes_state=False,
        full_model_accepted=False,
        solve=str(args.solve),
        state_sha256=report["sha256"],
        rules=rules,
        work_rules=work_rules,
        hodge=diagnostics,
        ribbons=ribbons,
        potential_compatibility=compatibility,
        current_tests=current_tests,
        provenance=provenance,
        sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed electric ribbon attribution", ribbons["24"], flush=True)


if __name__ == "__main__":
    main()
