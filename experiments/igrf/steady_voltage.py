"""Independent steady voltage reference for the IGRF experiment.

E=-grad(Phi), with Phi constant on each connected background field line.
The same Phi is used at both closed-line footpoints and at both ends
of each cap segment. Values match at the separating curve; derivatives
need not match. No magnetic source expansion or energy matrix enters.

Current continuity is the equation, not an automatic consequence of
this electric representation:
    integral_inner grad(psi).K + integral_upper grad(psi).g = 0.
Here K is the ionospheric sheet current and g=-n cross b at the upper
sphere, in the existing dimensionless audit units. The lower inverse
resistance and upper inverse impedance are used only away from exactly
grazing points. No normal-field floor or pseudoinverse is used.

This finite reference still needs independent current/interface
convergence. A curl-free electric trial alone is not acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.interpolate import BSpline
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_potential_gradient,
    interpolate_upper_sources,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian

from experiments.igrf.boundary_geometry import lower_surface_jacobian
from experiments.igrf.scalar_sources import lower_scalar_source


def potential_traces(table, *, intervals, longitude_degree, radial_degree=3):
    """C0 field-line potentials and their two chart derivatives.

    Splines share one value at the closed/cap junction. Each cap
    has independent interior values. The closed equator has zero
    first angle derivative. Caps use x=2*a/pi, with the first two
    spline coefficients equal: this fixes only the grazing slope,
    not the cubic and higher odd terms required by the loads. Every
    nonzero Fourier mode vanishes linearly at the pole. This gives
    finite gradient energy, not pointwise polar smoothness.
    Geographic apex longitude is NOT polar azimuth: imposing rho**m
    would exclude smooth tilted-dipole linear polar behaviour. Angle
    splines allow both even and odd powers at both cap endpoints.

    Omit one m=0 coordinate, fixing only the global constant gauge.
    All quadrature nodes are interior; endpoint limits are tested
    separately, without dividing an exactly degenerate chart.
    """
    a, v = table["labels"][:, :2].T
    cap = table["region"] == 1
    u = INNER + (OUTER - INNER) * np.sin(a) ** 2
    x = np.where(cap, 2 * a / np.pi, np.sin(a) * np.sqrt(OUTER / u))
    dx = np.where(cap, 2 / np.pi, INNER * np.sqrt(OUTER) * np.cos(a) / u**1.5)
    knots = np.r_[
        np.zeros(radial_degree + 1),
        np.arange(1, intervals) / intervals,
        np.ones(radial_degree + 1),
    ]
    spline = BSpline(knots, np.eye(intervals + radial_degree), radial_degree)
    B, dB = spline(x), spline(x, nu=1)
    # Keep the same physical interval boundaries as the quadrature.
    # Only the coordinate used to interpolate within them changes.
    cap_knots = 2 / np.pi * np.arccos(1 - knots)
    cap_spline = BSpline(cap_knots, np.eye(intervals + radial_degree), radial_degree)
    B[cap], dB[cap] = cap_spline(x[cap]), cap_spline(x[cap], nu=1)
    dB *= dx[:, None]
    count = B.shape[1] - 1  # First two coefficients equal on each region.
    B = np.column_stack((B[:, 0] + B[:, 1], B[:, 2:]))
    dB = np.column_stack((dB[:, 0] + dB[:, 1], dB[:, 2:]))
    orders = np.r_[0, np.repeat(np.arange(1, longitude_degree + 1), 2)]
    F = np.column_stack(
        [np.ones(len(a))]
        + [f(m * v) for m in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
    )
    Fv = np.column_stack(
        [np.zeros(len(a))]
        + [
            f
            for m in range(1, longitude_degree + 1)
            for f in (-m * np.sin(m * v), m * np.cos(m * v))
        ]
    )
    polar = np.where(cap[:, None] & (orders[None] > 0), np.cos(a[:, None]), 1.0)
    Fa = np.zeros_like(F)
    positive = orders > 0
    Fa[:, positive] = -1.0 * cap[:, None] * np.sin(a[:, None]) * F[:, positive]
    F, Fv = F * polar, Fv * polar
    radial_count = 3 * count - 2  # Each cap shares its first value.
    value = np.zeros((len(a), radial_count, len(orders)))
    da, dv = np.zeros_like(value), np.zeros_like(value)
    for region, leg in ((0, None), (1, 0), (1, 1)):
        rows = table["region"] == region
        if leg is not None:
            rows &= table["leg"] == leg
        indices = (
            np.arange(count)
            if region == 0
            else np.r_[count - 1, count + leg * (count - 1) + np.arange(count - 1)]
        )
        radial, derivative = B[rows], dB[rows]
        value[np.ix_(rows, indices)] = radial[:, :, None] * F[rows, None]
        da[np.ix_(rows, indices)] = (
            derivative[:, :, None] * F[rows, None] + radial[:, :, None] * Fa[rows, None]
        )
        dv[np.ix_(rows, indices)] = radial[:, :, None] * Fv[rows, None]
    shape = (len(a), -1)
    return tuple(q.reshape(shape)[:, 1:] for q in (value, da, dv))


def electric_modes(field, table, geometry, *, endpoint_map=tube_jacobian, **space):
    """Use endpoint covectors and ideality to reconstruct -grad(Phi)."""
    _, da, dv = potential_traces(table, **space)
    tangents = table.get("surface_jacobian")
    if tangents is None:
        tangents = np.empty((len(da), 2, 3))
        for region in ("closed", "cap"):
            rows = table["region"] == int(region == "cap")
            if np.any(rows):
                _, J = endpoint_map(geometry[region], table["labels"][rows])
                tangents[rows] = J[np.arange(len(J)), :2, table["leg"][rows]]
    B = field(table["points"])[0]
    b = B / np.linalg.norm(B, axis=1)[:, None]
    matrix = np.concatenate((tangents, b[:, None]), axis=1)
    return np.linalg.solve(matrix, -np.stack((da, dv, np.zeros_like(da)), axis=1))


def boundary_current(field, points, electric, *, lower):
    """Invert the declared load on full ideal E, retaining Hall signs.

    Upper ideality cancels the apparent 1/abs(b.n) in the inverse
    tangential impedance. The lower sheet constraint K.n=0 still
    requires division by b.n; its grazing integrability belongs to
    the potential trial and the quadrature convergence check.
    """
    n = points / np.linalg.norm(points, axis=1)[:, None]
    B = field(points)[0]
    magnitude = np.linalg.norm(B, axis=1)
    b = B / magnitude[:, None]
    c = np.einsum("pc,pc->p", b, n)
    if lower:
        SigmaP, SigmaH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
        perpendicular = (
            MU0
            * REFERENCE_RADIUS_M
            * (
                SigmaP[:, None, None] * electric
                + SigmaH[:, None, None]
                * np.cross(b, electric.transpose(2, 0, 1)).transpose(1, 2, 0)
            )
        )
        normal = np.einsum("pc,pck->pk", n, perpendicular)
        return perpendicular - b[..., None] * (normal / c[:, None])[:, None]
    speed = (
        MAGNETIC_SCALE_T
        * magnitude
        / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
    )
    en = np.einsum("pc,pck->pk", n, electric)
    t = b - c[:, None] * n
    return (
        REFERENCE_RADIUS_M
        / speed[:, None, None]
        * (
            electric
            - n[..., None] * en[:, None]
            - t[..., None] * (np.sign(c)[:, None] * en / (1 + abs(c))[:, None])[:, None]
        )
    )


def benchmark_drive(field, table, geometry, *, lower):
    """Keep the original forcing: no wind, upper -v cross B0."""
    if lower:
        return np.zeros_like(table["points"])
    return boundary_electric(field, table["points"], np.zeros((*table["points"].shape, 1)))[2]


def boundary_quadrature(geometry, *, intervals, order, longitudes, endpoint_map=tube_jacobian):
    """Trace one reusable physical rule for both boundary spheres.

    Cap labels at both spheres are evaluated together, so each field
    line is integrated once. These tables contain geometry and measure,
    not a voltage solution or a choice of longitude degree.

    Integrate in the angle used by the cap splines, splitting at every
    physical spline knot in both regions. The endpoint-mu transformation
    useful for logarithmic magnetic sources needlessly distorts these
    regular voltage work integrands.
    """
    knots = np.arange(1, intervals) / intervals
    closed_angles = np.arcsin(np.sqrt(INNER) * knots / np.sqrt(OUTER - (OUTER - INNER) * knots**2))
    tables = {
        lower: chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=order,
            longitudes=longitudes,
            coordinate="angle",
            radial_breakpoints={
                "closed": 2 / np.pi * closed_angles,
                "cap": 2 / np.pi * np.arccos(1 - knots),
            },
        )
        for lower in (True, False)
    }
    for table in tables.values():
        table["surface_jacobian"] = np.empty((len(table["points"]), 2, 3))
    for region in ("closed", "cap"):
        rows = [t["region"] == int(region == "cap") for t in tables.values()]
        labels, inverse = np.unique(
            np.concatenate([t["labels"][r] for t, r in zip(tables.values(), rows, strict=True)]),
            axis=0,
            return_inverse=True,
        )
        x, new = endpoint_map(geometry[region], labels)
        if endpoint_map is not tube_jacobian:
            _, old = tube_jacobian(geometry[region], labels)
            old_area = np.linalg.norm(np.cross(old[:, 0], old[:, 1]), axis=-1)
            new_area = np.linalg.norm(np.cross(new[:, 0], new[:, 1]), axis=-1)
            area_ratio = new_area / old_area
        start = 0
        for rule, selected in zip(tables.values(), rows, strict=True):
            stop = start + np.count_nonzero(selected)
            indices = inverse[start:stop]
            start = stop
            legs = rule["leg"][selected]
            rule["points"][selected] = x[indices, legs]
            rule["surface_jacobian"][selected] = new[indices, :2, legs]
            if endpoint_map is not tube_jacobian:
                rule["weights"][selected] *= area_ratio[indices, legs]
        print("Prepared electric reference geometry", region, order, longitudes, flush=True)
    return tables


def assemble(
    field,
    geometry,
    *,
    intervals,
    longitude_degree,
    order,
    longitudes,
    radial_degree=3,
    drive=benchmark_drive,
    endpoint_map=tube_jacobian,
    quadrature=None,
):
    """Conserve current weakly across all connected endpoints.

    A supplied physical rule must split at this space's spline knots;
    it can be reused unchanged for longitude refinement.
    """
    space = dict(
        intervals=intervals, longitude_degree=longitude_degree, radial_degree=radial_degree
    )
    if quadrature is None:
        quadrature = boundary_quadrature(
            geometry,
            intervals=intervals,
            order=order,
            longitudes=longitudes,
            endpoint_map=endpoint_map,
        )
    count = (3 * (intervals + radial_degree - 1) - 2) * (2 * longitude_degree + 1) - 1
    A, rhs = np.zeros((count, count)), np.zeros(count)
    for lower, rule in quadrature.items():
        for first in range(0, len(rule["points"]), 128):
            table = {k: v[first : first + 128] for k, v in rule.items()}
            E = electric_modes(field, table, geometry, **space, endpoint_map=endpoint_map)
            # A spline has local support. Accumulate only columns that
            # are present in this batch; this is exact zero selection,
            # not a rank tolerance or removal of physical directions.
            active = np.flatnonzero(np.any(E != 0, axis=(0, 1)))
            E = E[..., active]
            K = boundary_current(field, table["points"], E, lower=lower)
            # Currents are tangential, so full ideal E gives the same
            # bilinear form as its tangential gradient.
            w = table["weights"]
            A[np.ix_(active, active)] += E.reshape(-1, len(active)).T @ (
                K * w[:, None, None]
            ).reshape(-1, len(active))
            imposed = boundary_current(
                field,
                table["points"],
                drive(field, table, geometry, lower=lower)[..., None],
                lower=lower,
            )
            rhs[active] += np.einsum("pck,pc,p->k", E, imposed[..., 0], w, optimize=True)
        print("Integrated electric reference", "lower" if lower else "upper", order, flush=True)
    return A, rhs


def current_continuity_checks(
    field,
    geometry,
    state,
    *,
    intervals,
    longitude_degree,
    step,
    radial_degree=3,
    drive=benchmark_drive,
    endpoint_map=tube_jacobian,
):
    """Differentiate the solved currents away from all interfaces.

    Transported alpha=-div(K)/B_r at the lower endpoint must equal
    alpha=div(g)/B_r at the upper endpoint, or its conjugate lower
    value. These local derivatives are not the assembled weak rows.
    Interface-sheet continuity needs a separate distributional check.
    Include approaches to the closed equator: stable electric values
    do not establish stable div(K)/B_r where B_r approaches zero.
    """
    space = dict(
        intervals=intervals, longitude_degree=longitude_degree, radial_degree=radial_degree
    )
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    rows = []
    for region, angle, longitude in (
        *(("closed", a, 1.3) for a in (0.2, 0.1, 0.05, 0.025, 0.0125)),
        ("closed", 0.8, 1.3),
        ("closed", 1.3, 2.4),
        ("cap", 0.15, 1.7),
        ("cap", 0.4, 0.7),
    ):
        for cap_leg in (0,) if region == "closed" else (0, 1):
            endpoints = []
            for leg, lower in (
                ((0, True), (1, True))
                if region == "closed"
                else ((cap_leg, False), (cap_leg, True))
            ):
                labels = np.array([angle, longitude, float(lower)]) + offsets
                points, J = endpoint_map(geometry[region], labels)
                points, J = points[:, leg], J[:, :, leg]
                table = dict(
                    points=points,
                    labels=labels,
                    region=np.full(len(points), int(region == "cap")),
                    leg=np.full(len(points), leg),
                )
                E = (
                    electric_modes(field, table, geometry, **space, endpoint_map=endpoint_map)
                    @ state
                )
                E = E - drive(field, table, geometry, lower=lower)
                K = boundary_current(field, points, E[..., None], lower=lower)[..., 0]
                n = points / np.linalg.norm(points, axis=1)[:, None]
                rotated = np.cross(n, K)
                derivative = np.einsum(
                    "s,asc->ac", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3)
                ) / (12 * step)
                divergence = (J[0, 1] @ derivative[0] - J[0, 0] @ derivative[1]) / (
                    n[0] @ np.cross(J[0, 0], J[0, 1])
                )
                Br = field(points[:1])[0][0] @ n[0]
                alpha = (-1 if lower else 1) * divergence / Br
                scale = np.linalg.norm(K[0]) / np.linalg.norm(points[0]) / abs(Br)
                endpoints.append((alpha, scale))
            difference = endpoints[1][0] - endpoints[0][0]
            rows.append(
                dict(
                    region=region,
                    angle=angle,
                    longitude=longitude,
                    leg=cap_leg,
                    step=step,
                    endpoint_alpha=[e[0] for e in endpoints],
                    alpha_difference=float(difference),
                    relative_to_endpoint_current_over_radius=float(
                        abs(difference) / sum(e[1] for e in endpoints)
                    ),
                )
            )
    return rows


def junction_current_checks(
    field, geometry, state, *, drive=benchmark_drive, endpoint_map=tube_jacobian, **space
):
    """Approach the junction from all six endpoint patches.

    A field-line test potential has one shared value at this junction.
    Current conservation requires the sum of outward co-normal fluxes
    (per unit apex longitude) to vanish. The lower closed region exits
    at its final angle; the two cap regions enter at zero angle.
    Include lower K and upper g. Finite-distance differences and their
    normalization are recorded, not extrapolated or forced to zero.
    """
    rows = []
    for longitude in (0.7, 2.4):
        for delta in (0.04, 0.02, 0.01, 0.005):
            terms = {}
            for region, lower in (("closed", True), ("cap", True), ("cap", False)):
                angle = np.pi / 2 - delta if region == "closed" else delta
                labels = np.array([[angle, longitude, float(lower)]])
                points, J = endpoint_map(geometry[region], labels)
                for leg in (0, 1):
                    table = dict(
                        points=points[:, leg],
                        labels=labels,
                        region=np.array([int(region == "cap")]),
                        leg=np.array([leg]),
                    )
                    E = (
                        electric_modes(field, table, geometry, **space, endpoint_map=endpoint_map)
                        @ state
                    )
                    E -= drive(field, table, geometry, lower=lower)
                    K = boundary_current(field, table["points"], E[..., None], lower=lower)[
                        0, :, 0
                    ]
                    ja, jv = J[0, :2, leg]
                    conormal = ja - jv * (ja @ jv) / (jv @ jv)
                    conormal *= np.linalg.norm(jv) / np.linalg.norm(conormal)
                    sign = 1 if region == "closed" else -1
                    terms[f"{region}_{'lower' if lower else 'upper'}_{leg}"] = float(
                        sign * conormal @ K
                    )
            total, scale = sum(terms.values()), sum(abs(x) for x in terms.values())
            rows.append(
                dict(
                    longitude=longitude,
                    angular_distance=delta,
                    outward_current_per_longitude=terms,
                    sum=float(total),
                    relative_to_sum_absolute_flux=float(abs(total) / scale),
                )
            )
    return rows


def magnetic_current_work(h, options, geometry, potential, space, indices, orders, longitudes):
    """Test magnetic currents against an independent ideal gradient.

    For every globally conserved FAC/sheet test, integration by parts
    and field-line constancy of Phi require
        integral_lower K_test.E + integral_upper g_test.E = 0.
    This identity needs neither magnetic energy nor a solved Phi:
    any continuous field-line potential is an admissible test. Use
    the actual prepared CF and transmission loads, not their source
    fluxes, so their interpolation errors remain visible.
    """
    trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
    first = int(trial["upper_interface_start"]) + trial["upper_potential_coordinates"].shape[-1]
    amplitudes = np.zeros((len(h["D"]) - first, len(indices)))
    amplitudes[indices, np.arange(len(indices))] = 1
    base_count = h["coordinates"].shape[1]
    closed_count = (options["closed_degree"] + 1) * (
        2 * options["closed_longitude_degree"] + 1
    ) - 100
    raw = h["coordinates"] @ amplitudes[:base_count]
    lower, upper, cap = [
        dict(np.load(options[k])) for k in ("lower", "upper", "cap_current_sources")
    ]
    cf, grid, cf_interpolation = lower_scalar_source(
        h, lower, kind="current", amplitudes=amplitudes
    )
    chi, _, chi_interpolation = lower_scalar_source(h, lower, amplitudes=amplitudes[:base_count])
    upper_values = upper_boundary_source_field(upper) @ raw
    upper_values += cap["upper_cap_current"] @ amplitudes[base_count + closed_count :]
    field = igrf_snapshot()
    rows = []
    for order in orders:
        row = dict(order=order, longitudes=longitudes)
        for is_lower, domain in ((True, "inner"), (False, "upper")):
            knots = np.arange(1, space["intervals"]) / space["intervals"]
            source_knots = h["lower_source_breakpoints"] if is_lower else ()
            rule = chart_quadrature(
                geometry,
                domain,
                order=order,
                longitudes=longitudes,
                coordinate="endpoint_mu",
                radial_breakpoints={
                    "closed": np.union1d(knots, source_knots),
                    "cap": np.union1d(np.sqrt(knots * (2 - knots)), source_knots),
                },
            )
            if is_lower:
                jac = lower_surface_jacobian(geometry, rule)
                load = interpolate_lower_potential_gradient(
                    cf, grid, rule, jac, **cf_interpolation
                )
                gradient = interpolate_lower_potential_gradient(
                    chi, grid, rule, jac, **chi_interpolation
                )
                load += np.cross(rule["points"] / INNER, gradient.transpose(2, 0, 1)).transpose(
                    1, 2, 0
                )
            else:
                q, nv = (len(np.unique(upper["labels"][:, i])) for i in (0, 1))
                radial_count = len(rule["points"]) // (2 * longitudes)
                mu = np.sin(rule["labels"][: radial_count * longitudes : longitudes, 0])
                B = interpolate_upper_sources(
                    upper_values.reshape(2, q, nv, 3, -1), mu, longitudes
                ).reshape(len(rule["points"]), 3, -1)
                load = -np.cross(rule["points"] / OUTER, B.transpose(2, 0, 1)).transpose(1, 2, 0)
            work, absolute = np.zeros(len(indices)), np.zeros(len(indices))
            for start in range(0, len(load), 256):
                table = {k: v[start : start + 256] for k, v in rule.items()}
                E = electric_modes(field, table, geometry, **space) @ potential
                pairing = np.einsum("pci,pc->pi", load[start : start + 256], E)
                work += table["weights"] @ pairing
                absolute += table["weights"] @ abs(pairing)
            row[domain + "_work"] = work.tolist()
            row[domain + "_absolute_pairing"] = absolute.tolist()
            print("Independent potential/current work", domain, order, flush=True)
        residual = np.array(row["inner_work"]) + row["upper_work"]
        scale = np.array(row["inner_absolute_pairing"]) + row["upper_absolute_pairing"]
        row["residual"] = residual.tolist()
        row["relative_to_absolute_boundary_pairings"] = (abs(residual) / scale).tolist()
        rows.append(row)
    return rows


def main():
    """Solve a separate static reference; do not modify the history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--boundary-checks", type=Path, required=True)
    parser.add_argument("--intervals", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--radial-degree", type=int, default=3)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--current-work-indices", type=int, nargs="+")
    parser.add_argument("--work-orders", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite reference evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    checks = json.loads(args.boundary_checks.read_text())
    steady_source = checks.get("source_sha256") is not None
    checked_digest = checks["source_sha256" if steady_source else "history_sha256"]
    if digest != report["sha256"] or digest != checked_digest:
        parser.error("Supply matching, unchanged preparation or trajectory evidence.")
    boundary_rows = (
        [dict(row, lower=True) for row in checks["interpolation_results"]]
        if "interpolation_results" in checks
        else checks["boundaries"]
    )
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady trial.")
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    if (
        hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        != steady["provenance"][str(geometry_path)]
    ):
        parser.error("Changed geometry.")
    with np.load(geometry_path) as source:
        geometry = {
            name: dict(
                region=name,
                **{k: source[f"{name}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for name in ("closed", "cap")
        }
    field = igrf_snapshot()
    space = dict(
        intervals=args.intervals,
        longitude_degree=args.longitude_degree,
        radial_degree=args.radial_degree,
    )
    A, rhs = assemble(field, geometry, **space, order=args.order, longitudes=args.longitudes)
    scale = np.sqrt(np.diag(A))
    scaled = A / scale[:, None] / scale[None]
    minimum = float(np.linalg.eigvalsh((scaled + scaled.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Electric reference is not coercive on this trial: {minimum}")
    state = np.linalg.solve(scaled, rhs / scale) / scale
    continuity = [
        row
        for step in (2e-4, 1e-4)
        for row in current_continuity_checks(field, geometry, state, **space, step=step)
    ]
    rows = []
    for row in boundary_rows:
        labels = np.array([[row["angle"], row["longitude"], float(row["lower"])]])
        points, _ = tube_jacobian(geometry[row["region"]], labels)
        table = dict(
            points=points[:, row["leg"]],
            labels=labels,
            region=np.array([int(row["region"] == "cap")]),
            leg=np.array([row["leg"]]),
        )
        E = (electric_modes(field, table, geometry, **space) @ state)[0]
        reference = np.asarray(row["electric"])[0]
        rows.append(
            dict(
                **{k: row[k] for k in ("region", "angle", "longitude", "leg", "lower")},
                electric=E.tolist(),
                magnetic_reference_electric=reference.tolist(),
                relative_electric_difference=float(
                    np.linalg.norm(E - reference) / np.linalg.norm(reference)
                ),
            )
        )
    np.savez_compressed(args.output.with_suffix(".npz"), A=A, rhs=rhs, state=state)
    paths = [
        Path(__file__),
        args.history,
        args.history.with_suffix(".json"),
        args.boundary_checks,
        steady_path,
        geometry_path,
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
    ]
    current_work = None
    if args.current_work_indices is not None:
        for key in ("lower", "upper", "cap_current_sources"):
            path = Path(steady["options"][key])
            if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
                parser.error(f"Changed magnetic load: {path}")
            paths.append(path)
        h = dict(np.load(args.history))
        first = (
            int(h["trial_upper_interface_start"])
            + h["trial_upper_potential_coordinates"].shape[-1]
        )
        if any(i < 0 or i >= len(h["D"]) - first for i in args.current_work_indices):
            parser.error("Current-test index is outside the prepared trial.")
        current_work = magnetic_current_work(
            h,
            steady["options"],
            geometry,
            state,
            space,
            args.current_work_indices,
            args.work_orders,
            args.longitudes,
        )
        paths += [Path("scripts/tools/check_igrf_boundary_work.py")]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=None if steady_source else digest,
                source_sha256=digest if steady_source else None,
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                coordinates=len(state),
                scaled_symmetric_minimum_eigenvalue=minimum,
                relative_algebraic_residual=float(
                    np.linalg.norm(A @ state - rhs) / np.linalg.norm(rhs)
                ),
                comparisons=rows,
                current_continuity=continuity,
                current_work_indices=args.current_work_indices,
                independent_potential_current_work=current_work,
                junction_currents=junction_current_checks(field, geometry, state, **space),
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved independent electric reference", args.output, flush=True)


if __name__ == "__main__":
    main()
