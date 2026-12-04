"""Test matched local potential refinement on both footprint sides.

This is an isolated lower-boundary manufactured problem, not the FAC
benchmark. Keep every old potential, add spline knots at equal apex-
radius offsets on the closed and cap sides, and halve that offset at
each level. Retain the old degree and longitude modes. The knots are
numerical mesh points, not physical transition widths. Independent
potential amplitudes introduce no FAC or new interface jump.

Reintegrate the entire Pedersen/Hall equation on a rule split at every
knot. Re-solve each nested subspace, using the same four exact targets
as the logarithmic enrichment control. No target becomes exactly
representable by inserting knots into the piecewise-polynomial space.
Check fields off the assembly rule and curls at two stencil steps.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from remainder_enrichment import target_fields
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve, solve
from steady_check import (
    INNER,
    OUTER,
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    read_steady,
    tube_jacobian,
)


def interface_knots(intervals, levels):
    """Match apex-radius offsets, not different chart-angle offsets."""
    # Start inside both old footprint elements. u(mu) is the closed
    # label; u(t)=R/(1-t^2) is the cap label, t=sin(angle).
    mu, t = 1 - 1 / intervals, 1 / intervals
    closed_width = OUTER - INNER * OUTER / (OUTER - (OUTER - INNER) * mu**2)
    cap_width = OUTER * t**2 / (1 - t**2)
    distance = min(closed_width, cap_width) / 2.0 ** np.arange(1, levels + 1)
    closed = np.sqrt(OUTER / (OUTER - INNER) * (1 - INNER / (OUTER - distance)))
    cap = np.sqrt(distance / (OUTER + distance))
    return distance, (closed, cap)


def inserted_splines(degree, intervals, knots, *, cap):
    """Nested complementary splines from exact coefficient insertion.

    QR acts only on the small one-dimensional coefficient map. Keep
    every old column and add exactly one new column per knot; no
    numerical rank tolerance or field-space projection is involved.
    Endpoint exclusions are identical to the retained potential space.
    """
    edges = np.linspace(0, 1, intervals + 1)
    t = np.r_[np.zeros(degree), edges, np.ones(degree)]
    active = slice(4, None) if cap else slice(2, -2)
    coefficients = np.eye(intervals + degree)[:, active]
    original = coefficients.shape[1]
    spline = BSpline(t, coefficients, degree)
    for knot in knots:
        if not 0 < knot < 1 or knot in spline.t:
            raise ValueError("Insert distinct knots inside existing elements.")
        spline = spline.insert_knot(knot)
        q, _ = np.linalg.qr(spline.c[active], mode="complete")
        added = np.zeros(len(spline.c))
        added[active] = q[:, -1]
        spline = BSpline(spline.t, np.column_stack((spline.c, added)), degree)
    return BSpline(spline.t, spline.c[:, original:], degree)


def refinement_fields(table, splines, degree):
    """Scalar jumps and their currents, ordered by refinement level."""
    a, v = table["labels"][:, :2].T
    s, c = np.sin(a), np.cos(a)
    u = INNER + (OUTER - INNER) * s**2
    mu = s * np.sqrt(OUTER / u)
    mu_a = INNER * np.sqrt(OUTER) * c / u**1.5
    modes = np.r_[0, np.repeat(np.arange(1, degree + 1), 2)]
    F = np.column_stack(
        [np.ones(len(a))] + [f(m * v) for m in range(1, degree + 1) for f in (np.cos, np.sin)]
    )
    Fv = np.column_stack(
        [np.zeros(len(a))]
        + [g for m in range(1, degree + 1) for g in (-m * np.sin(m * v), m * np.cos(m * v))]
    )
    scalar, da, dv = [], [], []
    for region, (coordinate, derivative) in enumerate(((mu, mu_a), (s, c))):
        radial = splines[region](coordinate)
        radial_a = splines[region](coordinate, nu=1) * derivative[:, None]
        polar = c[:, None] ** modes if region else np.ones_like(F)
        polar_a = np.zeros_like(F)
        if region:
            polar_a[:, 1:] = -s[:, None] * modes[1:] * c[:, None] ** (modes[1:] - 1)
        for leg in (0, 1):
            active = ((table["region"] == region) & (table["leg"] == leg))[:, None, None]
            scalar.append(radial[:, :, None] * (polar * F)[:, None] * active)
            da.append(
                (
                    radial_a[:, :, None] * (polar * F)[:, None]
                    + radial[:, :, None] * (polar_a * F)[:, None]
                )
                * active
            )
            dv.append(radial[:, :, None] * (polar * Fv)[:, None] * active)
    scalar, da, dv = (
        INNER * np.stack(parts, axis=2).reshape(len(a), -1) for parts in (scalar, da, dv)
    )
    n = table["points"] / INNER
    ja, jv = table["surface_jacobian"].transpose(1, 0, 2)
    area = np.einsum("pc,pc->p", n, np.cross(ja, jv))
    gradient = (
        np.cross(jv, n)[..., None] * da[:, None] + np.cross(n, ja)[..., None] * dv[:, None]
    ) / area[:, None, None]
    return scalar, np.cross(n[..., None], gradient, axis=1)


def meridians(trial, geometry, knots, *, order, longitudes):
    """Split at old and new knots without changing any field."""
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=np.concatenate(knots),
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    for index in range(longitudes):
        table = {k: v[membership == index] for k, v in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        yield table


def check(trial, geometry, splines, knots, coefficients):
    """Independent fields and curls on every re-solved subspace."""
    count = int(trial["upper_interface_start"])
    degree = int(trial["lower_interface_longitude_degree"])
    cases = coefficients.shape[1] // 4
    field = igrf_snapshot()
    error, norm, electric_error, electric_norm = (np.zeros(4 * cases) for _ in range(4))

    def fields(table):
        current = potential_boundary_modes(
            trial,
            geometry,
            table,
            trial["projection"],
            lower=True,
            amplitudes=coefficients[:count],
        )
        current += refinement_fields(table, splines, degree)[1] @ coefficients[count:]
        target = np.tile(target_fields(table)[1], cases)
        electric = boundary_electric(
            field, table["points"], current - target, sheet_current=current - target
        )[1]
        target_E = boundary_electric(field, table["points"], target, sheet_current=target)[1]
        return current, target, electric, target_E

    for table in meridians(trial, geometry, knots, order=19, longitudes=97):
        current, target, electric, target_E = fields(table)
        for total, values in (
            (error, current - target),
            (norm, target),
            (electric_error, electric),
            (electric_norm, target_E),
        ):
            total += np.einsum("pck,pck,p->k", values, values, table["weights"])
    rows = [
        dict(
            relative_current_L2=np.sqrt(error / norm).reshape(cases, 4)[k].tolist(),
            relative_electric_L2=np.sqrt(electric_error / electric_norm)
            .reshape(cases, 4)[k]
            .tolist(),
            probes=[],
        )
        for k in range(cases)
    ]
    for region, angle in (("closed", np.pi / 2 - 0.00375), ("cap", 0.00375)):
        for leg in (0, 1):
            for step in (1e-4, 5e-5):
                labels = np.array([angle, 2.7, 1.0]) + np.vstack(
                    (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
                )
                x, J = tube_jacobian(geometry[region], labels)
                table = dict(
                    points=x[:, leg],
                    labels=labels,
                    region=np.full(9, int(region == "cap")),
                    leg=np.full(9, leg),
                    surface_jacobian=J[:, :2, leg],
                )
                electric = fields(table)[2]
                curl = surface_curl_at_probe(x[:, leg], J[:, :, leg], electric, step)
                scale = np.sqrt(electric_norm / (4 * np.pi * INNER**2)) / INNER
                for k, row in enumerate(rows):
                    row["probes"].append(
                        dict(
                            region=region,
                            leg=leg,
                            step=step,
                            normalized_curl=(abs(curl) / scale).reshape(cases, 4)[k].tolist(),
                        )
                    )
    return rows


def main():
    """Assemble once; solve the nested local-refinement comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh evidence path.")
    if min(args.levels, args.order, args.longitudes) < 1:
        parser.error("Use positive refinement and quadrature counts.")
    started = perf_counter()
    baseline = json.loads(args.baseline.read_text())
    matrix_path = args.baseline.with_suffix(".npz")
    for path in (args.state, matrix_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != baseline["provenance"][str(path)]:
            parser.error(f"Changed baseline input: {path}")
    h, geometry, _ = read_steady(args.state)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    degree, intervals, m = (
        int(trial[k])
        for k in (
            "lower_interface_order",
            "lower_interface_intervals",
            "lower_interface_longitude_degree",
        )
    )
    distance, knots = interface_knots(intervals, args.levels)
    splines = tuple(
        inserted_splines(degree, intervals, k, cap=bool(region)) for region, k in enumerate(knots)
    )
    per_level = 4 * (2 * m + 1)
    size = count + args.levels * per_level
    D, rhs = np.zeros((size, size)), np.zeros((size, 4))
    field = igrf_snapshot()
    for index, table in enumerate(
        meridians(trial, geometry, knots, order=args.order, longitudes=args.longitudes)
    ):
        old = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        new = refinement_fields(table, splines, m)[1]
        K = np.concatenate((old, new), axis=-1)
        E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
        target = target_fields(table)[1]
        drive = boundary_electric(field, table["points"], target, sheet_current=target)[1]
        D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
        rhs += np.einsum("pci,pck,p->ik", K, drive, table["weights"], optimize=True)
        if (index + 1) % 16 == 0:
            print("Matched interface work", index + 1, "/", args.longitudes, flush=True)
    coefficients = np.zeros((size, 4 * (args.levels + 1)))
    residuals = []
    for level in range(args.levels + 1):
        n = count + per_level * level
        scale = np.sqrt(np.diag(D)[:n])
        balanced = D[:n, :n] / scale[:, None] / scale[None]
        cho_factor((balanced + balanced.T) / 2)
        value = solve(balanced, rhs[:n] / scale[:, None]) / scale[:, None]
        coefficients[:n, 4 * level : 4 * (level + 1)] = value
        residuals.append(
            float(np.linalg.norm(D[:n, :n] @ value - rhs[:n]) / np.linalg.norm(rhs[:n]))
        )
    with np.load(matrix_path) as saved:
        D0, rhs0, c0 = (
            saved["matrix"][:count, :count],
            saved["forcing"][:count],
            saved["original_coefficients"],
        )
    G = (D0 + D0.T) / 2
    defect = (D[:count, :count] - D0) @ c0 - (rhs[:count] - rhs0)
    reference_change = np.sqrt(
        np.einsum("ik,ik->k", defect, cho_solve(cho_factor(G), defect))
        / np.einsum("ik,ij,jk->k", c0, G, c0)
    )
    rows = check(trial, geometry, splines, knots, coefficients)
    for level, row in enumerate(rows):
        row.update(
            level=level,
            potential_count=count + per_level * level,
            relative_algebraic_residual=residuals[level],
        )
    result = args.output.with_suffix(".npz")
    np.savez_compressed(
        result,
        matrix=D,
        forcing=rhs,
        coefficients=coefficients,
        closed_knots=knots[0],
        cap_knots=knots[1],
    )
    paths = [
        args.baseline,
        matrix_path,
        args.state,
        result,
        Path(__file__),
        Path(__file__).with_name("remainder_enrichment.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = dict(baseline["provenance"])
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        state=str(args.state),
        order=args.order,
        longitudes=args.longitudes,
        apex_offsets=distance.tolist(),
        closed_knots=knots[0].tolist(),
        cap_knots=knots[1].tolist(),
        retained_relative_dual_change=reference_change.tolist(),
        cases=baseline["cases"],
        rows=rows,
        seconds=perf_counter() - started,
        provenance=provenance,
    )
    # That exact-in-enriched-space label belongs to the log experiment;
    # the present spline spaces do not contain any logarithmic function.
    output["cases"][1] = "closed logarithmic remainder"
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "provenance"}), flush=True)


if __name__ == "__main__":
    main()
