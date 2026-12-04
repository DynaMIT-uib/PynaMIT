"""Independent Faraday circulation on finite interface-crossing patches.

Inspect saved manufactured solutions; do not re-solve or smooth them.
The exact total electric field is zero. Use rectangular patches in
apex-radius/longitude coordinates, on each hemisphere, and integrate
the complete perimeter across both charts. Split at all potential
knots and at the physical interface. Two Gauss rules check integration.

Report actual patch dimensions and circulation divided by perimeter
times the global target Ohmic-field RMS. This is a dimensionless loop
balance, not the pointwise curl normalized by E/radius used in stress
tests. Both diagnostics remain available, with distinct meanings.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes
from interface_refinement import inserted_splines, meridians, refinement_fields
from remainder_enrichment import target_fields
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import REFERENCE_RADIUS_M
from steady_check import INNER, OUTER, boundary_electric, igrf_snapshot, read_steady, tube_jacobian


def loop_quadrature(geometry, leg, longitude, half_width, longitude_width, knots, *, order):
    """Integrate a closed perimeter across both sides of the sheet."""
    z, w = roots_legendre(order)
    u0, u1 = OUTER - half_width, OUTER + half_width
    v0, v1 = longitude - longitude_width / 2, longitude + longitude_width / 2
    tables, tangents, lengths = [], [], []

    def edge(u, v, weights, *, along_u):
        region = (u > OUTER).astype(int)
        for r, name in enumerate(("closed", "cap")):
            selected = region == r
            if not np.any(selected):
                continue
            ui, vi, wi = u[selected], v[selected], weights[selected]
            angle = (
                np.arcsin(np.sqrt((ui - INNER) / (OUTER - INNER)))
                if r == 0
                else np.arcsin(np.sqrt(1 - OUTER / ui))
            )
            labels = np.column_stack((angle, vi, np.ones_like(ui)))
            x, J = tube_jacobian(geometry[name], labels)
            if along_u:
                da_du = (1 / (OUTER - INNER) if r == 0 else OUTER / ui**2) / (
                    2 * np.sin(angle) * np.cos(angle)
                )
                tangent = J[:, 0, leg] * da_du[:, None]
            else:
                tangent = J[:, 1, leg]
            tables.append(
                dict(
                    points=x[:, leg],
                    labels=labels,
                    region=np.full(len(ui), r),
                    leg=np.full(len(ui), leg),
                    surface_jacobian=J[:, :2, leg],
                )
            )
            tangents.append(tangent * wi[:, None])
            lengths.append(np.linalg.norm(tangent, axis=1) * abs(wi))

    closed, cap = knots
    closed_u = INNER * OUTER / (OUTER - (OUTER - INNER) * closed**2)
    cap_u = OUTER / (1 - cap**2)
    edges = np.unique(
        np.r_[
            u0,
            u1,
            OUTER,
            closed_u[(closed_u > u0) & (closed_u < u1)],
            cap_u[(cap_u > u0) & (cap_u < u1)],
        ]
    )
    for va, sign in ((v0, 1), (v1, -1)):
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            mid, half = (left + right) / 2, (right - left) / 2
            u = mid + half * z
            edge(u, np.full_like(u, va), sign * half * w, along_u=True)
    radial_perimeter = sum(np.sum(v) for v in lengths)
    for ua, sign in ((u1, 1), (u0, -1)):
        mid, half = (v0 + v1) / 2, (v1 - v0) / 2
        v = mid + half * z
        edge(np.full_like(v, ua), v, sign * half * w, along_u=False)
    table = {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}
    perimeter = sum(np.sum(v) for v in lengths)
    return (
        table,
        np.concatenate(tangents),
        dict(
            perimeter_m=perimeter * REFERENCE_RADIUS_M,
            mean_transverse_width_m=radial_perimeter / 2 * REFERENCE_RADIUS_M,
            mean_longitudinal_width_m=(perimeter - radial_perimeter) / 2 * REFERENCE_RADIUS_M,
        ),
    )


def main():
    """Check unchanged solutions at declared finite spatial scales."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    report = json.loads(args.study.read_text())
    state = Path(report["state"])
    matrix_path = args.study.with_suffix(".npz")
    for path in (matrix_path, state):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed input: {path}")
    h, geometry, _ = read_steady(state)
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
    knots = (np.array(report["closed_knots"]), np.array(report["cap_knots"]))
    splines = tuple(
        inserted_splines(degree, intervals, k, cap=bool(r)) for r, k in enumerate(knots)
    )
    with np.load(matrix_path) as saved:
        coefficients = saved["coefficients"]
    levels = coefficients.shape[1] // 4
    field, norm = igrf_snapshot(), np.zeros(4)
    for table in meridians(trial, geometry, knots, order=19, longitudes=97):
        K = target_fields(table)[1]
        E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
        norm += np.einsum("pck,pck,p->k", E, E, table["weights"])
    rms = np.sqrt(norm / (4 * np.pi * INNER**2))
    # Split the perimeter at old knots too, not just newly added knots.
    edges = np.arange(1, intervals) / intervals
    split_knots = tuple(np.union1d(edges, k) for k in knots)
    rows = []
    for longitude in (0.7, 2.7, 4.6):
        for leg in (0, 1):
            for half_width in (0.01875, 0.0375, 0.075, 0.15):
                for order in (16, 32):
                    table, tangent, dimensions = loop_quadrature(
                        geometry, leg, longitude, half_width, np.pi / m, split_knots, order=order
                    )
                    current = potential_boundary_modes(
                        trial,
                        geometry,
                        table,
                        trial["projection"],
                        lower=True,
                        amplitudes=coefficients[:count],
                    )
                    current += refinement_fields(table, splines, m)[1] @ coefficients[count:]
                    target = np.tile(target_fields(table)[1], levels)
                    difference = current - target
                    E = boundary_electric(
                        field, table["points"], difference, sheet_current=difference
                    )[1]
                    circulation = np.einsum("pc,pck->k", tangent, E).reshape(levels, 4)
                    perimeter = dimensions["perimeter_m"] / REFERENCE_RADIUS_M
                    rows.append(
                        dict(
                            longitude=longitude,
                            leg=leg,
                            apex_half_width=half_width,
                            order=order,
                            **dimensions,
                            normalized_circulation=(circulation / (perimeter * rms)).tolist(),
                        )
                    )
            print("Resolved-scale loops", longitude, leg, flush=True)
    provenance = dict(report["provenance"])
    for path in (args.study, matrix_path, Path(__file__)):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        study=str(args.study),
        target_electric_rms=rms.tolist(),
        cases=report["cases"],
        potential_counts=[r["potential_count"] for r in report["rows"]],
        rows=rows,
        provenance=provenance,
    )
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for order in (16, 32):
        values = np.array([r["normalized_circulation"] for r in rows if r["order"] == order])
        print(
            "Maximum absolute normalized circulation",
            order,
            np.max(abs(values), axis=0).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    main()
