"""Steady field-line Faraday loops from matched boundary fields.

Join corresponding ionospheric paths by their IGRF field lines. With
E.B0=0, the two field-line sides contribute no voltage. Steady Faraday
therefore requires integral_N(E.dx) - integral_S(E.dx) = 0. Both paths
use the SAME chart orientation, not separately outward orientations.

Reuse hash-checked lower samples on one solved state. --include-upper
evaluates its upper load at the mapped cap endpoints too. Transport the
line tangents through the endpoint Jacobians, not Cartesian vectors.
Closed ribbons connect two ionospheres; cap ribbons connect the upper
sphere to one ionosphere. Neither fits a field or approximates a time
derivative. Interface-crossing ribbons and dynamic flux remain separate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M


def ribbon_balance(first, second):
    """Compare oriented footpoint voltages using each path's own field.

    Each input contains points, signed quadrature tangents and electric
    fields. Normalize by the larger length times tangential-field RMS,
    not a possibly cancelling net voltage. Zero fields have no relative
    normalization; no numerical floor changes their balance.
    """
    voltage, scale, lengths = [], [], []
    for samples in (first, second):
        points, dl, E = (samples[k] for k in ("points", "tangent", "electric"))
        normal = points / np.linalg.norm(points, axis=1)[:, None]
        tangential = E - normal * np.einsum("pc,pc->p", E, normal)[:, None]
        ds = np.linalg.norm(dl, axis=1)
        lengths.append(float(ds.sum()))
        voltage.append(float(np.einsum("pc,pc->", E, dl)))
        scale.append(float(np.sqrt(ds.sum() * np.einsum("pc,pc,p->", tangential, tangential, ds))))
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    defect = voltage[0] - voltage[1]
    return dict(
        footpoint_voltages_V=(np.asarray(voltage) * unit).tolist(),
        ribbon_defect_V=float(defect * unit),
        normalization_V=float(max(scale) * unit),
        normalized_defect=float(defect / max(scale)) if max(scale) else None,
        footpoint_path_lengths_km=(np.asarray(lengths) * REFERENCE_RADIUS_M / 1000).tolist(),
    )


def upper_geometry(geometry, lower):
    """Upper cap endpoints and tangents in shared field-line labels."""
    from steady_check import tube_jacobian

    if np.any(lower["region"] != 1):
        raise ValueError("Only cap field lines end on the upper sphere.")
    labels = lower["labels"].copy()
    labels[:, 2] = 0
    x, jacobian = tube_jacobian(geometry["cap"], labels)
    leg = lower["leg"]
    J = jacobian[np.arange(len(labels)), :2, leg]
    return dict(
        points=x[np.arange(len(labels)), leg],
        labels=labels,
        region=lower["region"],
        leg=leg,
        surface_jacobian=J,
    )


def upper_endpoint_samples(
    h, geometry, field, lower, *, source_order, amplitudes=None, drive_scale=1
):
    """Map a cap path and evaluate the SAME state's upper load law.

    dl_lower=J_lower.T*dq determines signed coordinate line weights.
    dl_upper=J_upper.T*dq preserves the field-line labels and path
    orientation. This is a geometric tangent transformation, not a
    fitted electric field. drive_scale=0 observes only a response,
    as needed for a manufactured-solution error; normally it is one.
    """
    from sources import boundary_values

    table = upper_geometry(geometry, lower)
    J = table["surface_jacobian"]
    lower_J = lower["surface_jacobian"]
    metric = np.einsum("pac,pbc->pab", lower_J, lower_J)
    coordinate_tangent = np.linalg.solve(
        metric, np.einsum("pac,pc->pa", lower_J, lower["tangent"])[..., None]
    )[..., 0]
    tangent = np.einsum("pac,pa->pc", J, coordinate_tangent)
    _, electric, _ = boundary_values(
        h,
        geometry,
        field,
        table,
        lower=False,
        source_order=source_order,
        cap_m=int(h["cap_longitude_degree"]),
        amplitudes=amplitudes,
        drive_scale=drive_scale,
    )
    return dict(points=table["points"], tangent=tangent, electric=electric, labels=table["labels"])


def main():
    """Check completed footpoint pairs in a patch report snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--include-upper",
        action="store_true",
        help="Also check upper-to-ionosphere ribbons on the same state.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report; preserve preceding ribbon evidence.")
    snapshot = args.patch_report.read_bytes()
    parent = json.loads(snapshot)
    if parent["dynamic_solve"]:
        parser.error("Dynamic ribbons also require magnetic-flux rates.")
    upper_provenance, upper_arrays = {}, {}
    if args.include_upper:
        from steady_check import igrf_snapshot, read_steady

        # New upper evaluations must use the same numerical sources as
        # the stored lower fields. Closed-only checks reuse both ends.
        for name, digest in parent["provenance"].items():
            path = Path(name)
            if path.suffix == ".py" and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                parser.error(f"Changed patch-field source: {path}")
        upper_path = args.output.with_suffix(".upper.npz")
        if upper_path.exists():
            parser.error("Use a fresh upper-field evidence path.")
        state_path = Path(parent["options"]["steady"])
        h, geometry, report = read_steady(state_path)
        if report["sha256"] != parent["steady_sha256"]:
            parser.error("Upper and lower fields must describe the identical solved state.")
        field = igrf_snapshot()
        paths = [
            state_path,
            state_path.with_suffix(".json"),
            Path(report["geometry"]),
            Path(__file__).with_name("steady_check.py"),
            Path(__file__).with_name("sources.py"),
            Path("experiments/igrf/boundary_checks.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        upper_provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    pairs = {}
    for strip in parent["strips"]:
        path = Path(strip["field_file"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != strip["field_sha256"]:
            raise ValueError(f"Changed physical patch fields: {path}")
        row = strip["rows"][0]
        key = (row["longitude"], row["perimeter_order"], row["source_order"])
        pair = pairs.setdefault(key, {})
        if row["leg"] in pair:
            raise ValueError("Duplicate footpoint samples for one rule.")
        with np.load(path) as saved:
            pair[row["leg"]] = {k: saved[k] for k in saved.files}
    rows = []
    for pair_index, ((longitude, order, source), pair) in enumerate(pairs.items()):
        if len(pair) != 2:
            continue  # A progress report can contain one completed leg.
        north, south = pair[0], pair[1]
        for key in ("labels", "region", "incidence", "patches"):
            np.testing.assert_array_equal(north[key], south[key])
        for leg in (0, 1):
            np.testing.assert_array_equal(pair[leg]["leg"], leg)
        cap = north["region"] == 1
        upper = {}
        if args.include_upper and np.any(cap):
            for leg in (0, 1):
                lower = {
                    k: pair[leg][k][cap]
                    for k in ("points", "labels", "region", "leg", "surface_jacobian", "tangent")
                }
                upper[leg] = upper_endpoint_samples(h, geometry, field, lower, source_order=source)
                for key, value in upper[leg].items():
                    upper_arrays[f"pair{pair_index}_leg{leg}_{key}"] = value
        angle, v = north["labels"][:, :2].T
        for column, (i, j) in enumerate(north["patches"]):
            closed = parent["options"]["offsets"][j] < 0
            if not closed and (not args.include_upper or parent["options"]["offsets"][i] <= 0):
                continue  # Crossing the separator requires a different ribbon topology.
            selected = north["incidence"][:, column] != 0
            if np.any(north["region"][selected] != int(not closed)):
                raise ValueError("A ribbon must stay in its selected connectivity region.")
            # Constants along each saved rectangular edge are exact.
            # Gauss nodes lie inside the edges, so no corner is shared.
            edges = (
                selected & (v == v[selected].min()),
                selected & (v == v[selected].max()),
                selected & (angle == angle[selected].min()),
                selected & (angle == angle[selected].max()),
            )
            np.testing.assert_array_equal(sum(e.astype(int) for e in edges), selected.astype(int))
            for side, edge in zip(
                ("longitude-low", "longitude-high", "apex-low", "apex-high"), edges, strict=True
            ):
                paths = [
                    dict(
                        points=s["points"][edge],
                        electric=s["electric"][edge],
                        tangent=s["tangent"][edge] * s["incidence"][edge, column, None],
                    )
                    for s in (north, south)
                ]
                cases = (
                    [(None, paths)]
                    if closed
                    else [
                        (
                            leg,
                            [
                                dict(
                                    points=upper[leg]["points"][edge[cap]],
                                    electric=upper[leg]["electric"][edge[cap]],
                                    tangent=upper[leg]["tangent"][edge[cap]]
                                    * north["incidence"][edge, column, None],
                                ),
                                paths[leg],
                            ],
                        )
                        for leg in (0, 1)
                    ]
                )
                for leg, endpoints in cases:
                    rows.append(
                        dict(
                            region="closed" if closed else "cap",
                            leg=leg,
                            upper_sample_pair=pair_index if not closed else None,
                            longitude=longitude,
                            perimeter_order=order,
                            source_order=source,
                            cell_indices=[int(i), int(j)],
                            side=side,
                            **ribbon_balance(*endpoints),
                        )
                    )
    if args.include_upper:
        np.savez_compressed(upper_path, **upper_arrays)
        upper_provenance[str(upper_path)] = hashlib.sha256(upper_path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        steady_sha256=parent["steady_sha256"],
        patch_report=str(args.patch_report),
        patch_report_sha256_at_read=hashlib.sha256(snapshot).hexdigest(),
        patch_report_snapshot=parent,
        rows=rows,
        include_upper=args.include_upper,
        upper_provenance=upper_provenance,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved steady ribbon checks", len(rows), args.output, flush=True)


if __name__ == "__main__":
    main()
