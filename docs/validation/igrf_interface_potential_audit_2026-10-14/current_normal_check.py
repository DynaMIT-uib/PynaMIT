"""Separate lower-boundary Faraday error from the FAC magnetic cutoff.

Keep the saved ODE rates and constitutive electric curl. Replace only
the particular-current normal field by Biot--Savart integration along
the actual curved FACs and separating sheets. The complete lower
potential and regular upper correction are unchanged. Radial Green
returns outside the gap contribute exactly zero radial magnetic field;
they are not conducting field lines or an added physical load.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import refined_current_coordinates
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import (
    curve_current_field,
    tube_jacobian,
    tube_sheet_geometry,
)
from trial_refinement_check import matched_record


def main():
    """Refine source and curve quadrature on one fixed history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--complete-lower", type=Path, required=True)
    parser.add_argument("--probes", type=int, nargs="+", default=[7])
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 18])
    parser.add_argument("--segments", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--longitudes", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed current-normal check.")
    implementations = [
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("trial_refinement_check.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in implementations}
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    with np.load(args.history) as h:
        times, rates = h["times"], h["rate"]
        degree = int(h["energy_degree"])
        current_normal = h["current_normal"][0] @ rates[:, -h["current_normal"].shape[-1] :].T
        chi, U = h["lower_jump"] @ rates.T, h["upper_trace"] @ rates.T
        steady_path = Path(report["options"]["steady"])
        options = json.loads(steady_path.read_text())["options"]
        S, p, m = refined_current_coordinates(
            h["coordinates"],
            options["closed_degree"],
            options["closed_longitude_degree"],
            h["cap_coordinates"],
            options["cap_longitude_degree"],
        )
    size = (p + 1) * (2 * m + 1)
    lower = matched_record(args.complete_lower, digest, times)
    source_order = max(row["order"] for row in lower["lower_normal_control"])
    available = [row for row in lower["lower_normal_control"] if row["order"] == source_order]
    rows = [available[i] for i in args.probes]
    geometry_path = Path(options["geometry"])
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    with np.load(geometry_path) as data:
        geometry = {}
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{
                    key: data[f"{region}_{key}"]
                    for key in ("coefficients", "derivatives", "orders")
                },
                boundaries={
                    radius: dict(
                        region=region,
                        radius=radius,
                        orders=data[f"{region}_orders"],
                        coefficients=data[f"{region}_{name}"],
                    )
                    for radius, name in [(INNER, "inner")]
                    + ([(OUTER, "upper")] if region == "cap" else [])
                },
            )
    points = np.array(
        [
            tube_jacobian(
                geometry[row["region"]], np.array([[row["angle"], row["longitude"], 1.0]])
            )[0][0, row["leg"]]
            for row in rows
        ]
    )
    sheet, sheet_error = continuous_sheet_field(
        tube_sheet_geometry(geometry["cap"]),
        points,
        longitude_degree=m,
        rtol=1e-8,
        atol=1e-11,
        probe_longitudes=[row["longitude"] for row in rows],
    )
    sheet_map = np.einsum("pc,pck->pk", points / INNER, sheet)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    regular = (
        ell[:, None]
        / INNER
        * (INNER / OUTER) ** ell[:, None]
        * (U - (ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1))[:, None] * chi)
    )
    results = []
    rules = np.array([(order, segments) for order in args.orders for segments in args.segments])
    normal_maps = np.empty((len(rules), len(rows), S.shape[1]))
    represented_maps = np.empty((len(rows), S.shape[1]))
    with np.load(args.history) as h:
        normal_coefficients = h["current_normal"][0]
    for index, (row, point) in enumerate(zip(rows, points, strict=True)):
        Y = spherical_arrays(point[None], basis, include_gradient=False)[2][0]
        represented_maps[index] = Y @ normal_coefficients
        represented = Y @ current_normal
        original = np.asarray(row["corrected_total_rate"])
        np.testing.assert_allclose(
            original,
            represented + Y @ regular + row["complete_lower_potential_rate"],
            atol=1e-17,
            rtol=1e-10,
        )
        curl = np.asarray(row["faraday_defect"]) - original
        finite = []
        for cutoff in (24, 32, 48, 64, 80, degree):
            keep = ell <= cutoff
            normal = original - Y[~keep] @ current_normal[~keep]
            finite.append(
                dict(
                    degree=cutoff,
                    current_normal_rate=(Y[keep] @ current_normal[keep]).tolist(),
                    relative_faraday=float(
                        np.linalg.norm((normal + curl)[1:]) / np.linalg.norm(normal[1:])
                    ),
                )
            )
        for rule_index, (order, segments) in enumerate(rules):
            direct_map = np.zeros(len(S))
            direct_map[3 * size :] = sheet_map[index]
            for region, start, count in (("closed", 0, size), ("cap", size, 2 * size)):
                angle = (
                    row["angle"]
                    if row["region"] == region
                    else 0
                    if region == "cap"
                    else np.pi / 2
                )
                field = curve_current_field(
                    geometry[region],
                    point,
                    np.array([angle, row["longitude"], 1.0]),
                    order=order,
                    segments=segments,
                    radial_degree=p,
                    longitude_degree=m,
                    cap_profile="grazing",
                    longitude_order=args.longitudes,
                )
                direct_map[start : start + count] = (point / INNER) @ field
            normal_maps[rule_index, index] = direct_map @ S
            direct = normal_maps[rule_index, index] @ rates[:, -S.shape[1] :].T
            normal = original + direct - represented
            results.append(
                dict(
                    **{key: row[key] for key in ("region", "angle", "longitude", "leg")},
                    order=int(order),
                    segments=int(segments),
                    current_normal_rate=direct.tolist(),
                    corrected_total_rate=normal.tolist(),
                    electric_curl=curl.tolist(),
                    faraday_defect=(normal + curl).tolist(),
                    relative_faraday=float(
                        np.linalg.norm((normal + curl)[1:]) / np.linalg.norm(normal[1:])
                    ),
                    finite_cutoffs=finite,
                )
            )
            print(
                "Direct current normal",
                index,
                order,
                segments,
                results[-1]["relative_faraday"],
                flush=True,
            )
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        args.complete_lower,
        steady_path,
        geometry_path,
    ]
    fields_path = args.output.with_suffix(".npz")
    np.savez_compressed(
        fields_path,
        scope="Time-independent current-normal evaluation maps on these probes, not evolved states.",
        coordinates=S,
        points=points,
        probes=np.array(
            [
                [int(row["region"] == "cap"), row["angle"], row["longitude"], row["leg"]]
                for row in rows
            ]
        ),
        rules=rules,
        normal_maps=normal_maps,
        represented_maps=represented_maps,
        geometry_hash=report["provenance"][str(geometry_path)],
    )
    paths.append(fields_path)
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                times=times.tolist(),
                results=results,
                sheet_quadrature=sheet_error,
                longitudes=args.longitudes,
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
