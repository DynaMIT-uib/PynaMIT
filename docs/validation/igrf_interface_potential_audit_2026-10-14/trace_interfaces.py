"""Approach the physical boundary interfaces on one saved solution.

Finite-energy magnetic evolution cannot balance a delta surface curl
of E: the electric component along each boundary interface must agree
from both sides. Check total fields, including FACs, half sheets,
transmission liftings and the drive. This checks endpoint transmission,
not the still-separate volume-interface reconstruction theorem.

Use the saved steady or dynamic trial, never an older hard-coded
geometry. Report finite-distance differences and source-order changes;
do not extrapolate, smooth the sheets or fit away a jump.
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
)
from scripts.tools.check_igrf_boundary_work import upper_boundary_source_field
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, lower_potential_array
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_jacobian,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def main():
    """Check both traces using the supplied solution's actual trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, required=True, help="Steady or trajectory JSON")
    parser.add_argument("--orders", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--angles", type=float, nargs="+", default=[0.04, 0.02, 0.01, 0.005])
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 2.4])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an interface audit.")
    report = json.loads(args.solution.read_text())
    path = args.solution.with_suffix(".npz")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("Solution differs from its recorded hash.")
    h = dict(np.load(path))
    if "boundary_trace_coefficients" in h:
        parser.error("This checks physical source traces, not the rejected truncated-load trial.")
    paths = [args.solution, path]
    if "energy_resolution" in report:
        paths.append(Path(report["options"]["steady"]))
        if (
            hashlib.sha256(paths[-1].read_bytes()).hexdigest()
            != report["provenance"][str(paths[-1])]
        ):
            parser.error("Steady trial differs from the saved trajectory input.")
        steady = json.loads(paths[-1].read_text())
    else:
        steady = report
    options = steady["options"]
    paths.append(Path(options["geometry"]))
    if hashlib.sha256(paths[-1].read_bytes()).hexdigest() != steady["provenance"][str(paths[-1])]:
        parser.error("Geometry differs from the saved solve.")
    geometry = {}
    with np.load(paths[-1]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for radius, key in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    state = np.atleast_2d(h["state"])
    times = h.get("times", np.array([0.0]))
    drive = drive_amplitude(times)
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    field, results = igrf_snapshot(), []
    delta = np.asarray(args.angles)
    for lower, endpoint_leg in ((True, 0), (True, 1), (False, None)):
        for longitude in args.longitudes:
            regions = np.tile([0, 1], len(delta)) if lower else np.ones(2 * len(delta), int)
            legs = np.full(len(regions), endpoint_leg) if lower else np.tile([0, 1], len(delta))
            angle = (
                np.column_stack((np.pi / 2 - delta, delta)).ravel()
                if lower
                else np.repeat(delta, 2)
            )
            labels = np.column_stack(
                (angle, np.full(len(angle), longitude), np.full(len(angle), int(lower)))
            )
            points = np.empty((len(labels), 3))
            for index, region in enumerate(("closed", "cap")):
                rows = regions == index
                if np.any(rows):
                    x, _ = tube_jacobian(geometry[region], labels[rows])
                    points[rows] = x[np.arange(len(x)), legs[rows]]
            _, J = tube_jacobian(geometry["cap"], np.array([[0.0, longitude, float(lower)]]))
            tangent = J[0, 1, endpoint_leg if lower else 0]
            tangent /= np.linalg.norm(tangent)
            previous = None
            for order in args.orders:
                table = dict(points=points, labels=labels, region=regions, leg=legs)
                if lower:
                    table["sheet_current"] = lower_sheet_current_array(
                        geometry, table, order=order, radial_degree=3, longitude_degree=12
                    )
                    table["footprint_potential"], _ = lower_potential_array(
                        field,
                        geometry,
                        table,
                        order=order,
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
                        source_order=order,
                        longitude_degree=options["closed_longitude_degree"],
                    )
                else:
                    table["curl_free_current"] = upper_curl_free_current_array(
                        geometry, table, order=order, radial_degree=3, longitude_degree=12
                    )
                    table["upper_potential"], _ = grazing_potential_array(
                        tube_sheet_geometry(geometry["cap"]),
                        points,
                        longitude_degree=12,
                        probe_longitudes=[longitude],
                    )
                    table["source_field"] = upper_boundary_source_field(table)
                table["cap_current"] = cap_current_modes(
                    geometry,
                    table,
                    h["cap_coordinates"],
                    source_order=order,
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
                    np.arange(first, state.shape[1]),
                ]
                load = modes @ state[:, active].T
                _, electric, forcing = boundary_electric(
                    field, points, load, sheet_current=load if lower else None
                )
                electric += forcing[..., None] * drive
                along = np.einsum("c,pct->pt", tangent, electric).reshape(len(delta), 2, -1)
                jump = along[:, 0] - along[:, 1]
                scale = np.max(np.linalg.norm(electric, axis=1).reshape(len(delta), 2, -1), axis=1)
                results.append(
                    dict(
                        lower=lower,
                        leg=endpoint_leg,
                        longitude=longitude,
                        source_order=order,
                        distance_between_traces=np.linalg.norm(
                            points[::2] - points[1::2], axis=1
                        ).tolist(),
                        electric_along_curve=along.tolist(),
                        finite_distance_difference=jump.tolist(),
                        relative_difference=(abs(jump) / scale).tolist(),
                        relative_source_order_change=None
                        if previous is None
                        else (abs(jump - previous) / scale).tolist(),
                    )
                )
                previous = jump
                print(
                    "Interface",
                    lower,
                    endpoint_leg,
                    longitude,
                    order,
                    "relative jumps",
                    (abs(jump) / scale).tolist(),
                    flush=True,
                )
    paths += [
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                solution_sha256=digest,
                times=times.tolist(),
                angles=delta.tolist(),
                interfaces=results,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
