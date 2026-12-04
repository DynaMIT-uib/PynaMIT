"""Interior ideal E and endpoint compatibility on a saved trajectory.

Transport the lower-boundary electric covectors along actual traced
field lines, subtracting the full magnetic-rate ribbon flux. Reuse the
existing PynaMIT mapping primitive. Neither the time evolution nor
either boundary law is fitted or changed by this observation.

The two along-line Faraday components define this reconstruction.
Their satisfaction is not independent validation. The other-end
boundary fields, seed surface Faraday, magnetic solenoidality and
resolved interface transmission must be checked separately.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import boundary_fields, total_modes

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators

# isort: split
# observe_coupled_fields selects the frozen experimental chart code.
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian, tube_radius
from steady_check import igrf_snapshot


def leg_ribbon(geometry, region, leg, angle, longitude, start, end, *, order):
    """One traced leg between arbitrary fractions, in Cartesian axes.

    Fractions run from apex/upper sphere (0) to ionosphere (1).
    Their integration weights retain orientation. On caps, integrate
    in sqrt(fraction) to resolve the known upper-end square root.
    Radius determines positions along a field line, not its direction.
    The geometric Jacobian supplies both transverse duals; there is
    no division by the background radial magnetic field.
    """
    angle, longitude, start, end = (
        np.asarray(x).ravel() for x in np.broadcast_arrays(angle, longitude, start, end)
    )
    z, w = roots_legendre(order)
    left, right = (np.sqrt(start), np.sqrt(end)) if region == "cap" else (start, end)
    coordinate = (left[:, None] + right[:, None] + (right - left)[:, None] * z) / 2
    weight = (right - left)[:, None] * w / 2
    if region == "cap":
        fraction, weight = coordinate**2, 2 * coordinate * weight
    else:
        fraction = coordinate
    labels = np.stack(
        (
            np.broadcast_to(angle[:, None], fraction.shape),
            np.broadcast_to(longitude[:, None], fraction.shape),
            fraction,
        ),
        axis=-1,
    ).reshape(-1, 3)
    points, J = tube_jacobian(geometry[region], labels)
    J = J[:, :, leg].reshape(len(angle), order, 3, 3)
    area = np.cross(J[:, :, 2, None], J[:, :, :2]) * weight[..., None, None]
    ends = np.stack([np.column_stack((angle, longitude, f)) for f in (start, end)])
    endpoints, endpoint_J = tube_jacobian(geometry[region], ends.reshape(-1, 3))
    endpoints = endpoints[:, leg].reshape(2, len(angle), 3)
    endpoint_J = endpoint_J[:, :, leg].reshape(2, len(angle), 3, 3)
    gradients = np.linalg.inv(endpoint_J.swapaxes(-1, -2))[:, :, :2]
    ribbon = dict(
        area_weights=area.transpose(2, 3, 0, 1),
        endpoint_tangents=endpoint_J[:, :, :2].transpose(0, 2, 3, 1),
        endpoint_gradients=gradients.transpose(0, 2, 3, 1),
    )
    return (
        ribbon,
        dict(points=endpoints, labels=ends, jacobian=endpoint_J),
        points[:, leg],
        tube_radius(region, labels[:, 0], labels[:, 2])[0],
    )


def magnetic_values(currents, traces, points, radii, *, green_order):
    """Synthesize the complete Cartesian magnetic field in batches."""
    result = np.empty((len(points), 3, traces.shape[-1]))
    for start in range(0, len(points), 32):
        take = slice(start, start + 32)
        unique, inverse = np.unique(radii[take], return_inverse=True)
        modes = total_modes(currents, traces, unique, green_order=green_order)[inverse]
        _, normal, Y, G = spherical_arrays(points[take], currents["basis"])
        result[take] = normal[..., None] * np.einsum("pk,pkf->pf", Y, modes[:, 0])[:, None]
        result[take] += np.einsum("pck,pkf->pcf", G, modes[:, 1])
        result[take] += np.einsum(
            "pck,pkf->pcf", np.cross(normal[..., None], G, axis=1), modes[:, 2]
        )
    return result


def main():
    """Observe endpoints and finite-offset interior interface traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--magnetic", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--green-order", type=int, required=True)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument("--offsets", type=float, nargs="+", default=[0.05, 0.025, 0.0125])
    parser.add_argument("--radii", type=float, nargs="+", default=[1.2, 1.35])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve preceding evidence; choose a fresh output.")
    if (
        min(*args.orders, args.green_order) < 2
        or min(args.offsets) <= 0
        or not INNER < min(args.radii) <= max(args.radii) < OUTER - max(args.offsets)
    ):
        parser.error("Use positive orders/offsets and interior radii below every selected apex.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.trajectory.with_suffix(".npz"), provenance)
    magnetic, mr = read_arrays(args.magnetic.with_suffix(".npz"), provenance)
    if mr["trajectory_sha256"] != report["sha256"]:
        raise ValueError("Magnetic fields and electric loads must use the identical trajectory.")
    np.testing.assert_array_equal(saved["times"], magnetic["times"])
    geometry_path = Path(report["geometry"])
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if (
        digest != report["provenance"][str(geometry_path)]
        or digest != mr["provenance"][str(geometry_path)]
    ):
        raise ValueError("Changed physical geometry.")
    paths = [
        Path(__file__),
        args.trajectory.with_suffix(".json"),
        args.magnetic.with_suffix(".json"),
        geometry_path,
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            boundary_fields,
            total_modes,
            spherical_arrays,
            tube_jacobian,
            ribbon_electric_field_operators,
            igrf_snapshot,
        )
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    basis = SHBasis(mr["options"]["degree"], mr["options"]["degree"], legendre_method="scipy")
    nt = len(saved["times"])
    currents = dict(
        basis=basis,
        coefficients=magnetic["coefficients"][..., nt:],
        source="independent-segments",
        current_field="free",
    )
    traces = magnetic["traces"][..., nt:]
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M
    rows, arrays, interior, closed_ends = [], {}, {}, {}
    for order in args.orders:
        for region in ("closed", "cap"):
            apex, longitude = np.meshgrid(
                OUTER + (-1 if region == "closed" else 1) * np.asarray(args.offsets),
                args.longitudes,
                indexing="ij",
            )
            apex, longitude = apex.ravel(), longitude.ravel()
            angle = np.arcsin(
                np.sqrt(
                    (apex - INNER) / (OUTER - INNER) if region == "closed" else 1 - OUTER / apex
                )
            )
            for leg in (0, 1):
                for radius in (None, *args.radii):
                    if radius is None:
                        fraction = np.zeros_like(angle)
                    elif region == "closed":
                        fraction = np.sqrt((apex - radius) / (apex - INNER))
                    else:
                        # Rationalize the exact intersection formula.
                        # Positions stay on the traced field lines.
                        g = np.sqrt(apex - OUTER)
                        fraction = (
                            (OUTER - radius)
                            / (OUTER - INNER)
                            * (np.sqrt(apex - INNER) + g)
                            / (np.sqrt(apex - radius) + g)
                        )
                    ribbon, ends, points, radii = leg_ribbon(
                        geometry, region, leg, angle, longitude, 1, fraction, order=order
                    )
                    lower = dict(
                        points=ends["points"][0],
                        labels=ends["labels"][0],
                        surface_jacobian=ends["jacobian"][0, :, :2],
                        region=np.full(len(angle), region == "cap"),
                        leg=np.full(len(angle), leg),
                    )
                    _, electric, _ = boundary_fields(
                        saved,
                        report["options"],
                        lower,
                        upper=False,
                        field=field,
                        drive_scale=report["controls"]["drive_scale"],
                    )
                    rate = magnetic_values(
                        currents, traces, points, radii, green_order=args.green_order
                    )
                    transport, induction = ribbon_electric_field_operators(ribbon)
                    transported_lower = np.asarray(
                        transport(electric[..., :nt].swapaxes(0, 1))
                    ).swapaxes(0, 1)
                    mapped_inductive = np.asarray(induction(rate.swapaxes(0, 1))).swapaxes(0, 1)
                    mapped = transported_lower + mapped_inductive
                    endpoint = ends["points"][1]
                    background = field(endpoint)[0]
                    parallel = (
                        np.einsum("pc,pcf->pf", background, mapped)
                        / np.linalg.norm(background, axis=1)[:, None]
                    )
                    key = f"q{order}_{region}_leg{leg}_r{radius}"
                    arrays[key + "_points"] = endpoint
                    arrays[key + "_electric_V_per_m"] = unit * mapped
                    arrays[key + "_transported_lower_V_per_m"] = unit * transported_lower
                    arrays[key + "_inductive_V_per_m"] = unit * mapped_inductive
                    row = dict(
                        order=order,
                        region=region,
                        leg=leg,
                        radius=radius,
                        apex=apex.tolist(),
                        longitude=longitude.tolist(),
                        electric_norm_V_per_m=(unit * np.linalg.norm(mapped, axis=1)).tolist(),
                        parallel_V_per_m=(unit * parallel).tolist(),
                    )
                    if radius is None and region == "cap":
                        upper = dict(
                            lower,
                            points=endpoint,
                            labels=ends["labels"][1],
                            surface_jacobian=ends["jacobian"][1, :, :2],
                        )
                        _, prescribed, _ = boundary_fields(
                            saved,
                            report["options"],
                            upper,
                            upper=True,
                            field=field,
                            drive_scale=report["controls"]["drive_scale"],
                        )
                        row["endpoint_mismatch_V_per_m"] = (
                            unit * (mapped - prescribed[..., :nt])
                        ).tolist()
                        arrays[key + "_prescribed_V_per_m"] = unit * prescribed[..., :nt]
                    elif radius is None:
                        closed_ends[order, leg] = endpoint, mapped
                    else:
                        interior[order, region, leg, radius] = (
                            endpoint,
                            mapped,
                            ends["jacobian"][1, :, 1],
                        )
                    rows.append(row)
                    print("Observed interior E", key, perf_counter() - started, flush=True)
    joins, interfaces = [], []
    for order in args.orders:
        x0, E0 = closed_ends[order, 0]
        x1, E1 = closed_ends[order, 1]
        joins.append(
            dict(
                order=order,
                point_separation_km=(
                    REFERENCE_RADIUS_M / 1000 * np.linalg.norm(x0 - x1, axis=1)
                ).tolist(),
                endpoint_mismatch_V_per_m=(unit * (E0 - E1)).tolist(),
            )
        )
        for leg in (0, 1):
            for radius in args.radii:
                xm, Em, vm = interior[order, "closed", leg, radius]
                xp, Ep, vp = interior[order, "cap", leg, radius]
                # Compare covectors in the shared apex-longitude label.
                # Finite offsets are NOT extrapolated to exact traces.
                difference = np.einsum("pc,pcf->pf", vp, Ep) - np.einsum("pc,pcf->pf", vm, Em)
                interfaces.append(
                    dict(
                        order=order,
                        leg=leg,
                        radius=radius,
                        offsets=args.offsets,
                        longitudes=args.longitudes,
                        shape=[len(args.offsets), len(args.longitudes)],
                        separation_km=(
                            REFERENCE_RADIUS_M / 1000 * np.linalg.norm(xp - xm, axis=1)
                        ).tolist(),
                        longitude_covector_difference_V_per_rad=(
                            unit * REFERENCE_RADIUS_M * difference
                        ).tolist(),
                    )
                )
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed observation input: " + path)
    np.savez_compressed(args.output.with_suffix(".npz"), times=saved["times"], **arrays)
    result = dict(
        scope=__doc__,
        conventions=dict(
            positions="Geocentric Cartesian coordinates in reference Earth radii.",
            components="Geocentric Cartesian x, y, z; electric field in V/m.",
            longitude="Geographic apex-longitude label in radians; not constant along an IGRF line.",
            separation="Euclidean point separation, not normal distance or geodesic distance.",
            transported_lower="The instantaneous lower load, not the pre-step or static field.",
            interface="Finite-offset tangential covectors; no extrapolation to the singular trace.",
        ),
        trajectory_sha256=report["sha256"],
        magnetic_sha256=mr["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        times_s=saved["times"].tolist(),
        rows=rows,
        closed_apex_joins=joins,
        finite_offset_interfaces=interfaces,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
