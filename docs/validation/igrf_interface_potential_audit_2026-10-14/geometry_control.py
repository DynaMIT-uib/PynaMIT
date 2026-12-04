"""Check separator geometry before rebuilding magnetic source integrals.

At the separator u_angle=0. On a cap leg the radius chart gives
X_angle=sqrt(R/(R-a))*(1-f)*X_f. At its lower endpoint this is zero;
on the closed side it vanishes along the entire separator. Interpolation
must preserve this chain rule, not merely accurate endpoint positions.

This is a geometry control, not a new boundary-loaded trajectory. Old
source integrals and histories must not be combined with the new chart.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_boundary_field import endpoint_coordinates
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry, tube_jacobian, tube_radius


def assess(geometry, field, samples, exact):
    """Check derivatives, orientation and independent traces."""
    region = geometry["region"]
    x, jac = tube_jacobian(geometry, samples)
    b = field(x)[0]
    alignment = np.linalg.norm(np.cross(jac[:, 2], b), axis=-1) / (
        np.linalg.norm(jac[:, 2], axis=-1) * np.linalg.norm(b, axis=-1)
    )
    v, f = np.meshgrid(np.arange(128) * 2 * np.pi / 128, [0, 0.13, 0.47, 0.86, 1])
    a = np.full(v.size, 0.0 if region == "cap" else np.pi / 2)
    _, jac = tube_jacobian(geometry, np.column_stack((a, v.ravel(), f.ravel())))
    expected = (
        np.sqrt(OUTER / (OUTER - INNER)) * (1 - f.ravel())[:, None, None] * jac[:, 2]
        if region == "cap"
        else np.zeros_like(jac[:, 0])
    )
    result = dict(
        traced_position_max_error=float(np.max(np.linalg.norm(x - exact, axis=-1))),
        field_alignment_max_error=float(alignment.max()),
        separator_chain_rule_max_error=float(np.max(abs(jac[:, 0] - expected))),
        lower_footprint_angle_derivative=float(np.max(abs(jac[f.ravel() == 1, 0]))),
        approach=[],
    )
    longitude = np.arange(128) * 2 * np.pi / 128
    signs = None
    for distance in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        angle = distance if region == "cap" else np.pi / 2 - distance
        labels = np.column_stack(
            (np.full_like(longitude, angle), longitude, np.ones_like(longitude))
        )
        x, jac = tube_jacobian(geometry, labels)
        oriented_area = np.sum(np.cross(jac[:, 0], jac[:, 1]) * x / INNER, axis=-1)
        if signs is None:
            signs = np.sign(oriented_area)
        result["approach"].append(
            dict(
                chart_distance=distance,
                reversed_orientations=int(np.count_nonzero(signs * oriented_area < 0)),
                minimum_scaled_area=float(np.min(signs * oriented_area / distance)),
                maximum_scaled_area=float(np.max(signs * oriented_area / distance)),
            )
        )
    if region == "cap":
        labels = np.column_stack(
            (np.full_like(longitude, np.pi / 2), longitude, np.ones_like(longitude))
        )
        x, jac = tube_jacobian(geometry, labels)
        result["polar_position_spread"] = float(
            np.max(np.linalg.norm(x - x.mean(axis=0), axis=-1))
        )
        result["polar_longitude_derivative"] = float(np.max(np.linalg.norm(jac[:, 1], axis=-1)))
    return result


def main():
    """Prepare and independently check a constrained IGRF chart."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=20)
    parser.add_argument("--longitudes", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed geometry control.")
    field, arrays, report = igrf_snapshot(), {}, {}
    with np.load(args.previous) as previous:
        for region in ("closed", "cap"):
            old = dict(
                region=region,
                **{
                    k: previous[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")
                },
            )
            new = prepare_tube_geometry(
                field, region, degree=args.degree, along_degree=16, longitudes=args.longitudes
            )
            samples = np.array(
                [[0.012, 0.31, 0.87], [0.18, 1.4, 0.23], [0.46, 2.7, 0.51], [1.31, 4.7, 0.93]]
            )
            exact = []
            for angle, longitude, fraction in samples:
                apex = endpoint_coordinates(region, angle)[0]
                radius = tube_radius(region, angle, fraction)[0]
                x = apex_sphere_samples(field, [apex], [longitude], radius, rtol=2e-12)[0]
                exact.append(x[:, 0])
            report[region] = {
                name: assess(g, field, samples, np.asarray(exact))
                for name, g in (("previous", old), ("constrained", new))
            }
            for key in ("coefficients", "derivatives", "orders"):
                arrays[f"{region}_{key}"] = new[key]
            for radius, name in [(INNER, "inner")] + (
                [(OUTER, "upper")] if region == "cap" else []
            ):
                arrays[f"{region}_{name}"] = new["boundaries"][radius]["coefficients"]
            print(region, report[region], flush=True)
    np.savez_compressed(destination, **arrays)
    paths = [
        Path(__file__),
        args.previous,
        destination,
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_currents.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                geometry=str(destination),
                degree=args.degree,
                longitudes=args.longitudes,
                results=report,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
