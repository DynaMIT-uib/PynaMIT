"""Independent upper probes, excluded from the work equations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_curve_quadrature import curve_current_array
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field
from scripts.tools.check_igrf_source_solve import lower_potential_array
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry


def main():
    """Save fresh source maps and spatial difference stencils."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--angles", type=float, nargs="+", default=[0.05, 0.25, 0.65, 1.15])
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 2.1])
    parser.add_argument("--legs", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--step", type=float, default=0.001)
    parser.add_argument(
        "--values-only", action="store_true", help="Boundary-limit values, no derivative stencil"
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite earlier probes.")
    paths = [Path(__file__), args.geometry, *Path("scripts/tools").glob("check_igrf_*.py")]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    geometries = {}
    with np.load(args.geometry) as data:
        for region in ("closed", "cap"):
            g = {k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")}
            g["region"] = region
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometries[region] = g
    step = args.step
    offsets = np.array([k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    if args.values_only:
        offsets = np.empty((0, 3))
    checks, maps = [], {}
    field = igrf_snapshot()
    sheet_geometry = tube_sheet_geometry(geometries["cap"])
    source_options = dict(order=args.source_order, radial_degree=1, longitude_degree=1)
    total = len(args.legs) * len(args.angles) * len(args.longitudes)
    for leg in args.legs:
        for angle in args.angles:
            for longitude in args.longitudes:
                location = np.array([angle, longitude, 0.0])
                labels = np.vstack((location, location + offsets))
                x, jac = tube_jacobian(geometries["cap"], labels)
                samples = dict(points=x[:, leg], labels=labels, region=np.ones(len(x), int))
                volume = curve_current_array(
                    geometries, samples, segments=args.segments, **source_options
                )
                sheet, _ = continuous_sheet_field(
                    sheet_geometry,
                    samples["points"],
                    longitude_degree=1,
                    rtol=2e-8,
                    atol=2e-10,
                    probe_longitudes=labels[:, 1],
                )
                footprint, _ = lower_potential_array(
                    field,
                    geometries,
                    samples,
                    **source_options,
                    transmission_lifting=True,
                    grazing_lifting=True,
                )
                key = f"upper_{len(checks)}"
                samples.update(
                    magnetic=np.concatenate((volume, sheet), axis=-1),
                    footprint_potential=footprint,
                    jacobian=jac[:, :, leg],
                )
                maps.update({key + "_" + k: v for k, v in samples.items()})
                checks.append(
                    dict(
                        domain="upper",
                        region="cap",
                        leg=leg,
                        labels=location.tolist(),
                        probe_key=key,
                    )
                )
                np.savez_compressed(args.output.with_suffix(".npz"), **maps)
                print(f"Independent upper probe {len(checks)}/{total}", flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                checks=checks,
                source_order=args.source_order,
                segments=args.segments,
                difference_step=step,
                values_only=args.values_only,
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
