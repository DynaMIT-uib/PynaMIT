"""Prepare direct boundary-work maps without interpolation."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature, lower_potential_array
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def main():
    """Evaluate currents and liftings directly at finer work nodes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--boundary", choices=("inner", "upper"), default="upper")
    parser.add_argument("--longitudes", type=int, default=64)
    parser.add_argument("--longitude-indices", type=int, nargs="+")
    parser.add_argument(
        "--representation", choices=("biot-savart", "boundary-current"), default="biot-savart"
    )
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite source maps.")
    driver = Path("docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py")
    geometry_path = args.geometry
    helpers = runpy.run_path(str(driver))
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    paths = [Path(__file__), driver, geometry_path, *Path("scripts/tools").glob("check_igrf_*.py")]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    samples = chart_quadrature(
        geometry,
        args.boundary,
        order=args.order,
        longitudes=args.longitudes,
        coordinate="dipole_mu",
    )
    # Each longitude is an independent source evaluation. Save it as
    # soon as it succeeds; never accept an incomplete global table.
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest = directory / "inputs.json"
    signature = dict(
        order=args.order,
        longitudes=args.longitudes,
        source_order=args.source_order,
        boundary=args.boundary,
        representation=args.representation,
        provenance=provenance,
    )
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError("Checkpoint inputs changed; use a new output path.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    longitudes, membership = np.unique(samples["labels"][:, 1], return_inverse=True)
    indices = range(len(longitudes)) if args.longitude_indices is None else args.longitude_indices
    if any(index < 0 or index >= len(longitudes) for index in indices):
        parser.error("Longitude index outside the work grid.")
    field = igrf_snapshot()
    for index in indices:
        checkpoint = directory / f"longitude-{index:03d}.npz"
        if checkpoint.exists():
            print("Reusing", checkpoint.name, flush=True)
            continue
        rows = membership == index
        part = {k: v[rows] for k, v in samples.items()}
        if args.representation == "boundary-current" and args.boundary == "inner":
            part["sheet_current"] = lower_sheet_current_array(
                geometry, part, order=args.source_order, radial_degree=3, longitude_degree=12
            )
            part["footprint_potential"], _ = lower_potential_array(
                field,
                geometry,
                part,
                order=args.source_order,
                radial_degree=3,
                longitude_degree=12,
                inner_trace=True,
                transmission_lifting=True,
                grazing_lifting=True,
            )
        elif args.representation == "boundary-current":
            part["curl_free_current"] = upper_curl_free_current_array(
                geometry, part, order=args.source_order, radial_degree=3, longitude_degree=12
            )
            part["upper_potential"], _ = grazing_potential_array(
                tube_sheet_geometry(geometry["cap"]),
                part["points"],
                longitude_degree=12,
                probe_longitudes=[longitudes[index]],
            )
        else:
            part = helpers["boundary_arrays"](
                field,
                geometry,
                part,
                lower=args.boundary == "inner",
                maximum=3,
                maximum_longitude=12,
                source_order=args.source_order,
                segments=128,
            )
        pending = checkpoint.with_suffix(".pending.npz")
        np.savez_compressed(pending, **part)
        pending.replace(checkpoint)
        print("Saved", checkpoint, flush=True)
    checkpoints = [directory / f"longitude-{index:03d}.npz" for index in range(len(longitudes))]
    if args.longitude_indices is not None:
        print(
            "Requested longitude checkpoints saved. Global assembly was not requested.", flush=True
        )
        return
    table = dict(samples)
    for index, checkpoint in enumerate(checkpoints):
        part = dict(np.load(checkpoint))
        rows = membership == index
        for key in samples:
            np.testing.assert_array_equal(part[key], samples[key][rows])
        for key in part.keys() - samples.keys():
            if key not in table:
                table[key] = np.empty(
                    (len(membership),) + part[key].shape[1:], dtype=part[key].dtype
                )
            table[key][rows] = part[key]
    np.savez_compressed(args.output, **table)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                options=dict(
                    order=args.order,
                    longitudes=args.longitudes,
                    source_order=args.source_order,
                    boundary=args.boundary,
                    representation=args.representation,
                    segments=128,
                ),
                provenance=provenance,
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Completed", args.output, flush=True)


if __name__ == "__main__":
    main()
