"""Check lower source quadrature, including near-footprint points."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature, lower_potential_array
from scripts.tools.check_igrf_tube_field import lower_sheet_current_array

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists() or args.output.with_suffix(".npz").exists():
    parser.error("Refusing to overwrite a previous check.")
folder = Path(__file__).resolve().parent
geometry_path = folder.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
paths = [geometry_path, Path(__file__), *Path("scripts/tools").glob("check_igrf_*.py")]
provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
geometries = {}
with np.load(geometry_path) as data:
    for region in ("closed", "cap"):
        g = {key: data[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")}
        g["region"] = region
        g["boundaries"] = {
            r: dict(
                radius=r, region=region, orders=g["orders"], coefficients=data[f"{region}_{name}"]
            )
            for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
        }
        geometries[region] = g
field = igrf_snapshot()
with backend_context("numpy"):
    samples = chart_quadrature(geometries, "inner", order=16, longitudes=48)
    indices = [401, 727, 1543, 1937]
    samples = {key: value[indices] for key, value in samples.items()}
    arrays = dict(samples)
    results = []
    for order in [16, 24, 32]:
        options = dict(order=order, radial_degree=1, longitude_degree=1)
        current = lower_sheet_current_array(geometries, samples, **options)
        potential, _ = lower_potential_array(
            field,
            geometries,
            samples,
            **options,
            inner_trace=True,
            transmission_lifting=True,
            grazing_lifting=True,
        )
        arrays[f"current_{order}"] = current
        arrays[f"weighted_current_{order}"] = potential[:, 4:7]
    for order in [16, 24]:
        results.append(
            dict(
                order=order,
                **{
                    key: (
                        np.linalg.norm(arrays[f"{key}_{order}"] - arrays[f"{key}_32"], axis=(1, 2))
                        / np.linalg.norm(arrays[f"{key}_32"], axis=(1, 2))
                    ).tolist()
                    for key in ["current", "weighted_current"]
                },
            )
        )
np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
report = dict(
    indices=indices,
    comparisons_to_order_32=results,
    provenance=provenance,
    scope="Four source-quadrature probes, not a uniform integration error bound.",
)
args.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(results), flush=True)
