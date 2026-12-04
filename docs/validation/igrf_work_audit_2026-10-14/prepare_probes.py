"""Prepare broader, independent lower-current spatial curl probes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import lower_potential_array
from scripts.tools.check_igrf_tube_field import lower_sheet_current_array, tube_jacobian

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists() or args.output.with_suffix(".npz").exists():
    parser.error("Refusing to overwrite a previous probe set.")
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
step = 0.001
offsets = np.array([k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
tests = [
    (region, leg, [angle, longitude, 1.0])
    for region, angles in [("closed", [0.45, 1.15]), ("cap", [0.22, 0.9])]
    for leg in [0, 1]
    for angle in angles
    for longitude in [0.67, 2.4]
]
# Two previous probes compare the new source order/derivative step.
tests += [("closed", 0, [0.81, 1.17, 1.0]), ("cap", 1, [0.41, 2.13, 1.0])]
tables, metadata = [], []
for i, (region, leg, location) in enumerate(tests):
    labels = np.vstack((location, location + offsets))
    x, _ = tube_jacobian(geometries[region], labels)
    tables.append(
        dict(points=x[:, leg], labels=labels, region=np.full(len(x), int(region == "cap")))
    )
    metadata.append(
        dict(domain="inner", region=region, leg=leg, labels=location, probe_key=f"probe_{i}")
    )
samples = {key: np.concatenate([t[key] for t in tables]) for key in tables[0]}
with backend_context("numpy"):
    options = dict(order=24, radial_degree=1, longitude_degree=1)
    current = lower_sheet_current_array(geometries, samples, **options)
    print("Broader probe CF currents complete", flush=True)
    potential, _ = lower_potential_array(
        field,
        geometries,
        samples,
        **options,
        inner_trace=True,
        transmission_lifting=True,
        grazing_lifting=True,
        progress=True,
    )
arrays = {}
for i, (table, item) in enumerate(zip(tables, metadata, strict=True)):
    key = item["probe_key"]
    rows = slice(9 * i, 9 * (i + 1))
    arrays[key + "_points"] = table["points"]
    arrays[key + "_sheet_current"] = current[rows]
    arrays[key + "_footprint"] = potential[rows]
np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
args.output.write_text(
    json.dumps(
        dict(
            checks=metadata,
            source_order=24,
            difference_step=step,
            provenance=provenance,
            scope="Sixteen balanced interior probes and two earlier probes; not singular-interface or uniform-norm validation.",
        ),
        indent=2,
    )
    + "\n"
)
