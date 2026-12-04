"""Refine transverse and along-curve quadrature independently.

Run with PYTHONPATH=.:src:../kompe/src and an unused --output path.
The adaptive comparison uses the same geometry and observation point,
but directly integrates the continuous volume rather than chords.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import (
    adaptive_tube_current_field,
    curve_current_field,
    tube_current_field,
    tube_curve,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("Refusing to overwrite a previous experiment.")
geometry_file = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
source_files = [Path(__file__), geometry_file, *Path("scripts/tools").glob("check_igrf_*.py")]
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
geometries = {}
with np.load(geometry_file) as saved:
    for region in ("closed", "cap"):
        g = {key: saved[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")}
        g.update(
            region=region,
            boundaries={
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=saved[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            },
        )
        geometries[region] = g
labels = np.array([0.03, 2.13, 0])
with backend_context("numpy"):
    g = geometries["cap"]
    point = tube_curve(g, labels[None])[0][0, 0]
    source = dict(radial_degree=1, longitude_degree=1, cap_profile="grazing")
    cases = []
    for order, segments in [(12, 128), (24, 128), (36, 32), (36, 64), (36, 128), (36, 256)]:
        start = perf_counter()
        value = curve_current_field(g, point, labels, order=order, segments=segments, **source)
        case = dict(
            order=order, segments=segments, field=value.tolist(), seconds=perf_counter() - start
        )
        cases.append(case)
        print("curves", order, segments, case["seconds"], flush=True)
    start = perf_counter()
    adaptive, info = adaptive_tube_current_field(
        g, point, labels, **source, rtol=1e-3, atol=1e-5, endpoint_order=64
    )
    info.update(
        field=adaptive.tolist(),
        seconds=perf_counter() - start,
        rtol=1e-3,
        atol=1e-5,
        endpoint_order=64,
    )
    print("adaptive", info["seconds"], flush=True)
    for case in cases:
        error = np.linalg.norm(np.array(case["field"]) - adaptive, axis=0) / np.linalg.norm(
            adaptive, axis=0
        )
        case["relative_per_column"] = error.tolist()
        print(case["order"], case["segments"], error.max(), flush=True)
    constant = []
    exact = igrf_snapshot()(point)[1][..., 0]
    for order in (12, 24, 36):
        start = perf_counter()
        value = sum(
            curve_current_field(
                geom,
                point,
                labels if region == "cap" else np.array([np.pi / 2, labels[1], 0]),
                order=order,
                segments=128,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="bounded",
            ).sum(axis=-1)
            for region, geom in geometries.items()
        )
        constant.append(
            dict(
                order=order,
                field=value.tolist(),
                relative_error=float(np.linalg.norm(value - exact) / np.linalg.norm(exact)),
                seconds=perf_counter() - start,
            )
        )
    start = perf_counter()
    duffy = tube_current_field(g, point, labels, order=48, **source)
    duffy_result = dict(
        order=48,
        field=duffy.tolist(),
        seconds=perf_counter() - start,
        relative_per_column=(
            np.linalg.norm(duffy - adaptive, axis=0) / np.linalg.norm(adaptive, axis=0)
        ).tolist(),
    )
report = dict(
    full_model_accepted=False,
    scope="Static singular IGRF current reconstruction at an upper near-tangency probe.",
    labels=labels.tolist(),
    point=point.tolist(),
    source=source,
    curves=cases,
    adaptive=info,
    duffy=duffy_result,
    constant_alpha=constant,
    constant_alpha_reference=exact.tolist(),
    source_sha256=hashes,
)
args.output.write_text(json.dumps(report, indent=2) + "\n")
