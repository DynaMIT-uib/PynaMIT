"""Finite-area Ampere checks on the saved evolving trajectory.

Prepare reusable current-contour integrals, including the volume FAC
and both zero-thickness separating sheets. All potential fields have
zero circulation analytically. No current is inferred from B here:
the enclosed current is integrated independently from the tube flux.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import interface_current_checks


def main():
    """Prepare contour maps, then evaluate the supplied histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--history", type=Path, nargs="+", default=[])
    parser.add_argument("--longitude-degree", type=int, default=12)
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed current experiment.")
    paths = [
        Path(__file__),
        args.geometry,
        *args.history,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.maps:
        paths.append(args.maps)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    signature = [args.longitude_degree, args.source_order, args.segments]
    if args.maps:
        maps = json.loads(args.maps.read_text())
        np.testing.assert_array_equal(maps["signature"], signature)
        if maps["provenance"][str(args.geometry)] != provenance[str(args.geometry)]:
            parser.error("The contour maps belong to a different geometry.")
        checks = maps["contours"]
    else:
        geometry = {}
        with np.load(args.geometry) as data:
            for region in ("closed", "cap"):
                g = dict(
                    region=region,
                    **{
                        k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")
                    },
                )
                g["boundaries"] = {
                    r: dict(
                        radius=r,
                        region=region,
                        orders=g["orders"],
                        coefficients=data[f"{region}_{name}"],
                    )
                    for r, name in [(INNER, "inner")]
                    + ([(OUTER, "upper")] if region == "cap" else [])
                }
                geometry[region] = g
        size = 14 * (2 * args.longitude_degree + 1)
        checks = interface_current_checks(
            igrf_snapshot(),
            geometry,
            dict(coordinates=np.eye(size), state=np.empty((0, size)), rate=np.empty((0, size))),
            radial_degree=3,
            longitude_degree=args.longitude_degree,
            order=args.source_order,
            segments=args.segments,
        )
    helpers = runpy.run_path("docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py")
    results = []
    for path in args.history:
        history = dict(np.load(path))
        m, p = int(history["longitude_degree"]), int(history["radial_degree"])
        if p != 3 or m > args.longitude_degree:
            parser.error("The current maps do not cover the saved history.")
        raw, _ = helpers["source_indices"](
            p, p, longitude_degree=m, maximum_longitude=args.longitude_degree
        )
        Q = history["coordinates"]
        for check in checks:
            observed = np.asarray(check["circulation_operator"])[raw] @ Q
            expected = np.asarray(check["enclosed_current_operator"])[raw] @ Q
            row = {k: check[k] for k in ("leg", "radius", "apex_half_width", "longitude_interval")}
            row["history"] = str(path)
            for quantity in ("state", "rate"):
                amplitudes = history[quantity][:, -Q.shape[1] :]
                reference, actual = amplitudes @ expected, amplitudes @ observed
                row[quantity] = dict(
                    enclosed_current=reference.tolist(),
                    circulation=actual.tolist(),
                    relative_time_norm=float(
                        np.linalg.norm(actual - reference) / np.linalg.norm(reference)
                    ),
                )
            results.append(row)
            print(
                path.name,
                row["leg"],
                row["apex_half_width"],
                row["state"]["relative_time_norm"],
                row["rate"]["relative_time_norm"],
                flush=True,
            )
    report = dict(
        signature=signature,
        contours=checks,
        histories=results,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
