"""Independent surface Faraday on the same saved ODE histories.

Differentiate the actual boundary electric laws in the traced chart,
using two fourth-order spatial stencils. Compare with the full ODE
magnetic rate, including every current and potential contribution.
There are no time differences and no fitting of either side.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields, magnetic_source_arrays
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Prepare independent probes and check saved states and rates."""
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
        parser.error("Refusing to overwrite a completed boundary check.")
    geometry = {}
    with np.load(args.geometry) as data:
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
    paths = [
        Path(__file__),
        args.geometry,
        *args.history,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.maps:
        paths.append(args.maps)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    maps = dict(np.load(args.maps)) if args.maps else {}
    signature = np.array([args.longitude_degree, args.source_order, args.segments])
    if args.maps:
        np.testing.assert_array_equal(maps["options"], signature)
    maps["options"] = signature
    field = igrf_snapshot()
    tables = []
    for region, leg, center in [
        ("cap", 0, [0.4, 0.7, 0]),
        ("cap", 0, [0.4, 0.7, 1]),
        ("closed", 0, [0.8, 1.3, 1]),
        ("closed", 1, [0.8, 1.3, 1]),
    ]:
        for step in [4e-4, 2e-4]:
            lower = center[2] == 1
            key = f"{region}_{leg}_{int(lower)}_{step}"
            offsets = step * np.array([-2, -1, 1, 2])
            labels = np.array(center)[None] + np.vstack(
                (np.zeros(3), offsets[:, None] * [1, 0, 0], offsets[:, None] * [0, 1, 0])
            )
            points, jac = tube_jacobian(geometry[region], labels)
            if args.maps:
                table = {
                    k.removeprefix(key + "_"): v
                    for k, v in maps.items()
                    if k.startswith(key + "_")
                }
                np.testing.assert_array_equal(table["points"], points[:, leg])
            else:
                table = magnetic_source_arrays(
                    field,
                    geometry,
                    dict(
                        points=points[:, leg],
                        labels=labels,
                        region=np.full(len(labels), region == "cap", int),
                    ),
                    radial_degree=3,
                    longitude_degree=args.longitude_degree,
                    order=args.source_order,
                    segments=args.segments,
                    lower=lower,
                )
                maps.update({key + "_" + k: v for k, v in table.items()})
                np.savez_compressed(args.output.with_suffix(".maps.npz"), **maps)
                print("Prepared", key, flush=True)
            tables.append((region, leg, lower, step, jac[0, :, leg], table))
    results = []
    for path in args.history:
        history = dict(np.load(path))
        if (
            int(history["longitude_degree"]) != args.longitude_degree
            or int(history["radial_degree"]) != 3
        ):
            parser.error("The source maps must match the saved history.")
        basis = SHBasis(
            int(history["normal_degree"]), int(history["normal_degree"]), legendre_method="scipy"
        )
        for region, leg, lower, step, jac, table in tables:
            magnetic, current = history_fields(history, table, basis)
            _, electric_map, drive = boundary_electric(
                field, table["points"], magnetic, sheet_current=current
            )
            electric = electric_map @ history["state"].T + drive[..., None] * drive_amplitude(
                history["times"]
            )
            derivative = np.einsum(
                "s,asct->act", [1, -8, 8, -1], electric[1:].reshape(2, 4, 3, -1)
            ) / (12 * step)
            radius = np.linalg.norm(table["points"][0])
            normal = table["points"][0] / radius
            area = normal @ np.cross(jac[0], jac[1])
            curl = (jac[1] @ derivative[0] - jac[0] @ derivative[1]) / area
            rate = normal @ magnetic[0] @ history["rate"].T
            defect = rate + curl
            row = dict(
                history=str(path),
                region=region,
                leg=leg,
                boundary="inner" if lower else "upper",
                step=step,
                times=history["times"].tolist(),
                normal_magnetic_rate=rate.tolist(),
                electric_curl=curl.tolist(),
                defect=defect.tolist(),
                electric_over_radius=(np.linalg.norm(electric[0], axis=0) / radius).tolist(),
                relative_rate_time_norm=float(
                    np.linalg.norm(defect[1:]) / np.linalg.norm(rate[1:])
                ),
                relative_electric_scale=float(
                    np.linalg.norm(defect) / (np.linalg.norm(electric[0]) / radius)
                ),
            )
            results.append(row)
            print(
                path.name,
                region,
                leg,
                lower,
                step,
                row["relative_rate_time_norm"],
                row["relative_electric_scale"],
                flush=True,
            )
    args.output.write_text(
        json.dumps(
            dict(results=results, provenance=provenance, full_model_accepted=False), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
