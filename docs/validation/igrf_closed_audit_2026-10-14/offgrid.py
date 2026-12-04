"""Independent closed-region area checks on shifted, unused nodes.

Evaluate actual boundary laws, not an interpolation of solved loads.
The data used to re-solve are never changed by these probes. Use
--prepare-only before histories are available; the source maps are
geometry-dependent and reusable over the nested current spaces.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import steady_endpoint_checks
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Build independent maps, then check complete coupled states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--longitudes", type=int, default=20)
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--normal-degree", type=int, default=8)
    parser.add_argument("--upper-degree", type=int, default=12)
    parser.add_argument("--maximum-longitude", type=int, default=8)
    parser.add_argument("--longitude-orders", type=int, nargs="+", default=[3, 4, 6, 8])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed check.")
    if not args.prepare_only and args.states is None:
        parser.error("A check requires re-solved states.")
    if max(args.longitude_orders) > args.maximum_longitude:
        parser.error("The source maps must include every requested longitude order.")
    driver = Path("docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py")
    helpers = runpy.run_path(str(driver))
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
    z, w = roots_legendre(args.order)
    a, v = np.meshgrid(
        (z + 1) * np.pi / 4,
        0.137 + np.arange(args.longitudes) * 2 * np.pi / args.longitudes,
        indexing="ij",
    )
    labels = np.column_stack((a.ravel(), v.ravel(), np.ones(a.size)))
    x, dx = tube_jacobian(geometry["closed"], labels)
    measure = np.linalg.norm(np.cross(dx[:, 0], dx[:, 1]), axis=-1)
    weight = np.broadcast_to(w[:, None] * np.pi / 4 * 2 * np.pi / args.longitudes, a.shape).ravel()
    blocks = [
        dict(
            points=x[:, leg],
            labels=labels,
            weights=weight * measure[:, leg],
            region=np.zeros(a.size, int),
            leg=np.full(a.size, leg),
        )
        for leg in (0, 1)
    ]
    samples = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    signature = np.array([args.order, args.longitudes, args.source_order, 0.137])
    field = igrf_snapshot()
    if args.maps:
        table = dict(np.load(args.maps))
        np.testing.assert_array_equal(table["options"], signature)
        if int(table.get("maximum_longitude", 8)) != args.maximum_longitude:
            parser.error("The supplied source maps have a different longitude cutoff.")
        for k, v in samples.items():
            np.testing.assert_array_equal(table[k], v)
    else:
        table = helpers["boundary_arrays"](
            field,
            geometry,
            samples,
            lower=True,
            maximum=3,
            maximum_longitude=args.maximum_longitude,
            source_order=args.source_order,
            segments=128,
        )
        table["options"] = signature
        table["maximum_longitude"] = np.array(args.maximum_longitude)
        np.savez_compressed(args.output.with_suffix(".maps.npz"), **table)
        print("Independent lower maps complete", flush=True)
    if args.prepare_only:
        return
    saved = dict(np.load(args.states))
    results, fields = [], dict(samples)
    with backend_context("numpy"):
        basis, upper = (
            SHBasis(d, d, legendre_method="scipy") for d in (args.normal_degree, args.upper_degree)
        )
        for degree in args.longitude_orders:
            raw, potential = helpers["source_indices"](
                3, 3, longitude_degree=degree, maximum_longitude=args.maximum_longitude
            )
            selected = dict(
                table,
                sheet_current=table["sheet_current"][..., raw],
                footprint_potential=table["footprint_potential"][..., potential],
            )
            Q = saved[f"degree3_m{degree}_coordinates"]
            state = saved[f"degree3_m{degree}_state"]
            _, E, drive = helpers["load_arrays"](field, selected, Q, basis, upper, lower=True)
            evaluated = E @ state + drive
            fields[f"electric_m{degree}"] = evaluated
            check = steady_endpoint_checks(geometry, field, selected, {}, evaluated, None)
            results.append(dict(longitude_degree=degree, checks=check))
    paths = [
        Path(__file__),
        driver,
        args.geometry,
        args.states,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.maps:
        paths.append(args.maps)
    report = dict(
        results=results,
        independent_observation_nodes=True,
        steady_only=True,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".fields.npz"), **fields)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
