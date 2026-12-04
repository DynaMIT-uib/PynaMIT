"""Isolate smooth-field underintegration in the boundary loads.

This diagnostic replaces only the smooth--smooth work block and smooth
forcing by finer quadrature. Current--potential and current--current
work remain on the original rule. It is not an accepted discretization.
Evaluate each re-solved state at the same independent closed endpoints.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scipy.linalg import eigvalsh
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import regular_cap_coordinates
from scripts.tools.check_igrf_ribbon_history import steady_endpoint_checks
from scripts.tools.check_igrf_source_solve import chart_quadrature, current_coordinates


def main():
    """Re-solve isolated work changes on unchanged current maps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--inner-maps", type=Path)
    parser.add_argument("--upper-maps", type=Path)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--longitude-degree", type=int, default=8)
    parser.add_argument("--coordinate", choices=("angle", "dipole_mu"), default="angle")
    parser.add_argument("--smooth-orders", type=int, nargs="*", default=[12, 16, 24])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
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
    field = igrf_snapshot()
    maps, probes = dict(np.load(args.maps)), dict(np.load(args.probes))
    maximum_longitude = int(maps["options"][-1])
    for domain, path in (("inner", args.inner_maps), ("upper", args.upper_maps)):
        if path is not None:
            with np.load(path) as data:
                maps.update({k: data[k] for k in data.files if k.startswith(domain + "_")})
    m = args.longitude_degree
    raw, potential = helpers["source_indices"](
        3, 3, longitude_degree=m, maximum_longitude=maximum_longitude
    )
    for domain in ("inner", "upper"):
        key = domain + ("_sheet_current" if domain == "inner" else "_magnetic")
        maps[key] = maps[key][..., raw]
        key = domain + "_footprint_potential"
        maps[key] = maps[key][..., potential]
    raw, potential = helpers["source_indices"](
        3, 3, longitude_degree=m, maximum_longitude=int(probes.get("maximum_longitude", 8))
    )
    probes["sheet_current"] = probes["sheet_current"][..., raw]
    probes["footprint_potential"] = probes["footprint_potential"][..., potential]
    Q, _ = current_coordinates(geometry, radial_degree=3, longitude_degree=m)
    cap_count = 10 * (2 * m + 1)
    results = []
    with backend_context("numpy"):
        upper = SHBasis(12, 12, legendre_method="scipy")
        for degree in (8, 12):
            basis = SHBasis(degree, degree, legendre_method="scipy")
            smooth = basis.coefficient_count + upper.coefficient_count
            potential_count = smooth + cap_count
            size = potential_count + Q.shape[1]
            T = np.zeros((size, smooth + Q.shape[1]))
            T[:smooth, :smooth] = np.eye(smooth)
            T[smooth:potential_count, smooth:] = Q[-cap_count:]
            T[potential_count:, smooth:] = np.eye(Q.shape[1])
            T = regular_cap_coordinates(T, potential_count, radial_degree=3, longitude_degree=m)
            D, f = np.zeros((size, size)), np.zeros(size)
            coarse_blocks = {}
            for domain in ("inner", "upper"):
                table = {
                    k.removeprefix(domain + "_"): v
                    for k, v in maps.items()
                    if k.startswith(domain + "_")
                }
                g, E, d = helpers["load_arrays"](
                    field, table, Q, basis, upper, lower=domain == "inner"
                )
                block = np.einsum("pci,pcj,p->ij", g, E, table["weights"], optimize=True)
                force = np.einsum("pci,pc,p->i", g, d, table["weights"], optimize=True)
                D += block
                f += force
                coarse_blocks[domain] = block[:smooth, :smooth], force[:smooth]
            _, probe_E, probe_drive = helpers["load_arrays"](
                field, probes, Q, basis, upper, lower=True
            )
            for q, nv in [(None, None)] + [(q, 4 * q) for q in args.smooth_orders]:
                refined_D, refined_f = D.copy(), f.copy()
                differences = {}
                for domain in ("inner", "upper"):
                    if q is None:
                        continue
                    table = chart_quadrature(
                        geometry, domain, order=q, longitudes=nv, coordinate=args.coordinate
                    )
                    table["footprint_potential"] = np.empty((len(table["points"]), 7, 0))
                    table["sheet_current" if domain == "inner" else "magnetic"] = np.empty(
                        (len(table["points"]), 3, 0)
                    )
                    g, E, d = helpers["load_arrays"](
                        field, table, np.empty((0, 0)), basis, upper, lower=domain == "inner"
                    )
                    block = np.einsum("pci,pcj,p->ij", g, E, table["weights"], optimize=True)
                    force = np.einsum("pci,pc,p->i", g, d, table["weights"], optimize=True)
                    old, old_force = coarse_blocks[domain]
                    refined_D[:smooth, :smooth] += block - old
                    refined_f[:smooth] += force - old_force
                    # Regular solid harmonics have zero lower load.
                    # Compare a positive block, not this nullspace.
                    section = (
                        slice(0, basis.coefficient_count)
                        if domain == "inner"
                        else slice(basis.coefficient_count, smooth)
                    )
                    a, b = old[section, section], block[section, section]
                    ev = eigvalsh((a + a.T) / 2, (b + b.T) / 2)
                    differences[domain] = dict(work_ratio_range=[float(ev[0]), float(ev[-1])])
                state = T @ np.linalg.solve(T.T @ refined_D @ T, -T.T @ refined_f)
                checks = steady_endpoint_checks(
                    geometry, field, probes, {}, probe_E @ state + probe_drive, None
                )
                result = dict(
                    normal_degree=degree,
                    order=q,
                    longitudes=nv,
                    coordinate="unchanged source maps" if q is None else args.coordinate,
                    checks=checks,
                    smooth_work=differences,
                )
                results.append(result)
                print(json.dumps(result), flush=True)
    paths = [
        Path(__file__),
        driver,
        args.geometry,
        args.maps,
        args.probes,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    paths += [p for p in (args.inner_maps, args.upper_maps) if p is not None]
    args.output.write_text(
        json.dumps(
            dict(
                results=results,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                diagnostic_only=True,
                full_model_accepted=False,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
