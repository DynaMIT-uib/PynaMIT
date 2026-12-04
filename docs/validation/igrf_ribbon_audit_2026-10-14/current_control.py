"""Refine FAC trial functions in the coupled steady boundary problem.

This solves D x = -f with both physical loads and both transmission
liftings. No ribbon data enter the solve. A steady state needs no
magnetic energy quadrature: failure here cannot be repaired by changing
H or a time step. Dynamic acceptance still requires full energy and
Faraday tests on the resulting evolving trajectories.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_boundary_work import lower_loads
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_curve_quadrature import curve_current_array
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import regular_cap_coordinates
from scripts.tools.check_igrf_ribbon_history import steady_endpoint_checks
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    current_coordinates,
    lower_potential_array,
    potential_field_array,
    regular_upper_potential,
)
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_jacobian,
    tube_sheet_geometry,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def source_indices(degree, maximum, *, longitude_degree=None, maximum_longitude=None):
    """Select nested radial-major Fourier columns, including sheets."""
    if longitude_degree is None:
        longitude_degree = degree
    if maximum_longitude is None:
        maximum_longitude = maximum
    width, maximum_width = 2 * longitude_degree + 1, 2 * maximum_longitude + 1
    volume_size = (maximum + 1) * maximum_width
    volume = np.concatenate([p * maximum_width + np.arange(width) for p in range(degree + 1)])
    raw = np.concatenate(
        [k * volume_size + volume for k in range(3)]
        + [3 * volume_size + np.arange(width), 3 * volume_size + maximum_width + np.arange(width)]
    )
    potential = raw[len(volume) :] - volume_size
    return raw, potential


def boundary_arrays(
    field, geometry, samples, *, lower, maximum, source_order, segments, maximum_longitude=None
):
    """Unprojected sources, lower loads and both cusp fields."""
    if maximum_longitude is None:
        maximum_longitude = maximum
    source = dict(order=source_order, radial_degree=maximum, longitude_degree=maximum_longitude)
    table = dict(samples)
    table["footprint_potential"], _ = lower_potential_array(
        field,
        geometry,
        samples,
        **source,
        inner_trace=lower,
        transmission_lifting=True,
        grazing_lifting=True,
        progress=True,
    )
    if lower:
        table["sheet_current"] = lower_sheet_current_array(geometry, samples, **source)
    else:
        sheet = tube_sheet_geometry(geometry["cap"])
        volume = curve_current_array(geometry, samples, segments=segments, **source)
        width = 2 * maximum_longitude + 1
        magnetic = np.empty((len(samples["points"]), 3, 2 * width))
        longitudes, membership = np.unique(samples["labels"][:, 1], return_inverse=True)
        for index, longitude in enumerate(longitudes):
            rows = np.flatnonzero(membership == index)
            value, _ = continuous_sheet_field(
                sheet,
                samples["points"][rows],
                longitude_degree=maximum_longitude,
                rtol=2e-8,
                atol=2e-10,
                probe_longitudes=[longitude],
            )
            lift, _ = grazing_potential_array(
                sheet,
                samples["points"][rows],
                longitude_degree=maximum_longitude,
                probe_longitudes=[longitude],
            )
            value[..., :width] += lift[:, :3]
            value[..., width:] -= lift[:, :3]
            magnetic[rows] = value
            print(f"Upper sheet longitude {index + 1}/{len(longitudes)}", flush=True)
        table["magnetic"] = np.concatenate((volume, magnetic), axis=-1)
    return table


def load_arrays(field, table, Q, basis, upper_basis, *, lower):
    """Place regular upper harmonics between smooth and cusp columns."""
    x = table["points"]
    extra = regular_upper_potential(x, upper_basis, above_degree=basis.max_degree)[0]
    count = 2 * basis.coefficient_count
    if lower:
        K = lower_loads(table, basis, Q)
        K = np.concatenate((K[..., :count], np.zeros_like(extra), K[..., count:]), axis=-1)
        return boundary_electric(field, x, K, sheet_current=K)
    B = np.concatenate(
        (
            potential_field_array(x, basis),
            extra,
            table["footprint_potential"][:, :3],
            table["magnetic"] @ Q,
        ),
        axis=-1,
    )
    return boundary_electric(field, x, B)


def main():
    """Compare FAC spaces with fixed quadrature and probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=3)
    parser.add_argument("--maximum-longitude", type=int)
    parser.add_argument("--longitude-orders", type=int, nargs="+")
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--longitudes", type=int, default=24)
    parser.add_argument("--work-coordinate", choices=("angle", "dipole_mu"), default="angle")
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--normal-degree", type=int, default=8)
    parser.add_argument("--upper-degree", type=int, default=12)
    parser.add_argument("--maps", type=Path)
    parser.add_argument(
        "--closed-loads",
        type=Path,
        help="Replace only closed lower work by separately integrated loads",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed control.")
    started = perf_counter()
    paths = [Path(__file__), args.geometry, *Path("scripts/tools").glob("check_igrf_*.py")]
    if args.maps:
        paths.append(args.maps)
    if args.closed_loads:
        if args.maximum != 3 or args.maximum_longitude != 8:
            parser.error("The independent closed-load control uses radial/longitude orders 3/8.")
        paths.append(args.closed_loads)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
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
    maps = dict(np.load(args.maps)) if args.maps else {}
    signature = np.array(
        [args.maximum, args.order, args.longitudes, args.source_order, args.segments]
    )
    if args.maximum_longitude is not None:
        signature = np.r_[signature, args.maximum_longitude]
    if args.maps:
        np.testing.assert_array_equal(maps["options"], signature)
        if str(maps.get("work_coordinate", "angle")) != args.work_coordinate:
            raise ValueError("Saved loads use a different quadrature coordinate.")
    maps["options"] = signature
    if args.work_coordinate != "angle":
        maps["work_coordinate"] = np.array(args.work_coordinate)
    closed_loads = dict(np.load(args.closed_loads)) if args.closed_loads else None
    if closed_loads is not None:
        np.testing.assert_array_equal(closed_loads["region"], 0)
    probes = [
        ("cap_start", "cap", 0, [0.4, 0.7, 0.0], False),
        ("cap_end", "cap", 0, [0.4, 0.7, 1.0], True),
        ("closed_start", "closed", 0, [0.8, 1.3, 1.0], True),
        ("closed_end", "closed", 1, [0.8, 1.3, 1.0], True),
    ]
    tables = {}
    for domain in ("inner", "upper"):
        samples = chart_quadrature(
            geometry,
            domain,
            order=args.order,
            longitudes=args.longitudes,
            coordinate=args.work_coordinate,
        )
        tables[domain] = (samples, domain == "inner")
    for key, region, leg, labels, lower in probes:
        labels = np.array([labels])
        x, jac = tube_jacobian(geometry[region], labels)
        tables[key] = (
            dict(
                points=x[:, leg],
                labels=labels,
                region=np.full(1, region == "cap", int),
                leg=np.full(1, leg),
                jacobian=jac[:, :, leg],
            ),
            lower,
        )
    for key, (samples, lower) in tables.items():
        if key + "_points" in maps:
            np.testing.assert_array_equal(maps[key + "_points"], samples["points"])
            continue
        table = boundary_arrays(
            field,
            geometry,
            samples,
            lower=lower,
            maximum=args.maximum,
            maximum_longitude=args.maximum_longitude,
            source_order=args.source_order,
            segments=args.segments,
        )
        maps.update({key + "_" + k: v for k, v in table.items()})
        np.savez_compressed(args.output.with_suffix(".maps.npz"), **maps)
        print(key, f"{perf_counter() - started:.1f}s", flush=True)

    results, states = [], {}
    with backend_context("numpy"):
        basis = SHBasis(args.normal_degree, args.normal_degree, legendre_method="scipy")
        upper_basis = SHBasis(args.upper_degree, args.upper_degree, legendre_method="scipy")
        smooth = basis.coefficient_count + upper_basis.coefficient_count
        orders = (
            [(args.maximum, m) for m in args.longitude_orders]
            if args.longitude_orders
            else [(p, p) for p in range(1, args.maximum + 1)]
        )
        for degree, longitude_degree in orders:
            raw, potential = source_indices(
                degree,
                args.maximum,
                longitude_degree=longitude_degree,
                maximum_longitude=args.maximum_longitude,
            )
            Q, _ = current_coordinates(
                geometry, radial_degree=degree, longitude_degree=longitude_degree
            )
            count = smooth + len(potential)
            size = count + Q.shape[1]
            T = np.zeros((size, smooth + Q.shape[1]))
            T[:smooth, :smooth] = np.eye(smooth)
            T[smooth:count, smooth:] = Q[-len(potential) :]
            T[count:, smooth:] = np.eye(Q.shape[1])
            T = regular_cap_coordinates(
                T, count, radial_degree=degree, longitude_degree=longitude_degree
            )
            D, f = np.zeros((size, size)), np.zeros(size)
            evaluated, boundary_fields = {}, {}
            for key, (_samples, lower) in tables.items():
                table = {
                    k.removeprefix(key + "_"): v
                    for k, v in maps.items()
                    if k.startswith(key + "_")
                }
                if key == "inner" and closed_loads is not None:
                    cap = table["region"] == 1
                    table = {
                        k: np.concatenate((closed_loads[k], v[cap])) for k, v in table.items()
                    }
                table["footprint_potential"] = table["footprint_potential"][..., potential]
                which = "sheet_current" if lower else "magnetic"
                table[which] = table[which][..., raw]
                g, E, drive = load_arrays(field, table, Q, basis, upper_basis, lower=lower)
                if key in ("inner", "upper"):
                    w = table["weights"]
                    D += np.einsum("pci,pcj,p->ij", g, E, w, optimize=True)
                    f += np.einsum("pci,pc,p->i", g, drive, w, optimize=True)
                    boundary_fields[key] = (E, drive, table)
                else:
                    evaluated[key] = (E[0], drive[0], table)
            reduced = np.linalg.solve(T.T @ D @ T, -T.T @ f)
            state = T @ reduced
            key = f"degree{degree}" + (f"_m{longitude_degree}" if args.longitude_orders else "")
            states[key + "_state"] = state
            states[key + "_coordinates"] = Q
            states[key + "_embedding"] = T
            checks = []
            for region in ("cap", "closed"):
                endpoints = []
                for end in ("start", "end"):
                    E, drive, table = evaluated[region + "_" + end]
                    endpoints.append((E @ state + drive, table["jacobian"][0], table["points"]))
                (E0, j0, _), (E1, j1, x1) = endpoints
                B0 = field(x1)[0][0]
                delta = np.linalg.solve(
                    np.vstack((j1[:2], B0 / np.linalg.norm(B0))),
                    np.r_[j1[:2] @ E1 - j0[:2] @ E0, 0],
                )
                checks.append(
                    dict(
                        region=region,
                        end_electric=E1.tolist(),
                        mapped_electric=(E1 - delta).tolist(),
                        vector_defect=delta.tolist(),
                        relative_defect=float(
                            np.linalg.norm(delta)
                            / max(np.linalg.norm(E1), np.linalg.norm(E1 - delta))
                        ),
                    )
                )
            residual = T.T @ (D @ state + f)
            Ei, di, inner = boundary_fields["inner"]
            Em, dm, outer = boundary_fields["upper"]
            result = dict(
                degree=degree,
                size=T.shape[1],
                current_size=Q.shape[1],
                checks=checks,
                steady_work_grid_checks=steady_endpoint_checks(
                    geometry, field, inner, outer, Ei @ state + di, Em @ state + dm
                ),
                algebraic_relative_residual=float(
                    np.linalg.norm(residual) / np.linalg.norm(T.T @ f)
                ),
            )
            if args.longitude_orders:
                result["longitude_degree"] = longitude_degree
            results.append(result)
            print(json.dumps(result), flush=True)
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    np.savez_compressed(args.output.with_suffix(".states.npz"), **states)
    args.output.write_text(
        json.dumps(
            dict(
                options=options,
                provenance=provenance,
                results=results,
                steady_only=True,
                full_model_accepted=False,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
