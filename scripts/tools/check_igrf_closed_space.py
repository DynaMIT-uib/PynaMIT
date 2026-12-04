"""Resolve closed-line longitude content without refining every space.

Append bounded closed FAC harmonics to an existing degree-three coupled
steady solve. Closed tubes carry exactly the same current on both legs,
so these additions have zero net endpoint current. Keep cap and sheet
spaces, physical loads and work quadrature fixed. Separate controls can
enrich the closed radial and lower-potential spaces as well.
Nothing is fitted to the electric mapping residual. This experiment
tests a necessary steady condition, not dynamic/energy acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_boundary_field import endpoint_sheet_current
from scripts.tools.check_igrf_boundary_work import lower_loads
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import steady_endpoint_checks
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import curve_current_field, tube_jacobian


def added_closed_indices(radial_degree, longitude_degree, maximum, *, above_order, above_degree=3):
    """Select tensor-product columns absent from the base space."""
    return np.concatenate(
        [
            p * (2 * maximum + 1)
            + np.arange(2 * above_order + 1 if p <= above_degree else 0, 2 * longitude_degree + 1)
            for p in range(radial_degree + 1)
        ]
    )


def closed_boundary_array(geometry, samples, *, lower, order, segments, maximum, radial_degree):
    """Direct lower current or complete upper field of closed FAC."""
    values = []
    started = perf_counter()
    for i, (point, labels, region) in enumerate(
        zip(samples["points"], samples["labels"], samples["region"], strict=True)
    ):
        split = labels.copy()
        if region == 1:
            split[0] = np.pi / 2
            split[2] = 1 if lower else 0
        options = dict(
            order=order,
            radial_degree=radial_degree,
            longitude_degree=maximum,
            cap_profile="grazing",
        )
        if lower:
            value = endpoint_sheet_current(
                geometry["boundaries"][INNER], point, angle=split[0], longitude=split[1], **options
            ).sum(axis=1)
        else:
            value = curve_current_field(geometry, point, split, segments=segments, **options)
        values.append(value)
        if (i + 1) % 32 == 0:
            print(
                f"closed {'K' if lower else 'B'} {i + 1}/{len(samples['points'])}: "
                f"{perf_counter() - started:.1f}s",
                flush=True,
            )
    return np.stack(values)


def closed_mapping_spectrum(geometry, table, electric):
    """Covector error by apex-longitude order, without fitting."""
    take = [(table["region"] == 0) & (table["leg"] == leg) for leg in (0, 1)]
    labels = table["labels"][take[0]]
    np.testing.assert_array_equal(labels, table["labels"][take[1]])
    _, jac = tube_jacobian(geometry, labels)
    e = [np.einsum("pic,pc->pi", jac[:, :2, leg], electric[take[leg]]) for leg in (0, 1)]
    na, nv = len(np.unique(labels[:, 0])), len(np.unique(labels[:, 1]))
    coefficients = np.fft.rfft((e[1] - e[0]).reshape(na, nv, 2), axis=1) / nv
    return np.linalg.norm(coefficients, axis=(0, 2)).tolist()


def main():
    """Re-solve nested spaces with fixed physical laws and probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--base-maps", type=Path, required=True)
    parser.add_argument("--base-states", type=Path, required=True)
    parser.add_argument("--base-longitude", type=int, default=3)
    parser.add_argument("--maximum", type=int, default=8)
    parser.add_argument("--orders", nargs="+", type=int, default=[3, 4, 6, 8])
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--normal-degree", type=int, default=8)
    parser.add_argument("--radial-degree", type=int, default=3)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".states.npz").exists():
        parser.error("Refusing to overwrite a completed solve.")
    if any(m < args.base_longitude or m > args.maximum for m in args.orders):
        parser.error("Orders must lie between the base longitude order and the map maximum.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    paths = [
        args.geometry,
        args.base_maps,
        args.base_states,
        Path(__file__),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.maps:
        paths.append(args.maps)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    base = dict(np.load(args.base_maps))
    signature = [3, 8, 24, 16, 128]
    if args.base_longitude != 3:
        signature.append(args.base_longitude)
    np.testing.assert_array_equal(base["options"], signature)
    saved = dict(np.load(args.base_states))
    key = "degree3" + (f"_m{args.base_longitude}" if args.base_longitude != 3 else "")
    Q, T = saved[key + "_coordinates"], saved[key + "_embedding"]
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
    keys = ("inner", "upper", "cap_start", "cap_end", "closed_start", "closed_end")
    tables = {
        key: {k.removeprefix(key + "_"): v for k, v in base.items() if k.startswith(key + "_")}
        for key in keys
    }
    maps = dict(np.load(args.maps)) if args.maps else {}
    signature = np.array([args.maximum, args.source_order, args.segments])
    if args.maps:
        np.testing.assert_array_equal(maps["options"], signature)
        np.testing.assert_array_equal(maps.get("radial_degree", 3), args.radial_degree)
    maps["options"] = signature
    maps["radial_degree"] = args.radial_degree
    for key, table in tables.items():
        lower = key not in ("upper", "cap_start")
        if args.maps:
            np.testing.assert_allclose(
                maps[key + "_points"],
                table["points"],
                rtol=0,
                atol=32 * np.finfo(float).eps * OUTER,
            )
        else:
            print(key, flush=True)
            maps[key] = closed_boundary_array(
                geometry["closed"],
                table,
                lower=lower,
                order=args.source_order,
                segments=args.segments,
                maximum=args.maximum,
                radial_degree=args.radial_degree,
            )
            maps[key + "_points"] = table["points"]
            np.savez_compressed(args.output.with_suffix(".maps.npz"), **maps)

    results, states = [], dict(base_embedding=T, coordinates=Q)
    field = igrf_snapshot()
    with backend_context("numpy"):
        basis, upper_basis = (SHBasis(d, d, legendre_method="scipy") for d in (8, 12))
        lower_basis = SHBasis(args.normal_degree, args.normal_degree, legendre_method="scipy")
        added_normal = np.flatnonzero(np.asarray(lower_basis.n) > 8)
        count = 2 * basis.coefficient_count
        loads = {}
        for key, table in tables.items():
            x = table["points"]
            extra = regular_upper_potential(x, upper_basis, above_degree=8)[0]
            lower = key not in ("upper", "cap_start")
            normal_B = potential_field_array(x, lower_basis)[..., added_normal]
            if lower:
                K = lower_loads(table, basis, Q)
                K = (
                    np.concatenate((K[..., :count], np.zeros_like(extra), K[..., count:]), axis=-1)
                    @ T
                )
                g, E, drive = boundary_electric(field, x, K, sheet_current=K)
                ge, Ee, _ = boundary_electric(field, x, maps[key], sheet_current=maps[key])
                _, n, Y, gradient = spherical_arrays(x, lower_basis)
                below = n[..., None] * Y[:, None] + gradient / np.asarray(lower_basis.n)
                Kn = np.cross(
                    n, (normal_B - below[..., added_normal]).transpose(2, 0, 1)
                ).transpose(1, 2, 0)
                gn, En, _ = boundary_electric(field, x, Kn, sheet_current=Kn)
            else:
                B = (
                    np.concatenate(
                        (
                            potential_field_array(x, basis),
                            extra,
                            table["footprint_potential"][:, :3],
                            table["magnetic"] @ Q,
                        ),
                        axis=-1,
                    )
                    @ T
                )
                g, E, drive = boundary_electric(field, x, B)
                ge, Ee, _ = boundary_electric(field, x, maps[key])
                gn, En, _ = boundary_electric(field, x, normal_B)
            g = np.concatenate((g, gn), axis=-1)
            E = np.concatenate((E, En), axis=-1)
            loads[key] = (g, E, drive, ge, Ee)
        for degree in args.orders:
            selected = added_closed_indices(
                args.radial_degree, degree, args.maximum, above_order=args.base_longitude
            )
            size = T.shape[1] + len(added_normal) + len(selected)
            D, f, electric = np.zeros((size, size)), np.zeros(size), {}
            for key, (g, E, drive, ge, Ee) in loads.items():
                g = np.concatenate((g, ge[..., selected]), axis=-1)
                E = np.concatenate((E, Ee[..., selected]), axis=-1)
                if key in ("inner", "upper"):
                    w = tables[key]["weights"]
                    D += np.einsum("pci,pcj,p->ij", g, E, w, optimize=True)
                    f += np.einsum("pci,pc,p->i", g, drive, w, optimize=True)
                electric[key] = E, drive
            state = np.linalg.solve(D, -f)
            states[f"m{degree}_state"] = state
            states[f"m{degree}_indices"] = selected
            evaluated = {key: E @ state + drive for key, (E, drive) in electric.items()}
            probes = []
            for region in ("cap", "closed"):
                start, end = region + "_start", region + "_end"
                J0, J1 = (tables[k]["jacobian"][0] for k in (start, end))
                E0, E1 = evaluated[start][0], evaluated[end][0]
                B0 = field(tables[end]["points"])[0][0]
                delta = np.linalg.solve(
                    np.vstack((J1[:2], B0 / np.linalg.norm(B0))),
                    np.r_[J1[:2] @ E1 - J0[:2] @ E0, 0],
                )
                probes.append(
                    dict(
                        region=region,
                        relative_defect=float(
                            np.linalg.norm(delta)
                            / max(np.linalg.norm(E1), np.linalg.norm(E1 - delta))
                        ),
                        vector_defect=delta.tolist(),
                    )
                )
            result = dict(
                longitude_degree=degree,
                size=size,
                algebraic_relative_residual=float(
                    np.linalg.norm(D @ state + f) / np.linalg.norm(f)
                ),
                checks=probes,
                work_grid_checks=steady_endpoint_checks(
                    geometry,
                    field,
                    tables["inner"],
                    tables["upper"],
                    evaluated["inner"],
                    evaluated["upper"],
                ),
                closed_covector_fourier_norms=closed_mapping_spectrum(
                    geometry["closed"], tables["inner"], evaluated["inner"]
                ),
            )
            results.append(result)
            print(json.dumps(result), flush=True)
    np.savez_compressed(args.output.with_suffix(".states.npz"), **states)
    args.output.write_text(
        json.dumps(
            dict(
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                results=results,
                provenance=provenance,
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
