"""Independent endpoint Faraday check on a continuous-source history.

The endpoint electric fields come from the ionospheric and upper laws;
the full magnetic rate comes from the saved ODE. Neither is fitted to
the ribbon identity. All coordinates are the existing actual IGRF chart.
Reuse CPU quadrature maps across potential-space refinements.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_curve_quadrature import curve_current_array
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    lower_potential_array,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_jacobian,
    tube_sheet_geometry,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def ribbon_flux(jacobian, magnetic, weights):
    """Integral B.(X_s cross X_i) ds, i=(angle, apex longitude).

    Inputs have axes (point,coordinate,Cartesian), (point,Cartesian,...)
    and (point,). Return the two covectors with any field/batch axes.
    The sign corresponds to e_end-e_start=-d(flux)/dt.
    """
    area = np.cross(jacobian[:, 2, None], jacobian[:, :2])
    return np.einsum("pic,pc...,p->i...", area, magnetic, weights)


def magnetic_source_arrays(
    field, geometries, samples, *, radial_degree, longitude_degree, order, segments, lower=False
):
    """Assemble unchanged FAC, sheet and transmission-potential maps.

    These geometry-dependent arrays are reusable for every state and
    rate. Upper lifting stays separate until history_fields applies
    its physically prescribed amplitude; no contribution is omitted.
    """
    source = dict(order=order, radial_degree=radial_degree, longitude_degree=longitude_degree)
    sheet = tube_sheet_geometry(geometries["cap"])
    volume = curve_current_array(geometries, samples, segments=segments, **source)
    longitudes = np.unique(samples["labels"][:, 1])
    separating, _ = continuous_sheet_field(
        sheet,
        samples["points"],
        longitude_degree=longitude_degree,
        rtol=2e-8,
        atol=2e-10,
        probe_longitudes=longitudes,
    )
    footprint, _ = lower_potential_array(
        field,
        geometries,
        samples,
        **source,
        inner_trace=lower,
        transmission_lifting=True,
        grazing_lifting=True,
    )
    lifting, _ = grazing_potential_array(
        sheet, samples["points"], longitude_degree=longitude_degree, probe_longitudes=longitudes
    )
    values = dict(
        samples,
        magnetic=np.concatenate((volume, separating), axis=-1),
        footprint=footprint,
        upper_potential=lifting,
    )
    if lower:
        values["sheet_current"] = lower_sheet_current_array(geometries, samples, **source)
    return values


def history_fields(history, maps, basis):
    """Complete magnetic map and unprojected lower current."""
    x = maps["points"]
    extra = (
        regular_upper_potential(
            x,
            SHBasis(
                int(history["upper_degree"]), int(history["upper_degree"]), legendre_method="scipy"
            ),
            above_degree=basis.max_degree,
        )[0]
        if "upper_degree" in history
        else np.empty((len(x), 3, 0))
    )
    magnetic = np.concatenate(
        (
            potential_field_array(x, basis),
            extra,
            maps["footprint"][:, :3],
            maps["magnetic"] @ history["coordinates"],
        ),
        axis=-1,
    )
    magnetic += maps["upper_potential"][:, :3] @ history["upper_grazing_lifting"]
    if "sheet_current" not in maps:
        return magnetic, None
    _, n, Y, gradient = spherical_arrays(x, basis)
    count = 2 * basis.coefficient_count
    lower = np.concatenate(
        (n[..., None] * Y[:, None] + gradient / np.asarray(basis.n), np.zeros_like(gradient)),
        axis=-1,
    )
    current = np.concatenate(
        (
            np.cross(n, (magnetic[..., :count] - lower).transpose(2, 0, 1)).transpose(1, 2, 0),
            np.zeros_like(extra),
            np.cross(n, maps["footprint"][:, 4:7].transpose(2, 0, 1)).transpose(1, 2, 0),
            maps["sheet_current"] @ history["coordinates"],
        ),
        axis=-1,
    )
    return magnetic, current


def steady_endpoint_checks(geometries, field, lower, upper, lower_electric, upper_electric):
    """Area norms of steady mapping on paired boundary quadrature nodes.

    These are work-grid diagnostics, not independent off-grid probes.
    Normalize by the larger norm of the prescribed and mapped field.
    Closed lines go from leg 0 to leg 1; caps start at the upper sphere.
    A lower table may contain only the requested regions. A closed-only
    table needs no upper data.
    """
    checks = []
    for region in ("closed", "cap"):
        for leg in (0, 1) if region == "cap" else (1,):
            end = (lower["region"] == (region == "cap")) & (lower["leg"] == leg)
            if not np.any(end):
                continue
            labels = lower["labels"][end]
            _, J1 = tube_jacobian(geometries[region], labels)
            J1, E1 = J1[:, :, leg], lower_electric[end]
            source = lower if region == "closed" else upper
            start = (
                (lower["region"] == 0) & (lower["leg"] == 0)
                if region == "closed"
                else upper["leg"] == leg
            )
            np.testing.assert_array_equal(labels[:, :2], source["labels"][start, :2])
            _, J0 = tube_jacobian(geometries[region], source["labels"][start])
            J0 = J0[:, :, 0 if region == "closed" else leg]
            E0 = (lower_electric if region == "closed" else upper_electric)[start]
            B0 = field(lower["points"][end])[0]
            matrix = np.concatenate(
                (J1[:, :2], (B0 / np.linalg.norm(B0, axis=-1)[:, None])[:, None]), axis=1
            )
            covector = np.einsum("pic,pc->pi", J1[:, :2], E1) - np.einsum(
                "pic,pc->pi", J0[:, :2], E0
            )
            delta = np.linalg.solve(
                matrix, np.column_stack((covector, np.zeros(len(covector))))[..., None]
            )[..., 0]
            values = np.stack((delta, E1, E1 - delta))
            squared = np.einsum("fpc,fpc,p->fp", values, values, lower["weights"][end])
            norms = np.sqrt(squared.sum(axis=1))
            angles, bins = np.unique(labels[:, 0], return_inverse=True)
            binned = np.sqrt(np.array([np.bincount(bins, weights=row) for row in squared]))
            checks.append(
                dict(
                    region=region,
                    leg=leg,
                    samples=len(labels),
                    relative_area_norm=float(norms[0] / max(norms[1:])),
                    angles=angles.tolist(),
                    angle_relative_norms=(binned[0] / np.maximum(binned[1], binned[2])).tolist(),
                    angle_defect_norms=binned[0].tolist(),
                )
            )
    return checks


def main():
    """Compare independent endpoints on the supplied histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", default=[])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--region", choices=("closed", "cap"), required=True)
    parser.add_argument("--leg", type=int, choices=(0, 1), default=0)
    parser.add_argument("--angle", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--segments", type=int, default=128)
    parser.add_argument("--normal-degree", type=int, default=8)
    parser.add_argument("--radial-degree", type=int, default=1)
    parser.add_argument("--longitude-degree", type=int, default=1)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.prepare_only and not args.history:
        parser.error("Supply histories, or explicitly prepare geometry-only maps.")
    if args.output.exists():
        parser.error("Refusing to overwrite a completed check.")
    started = perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        Path(__file__),
        args.geometry,
        *args.history,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.maps:
        paths.append(args.maps)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    geometries = {}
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
            geometries[region] = g
    field = igrf_snapshot()
    z, weights = roots_legendre(args.order)
    fractions, weights = (z + 1) / 2, weights / 2
    source = dict(
        order=args.source_order,
        radial_degree=args.radial_degree,
        longitude_degree=args.longitude_degree,
    )
    maps = dict(np.load(args.maps)) if args.maps else {}
    signature = np.array(
        [
            args.region == "cap",
            args.leg,
            args.angle,
            args.longitude,
            args.order,
            args.source_order,
            args.segments,
        ]
    )
    if args.maps:
        np.testing.assert_array_equal(maps["options"], signature)
        # The original checkpoint format represented only degree 1/1.
        np.testing.assert_array_equal(
            maps.get("source_degrees", [1, 1]), [args.radial_degree, args.longitude_degree]
        )
    maps["options"] = signature
    maps["source_degrees"] = np.array([args.radial_degree, args.longitude_degree])
    requests = (
        [
            ("volume0", 0, fractions, False),
            ("volume1", 1, fractions, False),
            ("start", 0, [1.0], True),
            ("end", 1, [1.0], True),
        ]
        if args.region == "closed"
        else [
            ("volume", args.leg, fractions, False),
            ("start", args.leg, [0.0], False),
            ("end", args.leg, [1.0], True),
        ]
    )
    for key, leg, s, lower in requests:
        labels = np.column_stack((np.full(len(s), args.angle), np.full(len(s), args.longitude), s))
        x, jac = tube_jacobian(geometries[args.region], labels)
        samples = dict(
            points=x[:, leg], labels=labels, region=np.full(len(s), args.region == "cap", int)
        )
        if args.maps:
            np.testing.assert_allclose(
                maps[key + "_points"],
                samples["points"],
                rtol=0,
                atol=32 * np.finfo(float).eps * OUTER,
            )
            continue
        values = magnetic_source_arrays(
            field, geometries, samples, segments=args.segments, lower=lower, **source
        )
        values["jacobian"] = jac[:, :, leg]
        maps.update({key + "_" + k: v for k, v in values.items()})
        np.savez_compressed(args.output.with_suffix(".maps.npz"), **maps)
        print(f"{key}: {len(s)} independent points, {perf_counter() - started:.1f}s", flush=True)

    report = dict(
        options=vars(args).copy(), histories=[], provenance=provenance, full_model_accepted=False
    )
    report["units"] = "B/B*, positions/L, E/(B*L) in 1/s; B*=30 microtesla, L=6371.2 km"
    report["comparison"] = (
        "End boundary law minus ideal ribbon transport of the start law and full ODE magnetic rate. "
        "Relative norm uses the larger end/mapped electric norm, at each time. "
        "No time differences, endpoint fitting or energy-equation residual."
    )
    alignment = {}
    for key, _leg, _s, _lower in requests:
        B0 = field(maps[key + "_points"])[0]
        tangent = maps[key + "_jacobian"][:, 2]
        alignment[key] = float(
            np.max(
                np.linalg.norm(np.cross(B0, tangent), axis=-1)
                / (np.linalg.norm(B0, axis=-1) * np.linalg.norm(tangent, axis=-1))
            )
        )
    report["chart_alignment_sine"] = alignment
    report["options"] = {
        k: str(v) if isinstance(v, Path) else v for k, v in report["options"].items()
    }
    report["options"]["history"] = [str(p) for p in args.history]
    with backend_context("numpy"):
        basis = SHBasis(args.normal_degree, args.normal_degree, legendre_method="scipy")
        for path in args.history:
            history = dict(np.load(path))
            for degree in ("normal_degree", "radial_degree", "longitude_degree"):
                if degree in history and int(history[degree]) != getattr(args, degree):
                    raise ValueError(f"The {degree} does not match the saved history.")
            flux = np.zeros((2, len(history["H"])))
            endpoint = []
            for key, _leg, _s, _lower in requests:
                values = {
                    k.removeprefix(key + "_"): v
                    for k, v in maps.items()
                    if k.startswith(key + "_")
                }
                magnetic, current = history_fields(history, values, basis)
                if key.startswith("volume"):
                    sign = -1 if key == "volume0" else 1
                    flux += sign * ribbon_flux(values["jacobian"], magnetic, weights)
                else:
                    _, E, drive = boundary_electric(
                        field, values["points"], magnetic, sheet_current=current
                    )
                    electric = E[0] @ history["state"].T + drive[0, :, None] * drive_amplitude(
                        history["times"]
                    )
                    endpoint.append(
                        (electric, values["jacobian"][0], field(values["points"])[0][0])
                    )
            e0, j0, B0 = endpoint[0]
            e1, j1, B1 = endpoint[1]
            rate = flux @ history["rate"].T
            covector_defect = j1[:2] @ e1 - j0[:2] @ e0 + rate
            # Unique ideal vector with this endpoint covector.
            vector_defect = np.linalg.solve(
                np.vstack((j1[:2], B1 / np.linalg.norm(B1))),
                np.vstack((covector_defect, np.zeros(len(history["times"])))),
            )
            mapped = e1 - vector_defect
            scale = np.maximum(np.linalg.norm(e1, axis=0), np.linalg.norm(mapped, axis=0))
            item = dict(
                history=str(path),
                times=history["times"].tolist(),
                start_electric=e0.tolist(),
                end_electric=e1.tolist(),
                mapped_electric=mapped.tolist(),
                ribbon_flux_rate=rate.tolist(),
                covector_defect=covector_defect.tolist(),
                vector_defect=vector_defect.tolist(),
                relative_defect=(np.linalg.norm(vector_defect, axis=0) / scale).tolist(),
                endpoint_ideality=[(B0 @ e0).tolist(), (B1 @ e1).tolist()],
            )
            report["histories"].append(item)
            print(path.name, "relative endpoint defects:", item["relative_defect"], flush=True)
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
