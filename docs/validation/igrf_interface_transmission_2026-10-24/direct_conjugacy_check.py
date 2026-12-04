"""Evaluate the A/B closure on held-out fields, currents and voltages.

The voltage reference shares the forward loads, physical positions
and polynomial IGRF chart, not the magnetic equilibrium matrix. Its
two resolutions estimate reference sensitivity, not a truth bound.
Current is compared in amperes on finite physical patches, not by
counting automatic transport of alpha as an independent success.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from closed_hodge_check import (
    UNIT,
    chart_samples,
    closed_voltage_check,
    endpoints,
    surface_poisson,
)
from closed_local_check import ring_electric_fields
from kompe.constants import MU0
from lower_work_fields import digest
from patch_grid import surface_coordinates
from potential_space_check import normal_current_flux
from scripts.tools.check_igrf_boundary_field import endpoint_coordinates
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import OUTER, igrf_snapshot, read_steady
from steady_mapping_spectrum import endpoint_tables
from steady_voltage import solved_fields, voltage


def patch_currents(h, geometry, states, references):
    """Compare integrated outward jr with independent perimeter work."""

    def keyed(report, order):
        return {
            (p["region"], tuple(p["angle_bounds"]), p["longitude"], p["leg"]): p[
                "endpoint_outflows"
            ]
            for p in report["current_patches"]
            if p["order"] == order
        }

    coarse, fine = (keyed(r, 24) for r in references)
    fine12 = keyed(references[-1], 12)
    if coarse.keys() != fine.keys() or fine.keys() != fine12.keys():
        raise ValueError("The current reference patches do not match.")
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    rows = []
    for key, flows in fine.items():
        region, angles, v, side = key
        u = endpoint_coordinates(region, np.array(angles))[0]
        for leg, endpoint in ((0, 0), (1, 1)) if region == "closed" else ((side, 1),):
            t, du, dv = surface_coordinates(geometry, leg, [u.mean()], [v])
            orientation = np.sign(np.sum(t["points"] * np.cross(du, dv)))
            # normal_current_flux uses the (u,v)-oriented surface;
            # the reference perimeter reports outward K, hence -jr.
            actual = [
                orientation
                * unit
                * normal_current_flux(
                    dict(h, steady=x), geometry, leg, u, (v - 0.15, v + 0.15), order=32
                ).sum()
                for x in states.T
            ]
            rows.append(
                dict(
                    region=region,
                    leg=leg,
                    angles=angles,
                    longitude=v,
                    magnetic_A=actual,
                    reference_A=-unit * flows[endpoint],
                    reference_coarse_A=-unit * coarse[key][endpoint],
                    reference_order12_A=-unit * fine12[key][endpoint],
                )
            )
    summaries = {}
    for region in ("closed", "cap"):
        subset = [r for r in rows if r["region"] == region]
        current = np.array([r["magnetic_A"] for r in subset])
        ref = np.array([r["reference_A"] for r in subset])
        co = np.array([r["reference_coarse_A"] for r in subset])
        q12 = np.array([r["reference_order12_A"] for r in subset])
        summaries[region] = dict(
            count=len(ref),
            reference_rms_A=float(np.sqrt(np.mean(ref**2))),
            error_rms_A=np.sqrt(np.mean((current - ref[:, None]) ** 2, axis=0)).tolist(),
            reference_resolution_rms_A=float(np.sqrt(np.mean((ref - co) ** 2))),
            reference_quadrature_rms_A=float(np.sqrt(np.mean((ref - q12) ** 2))),
        )
    return rows, summaries


def main():
    """Use a fresh observer report; never change the fitted states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--references", type=Path, nargs=2, required=True)
    parser.add_argument("--rule", type=int, nargs=4, required=True)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh output.")
    report = json.loads((args.run / "results.json").read_text())
    h, geometry, parent = read_steady(Path(report["steady"]))
    if parent["sha256"] != report["reference_sha256"]:
        parser.error("Changed magnetic reference.")
    refs = []
    voltages = []
    for path in args.references:
        ref = json.loads(path.with_suffix(".json").read_text())
        if (
            ref["options"]["geometry_evaluation"] != "polynomial"
            or ref["options"]["case"] != "benchmark"
            or ref["geometry_sha256"] != report["geometry_sha256"]
            or digest(path) != ref["sha256"]
        ):
            parser.error("Use matching polynomial-geometry benchmark solutions.")
        with np.load(path) as z:
            voltages.append(z["state"])
        refs.append(ref)
    for name in ("states", "surface"):
        if digest(args.run / (name + ".npz")) != report[name + "_sha256"]:
            parser.error("Changed A/B records.")
    with np.load(args.run / "states.npz") as z:
        states = z["states"]
    with np.load(args.run / "surface.npz") as z:
        surface = dict(z)
    surface["panels"] = surface["labels"].shape[1] // (4 * report["work_rule"]["lower_order"])
    k, m, nv, order = args.rule
    cf = surface_poisson(
        chart_samples(surface, geometry, k, nv, order, 12), k, m, nv, source="electric"
    )
    _, summary = closed_voltage_check(cf, geometry, k, m, nv, order)
    patch, patch_summary = patch_currents(h, geometry, states, refs)
    records = []
    arrays = {}
    v = np.arange(256) * 2 * np.pi / 256
    field = igrf_snapshot()
    electric_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M * 1e6  # microvolt/metre

    def rms(a):
        return np.sqrt(np.mean(a * a, axis=0)).tolist()

    def vector_rms(a):
        return np.sqrt(np.mean(np.sum(a * a, axis=2), axis=(0, 1))).tolist()

    for r, offset in enumerate((-0.25, -0.075, -0.0125)):
        u = OUTER + offset
        paths = endpoint_tables(geometry, u, v, cap_leg=1)
        E = ring_electric_fields(surface, paths, len(v))
        e = np.stack(
            [UNIT * (np.stack((du, dv), axis=1) @ E[i]) for i, (_, du, dv) in enumerate(paths)]
        )
        src = endpoints(cf, geometry, u, v, k, m)
        delta = e[0] - e[1]
        slope = src["cf"][0] - src["cf"][1]
        remainder = delta - slope - (src["df"][0] - src["df"][1])
        exact = []
        for state, ref in zip(voltages, refs, strict=True):
            exact.append(
                np.stack(
                    [
                        solved_fields(
                            field,
                            geometry,
                            state,
                            t,
                            ref["space"],
                            lower=True,
                            drive=voltage.benchmark_drive,
                        )[0]
                        for t, _, _ in paths
                    ]
                )
            )
        rec = dict(
            apex_offset=offset,
            voltage_rms_V=rms(src["voltage"][0] - src["voltage"][1]),
            total_mismatch_rms=rms(delta),
            curl_free_mismatch_rms=rms(slope),
            hodge_remainder_rms=rms(remainder),
            E_reference_error_uV_m=vector_rms((E - exact[1][..., None]) * electric_unit),
            E_reference_resolution_uV_m=vector_rms((exact[0] - exact[1]) * electric_unit),
        )
        arrays.update({f"ring{r}_{key}": value for key, value in src.items()})
        arrays[f"ring{r}_magnetic_E"] = E
        arrays[f"ring{r}_reference_E"] = np.stack(exact)
        if args.direct:
            indices = 2 * (np.arange(12) * 128 // 12) + 5

            def direct(index, paths=paths):
                ends = []
                for t, _, _ in paths:
                    t = {key: value[index : index + 1] for key, value in t.items()}
                    ends.append(
                        boundary_values(
                            h,
                            geometry,
                            field,
                            t,
                            lower=True,
                            source_order=32,
                            cap_m=int(h["cap_longitude_degree"]),
                            amplitudes=states,
                        )[1][0]
                    )
                return ends

            with ThreadPoolExecutor(max_workers=4) as pool:
                fields = np.stack(list(pool.map(direct, indices)), axis=1)
            d = [
                UNIT * (np.stack((du[indices], dv[indices]), axis=1) @ fields[i])
                for i, (_, du, dv) in enumerate(paths)
            ]
            rec["green_mismatch_rms"] = rms(d[0] - d[1])
            rec["green_observation_error_rms"] = rms(d[0] - d[1] - delta[indices])
            rec["direct_reference_error_uV_m"] = vector_rms(
                (fields - exact[1][:, indices, ..., None]) * electric_unit
            )
            arrays[f"ring{r}_direct_E"] = fields
            arrays["direct_indices"] = indices
        records.append(rec)
        print("Ring", offset, rec, flush=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                rule=args.rule,
                cases=report["cases"],
                states_sha256=report["states_sha256"],
                surface_sha256=report["surface_sha256"],
                reference_files={
                    str(path): ref["sha256"]
                    for path, ref in zip(args.references, refs, strict=True)
                },
                closed_voltage=summary,
                rings=records,
                patch_currents=patch,
                patch_summary=patch_summary,
                full_model_accepted=False,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
