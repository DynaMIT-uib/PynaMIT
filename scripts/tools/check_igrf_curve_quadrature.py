"""Controlled re-solve after refining the FAC magnetic integral.

Keep geometry, current/potential spaces, boundary laws, source profiles
and observation quadratures fixed. Replace only volume-current field
columns in requested domains. Sheets and potentials are unchanged.
This isolates quadrature error; it is NOT full-model acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    assemble_source_system,
    differential_checks,
    energy_check,
)
from scripts.tools.check_igrf_tube_field import curve_current_field, tube_radius


def curve_current_array(geometries, samples, *, order, segments, radial_degree, longitude_degree):
    """Continuous volume FAC fields on the supplied observation chart.

    Return closed and both cap columns, including the Green inverse's
    endpoint returns. Independent separating sheets are assembled by
    the caller. No observation-dependent current coordinates are used.
    """
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    magnetic = np.empty((len(samples["points"]), 3, 3 * size))
    started = perf_counter()
    for region_index, region in enumerate(("closed", "cap")):
        splits = samples["labels"].copy()
        other = samples["region"] != region_index
        radius = tube_radius(("cap", "closed")[region_index], splits[other, 0], splits[other, 2])[
            0
        ]
        splits[other, 0] = 0 if region == "cap" else np.pi / 2
        splits[other, 2] = np.sqrt((OUTER - radius) / (OUTER - INNER))
        rules, membership = np.unique(splits, axis=0, return_inverse=True)
        columns = slice(0, size) if region == "closed" else slice(size, 3 * size)
        completed = 0
        for index, split in enumerate(rules):
            rows = np.flatnonzero(membership == index)
            magnetic[rows, :, columns] = curve_current_field(
                geometries[region],
                samples["points"][rows],
                split,
                order=order,
                segments=segments,
                radial_degree=radial_degree,
                longitude_degree=longitude_degree,
                cap_profile="grazing",
            )
            completed += len(rows)
            if completed == len(magnetic) or completed % 32 == 0:
                print(
                    f"{region} curve fields {completed}/{len(magnetic)}: "
                    f"{perf_counter() - started:.1f}s",
                    flush=True,
                )
    return magnetic


def replace_volume_fields(
    geometries, samples, *, order, segments, radial_degree, longitude_degree
):
    """Replace volume FAC columns, preserving independent sheets."""
    volume = curve_current_array(
        geometries,
        samples,
        order=order,
        segments=segments,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
    )
    return np.concatenate((volume, samples["magnetic"][..., volume.shape[-1] :]), axis=-1)


def main():
    """Save the controlled trajectory and independent field checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--segments", type=int, required=True)
    parser.add_argument(
        "--domains", choices=("inner", "upper", "volume"), nargs="+", default=["upper"]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a previous experiment.")
    started = perf_counter()
    history = json.loads(args.history.read_text())
    probe_report = json.loads(args.probes.read_text())
    step = probe_report["difference_step"]
    options = history["options"]
    if not options["grazing_lifting"] or options["lower_current"] != "direct":
        parser.error("This control requires the grazing-lifted direct-current history.")
    source_paths = [
        args.history,
        args.history.with_suffix(".npz"),
        args.geometry,
        args.probes,
        args.probes.with_suffix(".npz"),
        Path(__file__),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    saved = dict(np.load(args.history.with_suffix(".npz")))
    probes = dict(np.load(args.probes.with_suffix(".npz")))
    geometries = {}
    with np.load(args.geometry) as data:
        for region in ("closed", "cap"):
            g = {key: data[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")}
            g["region"] = region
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
    tables = {
        domain: {
            key.removeprefix(f"samples_{domain}_"): value
            for key, value in saved.items()
            if key.startswith(f"samples_{domain}_")
        }
        for domain in ("inner", "upper", "volume")
    }
    source_options = dict(
        order=args.order,
        segments=args.segments,
        radial_degree=options["radial_degree"],
        longitude_degree=options["longitude_degree"],
    )
    field = igrf_snapshot()
    with backend_context("numpy"):
        changes = {}
        for domain in args.domains:
            print(domain, flush=True)
            table = tables[domain]
            magnetic = replace_volume_fields(geometries, table, **source_options)
            changes[domain] = float(
                np.linalg.norm(magnetic - table["magnetic"]) / np.linalg.norm(magnetic)
            )
            table["magnetic"] = magnetic
            saved[f"samples_{domain}_magnetic"] = magnetic
        # The physical test locations and stencils come from the saved
        # probe maps; they are separate from the assembly samples.
        for item in probe_report["checks"]:
            domain, region, leg = item["domain"], item["region"], item["leg"]
            if domain not in args.domains:
                continue
            key = f"{domain}_{region}_{leg}"
            axes = 3 if domain == "volume" else 2
            offsets = np.array([k * step * e for e in np.eye(3)[:axes] for k in (-2, -1, 1, 2)])
            location = np.array(item["labels"])
            labels = np.vstack((location, location + offsets))
            samples = dict(
                points=probes[key + "_points"],
                labels=labels,
                region=np.full(len(labels), int(region == "cap")),
                magnetic=probes[key + "_currents"],
            )
            probes[key + "_currents"] = replace_volume_fields(
                geometries, samples, **source_options
            )
        assembly = assemble_source_system(
            field,
            tables,
            saved["coordinates"],
            normal_degree=options["normal_degree"],
            trace_degree=options["trace_degree"],
            footprint_potentials=True,
            lower_current=tables["inner"]["sheet_current"],
        )
        T = saved["evolution_coordinates"]
        H, D, f = T.T @ assembly["H"] @ T, T.T @ assembly["D"] @ T, T.T @ assembly["f"]
        evolution = np.linalg.solve(H, -np.column_stack((D, f)))
        state, rate = trajectory(
            dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), saved["times"]
        )
        state, rate = state @ T.T, rate @ T.T
        difference = state - saved["state"]
        relative = np.sqrt(
            np.einsum("ti,ij,tj->t", difference, saved["H"], difference)
            / np.einsum("ti,ij,tj->t", saved["state"], saved["H"], saved["state"])
        )
        energy_on_reference = energy_check(assembly, saved["state"], saved["rate"], saved["times"])
        saved.update(
            assembly,
            state=state,
            rate=rate,
            reduced_A=evolution[:, :-1],
            reduced_forcing=evolution[:, -1],
        )
        # Expanded coordinates are constrained by T; the unrestricted
        # assembly's evolution is not the one that was integrated.
        del saved["A"], saved["forcing"]
        checks, _ = differential_checks(
            field,
            geometries,
            saved,
            normal_degree=options["normal_degree"],
            trace_degree=options["trace_degree"],
            radial_degree=options["radial_degree"],
            longitude_degree=options["longitude_degree"],
            order=probe_report["source_order"],
            step=step,
            probe_fields=probes,
            lower_current_method="direct",
            footprint_potentials=True,
            transmission_lifting=options["transmission_lifting"],
            grazing_lifting=options["grazing_lifting"],
        )
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    np.savez_compressed(args.output.with_suffix(".probes.npz"), **probes)
    report = dict(
        full_model_accepted=False,
        options=options,
        control={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        scope="Only selected volume-current field tables replaced; other quadratures held fixed.",
        magnetic_table_relative_change=changes,
        trajectory_change_energy_norm=relative.tolist(),
        energy_on_reference=energy_on_reference,
        energy=energy_check(assembly, state, rate, saved["times"]),
        checks=checks,
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                trajectory_change=relative.tolist(),
                faraday=[
                    max(abs(np.array(c["faraday_defect"])))
                    for c in checks
                    if c["domain"] != "volume"
                ],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
