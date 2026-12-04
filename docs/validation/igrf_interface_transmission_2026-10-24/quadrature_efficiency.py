"""Separate outer work grading from inner singular-source quadrature.

With --current-work, check the installed rule on a complete meridian:
all lower-potential work moments, including FAC and sheet forcing.
Otherwise reproduce the historical pre-polar-panel comparison.
Keep all physical fields, source families and geometry fixed. Source
checks compare complete lower fields at near-interface, interior and
near-pole points against a corrected order-32 checkpoint. A separate
far longitude order changes only the smooth source rectangles, not
the singular triangles. Instrumentation is local to this process.

Outer checks compare all potential work moments of one fixed physical
potential on one meridian. They test self-work only, not FAC cross-work
or full-model acceptance. Timings run alongside the validation job;
source-node counts are the reproducible cost measure.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_surface_jacobian,
    potential_boundary_modes,
    potential_work_moments,
)
from scripts.tools import check_igrf_tube_field as tube
from sources import boundary_values
from steady_check import boundary_electric, chart_quadrature, igrf_snapshot, read_steady


def source_checks(parent, geometry, checkpoint):
    """Compare cheaper integration with identical physical sources."""
    with np.load(checkpoint) as saved:
        original = {k: saved[k] for k in saved.files}
    indices = []
    for region in (0, 1):
        targets = (
            [0, 0.7, np.pi / 2 - 0.00375, np.pi / 2]
            if region == 0
            else [0, 0.00375, 0.7, np.pi / 2]
        )
        for leg in (0, 1):
            rows = np.flatnonzero((original["region"] == region) & (original["leg"] == leg))
            indices.extend(rows[np.argmin(abs(original["labels"][rows, 0] - a))] for a in targets)
    indices = np.unique(indices)
    table = {
        k: original[k][indices]
        for k in ("points", "labels", "weights", "region", "leg", "surface_jacobian")
    }
    reference = original["electric"][indices]
    components = original["components"][indices]
    source = dict(parent, steady=parent["steady"].copy())
    source["steady"][: int(parent["trial_upper_interface_start"])] = 0
    field, rows = igrf_snapshot(), []
    rule = tube.endpoint_rule
    for order, far_order in ((32, None), (24, None), (32, 16), (32, 24)):
        nodes = []

        def counted_rule(*args, region, far_order=far_order, nodes=nodes, **kwargs):
            if far_order is not None:
                kwargs["longitude_order"] = far_order
            result = rule(
                *args,
                normal_coordinate="cos" if region == "cap" else "sin",
                logarithmic=True,
                relative=True,
                **kwargs,
            )
            nodes.append(len(result[0]))
            return result

        started = perf_counter()
        with patch.object(tube, "lower_current_rule", counted_rule):
            _, electric, parts = boundary_values(
                source,
                geometry,
                field,
                table,
                lower=True,
                source_order=order,
                cap_m=int(parent["cap_longitude_degree"]),
            )
        errors = np.linalg.norm(electric - reference, axis=1) / np.linalg.norm(reference, axis=1)
        row = dict(
            order=order,
            far_longitude_order=far_order,
            seconds=perf_counter() - started,
            source_nodes=sum(nodes),
            calls=len(nodes),
            relative_E_error_by_point=errors.tolist(),
            maximum_relative_E_error=float(errors.max()),
            relative_component_errors=[
                float(
                    np.linalg.norm(parts[..., i] - components[..., i])
                    / np.linalg.norm(components[..., i])
                )
                for i in (0, 1)
            ],
        )
        rows.append(row)
        print("Source", json.dumps(row, allow_nan=False), flush=True)
    return dict(
        labels=table["labels"].tolist(),
        regions=table["region"].tolist(),
        legs=table["leg"].tolist(),
        rows=rows,
    )


def outer_checks(h, geometry):
    """Integrate all tests of one fixed potential on one meridian."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    amplitudes = h["steady"][: int(trial["upper_interface_start"])]
    field, rows = igrf_snapshot(), []
    reference = None
    for coordinate, order in [("endpoint_mu", 48)] + [
        (c, q) for c in ("endpoint_mu", "dipole_mu") for q in (8, 12, 16, 24, 32)
    ]:
        started = perf_counter()
        table = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=1,
            coordinate=coordinate,
            radial_intervals=int(trial["lower_interface_intervals"]),
        )
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        K = potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=True, amplitudes=amplitudes[:, None]
        )
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        work = potential_work_moments(
            trial, geometry, table, trial["projection"], E[..., 0], lower=True
        )
        if reference is None:
            reference = work
        row = dict(
            coordinate=coordinate,
            order=order,
            points=len(table["points"]),
            seconds=perf_counter() - started,
            nearest_cap_angle=float(table["labels"][table["region"] == 1, 0].min()),
            relative_work_vector_difference=float(
                np.linalg.norm(work - reference) / np.linalg.norm(reference)
            ),
            signed_relative_power_difference=float(
                amplitudes @ (work - reference) / (amplitudes @ reference)
            ),
        )
        rows.append(row)
        print("Outer", json.dumps(row, allow_nan=False), flush=True)
    return rows


def current_work_checks(parent, refined, geometry, checkpoint, output):
    """Compare complete work, not just polar fields or total power.

    Hold every physical source coefficient fixed and remove only the
    free lower potential. The old checkpoint supplies identical probe
    geometry and an old-rule control, never the new forcing. Recompute
    every field and every potential-test moment at orders 24 and 32.
    These are fixed-coordinate work-vector norms, not energy norms or
    a boundary-closure certificate. No new trajectory is solved here.
    """
    with np.load(checkpoint) as saved:
        table = {
            k: saved[k]
            for k in ("points", "labels", "weights", "region", "leg", "surface_jacobian")
        }
        previous = saved["electric"]
    if not np.isfinite(previous).all():
        raise ValueError("The old-rule control must contain finite electric fields.")
    source = dict(parent, steady=parent["steady"].copy())
    source["steady"][: int(parent["trial_upper_interface_start"])] = 0
    trial = {k.removeprefix("trial_"): v for k, v in refined.items() if k.startswith("trial_")}
    old_work = potential_work_moments(
        trial, geometry, table, trial["projection"], previous, lower=True
    )
    field, rows, paths = igrf_snapshot(), [], []
    for order in (24, 32):
        started = perf_counter()
        print("Complete current-work meridian, source order", order, flush=True)
        _, electric, components = boundary_values(
            source,
            geometry,
            field,
            table,
            lower=True,
            source_order=order,
            cap_m=int(parent["cap_longitude_degree"]),
        )
        if not (np.isfinite(electric).all() and np.isfinite(components).all()):
            raise FloatingPointError("Nonfinite current-work fields.")
        work = potential_work_moments(
            trial, geometry, table, trial["projection"], electric, lower=True
        )
        path = output.with_name(f"{output.stem}-q{order}.npz")
        np.savez_compressed(path, **table, electric=electric, components=components, work=work)
        paths.append(path)
        row = dict(
            order=order,
            seconds=perf_counter() - started,
            relative_work_change_from_old=float(
                np.linalg.norm(work - old_work) / np.linalg.norm(work)
            ),
        )
        rows.append(row)
        print("Complete current-work result", json.dumps(row, allow_nan=False), flush=True)
    with np.load(paths[0]) as first:
        coarse_work, coarse_electric = first["work"], first["electric"]
    weight = table["weights"]
    return dict(
        longitude=float(table["labels"][0, 1]),
        points=len(electric),
        potential_tests=len(work),
        rows=rows,
        relative_work_change_24_32=float(
            np.linalg.norm(work - coarse_work) / np.linalg.norm(work)
        ),
        relative_weighted_E_change_24_32=float(
            np.sqrt(
                (weight @ np.sum((electric - coarse_electric) ** 2, axis=1))
                / (weight @ np.sum(electric**2, axis=1))
            )
        ),
        maximum_relative_E_change_24_32=float(
            (
                np.linalg.norm(electric - coarse_electric, axis=1)
                / np.linalg.norm(electric, axis=1)
            ).max()
        ),
        field_files=[str(p) for p in paths],
    )


def main():
    """Record bounded cost/accuracy controls, not a new model solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--current-work",
        action="store_true",
        help="Check the installed rule on a complete meridian",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (
        args.current_work
        and any(args.output.with_name(f"{args.output.stem}-q{q}.npz").exists() for q in (24, 32))
    ):
        parser.error("Use a fresh evidence path.")
    parent, geometry, before = read_steady(args.parent)
    refined, _, after = read_steady(args.refined)
    manifest_path = args.checkpoint.parent / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["parent_sha256"] != before["sha256"]
        or after["parent_steady_sha256"] != before["sha256"]
        or manifest["refined_sha256"] != after["sha256"]
        or before["geometry"] != after["geometry"]
    ):
        parser.error("Use the matching parent, refinement and source checkpoint.")
    if args.current_work:
        checks = dict(
            current_work=current_work_checks(
                parent, refined, geometry, args.checkpoint, args.output
            )
        )
    else:
        checks = dict(
            outer=outer_checks(refined, geometry),
            source=source_checks(parent, geometry, args.checkpoint),
        )
    paths = [
        Path(__file__),
        manifest_path,
        args.checkpoint,
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.current_work:
        paths.extend(Path(p) for p in checks["current_work"]["field_files"])
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                parent_sha256=before["sha256"],
                refined_sha256=after["sha256"],
                **checks,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
