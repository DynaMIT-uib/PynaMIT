"""Resolve electric-loop integration error on a fixed IGRF trajectory.

Reevaluate the lower physical load on selected saved patches, retaining
separate FAC, tied-potential, free-potential and driving contributions.
Change perimeter and source quadrature independently. In particular,
the steady loop must vanish without a magnetic-rate correction.
No magnetic reconstruction, work matrix, fitted voltage or state change
enters this check. The component sums are bookkeeping, not independent
physical equations: only the total electric field must obey Faraday.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from patch_grid import patch_grid, potential_knots
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from sources import boundary_values
from steady_check import OUTER, igrf_snapshot, read_steady


def component_circulation(tangent, incidence, electric):
    """Oriented integrals; output axes are (patch, component, time).

    Electric components retain axes (point, Cartesian, component, time).
    Shared-edge signs belong to incidence, not the electric field.
    The inputs and returned integrals use audit units.
    """
    return np.einsum("pk,pc,pcft->kft", incidence, tangent, electric, optimize=True)


def main():
    """Reintegrate the load independently of magnetic observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-report", type=Path, required=True)
    parser.add_argument("--field-file", type=Path, required=True)
    parser.add_argument("--patches", type=int, nargs="+", required=True)
    parser.add_argument("--rules", nargs="+", required=True, help="perimeter:source orders")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if args.workers < 1 or any(len(rule) != 2 or min(rule) < 2 for rule in rules):
        parser.error("Use positive workers and perimeter:source orders >= 2.")
    started, provenance = perf_counter(), {}
    patch = json.loads(args.patch_report.read_text())
    history = Path(patch["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    if hr["sha256"] != patch["history_sha256"]:
        parser.error("Patch and history differ.")
    for path, expected in (
        (history, hr["sha256"]),
        (args.field_file, patch["provenance"][str(args.field_file)]),
    ):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = digest
    reference = Path(hr["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    if hr["reference_sha256"] != parent["sha256"]:
        parser.error("History and physical trial differ.")
    with np.load(history) as saved:
        states, times = saved["state"], saved["times"]
    with np.load(args.field_file) as saved:
        original = dict(saved)
    indices = np.asarray(args.patches)
    if np.any(indices < 0) or np.any(indices >= len(original["patches"])):
        parser.error("Select existing patch indices.")
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    original_loops = (
        component_circulation(
            original["tangent"],
            original["incidence"][:, indices],
            original["electric"][:, :, None],
        )[:, 0]
        * unit
    )
    bounds = (original["labels"][:, 1].min(), original["labels"][:, 1].max())
    leg = int(original["leg"][0])
    edges = OUTER + np.asarray(patch["options"]["offsets"])
    knots = potential_knots(h)
    names = ["FAC_and_sheet", "tied_potential"]
    if "lower_current_potential_indices" in h:
        names.append("current_shaped_free_potential")
    names += ["free_potential", "prescribed_drive"]
    field = igrf_snapshot()

    def observe(rule):
        order, source = rule
        table, tangent, incidence, patches = patch_grid(
            geometry, leg, edges, bounds, knots, order=order
        )
        np.testing.assert_array_equal(patches, original["patches"])
        incidence = incidence[:, indices]
        active = np.any(incidence != 0, axis=1)
        table = {k: v[active] for k, v in table.items()}
        _, electric, components = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=source,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states.T,
            drive_scale=drive_amplitude(times),
        )
        parts = component_circulation(tangent[active], incidence[active], components) * unit
        total = (
            component_circulation(tangent[active], incidence[active], electric[:, :, None])[:, 0]
            * unit
        )
        print("Electric loops", rule, "seconds", round(perf_counter() - started, 1), flush=True)
        return dict(
            perimeter_order=order,
            source_order=source,
            point_count=int(active.sum()),
            component_circulation_V=parts.tolist(),
            circulation_V=total.tolist(),
            component_sum_defect_V=(parts.sum(axis=1) - total).tolist(),
            change_from_saved_V=(total - original_loops).tolist(),
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(observe, rules))
    for path in (
        args.patch_report,
        history.with_suffix(".json"),
        reference,
        reference.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("patch_grid.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=hr["sha256"],
                times=times.tolist(),
                component_names=names,
                leg=leg,
                longitude_bounds=list(bounds),
                apex_bounds=edges[original["patches"][indices]].tolist(),
                saved_circulation_V=original_loops.tolist(),
                rows=rows,
                provenance=provenance,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                elapsed_seconds=perf_counter() - started,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Saved electric-loop control", args.output, flush=True)


if __name__ == "__main__":
    main()
