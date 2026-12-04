"""Refine separating-sheet flux on unchanged tests and current rates.

Reuse the verified fields from a contracted lower-current diagnostic.
Only the sheet's along-line quadrature and relative-longitude tolerance
change; volume currents, the trajectory and the physical sheet remain
untouched. Keep each integration level separately, including partial
progress, rather than interpreting an unfinished integral as a result.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dynamic_current_flux import sheet_flux_pairing
from scripts.tools.check_igrf_currents import INNER
from steady_check import read_steady
from volume_sources import saved_current_coordinates
from weak_potential_energy import potential_sources


def main():
    """Integrate the same sheet fields at each quadrature level."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-pairing", type=Path, required=True)
    parser.add_argument("--along-orders", type=int, nargs="+", required=True)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    if any(n < 1 for n in args.along_orders) or not 0 < args.rtol < 1:
        parser.error("Require positive quadrature orders and 0 < rtol < 1.")
    report_path = args.fixed_pairing.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with args.fixed_pairing.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"] or report["full_trial"]:
        parser.error("Require an unchanged contracted diagnostic, not the full trial form.")
    fixed = report["options"]
    h, geometry, parent = read_steady(Path(fixed["reference"]))
    if (
        parent["sha256"] != report["reference_sha256"]
        or parent["provenance"][parent["geometry"]] != report["geometry_sha256"]
    ):
        parser.error("Changed source trial or geometry.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower_count = int(trial["upper_interface_start"])
    with np.load(args.fixed_pairing) as saved:
        tests, current_map = saved["potential_amplitudes"], saved["current_amplitudes"]
    if np.any(tests[lower_count:]):
        parser.error("This check requires free lower scalar tests, without tied or upper fields.")

    started = perf_counter()
    n = fixed["potential_longitudes"]
    points, _, charges, _ = potential_sources(
        trial,
        geometry,
        tests[:lower_count],
        order=fixed["potential_order"],
        longitudes=n,
        degree=1,
        radial_source="continuous",
    )
    rows = np.flatnonzero(np.any(charges != 0, axis=1))
    points, charges = points[rows], charges[rows]
    longitude = rows % n * (2 * np.pi / n)
    regular, _ = saved_current_coordinates(h)
    width = 2 * int(h["current_longitude_degree"]) + 1
    size = (int(h["current_degree"]) + 1) * width
    sheet = (regular[3 * size :] @ current_map).reshape(2, width, -1)
    paths = (
        args.fixed_pairing,
        report_path,
        Path(fixed["reference"]),
        Path(fixed["reference"]).with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(sheet_flux_pairing.__code__.co_filename),
        Path(potential_sources.__code__.co_filename),
        Path(saved_current_coordinates.__code__.co_filename),
        Path(__file__).with_name("potential_current_energy.py"),
        Path(__file__).with_name("potential_source_energy.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    )
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        levels=[],
        complete=False,
        executed_source=Path(__file__).read_text(),
    )
    print("Prepared", len(points), "scalar-source points", flush=True)
    for order in args.along_orders:
        before = perf_counter()
        pairing = np.zeros((tests.shape[1], current_map.shape[1]))
        level = dict(along_order=order, complete=False, rules=[])
        output["levels"].append(level)
        for start in range(0, len(points), 4 * n):
            stop = min(start + 4 * n, len(points))
            value, rule = sheet_flux_pairing(
                geometry["cap"],
                points[start:stop],
                charges[start:stop],
                longitude[start:stop],
                sheet,
                along_order=order,
                rtol=args.rtol,
                poisson_radius=INNER,
            )
            pairing += value
            level["rules"].append(dict(start=start, stop=stop, **rule))
            level.update(
                pairing=pairing.tolist(),
                completed_points=stop,
                complete=stop == len(points),
                elapsed_seconds=perf_counter() - before,
            )
            output["elapsed_seconds"] = perf_counter() - started
            output["complete"] = (
                len(output["levels"]) == len(args.along_orders) and level["complete"]
            )
            pending = args.output.with_suffix(".pending.json")
            pending.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
            pending.replace(args.output)
        print(
            "Integrated sheet order",
            order,
            "seconds",
            round(perf_counter() - before, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
