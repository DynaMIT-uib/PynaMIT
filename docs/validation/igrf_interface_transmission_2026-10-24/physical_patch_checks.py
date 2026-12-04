"""Check one-sided and asymmetric physical Faraday patches together.

The corrected lower potential and parent are compared at fixed FACs,
sheets and upper potentials. Shared edges expose cancellation between
closed, crossing and cap patches without repeated Green integration.
This does NOT promote the steady-only interface trial to a transient.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes
from patch_grid import patch_grid
from physical_loop_checks import loop_balance
from scripts.tools.check_igrf_currents import REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import OUTER, boundary_electric, igrf_snapshot, read_steady


def main():
    """Compare physical fields on separate and joined patches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 2.7, 4.6])
    parser.add_argument(
        "--offsets", type=float, nargs="+", default=[-0.075, -0.0125, 0.025, 0.075]
    )
    parser.add_argument("--rules", nargs="+", default=["12:24"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report filename.")
    correction = json.loads(args.correction.read_text())
    source_manifest = args.correction.with_suffix(".parts") / "inputs.json"
    manifest = json.loads(source_manifest.read_text())
    provenance = dict(manifest["provenance"], **correction["provenance"])
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            parser.error(f"Changed corrected-state dependency: {path}")
    parent, geometry, before = read_steady(Path(correction["options"]["parent"]))
    refined, _, after = read_steady(Path(correction["options"]["refined"]))
    if (
        after["parent_steady_sha256"] != before["sha256"]
        or after["geometry"] != before["geometry"]
    ):
        parser.error("The potential correction must describe this parent and geometry.")
    with np.load(args.correction.with_suffix(".npz")) as saved:
        free = saved["lower_potential"]
    old_count = int(parent["trial_upper_interface_start"])
    source = dict(parent, steady=parent["steady"].copy())
    source["steady"][:old_count] = 0
    trials = [
        {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
        for h in (parent, refined)
    ]
    intervals = int(trials[1]["lower_interface_intervals"])
    knots = (np.arange(1, intervals) / intervals,) * 2
    longitude_width = np.pi / int(trials[1]["lower_interface_longitude_degree"])
    apex_edges = OUTER + np.array(args.offsets)
    rules = [tuple(map(int, s.split(":"))) for s in args.rules]
    if args.workers < 1 or any(len(r) != 2 or min(r) < 2 for r in rules):
        parser.error("Use positive workers and perimeter:source orders >= 2.")
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    paths = [
        args.correction,
        Path(__file__),
        Path(__file__).with_name("patch_grid.py"),
        Path(__file__).with_name("physical_loop_checks.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    signature = dict(
        provenance=provenance,
        offsets=args.offsets,
        longitudes=args.longitudes,
        rules=args.rules,
        longitude_width=longitude_width,
    )
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != signature:
            parser.error("Changed inputs for these saved patch fields.")
    else:
        manifest_path.write_text(json.dumps(signature, indent=2) + "\n")
    field = igrf_snapshot()

    def calculate(job):
        vi, leg, order, source_order = job
        started = perf_counter()
        longitude = args.longitudes[vi]
        bounds = (longitude - longitude_width / 2, longitude + longitude_width / 2)
        table, tangent, incidence, patches = patch_grid(
            geometry, leg, apex_edges, bounds, knots, order=order
        )
        path = directory / f"v{vi}-leg{leg}-q{order}-s{source_order}.npz"
        if path.exists():
            with np.load(path) as saved:
                for key, value in table.items():
                    np.testing.assert_array_equal(saved[key], value)
                np.testing.assert_array_equal(saved["tangent"], tangent)
                np.testing.assert_array_equal(saved["incidence"], incidence)
                electric = saved["electric"]
        else:
            print("Preparing patch strip", path.name, "points", len(tangent), flush=True)
            current, source_E, components = boundary_values(
                source,
                geometry,
                field,
                table,
                lower=True,
                source_order=source_order,
                cap_m=int(parent["cap_longitude_degree"]),
            )
            potentials = []
            for trial, amplitudes in zip(
                trials, (parent["steady"][:old_count], free), strict=True
            ):
                K = potential_boundary_modes(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    lower=True,
                    amplitudes=amplitudes[:, None],
                )
                potentials.append(
                    boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
                )
            electric = source_E[..., None] + np.stack(potentials, axis=-1)
            if not np.isfinite(electric).all():
                raise FloatingPointError(f"Nonfinite physical field: {path}")
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(
                pending,
                **table,
                tangent=tangent,
                incidence=incidence,
                patches=patches,
                electric=electric,
                current=current,
                source_electric=source_E,
                source_components=components,
            )
            pending.replace(path)
        rows = []
        for column, (i, j) in enumerate(patches):
            selected = incidence[:, column] != 0
            dl = tangent[selected] * incidence[selected, column, None]
            lengths = np.linalg.norm(dl, axis=1)
            # Use actual edge lengths, not coordinate widths.
            along_v = np.isin(table["labels"][selected, 1], bounds, invert=True)
            rows.append(
                dict(
                    longitude=longitude,
                    leg=leg,
                    apex_offsets=[args.offsets[i], args.offsets[j]],
                    cell_indices=[int(i), int(j)],
                    perimeter_order=order,
                    source_order=source_order,
                    transverse_width_m=float(lengths[~along_v].sum() / 2 * REFERENCE_RADIUS_M),
                    longitudinal_width_m=float(lengths[along_v].sum() / 2 * REFERENCE_RADIUS_M),
                    **loop_balance(table["points"][selected], dl, electric[selected]),
                )
            )
        result = dict(
            rows=rows,
            field_file=str(path),
            field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            seconds=perf_counter() - started,
        )
        print("Completed patch strip", json.dumps(result, allow_nan=False), flush=True)
        return result

    jobs = [
        (vi, leg, order, source)
        for order, source in rules
        for vi in range(len(args.longitudes))
        for leg in (0, 1)
    ]
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        coupled_solution=False,
        provenance=provenance,
        strips=[],
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(calculate, jobs):
            output["strips"].append(result)
            args.output.with_suffix(".progress.json").write_text(
                json.dumps(output, indent=2, allow_nan=False) + "\n"
            )
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
