"""Check retained weak Faraday tests with direct current flux.

For any smooth scalar test chi, integral chi*Br_J equals
-integral (n cross grad_S chi).A_J dS. Integrate the physical tube
and sheet sources against this weight, without a magnetic harmonic
cutoff. Combine with the separately checked free-potential pairing.
The assembled energy row is a comparator, never an input to this
field integral. The saved trajectory and boundary laws are unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dynamic_current_flux import current_flux_edges, current_source_quadrature, sheet_flux_pairing
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from kompe import SHBasis
from magnetic_forms import lower_reflected_flux_pairing
from scripts.tools.check_igrf_source_solve import chart_quadrature
from steady_check import read_steady
from volume_sources import saved_current_coordinates


def main():
    """Integrate current flux and combine the physical field terms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potential-report", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--along-order", type=int, required=True)
    parser.add_argument(
        "--longitude-shift",
        type=float,
        default=0.0,
        help="Volume-source quadrature origin in radians; not a physical rotation.",
    )
    parser.add_argument("--test-order", type=int, required=True)
    parser.add_argument("--test-longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    started, provenance = perf_counter(), {}
    potential = json.loads(args.potential_report.read_text())
    history_name = potential["options"].get("history")
    if history_name is None:
        # Historical reports located their history through another
        # report. Its numerical results are no longer needed here.
        locator = json.loads(Path(potential["options"]["weak_report"]).read_text())
        history_name = locator["options"]["history"]
    history = Path(history_name)
    hr = json.loads(history.with_suffix(".json").read_text())
    if hr["sha256"] != potential["history_sha256"]:
        parser.error("Use the identical saved trajectory.")
    reference, energy_path = (Path(hr["options"][k]) for k in ("reference", "energy"))
    for path in (history, reference, energy_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = potential["provenance"].get(str(path))
        if path == reference:
            expected = potential.get("reference_sha256", expected)
        if digest != expected:
            parser.error(f"Changed evidence: {path}")
        provenance[str(path)] = digest
    h, geometry, parent = read_steady(reference)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    columns = np.asarray(potential["columns"])
    tests = np.zeros((lc, len(columns)))
    tests[columns, np.arange(len(columns))] = 1
    with np.load(history) as saved:
        rates, times = saved["rate"].T, saved["times"]
    np.testing.assert_array_equal(times, potential["times"])
    regular, logarithmic = saved_current_coordinates(h)
    regular = regular @ rates[first:]
    logarithmic = None if logarithmic is None else logarithmic @ rates[first:]
    table = chart_quadrature(
        geometry,
        "inner",
        order=args.test_order,
        longitudes=args.test_longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints={
            region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
        },
    )
    table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
    test_current = potential_boundary_modes(
        trial, geometry, table, trial["projection"], lower=True, amplitudes=tests
    )
    active = np.any(test_current != 0, axis=(1, 2))
    points = table["points"][active]
    weights = -test_current[active] * table["weights"][active, None, None]
    flux = {name: np.zeros((len(columns), len(times))) for name in ("closed", "cap", "sheet")}
    for index, (region, positions, direction, density) in enumerate(
        current_source_quadrature(
            geometry,
            regular,
            logarithmic,
            degree=int(h["current_degree"]),
            longitude_degree=int(h["current_longitude_degree"]),
            order=args.order,
            longitudes=args.longitudes,
            along_order=args.along_order,
            longitude_shift=args.longitude_shift,
        )
    ):
        if region == "sheet":
            break
        current = direction[..., None] * density[:, None]
        flux[region] += current_flux_edges(points, weights, positions, current).sum(axis=0)
        if (index + 1) % args.along_order == 0:
            print(
                "Integrated weak current", region, round(perf_counter() - started, 1), flush=True
            )
    width = 2 * int(h["current_longitude_degree"]) + 1
    size = (int(h["current_degree"]) + 1) * width
    flux["sheet"], sheet_rule = sheet_flux_pairing(
        geometry["cap"],
        points,
        weights,
        table["labels"][active, 1],
        regular[3 * size :].reshape(2, width, -1),
        along_order=args.along_order,
        rtol=1e-8,
    )
    print(
        "Integrated continuous sheet", round(perf_counter() - started, 1), sheet_rule, flush=True
    )
    with np.load(energy_path) as saved:
        degree = int(saved["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        chi, upper = saved["lower_jump"], saved["upper_trace"]
        reflected = lower_reflected_flux_pairing(
            basis.n, chi[:, columns], chi @ rates, upper @ rates
        )
        mass = saved["H"][columns] @ rates
    completed = -np.asarray(potential["direct_free_pairing"]) + sum(flux.values()) + reflected
    for path in (
        args.potential_report,
        reference.with_suffix(".json"),
        history.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("dynamic_current_flux.py"),
        Path(lower_reflected_flux_pairing.__code__.co_filename),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=hr["sha256"],
        columns=columns.tolist(),
        times=times.tolist(),
        test_points=len(points),
        current_flux_pairing={name: value.tolist() for name, value in flux.items()},
        sheet_rule=dict(method="adaptive relative longitude", **sheet_rule),
        upper_reflected_flux_pairing=reflected.tolist(),
        source_resolved_flux_pairing=completed.tolist(),
        green_identity_defect=(completed + mass).tolist(),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved direct current pairing", args.output, flush=True)


if __name__ == "__main__":
    main()
