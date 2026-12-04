"""Integrate lower-potential flux moments on a saved trajectory.

For a scalar test chi, Green's identity gives the free-space normal
flux moment as minus the source pairing rho_test*T*rho_rate, where
rho=-Delta_S chi and T is the exact bounded source-energy kernel.

Read field definitions, magnetic rates and selected test columns
directly. Contract the actual tests and rates before integration;
compare with the lower source form installed in the evolution. No
truncated Br observer, electric work or previous Faraday residual is
an input. The current and reflected-field terms are integrated and
combined separately by dynamic_faraday_balance.py.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from magnetic_fields import read_arrays, read_fields, read_form
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from source_pairing import curve_pairing, relative_curve_pairing
from weak_potential_energy import potential_sources


def main():
    """Compare direct source moments with the magnetic energy rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True, help="Saved magnetic trajectory.")
    parser.add_argument(
        "--columns", type=int, nargs="+", required=True, help="Retained lower-potential tests."
    )
    parser.add_argument(
        "--fields", type=Path, required=True, help="Independent magnetic field definitions."
    )
    parser.add_argument(
        "--baseline-report",
        type=Path,
        help="Previously verified pairing on these same fields; compare changed quadrature without reusing its implementation.",
    )
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    rule = parser.add_mutually_exclusive_group(required=True)
    rule.add_argument("--kernel-order", type=int, help="Local chord-model control.")
    rule.add_argument(
        "--relative-tolerance", type=float, help="Direct adaptive relative-longitude integral."
    )
    parser.add_argument(
        "--absolute-tolerance",
        type=float,
        default=0,
        help="Absolute quadrature budget for the direct pairing.",
    )
    parser.add_argument("--tied-source-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    started, provenance = perf_counter(), {}
    trajectory, hr = read_arrays(args.history, provenance)
    rates, times = trajectory["rate"].T, trajectory["times"]
    energy_path = Path(hr["options"]["energy"])
    energy_report = energy_path.with_suffix(".json")
    contents = energy_report.read_bytes()
    if hashlib.sha256(contents).hexdigest() != hr["provenance"][str(energy_report)]:
        parser.error("The energy manifest differs from the one used for this trajectory.")
    er = json.loads(contents)
    with energy_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != er["sha256"] or digest != hr["provenance"][str(energy_path)]:
        parser.error("Changed assembled energy behind this trajectory.")
    if (er["reference_sha256"], er["geometry_sha256"]) != (
        hr["reference_sha256"],
        hr["geometry_sha256"],
    ):
        parser.error("Energy and trajectory must use the identical trial and geometry.")
    provenance[str(energy_path)] = digest
    h, field_report = read_fields(args.fields, provenance)
    if (field_report["reference_sha256"], field_report["geometry_sha256"]) != (
        hr["reference_sha256"],
        hr["geometry_sha256"],
    ):
        parser.error("Field definitions and trajectory must use the identical trial and geometry.")
    geometry = load_tube_geometry(field_report["geometry"])
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    columns = np.asarray(args.columns)
    if np.any(columns < 0) or np.any(columns >= lc) or len(np.unique(columns)) != len(columns):
        parser.error("Select distinct retained lower-potential columns.")
    tests = np.zeros((lc, len(columns)))
    tests[columns, np.arange(len(columns))] = 1
    lower_path = Path(er["options"]["lower_energy"])
    if args.baseline_report is None:
        saved, _ = read_form(lower_path, field_report, provenance)
        if provenance[str(lower_path)] != er["provenance"][str(lower_path)]:
            parser.error("The lower potential form differs from the one installed in the energy.")
        coordinates = (
            saved["potential_amplitudes"].T @ rates[:lc]
            + saved["current_amplitudes"].T @ rates[first:]
        )
        assembled = tests.T @ saved["potential_amplitudes"] @ saved["gram"] @ coordinates
        del saved
    else:
        # This is a fixed-field numerical comparison, not permission
        # to install a changed source form in an evolution. Preserve
        # the old report and its original implementation provenance.
        baseline = json.loads(args.baseline_report.read_text())
        if (
            baseline["history_sha256"] != hr["sha256"]
            or baseline["columns"] != columns.tolist()
            or not np.array_equal(baseline["times"], times)
            or baseline["provenance"][str(lower_path)] != er["provenance"][str(lower_path)]
        ):
            parser.error("Baseline must compare the identical fields, tests and assembled form.")
        with lower_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != baseline["provenance"][str(lower_path)]:
            parser.error("Changed assembled form behind the baseline comparison.")
        provenance[str(lower_path)] = digest
        assembled = np.asarray(baseline["assembled_free_pairing"])
        provenance[str(args.baseline_report)] = hashlib.sha256(
            args.baseline_report.read_bytes()
        ).hexdigest()
    points, tangents, charges, _ = potential_sources(
        trial,
        geometry,
        np.column_stack((tests, rates[:lc])),
        order=args.order,
        longitudes=args.longitudes,
        degree=1,
        radial_source="continuous",
    )
    points = points.reshape(-1, args.longitudes, 3)
    tangents = tangents.reshape(-1, args.longitudes, 3)
    charges = charges.reshape(len(points), args.longitudes, -1)
    targets = (points, tangents, charges[:, :, : len(columns)])
    tied = lifting_sources(
        h,
        geometry,
        igrf_snapshot(),
        rates[first:],
        order=args.tied_source_order,
        longitudes=args.longitudes,
    )
    sources = tuple(
        np.concatenate((a, b))
        for a, b in zip((points, tangents, charges[:, :, len(columns) :]), tied, strict=True)
    )
    print("Prepared contracted sources", len(points), "curves", flush=True)
    quadrature = None
    if args.relative_tolerance is None:
        direct = curve_pairing(
            targets,
            sources,
            radius=INNER,
            order=args.kernel_order,
            checkpoint=args.output.with_suffix(".progress.npz"),
        )
    else:
        direct, quadrature = relative_curve_pairing(
            targets,
            sources,
            radius=INNER,
            rtol=args.relative_tolerance,
            atol=args.absolute_tolerance,
            batch_size=128,
        )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        columns=columns.tolist(),
        times=times.tolist(),
        history_sha256=hr["sha256"],
        reference_sha256=hr["reference_sha256"],
        geometry_sha256=hr["geometry_sha256"],
        direct_free_pairing=direct.tolist(),
        relative_longitude_quadrature=quadrature,
        assembled_free_pairing=assembled.tolist(),
        source_reintegration_defect=(direct - assembled).tolist(),
        note="The negative of direct_free_pairing is the complete lower free-space potential flux moment, including current-tied potentials. Current and reflected-field fluxes are separate. This is not a pointwise Br or complete Faraday check.",
    )
    for path in (
        energy_path.with_suffix(".json"),
        lower_path.with_suffix(".json"),
        Path(__file__),
        Path(__file__).with_name("weak_potential_energy.py"),
        Path(__file__).with_name("potential_source_energy.py"),
        Path(__file__).with_name("source_pairing.py"),
        Path(__file__).with_name("magnetic_fields.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result.update(
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Saved source-pairing audit", args.output, "seconds", result["elapsed_seconds"], flush=True
    )


if __name__ == "__main__":
    main()
