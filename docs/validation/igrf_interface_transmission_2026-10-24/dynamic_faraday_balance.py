"""Account for retained Faraday discrepancies on one saved trajectory.

For a lower scalar test chi, F=integral chi*Br_dot and
W=integral (n cross grad chi).E must agree. The assembled equation
is M+Wa=0, where M=H_test*xdot. Therefore

    F-W = (F+M) - (W-Wa) - (M+Wa).

The three terms isolate magnetic representation, electric work and the
algebraic solve. Complete the free-potential and current parts of F
using independently integrated sources; retain the explicitly recorded
finite-degree upper/reflected part. No state, operator or field is
fitted to the discrepancy. Quadrature needs a separate check.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from magnetic_forms import lower_reflected_flux_pairing
from scipy.special import roots_legendre


def faraday_balance(mass, assembled_work, flux, electric_work):
    """Signed accounting by test and time, without a small-value floor.

    Keep absolute terms and an equation-specific scale. At equilibrium
    that scale may vanish; callers must not label a zero denominator as
    a successful check. Total energy is not a local error scale.
    """
    magnetic = flux + mass
    electric = electric_work - assembled_work
    algebraic = mass + assembled_work
    physical = flux - electric_work
    return dict(
        mass_pairing=mass,
        assembled_work=assembled_work,
        completed_flux_pairing=flux,
        independent_work=electric_work,
        magnetic_representation_defect=magnetic,
        electric_work_defect=electric,
        assembled_ode_defect=algebraic,
        faraday_defect=physical,
        accounting_defect=physical - (magnetic - electric - algebraic),
        equation_scale=np.maximum(abs(mass), abs(assembled_work)),
    )


def complete_volume_pairings(paths, *, fixed_pairing, digest, along_order, shape):
    """Join independently integrated slices, requiring full coverage.

    Every report must contract the identical saved tests and fields.
    Never fill missing slices with the fixed rule being checked, or
    count an overlapping refinement twice. Sheets stay separate.
    """
    z, w = roots_legendre(along_order)
    fractions, weights = (z + 1) / 2, w / 2
    slices = {name: {} for name in ("closed", "cap")}
    provenance = {}
    for path in paths:
        contents = path.read_bytes()
        report = json.loads(contents)
        if (
            report["options"]["fixed_pairing"] != str(fixed_pairing)
            or report["provenance"].get(str(fixed_pairing)) != digest
        ):
            raise ValueError("Volume report uses different tests or current fields.")
        region = report["options"]["region"]
        # A stopped sweep can contribute its completed prefix. Require
        # complete, nonoverlapping coverage across ALL supplied files.
        if [row["index"] for row in report["slices"]] != report["options"]["fractions"][
            : len(report["slices"])
        ]:
            raise ValueError("Volume report does not match its requested slice order.")
        for row in report["slices"]:
            index = row["index"]
            if region not in slices or index < 0 or index >= along_order:
                raise ValueError("Unknown volume region or along-line slice.")
            if index in slices[region]:
                raise ValueError("Overlapping volume slices must not be counted twice.")
            np.testing.assert_array_equal(
                [row["fraction"], row["weight"]], [fractions[index], weights[index]]
            )
            value = np.asarray(row["pairing"])
            if value.shape != shape or not np.all(np.isfinite(value)):
                raise ValueError("Volume pairing has invalid physical field axes or values.")
            slices[region][index] = value
        provenance[str(path)] = hashlib.sha256(contents).hexdigest()
    if any(len(values) != along_order for values in slices.values()):
        raise ValueError("Both complete volume regions are required; slices are missing.")
    return {
        name: sum(values[index] for index in range(along_order)) for name, values in slices.items()
    }, provenance


def complete_sheet_pairing(path, *, fixed_pairing, digest, shape):
    """Read the last sheet refinement with identical fields."""
    contents = path.read_bytes()
    report = json.loads(contents)
    if (
        report["options"]["fixed_pairing"] != str(fixed_pairing)
        or report["provenance"].get(str(fixed_pairing)) != digest
    ):
        raise ValueError("Sheet report uses different tests or current fields.")
    levels = report["levels"]
    if (
        not report["complete"]
        or not levels
        or not all(level["complete"] for level in levels)
        or [level["along_order"] for level in levels] != report["options"]["along_orders"]
    ):
        raise ValueError("All requested sheet integration levels must be complete.")
    value = np.asarray(levels[-1]["pairing"])
    if value.shape != shape or not np.all(np.isfinite(value)):
        raise ValueError("Sheet pairing has invalid physical field axes or values.")
    return value, {str(path): hashlib.sha256(contents).hexdigest()}


def main():
    """Join verified physical moments without altering the history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potential-report", type=Path, required=True)
    parser.add_argument("--current-pairing", type=Path, required=True)
    parser.add_argument("--electric-report", type=Path, required=True)
    parser.add_argument(
        "--volume-reports",
        type=Path,
        nargs="+",
        help="Replace both fixed-rule volume pairings with complete relative-longitude slices.",
    )
    parser.add_argument(
        "--sheet-report",
        type=Path,
        help="Use the last completed level of a matched sheet_flux_check report.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    potential = json.loads(args.potential_report.read_text())
    electric = json.loads(args.electric_report.read_text())
    current_report = args.current_pairing.with_suffix(".json")
    current = json.loads(current_report.read_text())
    history = Path(electric["options"]["history"])
    history_report = json.loads(history.with_suffix(".json").read_text())
    energy_path = Path(history_report["options"]["energy"])
    reference = Path(history_report["options"]["reference"])
    if (
        potential["history_sha256"] != electric["history_sha256"]
        or potential["history_sha256"] != history_report["sha256"]
        or potential["columns"] != electric["columns"]
        or potential["times"] != electric["times"]
        or current["options"]["columns"] != electric["columns"]
        or current["reference_sha256"] != history_report["reference_sha256"]
        or current["geometry_sha256"] != history_report["geometry_sha256"]
    ):
        parser.error("All terms must describe the identical history, tests and geometry.")
    provenance = {}
    for path in (history, energy_path, reference):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        for report in (potential, electric, current):
            expected = report["provenance"].get(str(path))
            if path == reference:
                # New source reports identify the trial directly;
                # older reports recorded it only in provenance.
                expected = report.get("reference_sha256", expected)
            if expected != digest:
                parser.error(f"Changed or mismatched physical input: {path}")
        provenance[str(path)] = digest
    if (
        "geometry_sha256" in potential
        and potential["geometry_sha256"] != history_report["geometry_sha256"]
    ):
        parser.error("Potential moments use a different geometry.")
    with args.current_pairing.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != current["sha256"]:
        parser.error("Changed current moments.")
    provenance[str(args.current_pairing)] = digest
    with np.load(history) as saved:
        rates, times = saved["rate"].T, saved["times"]
    np.testing.assert_array_equal(times, electric["times"])
    columns = np.asarray(electric["columns"])
    with np.load(args.current_pairing) as saved:
        source_current = saved["pairing"]
        current_map = saved["current_amplitudes"]
        tests = np.zeros((len(rates), len(columns)))
        tests[columns, np.arange(len(columns))] = 1
        np.testing.assert_array_equal(saved["potential_amplitudes"], tests)
        np.testing.assert_array_equal(current_map, rates[-len(current_map) :])
        families = {name: saved[name] for name in ("closed", "cap", "sheet")}
    np.testing.assert_allclose(source_current, sum(families.values()), rtol=2e-14, atol=0)
    if args.volume_reports is not None:
        volume, hashes = complete_volume_pairings(
            args.volume_reports,
            fixed_pairing=args.current_pairing,
            digest=current["sha256"],
            along_order=current["options"]["along_order"],
            shape=source_current.shape,
        )
        families.update(volume)
        provenance.update(hashes)
    if args.sheet_report is not None:
        families["sheet"], hashes = complete_sheet_pairing(
            args.sheet_report,
            fixed_pairing=args.current_pairing,
            digest=current["sha256"],
            shape=source_current.shape,
        )
        provenance.update(hashes)
    source_current = sum(families.values())
    # Compare source families with the form actually installed in H.
    # This locates quadrature errors without attributing a cap-volume
    # discrepancy to a sheet or to the electric boundary law.
    energy_report = json.loads(energy_path.with_suffix(".json").read_text())
    coupling_path = Path(energy_report["options"]["lower_current_pairing"])
    with coupling_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != energy_report["provenance"][str(coupling_path)]:
        parser.error("Changed lower current coupling behind the energy form.")
    provenance[str(coupling_path)] = digest
    with np.load(coupling_path) as saved:
        test_map = saved["potential_amplitudes"][columns].T
        rate_map = saved["current_amplitudes"].T @ current_map
        assembled_current = {name: test_map.T @ saved[name] @ rate_map for name in families}
    with np.load(energy_path) as saved:
        degree = int(saved["energy_degree"])
        ell = np.asarray(SHBasis(degree, degree).n)
        chi, upper = saved["lower_jump"], saved["upper_trace"]
        reflected = lower_reflected_flux_pairing(ell, chi[:, columns], chi @ rates, upper @ rates)
    # F = -<chi_test, L_infinity chi_dot> + <chi_test, Br_J_dot>
    #     + <chi_test, Br_regular_dot>. Add each physical field once.
    free = -np.asarray(potential["direct_free_pairing"])
    flux = free + source_current + reflected
    result = faraday_balance(
        np.asarray(electric["mass_pairing"]),
        np.asarray(electric["assembled_work"]),
        flux,
        np.asarray(electric["independent_work"]),
    )
    result.update(
        free_potential_flux_pairing=free,
        upper_reflected_flux_pairing=reflected,
        source_current_pairing=source_current,
        **{f"{name}_current_pairing": value for name, value in families.items()},
        **{
            f"{name}_current_assembly_change": value - assembled_current[name]
            for name, value in families.items()
        },
    )
    for path in (
        args.potential_report,
        args.electric_report,
        current_report,
        history.with_suffix(".json"),
        energy_path.with_suffix(".json"),
        Path(lower_reflected_flux_pairing.__code__.co_filename),
        Path(__file__),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=history_report["sha256"],
        columns=columns.tolist(),
        times=times.tolist(),
        remaining_harmonic_degree=degree,
        note="Current and lower free-potential moments are source integrated. Upper/reflected terms retain the recorded harmonic degree. Agreement on retained tests is not off-test or interface validation; repeated quadrature still needs comparison.",
        **{key: value.tolist() for key, value in result.items()},
        provenance=provenance,
        options={
            key: [str(path) for path in value] if isinstance(value, list) else str(value)
            for key, value in vars(args).items()
        },
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved matched Faraday accounting", args.output, flush=True)


if __name__ == "__main__":
    main()
