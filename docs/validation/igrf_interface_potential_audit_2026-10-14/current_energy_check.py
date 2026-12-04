"""Check individual magnetic-test equations on one unchanged trajectory.

The independent equation is integral(b_test dot db/dt) plus boundary
work integral(K_test dot E_total) = 0. It is stronger than the single
total-energy balance, which can hide cancellation between modes.

Closed-current tests whose lower scalar jump is exactly zero need no
lower free-space tail correction. For cap/sheet tests, independently
integrate the full scalar Green pairing, including tied liftings.
The finite upper/current continuation still requires cutoff checks.
No new evolution, filtering, or fitting of the measured defect occurs.
Lower-potential tests isolate the regional energy rows from the FAC
equations. They use the same volume and complete Green pairings.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from experiments.igrf.energy_checks import magnetic_volume_gram
from experiments.igrf.spectral_energy import contracted_current_sources
from experiments.igrf.toroidal_energy import history_current_pairings, saved_current_pairings
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import drive_amplitude
from surface_energy_check import lower_green_gram
from trace_checks import boundary_work_checks


def magnetic_test_fields(h, lower_indices, current_indices, *, energy_orthogonal=False):
    """Free-potential test columns followed by conserved-current tests.

    Check both sectors in one Green integration. Optionally add the
    energy-minimizing free potentials to current tests only; their FAC
    amplitudes remain unchanged. No state or physical trial is changed.
    """
    lc = int(h["trial_upper_interface_start"])
    first = lc + len(h["trial_upper_potential_coordinates"])
    lower = np.asarray(lower_indices, dtype=int)
    current = np.asarray(current_indices, dtype=int)
    for indices, count in ((lower, lc), (current, len(h["H"]) - first)):
        if len(np.unique(indices)) != len(indices) or np.any((indices < 0) | (indices >= count)):
            raise ValueError("Supply distinct, valid test-coordinate indices in each sector.")
    if len(lower) + len(current) == 0:
        raise ValueError("Select at least one lower-potential or current test.")
    if energy_orthogonal and len(current) == 0:
        raise ValueError("Energy-minimizing free potentials require a nonzero current test.")
    coordinates = np.r_[lower, first + current]
    tests = np.zeros((len(h["H"]), len(coordinates)))
    tests[coordinates, np.arange(len(coordinates))] = 1
    if energy_orthogonal:
        tests[:first, len(lower) :] = np.linalg.solve(
            h["H"][:first, :first], -h["H"][:first] @ tests[:, len(lower) :]
        )
    return tests


def complete_test_pairings(h, history_sha256, report):
    """Replace each cutoff's lower free-space part exactly once.

    The complete Green pairing must replace the lower harmonics at
    the SAME cutoff as the volume integral. A degree-96 subtraction
    applied to a degree-64 volume integral removes the 65--96 band
    twice. Keep the remaining finite current/upper terms and both
    directed Green pairings visible; no tail is fitted or estimated.
    """
    if report["history_sha256"] != history_sha256:
        raise ValueError("Magnetic test pairings belong to a different trajectory.")
    if not np.array_equal(report["times"], h["times"]):
        raise ValueError("Magnetic test pairings use different sample times.")
    if not report["lower_green_pairings"]:
        return []
    tests = magnetic_test_fields(
        h,
        report["lower_indices"] or [],
        report["current_indices"] or [],
        energy_orthogonal=report["options"]["energy_orthogonal_tests"],
    )
    ell = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
    test_jump, rate_jump = h["lower_jump"] @ tests, h["lower_jump"] @ h["rate"].T
    result = []
    for volume in report["volume_pairings"]:
        keep = ell <= volume["degree"]
        metric = INNER * 4 * np.pi * ell[keep] * (ell[keep] + 1) / (2 * ell[keep] + 1) ** 2
        finite = test_jump[keep].T @ (metric[:, None] * rate_jump[keep])
        for green in report["lower_green_pairings"]:
            pairing = np.asarray(volume["pairing"]) - finite + green["lower_pairing"]
            difference = np.asarray(green["reciprocity_difference"])
            result.append(
                dict(
                    degree=volume["degree"],
                    volume_order=volume["order"],
                    near_order=green["near_order"],
                    pairing=pairing.tolist(),
                    test_rate_pairing=(pairing + difference / 2).tolist(),
                    rate_test_pairing=(pairing - difference / 2).tolist(),
                )
            )
    return result


def main():
    """Compare physical weak equations with their assembled rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--current-indices", type=int, nargs="+", default=[])
    parser.add_argument(
        "--lower-indices",
        type=int,
        nargs="+",
        default=[],
        help="Free lower-potential coordinate indices; precede current tests in the output.",
    )
    parser.add_argument("--degrees", type=int, nargs="+", default=[64, 96])
    parser.add_argument("--orders", type=int, nargs="+", default=[48, 64])
    parser.add_argument("--green-order", type=int, default=72)
    toroidal = parser.add_mutually_exclusive_group()
    toroidal.add_argument(
        "--toroidal-rule",
        type=int,
        nargs=3,
        metavar=("RADIAL", "SOURCE", "LONGITUDES"),
        help="Independently integrate complete source toroidal energy at this rule.",
    )
    toroidal.add_argument(
        "--toroidal-source-energy",
        type=Path,
        help="Contract a complete saved geometry integral with this trajectory's tests/rates.",
    )
    parser.add_argument("--work-orders", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--surface-order", type=int, default=4)
    parser.add_argument("--surface-longitudes", type=int, default=128)
    parser.add_argument("--surface-near-orders", type=int, nargs="+", default=[])
    parser.add_argument(
        "--energy-orthogonal-tests",
        action="store_true",
        help="Add free potentials that minimize each test's assembled magnetic energy; retain its FAC.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    if args.output.exists():
        parser.error("Refusing to overwrite magnetic-test evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("Supply the unchanged saved trajectory.")
    h = dict(np.load(args.history))
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    paths = [steady_path, Path(steady["options"]["geometry"])]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    options = steady["options"]
    for key in ("lower", "upper", "closed_current_sources", "cap_current_sources"):
        path = Path(options[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed boundary source: {path}")
        paths.append(path)
    with np.load(options["geometry"]) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    try:
        tests = magnetic_test_fields(
            h,
            args.lower_indices,
            args.current_indices,
            energy_orthogonal=args.energy_orthogonal_tests,
        )
    except ValueError as error:
        parser.error(str(error))
    has_lower_jump = np.any(h["lower_jump"] @ tests != 0)
    if has_lower_jump and not args.surface_near_orders:
        parser.error("These tests have lower potential tails; use complete Green pairings.")
    paths += [
        args.history,
        args.history.with_suffix(".json"),
        Path(report["options"]["sources"]),
        *[Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])],
        Path(__file__),
        Path(__file__).with_name("trace_checks.py"),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("trace_energy_check.py"),
        Path(__file__).with_name("surface_energy_check.py"),
        Path(__file__).with_name("surface_energy.py"),
        Path(__file__).with_name("current_toroidal_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/energy_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
        Path("experiments/igrf/toroidal_energy.py"),
    ]
    if args.toroidal_source_energy is not None:
        paths.extend(
            (
                args.toroidal_source_energy,
                Path(json.loads(args.toroidal_source_energy.read_text())["matrix_path"]),
            )
        )
    # Record the loaded implementation before a potentially long
    # integration, not whatever source happens to be on disk afterward.
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    fields = np.column_stack((tests, h["rate"].T))
    ntest = tests.shape[1]
    full = contracted_current_sources(report, fields, int(h["energy_degree"]))
    toroidal_gram, toroidal_diagnostics = None, None
    if args.toroidal_rule is not None or args.toroidal_source_energy is not None:
        current_amplitudes = fields[-h["current_energy"].shape[0] :]
        if args.toroidal_source_energy is not None:
            pairings, flux = saved_current_pairings(
                report, current_amplitudes, args.toroidal_source_energy
            )
        else:
            radial_order, source_order, longitudes = args.toroidal_rule
            pairings, flux = history_current_pairings(
                report,
                current_amplitudes,
                radial_order=radial_order,
                order=source_order,
                longitudes=longitudes,
            )
        directed = pairings.sum((0, 1))
        toroidal_gram = (directed + directed.T) / 2
        toroidal_diagnostics = dict(
            source_pairings=pairings.tolist(),
            flux=flux.tolist(),
            reciprocity_difference=(directed - directed.T).tolist(),
        )
        print(
            "Evaluated complete source current-test energy",
            args.toroidal_source_energy or args.toroidal_rule,
            flush=True,
        )
    ell = np.asarray(full["basis"].n)
    chi, U = h["lower_jump"] @ fields, h["upper_trace"] @ fields
    assembled = tests.T @ h["H"] @ h["rate"].T
    assembled_work = tests.T @ (
        h["D"] @ h["state"].T + h["f"][:, None] * drive_amplitude(h["times"])
    )
    test_norm = np.sqrt(np.diag(tests.T @ h["H"] @ tests))
    rate_norm = np.sqrt(np.einsum("ti,ij,tj->t", h["rate"], h["H"], h["rate"]))
    rows = []
    for degree in args.degrees:
        if degree > int(h["energy_degree"]):
            parser.error("Requested cutoff exceeds prepared fields.")
        keep = ell <= degree
        current = dict(
            full,
            basis=SHBasis(degree, degree, legendre_method="scipy"),
            coefficients=full["coefficients"][:, :, keep],
        )
        for order in args.orders:
            gram = magnetic_volume_gram(
                current,
                chi[keep],
                U[keep],
                order=order,
                green_order=args.green_order,
                toroidal_gram=toroidal_gram,
            )
            pairing = gram[:ntest, ntest:]
            rows.append(
                dict(
                    degree=degree,
                    order=order,
                    pairing=pairing.tolist(),
                    difference_from_assembly=(pairing - assembled).tolist(),
                )
            )
            print(
                "Integrated individual magnetic pairings",
                degree,
                order,
                "max norm-scaled error",
                np.max(abs((pairing - assembled)[:, 1:]) / (test_norm[:, None] * rate_norm[1:])),
                flush=True,
            )
    work = boundary_work_checks(
        h, options, geometry, args.work_orders, args.longitudes, test_amplitudes=tests
    )
    green_pairings = []
    if has_lower_jump:
        with np.load(options["lower"]) as source:
            for order in args.surface_near_orders:
                gram, raw_pairing, integrated_current = lower_green_gram(
                    h,
                    geometry,
                    source,
                    fields,
                    order=args.surface_order,
                    longitudes=args.surface_longitudes,
                    near_order=order,
                    split_harmonics=True,
                    checkpoint_dir=(args.checkpoint_dir / f"near-{order}")
                    if args.checkpoint_dir is not None
                    else None,
                    provenance=provenance,
                )
                green_pairings.append(
                    dict(
                        near_order=order,
                        lower_pairing=gram[:ntest, ntest:].tolist(),
                        reciprocity_difference=(
                            raw_pairing[:ntest, ntest:] - raw_pairing[ntest:, :ntest].T
                        ).tolist(),
                        integrated_surface_current=integrated_current.tolist(),
                    )
                )
                print("Integrated complete lower magnetic-test pairings", order, flush=True)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        times=h["times"].tolist(),
        current_indices=args.current_indices or None,
        lower_indices=args.lower_indices or None,
        test_sectors=["lower"] * len(args.lower_indices) + ["current"] * len(args.current_indices),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        test_magnetic_norm=test_norm.tolist(),
        rate_magnetic_norm=rate_norm.tolist(),
        assembled_pairing=assembled.tolist(),
        assembled_work=assembled_work.tolist(),
        volume_pairings=rows,
        toroidal_energy_representation="source-green"
        if toroidal_gram is not None
        else "retained-harmonic",
        toroidal_source_integrals=toroidal_diagnostics,
        lower_green_pairings=green_pairings,
        independent_lower_energy_kernel="surface-current-single-layer",
        boundary_work=work,
        provenance=provenance,
        elapsed_seconds=time.monotonic() - started,
    )
    result["complete_pairings"] = complete_test_pairings(h, digest, result)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved individual magnetic-test check", args.output, flush=True)


if __name__ == "__main__":
    main()
