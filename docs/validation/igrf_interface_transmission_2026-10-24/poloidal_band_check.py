"""Separate sampling and integration errors in poloidal energy.

Contract retained tests and physical rates before the angular
transform. Test the same radial energy factor as the full Gram. A
second radial integral uses the *same* interpolated source, without
sampling another shell. It distinguishes error in integrating the
energy from error in sampling the source that produces the field.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from circuit_poloidal_tail import shell_df
from closed_circuit_work import circuit_coordinates
from kompe import SHBasis
from lower_work_fields import digest
from magnetic_fields import read_arrays
from poloidal_current_gram import radial_energy_factor
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def main():
    """Report oriented work by degree and integration rule."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--projection", type=Path, help="Closed-circuit projection definition.")
    parser.add_argument("--band", type=int, nargs=2, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rule", type=int, nargs=3, metavar=("RADII", "ANGLES", "LONGITUDES"))
    mode.add_argument("--matrix", type=Path, help="Check the full saved Gram before evolution.")
    parser.add_argument(
        "--observer", type=Path, help="Independent work-by-degree report for the matrix check."
    )
    parser.add_argument(
        "--family-observer",
        type=Path,
        help="Retained closed and sheet tests, with all rate-source families.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh comparison file.")
    if args.family_observer:
        if not args.matrix or args.observer or args.projection:
            parser.error("Use --matrix with --family-observer alone.")
    elif args.projection is None or bool(args.matrix) != bool(args.observer):
        parser.error("Supply --projection and pair --matrix with --observer.")
    provenance = {}
    hist, hr = read_arrays(args.history, provenance)
    ref = Path(hr["options"]["reference"])
    h, g, parent = read_steady(ref)
    if hr["reference_sha256"] != parent["sha256"]:
        parser.error("History and reference trial differ.")
    regular, log = saved_current_coordinates(h)
    lo, hi = args.band
    if not 1 <= lo <= hi:
        parser.error("Use an ordered, positive harmonic band.")
    if args.family_observer:
        form, mr = read_arrays(args.matrix, provenance)
        observer = json.loads(args.family_observer.read_text())
        provenance[str(args.family_observer)] = digest(args.family_observer)
        tests = np.asarray(observer["test_coordinates"]).T
        times = observer["times_s"]
        observed = np.asarray(observer["pairings_by_degree"])
        count = regular.shape[1]
        conversion = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
        if (
            not observer["complete"]
            or observer["history_sha256"] != hr["sha256"]
            or mr["reference_sha256"] != parent["sha256"]
            or mr["geometry_sha256"] != hr["geometry_sha256"]
            or mr["rule"][:2] != args.band
            or observer["options"]["rule"][0] < hi
            or tests.shape != (count, 2)
            or observed.ndim != 3
            or observed.shape[0] <= hi
            or observed.shape[1:] != (2, 2 + 3 * len(times))
            or any(t not in hist["times"] for t in times)
            or observer["rate_to_V"] != conversion
            or form["current_with_image"].shape != (count, count)
        ):
            parser.error("Family observer and full Gram must describe the same trial and units.")
        rates = hist["rate"][[hist["times"].tolist().index(t) for t in times], -count:].T
        expected = observed[lo : hi + 1].sum(axis=0)
        actual = tests.T @ form["current_with_image"]
        rate_work = (actual @ rates) * conversion
        expected_work = expected[:, 2:].reshape(2, 3, len(times)).sum(axis=1) * conversion
        delta = rate_work - expected_work
        passed = bool(np.all(np.abs(delta) <= 5e-6))
        report = dict(
            history_sha256=hr["sha256"],
            reference_sha256=parent["sha256"],
            geometry_sha256=hr["geometry_sha256"],
            tests=["retained closed current", "retained sheet current"],
            times_s=times,
            band=args.band,
            assembled_V=rate_work.tolist(),
            independent_V=expected_work.tolist(),
            difference_V=delta.tolist(),
            assembled_test_gram=(actual @ tests).tolist(),
            independent_test_gram=expected[:, :2].tolist(),
            test_gram_difference=(actual @ tests - expected[:, :2]).tolist(),
            tolerance_V=5e-6,
            passed=passed,
            source_rule=mr["rule"][2:],
            scope="Both test/rate pairings are gated; the test self/mutual Gram is reported separately in audit energy units.",
            provenance=provenance,
        )
        provenance[str(Path(__file__))] = digest(Path(__file__))
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Closed/sheet Gram checks (microvolts):", 1e6 * delta, flush=True)
        if not passed:
            raise SystemExit("Rejected: a current-family band check exceeds 5 microvolts.")
        return
    q, test = circuit_coordinates(
        h,
        g,
        projection=args.projection,
        history_sha256=hr["sha256"],
        reference=(hr["options"]["reference"], parent["sha256"]),
    )
    q = np.pad(q, (0, regular.shape[1] - len(q)))
    times = [5, 20]
    rates = hist["rate"][[hist["times"].tolist().index(t) for t in times], -len(q) :].T
    report = dict(
        history_sha256=hr["sha256"],
        reference_sha256=parent["sha256"],
        geometry_sha256=hr["geometry_sha256"],
        test=test,
        times_s=times,
        band=args.band,
        provenance=provenance,
    )
    if args.matrix:
        form, mr = read_arrays(args.matrix, provenance)
        observer = json.loads(args.observer.read_text())
        provenance[str(args.observer)] = digest(args.observer)
        if (
            mr["reference_sha256"] != parent["sha256"]
            or mr["geometry_sha256"] != hr["geometry_sha256"]
            or mr["rule"][:2] != args.band
            or observer["rule"][0] < hi
            or observer["history_sha256"] != hr["sha256"]
            or observer["times"] != times
            or any(
                observer["test"][k] != test[k]
                for k in ("projection_sha256", "radial_legendre", "fejer_order", "longitude")
            )
            or observer["components"][:2] != ["particular", "upper current image"]
        ):
            parser.error("Matrix and observer must cover the same trial, test, band and rates.")
        actual = (
            (q @ form["current_with_image"]) @ rates * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)
        )
        expected = np.asarray(observer["action_by_degree_V"])[lo : hi + 1, :2].sum(axis=(0, 1))
        delta = actual - expected
        passed = bool(np.all(np.abs(delta) <= 5e-6))
        report.update(
            assembled_V=actual.tolist(),
            independent_V=expected.tolist(),
            difference_V=delta.tolist(),
            tolerance_V=5e-6,
            passed=passed,
            source_rule=mr["rule"][2:],
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Full Gram minus independent magnetic work (microvolts):", 1e6 * delta, flush=True)
        if not passed:
            raise SystemExit("Rejected: poloidal band exceeds the 5 microvolt tolerance.")
        return
    fields = np.column_stack((q, rates))
    regular, log = regular @ fields, log @ fields
    nr, order, nv = args.rule
    basis = SHBasis(hi, hi, min_degree=lo)
    ell = np.asarray(basis.n)
    x, w = roots_legendre(nr)
    x, w = (x + 1) / 2, w / 2
    shells = []
    for i, r in enumerate(OUTER - (OUTER - INNER) * x**2):
        shells.append(
            shell_df(
                g,
                basis,
                r,
                regular,
                log,
                int(h["current_degree"]),
                int(h["current_longitude_degree"]),
                order,
                nv,
                1,
            )
        )
        if (i + 1) % 16 == 0:
            print("Source shell", i + 1, "of", nr, flush=True)
    j = np.array(shells)
    y, wy = roots_legendre(2 * nr)
    y, wy = (y + 1) / 2, wy / 2
    # x*j_df is the finite polynomial interpolated by the assembly.
    prolong = BarycentricInterpolator(x, np.eye(nr), rng=0)(y) * x / y[:, None]
    by_degree = []
    for degree in range(lo, hi + 1):
        block = j[:, ell == degree, :].reshape(nr, -1)
        values = []
        for F in (
            radial_energy_factor(degree, x, w),
            radial_energy_factor(degree, y, wy) @ prolong,
        ):
            A = (F @ block).reshape(len(F), -1, 3)
            values.append(
                np.einsum("rm,rmj->j", A[:, :, 0], A[:, :, 1:])
                * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)
            )
        by_degree.append(values)
    by_degree = np.array(by_degree)
    for source in (
        Path(__file__),
        Path(shell_df.__code__.co_filename),
        Path(radial_energy_factor.__code__.co_filename),
    ):
        provenance[str(source)] = digest(source)
    report.update(
        source_rule=args.rule,
        energy_radii=[nr, 2 * nr],
        by_degree_V=by_degree.tolist(),
        total_V=by_degree.sum(axis=0).tolist(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "Work (microvolts), native / finer energy quadrature:",
        1e6 * by_degree.sum(axis=0),
        flush=True,
    )


if __name__ == "__main__":
    main()
