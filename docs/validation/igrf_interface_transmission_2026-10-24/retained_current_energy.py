"""Resolve retained-current poloidal energy by physical source family.

Evaluate the actual closed-circuit test, a retained sheet test and
the saved rates on fresh spherical shells. Keep closed-volume,
cap-volume and separating-sheet contributions separate. They are
diagnostic summands, not independently closed physical solutions.
The harmonic cutoff remains explicit; no trajectory or model matrix
is changed. The sheet self-term has a separate cutoff-free control.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_poloidal_tail import shell_df
from closed_circuit_work import regular_closed_coordinates
from kompe import SHBasis
from magnetic_fields import read_arrays
from poloidal_current_gram import radial_energy_factor
from poloidal_ribbon_flux import unit_rule
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import tube_jacobian
from sheet_current_energy import retained_sheet_test
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def current_family_fields(raw, logarithm, degree, m):
    """Retain two complete tests, then split each saved rate by source.

    Split linear source terms, not their squared energies: every
    test/rate cross contribution survives their final sum.
    """
    size, count = (degree + 1) * (2 * m + 1), raw.shape[1] - 2
    regular = np.zeros((len(raw), 2 + 3 * count))
    log = np.zeros((len(logarithm), regular.shape[1]))
    regular[:, :2], log[:, :2] = raw[:, :2], logarithm[:, :2]
    for family, rows in enumerate((slice(0, size), slice(size, 3 * size), slice(3 * size, None))):
        cols = slice(2 + family * count, 2 + (family + 1) * count)
        regular[rows, cols] = raw[rows, 2:]
    log[:, 2 : 2 + count] = logarithm[:, 2:]
    return regular, log


def main():
    """Integrate all current terms against two retained tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("history", "test-report", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=4,
        required=True,
        metavar=("DEGREE", "RADII", "ANGLE", "LONGITUDE"),
    )
    args = parser.parse_args()
    if args.output.exists() or min(args.rule) < 2:
        parser.error("Use a fresh output and orders >=2.")
    provenance = {}
    history, hr = read_arrays(args.history, provenance)
    h, geometry, parent = read_steady(Path(hr["options"]["reference"]))
    definition = json.loads(args.test_report.read_text())
    if definition["history_sha256"] != hr["sha256"] or parent["sha256"] != hr["reference_sha256"]:
        parser.error("Test, history and reference must identify the same trial.")
    times = definition["times_s"]
    indices = [history["times"].tolist().index(t) for t in times]
    Q, L = saved_current_coordinates(h)
    degree, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    longitude = definition["test"]["longitude"]
    k = np.arange(1, m + 1)
    fourier = np.r_[
        1,
        (
            2
            * (1 - k / (m + 1))[:, None]
            * np.column_stack((np.cos(k * longitude), np.sin(k * longitude)))
        ).ravel(),
    ] / (2 * np.pi)
    circuit = regular_closed_coordinates(
        h, np.asarray(definition["test"]["radial_legendre"]), fourier
    )
    circuit = np.pad(circuit, (0, Q.shape[1] - len(circuit)))
    sheet_target, sheet, coefficients = retained_sheet_test(h, geometry, longitude)
    amplitudes = np.column_stack((circuit, sheet, history["rate"][indices, -Q.shape[1] :].T))
    raw, logarithm = Q @ amplitudes, L @ amplitudes
    raw[:, 1], logarithm[:, 1] = sheet_target, 0
    regular, log = current_family_fields(raw, logarithm, degree, m)
    for path in (
        args.test_report,
        Path(__file__),
        Path(shell_df.__code__.co_filename),
        Path(radial_energy_factor.__code__.co_filename),
        Path(retained_sheet_test.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
        Path(parent["geometry"]),
        Path(hr["options"]["reference"]),
        Path(hr["options"]["reference"]).with_suffix(".json"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(
        complete=False,
        full_model_accepted=False,
        scope="Harmonic poloidal current energy with complete source cross terms, not a cutoff-free result or a new trajectory.",
        history_sha256=hr["sha256"],
        times_s=times,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        test=definition["test"],
        sheet_fourier=coefficients.tolist(),
        test_coordinates=[circuit.tolist(), sheet.tolist()],
        axes=[
            "harmonic degree",
            "closed/sheet test",
            "closed/sheet tests, then closed/cap/sheet rates by saved time",
        ],
        rate_to_V=MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    maximum, radial_order, source_order, longitudes = args.rule
    basis = SHBasis(maximum, maximum)
    ell = np.asarray(basis.n)
    x, w = unit_rule(radial_order)
    shells = np.empty((len(x), len(ell), regular.shape[1]))
    started = perf_counter()
    for i, t in enumerate(x):
        r = OUTER - (OUTER - INNER) * t * t
        shells[i] = shell_df(
            geometry, basis, r, regular, log, degree, m, source_order, longitudes, 1
        )
        if (i + 1) % 8 == 0:
            report["shells_completed"] = i + 1
            report["seconds"] = perf_counter() - started
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("shell", i + 1, "of", len(x), "seconds", report["seconds"], flush=True)
    by_degree = np.zeros((maximum + 1, 2, regular.shape[1]))
    for ell_value in range(1, maximum + 1):
        values = shells[:, ell == ell_value]
        factor = radial_energy_factor(ell_value, x, w) @ values.reshape(len(x), -1)
        factor = factor.reshape(len(x) + 1, -1, regular.shape[1])
        by_degree[ell_value] = np.einsum("rka,rkb->ab", factor[:, :, :2], factor)
    report.update(
        complete=True, pairings_by_degree=by_degree.tolist(), seconds=perf_counter() - started
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "test Grams",
        by_degree.sum(axis=0)[:, :2],
        "rate source terms V",
        by_degree.sum(axis=0)[:, 2:].reshape(2, 3, len(times)) * report["rate_to_V"],
        flush=True,
    )


if __name__ == "__main__":
    main()
