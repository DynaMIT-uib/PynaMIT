"""Check all current families before assembling a coupled trajectory.

Contract the saved reference into regular and logarithmic FAC fields.
Keep both separately so every cross term can be inspected. Compare
direct source-space toroidal energies, harmonic partial sums and the
saved radial interpolation. This is not a total-energy or dynamic test.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebval
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry

AUDIT = Path(__file__).parents[1] / "igrf_interface_potential_audit_2026-10-14"
sys.path.insert(0, str(AUDIT))
from current_toroidal_energy import current_shell_pairings  # noqa: E402


def main():
    """Compare the unchanged current space under independent rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--radii", type=float, nargs="+", required=True)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--moment-order", type=int, required=True)
    parser.add_argument(
        "--all-currents",
        action="store_true",
        help="Check every current coordinate; save full forms separately.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite current-energy evidence.")
    if any(not INNER < r < OUTER for r in args.radii):
        parser.error("Choose strictly interior spheres.")
    report_path = args.sources.with_suffix(".json")
    report = json.loads(report_path.read_text())
    trial_path = Path(report["options"]["reference"])
    geometry_path = Path(report["options"]["geometry"])
    for path, expected in (
        (args.sources, report["sha256"]),
        (trial_path, report["provenance"][str(trial_path)]),
        (geometry_path, report["provenance"][str(geometry_path)]),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                parser.error(f"Changed physical input: {path}")
    with np.load(trial_path) as trial, np.load(args.sources) as source:
        count = source["coordinates"].shape[1]
        regular_count = trial["current_amplitudes"].shape[1]
        current = trial["reference_state"][-count:]
        fields = np.zeros((count, 2))
        fields[:regular_count, 0] = current[:regular_count]
        fields[regular_count:, 1] = current[regular_count:]
        reference_fields = fields
        if args.all_currents:
            fields = np.eye(count)
        regular = source["coordinates"] @ fields
        logarithmic = source["closed_log_coordinates"] @ fields
        coefficients = source["coefficients"] @ fields
        degree = int(source["degree"])
        min_degree = int(source["min_degree"])
        p, m = int(source["current_degree"]), int(source["current_longitude_degree"])
    basis = SHBasis(degree, degree, min_degree=min_degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    geometry = load_tube_geometry(geometry_path)
    started, rows = perf_counter(), []
    for radius in args.radii:
        t = np.sqrt(OUTER - radius)
        interpolated = chebval(2 * t / np.sqrt(OUTER - INNER) - 1, coefficients)
        interpolated /= np.array([1, t, t])[:, None, None]
        moments = shell_current_moments(
            geometry,
            basis,
            radius,
            radial_degree=p,
            longitude_degree=m,
            coordinates=regular,
            closed_log_coordinates=logarithmic,
            order=args.moment_order,
            longitudes=args.longitudes,
        )
        factor = radius**4 * 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
        partial = moments[0].T @ (factor[:, None] * moments[0])
        reported_partial = (
            reference_fields.T @ partial @ reference_fields if args.all_currents else partial
        )
        row = dict(
            radius=radius,
            harmonic_degree=degree,
            harmonic_partial_gram=reported_partial.tolist(),
            relative_interpolation_difference_by_component=[
                float(np.linalg.norm(a - b) / np.linalg.norm(b))
                for a, b in zip(interpolated, moments, strict=True)
            ],
            rules=[],
        )
        for order in args.orders:
            pairs, flux = current_shell_pairings(
                geometry,
                radius,
                regular,
                radial_degree=p,
                longitude_degree=m,
                closed_log_amplitudes=logarithmic,
                order=order,
                longitudes=args.longitudes,
            )
            gram = pairs.sum((0, 1))
            reported_pairs = (
                np.einsum(
                    "ai,uvab,bj->uvij", reference_fields, pairs, reference_fields, optimize=True
                )
                if args.all_currents
                else pairs
            )
            reported_gram = reported_pairs.sum((0, 1))
            row["rules"].append(
                dict(
                    order=order,
                    gram=reported_gram.tolist(),
                    volume_sheet_pairings=reported_pairs.tolist(),
                    current_flux=flux.tolist(),
                    relative_reciprocity=float(
                        np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)
                    ),
                    toroidal_reference_energy_per_radius=float(reported_gram.sum()),
                )
            )
            if args.all_currents:
                directory = args.output.with_suffix(".parts")
                directory.mkdir(exist_ok=True)
                matrix = directory / f"sphere-{radius:g}-q{order}.npz"
                if matrix.exists():
                    parser.error(f"Refusing to overwrite {matrix}.")
                np.savez_compressed(
                    matrix,
                    source_pairings=pairs,
                    current_flux=flux,
                    current_coordinates=regular,
                    closed_log_coordinates=logarithmic,
                )
                with matrix.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                row["rules"][-1].update(
                    matrix_path=str(matrix),
                    matrix_sha256=digest,
                    matrix_domain="one sphere per radial interval",
                    current_coordinates=count,
                    nonpositive_diagonal_count=int(np.count_nonzero(np.diag(gram) <= 0)),
                )
            print(
                "Current-energy sphere",
                radius,
                "order",
                order,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
        rows.append(row)
    paths = [
        args.sources,
        report_path,
        trial_path,
        geometry_path,
        Path(__file__),
        AUDIT / "current_toroidal_energy.py",
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        field_order=["regular reference FACs and sheets", "logarithmic reference FACs"],
        matrix_field_order=(
            "all saved current coordinates" if args.all_currents else "reference fields"
        ),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=rows,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
