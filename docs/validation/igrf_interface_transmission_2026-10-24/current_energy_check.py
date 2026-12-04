"""Check all current families before assembling a coupled trajectory.

Contract the saved reference into regular and logarithmic FAC fields.
Keep both separately so every cross term can be inspected. Compare
direct source-space toroidal energies, harmonic partial sums and the
saved radial interpolation. This is not a total-energy or dynamic test.
Use --radial-order instead of --radii for the complete gap toroidal
integral. It retains the same current fields at every radius; neither
the poloidal field nor potential energy is included in that block.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.toroidal_energy import current_shell_pairings
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebval
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Compare the unchanged current space under independent rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument(
        "--state-key",
        choices=("reference_state", "steady"),
        default="reference_state",
        help="Saved state used for reported energy contractions; full unit forms are unchanged.",
    )
    domain = parser.add_mutually_exclusive_group(required=True)
    domain.add_argument("--radii", type=float, nargs="+")
    domain.add_argument("--radial-order", type=int, help="Integrate the full gap in sqrt(R-r).")
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--moment-order", type=int, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-currents",
        action="store_true",
        help="Check every current coordinate; save full forms separately.",
    )
    selection.add_argument(
        "--current-indices",
        type=int,
        nargs="+",
        help="Append these unit-current directions to the two reference fields.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite current-energy evidence.")
    if args.radial_order is not None:
        if args.radial_order < 1:
            parser.error("Radial quadrature order must be positive.")
        z, w = roots_legendre(args.radial_order)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    else:
        radii, weights = args.radii, np.ones(len(args.radii))
    if any(not INNER < r < OUTER for r in radii):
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
        if "field_amplitudes" in source:
            parser.error(
                "Use full-current source coordinates; select fields with --current-indices."
            )
        count = source["coordinates"].shape[1]
        regular_count = trial["current_amplitudes"].shape[1]
        current = trial[args.state_key][-count:]
        fields = np.zeros((count, 2))
        fields[:regular_count, 0] = current[:regular_count]
        fields[regular_count:, 1] = current[regular_count:]
        reference_fields = fields
        if args.all_currents:
            fields = np.eye(count)
        elif args.current_indices:
            if min(args.current_indices) < 0 or max(args.current_indices) >= count:
                parser.error("Current index outside the saved trial.")
            fields = np.column_stack((fields, np.eye(count)[:, args.current_indices]))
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
    integrated = (
        np.zeros((len(args.orders), 2, 2, fields.shape[1], fields.shape[1]))
        if args.radial_order is not None
        else None
    )
    for radius, weight in zip(radii, weights, strict=True):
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
            radial_weight=weight if args.radial_order is not None else None,
            harmonic_degree=degree,
            harmonic_partial_gram=reported_partial.tolist(),
            relative_interpolation_difference_by_component=[
                float(np.linalg.norm(a - b) / np.linalg.norm(b))
                for a, b in zip(interpolated, moments, strict=True)
            ],
            rules=[],
        )
        for index, order in enumerate(args.orders):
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
            if args.radial_order is not None:
                integrated[index] += weight * pairs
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
                    toroidal_reference_energy_per_radius=float(reported_gram[:2, :2].sum()),
                )
            )
            if args.all_currents or args.current_indices:
                directory = args.output.with_suffix(".parts")
                directory.mkdir(exist_ok=True)
                matrix = directory / f"sphere-{radius:.16g}-q{order}.npz"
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
                    current_coordinates=fields.shape[1],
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
    gap_results = []
    if args.radial_order is not None:
        directory = args.output.with_suffix(".parts")
        directory.mkdir(exist_ok=True)
        for order, pairs in zip(args.orders, integrated, strict=True):
            path = directory / f"gap-q{order}.npz"
            if path.exists():
                parser.error(f"Refusing to overwrite {path}.")
            gram = pairs.sum((0, 1))
            np.savez_compressed(
                path,
                current_toroidal_energy=gram,
                source_pairings=pairs,
                current_coordinates=regular,
                closed_log_coordinates=logarithmic,
                radii=radii,
                radial_weights=weights,
            )
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            gap_results.append(
                dict(
                    order=order,
                    matrix_path=str(path),
                    matrix_sha256=digest,
                    matrix_domain="complete gap toroidal energy, excluding potentials and poloidal field",
                    relative_reciprocity=float(
                        np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)
                    ),
                    reference_gram=(
                        reference_fields.T @ gram @ reference_fields if args.all_currents else gram
                    ).tolist(),
                )
            )
    paths = [
        args.sources,
        report_path,
        trial_path,
        geometry_path,
        Path(__file__),
        Path("experiments/igrf/toroidal_energy.py"),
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
        field_order=[
            f"regular {args.state_key} FACs and sheets",
            f"logarithmic {args.state_key} FACs",
        ]
        + [f"current {i}" for i in (args.current_indices or [])],
        matrix_field_order=(
            "all saved current coordinates" if args.all_currents else "selected current fields"
        ),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=rows,
        gap_results=gap_results,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
