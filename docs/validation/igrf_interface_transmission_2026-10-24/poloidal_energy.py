"""Assemble poloidal current energy from the exact saved current trial.

Disjoint spherical-harmonic bands add by orthogonality. No current
coordinate is removed. This provides the free particular field's
gap-plus-lower-ball energy and boundary traces for potential cross
terms. With --toroidal-report, add the complete source-space toroidal
form from the SAME trial and geometry, including every cross pairing.
This completes the particular current field, not potential energy or
a trajectory. Harmonic, source, radial and Green quadrature convergence
remain independent numerical checks.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import poloidal_current_energy
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebval
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Prepare independent band forms, not a surrogate full energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--green-order", type=int, required=True)
    parser.add_argument(
        "--reference-current-field",
        type=Path,
        help="Measure new disjoint bands against a saved complete particular-current energy.",
    )
    parser.add_argument("--check-radii", type=float, nargs="+")
    parser.add_argument(
        "--check-source-order",
        type=int,
        help="Independent direct source rule at --check-radii, separate from interpolation.",
    )
    parser.add_argument(
        "--toroidal-report", type=Path, help="Full-current gap report with exactly one rule"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference_current_field is not None and args.toroidal_report is not None:
        parser.error("Choose a band-increment check or a complete toroidal/poloidal assembly.")
    if (args.check_radii is None) != (args.check_source_order is None):
        parser.error("Specify both --check-radii and --check-source-order.")
    if args.check_radii is not None and (
        args.check_source_order < 1 or any(not INNER < r < OUTER for r in args.check_radii)
    ):
        parser.error("Source checks require a positive rule and strictly interior radii.")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite poloidal-energy evidence.")
    started, forms, traces, degrees, rows = perf_counter(), [], [], [], []
    coordinates = closed_log = reference_hash = geometry_hash = field_amplitudes = None
    paths = [
        Path(__file__),
        Path("experiments/igrf/spectral_energy.py"),
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
    ]
    for path in args.sources:
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
                parser.error(f"Changed volume sources: {path}")
        ref = report["provenance"][report["options"]["reference"]]
        geom = report["provenance"][report["options"]["geometry"]]
        with np.load(path) as source:
            if coordinates is None:
                coordinates, closed_log = source["coordinates"], source["closed_log_coordinates"]
                field_amplitudes = source.get("field_amplitudes")
                reference_hash, geometry_hash = ref, geom
            elif (
                ref != reference_hash
                or geom != geometry_hash
                or not np.array_equal(coordinates, source["coordinates"])
                or not np.array_equal(closed_log, source["closed_log_coordinates"])
                or not np.array_equal(field_amplitudes, source.get("field_amplitudes"))
            ):
                parser.error("Current bands must use identical trials and geometry.")
            lo, hi = int(source["min_degree"]), int(source["degree"])
            source_current_degree = int(source["current_degree"])
            source_longitude_degree = int(source["current_longitude_degree"])
            if any(not (hi < old_lo or lo > old_hi) for old_lo, old_hi in degrees):
                parser.error("Current bands overlap.")
            basis = SHBasis(hi, hi, min_degree=lo, legendre_method="scipy")
            currents = dict(
                basis=basis,
                coefficients=source["coefficients"],
                source="independent-segments",
                current_field="free",
            )
        gram, boundary = poloidal_current_energy(
            basis.n,
            currents["coefficients"][:, 2],
            source=currents["source"],
            radial_order=args.radial_order,
            green_order=args.green_order,
        )
        forms.append(gram)
        traces.append(boundary)
        degrees.append((lo, hi))
        checks = []
        if args.check_radii is not None:
            geometry_path = Path(report["options"]["geometry"])
            with geometry_path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != geometry_hash:
                    parser.error("Changed source geometry.")
            geometry = load_tube_geometry(geometry_path)
            paths += [
                geometry_path,
                Path("scripts/tools/check_igrf_spectral_energy.py"),
                Path("scripts/tools/check_igrf_tube_field.py"),
            ]
            for radius in args.check_radii:
                t = np.sqrt(OUTER - radius)
                interpolated = chebval(
                    2 * t / np.sqrt(OUTER - INNER) - 1, currents["coefficients"]
                )
                interpolated /= np.array([1, t, t])[:, None, None]
                direct = []
                for order in (report["options"]["source_order"], args.check_source_order):
                    direct.append(
                        shell_current_moments(
                            geometry,
                            basis,
                            radius,
                            radial_degree=source_current_degree,
                            longitude_degree=source_longitude_degree,
                            coordinates=coordinates,
                            closed_log_coordinates=closed_log,
                            order=order,
                            longitudes=report["options"]["longitudes"],
                        )
                    )
                scale = np.linalg.norm(direct[-1], axis=1)
                if np.any(scale == 0):
                    parser.error("A zero component needs an absolute, not relative, source check.")
                checks.append(
                    dict(
                        radius=radius,
                        component_order=["jr", "jcf", "jdf"],
                        relative_interpolation_error=(
                            np.linalg.norm(interpolated - direct[-1], axis=1) / scale
                        ).tolist(),
                        relative_source_order_change=(
                            np.linalg.norm(direct[0] - direct[-1], axis=1) / scale
                        ).tolist(),
                    )
                )
                print("Independent current moments", lo, hi, radius, flush=True)
        rows.append(
            dict(
                min_degree=lo,
                degree=hi,
                matrix_norm=float(np.linalg.norm(gram)),
                reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
                source_checks=checks,
            )
        )
        paths.extend((path, path.with_suffix(".json")))
        print(
            "Poloidal energy band",
            lo,
            hi,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    saved = dict(
        current_poloidal_energy=np.sum(forms, axis=0),
        current_coordinates=coordinates,
        closed_log_coordinates=closed_log,
        bands=np.asarray(degrees),
    )
    if field_amplitudes is not None:
        saved["field_amplitudes"] = field_amplitudes
    for i, (form, boundary) in enumerate(zip(forms, traces, strict=True)):
        saved[f"band_{i}_energy"] = form
        saved[f"band_{i}_boundary"] = boundary
    combined = None
    increment = None
    if args.reference_current_field is not None:
        reference_report = json.loads(
            args.reference_current_field.with_suffix(".json").read_text()
        )
        with args.reference_current_field.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != reference_report["sha256"]:
                parser.error("Changed reference current energy.")
        if (reference_hash, geometry_hash) != (
            reference_report["reference_sha256"],
            reference_report["geometry_sha256"],
        ):
            parser.error("New bands and reference current energy must share trial and geometry.")
        with np.load(args.reference_current_field) as reference:
            amplitudes = (
                np.eye(len(reference["current_energy"]))
                if field_amplitudes is None
                else field_amplitudes
            )
            if not (
                np.array_equal(reference["current_coordinates"] @ amplitudes, coordinates)
                and np.array_equal(reference["closed_log_coordinates"] @ amplitudes, closed_log)
            ):
                parser.error("New bands and reference field maps differ.")
            if any(not (hi < a or lo > b) for lo, hi in degrees for a, b in reference["bands"]):
                parser.error("New bands overlap reference current energy.")
            baseline = amplitudes.T @ reference["current_energy"] @ amplitudes
        added = saved["current_poloidal_energy"]
        total = baseline + added
        scale = np.sqrt(np.diag(total)[:, None] * np.diag(total))
        saved.update(reference_current_energy=baseline, refined_current_energy=total)
        increment = dict(
            added_self_energy_fraction=(np.diag(added) / np.diag(total)).tolist(),
            maximum_self_energy_scaled_entry=float(np.max(abs(added / scale))),
            note="Retained-band increment on the saved fields, not an omitted-tail bound or a trajectory.",
        )
        paths += [args.reference_current_field, args.reference_current_field.with_suffix(".json")]
    if args.toroidal_report is not None:
        toroidal = json.loads(args.toroidal_report.read_text())
        if not toroidal["options"]["all_currents"] or len(toroidal["gap_results"]) != 1:
            parser.error(
                "Use a complete gap form for all currents and exactly one integration rule."
            )
        source_report = json.loads(
            Path(toroidal["options"]["sources"]).with_suffix(".json").read_text()
        )
        for key, expected in (("reference", reference_hash), ("geometry", geometry_hash)):
            path = source_report["options"][key]
            if toroidal["provenance"][path] != expected:
                parser.error("Toroidal and poloidal energy must use the same trial and geometry.")
        matrix = toroidal["gap_results"][0]
        path = Path(matrix["matrix_path"])
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != matrix["matrix_sha256"]:
                parser.error("Changed toroidal energy matrix.")
        with np.load(path) as source:
            if not (
                np.array_equal(source["current_coordinates"], coordinates)
                and np.array_equal(source["closed_log_coordinates"], closed_log)
            ):
                parser.error("Toroidal and poloidal current coordinate maps differ.")
            saved["current_toroidal_energy"] = source["current_toroidal_energy"]
        total = saved["current_energy"] = (
            saved["current_poloidal_energy"] + saved["current_toroidal_energy"]
        )
        diagonal = np.diag(total)
        if np.any(diagonal <= 0):
            parser.error("Nonpositive current self energy; no matrix repair is applied.")
        scale = np.sqrt(diagonal[:, None] * diagonal)
        # Symmetric part is for this diagnostic only; retain the raw
        # directed source form in the saved matrix and subsequent solve.
        spectrum = np.linalg.eigvalsh((total + total.T) / (2 * scale))
        combined = dict(
            relative_reciprocity=float(np.linalg.norm(total - total.T) / np.linalg.norm(total)),
            scaled_symmetric_eigenvalue_range=[float(spectrum[0]), float(spectrum[-1])],
            last_poloidal_band_maximum_fraction_of_current_self_energy=float(
                np.max(np.diag(forms[-1]) / diagonal)
            ),
            note="Positive eigenvalues do not establish quadrature accuracy or full-model acceptance.",
        )
        paths += [
            args.toroidal_report,
            path,
            Path(toroidal["options"]["sources"]).with_suffix(".json"),
        ]
    np.savez_compressed(args.output, **saved)
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={
            k: (
                [str(x) for x in v]
                if isinstance(v, list)
                else str(v)
                if isinstance(v, Path)
                else v
            )
            for k, v in vars(args).items()
        },
        rows=rows,
        sha256=digest,
        provenance=provenance,
        reference_sha256=reference_hash,
        geometry_sha256=geometry_hash,
        combined_current_field=combined,
        current_band_increment=increment,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
