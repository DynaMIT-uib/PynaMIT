"""Prepare toroidal sheet-tail energy for EVERY sheet coordinate.

The complete inverse-Laplacian Green form minus its own finite harmonic
form gives the above-cutoff sheet energy. This is a magnetic field
enrichment, not a fitted stabilizer. The form composes with the physical
sheet-amplitude map, including the balanced full current coordinates.
All retained volume/sheet cross terms remain in the harmonic form.
Unretained volume fields and their cross terms need convergence checks.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.toroidal_energy import sheet_current_curves, sheet_toroidal_pairings
from magnetic_fields import read_arrays
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Integrate full and retained forms without unit volume FACs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    geometry_path = Path(report["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if geometry_hash != report["provenance"][str(geometry_path)]:
        parser.error("Changed physical geometry.")
    provenance[str(geometry_path)] = geometry_hash
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    order, width = current.cap[1], 2 * current.cap[1] + 1
    if min(args.degree, args.radial_order) < 1 or args.longitudes <= 2 * max(order, args.degree):
        parser.error("Use positive orders and resolve the sheet and harmonic longitude modes.")
    for path in (
        Path(__file__),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path(sheet_current_curves.__code__.co_filename),
        Path(load_tube_geometry.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    columns = np.eye(2 * width).reshape(2, width, 2 * width)
    primitive = current.embedding @ saved["amplitudes"]
    amplitudes = np.concatenate([primitive[current.slices[f"sheet{leg}"]] for leg in (0, 1)])
    v = 2 * np.pi * np.arange(args.longitudes) / args.longitudes
    z, w = roots_legendre(args.radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    complete = np.zeros((2 * width, 2 * width))
    retained = np.zeros_like(complete)
    for i, (radius, weight) in enumerate(zip(radii, weights, strict=True)):
        directions, tangents, density = sheet_current_curves(
            geometry["cap"], radius, v, columns, longitude_degree=order
        )
        complete += weight * sheet_toroidal_pairings(directions, tangents, density).sum(
            axis=(0, 1)
        )
        retained += weight * sheet_toroidal_pairings(
            directions, tangents, density, harmonic_degree=args.degree
        ).sum(axis=(0, 1))
        if (i + 1) % 8 == 0:
            print(
                "Prepared sheet form", i + 1, "/", len(radii), perf_counter() - started, flush=True
            )
    tail = complete - retained
    # Inspect the raw form. Never symmetrize it, clip its eigenvalues
    # or discard a sheet direction to manufacture positive energy.
    eigenvalues = np.linalg.eigvals(tail)
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed sheet-form input: " + path)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        complete=complete,
        retained=retained,
        tail=tail,
        saved_amplitudes=amplitudes,
        eigenvalues=eigenvalues,
    )
    result = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        state_sha256=report["sha256"],
        geometry_sha256=geometry_hash,
        provenance=provenance,
        sheet_coordinates=2 * width,
        sheet_longitude_order=order,
        saved_state_energy={
            name: float(amplitudes @ matrix @ amplitudes)
            for name, matrix in (("complete", complete), ("retained", retained), ("tail", tail))
        },
        relative_reciprocity_error=float(np.linalg.norm(tail - tail.T) / np.linalg.norm(tail)),
        minimum_tail_eigenvalue=float(eigenvalues.real.min()),
        maximum_tail_eigenvalue=float(eigenvalues.real.max()),
        maximum_imaginary_eigenvalue=float(abs(eigenvalues.imag).max()),
        stored_form_bytes=tail.nbytes,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved-state sheet energies", result["saved_state_energy"], flush=True)
    print("Raw tail eigenvalues", eigenvalues.real.min(), eigenvalues.real.max(), flush=True)


if __name__ == "__main__":
    main()
