"""Integrate separating-sheet toroidal energy without a harmonic tail.

The spherical inverse-Laplacian Green function is known analytically.
Its periodic logarithmic singularity is integrated by the existing
curve rule. Observe the same sheets with finite harmonics independently.
Their energy difference adds ONLY the sheet toroidal field above that
harmonic cutoff, orthogonal to every retained field. Volume--volume,
volume--sheet, poloidal, potential and lower-ball terms remain and need
their own convergence checks. No cross term is removed or fitted.

Parts need not have individually balanced current; the common mean-free
Green function defines their linear decomposition. The saved complete
volume-plus-sheet current remains balanced. This is not a new solve or
a complete time-dependent magnetic-energy operator.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.toroidal_energy import sheet_current_curves, sheet_toroidal_pairings
from kompe import SHBasis
from magnetic_fields import read_arrays
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Preserve complete and finite-band source pairings separately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--source-radial-orders", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    geometry_path = Path(report["geometry"])
    provenance[str(geometry_path)] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        parser.error("Changed physical geometry.")
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    if min(args.degrees) < 1 or args.radial_order < 1 or args.longitudes <= 2 * current.cap[1]:
        parser.error("Use positive orders and resolve every saved sheet mode.")
    maps = current.coordinates()
    alpha = maps["regular"] @ saved["amplitudes"][:, None]
    width = 2 * maps["m"] + 1
    sheets = alpha[-2 * width :].reshape(2, width, 1)
    harmonics = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
    ell = np.asarray(harmonics.n)
    metric = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    v = np.arange(args.longitudes) * 2 * np.pi / args.longitudes
    dv = 2 * np.pi / args.longitudes
    z, w = roots_legendre(args.radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    full, finite = [], []
    paths = [Path(__file__), Path(CurrentBasis.__init__.__code__.co_filename)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (sheet_toroidal_pairings, source_pairings, load_tube_geometry)
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for i, radius in enumerate(radii):
        directions, tangent, density = sheet_current_curves(
            geometry["cap"], radius, v, sheets, longitude_degree=maps["m"]
        )
        pairings = sheet_toroidal_pairings(directions, tangent, density)[..., 0, 0]
        moments = sum(
            source_pairings(directions[leg], harmonics, dv * density[leg], method="ducc")[:, 0]
            for leg in (0, 1)
        )
        full.append(pairings)
        finite.append([np.sum(metric[ell <= n] * moments[ell <= n] ** 2) for n in args.degrees])
        if (i + 1) % 16 == 0:
            print(
                "Sheet energy sphere", i + 1, "/", len(radii), perf_counter() - started, flush=True
            )
    full, finite = np.asarray(full), np.asarray(finite)
    complete = np.einsum("r,rij->ij", weights, full)
    truncated = weights @ finite
    interpolated = []
    norm = 4 * np.pi / (2 * ell + 1)
    for radial_order in args.source_radial_orders:
        if radial_order < 1:
            raise ValueError("Source interpolation orders must be positive.")
        phase = np.pi * (np.arange(radial_order) + 0.5) / radial_order
        source_t = np.sqrt(OUTER - INNER) * (1 + np.cos(phase)) / 2
        samples = []
        for radius in OUTER - source_t**2:
            directions, _, density = sheet_current_curves(
                geometry["cap"], radius, v, sheets, longitude_degree=maps["m"]
            )
            moment = sum(
                source_pairings(directions[leg], harmonics, dv * density[leg], method="ducc")[:, 0]
                for leg in (0, 1)
            )
            samples.append(moment / (radius**2 * norm))
        coefficients = dct(np.asarray(samples), type=2, axis=0) / radial_order
        coefficients[0] /= 2
        # The retained magnetic observer interpolates jr in exactly
        # this square-root radial coordinate. Check that error apart
        # from the true, strictly above-cutoff sheet field added here.
        jr = chebvander(z, radial_order - 1) @ coefficients
        modal = np.einsum("r,rk,k->k", weights * radii**4, jr**2, norm / (ell * (ell + 1)))
        energy = np.array([modal[ell <= n].sum() for n in args.degrees])
        interpolated.append(
            dict(
                source_radial_order=radial_order,
                energy=energy.tolist(),
                difference_from_direct=(energy - truncated).tolist(),
            )
        )
    for name, digest in provenance.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed sheet-energy input: " + name)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        radii=radii,
        weights=weights,
        directed_pairings=full,
        finite_energy=finite,
        degrees=args.degrees,
    )
    result = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        state_sha256=report["sha256"],
        provenance=provenance,
        complete_directed_pairings=complete.tolist(),
        complete_sheet_toroidal=float(complete.sum()),
        finite_sheet_toroidal=truncated.tolist(),
        missing_sheet_toroidal=(complete.sum() - truncated).tolist(),
        retained_radial_interpolation=interpolated,
        relative_reciprocity_error=float(
            np.linalg.norm(complete - complete.T) / np.linalg.norm(complete)
        ),
        full_model_accepted=False,
        elapsed_seconds=perf_counter() - started,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed sheet energy", complete.tolist(), truncated.tolist(), flush=True)


if __name__ == "__main__":
    main()
