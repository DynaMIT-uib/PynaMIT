"""Check the DF radial interpolant against fresh physical currents.

Observe the same FACs and separating sheets at radii that were not
interpolation nodes. Refine source quadrature independently. These
finite-band current-moment errors do not measure a distributional
sheet's pointwise norm or certify Faraday, energy or dynamics.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from kompe import SHBasis
from lower_work_fields import digest
from magnetic_fields import read_arrays
from scipy.sparse import csc_array
from scripts.tools.check_igrf_current_reconstruction import factored_current
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Separate radial aliasing from integration of that interpolant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.17, 0.51, 0.89, 0.997])
    parser.add_argument("--source-order", type=int, default=512)
    parser.add_argument("--longitudes", type=int, default=1280)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve existing evidence; use a fresh output.")
    if min(args.degrees) < 1 or min(args.fractions) <= 0 or max(args.fractions) >= 1:
        parser.error("Use positive harmonic degrees and strictly interior radii.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.expansion.with_suffix(".npz"), provenance)
    coefficients_path = Path(report["df_coefficients_path"])
    if digest(coefficients_path) != report["df_coefficients_sha256"]:
        raise ValueError("Changed radial expansion.")
    coefficients = np.load(coefficients_path, mmap_mode="r")
    degrees, amplitudes = saved["degrees"], saved["amplitudes"]
    if max(args.degrees) > max(degrees):
        parser.error("The saved source must contain every requested harmonic band.")
    if coefficients.shape != (
        report["options"]["radial_order"],
        len(degrees),
        amplitudes.shape[1],
    ):
        raise ValueError("The current expansion and coordinates have different shapes.")
    for path, expected in report["provenance"].items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed physical input or source calculation: " + path)
    reference_path = Path(report["options"]["reference"])
    reference = json.loads(reference_path.read_text())
    state_path = Path(reference["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    if digest(geometry_path) != state["provenance"][str(geometry_path)]:
        raise ValueError("Changed physical geometry.")
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    if args.longitudes <= 2 * (max(args.degrees) + max(current.closed[1], current.cap[1])):
        parser.error("Resolve current and observer longitude bandwidths.")
    maps = current.coordinates()
    maps = dict(
        maps,
        **{
            key: csc_array(maps[key] @ amplitudes) for key in ("regular", "logarithmic", "lifting")
        },
    )
    basis = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    keep = degrees <= max(args.degrees)
    np.testing.assert_array_equal(degrees[keep], ell)
    # Preserve the disk-backed expansion when the complete band is
    # requested. A smaller explicitly requested band is a copy.
    df = coefficients if np.all(keep) else coefficients[:, keep]
    paths = [
        Path(__file__),
        Path(shell_current_operator.__code__.co_filename),
        Path(factored_current.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        coefficients_path,
        reference_path,
        state_path,
        geometry_path,
    ]
    provenance.update({str(path): digest(path) for path in paths})
    parts.mkdir()
    rows, checkpoints = [], {}
    metric = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    for index, fraction in enumerate(args.fractions):
        radius = INNER + fraction * (OUTER - INNER)
        shell, _ = shell_current_operator(
            geometry,
            basis,
            radius,
            maps,
            order=args.source_order,
            longitudes=args.longitudes,
            method="ducc",
        )
        source = np.sqrt(OUTER - radius) * shell(np.eye(amplitudes.shape[1]))[2]
        represented = factored_current(
            dict(coefficients=df, source="independent-segments"), radius
        )
        difference = represented - source
        path = parts / f"source-{index:02d}.npz"
        np.savez_compressed(path, factored_df=source, degrees=ell, radius=radius)
        checkpoints[str(path)] = digest(path)
        for degree in args.degrees:
            selected = ell <= degree
            measure = metric[selected, None]
            error = difference[selected].T @ (measure * difference[selected])
            reference_gram = source[selected].T @ (measure * source[selected])
            norms, errors = np.sqrt(np.diag(reference_gram)), np.sqrt(np.diag(error))
            rows.append(
                dict(
                    radius=radius,
                    degree=degree,
                    error_gram=error.tolist(),
                    reference_gram=reference_gram.tolist(),
                    relative_errors=[
                        None if norm == 0 else float(err / norm)
                        for err, norm in zip(errors, norms, strict=True)
                    ],
                )
            )
        print("Independent DF radius", radius, "seconds", perf_counter() - started, flush=True)
        del shell
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed audit input: " + path)
    result = dict(
        scope=__doc__,
        options={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        state_sha256=report["state_sha256"],
        probes=report["probes"],
        rows=rows,
        checkpoints=checkpoints,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
