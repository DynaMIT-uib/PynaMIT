"""Recover the exact toroidal form contained in a saved energy matrix.

For each retained harmonic, b_df=-r*j_r/[l(l+1)]. Its gap energy is
integral r^4*j_r_i*j_r_j dr times 4*pi/[(2*l+1)*l*(l+1)]. There is
no toroidal field in the regular lower ball and no cross energy with
potential or poloidal fields. Thus this is precisely the block to
SUBTRACT before inserting a complete source-space toroidal form.

The radial current is the saved polynomial, with its recorded
continuity-Hermite interpolation. Gaussian integration is exact for
that polynomial energy, up to floating-point error. No harmonic tail,
regularization or positivity repair is included. This preparation
does not change a trajectory or establish full-model validity.
"""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial import chebyshev as cheb
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import continuity_radial_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER


def toroidal_gram(coefficients, degrees, *, continuity):
    """Integrate every current pair without expanding all radial fields.

    Input axes are (Chebyshev coefficient, r/cf/df, harmonic, current).
    With P radial coefficients, j_r has degree P-1 in t=sqrt(R-r).
    Including dr and r^4 gives an integrand of degree 2P+7: P+4 Gauss
    nodes suffice. Continuity interpolation doubles P. Small harmonic
    batches bound memory even when ``coefficients`` is a disk array.
    """
    count = len(coefficients) * (2 if continuity else 1)
    z, w = roots_legendre(count + 4)
    span = np.sqrt(OUTER - INNER)
    t = span * (z + 1) / 2
    radius = OUTER - t**2
    V = cheb.chebvander(z, count - 1)
    V *= np.sqrt(span * t * w * radius**4)[:, None]
    ell = np.asarray(degrees)
    angular_norm = 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
    result = np.zeros((coefficients.shape[-1],) * 2)
    for start in range(0, len(ell), 64):
        selected = slice(start, start + 64)
        source = coefficients[:, :, selected]
        if continuity:
            source = continuity_radial_coefficients(source, ell[selected])
        jr = np.einsum("qt,tkm->qkm", V, source[:, 0], optimize=True)
        jr *= np.sqrt(angular_norm[selected])[None, :, None]
        values = jr.reshape(-1, jr.shape[-1])
        result += values.T @ values
    return result


def main():
    """Recover the saved toroidal form without changing its sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite retained-energy evidence.")
    started = time.monotonic()
    report_path = args.history.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Supply the unchanged saved trajectory.")
    interpolation = report.get("radial_current_interpolation")
    if interpolation not in (None, "continuity-hermite"):
        parser.error(f"Unsupported radial current interpolation: {interpolation}")
    with np.load(args.history) as h:
        degree = int(h["energy_degree"])
    bands = [
        (Path(report["options"]["sources"]), report["options"]["energy_order"]),
        *[
            (
                Path(path).with_suffix(".sources.npz"),
                json.loads(Path(path).read_text())["options"]["energy_order"],
            )
            for path in report.get("energy_bands", [])
        ],
    ]
    covered = np.zeros(degree + 1, dtype=bool)
    coordinates, grams, rows, provenance = None, [], [], {}
    for path, original_order in bands:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != report["provenance"][str(path)]:
            parser.error(f"Changed current source: {path}")
        provenance[str(path)] = actual
        with np.load(path) as data:
            lo = int(data["min_degree"]) if "min_degree" in data else 1
            hi = int(data["degree"])
            if hi > degree or np.any(covered[lo : hi + 1]):
                parser.error("Source bands must be disjoint and end at the saved cutoff.")
            covered[lo : hi + 1] = True
            if coordinates is None:
                coordinates = data["coordinates"]
            else:
                np.testing.assert_array_equal(coordinates, data["coordinates"])
        ell = np.asarray(SHBasis(hi, hi, min_degree=lo).n)
        # NPZ cannot memory-map a member. Decompress one band to an
        # owned temporary file, then integrate small harmonic slices.
        # This avoids keeping multi-GB current arrays in RAM while
        # independent boundary-energy jobs are running.
        with tempfile.TemporaryDirectory(prefix="pynamit-toroidal-") as directory:
            extracted = Path(directory) / "coefficients.npy"
            with zipfile.ZipFile(path) as archive, archive.open("coefficients.npy") as source:
                with extracted.open("wb") as target:
                    shutil.copyfileobj(source, target)
            coefficients = np.load(extracted, mmap_mode="r")
            if coefficients.shape[1:] != (3, len(ell), coordinates.shape[1]):
                parser.error("Source coefficients do not match their harmonics and currents.")
            # Before the exact Hermite correction, each original band
            # used this Gauss rule. Check that it was polynomial-exact
            # too, so the recovered form is the one actually stored.
            if original_order < len(coefficients) + 4:
                parser.error("Original toroidal quadrature was not polynomial-exact.")
            grams.append(toroidal_gram(coefficients, ell, continuity=bool(interpolation)))
            rows.append(
                dict(
                    degrees=[lo, hi],
                    source_order=len(coefficients),
                    original_energy_order=original_order,
                )
            )
            del coefficients
        print("Recovered retained toroidal band", lo, hi, flush=True)
    if not np.all(covered[1:]):
        parser.error("Source bands leave missing harmonics.")
    for path in (
        report_path,
        Path(__file__),
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
        Path("scripts/tools/check_igrf_currents.py"),
        *map(Path, report.get("energy_bands", [])),
    ):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez_compressed(
        destination,
        toroidal_gram=np.sum(grams, axis=0),
        band_grams=grams,
        current_coordinates=coordinates,
    )
    with destination.open("rb") as stream:
        matrix_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                options={k: str(v) for k, v in vars(args).items()},
                radial_current_interpolation=interpolation,
                bands=rows,
                matrix_path=str(destination),
                matrix_sha256=matrix_digest,
                provenance=provenance,
                elapsed_seconds=time.monotonic() - started,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
