"""Re-solve with current-continuity derivatives and their exact energy.

The saved source integrals supply both jr and jcf. Solenoidality gives
r*djr/dr + 2*jr = l(l+1)*jcf, so these are independent value/derivative
data for the same radial current. Hermite interpolation uses both.
No FAC coordinate, sheet, boundary law or source integral is changed.

Only bdf=-r*jr/[l(l+1)] changes. Toroidal harmonics are orthogonal to
every potential and poloidal field, so the complete energy correction
is the difference of their toroidal Gram forms. No potential cross term
or lower-ball term changes. This is not a positive diagonal penalty;
the difference can have either sign. Validate the re-solved trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial import chebyshev as cheb
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import continuity_radial_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import energy_check


def continuity_energy_correction(coefficients, degrees):
    """Integrate the change in toroidal energy, including all pairs.

    With N source nodes the Hermite jr has degree 2N-1 in
    t=sqrt(R-r). Its energy integrand is 2*t*r**4*jr_i*jr_j,
    of degree at most 4N+7. Thus 2N+4 Gauss nodes integrate it
    exactly up to roundoff. Angular orthogonality supplies ||Y||²/Nl,
    where Nl=l(l+1). Small harmonic batches bound temporary storage.
    """
    count = len(coefficients)
    z, w = roots_legendre(2 * count + 4)
    span = np.sqrt(OUTER - INNER)
    t = span * (z + 1) / 2
    r = OUTER - t**2
    V = cheb.chebvander(z, 2 * count - 1)
    weight = np.sqrt(span * t * w * r**4)
    V *= weight[:, None]
    ell = np.asarray(degrees)
    norm = 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
    result = np.zeros((coefficients.shape[-1], coefficients.shape[-1]))
    for start in range(0, len(ell), 128):
        selected = slice(start, start + 128)
        original = coefficients[:, :, selected]
        refined = continuity_radial_coefficients(original, ell[selected])
        difference, total = refined[:, 0].copy(), refined[:, 0].copy()
        difference[:count] -= original[:, 0]
        total[:count] += original[:, 0]
        # Delta Gram = sym[(new-old).T @ (new+old)]. This avoids
        # subtracting nearly equal energies and uses one product.
        difference = np.einsum("qt,tkm->qkm", V, difference, optimize=True)
        total = np.einsum("qt,tkm->qkm", V, total, optimize=True)
        difference *= np.sqrt(norm[selected])[None, :, None]
        total *= np.sqrt(norm[selected])[None, :, None]
        pairing = difference.reshape(-1, difference.shape[-1]).T @ total.reshape(
            -1, total.shape[-1]
        )
        result += (pairing + pairing.T) / 2
    return result


def main():
    """Retain all physical coordinates and evolve the corrected form."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a trajectory.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
            parser.error("History differs from its recorded hash.")
    if report.get("radial_current_interpolation"):
        parser.error("The history already includes a radial-current refinement.")
    h = dict(np.load(args.history))
    provenance = dict(report["provenance"])
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
    ]
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    source_paths = [Path(report["options"]["sources"])] + [
        Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])
    ]
    correction = np.zeros_like(h["current_energy"])
    covered = np.zeros(int(h["energy_degree"]) + 1, dtype=bool)
    coordinates = None
    for path in source_paths:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != provenance[str(path)]:
                parser.error(f"Changed current sources: {path}")
        with np.load(path) as data:
            lo = int(data["min_degree"]) if "min_degree" in data else 1
            hi = int(data["degree"])
            stop = min(hi, int(h["energy_degree"]))
            if np.any(covered[lo : stop + 1]):
                parser.error("Current integration bands overlap.")
            covered[lo : stop + 1] = True
            if coordinates is None:
                coordinates = data["coordinates"]
            else:
                np.testing.assert_array_equal(data["coordinates"], coordinates)
            ell = np.asarray(SHBasis(hi, hi, min_degree=lo).n)
            selected = ell <= stop
            correction += continuity_energy_correction(
                data["coefficients"][:, :, selected], ell[selected]
            )
        print("Integrated continuity energy", lo, stop, flush=True)
    if not np.all(covered[1:]):
        parser.error("Current integration bands leave missing harmonics.")
    relative_change = float(np.linalg.norm(correction) / np.linalg.norm(h["H"]))
    h["H"][-len(correction) :, -len(correction) :] += correction
    h["current_energy"] += correction
    resolution = energy_resolution(h["H"])
    if not resolution["numerically_resolved"]:
        raise ArithmeticError(f"Energy cannot resolve retained coordinates: {resolution}")
    rhs = np.linalg.solve(h["H"], -np.column_stack((h["D"], h["f"])))
    h["state"], h["rate"] = trajectory(
        dict(H=h["H"], A=rhs[:, :-1], forcing=rhs[:, -1]), h["times"]
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **h)
    with args.output.with_suffix(".npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(
        scope=__doc__,
        full_model_accepted=False,
        sha256=digest,
        energy_resolution=resolution,
        algebraic_energy=energy_check(h, h["state"], h["rate"], h["times"]),
        independent_dynamic_boundary_validation=False,
        previous_history=str(args.history),
        radial_current_interpolation="continuity-hermite",
        relative_energy_matrix_change=relative_change,
        provenance=provenance,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved continuity-consistent trajectory", args.output, flush=True)


if __name__ == "__main__":
    main()
