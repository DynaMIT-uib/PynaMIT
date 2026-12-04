"""Refine only the smooth harmonic cross terms of a Green-energy trial.

Reuse the expensive singular remainder Gram unchanged. Reintegrate the
ordinary scalar/harmonic moments, then reassemble their two cross terms.
No equation residual is used, and no row is imposed or fitted. This is
the same bilinear form with independently controlled smooth quadrature.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import energy_check
from surface_energy import lower_remainder_moments


def replace_harmonic_moments(gram, polynomial, degrees, active, moments):
    """Replace measured cross terms, preserving the remainder Gram.

    The first len(degrees) fields are an invertible native harmonic
    basis with zero remainder. Their rows determine the old moments
    exactly by the decomposition H(p+r), independently of evolution.
    """
    ell = np.asarray(degrees)
    multiplier = ell * (ell + 1) / (INNER * (2 * ell + 1))
    norm = INNER**2 * 4 * np.pi / (2 * ell + 1)
    old = np.linalg.solve(polynomial[:, : len(ell)].T, gram[: len(ell), active])
    old = old / multiplier[:, None] - norm[:, None] * polynomial[:, active]
    cross = polynomial.T @ (multiplier[:, None] * (moments - old))
    result = gram.copy()
    result[:, active] += cross
    result[active, :] += cross.T
    return result, old


def main():
    """Refine smooth quadrature; reuse the singular integral."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite an experiment.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("Changed history.")
    if report.get("lower_energy_representation") != "surface-green":
        parser.error("Supply a complete lower Green assembly.")
    h = dict(np.load(args.history))
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    source_path = Path(steady["options"]["lower"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady trial.")
    for path in (geometry_path, source_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed physical input: {path}")
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        geometry_path,
        source_path,
        Path(__file__),
        Path(__file__).with_name("surface_energy.py"),
        Path(__file__).with_name("steady_geometry.py"),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    with np.load(source_path) as source:
        moments = lower_remainder_moments(
            h, geometry, source, order=args.order, longitudes=args.longitudes
        )
    degree = int(h["trial_lower_potential_degree"])
    ell = np.asarray(SHBasis(degree, degree).n)
    full_degrees = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
    polynomial = h["lower_jump"][full_degrees <= degree]
    lc = int(h["trial_upper_interface_start"])
    first = lc + len(h["trial_upper_potential_coordinates"])
    active = np.r_[np.arange(len(ell), lc), first + np.arange(h["coordinates"].shape[1])]
    gram, old = replace_harmonic_moments(
        h["lower_free_space_gram"], polynomial, ell, active, moments
    )
    h["H"] = h["H"] + gram - h["lower_free_space_gram"]
    h["lower_free_space_gram"] = gram
    h["lower_remainder_moments"] = moments
    resolution = energy_resolution(h["H"])
    print("Refined smooth moments", args.order, resolution, flush=True)
    result = dict(
        report,
        scope=__doc__,
        full_model_accepted=False,
        independent_dynamic_boundary_validation=False,
        energy_resolution=resolution,
        smooth_moment_options={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        moment_change_norm=float(np.linalg.norm(moments - old)),
        provenance=report["provenance"] | provenance,
        solved=False,
    )
    result.pop("algebraic_energy", None)
    if resolution["numerically_resolved"]:
        rhs = np.linalg.solve(h["H"], -np.column_stack((h["D"], h["f"])))
        h["state"], h["rate"] = trajectory(
            dict(H=h["H"], A=rhs[:, :-1], forcing=rhs[:, -1]), h["times"]
        )
        result["algebraic_energy"] = energy_check(h, h["state"], h["rate"], h["times"])
        result["solved"] = True
        np.savez_compressed(destination, **h)
    else:
        np.savez_compressed(
            destination, H=h["H"], lower_free_space_gram=gram, lower_remainder_moments=moments
        )
    result["sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
