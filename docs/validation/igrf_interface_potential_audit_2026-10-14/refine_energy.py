"""Re-solve the unchanged physical trial with complete energy bands.

Disjoint spherical harmonics are energy-orthogonal. Add their complete
Gram forms, including potential/current cross terms and the lower ball.
No penalty, mode removal or change of boundary work is permitted here.
The resulting trajectory still needs independent physical checks.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.scalar_sources import read_lower_scalar_sources
from kompe import SHBasis
from refine_radial_energy import continuity_energy_correction
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import energy_check


def main():
    """Refine energy integration and evolve the same driven model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--bands", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a trajectory.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    interpolation = report.get("radial_current_interpolation")
    if interpolation not in (None, "continuity-hermite"):
        parser.error(f"Unsupported radial current interpolation: {interpolation}")
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    h = dict(np.load(args.history))
    h.update(read_lower_scalar_sources(h))
    steady = json.loads(Path(report["options"]["steady"]).read_text())
    geometry_path = steady["options"]["geometry"]
    trial_keys = [
        k
        for k in h
        if k.startswith(("trial_", "lower_source_", "lower_current_", "lower_lifting_"))
    ] + ["D", "f", "coordinates", "lifting", "cap_coordinates"]
    base_degree = int(h["energy_degree"])
    records = [json.loads(p.read_text()) for p in args.bands]
    degree = base_degree
    provenance = dict(report["provenance"])
    for path, band in zip(args.bands, records, strict=True):
        lo, hi = band["options"]["degrees"]
        if lo != degree + 1 or hi < lo:
            parser.error("Bands must cover consecutive integration degrees.")
        # Energy bands depend on the physical trial, not its old mass
        # matrix or evolved amplitudes. Permit independently rebuilt
        # base energy only after comparing every trial array and load.
        reference = Path(band["options"]["history"])
        with reference.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != band["history_sha256"]:
                parser.error(f"Changed band reference: {reference}")
        if band["provenance"][geometry_path] != report["provenance"][geometry_path]:
            parser.error("Energy bands use a different physical geometry.")
        with np.load(reference) as data:
            lower_sources = read_lower_scalar_sources(data)
            for key in trial_keys:
                actual = lower_sources[key] if key in lower_sources else data[key]
                np.testing.assert_array_equal(actual, h[key], err_msg=f"Different trial: {key}")
        degree = hi
        for suffix, key in ((".npz", "sha256"), (".sources.npz", "source_sha256")):
            data_path = path.with_suffix(suffix)
            with data_path.open("rb") as stream:
                data_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if data_digest != band[key]:
                parser.error(f"Changed band input: {data_path}")
            provenance[str(data_path)] = data_digest
    ell = np.asarray(SHBasis(degree, degree).n)
    chi, U = np.zeros((len(ell), len(h["H"]))), np.zeros((len(ell), len(h["H"])))
    normal = np.zeros((2, len(ell), h["current_normal"].shape[-1]))
    chi[ell <= base_degree], U[ell <= base_degree] = h["lower_jump"], h["upper_trace"]
    normal[:, ell <= base_degree] = h["current_normal"]
    for path, band in zip(args.bands, records, strict=True):
        lo, hi = band["options"]["degrees"]
        selected = (ell >= lo) & (ell <= hi)
        with np.load(path.with_suffix(".npz")) as data:
            h["H"] += data["H"]
            h["current_energy"] += data["current_energy"]
            chi[selected], U[selected] = data["lower_jump"], data["upper_trace"]
            normal[:, selected] = data["current_normal"]
        if interpolation == "continuity-hermite":
            # Match the existing trajectory's radial current field in
            # the NEW band. Old bands already contain this correction.
            # Only its toroidal current-current energy changes; its
            # potential cross terms and normal traces are unchanged.
            with np.load(path.with_suffix(".sources.npz")) as source:
                band_ell = np.asarray(SHBasis(hi, hi, min_degree=lo).n)
                correction = continuity_energy_correction(source["coefficients"], band_ell)
            h["current_energy"] += correction
            h["H"][-len(correction) :, -len(correction) :] += correction
            print("Matched new band to continuity-Hermite currents", lo, hi, flush=True)
    h.update(lower_jump=chi, upper_trace=U, current_normal=normal, energy_degree=degree)
    resolution = energy_resolution(h["H"])
    if not resolution["numerically_resolved"]:
        raise ArithmeticError(f"Energy still cannot resolve retained coordinates: {resolution}")
    print("Complete energy-band rank check", resolution, flush=True)
    rhs = np.linalg.solve(h["H"], -np.column_stack((h["D"], h["f"])))
    h["state"], h["rate"] = trajectory(
        dict(H=h["H"], A=rhs[:, :-1], forcing=rhs[:, -1]), h["times"]
    )
    checks = energy_check(h, h["state"], h["rate"], h["times"])
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        *args.bands,
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("refine_radial_energy.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
        Path("experiments/igrf/scalar_sources.py"),
    ]
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez_compressed(args.output.with_suffix(".npz"), **h)
    with args.output.with_suffix(".npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(
        scope=__doc__,
        full_model_accepted=False,
        sha256=digest,
        previous_history=str(args.history),
        energy_resolution=resolution,
        algebraic_energy=checks,
        independent_dynamic_boundary_validation=False,
        energy_bands=report.get("energy_bands", []) + [str(p) for p in args.bands],
        provenance=provenance,
        refinement_options={
            k: str(v) if isinstance(v, Path) else [str(p) for p in v] if isinstance(v, list) else v
            for k, v in vars(args).items()
        },
    )
    report["options"]["degree"] = degree
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved energy-refined trajectory", args.output, flush=True)


if __name__ == "__main__":
    main()
