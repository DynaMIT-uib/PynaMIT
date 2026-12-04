"""Reuse the complete radial current map of one saved observation.

The same currents, geometry, angular rule, radial nodes and harmonics
must reproduce the saved volume coefficients. An independent current
direction checks the transpose. Fixed saved boundary potentials then
test the complete finite-band energy, including every cross term and
the lower ball. This is not yet the full-trial dynamic mass operator.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import radial_current_operator, shell_current_operator
from experiments.igrf.spectral_energy import harmonic_energy_operator, radial_energy_blocks
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Prepare once, then compare fields, transpose and energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magnetic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    if shutil.disk_usage(args.output.parent).free < 3 * 1024**3:
        parser.error("Keep at least 3 GiB free for results and working space.")
    provenance = {}
    observed, observation = read_arrays(args.magnetic.with_suffix(".npz"), provenance)
    options = observation["options"]
    state, report = read_arrays(Path(options["solve"]).with_suffix(".npz"), provenance)
    if report["sha256"] != observation["state_sha256"]:
        parser.error("Observation and solve must use the same state.")
    geometry_path = Path(report["geometry"])
    provenance[str(geometry_path)] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        parser.error("Changed physical geometry.")
    for path in (
        Path(__file__),
        Path(shell_current_operator.__code__.co_filename),
        Path(radial_energy_blocks.__code__.co_filename),
        Path(CurrentBasis.coordinates.__code__.co_filename),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    maps = current.coordinates()
    basis = SHBasis(options["degree"], options["degree"], legendre_method="scipy")
    nr = options["radial_order"]
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(nr) + 0.5) / nr)) / 2
    started = perf_counter()
    shells, sizes = [], []
    for index, radius in enumerate(OUTER - t**2):
        operator, size = shell_current_operator(
            geometry,
            basis,
            radius,
            maps,
            order=options["source_order"],
            longitudes=options["longitudes"],
            method="ducc",
        )
        shells.append(operator)
        sizes.append(size)
        print("Cached radial shell", index + 1, nr, perf_counter() - started, flush=True)
    current_map = radial_current_operator(shells)
    preparation = perf_counter() - started
    rng = np.random.default_rng(613)
    random = rng.normal(size=current.count)
    random *= np.linalg.norm(state["amplitudes"]) / np.linalg.norm(random)
    amplitudes = np.column_stack((state["amplitudes"], random))
    started = perf_counter()
    coefficients = current_map(amplitudes)
    forward_seconds = perf_counter() - started
    probe = rng.normal(size=coefficients.shape)
    started = perf_counter()
    work = current_map.adjoint()(probe)
    adjoint_seconds = perf_counter() - started
    left = coefficients.reshape(-1, 2).T @ probe.reshape(-1, 2)
    right = amplitudes.T @ work
    reference = observed["coefficients"]
    ell = np.asarray(basis.n)
    energy = harmonic_energy_operator(
        ell,
        radial_energy_blocks(
            np.unique(ell),
            nr,
            green_order=options["green_order"],
            energy_order=options["energy_order"],
        ),
    )
    fields = np.zeros((2 + 2 * nr, len(ell), 2))
    fields[0, :, 0] = observed["traces"][0, 0, :, 0]
    fields[1, :, 0] = observed["traces"][1, 0, :, 0]
    fields[2 : 2 + nr] = coefficients[:, 0]
    fields[2 + nr :] = coefficients[:, 2]
    gram = fields.reshape(-1, 2).T @ energy(fields).reshape(-1, 2)
    expected_energy = observation["finite_band_energy"]["direct"][0][0]
    checks = dict(
        coefficient_relative=float(
            np.linalg.norm(coefficients[..., :1] - reference) / np.linalg.norm(reference)
        ),
        adjoint_relative=float(np.linalg.norm(left - right) / np.linalg.norm(left)),
        saved_complete_energy_relative=float((gram[0, 0] - expected_energy) / expected_energy),
    )
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed radial-action input: " + path)
    np.savez_compressed(args.output.with_suffix(".npz"), coefficients=coefficients, gram=gram)
    result = dict(
        scope=__doc__,
        state_sha256=report["sha256"],
        provenance=provenance,
        options=options,
        checks=checks,
        preparation_seconds=preparation,
        forward_two_fields_seconds=forward_seconds,
        adjoint_two_fields_seconds=adjoint_seconds,
        geometry_profile_bytes=sum(s["geometry_profile_bytes"] for s in sizes),
        dense_source_operator_bytes=sum(s["dense_operator_bytes"] for s in sizes),
        independent_current_count=current.count,
        radial_count=nr,
        full_model_accepted=False,
        gram=gram.tolist(),
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Complete radial current action", checks, flush=True)
    print(
        "Preparation, forward, adjoint seconds",
        preparation,
        forward_seconds,
        adjoint_seconds,
        flush=True,
    )


if __name__ == "__main__":
    main()
