"""Compare cached current actions with unchanged physical integration.

Use the actual solved IGRF currents and an independent mixed direction,
including volume, logarithmic and separating-sheet currents. Check the
Euclidean transpose and repeated actions on the same source rule.
This is implementation equivalence, not energy-tail/dynamic acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Benchmark identical currents without a unit-state expansion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=96)
    parser.add_argument("--order", type=int, default=112)
    parser.add_argument("--longitudes", type=int, default=384)
    parser.add_argument("--radii", type=float, nargs="+", default=[1.12, 1.27, 1.4999999])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    provenance = {}
    state, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    geometry_path = Path(report["geometry"])
    provenance[str(geometry_path)] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        parser.error("Changed solved geometry.")
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    maps = current.coordinates()
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    rng = np.random.default_rng(953)
    independent = rng.normal(size=current.count)
    independent *= np.linalg.norm(state["amplitudes"]) / np.linalg.norm(independent)
    amplitudes = np.column_stack((state["amplitudes"], independent))
    options = dict(
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        coordinates=maps["regular"] @ amplitudes,
        closed_log_coordinates=maps["logarithmic"] @ amplitudes,
        cap_basis=maps["cap_basis"],
        order=args.order,
        longitudes=args.longitudes,
        harmonic_method="ducc",
    )
    for path in (
        Path(__file__),
        Path(shell_current_operator.__code__.co_filename),
        Path(shell_current_moments.__code__.co_filename),
        Path(CurrentBasis.coordinates.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, arrays = [], {}
    for i, radius in enumerate(args.radii):
        started = perf_counter()
        operator, sizes = shell_current_operator(
            geometry,
            basis,
            radius,
            maps,
            order=args.order,
            longitudes=args.longitudes,
            method="ducc",
        )
        preparation = perf_counter() - started
        started = perf_counter()
        expected = shell_current_moments(geometry, basis, radius, **options)
        reference_time = perf_counter() - started
        started = perf_counter()
        actual = operator(amplitudes)
        first_time = perf_counter() - started
        probe = rng.normal(size=actual.shape)
        started = perf_counter()
        transpose = operator.adjoint()(probe)
        adjoint_time = perf_counter() - started
        left = actual.reshape(-1, 2).T @ probe.reshape(-1, 2)
        right = amplitudes.T @ transpose
        started = perf_counter()
        for _ in range(3):
            repeated = operator(amplitudes)
        repeat_time = (perf_counter() - started) / 3
        row = dict(
            radius=radius,
            preparation_seconds=preparation,
            reference_seconds=reference_time,
            first_action_seconds=first_time,
            repeated_action_seconds=repeat_time,
            adjoint_seconds=adjoint_time,
            repeated_action_speedup=reference_time / repeat_time,
            relative_field_error=(
                np.linalg.norm(actual - expected, axis=(0, 1))
                / np.linalg.norm(expected, axis=(0, 1))
            ).tolist(),
            relative_adjoint_error=float(np.linalg.norm(left - right) / np.linalg.norm(left)),
            repeat_bit_identical=bool(np.array_equal(actual, repeated)),
            **sizes,
        )
        rows.append(row)
        arrays[f"r{i}_current"], arrays[f"r{i}_reference"] = actual, expected
        print("Cached shell", row, flush=True)
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed source-action input: " + path)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    result = dict(
        scope=__doc__,
        state_sha256=report["sha256"],
        provenance=provenance,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_count=current.count,
        checks=rows,
        full_model_accepted=False,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
