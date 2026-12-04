"""Re-solve both total histories after a measured energy increment.

The boundary work, prescribed drive, physical trial space and held-input
clock are unchanged. Only the current-energy Gram changes. Transform
the saved energy-coordinate system with its exact new Cholesky factor;
do not truncate modes or modify its dissipation. Each load starts from
its own equilibrium, which must be unchanged in physical coordinates.
Save magnetic states and both rate sides for independent field tests.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe.math import as_linear_map
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.check_mage_footprints import history_samples

from pynamit.workflows.mage.gap import evolve_gap_history


def main():
    """Change magnetic storage, preserving work and incoming fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("increments", type=Path)
    parser.add_argument("--key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    root = Path("docs/validation")
    system = root / "mage_lifted_quadratic_system_2026-10-09.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    with np.load(system) as saved:
        K, W, F = (saved["D192/energy_" + k] for k in ("factor", "generators", "forcing"))
        times, inputs = saved["times"], saved["input/time_seconds"]
        original = np.concatenate((saved["D192/base_state"], saved["D192/extra_state"]))
        old_metadata = json.loads(str(saved["metadata_json"]))
    with np.load(geometry) as saved:
        U, J = saved["Pu"].shape[1], len(saved["current_indices"])
        indices = saved["current_indices"]
    with np.load(args.increments) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        assert metadata["completed"]
        np.testing.assert_array_equal(saved["current_indices"], indices)
        delta = saved[args.key]
    dH = np.zeros_like(K)
    dH[U : U + J, U : U + J] = delta
    dG = solve_triangular(K, dH, lower=True)
    dG = solve_triangular(K, dG.T, lower=True).T
    C = cholesky(np.eye(len(K)) + dG, lower=True)
    factor = K @ C
    forcing = solve_triangular(C, F, lower=True)
    physical_forcing = solve_triangular(factor.T, forcing)
    checkpoint = dict(times=times, **{"input/time_seconds": inputs}, forcing=physical_forcing)
    generators, initial_errors = [], []
    for load, name in enumerate(("reference", "response")):
        A = solve_triangular(C, W[load], lower=True)
        A = solve_triangular(C, A.T, lower=True).T
        z = evolve_gap_history(as_linear_map(A), inputs, forcing, solve(A, -forcing[:, 0]), times)
        intervals = np.minimum(np.searchsorted(inputs, times, side="right") - 1, len(inputs) - 2)
        state = solve_triangular(factor.T, z)
        rate = solve_triangular(factor.T, A @ z + forcing[:, intervals])
        checkpoint[name], checkpoint[name + "_rate"] = state, rate
        generators.append(A)
        initial_errors.append(
            float(
                np.linalg.norm(K.T @ (state[:, 0] - original[:, 0, load]))
                / np.linalg.norm(K.T @ original[:, 0, load])
            )
        )
    assert max(initial_errors) < 1e-10
    samples, state, rate = history_samples(checkpoint, "")
    assert samples == old_metadata["samples"]
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        original_history=old_metadata["original_history"],
        original_system=str(system),
        saved_system_convention="H=K K.T; z=K.T x; z_dot=A_energy z+f_energy",
        energy_increment_key=args.key,
        quadratic_cusp=True,
        quadratic_phase_convention="canonical-cosine-sine",
        samples=samples,
        initial_state_energy_norm_change=initial_errors,
        elapsed_seconds=perf_counter() - started,
        sources=[],
    )
    for p in (
        Path(__file__),
        system,
        geometry,
        args.increments,
        Path("src/pynamit/workflows/mage/gap.py"),
        Path("scripts/tools/check_mage_footprints.py"),
    ):
        report["sources"].append(
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        metadata_json=json.dumps(report),
        **{
            "D192/base_state": state[:-2],
            "D192/extra_state": state[-2:],
            "D192/base_rate": rate[:-2],
            "D192/extra_rate": rate[-2:],
            "D192/extra_degree": np.array([-1, -1]),
            "D192/extra_order": np.array([6, -6]),
            "D192/energy_factor": factor,
            "D192/energy_generators": np.stack(generators),
            "D192/energy_forcing": forcing,
            "times": times,
            "input/time_seconds": inputs,
        },
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Initial replay errors", initial_errors, "seconds", report["elapsed_seconds"], flush=True
    )


if __name__ == "__main__":
    main()
