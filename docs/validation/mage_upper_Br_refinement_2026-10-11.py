"""Repeat the 192/256/384 upper study with the P256 current energy.

Reuse archived geometry, load work and incoming forcing, not old
trajectories or their passes. Apply the same measured current-energy
increment as the current candidate, retaining every cross term. Each
load starts at its own equilibrium and is evolved on the native clock.
Degree 192 must replay the current candidate before the finer histories
can be used. Export every state in the shared field-observer ordering.
This diagnostic does not change the candidate or the production model.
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
    """Re-solve each finer space under the current energy assembly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    root = Path("docs/validation")
    source = root / "mage_lifted_upper_harmonics_with_cusp_2026-10-09.npz"
    original = root / "mage_lifted_quadratic_system_2026-10-09.npz"
    candidate = root / "mage_panel_green_P256_system_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    increment_path = root / "mage_panel_green_P256_energy_Q12_2026-10-11.npz"
    with np.load(geometry) as saved:
        U, J = saved["Pu"].shape[1], len(saved["current_indices"])
        current_indices = saved["current_indices"]
    with np.load(candidate) as saved:
        candidate_meta = json.loads(str(saved["metadata_json"]))
        candidate_K = saved["D192/energy_factor"]
        expected = {
            name: np.concatenate((saved["D192/base_" + name], saved["D192/extra_" + name]))
            for name in ("state", "rate")
        }
    with np.load(increment_path) as saved:
        assert json.loads(str(saved["metadata_json"]))["completed"]
        np.testing.assert_array_equal(saved["current_indices"], current_indices)
        increment = saved[candidate_meta["energy_increment_key"]]
    with np.load(source) as saved, np.load(original) as old:
        source_meta = json.loads(str(saved["metadata_json"]))
        assert source_meta["completed"]
        assert source_meta["saved_system_convention"] == candidate_meta["saved_system_convention"]
        assert source_meta["samples"] == candidate_meta["samples"]
        for name in ("energy_factor", "energy_forcing"):
            np.testing.assert_array_equal(saved["D192/" + name], old["D192/" + name])
        np.testing.assert_allclose(
            saved["D192/energy_generators"], old["D192/energy_generators"], rtol=1e-12, atol=1e-13
        )
        times, inputs = saved["times"], saved["input/time_seconds"]
        degrees = [row["upper_degree"] for row in source_meta["cases"]]
        assert degrees == [192, 256, 384]
        ns, ms = saved["D384/extra_degree"], saved["D384/extra_order"]
        ns, ms = ns[ns >= 0], ms[ns >= 0]
        base_size = saved["D192/base_state"].shape[0]
        size = base_size + 2 + len(ns)
        levels = [[32, 128, 64, degree] for degree in degrees]
        arrays, checks = {}, []
        started = perf_counter()
        for level in levels:
            degree = level[-1]
            prefix = f"D{degree}/"
            K, A, F = (
                saved[prefix + "energy_" + key] for key in ("factor", "generators", "forcing")
            )
            dH = np.zeros_like(K)
            dH[U : U + J, U : U + J] = increment
            dG = solve_triangular(K, dH, lower=True)
            dG = solve_triangular(K, dG.T, lower=True).T
            C = cholesky(np.eye(len(K)) + dG, lower=True)
            factor = K @ C
            forcing = solve_triangular(C, F, lower=True)
            physical_forcing = solve_triangular(factor.T, forcing, lower=False)
            checkpoint = dict(
                times=times, **{"input/time_seconds": inputs}, forcing=physical_forcing
            )
            generators, equilibrium_changes = [], []
            for load, name in enumerate(("reference", "response")):
                generator = solve_triangular(C, A[load], lower=True)
                generator = solve_triangular(C, generator.T, lower=True).T
                initial = solve(generator, -forcing[:, 0])
                z = evolve_gap_history(as_linear_map(generator), inputs, forcing, initial, times)
                interval = np.minimum(
                    np.searchsorted(inputs, times, side="right") - 1, len(inputs) - 2
                )
                state = solve_triangular(factor.T, z, lower=False)
                rate = solve_triangular(
                    factor.T, generator @ z + forcing[:, interval], lower=False
                )
                checkpoint[name], checkpoint[name + "_rate"] = state, rate
                generators.append(generator)
                old_initial = np.r_[
                    saved[prefix + "base_state"][:, 0, load],
                    saved[prefix + "extra_state"][:, 0, load],
                ]
                equilibrium_changes.append(
                    float(
                        np.linalg.norm(K.T @ (state[:, 0] - old_initial))
                        / np.linalg.norm(K.T @ old_initial)
                    )
                )
            assert max(equilibrium_changes) < 1e-10
            samples, state, rate = history_samples(checkpoint, "")
            assert samples == candidate_meta["samples"]
            replay = {}
            if degree == 192:
                np.testing.assert_array_equal(factor, candidate_K)
                for name, actual in (("state", state), ("rate", rate)):
                    delta = (
                        candidate_K.T @ (actual - expected[name]).reshape(len(factor), -1)
                    ).reshape(actual.shape)
                    reference = (candidate_K.T @ expected[name].reshape(len(factor), -1)).reshape(
                        actual.shape
                    )
                    error = np.linalg.norm(delta, axis=0).max(axis=0) / np.linalg.norm(
                        reference, axis=0
                    ).max(axis=0)
                    assert error.max() < 1e-10
                    replay[name] = error.tolist()
            n, m = saved[prefix + "extra_degree"], saved[prefix + "extra_order"]
            cusp, ordinary = np.flatnonzero(n == -1), np.flatnonzero(n >= 0)
            np.testing.assert_array_equal(m[cusp], [6, -6])
            indices = np.array(
                [np.flatnonzero((ns == n[i]) & (ms == m[i]))[0] for i in ordinary], dtype=int
            )
            for name, value in (("state", state), ("rate", rate)):
                full = np.zeros((size,) + value.shape[1:])
                full[:base_size] = value[:base_size]
                full[base_size : base_size + 2] = value[base_size + cusp]
                full[base_size + 2 + indices] = value[base_size + ordinary]
                np.testing.assert_array_equal(
                    full[base_size + 2 + indices], value[base_size + ordinary]
                )
                arrays["_".join(map(str, level)) + "/" + name] = full
            arrays[prefix + "energy_factor"] = factor
            arrays[prefix + "energy_generators"] = np.stack(generators)
            arrays[prefix + "energy_forcing"] = forcing
            checks.append(
                dict(
                    upper_degree=degree,
                    coordinate_count=len(K),
                    equilibrium_change_fraction=equilibrium_changes,
                    candidate_replay_fraction=replay,
                    elapsed_seconds=perf_counter() - started,
                )
            )
            print(checks[-1], flush=True)
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=samples,
        states=["reference", "response"],
        levels=levels,
        refined_families=["upper"],
        upper_harmonic_degrees=ns.tolist(),
        upper_harmonic_orders=ms.tolist(),
        state_layout="original lower/current/upper, two quadratic cusps, added upper harmonics",
        energy_increment_key=candidate_meta["energy_increment_key"],
        cases=checks,
        sources=[],
    )
    for path in (
        source,
        original,
        candidate,
        geometry,
        increment_path,
        Path(__file__),
        Path("src/pynamit/workflows/mage/gap.py"),
        Path("scripts/tools/check_mage_footprints.py"),
    ):
        report["sources"].append(
            dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        **arrays,
        times=times,
        **{"input/time_seconds": inputs},
        metadata_json=json.dumps(report),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
