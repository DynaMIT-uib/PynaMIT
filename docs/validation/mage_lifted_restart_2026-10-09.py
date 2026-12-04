"""Restart the enriched native history at input knots and midpoints.

Use the exported physical factor H=K K.T and energy-coordinate ODE.
Keep all coordinates, both loads and the exact held-input clock.
This tests experimental checkpoint replay, not spatial convergence or
the ordinary curved Simulation workflow, which remains disabled.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.math import as_linear_map
from scipy.linalg import solve_triangular

from pynamit.workflows.mage.gap import evolve_gap_history


def main():
    """Compare restarted states and rates with the saved history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", type=Path)
    parser.add_argument("--indices", type=int, nargs="+", default=[1, 2, 9, 10, 19])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.system, args.output
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    with np.load(source) as saved:
        meta = json.loads(str(saved["metadata_json"]))
        assert meta["completed"]
        assert meta["saved_system_convention"] == "H=K K.T; z=K.T x; z_dot=A_energy z+f_energy"
        K = saved["D192/energy_factor"]
        generators, forcing = saved["D192/energy_generators"], saved["D192/energy_forcing"]
        inputs, times = saved["input/time_seconds"], saved["times"]
        states = np.concatenate((saved["D192/base_state"], saved["D192/extra_state"]))
        rates = np.concatenate((saved["D192/base_rate"], saved["D192/extra_rate"]))
    samples = meta["samples"]
    sample_times = np.array([row["time_seconds"] for row in samples])
    unique_times, first = np.unique(sample_times, return_index=True)
    np.testing.assert_array_equal(times, unique_times)
    for t in times:
        repeated = states[:, sample_times == t]
        np.testing.assert_array_equal(repeated, np.broadcast_to(repeated[:, :1], repeated.shape))
    history = states[:, first]
    energy_history = np.einsum("ij,jtl->itl", K.T, history, optimize=True)
    energy_rates = np.einsum("ij,jtl->itl", K.T, rates, optimize=True)
    state_scale = np.linalg.norm(energy_history, axis=0).max(axis=0)
    rate_scale = np.linalg.norm(energy_rates, axis=0).max(axis=0)
    state_scale = np.r_[state_scale, state_scale.max()]
    rate_scale = np.r_[rate_scale, rate_scale.max()]
    assert np.all(state_scale > 0) and np.all(rate_scale > 0)
    # Early and late checkpoints include exact input events and
    # interior times. Restarting must not move a held-input event.
    indices = np.asarray(args.indices)
    if (
        len(np.unique(indices)) != len(indices)
        or np.any(indices < 1)
        or np.any(indices >= len(times) - 1)
    ):
        parser.error("Select distinct interior saved times after the initial state.")
    persisted = dict(
        physical_state=history[:, indices],
        checkpoint_times=times[indices],
        input_times=inputs,
        energy_factor=K,
        energy_generators=generators,
        energy_forcing=forcing,
    )
    np.savez_compressed(output.with_suffix(".npz"), **persisted)
    with np.load(output.with_suffix(".npz")) as restored:
        for name, expected in persisted.items():
            np.testing.assert_array_equal(restored[name], expected)
        initial = restored["physical_state"]
        K, generators = restored["energy_factor"], restored["energy_generators"]
        inputs, forcing = restored["input_times"], restored["energy_forcing"]
    checks = []
    for position, index in enumerate(indices):
        start = times[index]
        interval = np.searchsorted(inputs, start, side="right") - 1
        remaining_inputs = np.r_[start, inputs[interval + 1 :]]
        continued = []
        for load, generator in enumerate(generators):
            z = evolve_gap_history(
                as_linear_map(generator),
                remaining_inputs,
                forcing[:, interval:],
                K.T @ initial[:, position, load],
                times[index:],
            )
            continued.append(solve_triangular(K.T, z, lower=False))
        continued = np.stack(continued, axis=-1)
        delta = continued - history[:, index:]
        delta = np.concatenate((delta, delta[..., 1:] - delta[..., :1]), axis=-1)
        norm = np.linalg.norm(np.einsum("ij,jtl->itl", K.T, delta, optimize=True), axis=0)
        # At a knot the checkpoint starts on the RIGHT. Compare its
        # initial right rate and every subsequent left/right limit;
        # the incoming left rate is not part of the restarted history.
        rate_errors, compared = [], []
        for sample, row in enumerate(samples):
            t = row["time_seconds"]
            if t < start or (t == start and row["rate_side"] == "left"):
                continue
            output_index = np.searchsorted(times[index:], t)
            side = "left" if row["rate_side"] == "left" else "right"
            held = np.searchsorted(inputs, t, side=side) - 1
            assert held == row["input_interval_index"]
            replay_z = K.T @ continued[:, output_index]
            replay_rate = np.stack(
                [A @ replay_z[:, load] + forcing[:, held] for load, A in enumerate(generators)],
                axis=-1,
            )
            error = replay_rate - energy_rates[:, sample]
            error = np.concatenate((error, error[:, 1:] - error[:, :1]), axis=-1)
            rate_errors.append(np.linalg.norm(error, axis=0))
            compared.append(sample)
        rate_errors = np.asarray(rate_errors)
        passed = bool(
            np.all(norm <= 1e-10 * state_scale) and np.all(rate_errors <= 1e-10 * rate_scale)
        )
        checks.append(
            dict(
                history_index=int(index),
                time_seconds=float(start),
                at_input_knot=bool(np.any(inputs == start)),
                times_seconds=times[index:].tolist(),
                rate_sample_indices=compared,
                state_energy_norm_error=norm.tolist(),
                rate_energy_norm_error=rate_errors.tolist(),
                maximum_state_fraction=(norm / state_scale).max(axis=0).tolist(),
                maximum_rate_fraction=(rate_errors / rate_scale).max(axis=0).tolist(),
                passed=passed,
            )
        )
        persisted[f"restart{index}/state"] = continued
        print(
            checks[-1]["history_index"],
            checks[-1]["maximum_state_fraction"],
            checks[-1]["maximum_rate_fraction"],
            passed,
            flush=True,
        )
    np.savez_compressed(output.with_suffix(".npz"), **persisted)
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        system=str(source.resolve()),
        states=["reference", "response", "correction"],
        samples=samples,
        exact_initial_array_roundtrip=True,
        magnetic_states_continuous_at_input_knots=True,
        state_energy_norm_scale=state_scale.tolist(),
        rate_energy_norm_scale=rate_scale.tolist(),
        replay_relative_tolerance=1e-10,
        all_listed_checks_pass=all(row["passed"] for row in checks),
        checks=checks,
        sources=[],
    )
    for path in (source, Path(__file__), Path("src/pynamit/workflows/mage/gap.py")):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
