"""Restart magnetic coordinates without shifting held-input events."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm, solve_triangular

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]

restart_main = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "docs/validation/mage_lifted_restart_2026-10-09.py")
)["main"]


@pytest.fixture
def enriched_checkpoint(tmp_path):
    """Use independent affine exponentials for states and both rates."""
    K = np.array([[1.2, 0, 0], [0.2, 0.8, 0], [-0.1, 0.1, 1.1]])
    generators = np.array(
        [
            [[-2, 0.5, 0.1], [-0.5, -1, 0.2], [-0.1, -0.2, -1.5]],
            [[-1, -0.3, 0.2], [0.3, -2, 0.1], [-0.2, -0.1, -1]],
        ]
    )
    inputs = np.array([0, 0.4, 1, 1.5])
    times = np.array([0, 0.2, 0.4, 0.7, 1, 1.25, 1.5])
    forcing = np.array([[1, -2, 0.3, 7], [0.2, 1, -1, 8], [-0.5, 0.1, 0.7, 9]])
    histories = []
    for A in generators:
        state = np.linalg.solve(A, -forcing[:, 0])
        history = [state]
        for start, end in zip(times[:-1], times[1:], strict=True):
            interval = np.searchsorted(inputs, start, side="right") - 1
            augmented = np.zeros((4, 4))
            augmented[:3, :3], augmented[:3, 3] = A, forcing[:, interval]
            state = (expm((end - start) * augmented) @ np.r_[state, 1])[:3]
            history.append(state)
        histories.append(np.array(history).T)
    energy_states = np.stack(histories, axis=-1)
    samples, states, rates = [], [], []
    for index, t in enumerate(times):
        if index == 0:
            sides = ["right"]
        elif t == inputs[-1]:
            sides = ["left"]
        elif t in inputs:
            sides = ["left", "right"]
        else:
            sides = ["interior"]
        for side in sides:
            interval = np.searchsorted(inputs, t, side="left" if side == "left" else "right") - 1
            z = energy_states[:, index]
            zdot = np.stack(
                [A @ z[:, load] + forcing[:, interval] for load, A in enumerate(generators)],
                axis=-1,
            )
            states.append(solve_triangular(K.T, z, lower=False))
            rates.append(solve_triangular(K.T, zdot, lower=False))
            samples.append(
                dict(
                    history_index=index,
                    time_seconds=float(t),
                    rate_side=side,
                    input_interval_index=int(interval),
                )
            )
    states, rates = (np.stack(values, axis=1) for values in (states, rates))
    arrays = {
        "metadata_json": json.dumps(
            dict(
                completed=True,
                samples=samples,
                saved_system_convention="H=K K.T; z=K.T x; z_dot=A_energy z+f_energy",
            )
        ),
        "D192/energy_factor": K,
        "D192/energy_generators": generators,
        "D192/energy_forcing": forcing,
        "input/time_seconds": inputs,
        "times": times,
        "D192/base_state": states[:2],
        "D192/extra_state": states[2:],
        "D192/base_rate": rates[:2],
        "D192/extra_rate": rates[2:],
    }
    source = tmp_path / "system.npz"
    np.savez_compressed(source, **arrays)
    return source, arrays


@pytest.mark.parametrize("wrong_rate", [False, True])
def test_enriched_restart_checks_both_rate_sides(
    enriched_checkpoint, tmp_path, monkeypatch, wrong_rate
):
    """Reproduce exact replay and detect a substituted incoming rate."""
    source, arrays = enriched_checkpoint
    if wrong_rate:
        # Replace the right rate at t=1 with its incoming left rate.
        arrays["D192/base_rate"][:, 6] = arrays["D192/base_rate"][:, 5]
        np.savez_compressed(source, **arrays)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "restart.json"
    monkeypatch.setattr(
        "sys.argv", ["restart", str(source), "--indices", "1", "2", "4", "--output", str(output)]
    )
    restart_main()
    report = json.loads(output.read_text())
    assert report["completed"] and not report["full_model_accepted"]
    assert report["all_listed_checks_pass"] is not wrong_rate
    assert report["exact_initial_array_roundtrip"]
    assert report["magnetic_states_continuous_at_input_knots"]
    assert [row["at_input_knot"] for row in report["checks"]] == [False, True, True]
    assert report["checks"][1]["rate_sample_indices"][0] == 3
    assert report["checks"][2]["rate_sample_indices"][0] == 6
    assert (
        report["sources"][0]["sha256"] == digest == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    with np.load(output.with_suffix(".npz")) as saved:
        for name in ("energy_factor", "energy_generators", "energy_forcing"):
            np.testing.assert_array_equal(saved[name], arrays["D192/" + name])
        assert saved["restart1/state"].shape == (3, 6, 2)


def test_enriched_restart_rejects_a_magnetic_jump(enriched_checkpoint, tmp_path, monkeypatch):
    """A drive step cannot introduce a magnetic-state discontinuity."""
    source, arrays = enriched_checkpoint
    arrays["D192/extra_state"][:, 3] += 0.1
    np.savez_compressed(source, **arrays)
    monkeypatch.setattr(
        "sys.argv",
        ["restart", str(source), "--indices", "2", "--output", str(tmp_path / "jump.json")],
    )
    with pytest.raises(AssertionError):
        restart_main()
