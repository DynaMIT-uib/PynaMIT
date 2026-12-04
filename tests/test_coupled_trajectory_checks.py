"""Distinguish magnetic work from the quadratic energy derivative."""

import numpy as np
import pytest
from scripts.tools.check_coupled_trajectory import energy_checks, interval_checks

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("skew", [0.0, 0.7])
def test_saved_products_give_quadratic_derivative_without_assuming_symmetry(skew):
    """Recover the analytic derivative with a deliberately skew H."""
    rng = np.random.default_rng(280)
    scale = np.geomspace(0.3, 7, 9)
    Q, _ = np.linalg.qr(rng.normal(size=(9, 4)))
    V = Q / scale[:, None]
    A, K = rng.normal(size=(2, 9, 9))
    H = A.T @ A + np.eye(9) + skew * (K - K.T)
    z, dz = rng.normal(size=(2, 4, 3))
    state, rate = V @ z, V @ dz
    checks = energy_checks(state, rate, V, H @ V, scale)
    expected = np.sum(state * ((H + H.T) @ rate), axis=0) / 2
    np.testing.assert_allclose(checks["quadratic_energy_rate"], expected, atol=2e-12)
    np.testing.assert_allclose(checks["quadratic_energy"], np.sum(state * (H @ state), axis=0) / 2)
    np.testing.assert_allclose(
        checks["magnetic_rate_norm_squared"], np.sum(rate * (H @ rate), axis=0)
    )
    np.testing.assert_allclose(checks["magnetic_work"], np.sum(state * (H @ rate), axis=0))
    assert checks["orthogonality_defect"] < 2e-15
    assert np.max(checks["state_reconstruction_error"]) < 2e-15
    if skew:
        assert np.linalg.norm(checks["reciprocity_rate_difference"]) > 1
        assert np.linalg.norm(checks["magnetic_work"] - expected) > 0.5
    else:
        np.testing.assert_allclose(checks["magnetic_work"], expected, atol=2e-12)


def test_missing_state_components_are_reported_not_refitted():
    """Expose off-trial state and rate components explicitly."""
    V, scale = np.eye(3)[:, :2], np.ones(3)
    state, rate = np.array([[2.0], [1.0], [3.0]]), np.array([[0.2], [0.1], [0.4]])
    checks = energy_checks(state, rate, V, 2 * V, scale)
    np.testing.assert_allclose(checks["state_reconstruction_error"], [3])
    np.testing.assert_allclose(checks["rate_reconstruction_error"], [0.4])


@pytest.mark.parametrize("count", [3, 9])
def test_interval_audit_finds_a_defect_between_saved_times(count):
    """Endpoint samples hide the peak of two cancelling decays."""
    V = np.eye(count)[:, :2]
    W = 3 * np.eye(count)
    W[:3, :3] = [[1.0, 0.0, 0.1], [0.0, 2.0, 0.1], [0.1, 0.1, 3.0]]
    seed, times = V @ [1.0, -1.0], np.array([0.0, 10.0])
    values = np.array([np.exp(-times), -np.exp(-2 * times)])
    saved = dict(
        times=times, state=V @ values, rate=V @ (np.array([-1.0, -2.0])[:, None] * values)
    )
    initial = dict(state=seed, scale=np.ones(count), forcing=-W @ seed, residual=np.zeros(count))
    checks = interval_checks(V, V, W @ V, initial, saved, drive_scale=0)
    maximum = checks["sampled_maximum"]
    assert maximum["time_s"] == pytest.approx(np.log(2), abs=0.005)
    assert maximum["value"] == pytest.approx(0.025 / np.sqrt(5), rel=2e-5)
    assert maximum["value"] > 1000 * max(checks["saved_time_defects"])
    np.testing.assert_allclose(checks["qr_norm_difference"], 0, atol=5e-16)
    np.testing.assert_allclose(checks["saved_state_reconstruction_error"], 0, atol=1e-15)
    np.testing.assert_allclose(checks["saved_rate_reconstruction_error"], 0, atol=1e-15)


def test_trajectory_audit_checks_saved_hashes_and_initialization(tmp_path, monkeypatch):
    """Check analytic decay and reject a changed saved trajectory."""
    import hashlib
    import json
    import sys

    from scripts.tools.check_coupled_trajectory import main

    def save(path, arrays, metadata):
        np.savez(path, **arrays)
        report = dict(metadata, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix(".json").write_text(json.dumps(report))
        return report

    run = tmp_path / "run.parts"
    run.mkdir()
    initial = tmp_path / "initial.npz"
    seed, scale = np.array([1.0, 0.4]), np.array([2.0, 0.5])
    W = np.diag([1.0, 4.0])
    init_report = save(
        initial, dict(scale=scale, state=seed, forcing=-W @ seed, residual=np.zeros(2)), {}
    )
    provenance = {str(initial): init_report["sha256"]}
    (run / "inputs.json").write_text(
        json.dumps(dict(solve=str(initial.with_suffix(".json")), provenance=provenance))
    )
    first = scale * seed / np.linalg.norm(scale * seed)
    V = np.column_stack((first, [-first[1], first[0]])) / scale[:, None]
    for i in range(2):
        save(
            run / f"direction-{i + 1:03d}.npz", dict(V=V[:, i], HV=2 * V[:, i], WV=W @ V[:, i]), {}
        )
    times = np.array([0.0, 1.0])
    # Both histories solve the projected H/W equation with identical
    # initialization. The one-direction trial has a nonzero full defect.
    decay = (V[:, 0] @ W @ V[:, 0]) / (2 * (V[:, 0] @ V[:, 0]))
    coarse = seed[:, None] * np.exp(-decay * times)
    coarse_rate = -decay * coarse
    coarse_work = np.sum(coarse * (2 * coarse_rate), axis=0)
    save(
        run / "trajectory-001.npz",
        dict(
            times=times,
            state=coarse,
            rate=coarse_rate,
            energy_rate=coarse_work,
            boundary_power=-coarse_work[None],
        ),
        dict(
            dimension=1,
            provenance=provenance,
            relative_temporal_residual=[1, 1],
            units={},
            controls=dict(drive_scale=0),
        ),
    )
    states = seed[:, None] * np.exp(-np.array([0.5, 2.0])[:, None] * times)
    rates = -np.array([0.5, 2.0])[:, None] * states
    work = np.sum(states * (2 * rates), axis=0)
    trajectory = run / "trajectory-002.npz"
    save(
        trajectory,
        dict(times=times, state=states, rate=rates, energy_rate=work, boundary_power=-work[None]),
        dict(
            dimension=2,
            provenance=provenance,
            relative_temporal_residual=[0, 0],
            units={},
            controls=dict(drive_scale=0),
        ),
    )
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", ["check", "--run", str(run), "--output", str(output)])
    main()
    report = json.loads(output.read_text())
    assert not report["full_model_accepted"]
    checks = report["rows"][-1]["checks"]
    assert checks["initial_state_error"] == 0
    interval = report["rows"][-1]["interval"]
    np.testing.assert_allclose(interval["full_temporal_residual"], 0, atol=2e-14)
    np.testing.assert_allclose(interval["saved_state_reconstruction_error"], 0, atol=2e-14)
    np.testing.assert_allclose(interval["saved_rate_reconstruction_error"], 0, atol=2e-14)
    np.testing.assert_allclose(checks["quadratic_energy_balance"], 0, atol=1e-15)
    np.testing.assert_allclose(
        checks["response_magnetic_norm_squared"], 2 * np.sum((states - seed[:, None]) ** 2, axis=0)
    )
    np.testing.assert_allclose(
        checks["state_refinement_magnetic_norm_squared"],
        2 * np.sum((states - coarse) ** 2, axis=0),
    )
    np.testing.assert_allclose(
        checks["rate_refinement_magnetic_norm_squared"],
        2 * np.sum((rates - coarse_rate) ** 2, axis=0),
    )
    # A correct-looking value cannot authorize a changed checkpoint.
    trajectory.write_bytes(trajectory.read_bytes() + b"changed")
    monkeypatch.setattr(
        sys, "argv", ["check", "--run", str(run), "--output", str(tmp_path / "bad.json")]
    )
    with pytest.raises(ValueError, match="Changed saved arrays"):
        main()
