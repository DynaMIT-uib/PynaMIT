"""Refinement preserves fields and both Hall work directions."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def balanced(monkeypatch):
    """Load the preparation and use the independent dipole load."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    for name in ("sheet_source_work", "circuit_sheet_work"):
        monkeypatch.setattr(importlib.import_module(name), "igrf_snapshot", lambda: dipole)
    return importlib.import_module("balanced_boundary_work")


@pytest.mark.parametrize("enlarge_potentials", [False, True])
def test_balanced_trial_preserves_parent_currents_potentials_and_log_tail(
    balanced, geometry, monkeypatch, enlarge_potentials
):
    """Changing several spaces cannot shift or discard saved fields."""
    from balanced_boundary_refinement import refined_trial
    from sources import current_trial
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    h.update(
        current_trial(
            geometry,
            dict(
                cap_degree=4, cap_longitude_degree=12, closed_degree=3, closed_longitude_degree=13
            ),
        )
    )
    lower, upper = (
        int(h["trial_upper_interface_start"]),
        h["trial_upper_potential_coordinates"].shape[1],
    )
    rng = np.random.default_rng(862)
    h["steady"] = rng.normal(size=lower + upper + h["current_amplitudes"].shape[1] + 5)
    h["closed_log_amplitudes"] = np.vstack((np.eye(5), np.zeros((20, 5))))
    h["closed_log_longitude_degree"] = np.array(2)
    if not enlarge_potentials:

        def no_new_upper_coordinates(*args, **kwargs):
            raise AssertionError("Retain already sufficient potential spaces unchanged.")

        monkeypatch.setattr(
            "balanced_boundary_refinement.extended_coordinates", no_new_upper_coordinates
        )
    fine, kept, groups, error = refined_trial(
        h,
        geometry,
        cap_degree=4,
        cap_longitude=13,
        interface_longitude=13,
        lower_longitude=3
        if enlarge_potentials
        else int(h["trial_lower_interface_longitude_degree"]),
        upper_longitude=3
        if enlarge_potentials
        else int(h["trial_upper_interface_longitude_degree"]),
    )
    if not enlarge_potentials:
        assert not len(groups["lower_potential"]) and not len(groups["upper_potential"])
        assert error == 0
        for key in h:
            if key.startswith("trial_"):
                np.testing.assert_array_equal(fine[key], h[key], err_msg=key)
    np.testing.assert_array_equal(fine["steady"][kept], h["steady"])
    np.testing.assert_array_equal(fine["steady"][kept[-5:]], h["steady"][-5:])
    new_lower = int(fine["trial_upper_interface_start"])
    new_upper = fine["trial_upper_potential_coordinates"].shape[1]
    np.testing.assert_allclose(
        fine["current_amplitudes"]
        @ fine["steady"][
            new_lower + new_upper : new_lower + new_upper + fine["current_amplitudes"].shape[1]
        ],
        h["current_amplitudes"] @ h["steady"][lower + upper : -5],
        rtol=5e-15,
        atol=1e-14,
    )
    log_start = new_lower + new_upper + fine["current_amplitudes"].shape[1]
    log = fine["closed_log_amplitudes"] @ fine["steady"][log_start:]
    np.testing.assert_allclose(log[:5], h["steady"][-5:])
    np.testing.assert_array_equal(log[5:], 0)
    assert fine["closed_log_longitude_degree"] == 13
    np.testing.assert_array_equal(fine["closed_log_amplitudes"][5:27, 5:], np.eye(22))
    added = np.concatenate(list(groups.values()))
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(fine["steady"])))
    assert error < 1e-7
    table = balanced.chart_quadrature(geometry, "inner", order=4, longitudes=8)
    for boundary in (True, False):
        sample = (
            table
            if boundary
            else balanced.chart_quadrature(geometry, "upper", order=4, longitudes=8)
        )
        fields = []
        for state in (h, fine):
            trial = {
                k.removeprefix("trial_"): v for k, v in state.items() if k.startswith("trial_")
            }
            lc = int(trial["upper_interface_start"])
            uc = trial["upper_potential_coordinates"].shape[1]
            fields.append(
                balanced.potential_boundary_modes(
                    trial,
                    geometry,
                    sample,
                    trial["projection"],
                    lower=boundary,
                    amplitudes=state["steady"][:lc, None]
                    if boundary
                    else state["steady"][lc : lc + uc, None],
                )
            )
        np.testing.assert_allclose(fields[0], fields[1], rtol=5e-13, atol=5e-13)


def test_reused_raw_gradient_preserves_complete_forward_and_transpose_work(
    balanced, geometry, monkeypatch
):
    """Reusing gradients preserves the adjoint and physical load."""
    from experiments.igrf import boundary_geometry
    from sheet_source_work import lower_cross_work
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    rule = (2, 4, 10, 4)

    def unexpected_inverse(*args, **kwargs):
        raise AssertionError("A pure potential needs no current-source inverse.")

    monkeypatch.setattr(balanced, "sheet_current_potentials", unexpected_inverse)
    samples = list(balanced.lower_added_samples(h, geometry, np.array([0, 2, 7]), rule))
    coordinates = h["trial_lower_interface_coordinates"][:, [0, 2, 7]]
    for _, _, _, normal, _, table, K in samples:
        np.testing.assert_allclose(
            K,
            np.cross(normal[..., None], table["potential_gradient"] @ coordinates, axis=1),
            rtol=2e-14,
            atol=1e-12,
        )

    def fresh():
        for chart, q, dual, normal, weight, table, K in samples:
            yield (
                chart,
                q,
                dual,
                normal,
                weight,
                {k: v for k, v in table.items() if k != "potential_gradient"},
                K,
            )

    expected = lower_cross_work(h, geometry, fresh(), rule)

    def unexpected_gradient(*args, **kwargs):
        raise AssertionError("Reuse the physical gradient that formed K.")

    monkeypatch.setattr(boundary_geometry, "regional_traces", unexpected_gradient)
    actual = lower_cross_work(h, geometry, iter(samples), rule)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, rtol=3e-14, atol=1e-12)
    assert np.linalg.norm(actual[0] - actual[1]) > 0.01 * np.linalg.norm(actual[0])


def test_selected_upper_fields_match_full_physical_map(balanced, geometry):
    """Keep physical columns and their order in incremental factors."""
    from sources import current_trial
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    h.update(
        current_trial(
            geometry,
            dict(
                cap_degree=3, cap_longitude_degree=12, closed_degree=3, closed_longitude_degree=13
            ),
        )
    )
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    upper = trial["upper_potential_coordinates"].shape[1]
    count = h["current_amplitudes"].shape[1]
    table = balanced.chart_quadrature(geometry, "upper", order=2, longitudes=2)
    full = np.concatenate(
        (
            balanced.potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=False
            ),
            balanced.upper_current_fields(geometry, table, h, order=4, cap_longitude_degree=12),
        ),
        axis=-1,
    )
    # Interleave potential, interface and cap-current columns.
    relative = np.array([upper + count - 1, 2, upper, 0, upper + count - 8])
    actual = balanced.upper_boundary_fields(h, geometry, table, lower + relative, 4)
    np.testing.assert_allclose(actual, full[..., relative], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("selection", ["current", "potential", "joint"])
@pytest.mark.parametrize("coordinate_scaled", [False, True])
def test_bordered_solve_preserves_hall_work_and_selected_equations(
    balanced, selection, coordinate_scaled
):
    """Compare every nested case with an independent dense solve."""
    from balanced_steady_solve import bordered_solve, prepare_border
    from scipy.linalg import lu_factor, lu_solve

    rng = np.random.default_rng(771)
    B = rng.normal(size=(9, 9))
    H = rng.normal(size=(9, 9))
    A = B.T @ B + np.eye(9) + H - H.T
    original = A.copy()
    units = (
        np.array([1, 1e-24, 1, 1e12, 1, 1e-12, 1, 1e-20, 1]) if coordinate_scaled else np.ones(9)
    )
    A = A * units[:, None] * units
    kept, added = np.array([0, 2, 4, 6, 8]), np.array([1, 3, 5, 7])
    parent = A[np.ix_(kept, kept)]
    parent_scale = np.sqrt(np.diag(parent))
    parent_lu = lu_factor(parent / parent_scale[:, None] / parent_scale)

    def parent_solve(rhs):
        return lu_solve(parent_lu, rhs)

    scale, response, reverse, schur = prepare_border(
        kept, added, parent_solve, parent_scale, A[:, added], A.T[:, added]
    )
    selected = (
        np.array([0, 2])
        if selection == "current"
        else np.array([1, 3])
        if selection == "potential"
        else np.arange(4)
    )
    rows = np.r_[kept, added[selected]]
    forcing = rng.normal(size=9)
    old, new = bordered_solve(
        parent_solve,
        response[:, selected],
        reverse[selected],
        lu_factor(schur[np.ix_(selected, selected)]),
        -forcing[kept] * units[kept] / scale[kept],
        -forcing[added[selected]] * units[added[selected]] / scale[added[selected]],
    )
    actual = np.r_[old, new] / scale[rows] * units[rows]
    expected = np.linalg.solve(original[np.ix_(rows, rows)], -forcing[rows])
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_homogeneous_corrections_do_not_cancel_the_total_drive(balanced):
    """Solve an affine manufactured load from homogeneous actions."""
    from balanced_steady_solve import correction_minimum

    rng = np.random.default_rng(22)
    A = rng.normal(size=(4, 4)) + 5 * np.eye(4)
    seed, drive = rng.normal(size=(2, 4))
    directions = list(np.eye(4))
    actions = [A @ direction for direction in directions]
    scale = np.sqrt(np.diag(A))
    x, prediction, _ = correction_minimum(
        seed, A @ seed + drive, directions, actions, np.arange(4), scale
    )
    np.testing.assert_allclose(x, np.linalg.solve(A, -drive), atol=2e-14)
    np.testing.assert_allclose(A @ x + drive, prediction, atol=2e-14)


@pytest.mark.parametrize("permuted_units", [False, True])
def test_lower_inverse_preserves_hall_coordinates_and_reuses_factors(
    balanced, monkeypatch, permuted_units
):
    """A nonorthogonal map needs distinct left/right inverse actions."""
    import balanced_steady_solve as solver

    rng = np.random.default_rng(994)
    B, H, C = rng.normal(size=(3, 7, 7))
    A = B.T @ B + 2 * np.eye(7) + H - H.T
    C += 5 * np.eye(7)
    if permuted_units:
        C = np.eye(7)[rng.permutation(7)] * np.logspace(-12, 19, 7)
    original_A, original_C = A.copy(), C.copy()
    inverse = solver.lower_potential_inverse(A, C)

    def no_refactor(*args, **kwargs):
        raise AssertionError("Reuse the setup factorization for every right-hand side.")

    monkeypatch.setattr(solver, "lu_factor", no_refactor)
    monkeypatch.setattr(solver, "splu", no_refactor)
    for raw_rhs in (rng.normal(size=7), rng.normal(size=(7, 3))):
        expected = np.linalg.solve(A, raw_rhs)
        np.testing.assert_allclose(C @ inverse(C.T @ raw_rhs), expected, rtol=3e-14, atol=3e-15)
    np.testing.assert_array_equal(A, original_A)
    np.testing.assert_array_equal(C, original_C)


@pytest.mark.parametrize("case", ["current", "potential", "joint"])
def test_balanced_solve_workflow_checks_the_actual_selected_state(
    balanced, tmp_path, monkeypatch, case
):
    """Exercise saved coordinates, work assembly and final audit."""
    import json
    import sys

    import balanced_steady_solve as solver
    from scipy.linalg import lu_factor

    rng = np.random.default_rng(351)
    kept = np.array([0, 2, 4])
    groups = dict(
        current=np.array([3]), lower_potential=np.array([1]), upper_potential=np.array([5])
    )
    lower_rows, upper_rows = np.array([0, 1, 3, 4]), np.array([2, 3, 5])
    R = rng.normal(size=(4, 4))
    H = rng.normal(size=(4, 4))
    L = np.zeros((6, 6))
    L[np.ix_(lower_rows, lower_rows)] = R.T @ R + np.eye(4) + H - H.T
    F, d = rng.normal(size=(5, 3)), rng.normal(size=5)
    A, forcing = L.copy(), np.zeros(6)
    A[np.ix_(upper_rows, upper_rows)] += F.T @ F
    forcing[upper_rows] = F.T @ d
    seed = np.zeros(6)
    seed[kept] = np.linalg.solve(A[np.ix_(kept, kept)], -forcing[kept])
    source = tmp_path / "parent.npz"
    np.savez(source, steady=seed[kept])
    geometry_path = tmp_path / "geometry.npz"
    np.savez(geometry_path, dummy=0)
    parent = dict(physical_work_rule=[2, 4, 10, 4], residual_normalization="manufactured drive")
    source.with_suffix(".json").write_text(json.dumps(parent))
    preparation = tmp_path / "preparation.json"
    arrays = preparation.with_suffix(".npz")
    np.savez(arrays, steady=seed, retained=kept, **{"added_" + k: v for k, v in groups.items()})
    preparation.write_text(
        json.dumps(
            dict(
                arrays_sha256=solver.digest(arrays),
                geometry=str(geometry_path),
                steady=str(source),
                steady_sha256=solver.digest(source),
                provenance={str(geometry_path): solver.digest(geometry_path)},
            )
        )
    )
    preconditioner = tmp_path / "parent-lu.json"
    old = A[np.ix_(kept, kept)]
    scale = np.sqrt(np.diag(old))
    lu, pivot = lu_factor(old / scale[:, None] / scale)
    np.save(preconditioner.with_suffix(".npy"), lu)
    np.savez(preconditioner.with_suffix(".npz"), scale=scale, pivot=pivot, drive_norm=1.0)
    preconditioner.write_text(
        json.dumps(
            dict(
                state_sha256=solver.digest(source),
                factor_sha256=solver.digest(preconditioner.with_suffix(".npy")),
                scale_sha256=solver.digest(preconditioner.with_suffix(".npz")),
            )
        )
    )
    lower, upper = tmp_path / "lower", tmp_path / "upper"
    lower.mkdir()
    upper.mkdir()
    signature = dict(
        provenance={str(arrays): solver.digest(arrays)}, batch_size=2, upper_rule=[2, 1, 4]
    )
    for directory in (lower, upper):
        (directory / "inputs.json").write_text(json.dumps(signature))
    columns = np.array([3, 1])
    lower_path = lower / "lower-000.npz"
    np.savez(lower_path, indices=columns, forward=L[:, columns], reverse=L.T[:, columns])
    lower_path.with_suffix(".json").write_text(json.dumps(dict(sha256=solver.digest(lower_path))))
    upper_path = upper / "upper-000.npy"
    np.save(upper_path, np.column_stack((F, d)))
    upper_path.with_suffix(".json").write_text(json.dumps(dict(sha256=solver.digest(upper_path))))
    np.savez(upper / "upper-indices.npz", indices=upper_rows)
    monkeypatch.setattr(solver, "load_tube_geometry", lambda _: None)
    monkeypatch.setattr(solver, "verify_worker_environment", lambda _: None)

    def physical_lower(h, geometry, states, rule):
        return (
            L @ states,
            np.einsum("if,if->f", states, L @ states),
            np.zeros((1, 1, 2)),
            np.zeros(1),
        )

    monkeypatch.setattr(solver, "lower_source_work", physical_lower)
    output = tmp_path / "solve.json"
    arguments = [
        "solve",
        "--preparation",
        str(preparation),
        "--lower-work",
        str(lower),
        "--upper-work",
        str(upper),
        "--parent-preconditioner",
        str(preconditioner),
        "--border",
        str(tmp_path / "border.npz"),
        "--case",
        case,
        "--iterations",
        "3",
        "--tolerance",
        "1e-12",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    solver.main()
    report = json.loads(output.read_text())
    with np.load(output.with_suffix(".npz")) as z:
        actual = z["steady"]
    selected = (
        np.r_[kept, groups["current"]]
        if case == "current"
        else np.r_[kept, 1, 5]
        if case == "potential"
        else np.arange(6)
    )
    expected = np.zeros(6)
    expected[selected] = np.linalg.solve(A[np.ix_(selected, selected)], -forcing[selected])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert report["work_converged"]
    assert not report["full_model_accepted"]
    with np.load(report["final_work_checkpoint"]) as audit:
        np.testing.assert_array_equal(audit["state"], actual)
        np.testing.assert_allclose(audit["work"], A @ actual + forcing, atol=2e-14)
    replay = tmp_path / "replay.json"

    def no_repeated_seed(h, geometry, states, rule):
        assert not np.array_equal(states[:, 0], seed)
        return physical_lower(h, geometry, states, rule)

    monkeypatch.setattr(solver, "lower_source_work", no_repeated_seed)
    arguments[arguments.index("--output") + 1] = str(replay)
    monkeypatch.setattr(sys, "argv", arguments + ["--seed-solve", str(output)])
    solver.main()
    with np.load(replay.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["steady"], actual)


@pytest.mark.parametrize("joint_only", [False, True])
def test_crossed_runner_solves_every_case_before_the_shared_observer(
    balanced, tmp_path, monkeypatch, joint_only
):
    """Completing preparation triggers solves and independent checks."""
    import json
    import sys
    from types import SimpleNamespace

    import balanced_validation_run as runner

    preparation = tmp_path / "preparation.json"
    preparation.write_text(json.dumps(dict(steady="parent.npz")))
    np.savez(preparation.with_suffix(".npz"), added_current=[1], added_lower_potential=[2])
    preconditioner = tmp_path / "parent.json"
    preconditioner.write_text("{}")
    lower, upper = tmp_path / "lower", tmp_path / "upper"
    for directory in (lower, upper):
        directory.mkdir()
        (directory / "inputs.json").write_text(
            json.dumps(dict(batch_size=2, upper_rule=[2, 1, 4]))
        )
    (lower / "lower-000.json").write_text("{}")
    (upper / "upper-000.json").write_text("{}")
    np.savez(upper / "upper-indices.npz", indices=[0])
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=16 * 1024**3))
    commands = []

    def execute(command, *, check):
        assert check
        commands.append(command)
        Path(command[command.index("--output") + 1]).write_text("{}")

    monkeypatch.setattr(runner.subprocess, "run", execute)
    prefix = tmp_path / "crossed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--preparation",
            str(preparation),
            "--lower-work",
            str(lower),
            "--upper-work",
            str(upper),
            "--parent-preconditioner",
            str(preconditioner),
            "--output-prefix",
            str(prefix),
            *(["--joint-only"] if joint_only else []),
            "--iterations",
            "20",
        ],
    )
    runner.main()
    cases = ["joint"] if joint_only else ["joint", "current", "potential"]
    assert [command[command.index("--case") + 1] for command in commands[:-1]] == cases
    assert all(command[command.index("--iterations") + 1] == "20" for command in commands[:-1])
    assert Path(commands[-1][2]).name == "steady_validation.py"
    assert "--seed-solve" not in commands[0]
    assert all("--seed-solve" in command for command in commands[1:-1])
    assert "--comparisons" in commands[-1]
    result = json.loads((tmp_path / "crossed-run.json").read_text())
    assert result["completed_steady_comparison"]
    assert not result["full_model_accepted"]
