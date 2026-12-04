"""A corrected solve uses physical work, not its old preconditioner."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_joined_steady_condensation_matches_full_hall_system(tmp_path, monkeypatch):
    """Keep all fields and driving when eliminating a block."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    solver = importlib.import_module("corrected_steady_solve")
    old_path, steady, preconditioner, geometry = [
        tmp_path / p for p in ("old.npz", "new.npz", "prec.json", "geometry.npz")
    ]
    common = dict(
        trial_upper_interface_start=np.array(1),
        trial_lower_potential_degree=np.array(0),
        trial_projection=np.zeros((0, 1)),
        coordinates=np.ones((1, 1)),
        cap_coordinates=np.ones((1, 1)),
        current_amplitudes=np.ones((1, 1)),
    )
    np.savez(old_path, **common, steady=np.zeros(4), trial_upper_potential_coordinates=np.eye(2))
    h = dict(
        common,
        steady=np.array([0.2, 0.0, -0.1]),
        trial_upper_potential_coordinates=np.ones(1),
        trial_upper_spline_intervals=np.array(2),
    )
    lower = np.array([[2.0, 0.0, 0.3], [0.0, 0.0, 0.0], [-0.3, 0.0, 1.0]])
    F, d = np.array([[0.0, 1.0, 0.4], [0.0, 0.2, -0.6]]), np.array([-0.7, 0.3])
    calls = []

    def equilibrate(h, geometry, state, rule, *, inverse_degree, driven):
        calls.append(driven)
        result = state.copy()
        result[1] = 0
        forcing = F @ result + (d[:, None] if driven else 0)
        result[1] = -(F[:, 1] @ forcing) / (F[:, 1] @ F[:, 1])
        return result, np.zeros(2)

    h["steady"] = equilibrate(h, {}, h["steady"][:, None], None, inverse_degree=7, driven=True)[0][
        :, 0
    ]
    np.savez(steady, **h)
    np.savez(geometry, marker=1)
    parent = dict(sha256=solver.digest(steady), geometry=str(geometry), upper_initialized=True)
    steady.with_suffix(".json").write_text(json.dumps(parent))
    preconditioner.write_text(
        json.dumps(
            dict(
                coordinates=str(old_path),
                provenance={str(old_path): solver.digest(old_path)},
                state_sha256="intentionally different: preconditioning only",
            )
        )
    )
    monkeypatch.setattr(solver, "read_steady", lambda path: (h, {}, parent))
    monkeypatch.setattr(solver, "equilibrate_upper", equilibrate)

    def inverse(rhs):
        np.testing.assert_array_equal(rhs[1:3], 0)
        return rhs

    monkeypatch.setattr(
        solver,
        "read_preconditioner",
        lambda path: (
            inverse,
            np.array([2.0, 3.0, 4.0, 5.0]),
            1.0,
            {str(path): solver.digest(path)},
        ),
    )

    def lower_work(h, geometry, state, rule, *, degree):
        work = lower @ state
        return work, np.sum(state * work, axis=0), np.zeros((1, 1, 2)), np.zeros(2)

    def upper_work(h, geometry, state, rule, *, degree, driven):
        g = F @ state
        return (
            F.T @ (g + d[:, None] if driven else g),
            np.sum(g**2, axis=0),
            d @ g if driven else np.zeros(state.shape[1]),
            np.zeros((1, 1, 2)),
            np.zeros(2),
        )

    monkeypatch.setattr(solver, "lower_source_work", lower_work)
    monkeypatch.setattr(solver, "upper_boundary_work", upper_work)
    output = tmp_path / "solved.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "solve",
            "--steady",
            str(steady),
            "--preconditioner",
            str(preconditioner),
            "--iterations",
            "3",
            "--output",
            str(output),
        ],
    )
    solver.main()
    expected = np.linalg.solve(lower + F.T @ F, -F.T @ d)
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_allclose(saved["steady"], expected, atol=2e-15)
    report = json.loads(output.read_text())
    assert report["work_converged"] and report["upper_static_condensation"]
    assert calls == [True, False, False]
    with np.load(report["final_work_checkpoint"]) as saved:
        np.testing.assert_allclose(saved["work"], 0, atol=2e-15)
        np.testing.assert_allclose(
            saved["power"] + saved["upper_power"] + saved["drive_power"], 0, atol=2e-15
        )


@pytest.mark.parametrize("interrupted", [False, True])
def test_nested_lower_preconditioner_keeps_complete_coupling(tmp_path, monkeypatch, interrupted):
    """Keep the full Hall system despite approximate preconditioning."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    solver = importlib.import_module("corrected_steady_solve")
    geometry, old_path, baseline, steady, prec, control, validation = [
        tmp_path / name
        for name in (
            "geometry.npz",
            "old.npz",
            "baseline.npz",
            "new.npz",
            "prec.json",
            "control.json",
            "validation.json",
        )
    ]
    np.savez(geometry, marker=1)
    common = dict(
        trial_upper_interface_start=np.array(1),
        trial_lower_interface_coordinates=np.array([[2.0]]),
        trial_projection=np.zeros((0, 1)),
        coordinates=np.ones((1, 1)),
        cap_coordinates=np.ones((1, 1)),
        current_amplitudes=np.ones((1, 1)),
    )
    old = dict(common, steady=np.zeros(4), trial_upper_potential_coordinates=np.eye(2))
    np.savez(old_path, **old)
    np.savez(baseline, **old)
    base_report = dict(sha256=solver.digest(baseline), geometry=str(geometry))
    baseline.with_suffix(".json").write_text(json.dumps(base_report))
    # Raw rows are deliberately permuted, and C is not orthogonal.
    C = np.array([[0.0, 1.0], [2.0, 0.3]])
    h = dict(
        common,
        steady=np.zeros(4),
        trial_upper_interface_start=np.array(2),
        trial_lower_interface_coordinates=C,
        trial_projection=np.zeros((0, 2)),
        trial_upper_potential_coordinates=np.ones(1),
        trial_upper_spline_intervals=np.array(2),
    )
    A = np.array(
        [[3.0, 0.6, 0.0, 0.2], [-0.6, 2.0, 0.0, -0.4], [0.0, 0.0, 0.0, 0.0], [-0.2, 0.4, 0.0, 1.5]]
    )
    F = np.array([[0.0, 0.0, 1.0, 0.4], [0.0, 0.0, 0.2, -0.6]])
    drive = np.array([-0.7, 0.3])

    def equilibrate(h, geometry, state, rule, *, inverse_degree, driven):
        result = state.copy()
        result[2] = 0
        load = F @ result + (drive[:, None] if driven else 0)
        result[2] = -(F[:, 2] @ load) / (F[:, 2] @ F[:, 2])
        return result, np.zeros(2)

    h["steady"] = equilibrate(h, {}, h["steady"][:, None], None, inverse_degree=7, driven=True)[0][
        :, 0
    ]
    np.savez(steady, **h)
    parent = dict(sha256=solver.digest(steady), geometry=str(geometry), upper_initialized=True)
    steady.with_suffix(".json").write_text(json.dumps(parent))
    prec.write_text(
        json.dumps(
            dict(coordinates=str(old_path), provenance={str(old_path): solver.digest(old_path)})
        )
    )
    validation.write_text(json.dumps(dict(options=dict(steady=str(baseline)))))
    parts = control.with_suffix(".parts")
    parts.mkdir()
    work_path = parts / "work.npy"
    # Deliberately not the physical lower block. Only an accelerator.
    np.save(work_path, np.array([[2.0, 0.3], [-0.3, 1.0]]))
    control.write_text(
        json.dumps(
            dict(
                options=dict(validation=str(validation)),
                provenance={str(validation): solver.digest(validation)},
                checkpoints={str(work_path): solver.digest(work_path)},
            )
        )
    )
    monkeypatch.setattr(
        solver,
        "read_steady",
        lambda p: (old, {}, base_report) if p == baseline else (h, {}, parent),
    )
    monkeypatch.setattr(solver, "refined_lower_guess", lambda *args: (h, [control]))
    monkeypatch.setattr(
        solver,
        "read_preconditioner",
        lambda p: (lambda x: x, np.ones(4), 1.0, {str(p): solver.digest(p)}),
    )
    monkeypatch.setattr(solver, "equilibrate_upper", equilibrate)
    calls = []

    def lower(h, geometry, state, rule, *, degree):
        calls.append(state.copy())
        if interrupted and len(calls) == 3:
            raise RuntimeError("controlled nested interruption")
        return A @ state, np.sum(state * (A @ state), axis=0), np.zeros((1, 1, 2)), np.zeros(2)

    def upper(h, geometry, state, rule, *, degree, driven):
        g = F @ state
        return (
            F.T @ (g + drive[:, None] if driven else g),
            np.sum(g * g, axis=0),
            drive @ g if driven else np.zeros(state.shape[1]),
            np.zeros((1, 1, 2)),
            np.zeros(2),
        )

    monkeypatch.setattr(solver, "lower_source_work", lower)
    monkeypatch.setattr(solver, "upper_boundary_work", upper)
    output = tmp_path / "solved.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "solve",
            "--steady",
            str(steady),
            "--preconditioner",
            str(prec),
            "--lower-preconditioner",
            str(control),
            "--iterations",
            "5",
            "--output",
            str(output),
        ],
    )
    if interrupted:
        with pytest.raises(RuntimeError, match="controlled nested"):
            solver.main()
    solver.main()
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_allclose(
            saved["steady"], np.linalg.solve(A + F.T @ F, -F.T @ drive), atol=5e-15
        )
    result = json.loads(output.read_text())
    assert result["work_converged"]
    with np.load(result["final_work_checkpoint"]) as saved:
        np.testing.assert_allclose(saved["work"], 0, atol=5e-15)
        np.testing.assert_allclose(
            saved["power"] + saved["upper_power"] + saved["drive_power"], 0, atol=5e-15
        )


@pytest.mark.parametrize("interrupted", [False, True])
def test_corrected_work_solve_and_resume_keep_physics_and_drive(
    tmp_path, monkeypatch, interrupted
):
    """Recover an independent nonsymmetric solution and exact power."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    solver = importlib.import_module("corrected_steady_solve")
    initial = np.array([0.2, -0.1])
    h = dict(steady=initial, marker=np.array(12))
    steady, preparation, preconditioner = [
        tmp_path / name for name in ("old.npz", "preparation.json", "preconditioner.json")
    ]
    np.savez(steady, **h)
    np.savez(preparation.with_suffix(".npz"), **h)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, marker=1)
    parent = dict(
        sha256=solver.digest(steady),
        geometry=str(geometry),
        residual_normalization="fixed drive norm",
    )
    steady.with_suffix(".json").write_text(json.dumps(parent))
    preparation.write_text(
        json.dumps(dict(arrays_sha256=solver.digest(preparation.with_suffix(".npz"))))
    )
    preconditioner.write_text(json.dumps(dict(state_sha256=parent["sha256"])))
    F, d = np.array([[1.0, 1.0], [2.0, -1.0], [0.2, 0.4]]), np.array([-1.0, 0.2, 0.1])
    monkeypatch.setattr(solver, "read_steady", lambda path: (h, {}, parent))
    monkeypatch.setattr(
        solver,
        "read_preconditioner",
        lambda path: (lambda x: x, np.ones(2), 1.0, {str(path): solver.digest(path)}),
    )
    lower = np.array([[2.0, 0.3], [-0.3, 1.0]])  # Keep the Hall skew part.
    calls, failures = [], []

    def physical(h, geometry, state, rule, *, degree):
        assert degree == 7 and list(rule) == [2, 1, 8, 10]
        calls.append(state.copy())
        if interrupted and len(calls) == 3:
            failures.append(True)
            raise RuntimeError("controlled interruption")
        work = lower @ state
        power = np.einsum("if,if->f", state, work)
        return work, power, np.ones((2, 3, 2)), np.zeros(3)

    monkeypatch.setattr(solver, "lower_source_work", physical)

    def upper(h, geometry, state, rule, *, degree, driven):
        assert degree == 7 and list(rule) == [192, 72, 160, 12]
        current = F @ state
        electric = current + d[:, None] if driven else current
        return (
            F.T @ electric,
            np.sum(current * current, axis=0),
            d @ current if driven else np.zeros(state.shape[1]),
            np.ones((2, 3, 2)),
            np.zeros(2),
        )

    monkeypatch.setattr(solver, "upper_boundary_work", upper)
    output = tmp_path / "corrected.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "solve",
            "--steady",
            str(steady),
            "--preparation",
            str(preparation),
            "--preconditioner",
            str(preconditioner),
            "--lower-rule",
            "2",
            "1",
            "8",
            "10",
            "--iterations",
            "4",
            "--output",
            str(output),
        ],
    )
    if interrupted:
        with pytest.raises(RuntimeError, match="controlled interruption"):
            solver.main()
        assert not output.exists()
        assert (output.with_suffix(".parts") / "seed.json").exists()
    solver.main()
    expected = np.linalg.solve(lower + F.T @ F, -F.T @ d)
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_allclose(saved["steady"], expected, atol=2e-15)
    report = json.loads(output.read_text())
    assert report["work_converged"] and not report["full_model_accepted"]
    assert report["lower_inverse_degree"] == 7
    assert report["upper_inverse_degree"] == 7
    assert report["upper_work_representation"] == "source-inverse"
    assert report["history"][-1]["prediction_error_relative"] < 1e-14
    assert len(calls) == (5 if interrupted else 4)
    assert len(failures) == int(interrupted)
    with np.load(report["final_work_checkpoint"]) as saved:
        np.testing.assert_allclose(saved["power"], [expected @ lower @ expected], atol=1e-15)
        np.testing.assert_allclose(
            saved["upper_power"], np.linalg.norm(F @ expected) ** 2, atol=1e-15
        )
        np.testing.assert_allclose(saved["drive_power"], d @ F @ expected, atol=1e-15)
        assert saved["driven"]
    # The saved seed is still the prescribed old solution, not a fitted
    # ribbon or a correction quietly applied during observation.
    with np.load(report["seed_work_checkpoint"]) as saved:
        np.testing.assert_array_equal(saved["state"], initial)


@pytest.mark.parametrize("fault", [None, "checksum", "drive", "state"])
@pytest.mark.parametrize("electric_only", [False, True])
def test_intermediate_observer_keeps_affine_fields_and_snapshot(
    tmp_path, monkeypatch, fault, electric_only
):
    """Drive enters once; CF/DF axes and immutable evidence survive."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    observer = importlib.import_module("observe_steady_iterate")
    seed, direction = np.array([0.2, -0.1]), np.array([1.0, 2.0])
    coefficient = -0.3
    hodge = np.arange(12.0).reshape(2, 3, 2)
    change = hodge + 4
    for name, state, work, potentials, driven in (
        ("seed", seed, np.array([3.0, 4.0]), hodge, True),
        ("direction-1", direction, np.array([-2.0, 3.0]), change, False),
    ):
        if name == "direction-1":
            if fault == "drive":
                driven = True
            elif fault == "state":
                state = np.r_[state, 0.0]
        path = tmp_path / (name + ".npz")
        np.savez(
            path,
            state=state,
            work=work,
            potentials=potentials,
            upper_potentials=2 * potentials,
            driven=driven,
            power=[123456.0],
        )
        path.with_suffix(".json").write_text(json.dumps(dict(sha256=observer.digest(path))))
    history = [
        dict(step=0, correction_coefficients=[]),
        dict(step=1, correction_coefficients=[coefficient]),
    ]
    (tmp_path / "history.json").write_text(json.dumps(history))
    if fault == "checksum":
        (tmp_path / "direction-1.json").write_text(json.dumps(dict(sha256="changed")))
    if fault is not None:
        with pytest.raises(ValueError):
            observer.iterate_fields(tmp_path, 1, seed)
        return
    fields, snapshot, provenance = observer.iterate_fields(tmp_path, 1, seed)
    np.testing.assert_array_equal(fields["state"][:, 0], seed)
    np.testing.assert_allclose(fields["state"][:, 1], seed + coefficient * direction)
    np.testing.assert_allclose(fields["work"][:, 1], [3.6, 3.1])
    np.testing.assert_array_equal(fields["potentials"][..., [0, 2]], hodge)
    np.testing.assert_allclose(fields["potentials"][..., [1, 3]], hodge + coefficient * change)
    np.testing.assert_array_equal(fields["upper_potentials"], 2 * fields["potentials"])
    assert "power" not in fields  # Powers are quadratic, not affine.
    assert len(provenance) == 4
    seed_fields, seed_snapshot, seed_provenance = observer.iterate_fields(tmp_path, 0, seed)
    np.testing.assert_array_equal(seed_fields["state"], np.column_stack((seed, seed)))
    np.testing.assert_array_equal(seed_fields["potentials"], np.repeat(hodge, 2, axis=-1))
    assert seed_snapshot == history[0] and len(seed_provenance) == 2

    # Use the command workflow; mock only the physical observations.
    steady, geometry = tmp_path / "old.npz", tmp_path / "geometry.npz"
    np.savez(steady, steady=seed)
    np.savez(geometry, marker=1)
    parent = dict(sha256=observer.digest(steady), geometry=str(geometry))
    steady.with_suffix(".json").write_text(json.dumps(parent))
    inputs = dict(
        provenance={str(steady): observer.digest(steady)},
        physical_work_rule=[4, 2, 8, 10],
        lower_inverse_degree=7,
        upper_rule=[4, 2, 8, 10],
        upper_inverse_degree=7,
    )
    (tmp_path / "inputs.json").write_text(json.dumps(inputs))
    monkeypatch.setattr(observer, "read_steady", lambda p: (dict(steady=seed), {}, parent))

    def voltage(coefficients, geometry, *rule, degree):
        np.testing.assert_array_equal(coefficients, fields["potentials"])
        assert degree == 7 and rule == (4, 2, 8, 10)
        return np.zeros((2, 2, 2)), dict(marker="interim")

    def paths(h, geometry, states, parts, **kwargs):
        assert not electric_only
        np.testing.assert_array_equal(states, fields["state"])
        # An advancing solver must not invalidate the frozen snapshot.
        history.append(dict(step=2, correction_coefficients=[0.4, 0.7]))
        (tmp_path / "history.json").write_text(json.dumps(history))
        return [dict(marker="independent")], []

    monkeypatch.setattr(observer, "closed_voltage_check", voltage)
    monkeypatch.setattr(observer, "physical_path_checks", paths)
    monkeypatch.setattr(
        observer,
        "electric_path_checks",
        lambda h, geometry, fields, inputs, *, order: [dict(order=order)],
    )
    output = tmp_path / "observed.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe",
            "--steady",
            str(steady),
            "--parts",
            str(tmp_path),
            "--step",
            "1",
            "--output",
            str(output),
        ]
        + (["--electric-only"] if electric_only else []),
    )
    observer.main()
    report = json.loads(output.read_text())
    assert report["checks_complete"] == (not electric_only)
    assert report["intermediate_only"]
    assert not report["full_model_accepted"] and not report["changes_running_solve"]
    assert report["snapshot"] == snapshot
    if electric_only:
        assert not report["independent_magnetic_checks"]
        assert report["electric_checks"] == {"12": [dict(order=12)], "24": [dict(order=24)]}
    else:
        assert report["checks"] == [dict(marker="independent")]


def test_saved_electric_paths_keep_gradient_rotation_and_endpoint_metrics(geometry, monkeypatch):
    """Compare CF/DF edge integrals with analytic spherical primitives.

    Away from the poles, chi=cos(phi) and psi=sin(phi) have elementary
    path integrals. The rotated gradient integrates
    -cos(phi) dtheta/sin(theta).
    This is a local diagnostic test, not a regular global steady state.
    """
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    observer = importlib.import_module("observe_steady_iterate")
    from closed_hodge_check import UNIT
    from patch_grid import surface_coordinates

    rules = ((5, 2, 24, 8), (6, 3, 24, 8))
    fields = {}
    for name, charts, rule, degree in (
        ("potentials", 4, rules[0], 5),
        ("upper_potentials", 2, rules[1], 7),
    ):
        k, m = rule[:2]
        count = len(observer.splines(k, degree).c)
        coefficients = np.zeros((charts * (count - 1) + 1, 2 * m + 1, 4))
        coefficients[:, 1, :2] = [1.0, 2.0]  # chi: cos(phi)
        coefficients[:, m + 1, 2:] = [0.3, -0.8]  # psi: sin(phi)
        fields[name] = coefficients
    inputs = dict(
        physical_work_rule=rules[0],
        lower_inverse_degree=5,
        upper_rule=rules[1],
        upper_inverse_degree=7,
    )
    h = dict(trial_lower_interface_intervals=4)
    rows = observer.electric_path_checks(h, geometry, fields, inputs, order=24)
    assert len(rows) == 12
    for row in rows:
        bounds = {"closed": [1.425, 1.4875], "cap": [1.5125, 1.575], "crossing": [1.4875, 1.5125]}[
            row["region"]
        ]
        v0, v1 = row["longitude"] + np.array([-1.0, 1.0]) * np.pi / 48
        lower = surface_coordinates(geometry, row["leg"], bounds, [v0, v0])[0]
        for boundary in ("lower", "upper") if row["region"] == "cap" else ("lower",):
            table = lower if boundary == "lower" else observer.upper_geometry(geometry, lower)
            x = table["points"]
            theta = np.arctan2(np.linalg.norm(x[:, :2], axis=1), x[:, 2])
            integral = np.diff(np.log(np.tan(theta / 2)))[0]
            cf = np.array([0.0, 0.0, np.cos(v0) - np.cos(v1), np.cos(v1) - np.cos(v0)])
            df = np.array([-np.cos(v0), np.cos(v1), 0.0, 0.0]) * integral
            np.testing.assert_allclose(
                np.asarray(row[boundary + "_cf_edges_V"]) / UNIT,
                cf[:, None] * [1.0, 2.0],
                atol=2e-13,
            )
            np.testing.assert_allclose(
                np.asarray(row[boundary + "_df_edges_V"]) / UNIT,
                df[:, None] * [0.3, -0.8],
                rtol=2e-7,
                atol=2e-10,
            )
        if row["region"] == "crossing":
            assert "ribbon_V" not in row
