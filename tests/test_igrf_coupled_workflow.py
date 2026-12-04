"""Persistence and restart; magnetic physics is tested separately."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_coupled_workflow_preserves_source_breakpoints_and_completed_refinements(
    geometry, tmp_path, monkeypatch
):
    """Real boundary laws and a simple mass isolate workflow errors."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    import coupled_dynamics as run
    from coupled_work import assemble_work, prepare_boundary
    from current_basis import CurrentBasis
    from scipy.sparse.linalg import LinearOperator, aslinearoperator

    options = dict(closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle")
    basis = CurrentBasis(geometry, **options)
    # Two source intervals alias a closed/log/sheet combination.
    # Resolve it while keeping the independent scalar trial coarser.
    source, scalar = (4, 2, 16, 12, 3), (1, 1, 3)
    geometry_path, preparation, state = [
        tmp_path / (name + ".npz") for name in ("geometry", "preparation", "steady")
    ]
    np.savez(geometry_path, placeholder="geometry loader is replaced by the test fixture")
    h = dict(
        trial_lower_interface_intervals=1,
        trial_lower_closed_knots=np.array([0.875]),
        trial_lower_cap_knots=np.array([0.125]),
    )
    np.savez(preparation, **h)
    pieces = [
        prepare_boundary(
            h,
            geometry,
            basis.coordinates(),
            dipole,
            upper=upper,
            source_rule=source,
            scalar_rule=scalar,
        )
        for upper in (False, True)
    ]
    boundaries, scalars, tensors, drives = zip(*pieces, strict=True)
    W, forcing, _, _ = assemble_work(
        boundaries,
        scalars,
        tensors,
        drives,
        aslinearoperator(np.eye(basis.count)),
        np.ones(basis.count),
    )
    steady = solve(W(np.eye(W.shape[0])), -forcing)
    saved, offset = dict(amplitudes=steady[: basis.count]), basis.count
    for name, form in zip(("lower", "upper"), scalars, strict=True):
        free = np.setdiff1d(np.arange(np.prod(form.shape)), form.fixed)
        values = np.zeros(np.prod(form.shape))
        values[free] = steady[offset : offset + len(free)]
        saved[name + "_scalar"] = values.reshape(*form.shape, 1)
        offset += len(free)
    np.savez(state, **saved)
    report = dict(
        sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
        geometry=str(geometry_path),
        current_basis=options,
        provenance={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (geometry_path, preparation)
        },
        options=dict(
            steady=str(preparation),
            lower_source=source,
            upper_source=source,
            lower_scalar=scalar,
            upper_scalar=scalar,
        ),
    )
    state.with_suffix(".json").write_text(json.dumps(report))
    controls = tmp_path / "controls.json"
    controls.write_text(
        json.dumps(
            dict(
                times=[0, 0.5, 5],
                drive_scale=1.2,
                steady_tolerance=1e-9,
                scratch_budget_gib=0,
                save_every=2,
                work_solver=dict(rtol=1e-11, restart=60, cycles=3),
                energy={},
            )
        )
    )
    monkeypatch.setattr(run, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(run, "load_tube_geometry", lambda _: geometry)
    mass_calls = []

    def prepared_mass(geometry, coordinates, boundaries, scalars, controls, storage):
        assert storage.is_dir()
        mass = np.diag(np.linspace(0.2, 1.0, len(steady)))

        def action(vector):
            mass_calls.append(vector.copy())
            return mass @ vector

        return LinearOperator(mass.shape, matvec=action, dtype=float), None

    monkeypatch.setattr(run, "prepare_energy", prepared_mass)
    output = tmp_path / "response.json"
    command = [
        "coupled_dynamics",
        "--solve",
        str(state),
        "--controls",
        str(controls),
        "--output",
        str(output),
        "--dimension",
    ]
    monkeypatch.setattr(sys, "argv", [*command, "2"])
    run.main()
    parts = output.with_suffix(".parts")
    first_completion = (parts / "completed-002.json").read_bytes()
    first_direction = (parts / "direction-001.npz").read_bytes()
    assert len(mass_calls) == 2
    # A work-only check reuses the saved H product as an arbitrary RHS,
    # without another magnetic preparation or importing a trajectory.
    from scripts.tools import check_coupled_work_inverse as inverse_check

    monkeypatch.setattr(inverse_check, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(inverse_check, "load_tube_geometry", lambda _: geometry)
    inverse_output = tmp_path / "work-inverse.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_coupled_work_inverse",
            "--direction",
            str(parts / "direction-001.npz"),
            "--output",
            str(inverse_output),
        ],
    )
    inverse_check.main()
    inverse_report = json.loads(inverse_output.read_text())
    assert inverse_report["baseline"]["relative_physical_work_change"] < 1e-13
    assert inverse_report["solve"]["independent_scaled_residual"] < 1e-11
    assert not inverse_report["reused_as_evolution"]
    assert len(mass_calls) == 2
    monkeypatch.setattr(sys, "argv", [*command, "4", "--resume"])
    run.main()
    assert len(mass_calls) == 4
    assert (parts / "completed-002.json").read_bytes() == first_completion
    assert (parts / "direction-001.npz").read_bytes() == first_direction
    assert not list(parts.glob("operators-*"))
    final = json.loads(output.read_text())
    assert final["steady"]["relative_steady_work"] < 1e-10
    assert len(final["history"]) == 4
    assert not final["full_model_accepted"]
    progress = json.loads((parts / "work-progress.json").read_text())
    assert progress["status"] == "finished"
    assert progress["relative_residual"] < 1e-10
    assert len(progress["iterative_residuals"]) == progress["iterations"]
    with np.load(parts / "trajectory-004.npz") as trajectory:
        np.testing.assert_allclose(trajectory["state"][:, 0], steady, atol=1e-12)
        assert np.linalg.norm(trajectory["rate"][basis.count :]) > 0
        assert trajectory["lower_source"].shape[-3:] == (2, 2, 3)
        np.testing.assert_allclose(
            trajectory["energy_rate"] + trajectory["boundary_power"].sum(axis=0), 0, atol=1e-12
        )
