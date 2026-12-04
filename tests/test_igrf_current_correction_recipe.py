"""Check a current-space correction on its own solved state."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def preparation(monkeypatch):
    """Load the numerical preparation without starting a solve."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("balanced_boundary_work")


@pytest.mark.parametrize("fingerprint", [None, "different-kernel"])
def test_upper_factor_reuse_rejects_old_source_integrals(preparation, tmp_path, fingerprint):
    """Old columns must not bypass a source quadrature repair."""
    from argparse import Namespace

    factor = tmp_path / "upper"
    factor.mkdir()
    geometry = tmp_path / "geometry.npz"
    geometry.write_bytes(b"geometry")
    source = str(preparation.UPPER_SOURCES[0])
    provenance = {str(p): preparation.digest(p) for p in preparation.UPPER_SOURCES}
    if fingerprint is None:
        provenance.pop(source)
    else:
        provenance[source] = fingerprint
    manifest = factor / "inputs.json"
    manifest.write_text(json.dumps(dict(provenance=provenance, upper_rule=[2, 1, 2])))
    parent = tmp_path / "parent.json"
    parent.write_text(
        json.dumps(
            dict(
                upper_factor_directory=str(factor),
                provenance={str(manifest): preparation.digest(manifest)},
            )
        )
    )
    with pytest.raises(ValueError, match="rebuild without --parent-factor"):
        preparation.parent_upper_samples(
            Namespace(parent_factor=factor, upper_rule=[2, 1, 2]),
            dict(steady=str(parent.with_suffix(".npz"))),
            np.arange(2),
            geometry,
        )


@pytest.mark.parametrize("enriched", [False, True])
def test_upper_rebuild_evaluates_retained_columns_too(
    preparation, tmp_path, monkeypatch, enriched
):
    """Omitting a parent factor rebuilds all physical columns."""
    path, output = tmp_path / "preparation.json", tmp_path / "rebuilt"
    geometry = tmp_path / "geometry.npz"
    geometry.write_bytes(b"geometry")
    np.savez(
        path.with_suffix(".npz"),
        retained=np.arange(2 if enriched else 3),
        added_current=np.array([2] if enriched else [], dtype=int),
        added_lower_potential=np.array([], dtype=int),
        added_upper_potential=np.array([], dtype=int),
        steady=np.zeros(3),
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.ones((1, 1)),
        coordinates=np.zeros((14, 1)),
        current_amplitudes=np.zeros((14, 1)),
        cap_coordinates=np.empty((0, 0)),
    )
    path.write_text(
        json.dumps(
            dict(
                arrays_sha256=preparation.digest(path.with_suffix(".npz")),
                geometry=str(geometry),
                provenance={str(geometry): preparation.digest(geometry)},
            )
        )
    )
    table = dict(
        points=np.array([[preparation.OUTER, 0, 0]]),
        labels=np.array([[0.2, 0, 0]]),
        weights=np.ones(1),
    )
    monkeypatch.setattr(preparation, "verify_worker_environment", lambda workers: None)
    monkeypatch.setattr(preparation, "load_tube_geometry", lambda path: {})
    monkeypatch.setattr(preparation, "chart_quadrature", lambda *args, **kwargs: table)
    monkeypatch.setattr(preparation, "igrf_snapshot", lambda: lambda x: (np.array([[1.0, 0, 0]]),))
    visited = []

    def fields(h, geometry, table, indices, order):
        visited.append(indices.copy())
        return np.zeros((1, 3, len(indices)))

    monkeypatch.setattr(preparation, "upper_boundary_fields", fields)
    monkeypatch.setattr(preparation, "boundary_electric", lambda f, x, B: (B, B, np.zeros_like(x)))
    factor, drive = np.arange(6.0).reshape(3, 2), np.arange(7.0, 10.0)
    monkeypatch.setattr(preparation, "upper_work_factor", lambda *args: (factor, drive))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--preparation",
            str(path),
            "--stage",
            "upper",
            "--upper-rule",
            "2",
            "1",
            "2",
            "--output",
            str(output),
        ],
    )
    preparation.main()
    np.testing.assert_array_equal(visited, [[1, 2]])
    np.testing.assert_array_equal(
        np.load(output / "upper-000.npy"), np.column_stack((factor, drive))
    )


@pytest.mark.parametrize("failure", [None, "lower", "upper", "solve", "hodge"])
def test_current_correction_gates_each_stage_and_observes_the_new_state(tmp_path, failure):
    """Use cheap processes to test failure propagation and arguments."""
    relative = Path("docs/validation/igrf_interface_transmission_2026-10-24")
    recipe = Path(__file__).parents[1] / relative / "cap-current-p24-m32-log32-20261113-run.sh"
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    for suffix in ("json", "npz"):
        (directory / f"cap-current-p24-m32-log32-20261113.{suffix}").write_text("fixture")
    calls, launcher = tmp_path / "calls.jsonl", tmp_path / "python-stub"
    launcher.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "if sys.argv[1] == '-c': sys.exit(0)\n"
        "args = sys.argv[2:] if sys.argv[1] == '-u' else sys.argv[1:]\n"
        "name = pathlib.Path(args[0]).stem\n"
        "stage = args[args.index('--stage')+1] if '--stage' in args else "
        "'solve' if name == 'balanced_validation_run' else "
        "'hodge' if name == 'upper_hodge_check' else 'attribution'\n"
        "with open(os.environ['AUDIT_CALLS'], 'a') as f:\n"
        "    f.write(json.dumps([stage, *args]) + '\\n')\n"
        "sys.exit(3 if stage == os.environ['AUDIT_FAILURE'] else 0)\n"
    )
    launcher.chmod(0o755)
    process = subprocess.run(
        ["bash", str(recipe)],
        cwd=tmp_path,
        env=dict(
            os.environ, PYTHON=str(launcher), AUDIT_CALLS=str(calls), AUDIT_FAILURE=failure or ""
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    stages = [c[0] for c in commands]
    assert (process.returncode == 0) == (failure is None), process.stderr
    assert {"lower", "upper"}.issubset(stages)
    if failure in ("lower", "upper"):
        assert "solve" not in stages
        return
    solve = next(c for c in commands if c[0] == "solve")
    assert "--joint-only" in solve
    assert solve[solve.index("--preparation") + 1].endswith("p24-m32-log32-20261113.json")
    if failure == "solve":
        assert "hodge" not in stages
        return
    for c in commands:
        if c[0] in ("hodge", "attribution"):
            assert c[c.index("--validation") + 1].endswith(
                "p24-m32-log32-solve-20261113-validation.json"
            )
    assert ("attribution" in stages) == (failure != "hodge")
