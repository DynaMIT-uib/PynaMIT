"""The audit recipe uses one resolved history and stops on failures."""

import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("failure", [None, "potential_band_audit", "steady_work_refinement"])
def test_full_potential_band_recipe_uses_only_the_new_corrected_state(tmp_path, failure):
    """Stop on failed solves and observe only the new state."""
    relative = Path("docs/validation/igrf_interface_transmission_2026-10-24")
    recipe = Path(__file__).parents[1] / relative / "potential-full-band-20261111-run.sh"
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    for suffix in ("npz", "json"):
        (directory / f"potential-full-band-m36-20261111.{suffix}").write_text("fixture")
    calls = tmp_path / "calls.jsonl"
    stub = tmp_path / "numerical_step.py"
    stub.write_text(
        "import json, os, pathlib, sys\n"
        "name = pathlib.Path(sys.argv[0]).stem\n"
        "with open(os.environ['AUDIT_CALLS'], 'a') as f:\n"
        "    f.write(json.dumps([name, *sys.argv[1:]]) + '\\n')\n"
        "sys.exit(3 if name == os.environ['AUDIT_FAILURE'] else 0)\n"
    )
    stages = [
        "potential_band_audit",
        "steady_work_refinement",
        "potential_faraday_check",
        "steady_current_comparison",
        "potential_band_paths",
        "dynamic_boundary_power",
    ]
    for name in stages:
        (directory / f"{name}.py").symlink_to(stub)
    result = subprocess.run(
        ["bash", str(recipe)],
        cwd=tmp_path,
        env=dict(
            os.environ, PYTHON=sys.executable, AUDIT_CALLS=str(calls), AUDIT_FAILURE=failure or ""
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    expected = stages if failure is None else stages[: stages.index(failure) + 1]
    assert [command[0] for command in commands] == expected
    assert (result.returncode == 0) == (failure is None), result.stderr
    corrected = str(relative / "potential-full-band-m36-corrected-20261111.npz")
    for command in commands[2:]:
        assert "--history" not in command
        option = "--after" if command[0] == "potential_band_paths" else "--steady"
        assert command[command.index(option) + 1] == corrected
    if failure is None:
        assert "--radial-degree" not in commands[-2]  # Complete native band.


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "poloidal_band_check",
        "source_completed_energy",
        "dynamic_history",
        "circuit_sheet_work",
    ],
)
def test_complete_current_recipe_gates_the_solve_and_uses_one_new_history(tmp_path, failure):
    """Run the shell recipe with cheap stand-ins, including failures."""
    relative = Path("docs/validation/igrf_interface_transmission_2026-10-24")
    recipe = Path(__file__).parents[1] / relative / "regional-current-gram-20261107-run.sh"
    directory = tmp_path / relative
    directory.mkdir(parents=True)
    calls = tmp_path / "calls.jsonl"
    stub = tmp_path / "numerical_step.py"
    stub.write_text(
        "import json, os, pathlib, sys\n"
        "name = pathlib.Path(sys.argv[0]).stem\n"
        "with open(os.environ['AUDIT_CALLS'], 'a') as f:\n"
        "    f.write(json.dumps([name, *sys.argv[1:]]) + '\\n')\n"
        "sys.exit(3 if name == os.environ['AUDIT_FAILURE'] else 0)\n"
    )
    modules = (
        "poloidal_band_check current_energy_assembly source_completed_energy dynamic_history "
        "nested_ribbon_balance dynamic_patch_checks dynamic_potential_flux dynamic_current_flux "
        "lower_patch_comparison circuit_matrix_work circuit_sheet_work circuit_toroidal_work "
        "apex_line_work circuit_poloidal_tail retained_current_balance retained_current_energy "
        "dynamic_upper_checks dynamic_volume_energy dynamic_boundary_power"
    ).split()
    for name in modules:
        (directory / f"{name}.py").symlink_to(stub)
    result = subprocess.run(
        ["bash", str(recipe)],
        cwd=tmp_path,
        env=dict(
            os.environ, PYTHON=sys.executable, AUDIT_CALLS=str(calls), AUDIT_FAILURE=failure or ""
        ),
        capture_output=True,
        text=True,
        timeout=30,
    )
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    names = [command[0] for command in commands]
    assert (result.returncode == 0) == (failure is None), result.stderr
    prefix = [
        "poloidal_band_check",
        "poloidal_band_check",
        "current_energy_assembly",
        "source_completed_energy",
        "dynamic_history",
    ]
    if failure in prefix:
        assert names == prefix[: prefix.index(failure) + 1]
        return
    assert names[:5] == prefix
    if failure:
        assert "circuit_sheet_work" in names
        assert "circuit_toroidal_work" not in names
    else:
        assert set(names) == set(modules)
        assert names.count("dynamic_potential_flux") == 8
        assert names.count("dynamic_current_flux") == 8
        assert names.count("dynamic_boundary_power") == 2
    history = str(relative / "regional-current-gram-20261107-l256-history.npz")
    for command in commands[5:]:
        if "--history" in command:
            assert command[command.index("--history") + 1] == history
    ribbon = next(c for c in commands if c[0] == "nested_ribbon_balance")
    assert ribbon[ribbon.index("--relative-order") + 1] == "96"


@pytest.mark.parametrize(
    "changed", [None, "sheet", "history", "band", "units", "incomplete", "families"]
)
def test_current_band_gate_checks_both_tests_and_every_rate_family(monkeypatch, tmp_path, changed):
    """Reject sheet-only errors that pass the closed-current test."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "poloidal_band_check.py"))["main"]
    matrix, history, observer, output = [
        tmp_path / f"{s}.json" for s in ("matrix", "history", "observer", "output")
    ]
    gram = np.array([[2.0, 0.5], [0.5, 3.0]])
    by_degree = np.zeros((4, 2, 8))
    by_degree[3, :, :2] = gram
    # Both tests retain all three rate-source families, including
    # signed cancellations. Columns within a family are the two times.
    by_degree[3, 0, 2:] = [0.5, -0.25, 2, 0.25, 0.5, -0.5]
    by_degree[3, 1, 2:] = [1, 0.75, 4, 1, 1.5, 1]
    definition = dict(
        complete=True,
        history_sha256="history",
        times_s=[5, 20],
        options=dict(rule=[3, 80, 176, 576]),
        test_coordinates=np.eye(2).tolist(),
        rate_to_V=1,
        pairings_by_degree=by_degree.tolist(),
    )
    matrix_report = dict(
        reference_sha256="trial", geometry_sha256="geometry", rule=[3, 3, 80, 176, 576]
    )
    if changed == "sheet":
        gram[1, 1] += 1e-4
    elif changed == "history":
        definition["history_sha256"] = "another history"
    elif changed == "band":
        matrix_report["rule"][0] = 2
    elif changed == "units":
        definition["rate_to_V"] = 2
    elif changed == "incomplete":
        definition["complete"] = False
    elif changed == "families":
        definition["pairings_by_degree"] = by_degree[:, :, :-1].tolist()
    observer.write_text(json.dumps(definition))

    def read_arrays(path, provenance):
        if path == matrix:
            return dict(current_with_image=gram), matrix_report
        assert path == history
        return (
            dict(times=np.array([5, 20]), rate=np.array([[17, 23, 1, 2], [19, 29, -0.5, 1]])),
            dict(
                sha256="history",
                reference_sha256="trial",
                geometry_sha256="geometry",
                options=dict(reference="reference.npz"),
            ),
        )

    monkeypatch.setitem(main.__globals__, "read_arrays", read_arrays)
    monkeypatch.setitem(
        main.__globals__, "read_steady", lambda path: ({}, {}, dict(sha256="trial"))
    )
    monkeypatch.setitem(
        main.__globals__, "saved_current_coordinates", lambda h: (np.eye(2), np.zeros((1, 2)))
    )
    monkeypatch.setitem(main.__globals__, "MAGNETIC_SCALE_T", 1)
    monkeypatch.setitem(main.__globals__, "REFERENCE_RADIUS_M", 1)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check",
            "--history",
            str(history),
            "--matrix",
            str(matrix),
            "--family-observer",
            str(observer),
            "--band",
            "3",
            "3",
            "--output",
            str(output),
        ],
    )
    if changed is not None:
        with pytest.raises(SystemExit):
            main()
        if changed == "sheet":
            report = json.loads(output.read_text())
            assert not report["passed"]
            np.testing.assert_allclose(report["difference_V"][0], 0, atol=1e-14)
            assert np.max(np.abs(report["difference_V"][1])) > report["tolerance_V"]
        else:
            assert not output.exists()
    else:
        main()
        report = json.loads(output.read_text())
        assert report["passed"]
        np.testing.assert_allclose(report["assembled_V"], [[3, -0.5], [6.5, 2.75]])
        np.testing.assert_allclose(report["difference_V"], 0, atol=1e-14)
        np.testing.assert_allclose(report["test_gram_difference"], 0, atol=1e-14)


@pytest.mark.parametrize(
    "baseline_report,changed",
    [(True, name) for name in (None, "history", "columns", "times", "form")]
    + [
        (False, name)
        for name in (
            None,
            "form",
            "field_trial",
            "field_geometry",
            "energy_trial",
            "history_contents",
            "energy_contents",
            "energy_replaced",
        )
    ],
)
@pytest.mark.parametrize("relative", [False, True])
def test_fixed_field_potential_comparison_preserves_baseline(
    monkeypatch, tmp_path, baseline_report, changed, relative
):
    """Read fields and rates without an old observer or solution."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "dynamic_potential_pairing.py"))["main"]
    reference, history, energy, lower, fields, geometry = (
        tmp_path / f"{s}.npz"
        for s in ("absent-reference", "history", "energy", "lower", "fields", "geometry")
    )
    np.savez(geometry, unused=0)
    np.savez(history, rate=[[1, 2, 3], [1.25, 2.5, 3.5]], times=[0, 1])
    # No harmonic traces are needed to integrate the source moment.
    np.savez(energy, unused=0)
    np.savez(
        lower,
        gram=np.diag([4.0, 5.0, 6.0]),
        potential_amplitudes=[[1, 0, 0], [0, 1, 0]],
        current_amplitudes=[[0, 0, 1]],
    )
    np.savez(
        fields, trial_upper_interface_start=2, trial_upper_potential_coordinates=np.zeros((1, 0))
    )

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    identity = dict(reference_sha256="physical-trial", geometry_sha256=digest(geometry))
    fields.with_suffix(".json").write_text(
        json.dumps(
            dict(kind="magnetic-fields", sha256=digest(fields), geometry=str(geometry), **identity)
        )
    )
    energy.with_suffix(".json").write_text(
        json.dumps(
            dict(
                **identity,
                sha256=digest(energy),
                options=dict(lower_energy=str(lower), fields=str(fields)),
                provenance={str(lower): digest(lower)},
            )
        )
    )
    lower.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(lower), **identity)))
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                **identity,
                sha256=digest(history),
                options=dict(reference=str(reference), energy=str(energy)),
                provenance={str(p): digest(p) for p in (energy, energy.with_suffix(".json"))},
            )
        )
    )
    baseline = dict(
        history_sha256=digest(history),
        columns=[0],
        times=[0, 1],
        provenance={str(lower): digest(lower)},
        assembled_free_pairing=[[4, 5]],
    )
    if changed == "history":
        baseline["history_sha256"] = "different trajectory"
    elif changed == "columns":
        baseline["columns"] = [1]
    elif changed == "times":
        baseline["times"] = [0, 2]
    elif changed == "form":
        np.savez(lower, unused=1)
        lower.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(lower), **identity)))
    elif changed in ("field_trial", "field_geometry", "energy_trial"):
        report_path = (energy if changed == "energy_trial" else fields).with_suffix(".json")
        report = json.loads(report_path.read_text())
        report["geometry_sha256" if changed == "field_geometry" else "reference_sha256"] = (
            "different"
        )
        report_path.write_text(json.dumps(report))
    elif changed in ("history_contents", "energy_contents"):
        (history if changed == "history_contents" else energy).write_bytes(b"changed contents")
    elif changed == "energy_replaced":
        np.savez(energy, different_energy=1)
        report = json.loads(energy.with_suffix(".json").read_text())
        report["sha256"] = digest(energy)
        energy.with_suffix(".json").write_text(json.dumps(report))
    baseline_path, output = (tmp_path / f"{s}.json" for s in ("baseline", "out"))
    baseline_path.write_text(json.dumps(baseline))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pairing",
            "--history",
            str(history),
            "--fields",
            str(fields),
            "--columns",
            "0",
            *(["--baseline-report", str(baseline_path)] if baseline_report else []),
            "--order",
            "3",
            "--longitudes",
            "2",
            *(
                ["--relative-tolerance", "1e-10", "--absolute-tolerance", "1e-18"]
                if relative
                else ["--kernel-order", "4"]
            ),
            "--tied-source-order",
            "3",
            "--output",
            str(output),
        ],
    )
    monkeypatch.setitem(main.__globals__, "load_tube_geometry", lambda path: {})
    monkeypatch.setitem(
        main.__globals__,
        "potential_sources",
        lambda *a, **k: (np.zeros((2, 3)), np.zeros((2, 3)), np.ones((2, 3)), None),
    )
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        main.__globals__,
        "lifting_sources",
        lambda *a, **k: (np.zeros((0, 2, 3)), np.zeros((0, 2, 3)), np.zeros((0, 2, 2))),
    )
    monkeypatch.setitem(main.__globals__, "curve_pairing", lambda *a, **k: np.ones((1, 2)))

    def relative_pairing(*args, **options):
        assert options["rtol"] == 1e-10
        assert options["atol"] == 1e-18
        return np.ones((1, 2)), dict(absolute_error_estimate=1e-20, evaluations=200)

    monkeypatch.setitem(main.__globals__, "relative_curve_pairing", relative_pairing)
    if baseline_report:
        monkeypatch.setitem(
            main.__globals__,
            "read_form",
            lambda *a, **k: pytest.fail(
                "Reuse the frozen assembled moments, not their old implementation."
            ),
        )
    if changed:
        with pytest.raises((SystemExit, ValueError)):
            main()
        assert not output.exists()
    else:
        main()
        result = json.loads(output.read_text())
        assert result["assembled_free_pairing"] == baseline["assembled_free_pairing"]
        assert result["provenance"][str(lower)] == digest(lower)
        if baseline_report:
            assert result["provenance"][str(baseline_path)] == digest(baseline_path)
        assert result["direct_free_pairing"] == [[1, 1]]
        assert result["source_reintegration_defect"] == [[-3, -4]]
        assert result["reference_sha256"] == identity["reference_sha256"]
        assert result["geometry_sha256"] == identity["geometry_sha256"]
        assert result["options"]["history"] == str(history)
        assert result["options"]["fields"] == str(fields)
        assert "source_resolved_flux_pairing" not in result
        assert "truncated_free_pairing" not in result
        assert str(reference) not in result["provenance"]
        assert not reference.exists()
        assert not result["full_model_accepted"]
        assert result["relative_longitude_quadrature"] == (
            dict(absolute_error_estimate=1e-20, evaluations=200) if relative else None
        )


def test_source_continuation_uses_one_new_history_and_safe_threads(monkeypatch, capsys):
    """Keep every diagnostic on the re-solve, without nested BLAS."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.chdir(directory)
    monkeypatch.setattr(sys, "argv", ["continuation", "--coupling-pid", "1", "--dry-run"])
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("A dry run must not launch jobs.")
    )
    runpy.run_path(str(directory / "continue_source_completion.py"))["main"]()
    output = capsys.readouterr().out
    assert "balance ready" not in output
    assert "recipe complete" not in output
    commands = [shlex.split(line) for line in output.splitlines() if line.startswith("env ")]
    scripts = [next(Path(p).name for p in c if p.endswith(".py")) for c in commands]
    assert scripts[:5] == [
        "magnetic_fields.py",
        "source_completed_energy.py",
        "dynamic_history.py",
        "dynamic_weak_check.py",
        "lower_current_coupling.py",
    ]
    assert "magnetic_energy.py" not in scripts  # Other terms are already prepared.
    assert "poloidal_energy.py" not in scripts
    assert "near2048-f48.npz" in commands[1][commands[1].index("--coupling") + 1]
    fields = commands[0][commands[0].index("--output") + 1]
    assert commands[1][commands[1].index("--fields") + 1] == fields
    assert "--energy" not in commands[1]
    history = commands[2][commands[2].index("--output") + 1]
    energy = commands[1][commands[1].index("--output") + 1]
    assert commands[2][commands[2].index("--energy") + 1] == energy
    assert commands[4][commands[4].index("--energy") + 1] == energy
    balances = [i for i, name in enumerate(scripts) if name == "dynamic_faraday_balance.py"]
    assert balances == [9, 14]  # First result precedes the finer controls.
    outputs = [command[command.index("--output") + 1] for command in commands]
    assert len(outputs) == len(set(outputs))
    seen_electric = 0
    for command in commands:
        script = next(Path(word).name for word in command if word.endswith(".py"))
        settings = [word for word in command if word.startswith(("OMP_", "OPENBLAS_", "VECLIB_"))]
        threads = 8
        if "--electric-order" in command:
            threads = 1
            seen_electric += 1
        elif script == "volume_current_pairing.py":
            threads = 2
            start, stop = command.index("--fractions") + 1, command.index("--potential-longitudes")
            assert command[start:stop] == list(map(str, range(48)))
            assert "--rtol" in command and "--source-longitudes" not in command
        assert set(settings) == {
            f"OPENBLAS_NUM_THREADS={threads}",
            f"OMP_NUM_THREADS={threads}",
            f"VECLIB_MAXIMUM_THREADS={threads}",
        }
        if "--history" in command:
            assert command[command.index("--history") + 1] == history
        if script == "dynamic_potential_pairing.py":
            assert command[command.index("--fields") + 1] == fields
            assert "--columns" in command and "--weak-report" not in command
    assert seen_electric == 2
    for index, label in zip(balances, ("initial", "refined"), strict=True):
        command = commands[index]
        for option in ("--potential-report", "--electric-report"):
            assert command[command.index(option) + 1].endswith(f"-{label}.json")
        start, stop = command.index("--volume-reports") + 1, command.index("--output")
        assert len(command[start:stop]) == 2
        assert all(p.endswith(f"-{label}.json") for p in command[start:stop])

    volume = [c for c in commands if any(p.endswith("/volume_current_pairing.py") for p in c)]
    assert [c[c.index("--source-order") + 1] for c in volume] == ["40", "40", "64", "64"]
    assert [c[c.index("--rtol") + 1] for c in volume] == ["1e-06", "1e-06", "1e-08", "1e-08"]


@pytest.mark.parametrize("full_checks", [False, True])
@pytest.mark.parametrize("preparation", ["--relative-potential", "--relative-current"])
def test_relative_recipe_rebuilds_then_checks_one_history(
    monkeypatch, capsys, full_checks, preparation
):
    """Independent observers must use the new energy and trajectory."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.chdir(directory)
    monkeypatch.setattr(
        sys,
        "argv",
        ["continuation", preparation, "--dry-run"] + (["--full-checks"] if full_checks else []),
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("A dry run must not launch jobs.")
    )
    runpy.run_path(str(directory / "continue_source_completion.py"))["main"]()
    commands = [
        shlex.split(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("env ")
    ]
    scripts = [next(Path(p).name for p in c if p.endswith(".py")) for c in commands]
    current = preparation == "--relative-current"
    assert scripts[:3] == [
        "lower_current_coupling.py" if current else "weak_potential_energy.py",
        "source_completed_energy.py",
        "dynamic_history.py",
    ]
    prepare, assemble, solve = commands[:3]
    prepared_form = prepare[prepare.index("--output") + 1]
    energy = assemble[assemble.index("--output") + 1]
    history = solve[solve.index("--output") + 1]
    assert prepare[prepare.index("--relative-order") + 1] == "96"
    if current:
        assert prepare[prepare.index("--workers") + 1] == "4"
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            assert f"{key}=1" in prepare
        assert prepare[prepare.index("--potential-longitudes") + 1] == "256"
        assert assemble[assemble.index("--coupling") + 1] == prepared_form
        assert prepare[prepare.index("--sheet-pairing") + 1].endswith(
            "lower-current-full-q16-s40-n128-near2048-f48.npz"
        )
        assert "weak_potential_energy.py" not in scripts
        assert assemble[assemble.index("--lower-energy") + 1].endswith(
            "lower-relative-q16-n192-r96-t80.npz"
        )
        assert prepare[prepare.index("--energy") + 1].endswith(
            "magnetic-energy-relative-potential-l96.npz"
        )
    else:
        assert "--all-potentials" in prepare and "--fields" in prepare
        assert prepare[prepare.index("--longitudes") + 1] == "192"
        assert assemble[assemble.index("--lower-energy") + 1] == prepared_form
    assert solve[solve.index("--energy") + 1] == energy
    outputs = [c[c.index("--output") + 1] for c in commands]
    assert len(outputs) == len(set(outputs))
    assert all("relative" in p for p in outputs)
    for command, script in zip(commands, scripts, strict=True):
        if "--history" in command:
            assert command[command.index("--history") + 1] == history
        if "--energy" in command and command is not prepare:
            assert command[command.index("--energy") + 1] == energy
        if script == "dynamic_potential_pairing.py":
            assert "--relative-tolerance" in command
            assert "--relative-order" not in command and "--kernel-order" not in command
            assert (
                command[command.index("--fields") + 1] == assemble[assemble.index("--fields") + 1]
            )
            assert "--columns" in command and "--weak-report" not in command
        if "--workers" in command:
            assert "OPENBLAS_NUM_THREADS=1" in command
    assert scripts.count("dynamic_faraday_balance.py") == 2
    for script in (
        "dynamic_patch_checks.py",
        "dynamic_upper_checks.py",
        "dynamic_ribbon_checks.py",
        "dynamic_boundary_power.py",
    ):
        assert scripts.count(script) == int(full_checks)
    assert scripts.count("dynamic_volume_energy.py") == 2 * int(full_checks)
    if not full_checks:
        assert scripts[-1] == "dynamic_faraday_balance.py"
    for command in commands:
        if any(p.endswith("/dynamic_boundary_power.py") for p in command):
            assert command[command.index("--volume-report") + 1] in {
                str(Path(p).with_suffix(".json")) for p in outputs
            }
        if any(p.endswith("/dynamic_volume_energy.py") for p in command):
            assert command[command.index("--output") + 1].endswith(".npz")


def test_current_pilot_does_not_launch_full_rebuild(monkeypatch, capsys):
    """One logged slice must not trigger a re-solve."""
    script = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py"
    )
    monkeypatch.setattr(
        sys, "argv", ["continuation", "--relative-current", "--pilot", "--dry-run"]
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: pytest.fail("A dry run must not launch jobs.")
    )
    runpy.run_path(str(script))["main"]()
    output = capsys.readouterr().out
    commands = [shlex.split(line) for line in output.splitlines() if line.startswith("env ")]
    assert len(commands) == 1
    command = commands[0]
    assert any(p.endswith("/lower_current_coupling.py") for p in command)
    assert command[command.index("--stop-after-volume-slices") + 1] == "1"
    assert command[command.index("-X") + 1] == "faulthandler"
    assert "Dry run only; no work was launched." in output


@pytest.mark.parametrize(
    "options",
    [["--relative-potential", "--pilot"], ["--relative-current", "--pilot", "--full-checks"]],
)
def test_current_pilot_rejects_unbounded_combinations(monkeypatch, options):
    """A pilot cannot silently select another or broader calculation."""
    script = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py"
    )
    monkeypatch.setattr(sys, "argv", ["continuation", *options])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(script))["main"]()
    assert error.value.code == 2


@pytest.mark.parametrize("problem", [None, "contents", "incomplete", "missing"])
def test_continuation_resume_reuses_verified_prefix_and_preserves_logs(
    monkeypatch, tmp_path, problem
):
    """Resume without repeating the prepared energy form."""
    script = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py"
    )
    main = runpy.run_path(str(script))["main"]
    directory = tmp_path / "docs/validation/experiment"
    directory.mkdir(parents=True)
    monkeypatch.setitem(main.__globals__, "__file__", str(directory / script.name))
    lower = directory / "regional-closed-m28-lower-relative-q16-n192-r96-t80.npz"
    if problem != "missing":
        np.savez(lower, gram=np.eye(2))
        lower.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=hashlib.sha256(lower.read_bytes()).hexdigest(),
                    complete=problem != "incomplete",
                )
            )
        )
        if problem == "contents":
            np.savez(lower, gram=2 * np.eye(2))
    output = directory / "regional-closed-m28-magnetic-energy-relative-potential-l96.npz"
    log = output.with_suffix(".log")
    log.write_text("Earlier failed attempt, preserved.\n")
    monkeypatch.setattr(
        sys, "argv", ["continuation", "--relative-potential", "--resume-at", output.name]
    )
    monkeypatch.chdir(tmp_path)
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        assert kwargs["check"]
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", execute)
    from types import SimpleNamespace

    monkeypatch.setattr(
        main.__globals__["shutil"], "disk_usage", lambda path: SimpleNamespace(free=40 * 2**30)
    )
    error = (
        subprocess.CalledProcessError
        if problem is None
        else FileNotFoundError
        if problem == "missing"
        else ValueError
    )
    with pytest.raises(error):
        main()
    assert log.read_text().startswith("Earlier failed attempt, preserved.\n")
    assert len(commands) == (1 if problem is None else 0)
    if commands:
        assert any(Path(p).name == "source_completed_energy.py" for p in commands[0])
        assert "source_completed_energy.py" in log.read_text()


def test_continuation_resume_requires_a_known_stage(monkeypatch, capsys):
    """Reject a mistyped resume point instead of doing no work."""
    script = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py"
    )
    monkeypatch.chdir(script.parent)
    monkeypatch.setattr(
        sys,
        "argv",
        ["continuation", "--relative-potential", "--resume-at", "unknown.npz", "--dry-run"],
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("No jobs in a dry run."))
    with pytest.raises(SystemExit, match="2"):
        runpy.run_path(str(script))["main"]()
    assert "No stage produces unknown.npz" in capsys.readouterr().err


@pytest.mark.parametrize("failure", ["preparation", "space", "existing", "energy"])
def test_source_continuation_stops_without_overwrite_or_repair(monkeypatch, tmp_path, failure):
    """Failed preparation or energy must not start diagnostics."""
    from types import SimpleNamespace

    script = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/continue_source_completion.py"
    )
    main = runpy.run_path(str(script))["main"]
    directory = tmp_path / "docs/validation/experiment"
    directory.mkdir(parents=True)
    monkeypatch.setitem(main.__globals__, "__file__", str(directory / script.name))
    monkeypatch.setattr(sys, "argv", ["continuation", "--coupling-pid", "123"])
    monkeypatch.setattr(
        main.__globals__["shutil"],
        "disk_usage",
        lambda path: SimpleNamespace(free=(10 if failure == "space" else 40) * 2**30),
    )
    checked_pids = []

    def finished(pid, sig):
        assert sig == 0  # The waiter may inspect, never stop, the producer.
        checked_pids.append(pid)
        raise ProcessLookupError

    monkeypatch.setattr(main.__globals__["os"], "kill", finished)
    if failure != "preparation":
        path = directory / "regional-closed-m28-lower-current-full-q16-s40-n128-near2048-f48.npz"
        path.write_bytes(b"completed preparation")
        path.with_suffix(".json").write_text("{}")
    protected = directory / "regional-closed-m28-magnetic-energy-near-source-l96.npz"
    if failure == "existing":
        protected.write_bytes(b"preserved evidence")
    commands = []

    def execute(command, **kwargs):
        assert kwargs["check"]
        commands.append(command)
        if any(Path(p).name == "dynamic_history.py" for p in command):
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", execute)
    expected = {
        "preparation": RuntimeError,
        "space": RuntimeError,
        "existing": FileExistsError,
        "energy": subprocess.CalledProcessError,
    }
    # main changes cwd, so restore it through monkeypatch as well.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(expected[failure]):
        main()
    assert len(commands) == (3 if failure == "energy" else 0)
    if failure == "existing":
        assert protected.read_bytes() == b"preserved evidence"
    assert checked_pids == ([] if failure in ("space", "existing") else [123])


def test_potential_work_action_error_is_coordinate_invariant(monkeypatch):
    """A small power change need not imply small equation errors."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    measure = runpy.run_path(str(directory / "potential_quadrature.py"))["potential_action_error"]
    reference = np.array([[3.0, 0.7], [-0.7, 2.0]])
    # Purely skew error is invisible to the total dissipated power.
    D = reference + np.array([[0.0, 0.4], [-0.4, 0.0]])
    state = np.array([0.4, -0.6])
    result = measure(D, reference, state)
    assert result["signed_relative_power_error"] == pytest.approx(0, abs=1e-15)
    assert result["relative_dual_equation_error"] > 0.1
    coordinates = np.array([[1.0, 0.3], [0.2, 1.4]])
    transformed = measure(
        coordinates.T @ D @ coordinates,
        coordinates.T @ reference @ coordinates,
        np.linalg.solve(coordinates, state),
    )
    for key in result:
        assert transformed[key] == pytest.approx(result[key], abs=1e-15)


def test_potential_quadrature_action_retains_all_hall_test_moments(monkeypatch):
    """Compare the linear-cost action to a separately assembled form."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    action = runpy.run_path(str(directory / "potential_quadrature.py"))["potential_work_action"]
    rng = np.random.default_rng(1569)
    K = rng.normal(size=(6, 3, 4))
    weights = rng.uniform(0.2, 1, 6)
    R = np.array([[2, 0.7, 0], [-0.7, 3, 0.2], [0, -0.2, 1]])
    amplitudes = rng.normal(size=4)
    table = dict(
        points=np.zeros((6, 3)),
        labels=np.column_stack((np.zeros(6), np.repeat([0, np.pi], 3), np.ones(6))),
        weights=weights,
        row=np.arange(6),
    )
    monkeypatch.setitem(action.__globals__, "chart_quadrature", lambda *args, **kwargs: table)
    monkeypatch.setitem(action.__globals__, "lower_surface_jacobian", lambda *args: None)
    monkeypatch.setitem(action.__globals__, "igrf_snapshot", lambda: None)

    def modes(trial, geometry, table, projection, *, lower, amplitudes):
        assert amplitudes.shape == (4, 1)  # Never form the dense work matrix.
        return K[table["row"]] @ amplitudes

    monkeypatch.setitem(action.__globals__, "potential_boundary_modes", modes)
    monkeypatch.setitem(
        action.__globals__,
        "boundary_electric",
        lambda field, points, current, **kwargs: (
            current,
            np.einsum("cd,pdi->pci", R, current),
            np.zeros_like(points),
        ),
    )
    monkeypatch.setitem(
        action.__globals__,
        "potential_work_moments",
        lambda trial, geometry, table, projection, E, **kwargs: np.einsum(
            "pci,pc,p->i", K[table["row"]], E, table["weights"]
        ),
    )
    h = dict(
        trial_lower_interface_intervals=2, trial_upper_interface_start=4, trial_projection=None
    )
    result = action(h, {}, amplitudes, order=12, longitudes=2)
    D = np.einsum("pci,cd,pdj,p->ij", K, R, K, weights)
    np.testing.assert_allclose(result, D @ amplitudes, atol=3e-15)
    assert np.linalg.norm(D - D.T) > 1


def test_added_potential_test_norm_removes_retained_overlap(monkeypatch):
    """Overlapping tests must not hide their new directions."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    measure = runpy.run_path(str(directory / "work_residual.py"))["additional_test_residual"]
    old = np.array([[1.0], [0.0], [0.0]])
    added = np.array([[3.0, -2.0], [0.02, 0.0], [0.0, 0.03]])
    electric = np.array([0.1, 0.4, -0.6])
    power = electric @ electric
    result = measure(
        old.T @ old, old.T @ added, added.T @ added, old.T @ electric, added.T @ electric, power
    )
    assert result["positive_metric"]
    assert result["relative_dual_work"] == pytest.approx(
        np.linalg.norm(electric[1:]) / np.sqrt(power)
    )
    change = np.array([[1.2, 0.3], [-0.2, 0.7]])
    added = added @ change
    transformed = measure(
        old.T @ old, old.T @ added, added.T @ added, old.T @ electric, added.T @ electric, power
    )
    assert transformed["relative_dual_work"] == pytest.approx(result["relative_dual_work"])
    singular = measure(np.eye(1), np.ones((1, 1)), np.ones((1, 1)), np.zeros(1), np.ones(1), 1.0)
    assert not singular["positive_metric"]
    assert singular["relative_dual_work"] is None


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("cap_tests", [False, True])
@pytest.mark.parametrize("cap_knots", [(), (0.125, 0.375)])
def test_weak_test_selection_keeps_complete_physical_field(
    monkeypatch, workers, cap_tests, cap_knots
):
    """Optional test functions never remove currents from the state."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    check = runpy.run_path(str(directory / "steady_check.py"))["lower_weak_tests"]
    rng = np.random.default_rng(2809)
    normal = rng.normal(size=(6, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    weights = rng.uniform(0.2, 1.0, 6)
    rule = dict(
        points=INNER * normal,
        labels=np.column_stack((np.full(6, 0.4), np.repeat([0.0, np.pi], 3), np.ones(6))),
        weights=weights,
        row=np.arange(6),
    )
    fields = rng.normal(size=(6, 3))
    tests = rng.normal(size=(6, 3, 2))
    gradients = rng.normal(size=(6, 3, 2))
    resistance = np.array([[2.0, 0.7, 0.0], [-0.7, 3.0, 0.0], [0.0, 0.0, 1.0]])
    electric = fields @ resistance.T
    h = dict(
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_longitude_degree=0,
        trial_lower_interface_intervals=1,
        trial_lower_closed_knots=np.array([0.23, 0.71]),
        trial_lower_cap_knots=np.array(cap_knots),
        trial_projection=None,
        cap_coordinates=np.ones((1, 1)),
        coordinates=np.ones((2, 1)),
        current_amplitudes=np.eye(2),
        current_degree=0,
        current_longitude_degree=0,
        lower_source_representation=np.array("direct-green"),
        steady=np.arange(4.0),
    )

    def quadrature(*args, **kwargs):
        np.testing.assert_array_equal(kwargs["radial_breakpoints"]["closed"], [0.23, 0.71])
        np.testing.assert_array_equal(kwargs["radial_breakpoints"]["cap"], cap_knots)
        return rule

    monkeypatch.setitem(check.__globals__, "chart_quadrature", quadrature)
    monkeypatch.setitem(check.__globals__, "lower_surface_jacobian", lambda *a: None)
    field_calls, green_calls = [], []

    def boundary_values(state, geometry, field, table, **kwargs):
        assert state is h  # Both paths evaluate the unchanged full state.
        field_calls.append(table["row"])
        rows = table["row"]
        return fields[rows], electric[rows], None

    def green(geometry, table, amplitudes, **kwargs):
        green_calls.append(table["row"])
        return None, gradients[table["row"]]

    monkeypatch.setitem(check.__globals__, "boundary_values", boundary_values)
    monkeypatch.setitem(check.__globals__, "lower_current_potential", green)
    monkeypatch.setitem(
        check.__globals__,
        "potential_work_moments",
        lambda trial, geometry, table, projection, E, **kwargs: np.einsum(
            "pci,pc,p->i", tests[table["row"]], E, table["weights"]
        ),
    )
    monkeypatch.setitem(
        check.__globals__,
        "boundary_electric",
        lambda field, points, K, **kwargs: (K, np.einsum("cd,pdi->pci", resistance, K), None),
    )
    result = check(
        h,
        {},
        None,
        order=4,
        longitudes=2,
        closed_knots=[],
        source_order=8,
        cap_m=0,
        cap_scalar_tests=cap_tests,
        workers=workers,
    )
    np.testing.assert_allclose(
        result["retained_moments"], np.einsum("pci,pc,p->i", tests, electric, weights)
    )
    assert result["lower_dissipation"] == pytest.approx(
        np.einsum("pc,pc,p->", fields, electric, weights)
    )
    assert len(field_calls) == 2
    assert len(green_calls) == (2 if cap_tests else 0)
    assert result["cap_scalar_tests"] is cap_tests
    if cap_tests:
        cap = np.cross(normal[..., None], gradients, axis=1)
        np.testing.assert_allclose(
            result["cap_scalar_moments"], np.einsum("pci,pc,p->i", cap, electric, weights)
        )
    else:
        assert result["cap_scalar_moments"] == []


def test_direct_sources_cannot_be_read_as_an_interpolant(monkeypatch, tmp_path):
    """Old energy tools must not invent a surrogate for a new trial."""
    from experiments.igrf.scalar_sources import lower_scalar_source, read_lower_scalar_sources

    state = dict(lower_source_representation=np.array("direct-green"))
    with pytest.raises(ValueError, match="no scalar interpolant"):
        lower_scalar_source(state, {})
    path = tmp_path / "direct.npz"
    np.savez(path, **state)
    with np.load(path) as saved, pytest.raises(ValueError, match="no scalar interpolant"):
        read_lower_scalar_sources(saved)


def test_direct_state_automatically_uses_green_fields_at_new_points(monkeypatch):
    """A reader must not need an extra flag to recover its model."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    evaluate = runpy.run_path(str(directory / "sources.py"))["boundary_values"]
    h = dict(
        lower_source_representation=np.array("direct-green"),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((3, 0)),
        trial_projection=None,
        current_amplitudes=np.array([[2.0], [3.0]]),
        lifting=np.ones((250, 1)),
        coordinates=np.zeros((350, 1)),
        current_degree=1,
        current_longitude_degree=0,
        steady=np.array([4.0]),
    )
    table = dict(points=np.array([[INNER, 0, 0]]))
    calls = []

    def green(geometry, table, amplitudes, **options):
        calls.append(amplitudes)
        gradient = np.array([[[0.0], [1.0], [2.0]]]) * len(calls)
        return np.zeros((1, 1)), gradient

    monkeypatch.setitem(evaluate.__globals__, "lower_current_potential", green)
    monkeypatch.setitem(
        evaluate.__globals__,
        "potential_boundary_modes",
        lambda *args, **kwargs: np.zeros((1, 3, 1)),
    )
    monkeypatch.setitem(
        evaluate.__globals__,
        "boundary_electric",
        lambda field, points, fields, **kwargs: (fields, fields, np.zeros((1, 3))),
    )
    K, E, _ = evaluate(h, {}, None, table, lower=True, source_order=16, cap_m=0)
    np.testing.assert_array_equal(calls[0], [[8.0], [12.0]])
    np.testing.assert_array_equal(calls[1], np.r_[np.zeros((100, 1)), 4 * np.ones((250, 1))])
    np.testing.assert_array_equal(K, [[0, -3, 4]])
    np.testing.assert_array_equal(E, K)


def test_radial_fac_uses_coefficient_columns_not_raw_upper_modes(monkeypatch):
    """A rectangular potential map must not shift the physical FACs."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    radial_current = runpy.run_path(str(directory / "sources.py"))["radial_current"]
    h = dict(
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.array([[1, 0], [0, 1], [1, 1]]),
        current_amplitudes=np.array([[1, 2], [2, -1], [-1, 1], [0, 2], [1, 0]]),
        current_degree=0,
        current_longitude_degree=0,
        closed_log_amplitudes=np.ones((1, 1)),
        closed_log_longitude_degree=0,
        steady=np.array([100.0, 200.0, 300.0, 3.0, 2.0, 0.4]),
    )
    angle = np.array([0.3, 0.6, 0.4, 0.7])
    points = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0]])
    table = dict(
        points=points,
        labels=np.column_stack((angle, np.zeros(4), np.ones(4))),
        region=np.array([0, 0, 1, 1]),
        leg=np.array([0, 1, 0, 1]),
    )

    def field(points):
        return (np.broadcast_to([2.0, 3.0, 5.0], points.shape),)

    # Closed alpha is shared by both legs, including its logarithm.
    # On each cap alpha = coefficient / sin(apex angle) for degree zero.
    alpha = np.r_[7 + 0.8 * np.log(np.cos(angle[:2])), [4, -1] / np.sin(angle[2:])]
    expected = alpha * np.array([5, -5, 2, -2])
    np.testing.assert_allclose(radial_current(h, field, table), expected, rtol=2e-14)


def test_faraday_scale_check_uses_direct_state_and_requested_source_order(monkeypatch, tmp_path):
    """An old diagnostic must not recreate the discarded interpolant."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "faraday_scale_check.py"))["main"]
    h = dict(
        lower_source_representation=np.array("direct-green"),
        trial_lower_interface_logarithmic=True,
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_longitude_degree=0,
        trial_lower_interface_intervals=4,
        trial_lower_interface_order=5,
        trial_projection=None,
        current_amplitudes=np.empty((350, 0)),
        coordinates=np.empty((350, 0)),
        steady=np.empty(0),
    )
    monkeypatch.setitem(
        main.__globals__,
        "read_steady",
        lambda path: (h, {"closed": {}}, dict(physical_options=dict(cap_longitude_degree=12))),
    )
    monkeypatch.setitem(
        main.__globals__,
        "lower_scalar_source",
        lambda *a, **k: pytest.fail("A direct state has no source interpolant"),
    )
    monkeypatch.setitem(
        main.__globals__,
        "lower_potential_coefficients",
        lambda *a: (np.empty((0, 1)), np.zeros((30, 1))),
    )
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        main.__globals__,
        "tube_jacobian",
        lambda g, labels: (np.ones((len(labels), 2, 3)), np.ones((len(labels), 3, 2, 3))),
    )

    def check_boundary(*args, **kwargs):
        assert kwargs["lower_sources"] is None
        assert kwargs["source_order"] == 48
        raise RuntimeError("reached direct physical evaluation")

    monkeypatch.setitem(main.__globals__, "boundary_values", check_boundary)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scale-check",
            "--steady",
            "state.npz",
            "--regions",
            "closed",
            "--source-order",
            "48",
            "--distances",
            "0.00375",
            "--output",
            str(tmp_path / "check.json"),
        ],
    )
    with pytest.raises(RuntimeError, match="reached direct physical evaluation"):
        main()


@pytest.mark.parametrize("paired", [False, True])
def test_faraday_log_coefficient_includes_the_actual_tied_potential(monkeypatch, tmp_path, paired):
    """A paired Hall lifting cancels its FAC's leading log curl."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "faraday_scale_check.py"))["main"]
    h = dict(
        lower_source_representation=np.array("direct-green"),
        trial_lower_interface_logarithmic=True,
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_longitude_degree=0,
        trial_lower_interface_intervals=4,
        trial_lower_interface_order=5,
        trial_projection=None,
        current_amplitudes=np.empty((350, 0)),
        coordinates=np.empty((350, 0)),
        closed_log_amplitudes=np.ones((5, 1)),
        closed_log_longitude_degree=0,
        closed_log_steady_lifting=paired,
        steady=np.ones(1),
    )
    monkeypatch.setitem(
        main.__globals__,
        "read_steady",
        lambda path: (
            h,
            {"closed": {}},
            dict(sha256="manufactured", physical_options=dict(cap_longitude_degree=0)),
        ),
    )
    monkeypatch.setitem(
        main.__globals__,
        "lower_potential_coefficients",
        lambda *a: (np.empty((0, 1)), np.zeros((30, 1))),
    )
    monkeypatch.setitem(
        main.__globals__,
        "igrf_snapshot",
        lambda: lambda points: (np.broadcast_to([2.0, 0.0, 0.0], points.shape), None),
    )
    monkeypatch.setitem(
        main.__globals__,
        "tube_jacobian",
        lambda g, labels: (
            np.broadcast_to([INNER, 0, 0], (len(labels), 2, 3)),
            np.broadcast_to(np.eye(3)[[1, 2, 0], None], (len(labels), 3, 2, 3)),
        ),
    )
    monkeypatch.setitem(
        main.__globals__,
        "boundary_values",
        lambda h, g, f, table, **kw: (
            np.ones_like(table["points"]),
            np.ones_like(table["points"]),
            np.ones((*table["points"].shape, 4)),
        ),
    )
    monkeypatch.setitem(
        main.__globals__,
        "lower_potential_traces",
        lambda h, g, table, p, **kw: (None, np.zeros((*table["points"].shape, 1))),
    )
    monkeypatch.setitem(main.__globals__, "radial_current", lambda h, f, table: np.zeros(9))
    resistance = np.array([[1, 0, 0], [0, 2, 0.7], [0, -0.7, 3]])
    monkeypatch.setitem(
        main.__globals__,
        "boundary_electric",
        lambda field, points, K, **kw: (K, np.einsum("cd,pdi->pci", resistance, K), None),
    )
    # n=e_x, across=e_y, along=e_z: -R_zy/R_zz = 0.7/3.
    monkeypatch.setitem(
        main.__globals__, "footprint_transmission_factor", lambda *a: np.array([0.7 / 3])
    )
    output = tmp_path / "check.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scale-check",
            "--steady",
            "state.npz",
            "--regions",
            "closed",
            "--longitudes",
            "0.7",
            "--distances",
            "0.03",
            "--output",
            str(output),
        ],
    )
    main()
    rows = json.loads(output.read_text())["rows"]
    assert len(rows) == 4
    for row in rows:
        current = row["predicted_current_curl_log_coefficient"]
        lifting = row["predicted_lifting_curl_log_coefficient"]
        # -R_zy * alpha_log * Br = -(-0.7) * 1 * 2.
        assert current == pytest.approx(1.4)
        assert lifting == pytest.approx(-current if paired else 0, abs=2e-15)
        assert row["predicted_total_curl_log_coefficient"] == pytest.approx(
            0 if paired else current, abs=2e-15
        )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("logarithmic", [False, True])
def test_direct_work_preserves_hall_cross_terms_and_reuses_only_quadrature_samples(
    monkeypatch, tmp_path, workers, logarithmic
):
    """Compare the assembled form with direct pointwise load work."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    import sources

    assemble = runpy.run_path(str(directory / "work.py"))["direct_boundary_work"]
    rng = np.random.default_rng(582)
    n = rng.normal(size=(8, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    weight = rng.uniform(0.2, 1, len(n))
    labels = np.column_stack((np.full(8, 0.7), np.repeat([0.0, np.pi], 4), np.ones(8)))
    rule = dict(
        points=INNER * n,
        labels=labels,
        weights=weight,
        region=np.repeat([0, 1], 4),
        leg=np.tile([0, 1], 4),
        row=np.arange(8),
    )
    free = rng.normal(size=(8, 3, 2))
    current = rng.normal(size=(8, 3, 3))
    lifting = rng.normal(size=(8, 3, 1))
    upper = rng.normal(size=(8, 3, 3))
    log_current, log_lifting = rng.normal(size=(2, 8, 3, 2))
    h = dict(
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.zeros((2, 2)),
        trial_lower_interface_intervals=4,
        trial_projection=None,
        coordinates=np.zeros((2, 1)),
        current_amplitudes=np.zeros((2, 3)),
        cap_longitude_degree=1,
    )
    if logarithmic:
        h.update(closed_log_amplitudes=np.zeros((15, 2)), closed_log_steady_lifting=True)
    monkeypatch.setitem(assemble.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(assemble.__globals__, "chart_quadrature", lambda *a, **k: rule)
    monkeypatch.setitem(assemble.__globals__, "lower_surface_jacobian", lambda *a: None)
    monkeypatch.setitem(
        assemble.__globals__,
        "potential_boundary_modes",
        lambda trial, geometry, table, projection, **k: free[table["row"]],
    )
    law = np.array([[2.0, 0.7, 0], [-0.7, 3.0, 0], [0, 0, 1.0]])
    drive = np.array([0.4, 0.7, -0.2])
    monkeypatch.setitem(
        assemble.__globals__,
        "boundary_electric",
        lambda field, points, modes, **k: (
            modes,
            np.einsum("cd,pdi->pci", law, modes),
            np.broadcast_to(drive, points.shape),
        ),
    )
    calls = []

    def lower_fields(geometry, table, trial, **kwargs):
        calls.append("lower")
        rows = table["row"]
        return dict(current_gradients=current[rows], lifting_gradients=lifting[rows])

    def upper_fields(geometry, table, trial, **kwargs):
        calls.append("upper")
        return upper[table["row"]]

    monkeypatch.setattr(sources, "lower_scalar_fields", lower_fields)
    monkeypatch.setattr(sources, "upper_current_fields", upper_fields)
    monkeypatch.setattr(
        sources,
        "closed_log_scalar_fields",
        lambda geometry, table, trial, **kwargs: dict(
            current_gradients=log_current[table["row"]],
            lifting_gradients=log_lifting[table["row"]],
        ),
    )
    arguments = dict(
        lower_order=4,
        upper_order=4,
        longitudes=2,
        source_order=8,
        checkpoint=tmp_path,
        workers=workers,
    )
    D, f = assemble(h, {}, **arguments)
    lower = current.copy()
    lower[..., :1] += np.cross(n[..., None], lifting, axis=1)
    if logarithmic:
        lower = np.concatenate(
            (lower, log_current + np.cross(n[..., None], log_lifting, axis=1)), axis=-1
        )
        upper = np.concatenate((upper, np.zeros_like(log_current)), axis=-1)
    count = 9 if logarithmic else 7
    expected_D, expected_f = np.zeros((count, count)), np.zeros(count)
    current_indices = list(range(4, count))
    for active, fields in (([0, 1] + current_indices, lower), ([2, 3] + current_indices, upper)):
        modes = np.concatenate((free, fields), axis=-1)
        expected_D[np.ix_(active, active)] += np.einsum(
            "pci,cd,pdj,p->ij", modes, law, modes, weight
        )
        expected_f[active] += np.einsum("pci,c,p->i", modes, drive, weight)
    np.testing.assert_allclose(D, expected_D, atol=2e-14)
    np.testing.assert_allclose(f, expected_f, atol=2e-14)
    potential_work = runpy.run_path(str(directory / "potential_quadrature.py"))["potential_work"]
    for key in (
        "igrf_snapshot",
        "chart_quadrature",
        "lower_surface_jacobian",
        "potential_boundary_modes",
        "boundary_electric",
    ):
        monkeypatch.setitem(potential_work.__globals__, key, assemble.__globals__[key])
    np.testing.assert_allclose(
        potential_work(h, {}, order=4, longitudes=2), expected_D[:2, :2], atol=2e-14
    )
    fixed_work = runpy.run_path(str(directory / "work_residual.py"))["lower_test_work"]
    for key in (
        "igrf_snapshot",
        "lower_surface_jacobian",
        "potential_boundary_modes",
        "boundary_electric",
    ):
        monkeypatch.setitem(fixed_work.__globals__, key, assemble.__globals__[key])
    state = rng.normal(size=7)
    components = np.stack(
        (current @ state[4:], np.cross(n, lifting[..., 0] * state[4]), free @ state[:2]), axis=-1
    )
    electric = np.einsum("cd,pdi->pci", law, components)
    electric = np.concatenate(
        (electric, np.broadcast_to(drive[None, :, None], (8, 3, 1))), axis=-1
    )
    added_gradient = rng.normal(size=(8, 3, 2))
    monkeypatch.setitem(
        fixed_work.__globals__,
        "refined_lower_potential_traces",
        lambda *a, **k: (None, added_gradient),
    )
    result = fixed_work(
        dict(
            h,
            steady=state,
            cap_coordinates=np.ones((1, 1)),
            trial_lower_interface_longitude_degree=0,
        ),
        {},
        dict(
            rule,
            current_gradients=current,
            lifting_gradients=lifting,
            closed_test_gradients=current,
        ),
        current=state[4:],
        lifting=state[4:5],
        closed_knots=[0.5],
    )
    moments, power = result["retained_moments"], result["power"]
    np.testing.assert_allclose(
        moments, np.einsum("pci,pcj,p->ij", free, electric, weight), atol=2e-14
    )
    np.testing.assert_allclose(
        # This separate fixed-work control has zero logarithmic
        # amplitudes; the complete log cross form is checked above.
        moments.sum(axis=1),
        expected_D[:2, :7] @ state + expected_f[:2],
        atol=2e-14,
    )
    np.testing.assert_allclose(
        power, np.einsum("pc,pc,p->", components.sum(axis=-1), electric.sum(axis=-1), weight)
    )
    np.testing.assert_allclose(
        result["closed_current_moments"], np.einsum("pci,pcj,p->ij", current, electric, weight)
    )
    for name, gradient in (("knot", added_gradient), ("cap_scalar", current[..., -2:])):
        test_current = np.cross(n[..., None], gradient, axis=1)
        test_electric = np.einsum("cd,pdi->pci", law, test_current)
        np.testing.assert_allclose(
            result[name + "_moments"], np.einsum("pci,pcj,p->ij", test_current, electric, weight)
        )
        np.testing.assert_allclose(
            result[name + "_norm_squared"],
            np.einsum("pci,pci,p->i", test_current, test_electric, weight),
        )
    assert not np.allclose(D, D.T)  # Hall is not symmetrized away.
    assert calls == ["lower", "lower", "upper", "upper"]
    again = assemble(h, {}, **arguments)
    assert len(calls) == 4
    for actual, expected in zip(again, (D, f), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_lower_scalar_maps_share_geometry_but_keep_each_physical_gradient(monkeypatch):
    """Both scalars use the same coordinate derivative, with no fit."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    prepare = runpy.run_path(str(directory / "work.py"))["lower_scalar_maps"]
    labels = np.stack(
        np.meshgrid([0.3, 1.0], [0.0, np.pi], [1.0], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    source = dict(
        points=np.ones((16, 3)),
        labels=np.tile(labels, (4, 1)),
        region=np.repeat([0, 1], 8),
        leg=np.tile(np.repeat([0, 1], 4), 2),
        current_longitude_degree=0,
        current_amplitudes=np.zeros((2, 3)),
        lifting=np.zeros((250, 2)),
    )
    rng = np.random.default_rng(692)
    for kind, count in (("current", 3), ("lifting", 2)):
        source[kind + "_values"] = rng.normal(size=(16, count))
        source[kind + "_gradients"] = rng.normal(size=(16, 3, count))
    tangent = np.array([[0.4, 1.2, -0.7], [1.4, -0.2, 0.3]])
    calls = []

    def jacobian(region, labels):
        calls.append(region)
        J = np.zeros((len(labels), 3, 2, 3))
        J[:, 0] = tangent
        return None, J

    monkeypatch.setitem(prepare.__globals__, "tube_jacobian", jacobian)
    monkeypatch.setitem(prepare.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        prepare.__globals__,
        "lower_potential_endpoints",
        lambda values, source, **kwargs: kwargs["mu_derivatives"],
    )
    monkeypatch.setitem(
        prepare.__globals__,
        "lower_footprint_derivatives",
        lambda geometry, source, gradients, endpoints, sheet, **kwargs: endpoints.copy(),
    )
    result = prepare(source, dict(closed="closed", cap="cap"))
    assert calls == ["closed", "cap"]
    for kind in ("current", "lifting"):
        expected = np.empty_like(source[kind + "_values"])
        for region in (0, 1):
            rows = source["region"] == region
            angle = source["labels"][rows, 0]
            dmu = np.cos(angle)
            if region == 0:
                dmu *= (
                    INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(angle) ** 2) ** 1.5
                )
            expected[rows] = (
                np.einsum(
                    "pc,pcf->pf", tangent[source["leg"][rows]], source[kind + "_gradients"][rows]
                )
                / dmu[:, None]
            )
        np.testing.assert_array_equal(result[f"lower_{kind}_values"], source[kind + "_values"])
        for suffix in ("slopes", "endpoints", "footprint_derivatives"):
            np.testing.assert_array_equal(result[f"lower_{kind}_{suffix}"], expected)


@pytest.mark.parametrize(
    ("rows", "requested_m", "message"),
    [(42, 1, "differs from the saved"), (40, 3, "rows do not match")],
)
def test_cap_current_metadata_rejects_reinterpretation(rows, requested_m, message):
    """The 42 rows of p5/m3 must not silently become p13/m1."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    evaluate = runpy.run_path(str(directory / "sources.py"))["upper_current_fields"]
    trial = dict(cap_coordinates=np.zeros((rows, 14)), cap_degree=5, cap_longitude_degree=3)
    with pytest.raises(ValueError, match=message):
        evaluate({}, {}, trial, order=2, cap_longitude_degree=requested_m)


@pytest.mark.parametrize("saved_degrees", [False, True])
def test_cap_current_accepts_explicit_legacy_or_saved_degree(monkeypatch, saved_degrees):
    """Correct saved and legacy degrees reach source integration."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    evaluate = runpy.run_path(str(directory / "sources.py"))["upper_current_fields"]
    trial = dict(cap_coordinates=np.zeros((42, 14)), coordinates=np.zeros((14 * 7, 1)))
    if saved_degrees:
        trial.update(cap_degree=5, cap_longitude_degree=3)

    def integration(*args, **kwargs):
        assert kwargs["longitude_degree"] == 3
        raise RuntimeError("Reached source integration")

    monkeypatch.setitem(evaluate.__globals__, "upper_curl_free_current_array", integration)
    with pytest.raises(RuntimeError, match="Reached source integration"):
        evaluate({}, {}, trial, order=2, cap_longitude_degree=3)


@pytest.mark.parametrize("upper_m", [3, 1])
def test_boundary_work_uses_both_source_reports_cap_degrees(
    tmp_path, monkeypatch, capsys, upper_m
):
    """Old arrays get explicit degrees only from matching reports."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    main = runpy.run_path(str(directory / "work.py"))["main"]
    geometry, reference = tmp_path / "geometry.npz", tmp_path / "reference.npz"
    geometry.write_bytes(b"geometry unused by boundary-contract test")
    reference.write_bytes(b"reference unused by boundary-contract test")
    arrays = dict(
        coordinates=np.zeros((350, 349)),
        lifting=np.zeros((250, 349)),
        cap_coordinates=np.zeros((42, 14)),
        current_amplitudes=np.zeros((820, 523)),
        current_degree=5,
        current_longitude_degree=20,
    )
    paths = []
    for boundary, m in (("lower", 3), ("upper", upper_m)):
        path = tmp_path / f"{boundary}.npz"
        np.savez(path, **arrays)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    options=dict(
                        boundary=boundary, geometry=str(geometry), reference=str(reference)
                    ),
                    physical_options=dict(cap_degree=5, cap_longitude_degree=m),
                    provenance={
                        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (geometry, reference)
                    },
                )
            )
        )
        paths.append(path)

    def scalar_maps(source, geometry):
        assert int(source["cap_degree"]) == 5
        assert int(source["cap_longitude_degree"]) == 3
        raise RuntimeError("Reached scalar preparation with explicit cap degrees")

    monkeypatch.setitem(main.__globals__, "load_tube_geometry", lambda path: {})
    monkeypatch.setitem(main.__globals__, "lower_scalar_maps", scalar_maps)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "work",
            "--lower",
            str(paths[0]),
            "--upper",
            str(paths[1]),
            "--output",
            str(tmp_path / "work.npz"),
        ],
    )
    if upper_m == 3:
        with pytest.raises(RuntimeError, match="Reached scalar preparation"):
            main()
    else:
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
        assert "same cap radial/Fourier degrees" in capsys.readouterr().err


@pytest.mark.parametrize("key", [None, "lower_cap_coordinate", "lower_source_cap_coordinate"])
def test_lightweight_scalar_reader_keeps_saved_coordinate(tmp_path, monkeypatch, key):
    """The first angle artifact's spelling must not become legacy mu."""
    from experiments.igrf.scalar_sources import lower_scalar_source, read_lower_scalar_sources

    rng = np.random.default_rng(291)
    h = {
        f"lower_source_{name}": rng.normal(size=(5, 3))
        for name in ("points", "labels", "region", "leg")
    }
    for kind in ("current", "lifting"):
        h[f"lower_{kind}_values"] = rng.normal(size=(5, 2))
        h[f"lower_{kind}_slopes"] = rng.normal(size=(5, 2))
        h[f"lower_{kind}_endpoints"] = rng.normal(size=(2, 2, 2, 4, 2))
        h[f"lower_{kind}_footprint_derivatives"] = rng.normal(size=(2, 2, 4, 2))
    if key is not None:
        h[key] = np.array("angle")
    path = tmp_path / "scalar-sources.npz"
    # Loading this unrelated member with allow_pickle=False fails.
    # A boundary/source reader must never inflate evolution matrices.
    np.savez(path, **h, H=np.array([object()], dtype=object))
    with np.load(path) as saved:
        restored = read_lower_scalar_sources(saved)
        lifting_only = read_lower_scalar_sources(saved, kinds=("lifting",))
    assert "H" not in restored
    assert "lower_current_values" not in lifting_only
    assert "lower_cap_coordinate" not in restored
    expected = "mu" if key is None else "angle"
    assert str(restored["lower_source_cap_coordinate"]) == expected
    amplitude = np.array([[2.0], [-0.5]])
    for kind in ("current", "lifting"):
        values, grid, parameters = lower_scalar_source(
            restored, {}, kind=kind, amplitudes=amplitude
        )
        assert parameters["cap_coordinate"] == expected
        np.testing.assert_array_equal(values, h[f"lower_{kind}_values"] @ amplitude)
        np.testing.assert_array_equal(grid["labels"], h["lower_source_labels"])
        for argument, suffix in (
            ("mu_derivatives", "slopes"),
            ("endpoint_values", "endpoints"),
            ("footprint_derivatives", "footprint_derivatives"),
        ):
            np.testing.assert_array_equal(
                parameters[argument], h[f"lower_{kind}_{suffix}"] @ amplitude
            )


def test_scalar_reader_rejects_conflicting_coordinate_metadata(monkeypatch):
    """Two saved spellings cannot silently select different fields."""
    from experiments.igrf.scalar_sources import read_lower_scalar_sources

    with pytest.raises(ValueError, match="Conflicting saved lower cap coordinates"):
        read_lower_scalar_sources(
            dict(
                lower_source_cap_coordinate=np.array("angle"), lower_cap_coordinate=np.array("mu")
            )
        )


@pytest.mark.parametrize("kind", ["current", "lifting"])
def test_scalar_source_selection_slices_every_trace_before_contraction(monkeypatch, kind):
    """Source selection must not create a dense selection operator."""
    from experiments.igrf.scalar_sources import lower_scalar_source

    rng = np.random.default_rng(864)
    h = {
        f"lower_source_{name}": np.zeros((5, 3)) for name in ("points", "labels", "region", "leg")
    }
    h["lower_source_cap_coordinate"] = np.array("angle")
    for suffix, shape in (
        ("values", (5, 7)),
        ("slopes", (5, 7)),
        ("endpoints", (2, 2, 2, 4, 7)),
        ("footprint_derivatives", (2, 2, 4, 7)),
    ):
        h[f"lower_{kind}_{suffix}"] = rng.normal(size=shape)
    columns = slice(3, None)
    selected, _, parameters = lower_scalar_source(h, {}, kind=kind, columns=columns)
    assert np.shares_memory(selected, h[f"lower_{kind}_values"])
    for name, suffix in (
        ("mu_derivatives", "slopes"),
        ("endpoint_values", "endpoints"),
        ("footprint_derivatives", "footprint_derivatives"),
    ):
        assert np.shares_memory(parameters[name], h[f"lower_{kind}_{suffix}"])
    assert parameters["cap_coordinate"] == "angle"
    amplitudes = rng.normal(size=(4, 2))
    actual = lower_scalar_source(h, {}, kind=kind, columns=columns, amplitudes=amplitudes)
    padded = np.vstack((np.zeros((3, 2)), amplitudes))
    expected = lower_scalar_source(h, {}, kind=kind, amplitudes=padded)
    np.testing.assert_allclose(actual[0], expected[0], atol=2e-15)
    for name, value in actual[2].items():
        if name == "cap_coordinate":
            assert value == expected[2][name]
        else:
            np.testing.assert_allclose(value, expected[2][name], atol=2e-15)


def test_energy_band_rejects_a_different_scalar_coordinate(tmp_path, monkeypatch):
    """Identical arrays in mu and angle represent different trials."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    arrays = {
        name: np.zeros((1, 1)) for name in ("D", "f", "coordinates", "lifting", "cap_coordinates")
    }
    history, reference = tmp_path / "history.npz", tmp_path / "reference.npz"
    np.savez(history, **arrays, energy_degree=1, lower_cap_coordinate=np.array("angle"))
    np.savez(reference, **arrays, lower_source_cap_coordinate=np.array("mu"))
    steady = tmp_path / "steady.json"
    steady.write_text(json.dumps(dict(options=dict(geometry="same geometry"))))
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                options=dict(steady=str(steady)),
                provenance={"same geometry": "same hash"},
            )
        )
    )
    band = tmp_path / "band.json"
    band.write_text(
        json.dumps(
            dict(
                options=dict(degrees=[2, 2], history=str(reference)),
                history_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                provenance={"same geometry": "same hash"},
            )
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "refine",
            "--history",
            str(history),
            "--bands",
            str(band),
            "--output",
            str(tmp_path / "out.json"),
        ],
    )
    main = runpy.run_path(str(directory / "refine_energy.py"))["main"]
    with pytest.raises(AssertionError, match="Different trial: lower_source_cap_coordinate"):
        main()


@pytest.fixture
def magnetic_tests(monkeypatch):
    """Construct a positive metric coupling potentials and currents."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    from current_energy_check import magnetic_test_fields

    rng = np.random.default_rng(591)
    A = rng.normal(size=(7, 7))
    h = dict(
        H=A.T @ A + np.eye(7),
        trial_upper_interface_start=3,
        trial_upper_potential_coordinates=np.zeros((2, 1)),
    )
    return magnetic_test_fields, h


def test_joint_magnetic_tests_equal_separate_columns(magnetic_tests):
    """Share quadrature without changing either sector's test fields."""
    fields, h = magnetic_tests
    expected = np.eye(7)[:, [2, 0, 6, 5]]
    np.testing.assert_array_equal(fields(h, [2, 0], [1, 0]), expected)
    np.testing.assert_array_equal(
        fields(h, [2, 0], [1, 0]), np.column_stack((fields(h, [2, 0], []), fields(h, [], [1, 0])))
    )


def test_minimum_energy_current_tests_keep_fac_and_potential_tests(magnetic_tests):
    """Only current tests gain variational free potentials."""
    fields, h = magnetic_tests
    tests = fields(h, [2, 0], [1, 0], energy_orthogonal=True)
    np.testing.assert_array_equal(tests[:, :2], np.eye(7)[:, [2, 0]])
    np.testing.assert_array_equal(tests[5:, 2:], np.eye(2)[:, [1, 0]])
    np.testing.assert_allclose(h["H"][:5] @ tests[:, 2:], 0, atol=2e-15)
    perturbation = np.zeros_like(tests[:, 2:])
    perturbation[:5] = 0.3
    base = tests[:, 2:].T @ h["H"] @ tests[:, 2:]
    varied = (tests[:, 2:] + perturbation).T @ h["H"] @ (tests[:, 2:] + perturbation)
    assert np.all(np.diag(varied - base) > 0)


@pytest.mark.parametrize(
    ("lower", "current", "orthogonal"),
    [
        ([], [], False),
        ([3], [], False),
        ([], [2], False),
        ([-1], [], False),
        ([1, 1], [], False),
        ([], [0, 0], False),
        ([0], [], True),
    ],
)
def test_magnetic_test_selection_rejects_invalid_coordinates(
    magnetic_tests, lower, current, orthogonal
):
    """Reject empty, repeated and out-of-sector test coordinates."""
    fields, h = magnetic_tests
    with pytest.raises(ValueError):
        fields(h, lower, current, energy_orthogonal=orthogonal)


def test_complete_test_pairings_subtract_each_volumes_own_cutoff(magnetic_tests):
    """Subtract only the lower harmonics present in each volume rule."""
    from current_energy_check import complete_test_pairings

    fields, h = magnetic_tests
    rng = np.random.default_rng(752)
    ell = np.asarray(SHBasis(3, 3).n)
    h.update(
        energy_degree=3,
        times=np.array([0, 1]),
        rate=rng.normal(size=(2, 7)),
        lower_jump=rng.normal(size=(len(ell), 7)),
    )
    tests = fields(h, [0, 2], [1])
    chi, rate = h["lower_jump"] @ tests, h["lower_jump"] @ h["rate"].T
    # Known volume contributions other than the lower all-space form.
    base, complete_lower, directed_difference = rng.normal(size=(3, 3, 2))
    rows = []
    for degree in (1, 3):
        keep = ell <= degree
        metric = INNER * 4 * np.pi * ell[keep] * (ell[keep] + 1) / (2 * ell[keep] + 1) ** 2
        rows.append(
            dict(
                degree=degree,
                order=12,
                pairing=(base + chi[keep].T @ (metric[:, None] * rate[keep])).tolist(),
            )
        )
    report = dict(
        history_sha256="same history",
        times=[0, 1],
        lower_indices=[0, 2],
        current_indices=[1],
        options=dict(energy_orthogonal_tests=False),
        volume_pairings=rows,
        lower_green_pairings=[
            dict(
                near_order=8,
                lower_pairing=complete_lower.tolist(),
                reciprocity_difference=directed_difference.tolist(),
            )
        ],
    )
    for row in complete_test_pairings(h, "same history", report):
        np.testing.assert_allclose(row["pairing"], base + complete_lower, atol=3e-14)
        np.testing.assert_allclose(
            row["test_rate_pairing"], base + complete_lower + directed_difference / 2, atol=3e-14
        )
        np.testing.assert_allclose(
            row["rate_test_pairing"], base + complete_lower - directed_difference / 2, atol=3e-14
        )
    with pytest.raises(ValueError, match="different trajectory"):
        complete_test_pairings(h, "another history", report)
    with pytest.raises(ValueError, match="different sample times"):
        complete_test_pairings(h, "same history", dict(report, times=[0, 2]))


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    """Exercise orchestration without running a numerical experiment."""
    history = tmp_path / "saved history.npz"
    history.write_bytes(b"unit-test history content")
    report = dict(
        solved=True,
        energy_resolution=dict(numerically_resolved=True),
        sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
    )
    history.with_suffix(".json").write_text(json.dumps(report))
    prefix = tmp_path / "check results"
    monkeypatch.setattr(
        sys, "argv", ["recipe", "--history", str(history), "--output-prefix", str(prefix)]
    )
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_potential_audit_2026-10-14/run_trajectory_checks.py"
    )
    return runpy.run_path(str(path))["main"], history, report


def test_old_energy_band_cannot_replace_a_conforming_scalar(tmp_path, monkeypatch):
    """Reject an extension that would change the saved source field."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
    )
    monkeypatch.syspath_prepend(str(directory))
    geometry_path, steady_path = tmp_path / "geometry.npz", tmp_path / "steady.json"
    geometry_path.write_bytes(b"geometry unused by this rejection check")
    steady_path.write_text(json.dumps(dict(options=dict(geometry=str(geometry_path)))))
    history = tmp_path / "history.npz"
    np.savez(history, lower_lifting_interpolation=np.array("conforming-piecewise-scalar"))
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                options=dict(steady=str(steady_path)),
                provenance={
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (steady_path, geometry_path)
                },
            )
        )
    )
    output = tmp_path / "band.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "energy-band",
            "--history",
            str(history),
            "--degrees",
            "97",
            "112",
            "--output",
            str(output),
        ],
    )
    main = runpy.run_path(str(directory / "trace_energy_band.py"))["main"]
    with pytest.raises(SystemExit, match="2"):
        main()
    assert not output.exists()
    assert not output.with_suffix(".npz").exists()
    assert not output.with_suffix(".sources.npz").exists()


def test_independent_checks_share_history_and_keep_paths_intact(recipe, monkeypatch):
    """Keep paths intact and use distinct result files."""
    main, history, _ = recipe
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs))
    )
    main()
    assert len(calls) == 8
    outputs = []
    for command, kwargs in calls:
        assert command[command.index("--history") + 1] == str(history)
        assert kwargs == dict(check=True)
        outputs.append(command[command.index("--output") + 1])
    assert len(set(outputs)) == len(outputs)
    assert calls[2][0][calls[2][0].index("--checks") + 1] == outputs[0]
    assert calls[3][0][calls[3][0].index("--complete-ribbons") + 1] == outputs[2]
    assert calls[5][0][calls[5][0].index("--lower-energy-checks") + 1] == outputs[4]
    for index in (5, 6, 7):
        command = calls[index][0]
        start = command.index("--toroidal-rule") + 1
        assert command[start : start + 3] == ["20", "20", "320"]


def test_recipe_reuses_only_explicitly_supplied_geometry_integrals(recipe, monkeypatch):
    """Pass a source form to energy checks, not to field diagnostics."""
    main, _, _ = recipe
    monkeypatch.setattr(
        sys, "argv", sys.argv + ["--toroidal-source-energy", "independent form.json"]
    )
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append(command))
    main()
    for index, command in enumerate(calls):
        if index in (5, 6, 7):
            assert "--toroidal-rule" not in command
            assert (
                command[command.index("--toroidal-source-energy") + 1] == "independent form.json"
            )
        else:
            assert "--toroidal-source-energy" not in command


@pytest.mark.parametrize("problem", ["unsolved", "unresolved", "changed"])
def test_recipe_rejects_incomplete_or_changed_history(recipe, monkeypatch, problem):
    """No child starts from a preparation or an altered trajectory."""
    main, history, report = recipe
    if problem == "unsolved":
        report["solved"] = False
    elif problem == "unresolved":
        report["energy_resolution"]["numerically_resolved"] = False
    else:
        history.write_bytes(b"changed after solve")
    history.with_suffix(".json").write_text(json.dumps(report))
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(SystemExit, match="2"):
        main()
    assert calls == []


def test_recipe_stops_after_failed_check(recipe, monkeypatch):
    """Do not continue with missing boundary or source evidence."""
    main, _, _ = recipe
    calls = []

    def run(command, *, check):
        calls.append(command)
        assert check
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        main()
    assert len(calls) == 2


@pytest.mark.parametrize("reverse_order", [False, True])
def test_steady_arithmetic_check_keeps_hall_and_excludes_unchanged_drive(
    tmp_path, monkeypatch, reverse_order
):
    """A state change leaves the imposed drive unchanged."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "steady_solve_check.py"))["main"]
    coordinate_scale = np.array([1.0, 1e-3, 5.0])
    physical_D = np.array([[3.0, 0.7, 0.2], [-0.7, 2.0, -0.3], [0.2, 0.3, 4.0]])
    D = coordinate_scale[:, None] * physical_D * coordinate_scale[None, :]
    exact = np.array([0.3, -0.7, 0.2]) / coordinate_scale
    initial = exact + np.array([0.01, -0.02, 0.03]) / coordinate_scale
    f = -D @ exact
    steady = tmp_path / "steady.npz"
    np.savez(steady, D=D, f=f, steady=initial)
    steady.with_suffix(".json").write_text("{}")
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, placeholder=np.ones(1))
    expected_hash = hashlib.sha256(steady.read_bytes()).hexdigest()
    h = dict(
        steady=initial.copy(), lower_source_representation="direct-green", cap_longitude_degree=1
    )
    monkeypatch.setitem(
        main.__globals__,
        "read_steady",
        lambda path: (
            h,
            {"closed": {}, "cap": {}},
            dict(sha256=expected_hash, geometry=str(geometry)),
        ),
    )
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        main.__globals__,
        "tube_jacobian",
        lambda geometry, labels: (np.broadcast_to([1.0, 0.0, 0.0], (len(labels), 2, 3)), None),
    )
    observed_states = []
    observation = (
        np.array([[1.0, 0.2, -0.3], [0.4, 1.0, 0.5], [-0.1, 0.4, 1.0]]) * coordinate_scale
    )
    drive = np.array([100.0, 50.0, -20.0])

    def fields(state, geometry, field, table, **kwargs):
        observed_states.append(state["steady"].copy())
        homogeneous = np.broadcast_to(observation @ state["steady"], table["points"].shape)
        imposed = np.broadcast_to(drive, homogeneous.shape)
        return homogeneous, homogeneous + imposed, np.stack((homogeneous, imposed), axis=-1)

    monkeypatch.setitem(main.__globals__, "boundary_values", fields)
    output = tmp_path / "check.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["check", "--steady", str(steady), "--output", str(output)]
        + (["--reverse-order"] if reverse_order else []),
    )
    main()
    result = json.loads(output.read_text())
    change = exact - initial
    expected_delta_E = observation @ change
    for probe in result["boundary_probes"]:
        np.testing.assert_allclose(probe["electric_change"], expected_delta_E, atol=1e-14)
        assert probe["relative_electric_change"] == pytest.approx(
            np.linalg.norm(expected_delta_E) / np.linalg.norm(observation @ initial + drive)
        )
    assert result["relative_dissipation_norm_change"] == pytest.approx(
        np.sqrt((change @ D @ change) / (initial @ D @ initial))
    )
    assert result["equilibrated_relative_residual"] < 1e-14
    assert result["steady_sha256"] == expected_hash
    assert result["full_model_accepted"] is False
    np.testing.assert_array_equal(h["steady"], initial)
    assert hashlib.sha256(steady.read_bytes()).hexdigest() == expected_hash
    for evaluated in observed_states[1::2]:
        np.testing.assert_allclose(evaluated, change, rtol=1e-12, atol=1e-14)


def test_steady_interface_control_keeps_paired_currents_and_reports_discarded_work(
    monkeypatch, tmp_path
):
    """A steady-domain control must expose its unrestricted residual."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "interface_balance.py"))["main"]
    rng = np.random.default_rng(2731)
    A = rng.normal(size=(5, 5))
    skew = rng.normal(size=(5, 5))
    D = A.T @ A + np.eye(5) + skew - skew.T
    f = rng.normal(size=5)
    path = tmp_path / "steady.npz"
    np.savez(path, D=D, f=f)
    path.with_suffix(".json").write_text("{}")
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, value=1)
    parent_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    h = dict(
        lower_source_representation=np.array("direct-green"),
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.ones((1, 1)),
        current_amplitudes=np.ones((5, 1)),
        closed_log_amplitudes=np.ones((5, 1)),
        closed_log_steady_lifting=True,
        steady=np.linalg.solve(D, -f),
    )
    monkeypatch.setitem(
        main.__globals__,
        "read_steady",
        lambda p: (
            h.copy(),
            {},
            dict(geometry=str(geometry), physical_options={}, sha256=parent_hash),
        ),
    )
    # Lower regular/log, upper potential, regular FAC, paired log FAC.
    T = np.array([[1.0], [0.0]])
    monkeypatch.setitem(
        main.__globals__,
        "steady_potential_coordinates",
        lambda trial: (dict(trial, upper_interface_start=1), T),
    )
    output = tmp_path / "control.npz"
    monkeypatch.setattr(
        sys, "argv", ["interface-control", "--steady", str(path), "--output", str(output)]
    )
    main()
    embedding = np.eye(5)[:, [0, 2, 3, 4]]
    expected_D = embedding.T @ D @ embedding
    expected_f = embedding.T @ f
    state = np.linalg.solve(expected_D, -expected_f)
    with np.load(output) as saved:
        np.testing.assert_allclose(saved["D"], expected_D)
        np.testing.assert_allclose(saved["steady"], state)
        np.testing.assert_array_equal(saved["closed_log_amplitudes"], h["closed_log_amplitudes"])
        assert saved["closed_log_steady_lifting"]
    report = json.loads(output.with_suffix(".json").read_text())
    full_residual = D @ embedding @ state + f
    np.testing.assert_allclose(report["original_test_residual"], full_residual, atol=1e-14)
    np.testing.assert_allclose(embedding.T @ full_residual, 0, atol=1e-14)
    assert abs(full_residual[1]) > 1e-3
    assert report["full_model_accepted"] is False
    assert report["dynamic_solve"] is False
    assert report["removed_free_logarithmic_potentials"] == 1
    assert report["added_shared_logarithmic_currents"] == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == parent_hash
