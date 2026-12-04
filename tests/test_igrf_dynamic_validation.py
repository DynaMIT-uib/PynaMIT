"""Signs, cross terms and independent IGRF observables."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize(
    ("restriction", "message"),
    [
        ({"preconditioner_only": True}, "preconditioner is not the physical"),
        ({"interface_balance_scope": "steady-only"}, "steady-only interface trial"),
    ],
)
def test_dynamic_driver_rejects_restricted_steady_inputs(
    tmp_path, monkeypatch, capsys, restriction, message
):
    """Steady-only controls must not define the dynamic equations."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    import dynamic_history

    reference, energy = tmp_path / "state.npz", tmp_path / "energy.npz"
    for path in (reference, energy):
        np.savez(path, marker=1)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    **(restriction if path == reference else {}),
                )
            )
        )
    output = tmp_path / "history.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamic_history",
            "--reference",
            str(reference),
            "--energy",
            str(energy),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as error:
        dynamic_history.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("script", ["dynamic_patch_checks", "dynamic_upper_checks"])
@pytest.mark.parametrize("longitude_degree", [7, 37])
@pytest.mark.parametrize("width", [None, 0.2])
def test_dynamic_patches_keep_physical_bounds_when_trial_changes(
    tmp_path, monkeypatch, script, longitude_degree, width
):
    """Model refinement must not change the observed physical patch."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / (script + ".py")))["main"]
    history, reference, energy = (tmp_path / (n + ".npz") for n in ("history", "ref", "energy"))
    np.savez(history, times=[0.0], state=np.zeros((1, 1)), rate=np.zeros((1, 1)))
    np.savez(
        energy,
        energy_degree=1,
        lower_jump=np.zeros((3, 1)),
        upper_trace=np.zeros((3, 1)),
        current_normal=np.zeros((2, 3, 1)),
    )
    energy_hash = hashlib.sha256(energy.read_bytes()).hexdigest()
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                reference_sha256="reference",
                geometry_sha256="geometry",
                options=dict(reference=str(reference), energy=str(energy)),
                provenance={str(energy): energy_hash},
            )
        )
    )
    energy.with_suffix(".json").write_text(
        json.dumps(
            dict(sha256=energy_hash, reference_sha256="reference", geometry_sha256="geometry")
        )
    )
    h = dict(
        trial_lower_interface_intervals=2, trial_lower_interface_longitude_degree=longitude_degree
    )
    monkeypatch.setitem(
        main.__globals__, "read_steady", lambda p: (h, {}, dict(sha256="reference"))
    )
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(main.__globals__, "verify_worker_environment", lambda n: {})

    class ObservedPatch(Exception):
        pass

    def observe(geometry, leg, edges, bounds, knots, *, order):
        expected = np.pi / 24 if width is None else width
        np.testing.assert_allclose(bounds, [0.7 - expected / 2, 0.7 + expected / 2], atol=1e-15)
        raise ObservedPatch

    monkeypatch.setitem(main.__globals__, "patch_grid", observe)
    argv = [
        script,
        "--history",
        str(history),
        "--longitudes",
        "0.7",
        "--output",
        str(tmp_path / "observation.json"),
    ]
    if width is not None:
        argv += ["--longitude-width", str(width)]
    if script == "dynamic_patch_checks":
        argv += ["--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ObservedPatch):
        main()


@pytest.fixture
def diagnostics(monkeypatch):
    """Load diagnostics without launching experiments."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return {
        name: runpy.run_path(str(directory / (name + ".py")))
        for name in (
            "dynamic_boundary_power",
            "dynamic_ribbon_checks",
            "dynamic_faraday_balance",
            "dynamic_volume_energy",
            "dynamic_flux_check",
            "dynamic_electric_check",
        )
    }


def test_nested_ribbon_forms_restrict_test_and_trial_axes(diagnostics):
    """A spatial change of basis retains both directed Hall terms."""
    from nested_ribbon_histories import restrict_form

    rng = np.random.default_rng(73)
    D = rng.normal(size=(8, 8))
    lower = rng.normal(size=(3, 2))
    keep = np.array([0, 1, 2, 3, 5, 7])
    E = np.zeros((8, 5))
    E[:3, :2] = lower
    E[keep[3:], 2:] = np.eye(3)
    np.testing.assert_allclose(restrict_form(D, keep, lower), E.T @ D @ E, atol=2e-15)
    np.testing.assert_array_equal(restrict_form(D, keep, None), D[np.ix_(keep, keep)])


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("requested", [[20, 5], [5], [1]])
def test_ribbon_observer_batches_trials_and_saved_times(
    diagnostics, monkeypatch, tmp_path, nested, requested
):
    """Keep trial and time axes distinct when sharing geometry."""
    import nested_ribbon_balance as observer

    history, energy, reference = (
        tmp_path / f"{name}.npz" for name in ("history", "energy", "ref")
    )
    output = tmp_path / "out.json"
    cases = np.array([[8, 3], [16, 7]]) if nested else np.array([[16, 7]])
    state = np.arange(len(cases) * 3 * 4).reshape(len(cases), 3, 4)
    rate = 100 + state
    np.savez(
        history,
        times=[0, 5, 20],
        cases=cases,
        state=state if nested else state[0],
        rate=rate if nested else rate[0],
    )
    np.savez(energy, unused=0)
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
                reference_sha256="fixed-fields",
                options=dict(reference=str(reference), energy=str(energy)),
                provenance={str(energy): hashlib.sha256(energy.read_bytes()).hexdigest()},
            )
        )
    )
    monkeypatch.setattr(
        observer,
        "read_steady",
        lambda p: (
            dict(trial_lower_interface_intervals=16),
            {},
            dict(sha256="fixed-fields", closed_degree=7),
        ),
    )
    observed = []

    def observe(h, g, ep, actual_cases, times, states, rates, initial, longitudes, **kwargs):
        observed.append(True)
        pairs = [(i, t) for i in range(len(cases)) for t in requested]
        np.testing.assert_array_equal(actual_cases, [cases[i] for i, t in pairs])
        np.testing.assert_array_equal(times, [t for i, t in pairs])
        np.testing.assert_array_equal(states.T, [state[i, [0, 5, 20].index(t)] for i, t in pairs])
        np.testing.assert_array_equal(rates.T, [rate[i, [0, 5, 20].index(t)] for i, t in pairs])
        np.testing.assert_array_equal(initial.T, [state[i, 0] for i, t in pairs])
        assert longitudes == [0.7, 4.6]
        return [], dict(checked=True)

    monkeypatch.setattr(observer, "observe_ribbons", observe)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ribbons",
            "--histories" if nested else "--history",
            str(history),
            "--time",
            *map(str, requested),
            "--longitudes",
            "0.7",
            "4.6",
            "--output",
            str(output),
        ],
    )
    if requested == [1]:
        with pytest.raises(SystemExit):
            observer.main()
        assert not observed and not output.exists()
    else:
        observer.main()
        assert observed == [True]
        assert json.loads(output.read_text())["checked"]


@pytest.mark.parametrize(
    "script,options",
    [
        (
            "dynamic_weak_check",
            ["--history", "absent.npz", "--columns", "0", "--electric-order", "8"],
        ),
        (
            "volume_current_pairing",
            [
                "--fixed-pairing",
                "absent.npz",
                "--region",
                "closed",
                "--fractions",
                "0",
                "--relative-order",
                "8",
            ],
        ),
    ],
)
def test_worker_cli_rejects_unsafe_threads_before_reading_inputs(
    diagnostics, monkeypatch, tmp_path, script, options
):
    """Keep the measured native-thread restriction at entry points."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    main = runpy.run_path(str(directory / f"{script}.py"))["main"]
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr(
        sys, "argv", [script, *options, "--workers", "2", "--output", str(tmp_path / "out.json")]
    )
    with pytest.raises(ValueError, match="before launching Python workers"):
        main()


def test_source_flux_reports_match_the_physical_patch_and_history(diagnostics, tmp_path):
    """Join by geometry even when the observers reverse row order."""
    from lower_patch_comparison import read_strips

    history = dict(times=[0, 5], history_sha256="one-trajectory")
    patch = tmp_path / "patch.json"
    potential = tmp_path / "potential.json"
    current = tmp_path / "current.json"
    patch.write_text(json.dumps(history))
    hashes = {str(patch): hashlib.sha256(patch.read_bytes()).hexdigest()}
    a, b = [1.42, 1.49], [1.49, 1.52]
    potential.write_text(
        json.dumps(
            dict(
                **history,
                longitude_bounds=[0.6, 0.8],
                leg=1,
                rows=[dict(apex_bounds=a, flux=2), dict(apex_bounds=b, flux=-3)],
                provenance=hashes,
            )
        )
    )
    record = dict(
        **history,
        rows=[dict(apex_bounds=b, flux=4), dict(apex_bounds=a, flux=-1)],
        options=dict(potential_report=str(potential)),
        provenance={str(potential): hashlib.sha256(potential.read_bytes()).hexdigest()},
    )
    current.write_text(json.dumps(record))
    result = read_strips([current], patch, history, hashes)
    assert [r["flux"] for r in result[(0.7, 1, tuple(a))]] == [2, -1]
    assert [r["flux"] for r in result[(0.7, 1, tuple(b))]] == [-3, 4]
    current.write_text(json.dumps({**record, "history_sha256": "different-rates"}))
    with pytest.raises(ValueError, match="trajectory"):
        read_strips([current], patch, history, hashes)


def test_circuit_mutual_energy_recovers_analytic_poloidal_and_toroidal_fields(diagnostics):
    """Check the Ampere identity, lower ball and upper trace."""
    from closed_circuit_work import magnetic_pairings
    from scipy.integrate import quad
    from scipy.special import roots_legendre

    z, w = roots_legendre(20)
    x, w = (z + 1) / 2, w / 2
    r = OUTER - (OUTER - INNER) * x * x
    # l=1. Test current has a radial and a toroidal component. In the
    # first rate only jr produces B_df; the second rate is uniform Bz.
    j = np.zeros((len(r), 3, 1, 3))
    j[:, 0, 0, 0] = OUTER - r
    j[:, 2, 0, 0] = r**2
    j[:, 0, 0, 1] = (OUTER - r) * (r - INNER)
    result = magnetic_pairings(np.array([1]), x, w, j, np.zeros((1, 3)), np.array([[0, 0, OUTER]]))
    norm = 4 * np.pi / 3
    expected = np.array(
        [
            norm / 2 * quad(lambda r: r**4 * (OUTER - r) ** 2 * (r - INNER), INNER, OUTER)[0],
            -norm * (OUTER**6 - INNER**6) / 6,
        ]
    )
    np.testing.assert_allclose(result["source_action"], expected, atol=2e-13)
    np.testing.assert_allclose(result["volume"], expected, atol=2e-13)
    assert abs(result["ball"][1]) > 1e-3


def test_electric_loop_components_preserve_circulation_and_orientation(diagnostics):
    """A gradient circulates to zero; a rotational field does not.

    Reversing the loop reverses every contribution, including at
    different times. Opposing contributions cancel only in their sum.
    """
    integrate = diagnostics["dynamic_electric_check"]["component_circulation"]
    theta = 2 * np.pi * np.arange(32) / 32
    radius = 2.3
    x, y = radius * np.cos(theta), radius * np.sin(theta)
    tangent = np.column_stack((-y, x, np.zeros_like(x))) * (2 * np.pi / len(theta))
    gradient = np.column_stack((y, x, np.zeros_like(x)))  # grad(x*y)
    rotation = np.column_stack((-y, x, np.zeros_like(x)))
    rates = np.array([0.0, 1.0, -0.4])
    parts = np.stack((gradient, rotation, -rotation), axis=-1)[..., None] * rates
    incidence = np.broadcast_to([1, -1], (len(theta), 2))
    circulation = integrate(tangent, incidence, parts)
    expected = np.array([0.0, 1.0, -1.0])[:, None] * (2 * np.pi * radius**2 * rates)
    np.testing.assert_allclose(circulation[0], expected, atol=3e-14)
    np.testing.assert_allclose(circulation[1], -expected, atol=3e-14)
    np.testing.assert_allclose(circulation.sum(axis=1), 0, atol=3e-14)
    total = integrate(tangent, incidence, parts.sum(axis=2, keepdims=True))[:, 0]
    np.testing.assert_allclose(circulation.sum(axis=1), total, atol=3e-14)


@pytest.mark.parametrize("cutoffs", [None, [1, 2], [3]])
def test_patch_cutoffs_reuse_identical_saved_coefficients(
    diagnostics, monkeypatch, tmp_path, cutoffs
):
    """Cutoff refinement changes neither rates nor electric loops."""
    script = diagnostics["dynamic_flux_check"]
    history, reference, energy = (
        tmp_path / f"{s}.npz" for s in ("history", "reference", "energy")
    )
    patch = tmp_path / "patches.json"
    parts = patch.with_suffix(".parts")
    parts.mkdir()
    field = parts / "loop.npz"
    rates = np.array([[0.0, 0, 0], [0.1, -0.2, 0.3]])
    np.savez(history, rate=rates, state=np.ones_like(rates), times=[0, 5])
    reference.write_bytes(b"unchanged trial")
    reference.with_suffix(".json").write_text("{}")
    basis = SHBasis(2, 2, legendre_method="scipy")
    count = basis.coefficient_count
    chi = np.arange(count * 3, dtype=float).reshape(count, 3) / 7
    upper = 0.1 * chi
    current = np.arange(2 * count, dtype=float).reshape(2, count, 1) / 11
    np.savez(energy, energy_degree=2, lower_jump=chi, upper_trace=upper, current_normal=current)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    identity = dict(reference_sha256=digest(reference), geometry_sha256="fixed-geometry")
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(sha256=digest(history), options=dict(reference=str(reference)), **identity)
        )
    )
    energy.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(energy), **identity)))
    np.savez(
        field,
        points=[[INNER, 0, 0], [0, INNER, 0]],
        labels=[[0.4, 0.1, 1], [0.5, 0.2, 1]],
        leg=[0, 0],
        patches=[[0, 1]],
        incidence=[[1], [1]],
        tangent=[[0, 1, 0], [-1, 0, 0]],
        electric=np.ones((2, 3, 2)),
    )
    patch.write_text(
        json.dumps(
            dict(
                history_sha256=digest(history),
                options=dict(history=str(history), offsets=[-0.075, -0.0125], flux_order=8),
                provenance={str(field): digest(field)},
            )
        )
    )
    monkeypatch.setitem(
        script["main"].__globals__,
        "read_steady",
        lambda path: (dict(trial_lower_interface_intervals=1), {}, dict(sha256=digest(reference))),
    )
    point = np.array([[0.6, 0.0, 0.8]]) * INNER
    area = point / INNER
    monkeypatch.setitem(
        script["main"].__globals__, "patch_area", lambda *a, **k: (dict(points=point), area)
    )
    output = tmp_path / "result.json"
    argv = [
        "observer",
        "--patch-report",
        str(patch),
        "--energies",
        str(energy),
        "--output",
        str(output),
    ]
    if cutoffs is not None:
        argv += ["--degrees", *map(str, cutoffs)]
    monkeypatch.setattr(sys, "argv", argv)
    if cutoffs == [3]:
        with pytest.raises(SystemExit):
            script["main"]()
        assert not output.exists()
        return
    script["main"]()
    result = json.loads(output.read_text())
    normal = script["potential_modes"](np.asarray(basis.n), INNER, chi @ rates.T, upper @ rates.T)[
        0
    ]
    normal += current[0] @ rates.T[-1:]
    _, _, Y, _ = script["spherical_arrays"](point, basis)
    unit = 3e-5 * 6371200**2
    for row, cutoff in zip(result["rows"], [2] if cutoffs is None else cutoffs, strict=True):
        mask = np.asarray(basis.n) <= cutoff
        np.testing.assert_allclose(
            row["magnetic_flux_rate_V"], (Y[:, mask] @ normal[mask])[0] * unit
        )
        np.testing.assert_array_equal(row["circulation_V"], [0, 0])
        assert row["degree"] == cutoff
    assert result["history_sha256"] == digest(history)
    assert result["options"]["degrees"] == cutoffs


def test_faraday_accounting_separates_magnetic_electric_and_solve_errors(diagnostics):
    """A small ODE residual must not hide field discrepancies."""
    balance = diagnostics["dynamic_faraday_balance"]["faraday_balance"]
    mass = np.array([[0.0, 2.0, -3.0], [0.0, 5.0, 7.0]])
    solve_error = np.array([[0.0, 0.01, -0.02], [0.0, -0.03, 0.04]])
    magnetic_error = np.array([[0.0, 0.2, -0.3], [0.0, -0.5, 0.7]])
    electric_error = np.array([[0.0, -0.4, 0.1], [0.0, 0.6, -0.2]])
    work = -mass + solve_error
    report = balance(mass, work, -mass + magnetic_error, work + electric_error)
    for name, expected in (
        ("magnetic_representation_defect", magnetic_error),
        ("electric_work_defect", electric_error),
        ("assembled_ode_defect", solve_error),
        ("faraday_defect", magnetic_error - electric_error - solve_error),
    ):
        np.testing.assert_allclose(report[name], expected, atol=2e-15)
    np.testing.assert_allclose(report["accounting_defect"], 0, atol=2e-15)
    np.testing.assert_array_equal(report["equation_scale"][:, 0], 0)
    # Opposing errors can hide in Faraday itself. Keep both exposed.
    cancelled = balance(mass, -mass, -mass + magnetic_error, -mass + magnetic_error)
    np.testing.assert_array_equal(cancelled["faraday_defect"], 0)
    np.testing.assert_allclose(cancelled["magnetic_representation_defect"], magnetic_error)
    np.testing.assert_allclose(cancelled["electric_work_defect"], magnetic_error)


@pytest.mark.parametrize(
    "bad", [None, "split", "missing", "overlap", "fields", "partial", "fraction", "shape"]
)
def test_volume_completion_requires_matching_fields_and_every_slice(diagnostics, tmp_path, bad):
    """Do not hide incomplete volume checks behind old slices."""
    from scipy.special import roots_legendre

    join = diagnostics["dynamic_faraday_balance"]["complete_volume_pairings"]
    fixed, digest = tmp_path / "fixed.npz", "same-fields"
    z, w = roots_legendre(2)
    reports = []
    for number, region in enumerate(("closed", "cap")):
        reports.append(
            dict(
                options=dict(fixed_pairing=str(fixed), region=region, fractions=[0, 1]),
                provenance={str(fixed): digest},
                slices=[
                    dict(
                        index=i,
                        fraction=float((z[i] + 1) / 2),
                        weight=float(w[i] / 2),
                        pairing=np.full((2, 3), 10 * number + i + 1).tolist(),
                    )
                    for i in range(2)
                ],
            )
        )
    if bad == "split":
        tail = reports[0]["slices"].pop()
        reports.append(
            dict(
                options=dict(fixed_pairing=str(fixed), region="closed", fractions=[1]),
                provenance={str(fixed): digest},
                slices=[tail],
            )
        )
    elif bad == "missing":
        reports = reports[:1]
    elif bad == "overlap":
        reports.append(reports[0])
    elif bad == "fields":
        reports[0]["provenance"][str(fixed)] = "different-fields"
    elif bad == "partial":
        reports[0]["slices"].pop()
    elif bad == "fraction":
        reports[0]["slices"][0]["fraction"] = 0.5
    elif bad == "shape":
        reports[0]["slices"][0]["pairing"] = [[1.0]]
    paths = []
    for i, report in enumerate(reports):
        path = tmp_path / f"volume-{i}.json"
        path.write_text(json.dumps(report))
        paths.append(path)
    args = dict(fixed_pairing=fixed, digest=digest, along_order=2, shape=(2, 3))
    if bad not in (None, "split"):
        with pytest.raises((ValueError, AssertionError)):
            join(paths, **args)
        return
    pairings, hashes = join(paths, **args)
    np.testing.assert_array_equal(pairings["closed"], np.full((2, 3), 3))
    np.testing.assert_array_equal(pairings["cap"], np.full((2, 3), 23))
    assert hashes == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


@pytest.mark.parametrize("bad", [None, "fields", "partial", "level", "order", "shape", "nan"])
def test_sheet_completion_requires_matching_fields_and_finished_levels(diagnostics, tmp_path, bad):
    """Use the final integral once, not a sum of refinements."""
    fixed, path = tmp_path / "fixed.npz", tmp_path / "sheet.json"
    report = dict(
        options=dict(fixed_pairing=str(fixed), along_orders=[4, 6]),
        provenance={str(fixed): "same-fields"},
        complete=True,
        levels=[
            dict(along_order=n, complete=True, pairing=np.full((2, 3), n).tolist()) for n in (4, 6)
        ],
    )
    if bad == "fields":
        report["provenance"][str(fixed)] = "different-fields"
    elif bad == "partial":
        report["complete"] = False
    elif bad == "level":
        report["levels"][-1]["complete"] = False
    elif bad == "order":
        report["levels"][-1]["along_order"] = 4
    elif bad == "shape":
        report["levels"][-1]["pairing"] = [[6.0]]
    elif bad == "nan":
        report["levels"][-1]["pairing"][0][0] = float("nan")
    path.write_text(json.dumps(report))
    join = diagnostics["dynamic_faraday_balance"]["complete_sheet_pairing"]
    args = dict(fixed_pairing=fixed, digest="same-fields", shape=(2, 3))
    if bad:
        with pytest.raises(ValueError):
            join(path, **args)
        return
    pairing, hashes = join(path, **args)
    np.testing.assert_array_equal(pairing, np.full((2, 3), 6))
    assert hashes == {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.mark.parametrize(
    "bad",
    [None, "history", "columns", "current_map", "current_file", "coupling", "geometry", "trial"],
)
@pytest.mark.parametrize("potential_format", ["direct", "historical"])
def test_faraday_accounting_joins_only_matching_physical_fields(
    diagnostics, monkeypatch, tmp_path, bad, potential_format
):
    """Complete the current once, retaining every source family."""
    script = diagnostics["dynamic_faraday_balance"]
    history, energy, reference, current = (
        tmp_path / name for name in ("history.npz", "energy.npz", "reference.npz", "current.npz")
    )
    rates = np.array([[0.0, 0.0, 0.0], [0.3, -0.2, 0.7]])
    times, columns = [0, 5], [0, 1]
    np.savez(history, rate=rates, times=times)
    reference.write_bytes(b"fixed physical trial")
    np.savez(
        energy,
        energy_degree=1,
        lower_jump=np.eye(3),
        upper_trace=0.4 * np.eye(3),
        current_normal=np.array([[[0.2], [0.4], [-0.3]], [[0.0], [0.0], [0.0]]]),
    )
    provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (history, energy, reference)
    }
    history_hash = provenance[str(history)]
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=history_hash,
                reference_sha256=provenance[str(reference)],
                geometry_sha256="geometry",
                options=dict(reference=str(reference), energy=str(energy)),
            )
        )
    )
    mass = np.array([[0.0, -2.0], [0.0, -3.0]])
    source_current = np.array([[0.0, 0.5], [0.0, -0.2]])
    coupling = tmp_path / "assembled-coupling.npz"
    unit_current = source_current[:, 1:] / rates[1, -1]
    np.savez(
        coupling,
        potential_amplitudes=np.eye(3)[:, columns],
        current_amplitudes=np.eye(1),
        closed=unit_current / 2,
        cap=unit_current / 4,
        sheet=unit_current / 4,
    )
    energy.with_suffix(".json").write_text(
        json.dumps(
            dict(
                options=dict(lower_current_pairing=str(coupling)),
                provenance={str(coupling): hashlib.sha256(coupling.read_bytes()).hexdigest()},
            )
        )
    )
    if bad == "coupling":
        coupling.write_bytes(b"changed assembly evidence")
    reflected = script["lower_reflected_flux_pairing"](
        np.ones(3), np.eye(3)[:, columns], rates.T, 0.4 * rates.T
    )
    current_map = rates.T[-1:].copy()
    if bad == "current_map":
        current_map[0, 1] += 1
    np.savez(
        current,
        pairing=source_current,
        potential_amplitudes=np.eye(3)[:, columns],
        current_amplitudes=current_map,
        closed=source_current / 2,
        cap=source_current / 4,
        sheet=source_current / 4,
    )
    current.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(current.read_bytes()).hexdigest(),
                reference_sha256=provenance[str(reference)],
                geometry_sha256="geometry",
                options=dict(columns=columns),
                provenance=provenance,
            )
        )
    )
    if bad == "current_file":
        current.write_bytes(b"changed current evidence")
    potential_path, electric_path, output = (
        tmp_path / name for name in ("potential.json", "electric.json", "balance.json")
    )
    shared = dict(history_sha256=history_hash, columns=columns, times=times, provenance=provenance)
    potential = dict(**shared, direct_free_pairing=(mass + source_current + reflected).tolist())
    if potential_format == "direct":
        potential.update(reference_sha256=provenance[str(reference)], geometry_sha256="geometry")
        potential["provenance"] = {str(p): provenance[str(p)] for p in (history, energy)}
    if bad == "geometry":
        potential["geometry_sha256"] = "different geometry"
    elif bad == "trial":
        potential["reference_sha256"] = "different trial"
    potential_path.write_text(json.dumps(potential))
    if bad == "history":
        shared["history_sha256"] = "another trajectory"
    elif bad == "columns":
        shared["columns"] = [1, 0]
    electric_path.write_text(
        json.dumps(
            dict(
                **shared,
                options=dict(history=str(history)),
                mass_pairing=mass.tolist(),
                assembled_work=(-mass).tolist(),
                independent_work=(-mass).tolist(),
            )
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamic_faraday_balance",
            "--potential-report",
            str(potential_path),
            "--current-pairing",
            str(current),
            "--electric-report",
            str(electric_path),
            "--output",
            str(output),
        ],
    )
    if bad:
        with pytest.raises(AssertionError if bad == "current_map" else SystemExit):
            script["main"]()
        assert not output.exists()
    else:
        script["main"]()
        report = json.loads(output.read_text())
        np.testing.assert_allclose(report["faraday_defect"], 0, atol=2e-14)
        assert "reassociation_difference" not in report
        np.testing.assert_allclose(report["upper_reflected_flux_pairing"], reflected)
        np.testing.assert_array_equal(report["source_current_pairing"], source_current)
        for family in ("closed", "cap", "sheet"):
            np.testing.assert_allclose(report[f"{family}_current_assembly_change"], 0, atol=1e-16)
        assert report["history_sha256"] == history_hash
        assert report["full_model_accepted"] is False
        if potential_format == "direct":
            sheet_path, refined_output = tmp_path / "sheet.json", tmp_path / "refined.json"
            sheet_path.write_text(
                json.dumps(
                    dict(
                        options=dict(fixed_pairing=str(current), along_orders=[4, 6]),
                        provenance={
                            str(current): hashlib.sha256(current.read_bytes()).hexdigest()
                        },
                        complete=True,
                        levels=[
                            dict(
                                along_order=n,
                                complete=True,
                                pairing=(source_current * factor).tolist(),
                            )
                            for n, factor in ((4, 0.25), (6, 0.75))
                        ],
                    )
                )
            )
            monkeypatch.setattr(
                sys,
                "argv",
                [*sys.argv[:-1], str(refined_output), "--sheet-report", str(sheet_path)],
            )
            script["main"]()
            refined = json.loads(refined_output.read_text())
            np.testing.assert_allclose(refined["faraday_defect"], source_current / 2, atol=2e-14)
            np.testing.assert_allclose(refined["source_current_pairing"], 1.5 * source_current)
            np.testing.assert_allclose(
                refined["sheet_current_assembly_change"], source_current / 2
            )
            for family in ("closed", "cap"):
                np.testing.assert_array_equal(
                    refined[f"{family}_current_pairing"], report[f"{family}_current_pairing"]
                )


@pytest.mark.parametrize("historical", [False, True])
def test_vector_potential_control_uses_direct_flux_terms(monkeypatch, tmp_path, historical):
    """The current observer needs no truncated Br baseline."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    script = runpy.run_path(str(directory / "dynamic_current_pairing.py"))
    main = script["main"]
    reference, history, energy, geometry = (
        tmp_path / f"{s}.npz" for s in ("reference", "history", "energy", "geometry")
    )
    np.savez(reference, unused=0)
    np.savez(geometry, unused=0)
    rates = np.array([[0.1, 0.2], [0.3, 0.4]])
    np.savez(history, rate=rates, times=[0, 1])
    chi, upper = np.ones((3, 2)), 0.4 * np.ones((3, 2))
    np.savez(energy, H=np.eye(2), energy_degree=1, lower_jump=chi, upper_trace=upper)
    provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (reference, history, energy)
    }
    metadata = dict(
        sha256=provenance[str(history)], options=dict(reference=str(reference), energy=str(energy))
    )
    history.with_suffix(".json").write_text(json.dumps(metadata))
    reference.with_suffix(".json").write_text("{}")
    potential, output = tmp_path / "potential.json", tmp_path / "current.json"
    options = dict(history=str(history))
    if historical:
        locator = tmp_path / "old-weak.json"
        locator.write_text(json.dumps(dict(options=options)))
        options = dict(weak_report=str(locator))
    potential.write_text(
        json.dumps(
            dict(
                options=options,
                history_sha256=metadata["sha256"],
                columns=[0],
                times=[0, 1],
                direct_free_pairing=[[0.5, 0.6]],
                provenance=provenance,
            )
        )
    )
    h = dict(
        trial_upper_interface_start=1,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=1,
        trial_lower_closed_knots=np.array([0.23, 0.71]),
        trial_projection=None,
        current_degree=0,
        current_longitude_degree=0,
    )
    monkeypatch.setitem(
        main.__globals__, "read_steady", lambda p: (h, dict(cap={}), dict(geometry=str(geometry)))
    )
    monkeypatch.setitem(
        main.__globals__, "saved_current_coordinates", lambda h: (np.ones((5, 1)), None)
    )
    table = dict(points=np.array([[1.0, 0, 0]]), weights=np.ones(1), labels=np.zeros((1, 3)))

    def quadrature(*args, **kwargs):
        np.testing.assert_array_equal(kwargs["radial_breakpoints"]["closed"], [0.23, 0.71])
        assert kwargs["radial_breakpoints"]["cap"] == ()
        return dict(table)

    monkeypatch.setitem(main.__globals__, "chart_quadrature", quadrature)
    monkeypatch.setitem(main.__globals__, "lower_surface_jacobian", lambda *a: None)
    monkeypatch.setitem(
        main.__globals__, "potential_boundary_modes", lambda *a, **k: np.ones((1, 3, 1))
    )
    monkeypatch.setitem(
        main.__globals__,
        "current_source_quadrature",
        lambda *a, **k: (
            (region, np.ones((1, 3)), np.ones((1, 3)), np.ones((1, 2)))
            for region in ("closed", "cap")
        ),
    )
    monkeypatch.setitem(
        main.__globals__, "current_flux_edges", lambda *a: np.array([[[0.1, 0.2]]])
    )
    monkeypatch.setitem(
        main.__globals__, "sheet_flux_pairing", lambda *a, **k: (np.array([[0.3, 0.4]]), {})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "current",
            "--potential-report",
            str(potential),
            "--order",
            "2",
            "--longitudes",
            "2",
            "--along-order",
            "2",
            "--test-order",
            "2",
            "--test-longitudes",
            "2",
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text())
    reflected = script["lower_reflected_flux_pairing"](
        np.ones(3), chi[:, :1], chi @ rates.T, upper @ rates.T
    )
    completed = -np.array([[0.5, 0.6]]) + np.array([[0.5, 0.8]]) + reflected
    np.testing.assert_allclose(report["source_resolved_flux_pairing"], completed)
    np.testing.assert_allclose(report["green_identity_defect"], completed + rates.T[:1])
    assert set(report["current_flux_pairing"]) == {"closed", "cap", "sheet"}


def test_parallel_boundary_audits_require_serial_native_threads(diagnostics, monkeypatch):
    """Reject the unsafe BLAS configuration for concurrent workers."""
    verify = diagnostics["dynamic_boundary_power"]["verify_worker_environment"]
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    assert verify(3)["OMP_NUM_THREADS"] == "1"
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises(ValueError, match="before launching"):
        verify(3)
    assert verify(1)["OMP_NUM_THREADS"] == "2"


def test_boundary_power_keeps_all_cross_terms(diagnostics):
    """Retain every cross term when calculating power."""
    integrate = diagnostics["dynamic_boundary_power"]["boundary_power"]
    rng = np.random.default_rng(721)
    currents = rng.normal(size=(7, 3, 3, 4))
    current = currents.sum(axis=2)
    electric = rng.normal(size=(7, 3, 4, 4))
    weights = np.arange(1, 8) / 10
    actual = integrate(current, electric, weights)
    loss = sum(
        np.einsum("pct,pct,p->t", currents[:, :, i], electric[:, :, j], weights)
        for i in range(3)
        for j in range(3)
    )
    drive = np.einsum("pct,pct,p->t", current, electric[:, :, -1], weights)
    np.testing.assert_allclose(actual, [loss, drive], atol=2e-14)


@pytest.mark.parametrize("bad", [None, "history", "time", "finite"])
def test_independent_energy_balance_matches_history(diagnostics, bad):
    """Reject mixed trajectories and preserve signed power."""
    balance = diagnostics["dynamic_boundary_power"]["energy_balance"]
    lower = np.array([[2.0, 3.0], [-4.0, -6.0]])
    upper = np.array([[1.0, 4.0], [-2.0, -3.0]])
    volume = dict(history_sha256="trajectory", times=[0, 5], energy_rate=[3.0, 2.0])
    if bad == "history":
        volume["history_sha256"] = "another trajectory"
    elif bad == "time":
        volume["times"] = [0, 6]
    elif bad == "finite":
        volume["energy_rate"][1] = np.nan
    if bad:
        with pytest.raises(ValueError):
            balance(volume, "trajectory", [0, 5], lower, upper)
    else:
        result = balance(volume, "trajectory", [0, 5], lower, upper)
        np.testing.assert_array_equal(result["defect"], 0)
        np.testing.assert_array_equal(result["relative_defect"], 0)


@pytest.mark.parametrize("suffix", [".npz", ".json"])
@pytest.mark.parametrize("case", ["evolving", "equilibrium", "zero", "zero_reference"])
def test_volume_energy_driver_saves_matching_data_and_report(
    diagnostics, monkeypatch, tmp_path, suffix, case
):
    """Exercise CLI loading and saving with small field integrals."""
    main = diagnostics["dynamic_volume_energy"]["main"]
    geometry, reference, energy, current, source, history = (
        tmp_path / f"{name}.npz"
        for name in ("geometry", "reference", "energy", "current", "source", "history")
    )

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    np.savez(geometry, unused=0)
    np.savez(reference, trial_upper_interface_start=1, trial_upper_potential_coordinates=np.eye(1))
    reference_hash, geometry_hash = digest(reference), digest(geometry)
    reference.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=reference_hash,
                geometry=str(geometry),
                provenance={str(geometry): geometry_hash},
            )
        )
    )

    def save(path, arrays, **metadata):
        np.savez(path, **arrays)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=digest(path),
                    reference_sha256=reference_hash,
                    geometry_sha256=geometry_hash,
                    **metadata,
                )
            )
        )

    np.savez(source, min_degree=1, degree=1, coefficients=np.zeros((2, 3, 3, 1)))
    save(
        current,
        dict(current_toroidal_energy=np.ones((1, 1))),
        options=dict(sources=[str(source)]),
        provenance={str(source): digest(source)},
    )
    save(
        energy,
        dict(
            H=np.zeros((3, 3)) if case == "zero_reference" else 3 * np.eye(3),
            energy_degree=1,
            lower_jump=np.zeros((3, 3)),
            upper_trace=np.zeros((3, 3)),
            current_normal=np.zeros((2, 3, 1)),
        ),
        options=dict(
            current_energy=str(current), lower_energy="lower.npz", upper_free_energy="upper.npz"
        ),
    )
    states = np.array([[1.0, 2.0, 3.0], [1.1, 2.2, 3.3]])
    rates = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.4]])
    if case in ("equilibrium", "zero"):
        rates[:] = 0
    if case == "zero":
        states[:] = 0
    times = [0.0, 1.0]
    save(
        history,
        dict(state=states, rate=rates, times=times),
        options=dict(reference=str(reference), energy=str(energy)),
    )

    def potential_form(*args, lower, **kwargs):
        return (
            dict(
                gram=np.ones((1, 1)),
                potential_amplitudes=np.eye(1),
                current_amplitudes=np.zeros((1, 1)),
            )
            if lower
            else dict(gram=2 * np.eye(1))
        ), {}

    def volume_integral(*args, **kwargs):
        amplitudes = np.column_stack((states.T, rates.T))
        return amplitudes.T @ amplitudes

    monkeypatch.setitem(main.__globals__, "load_potential_form", potential_form)
    monkeypatch.setitem(main.__globals__, "magnetic_volume_gram", volume_integral)
    output = tmp_path / ("volume" + suffix)
    monkeypatch.setattr(
        sys, "argv", ["volume", "--history", str(history), "--output", str(output)]
    )
    main()
    data, report_path = output.with_suffix(".npz"), output.with_suffix(".json")
    report = json.loads(report_path.read_text())
    assert report["sha256"] == digest(data)
    assert report["options"]["output"] == str(data)
    assert report["history_sha256"] == digest(history)
    assert not (tmp_path / "volume.json.npz").exists()
    amplitudes = np.column_stack((states.T, rates.T))
    expected = amplitudes.T @ np.diag([2.0, 3.0, 2.0]) @ amplitudes
    reference_norm = np.zeros(4) if case == "zero_reference" else 3 * np.sum(amplitudes**2, axis=0)
    difference = np.diag(expected) - reference_norm
    with np.load(data) as saved:
        np.testing.assert_allclose(saved["volume_gram"], expected)
    np.testing.assert_allclose(report["energy_rate"], np.diag(expected[:2, 2:]))
    np.testing.assert_allclose(report["energy_difference"], difference[:2] / 2)
    np.testing.assert_allclose(report["rate_squared_norm_difference"], difference[2:])
    relative = report["relative_energy_change"] + report["relative_rate_norm_change"]
    for value, change, norm in zip(relative, difference, reference_norm, strict=True):
        if norm == 0:
            assert value is None
        else:
            assert value == pytest.approx(change / norm)
    diagnostics["dynamic_boundary_power"]["energy_balance"](
        report, digest(history), times, np.zeros((2, 2)), np.zeros((2, 2))
    )
    # Either suffix protects BOTH artifacts before any recomputation.
    before = digest(data), digest(report_path)
    with pytest.raises(SystemExit, match="2"):
        main()
    assert (digest(data), digest(report_path)) == before


@pytest.mark.parametrize("existing", [".npz", ".json"])
@pytest.mark.parametrize("requested", [".npz", ".json"])
def test_volume_output_checks_both_artifacts_before_loading(
    diagnostics, monkeypatch, tmp_path, existing, requested
):
    """Preserve either existing artifact, including an orphaned half."""
    protected = tmp_path / ("volume" + existing)
    protected.write_bytes(b"preserved evidence")
    monkeypatch.setattr(
        sys,
        "argv",
        ["volume", "--history", "absent.npz", "--output", str(tmp_path / ("volume" + requested))],
    )
    with pytest.raises(SystemExit, match="2"):
        diagnostics["dynamic_volume_energy"]["main"]()
    assert protected.read_bytes() == b"preserved evidence"


def test_dynamic_ribbon_orientation_and_field_line_measure(diagnostics, monkeypatch):
    """E_x=z*a(t), db_y/dt=-a(t) satisfy Faraday and E.B0=0."""
    functions = diagnostics["dynamic_ribbon_checks"]
    surface = functions["ribbon_surface"]

    def straight_chart(chart, labels):
        points = np.repeat(labels[:, None], 2, axis=1)
        J = np.broadcast_to(np.eye(3)[:, None], (len(labels), 3, 2, 3))
        return points, J

    monkeypatch.setitem(surface.__globals__, "tube_jacobian", straight_chart)
    q = np.array([1.2, 1.8])
    labels = np.column_stack((q, np.zeros(2), np.ones(2)))
    line = np.array([[0.5, 0], [0.5, 0]])
    points, area = surface({}, labels, line, 0, order=4)
    np.testing.assert_allclose(area.sum(axis=0), [0, 1, 0])
    amplitudes = np.array([1.5, -0.3, 4.2])
    B_rate = np.zeros((len(points), 3, len(amplitudes)))
    B_rate[:, 1] = -amplitudes
    flux = np.einsum("pc,pct->t", area, B_rate)
    tangent = np.column_stack((line, np.zeros(2)))
    start = labels.copy()
    start[:, 2] = 0
    E = np.zeros((2, 3, len(amplitudes)))
    E[:, 0] = amplitudes
    result = functions["ribbon_balance"](
        (dict(points=start), tangent, np.zeros_like(E)), (dict(points=labels), tangent, E), flux
    )
    np.testing.assert_allclose(result["relative_defect"], 0, atol=3e-16)
    reversed_result = functions["ribbon_balance"](
        (dict(points=labels), tangent, E), (dict(points=start), tangent, np.zeros_like(E)), -flux
    )
    np.testing.assert_allclose(reversed_result["relative_defect"], 0, atol=3e-16)


def test_ribbon_magnetic_integral_has_potential_and_toroidal_fields(diagnostics):
    """Uniform potential Bz plus curl B=jz gives a known full flux."""
    integrate = diagnostics["dynamic_ribbon_checks"]["magnetic_flux_rate"]
    basis = SHBasis(1, 1, legendre_method="scipy")
    index = np.flatnonzero(np.asarray(basis.m) == 0).item()
    potential_rates = np.array([0.3, 1.4])
    current_rates = np.array([0.8, -0.7])
    coefficients = np.zeros((2, 3, basis.coefficient_count, 2))
    coefficients[0, 0, index] = current_rates
    coefficients[:, 1, index] = np.sqrt(OUTER - INNER) / 2 * current_rates
    current = dict(
        basis=basis, coefficients=coefficients, source="independent-segments", current_field="free"
    )
    chi = np.zeros((basis.coefficient_count, 2))
    upper = chi.copy()
    upper[index] = OUTER * potential_rates
    directions = np.array([[1.0, 0.3, 0.4], [0.2, -0.5, 0.7], [-0.6, 0.2, -0.8]])
    points = directions / np.linalg.norm(directions, axis=1)[:, None]
    points *= np.linspace(INNER + 0.1, OUTER - 0.1, 3)[:, None]
    area = np.array([[0.1, -0.2, 0.3], [0.2, 0.7, -0.4], [0.8, 0.1, 0.6]])
    expected = area[:, 2].sum() * potential_rates
    expected += np.sum(-points[:, 1] * area[:, 0] + points[:, 0] * area[:, 1]) / 2 * current_rates
    for batch_size in (1, 7):
        actual = integrate(
            points, area, current, chi, upper, green_order=12, batch_size=batch_size
        )
        np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=1e-15)


def test_ribbon_driver_uses_one_history_and_both_connectivities(
    diagnostics, monkeypatch, tmp_path
):
    """Exercise file ownership and all three endpoint configurations."""
    main = diagnostics["dynamic_ribbon_checks"]["main"]
    history, reference, energy, current, sources, geometry = (
        tmp_path / f"{name}.npz"
        for name in ("history", "reference", "energy", "current", "sources", "geometry")
    )
    times = np.array([0.0, 5.0])
    for path in (reference, current, geometry):
        np.savez(path, unused=0)
    np.savez(history, times=times, state=np.ones((2, 1)), rate=np.ones((2, 1)))
    np.savez(
        energy,
        energy_degree=1,
        lower_jump=np.zeros((3, 1)),
        upper_trace=np.zeros((3, 1)),
        current_normal=np.zeros((2, 3, 1)),
    )
    np.savez(sources, min_degree=1, degree=1, coefficients=np.zeros((2, 3, 3, 1)))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    parent = dict(sha256=digest(reference), geometry=str(geometry))
    reference.with_suffix(".json").write_text(json.dumps(parent))
    current.with_suffix(".json").write_text(
        json.dumps(
            dict(
                reference_sha256=digest(reference),
                options=dict(sources=[str(sources)]),
                provenance={str(sources): digest(sources)},
            )
        )
    )
    energy.with_suffix(".json").write_text(
        json.dumps(
            dict(
                options=dict(current_energy=str(current)),
                provenance={str(current): digest(current)},
            )
        )
    )
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(history),
                reference_sha256=digest(reference),
                options=dict(reference=str(reference), energy=str(energy)),
                provenance={str(p): digest(p) for p in (reference, energy)},
            )
        )
    )
    h = dict(
        trial_lower_interface_intervals=2,
        trial_lower_closed_knots=np.array([0.23, 0.71]),
        cap_longitude_degree=0,
    )
    monkeypatch.setitem(
        main.__globals__, "read_steady", lambda p: (h, dict(closed={}, cap={}), parent)
    )
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    calls = []

    def patch(geometry, leg, edges, longitude, knots, order):
        np.testing.assert_array_equal(knots[0], [0.23, 0.5, 0.71])
        np.testing.assert_array_equal(knots[1], [0.5])
        table = dict(
            points=np.ones((2, 3)),
            labels=np.array([[0.1, longitude[0], 1], [0.2, longitude[0], 1]]),
            surface_jacobian=np.broadcast_to(np.eye(3)[:2], (2, 2, 3)),
            leg=np.full(2, leg),
            region=np.full(2, int(edges[0] > OUTER)),
        )
        return table, np.array([[1.0, 0, 0], [1.0, 0, 0]]), None, None

    def boundary(
        h, geometry, field, table, *, lower, source_order, cap_m, amplitudes, drive_scale
    ):
        np.testing.assert_array_equal(amplitudes, np.ones((1, 2)))
        calls.append((lower, int(table["leg"][0]), int(table["region"][0])))
        return np.zeros((2, 3, 2)), np.zeros((2, 3, 2)), None

    monkeypatch.setitem(main.__globals__, "patch_grid", patch)
    monkeypatch.setitem(main.__globals__, "boundary_values", boundary)
    monkeypatch.setitem(main.__globals__, "upper_geometry", lambda g, t: t)
    monkeypatch.setitem(
        main.__globals__,
        "ribbon_surface",
        lambda g, labels, weights, leg, order: (np.ones((2, 3)), np.ones((2, 3))),
    )
    monkeypatch.setitem(main.__globals__, "magnetic_flux_rate", lambda *a, **k: np.zeros(2))
    output = tmp_path / "ribbons.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ribbons",
            "--history",
            str(history),
            "--degrees",
            "1",
            "--orders",
            "2",
            "--longitudes",
            ".7",
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["history_sha256"] == digest(history)
    assert report["times"] == times.tolist()
    assert [(r["region"], r["leg"]) for r in report["rows"]] == [
        ("closed", None),
        ("cap", 0),
        ("cap", 1),
    ]
    assert set(calls) == {(True, leg, region) for leg in (0, 1) for region in (0, 1)} | {
        (False, 0, 1),
        (False, 1, 1),
    }
    assert not report["full_model_accepted"]
    assert not report["interface_crossing_ribbons"]


@pytest.mark.parametrize("steady", [False, True])
def test_total_power_driver_reintegrates_both_boundaries(
    diagnostics, monkeypatch, tmp_path, steady
):
    """Complete the energy budget without loading an evolution H."""
    main = diagnostics["dynamic_boundary_power"]["main"]
    history, reference, geometry = (
        tmp_path / f"{s}.npz" for s in ("history", "reference", "geometry")
    )
    np.savez(history, state=np.ones((2, 1)), times=[0.0, 5.0])
    for path in (reference, geometry):
        np.savez(path, unused=0)
    digest = hashlib.sha256(history.read_bytes()).hexdigest()
    parent = dict(sha256="reference", geometry=str(geometry))
    reference.with_suffix(".json").write_text(json.dumps(parent))
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest, reference_sha256="reference", options=dict(reference=str(reference))
            )
        )
    )
    volume = tmp_path / "volume.json"
    volume.write_text(
        json.dumps(
            dict(
                history_sha256=digest,
                times=[0.0, 5.0],
                energy_rate=[4.0, 4.0],
                independently_refined_source_forms=False,
            )
        )
    )
    h = dict(
        trial_lower_interface_intervals=1,
        trial_lower_closed_knots=np.array([0.23, 0.71]),
        cap_longitude_degree=0,
        steady=np.ones(1),
    )
    monkeypatch.setitem(main.__globals__, "read_steady", lambda p: (h, {}, parent))
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)

    def quadrature(geometry, boundary, **kwargs):
        if boundary == "inner":
            np.testing.assert_array_equal(kwargs["radial_breakpoints"]["closed"], [0.23, 0.71])
            assert kwargs["radial_breakpoints"]["cap"] == ()
        else:
            assert kwargs["radial_breakpoints"] == ()
        return dict(
            points=np.ones((2, 3)),
            labels=np.array([[0.1, 0.0, 1.0], [0.2, np.pi, 1.0]]),
            weights=np.ones(2),
        )

    monkeypatch.setitem(main.__globals__, "chart_quadrature", quadrature)
    monkeypatch.setitem(
        main.__globals__, "lower_surface_jacobian", lambda g, t: np.eye(3)[:2][None]
    )
    monkeypatch.setitem(
        main.__globals__, "upper_geometry", lambda g, t: dict(surface_jacobian=np.eye(3)[:2][None])
    )
    sides = []

    def boundary(
        h, geometry, field, table, *, lower, source_order, cap_m, amplitudes, drive_scale
    ):
        sides.append(lower)
        count = amplitudes.shape[1]
        current = np.zeros((1, 3, count))
        current[:, 0] = 1
        parts = np.zeros((1, 3, 2, count))
        parts[:, 0, 0] = 2
        parts[:, 0, 1] = -3
        return current, parts.sum(axis=2), parts

    monkeypatch.setitem(main.__globals__, "boundary_values", boundary)
    output = tmp_path / "power.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "power",
            *(
                ["--steady", str(reference)]
                if steady
                else ["--history", str(history), "--volume-report", str(volume)]
            ),
            "--rules",
            "2:2:2",
            "--workers",
            "1",
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["steady_sha256" if steady else "history_sha256"] == (
        "reference" if steady else digest
    )
    assert report["analytic_steady_energy_rate"] == steady
    assert sides == [True, True, False, False]
    np.testing.assert_array_equal(report["rows"][0]["loss"], [8.0] * (1 if steady else 2))
    np.testing.assert_array_equal(report["rows"][0]["drive_work"], [-12.0] * (1 if steady else 2))
    np.testing.assert_array_equal(report["rows"][0]["defect"], [-4.0] if steady else [0.0, 0.0])
    assert report["dynamic_solve"] != steady
    assert report["independent_boundary_work"]
    assert not report["independently_refined_volume_source_forms"]
    assert not report["full_model_accepted"]
