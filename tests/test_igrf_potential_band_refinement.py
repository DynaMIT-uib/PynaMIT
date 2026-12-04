"""Potential enrichment preserves fields and the physical Hall form."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def band(monkeypatch):
    """Use the fixed analytic dipole for small independent tests."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    for name in ("circuit_sheet_work", "sheet_source_work"):
        monkeypatch.setattr(importlib.import_module(name), "igrf_snapshot", lambda: dipole)
    return importlib.import_module("potential_band_refinement")


@pytest.mark.parametrize("radial_degree", [0, 1])
@pytest.mark.parametrize("refined_knots", [False, True])
def test_band_preserves_all_fields_and_has_exact_analytic_gradients(
    band, geometry, radial_degree, refined_knots
):
    """Embed scalars exactly, including refined knots and the gauge."""
    from experiments.igrf.boundary_geometry import lower_potential_traces
    from potential_refinement import refine_regional_trial
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if refined_knots:
        trial = refine_regional_trial(trial, np.array([0.25, 0.75]))
        count = int(trial["upper_interface_start"]) - int(h["trial_upper_interface_start"])
        h.update(
            **{"trial_" + k: v for k, v in trial.items()},
            steady=np.zeros(len(h["steady"]) + count),
        )
    rng = np.random.default_rng(157)
    h["steady"][:] = rng.normal(size=len(h["steady"]))
    before = {k: np.array(v, copy=True) for k, v in h.items()}
    fine, kept, added = band.extend_potential_band(h, 4, radial_degree)
    assert len(added) == 8 * (radial_degree + 1)
    new_trial = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    np.testing.assert_array_equal(fine["steady"][kept], h["steady"])
    np.testing.assert_array_equal(fine["steady"][added], 0)
    for key in h:
        np.testing.assert_array_equal(h[key], before[key])
    for region in ("closed", "cap"):
        for leg in (0, 1):
            a, v = np.meshgrid([0.09, 0.35, 0.8, 1.2, 1.5], [0.13, 0.8, 2.7, 5.3])
            labels = np.column_stack((a.ravel(), v.ravel(), np.ones(a.size)))
            x, J = tube_jacobian(geometry[region], labels)
            table = dict(
                points=x[:, leg],
                labels=labels,
                region=np.full(a.size, region == "cap"),
                leg=np.full(a.size, leg),
                surface_jacobian=J[:, :2, leg],
            )
            old_value, old_gradient = lower_potential_traces(
                trial, geometry, table, trial["projection"]
            )
            value, gradient = lower_potential_traces(
                new_trial, geometry, table, new_trial["projection"]
            )
            lower = int(trial["upper_interface_start"])
            np.testing.assert_allclose(value[:, :lower], old_value, atol=1e-13, rtol=2e-13)
            np.testing.assert_allclose(gradient[..., :lower], old_gradient, atol=2e-12, rtol=2e-12)
            analytic = band.band_gradients(table, 3, 4, radial_degree)
            np.testing.assert_allclose(gradient[..., added], analytic, atol=4e-15, rtol=2e-12)
            if region == "cap":
                np.testing.assert_array_equal(value[:, added], 0)
                np.testing.assert_array_equal(analytic, 0)
    # Endpoint value and meridional slope both vanish. Checking native
    # coefficients avoids evaluating a singular chart at its apex.
    p, intervals = 5, 2
    knots = np.r_[np.zeros(p), np.linspace(0, 1, intervals + 1), np.ones(p)]
    spline = band.BSpline(knots, np.eye(intervals + p), p)
    C = new_trial["lower_interface_coordinates"][: 3 * 9, added].reshape(3, 9, -1)
    for derivative in (0, 1):
        np.testing.assert_allclose(
            np.einsum("qi,imn->qmn", spline([0, 1], nu=derivative)[:, 2:-2], C), 0, atol=1e-15
        )


@pytest.mark.parametrize("radial_degree", [1, None])
def test_band_cross_work_matches_independent_physical_fields(band, geometry, radial_degree):
    """Source reciprocity equals direct K.E with both Hall signs."""
    from scripts.tools.check_igrf_source_solve import boundary_electric
    from sheet_source_work import lower_cross_work
    from steady_work import lower_loads, small_trial

    h, _, added = band.extend_potential_band(small_trial(geometry, 1), 3, radial_degree)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    rule = (4, 12, 28, 8)

    def samples():
        for chart in band.CHARTS:
            for _, _, q, dual, W, table in band.lower_source_rings(
                trial, geometry, chart, rule[0], rule[2], rule[3]
            ):
                n = table["points"] / band.INNER
                if radial_degree is None:
                    retained = band.lower_fourier_rows(trial, 2)
                    rows = np.setdiff1d(
                        np.arange(len(trial["lower_interface_coordinates"])), retained
                    )
                    K = band.added_lower_load(trial, geometry, table, rows)
                else:
                    G = band.band_gradients(table, 3, 3, radial_degree)
                    K = np.cross(n[..., None], G, axis=1)
                yield chart, q, dual, n, W, table, K

    forward, reverse = lower_cross_work(h, geometry, samples(), rule)
    direct, transpose = np.zeros_like(forward), np.zeros_like(reverse)
    for table, old in lower_loads(h, geometry, rule):
        new = old[..., added]
        Enew = boundary_electric(dipole, table["points"], new, sheet_current=new)[1]
        Eold = boundary_electric(dipole, table["points"], old, sheet_current=old)[1]
        direct += np.einsum("pci,pcj,p->ij", old, Enew, table["weights"])
        transpose += np.einsum("pci,pcj,p->ij", Eold, new, table["weights"])
    np.testing.assert_allclose(forward, direct, rtol=3e-9, atol=3e-12)
    np.testing.assert_allclose(reverse, transpose, rtol=3e-9, atol=3e-12)
    np.testing.assert_allclose(forward[added], reverse[added].T, rtol=2e-13, atol=2e-14)
    assert np.linalg.norm(forward - reverse) > 0.01 * np.linalg.norm(forward)


def test_complete_band_retains_all_radial_and_interface_directions(band, geometry):
    """The full band adds every radial and interface function."""
    from experiments.igrf.boundary_geometry import lower_potential_traces
    from potential_refinement import refine_regional_trial
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    trial = refine_regional_trial(trial, np.array([0.25, 0.75]))
    extra = int(trial["upper_interface_start"]) - int(h["trial_upper_interface_start"])
    h.update(**{"trial_" + k: v for k, v in trial.items()})
    h["steady"] = np.random.default_rng(983).normal(size=len(h["steady"]) + extra)
    fine, kept, added = band.extend_potential_band(h, 4, None)
    new_trial = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    C = new_trial["lower_interface_coordinates"]
    assert C.shape[0] == C.shape[1] == int(new_trial["upper_interface_start"])
    rows = np.setdiff1d(np.arange(len(C)), band.lower_fourier_rows(new_trial, 2))
    np.testing.assert_array_equal(C[np.ix_(rows, added)], np.eye(len(added)))
    np.testing.assert_array_equal(fine["steady"][kept], h["steady"])
    np.testing.assert_array_equal(fine["steady"][added], 0)
    labels = np.array([[0.2, 0.3, 1], [0.6, 1.2, 1], [1.3, 2.7, 1]])
    for region in ("closed", "cap"):
        x, J = tube_jacobian(geometry[region], labels)
        for leg in (0, 1):
            table = dict(
                points=x[:, leg],
                labels=labels,
                surface_jacobian=J[:, :2, leg],
                region=np.full(len(x), region == "cap"),
                leg=np.full(len(x), leg),
            )
            old_value, old_gradient = lower_potential_traces(
                trial, geometry, table, trial["projection"]
            )
            value, gradient = lower_potential_traces(
                new_trial, geometry, table, new_trial["projection"]
            )
            lower = int(trial["upper_interface_start"])
            np.testing.assert_allclose(value[:, :lower], old_value, rtol=2e-13, atol=2e-13)
            np.testing.assert_allclose(gradient[..., :lower], old_gradient, rtol=2e-12, atol=2e-12)
            current = band.added_lower_load(new_trial, geometry, table, rows)
            np.testing.assert_allclose(
                current,
                np.cross(x[:, leg, :, None] / band.INNER, gradient[..., added], axis=1),
                rtol=2e-12,
                atol=2e-12,
            )
            assert np.linalg.norm(current) > 0


def test_complete_band_assembly_keeps_parent_state_and_both_work_directions(
    band, geometry, monkeypatch, tmp_path
):
    """Batch new columns without replacing the physical equations."""
    import sheet_source_work
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    h["steady"][:] = np.random.default_rng(302).normal(size=len(h["steady"]))
    fine, kept, added = band.extend_potential_band(h, 4)
    trial = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    raw = np.setdiff1d(
        np.arange(len(trial["lower_interface_coordinates"])), band.lower_fourier_rows(trial, 2)
    )
    columns = [
        np.flatnonzero(
            np.isin(
                raw,
                np.setdiff1d(
                    band.lower_fourier_rows(trial, m), band.lower_fourier_rows(trial, m - 1)
                ),
            )
        )
        for m in (3, 4)
    ]
    rng = np.random.default_rng(732)
    C = rng.normal(size=(len(added), len(h["steady"]))) / 100
    D = np.eye(len(fine["steady"]))
    D[np.ix_(added, kept)], D[np.ix_(kept, added)] = C, -C.T
    f = np.zeros(len(fine["steady"]))
    f[kept] = rng.normal(size=len(kept))
    before, preconditioner, gpath, output = [
        tmp_path / name for name in ("old.npz", "matrix.npz", "geometry.npz", "fine.npz")
    ]
    np.savez(before, **h)
    np.savez(preconditioner, **h, D=D[np.ix_(kept, kept)], f=f[kept])
    np.savez(gpath, dummy=1)
    parent = dict(geometry=str(gpath))
    for path in (before, preconditioner):
        path.with_suffix(".json").write_text(json.dumps(parent))
    monkeypatch.setattr(band, "read_steady", lambda p: (h, geometry, parent))
    calls = []

    def cross(actual, g, samples, rule):
        assert g is geometry
        np.testing.assert_array_equal(actual["steady"], fine["steady"])
        selected = columns[len(calls)]
        # Force evaluation of the real raw-gradient sampler.
        assert next(samples)[-1].shape[-1] == len(selected)
        calls.append(selected)
        return D[:, added[selected]], D.T[:, added[selected]]

    monkeypatch.setattr(sheet_source_work, "lower_cross_work", cross)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "band",
            "--steady",
            str(before),
            "--preconditioner",
            str(preconditioner),
            "--longitude-degree",
            "4",
            "--rule",
            "4",
            "6",
            "16",
            "8",
            "--output",
            str(output),
        ],
    )
    band.main()
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["D"], D)
        np.testing.assert_array_equal(saved["f"], f)
        np.testing.assert_array_equal(saved["steady"], fine["steady"])
    report = json.loads(output.with_suffix(".json").read_text())
    assert not report["complete_work_reassembly"]
    assert report["requires_complete_work_refinement"]
    assert len(calls) == 2
    assert "parent embedding" in report["initial_state"]


def test_physical_faraday_work_quadrature_is_independent_of_source_inverse(
    band, geometry, monkeypatch
):
    """Refine electric-work integration, keeping its source inverse."""
    import potential_faraday_check as observer
    from steady_work import small_trial

    monkeypatch.setattr(observer, "igrf_snapshot", lambda: dipole)
    h = small_trial(geometry, 1)
    h["steady"] = np.random.default_rng(108).normal(size=len(h["steady"]))
    rules, work_orders = [], []
    inverse, rings = observer.sheet_current_potentials, observer.lower_source_rings

    def record_inverse(h, geometry, states, *rule, **kwargs):
        rules.append(rule)
        return inverse(h, geometry, states, *rule, **kwargs)

    def record_work(trial, geometry, chart, k, nv, order):
        work_orders.append((k, nv, order))
        return rings(trial, geometry, chart, k, nv, order)

    monkeypatch.setattr(observer, "sheet_current_potentials", record_inverse)
    monkeypatch.setattr(observer, "lower_source_rings", record_work)
    rule = (4, 6, 16, 8)
    fine = list(
        observer.physical_moments(h, geometry, 1, 3, 1, [rule], native_gauss=12, current_gauss=8)
    )[0]
    assert rules == [rule]
    assert set(work_orders) == {(2, 16, 12), (4, 16, 8)}
    coarse = list(observer.physical_moments(h, geometry, 1, 3, 1, [rule]))[0]
    finer = list(
        observer.physical_moments(h, geometry, 1, 3, 1, [rule], native_gauss=24, current_gauss=16)
    )[0]
    assert rules == [rule] * 3
    # The small two-panel trial has nonpolynomial metric factors;
    # test convergence, not equality of distinct Gauss rules.
    for name in ("norm", "normalized_mV"):
        coarse_error = np.linalg.norm(coarse[name] - finer[name])
        fine_error = np.linalg.norm(fine[name] - finer[name])
        assert fine_error < 0.01 * coarse_error


def test_band_audit_continues_old_solution_and_checks_every_row(band, monkeypatch, tmp_path):
    """New-row corrections move old coordinates and keep the drive."""
    audit = importlib.import_module("potential_band_audit")
    rng = np.random.default_rng(1312)
    A = rng.normal(size=(7, 7))
    hall = rng.normal(size=(7, 7))
    D = A.T @ A + 3 * np.eye(7) + hall - hall.T
    kept, added = np.array([0, 1, 4, 5, 6]), np.array([2, 3])
    upper_indices = np.array([4, 5, 6])
    upper = np.eye(3)
    drive = np.array([1.2, -0.3, 0.7])
    forcing = np.zeros(7)
    forcing[upper_indices] = drive
    parent_state = np.linalg.solve(D[np.ix_(kept, kept)], -forcing[kept])
    parent_path, extension = tmp_path / "parent.npz", tmp_path / "extension.npz"
    np.savez(parent_path, steady=parent_state, sample=[1])
    np.savez(extension, steady=np.zeros(7), sample=[1], D=D, f=forcing)
    parts = parent_path.with_suffix(".parts")
    parts.mkdir()
    old_work, upper_path = parts / "step-2.npz", parts / "upper-work.npz"
    np.savez(old_work, state=parent_state, work=np.zeros(5))
    np.savez(upper_path, indices=np.array([2, 3, 4]), D=upper, f=drive)
    extension.with_suffix(".parts").mkdir()
    cross_path = extension.with_suffix(".parts") / "work.npz"
    np.savez(cross_path, reverse=D[added].T)
    geometry_path = tmp_path / "geometry.npz"
    np.savez(geometry_path, sample=[2])
    parent = dict(
        complete_work_action=True,
        history=[dict(step=2)],
        geometry=str(geometry_path),
        work_checkpoints={str(old_work): audit.digest(old_work)},
        upper_work_sha256=audit.digest(upper_path),
        physical_upper_work_rule=[4, 16, 8],
    )
    assembly = dict(
        options=dict(steady=str(parent_path), longitude_degree=4, radial_degree=1),
        work_sha256=audit.digest(cross_path),
        provenance={},
    )
    for path, report in ((parent_path, parent), (extension, assembly)):
        path.with_suffix(".json").write_text(json.dumps(report))
    reports = {parent_path: parent, extension: assembly}

    def read(path):
        with np.load(path) as saved:
            h = {k: saved[k] for k in saved.files if k not in ("D", "f")}
        return (
            h,
            None,
            reports[path]
            if path in reports
            else json.loads(path.with_suffix(".json").read_text()),
        )

    monkeypatch.setattr(audit, "read_steady", read)

    def extend(h, *args):
        x = np.zeros(7)
        x[kept] = h["steady"]
        return dict(h, steady=x), kept, added

    monkeypatch.setattr(audit, "extend_potential_band", extend)

    def work(h, geometry, states, rule):
        lower = D.copy()
        lower[np.ix_(upper_indices, upper_indices)] -= upper
        return lower @ states, np.zeros(1), np.zeros((1, 1, 2)), np.zeros(1)

    monkeypatch.setattr(audit, "lower_source_work", work)
    output = tmp_path / "audit.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--extension",
            str(extension),
            "--rule",
            "4",
            "4",
            "16",
            "8",
            "--output",
            str(output),
        ],
    )
    audit.main()
    with np.load(output) as saved:
        np.testing.assert_allclose(saved["state"], np.linalg.solve(D, -forcing), atol=2e-15)
        np.testing.assert_allclose(saved["work"], 0, atol=2e-15)
        np.testing.assert_array_equal(saved["forcing"], forcing)
        assert np.linalg.norm(saved["state"][kept] - parent_state) > 0.01


@pytest.mark.parametrize("radial_degree", [1, None])
def test_path_comparison_keeps_correction_iterates_and_exact_old_state(
    band, geometry, monkeypatch, tmp_path, radial_degree
):
    """Observe iterations without interpreting them as time samples."""
    from steady_work import small_trial

    check = importlib.import_module("potential_band_paths")
    old = small_trial(geometry, 1)
    old["steady"][:] = np.random.default_rng(172).normal(size=len(old["steady"]))
    h, kept, added = band.extend_potential_band(old, 4, radial_degree)
    embedded = h["steady"].copy()
    h["steady"][added] = 0.1
    iterations = np.column_stack((embedded, h["steady"] * 0.9, h["steady"]))
    before, after = tmp_path / "before.npz", tmp_path / "after.npz"
    np.savez(before, **old)
    np.savez(after, **h)
    ipath = tmp_path / "iterations.npz"
    np.savez(ipath, states=iterations)
    gpath = tmp_path / "geometry.npz"
    np.savez(gpath, x=[1])
    common = dict(geometry=str(gpath), provenance={str(gpath): check.digest(gpath)})
    reports = {
        before: dict(common, sha256=check.digest(before)),
        after: dict(
            common,
            sha256=check.digest(after),
            complete_work_action=True,
            states=str(ipath),
            states_sha256=check.digest(ipath),
            history=[
                dict(step=k, scaled_residual_relative_to_drive=1e-7 / (k + 1)) for k in range(3)
            ],
        ),
    }
    for path, report in reports.items():
        path.with_suffix(".json").write_text(json.dumps(report))
    monkeypatch.setattr(
        check, "read_steady", lambda p: (old if p == before else h, geometry, reports[p])
    )

    def observe(actual, g, states, parts, **kwargs):
        assert actual is h and g is geometry
        np.testing.assert_array_equal(states[kept, 0], old["steady"])
        np.testing.assert_array_equal(states[added, 0], 0)
        np.testing.assert_array_equal(states[:, 1:], iterations)
        assert kwargs["longitudes"] == [0.7, 4.6]
        return [
            dict(case=k, kind=kind, circulation_V=0.0)
            for k in range(4)
            for kind in ("lower_patch", "upper_loop", "closed_ribbon", "cap_ribbon")
        ], []

    monkeypatch.setattr(check, "physical_path_checks", observe)
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["paths", "--before", str(before), "--after", str(after), "--output", str(output)],
    )
    if radial_degree is not None:
        sys.argv += ["--radial-degree", str(radial_degree)]
    check.main()
    result = json.loads(output.read_text())
    assert not result["dynamic_solve"] and not result["full_model_accepted"]
    assert [c["name"] for c in result["cases"]] == [
        "before",
        "after-work-step0",
        "after-work-step1",
        "after-work-step2",
    ]
    with np.load(result["states"]) as saved:
        np.testing.assert_array_equal(saved["states"][:, -1], h["steady"])
