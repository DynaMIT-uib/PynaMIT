"""Joint FAC refinement preserves fields and the full Hall work form."""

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
def joint(monkeypatch):
    """Use analytic dipole geometry for the new source assembly."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    module = importlib.import_module("closed_joint_refinement")
    for name in ("circuit_sheet_work", "sheet_source_work"):
        monkeypatch.setattr(importlib.import_module(name), "igrf_snapshot", lambda: dipole)
    return module


@pytest.mark.parametrize("storage_m", [2, 6])
def test_joint_current_rectangle_embeds_old_fields_and_adds_each_mode_once(joint, storage_m):
    """Padding storage changes no old field or log coordinate."""
    rng = np.random.default_rng(9183)
    p, m = 5, storage_m
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    raw = np.zeros((3 * size + 2 * width, 10))
    closed_rows = np.r_[0:3, width : width + 3]
    raw[closed_rows, np.arange(6)] = 1
    raw[size:, 6:] = rng.normal(size=(2 * size + 2 * width, 4))
    h = dict(
        current_amplitudes=raw,
        current_degree=p,
        current_longitude_degree=m,
        cap_coordinates=np.zeros((10, 2)),
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.ones((3, 3)),
        steady=rng.normal(size=18),  # Five potentials, ten regular currents, three logs.
    )
    fine, kept, added, rows = joint.extend_closed_trial(h, 3, 3)
    assert len(added) == 4 * 7 - 2 * 3
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(fine["steady"])))
    np.testing.assert_array_equal(fine["steady"][kept], h["steady"])
    np.testing.assert_array_equal(fine["steady"][added], 0)
    np.testing.assert_array_equal(fine["steady"][-3:], h["steady"][-3:])
    columns = kept[5:15] - 5
    new = fine["current_amplitudes"][:, columns]
    fine_width = 2 * max(m, 3) + 1
    fine_size = (p + 1) * fine_width
    expanded = new[: 3 * fine_size].reshape(3, p + 1, fine_width, -1)
    np.testing.assert_array_equal(
        expanded[:, :, :width], raw[: 3 * size].reshape(3, p + 1, width, -1)
    )
    np.testing.assert_array_equal(expanded[:, :, width:], 0)
    np.testing.assert_array_equal(
        new[3 * fine_size :].reshape(2, fine_width, -1)[:, :width],
        raw[3 * size :].reshape(2, width, -1),
    )
    final_rows = np.flatnonzero(np.any(fine["current_amplitudes"][:fine_size], axis=1))
    expected_rows = (fine_width * np.arange(4)[:, None] + np.arange(7)).ravel()
    np.testing.assert_array_equal(final_rows, expected_rows)
    np.testing.assert_array_equal(
        np.sort(rows), np.setdiff1d(np.arange(4 * 7), [0, 1, 2, 7, 8, 9])
    )


def test_source_reciprocity_border_matches_independent_full_sheet_work(joint, geometry):
    """Pair physical fields, including sheets, logs and Hall signs."""
    from closed_local_sources import flux_samples
    from scripts.tools.check_igrf_source_solve import boundary_electric
    from steady_work import lower_loads, small_trial

    h = small_trial(geometry, 1)
    rule = (4, 12, 28, 6)
    source = joint.surface_poisson(
        flux_samples(geometry, rule[0], rule[2], rule[3], 1, degrees=[0, 1]),
        *rule[:3],
        source="current_flux",
    )
    forward, reverse = joint.closed_cross_work(h, geometry, source, rule, rule)
    direct, transpose = np.zeros_like(forward), np.zeros_like(reverse)
    basis = joint.splines(rule[0])
    V, Vv = joint.fourier(2 * np.pi * np.arange(rule[2]) / rule[2], rule[1])
    # The direct path synthesizes every retained physical current,
    # instead of contracting their source charges with Hodge scalars.
    tables = (
        (chart, q, dual)
        for chart in joint.CHARTS
        for _, _, q, dual, _, _ in joint.lower_source_rings(
            {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")},
            geometry,
            chart,
            rule[0],
            rule[2],
            rule[3],
        )
    )
    for (table, old), (chart, q, dual) in zip(lower_loads(h, geometry, rule), tables, strict=True):
        new = joint.chart_gradients(source, chart, basis, q, dual, V, Vv)
        Enew = boundary_electric(dipole, table["points"], new, sheet_current=new)[1]
        Eold = boundary_electric(dipole, table["points"], old, sheet_current=old)[1]
        direct += np.einsum("pci,pcj,p->ij", old, Enew, table["weights"])
        transpose += np.einsum("pci,pcj,p->ij", Eold, new, table["weights"])
    np.testing.assert_allclose(forward, direct, rtol=5e-10, atol=4e-12)
    np.testing.assert_allclose(reverse, transpose, rtol=5e-10, atol=4e-12)
    assert np.linalg.norm(forward - reverse) > 0.01 * np.linalg.norm(forward)


def test_joint_work_resumes_and_solves_all_coupled_coordinates(joint, monkeypatch, tmp_path):
    """Resume work without freezing fields or symmetrizing Hall."""
    rng = np.random.default_rng(5193)
    K = rng.normal(size=(24, 9))
    hall = rng.normal(size=(24, 24))
    R = 5 * np.eye(24) + hall - hall.T
    D = K.T @ R @ K
    kept, added = np.array([0, 1, 4, 5, 6, 8]), np.array([2, 3, 7])
    f = np.zeros(9)
    f[kept] = rng.normal(size=6)
    original = dict(steady=rng.normal(size=6), sample=np.arange(4.0))
    matrix, initial = tmp_path / "matrix.npz", tmp_path / "initial.npz"
    np.savez(matrix, **original, D=D[np.ix_(kept, kept)], f=f[kept])
    np.savez(initial, **original)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, sample=[1])
    reports = {}
    for path in (matrix, initial):
        report = dict(
            sha256=joint.digest(path),
            geometry=str(geometry),
            provenance={str(geometry): joint.digest(geometry)},
        )
        reports[path] = report
        path.with_suffix(".json").write_text(json.dumps(report))
    source = tmp_path / "sources.npz"
    np.savez(source, coeff=np.arange(3.0).reshape(1, 1, 3))
    source.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=joint.digest(source),
                geometry_sha256=joint.digest(geometry),
                degrees=[0, 1, 2, 3],
                current_m=2,
                rule=[4, 2, 8, 4],
            )
        )
    )
    monkeypatch.setattr(joint, "read_steady", lambda path: (dict(original), None, reports[path]))
    fine = dict(original, steady=np.zeros(9))
    fine["steady"][kept] = original["steady"]
    monkeypatch.setattr(joint, "extend_closed_trial", lambda *a: (fine, kept, added, np.arange(3)))
    calls = []

    def cross_work(h, geometry, coefficients, source_rule, rule):
        indices = coefficients.ravel().astype(int)
        calls.append(indices.tolist())
        return D[:, added[indices]], D[added[indices]].T

    monkeypatch.setattr(joint, "closed_cross_work", cross_work)
    output = tmp_path / "refined.npz"
    options = [
        "refine",
        "--steady",
        str(initial),
        "--preconditioner",
        str(matrix),
        "--sources",
        str(source),
        "--degree",
        "3",
        "--longitude-degree",
        "2",
        "--rule",
        "4",
        "2",
        "8",
        "4",
        "--batch-size",
        "2",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", options + ["--stop-after", "2"])
    joint.main()
    assert calls == [[0, 1]]
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", options)
    joint.main()
    assert calls == [[0, 1], [2]]
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["D"], D)
        np.testing.assert_array_equal(saved["f"], f)
        np.testing.assert_allclose(saved["steady"], np.linalg.solve(D, -f), rtol=2e-13, atol=2e-14)
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["requires_complete_work_refinement"]
    assert not report["full_model_accepted"]
    assert report["added_reciprocity_relative"] == 0
