"""The interface trace space must grow with the bulk approximation."""

from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_interface_extension_retains_fields_balance_and_independent_traces(monkeypatch, geometry):
    """New traces preserve old fields and total current balance."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from interface_current_refinement import current_rows, extend_interface_currents
    from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
    from scripts.tools.check_igrf_source_solve import current_coordinates

    Q, _ = current_coordinates(geometry, radial_degree=3, longitude_degree=2)
    lifting = Q[20:].copy()
    lifting[:40] = cap_residue_lifting(lifting[:40].reshape(2, 4, 5, -1)).reshape(40, -1)
    raw = np.zeros((3 * 6 * 9 + 18, Q.shape[1] + 2))
    raw[current_rows(3, 5, 5, 9), : Q.shape[1]] = Q
    raw[4 * 9 + 8, -1] = 1
    h = dict(
        coordinates=Q,
        lifting=lifting,
        current_amplitudes=raw,
        current_degree=5,
        current_longitude_degree=4,
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.eye(3),
        steady=np.arange(raw.shape[1] + 6.0),
    )
    fine, kept, added, balance = extend_interface_currents(geometry, h, 4)
    np.testing.assert_array_equal(fine["steady"][kept], h["steady"])
    np.testing.assert_array_equal(fine["steady"][added], 0)
    np.testing.assert_allclose(balance @ fine["coordinates"], 0, atol=3e-15)
    np.testing.assert_allclose(
        fine["current_amplitudes"] @ fine["steady"][5:-1],
        raw @ h["steady"][5:-1],
        atol=2e-14,
        rtol=3e-16,
    )
    base, width = Q.shape[1], 9
    new = fine["coordinates"][:, base:]
    residues = np.einsum(
        "p,lpmf->lmf", (-1.0) ** np.arange(4), new[4 * width : 12 * width].reshape(2, 4, width, -1)
    )
    traces = np.vstack(
        (
            residues[:, 5:].reshape(8, -1),
            new[12 * width :].reshape(2, width, -1)[:, 5:].reshape(8, -1),
        )
    )
    np.testing.assert_allclose(traces, np.eye(16), atol=2e-16)
    lifted = fine["lifting"][: 8 * width].reshape(2, 4, width, -1)
    np.testing.assert_allclose(
        np.einsum("p,lpmf->lmf", (-1.0) ** np.arange(4), lifted[..., base:]), residues, atol=2e-16
    )
    # Successive enlargement must preserve the previous physical span.
    middle, k, _, _ = extend_interface_currents(geometry, h, 3)
    end, kk, _, _ = extend_interface_currents(geometry, middle, 4)
    np.testing.assert_array_equal(end["steady"][kk[k]], h["steady"])


@pytest.mark.parametrize("retained_order, omitted", [(12, np.sqrt(2)), (20, 0.0)])
def test_fourier_observer_uses_parseval_not_double_counted_constant(
    monkeypatch, retained_order, omitted
):
    """A constant and two harmonics have their analytic RMS values."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from steady_reference_current_spectrum import spectrum

    v = 2 * np.pi * np.arange(128) / 128
    result = spectrum(3 + 2 * np.cos(13 * v) + np.sin(4 * v), retained_order)
    assert result["rms"] == pytest.approx(np.sqrt(11.5))
    assert result["omitted_rms"] == pytest.approx(omitted, abs=1e-14)


def test_matched_cap_and_interface_bands_have_only_the_global_current_constraint(
    monkeypatch, geometry
):
    """Retain every radial mode and sheet at each new longitude."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from cap_longitude_refinement import extend_cap_currents
    from interface_current_refinement import extend_interface_currents
    from scipy.linalg import svdvals
    from scripts.tools.check_igrf_source_solve import current_coordinates
    from sources import current_trial

    h = current_trial(
        geometry,
        dict(cap_degree=4, cap_longitude_degree=12, closed_degree=3, closed_longitude_degree=13),
    )
    h.update(
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        steady=np.zeros(h["current_amplitudes"].shape[1]),
    )
    h, *_ = extend_cap_currents(geometry, h, 4, 13)
    h["steady"] = np.zeros(h["current_amplitudes"].shape[1])
    h, *_ = extend_interface_currents(geometry, h, 13)
    S = h["current_amplitudes"]
    active = np.any(S != 0, axis=1)
    # Closed P3, both cap P4, both sheets, all through longitude13.
    expected = (4 + 2 * 5 + 2) * 27
    assert np.count_nonzero(active) == expected
    assert S.shape[1] == expected - 1
    singular = svdvals(S[active])
    assert singular[-1] > 1e-3 * singular[0]
    _, balance = current_coordinates(geometry, radial_degree=4, longitude_degree=13)
    np.testing.assert_allclose(balance @ S, 0, atol=3e-14)


def test_upper_green_fields_follow_the_interface_width(monkeypatch, geometry):
    """New sheet and FAC modes reach the upper Green evaluator."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from interface_current_refinement import current_rows
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from sources import upper_current_fields

    labels = np.array([[0.4, 0.6, 0.0]])
    points = tube_jacobian(geometry["cap"], labels)[0][0]
    table = dict(
        points=points,
        labels=np.repeat(labels, 2, axis=0),
        leg=np.arange(2),
        region=np.ones(2, dtype=int),
    )
    fields = []
    for m in (2, 3):
        width = 2 * m + 1
        Q = np.eye(14 * width)
        trial = dict(
            coordinates=Q,
            current_amplitudes=Q,
            cap_coordinates=np.empty((4 * width, 0)),
            cap_degree=3,
            cap_longitude_degree=m,
        )
        B = upper_current_fields(geometry, table, trial, order=8, cap_longitude_degree=m)
        fields.append(B)
        assert B.shape == (2, 3, 14 * width)
        amplitudes = np.zeros((14 * width, 2))
        amplitudes[5 * width - 1, 0] = 1
        amplitudes[13 * width - 1, 1] = 1
        actual = upper_current_fields(
            geometry, table, trial, order=8, cap_longitude_degree=m, amplitudes=amplitudes
        )
        np.testing.assert_allclose(actual, B @ amplitudes, atol=1e-15, rtol=1e-14)
        assert np.all(np.linalg.norm(actual, axis=(0, 1)) > 1e-5)
    np.testing.assert_allclose(
        fields[1][..., current_rows(3, 5, 3, 7)], fields[0], atol=2e-14, rtol=2e-12
    )


@pytest.mark.parametrize("target_m", [12, 13])
def test_cap_radial_extension_keeps_full_old_space_and_only_adds_bounded_currents(
    monkeypatch, geometry, target_m
):
    """Growing P or P/M preserves sheets, logs and potentials."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from cap_longitude_refinement import extend_cap_currents
    from sources import current_trial

    h = current_trial(
        geometry,
        dict(cap_degree=4, cap_longitude_degree=12, closed_degree=6, closed_longitude_degree=13),
    )
    rng = np.random.default_rng(671)
    first, logs = 5, 2
    h.update(
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=rng.normal(size=(8, 3)),
        closed_log_amplitudes=rng.normal(size=(5, logs)),
        steady=rng.normal(size=first + h["current_amplitudes"].shape[1] + logs),
    )
    fine, extra, raw, kept, added = extend_cap_currents(geometry, h, 6, target_m)
    width = 2 * target_m + 1
    expected = 2 * 25 + 6 * (width - 25)
    assert len(added) == 2 * expected
    assert extra.shape == (7 * width, expected)
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(kept) + len(added)))
    state = np.zeros(len(kept) + len(added))
    state[kept] = h["steady"]
    np.testing.assert_array_equal(state[:first], h["steady"][:first])
    np.testing.assert_array_equal(state[-logs:], h["steady"][-logs:])
    np.testing.assert_allclose(
        fine["current_amplitudes"] @ state[first:-logs],
        h["current_amplitudes"] @ h["steady"][first:-logs],
        atol=1e-14,
    )
    np.testing.assert_allclose(fine["cap_balance"] @ fine["cap_coordinates"], 0, atol=3e-14)
    np.testing.assert_allclose(
        np.einsum("p,pvc->vc", (-1.0) ** np.arange(7), extra.reshape(7, width, -1)), 0, atol=2e-15
    )
    block = (int(h["current_degree"]) + 1) * (2 * int(h["current_longitude_degree"]) + 1)
    np.testing.assert_array_equal(raw[:block], 0)
    np.testing.assert_array_equal(raw[3 * block :], 0)
    for key in (
        "coordinates",
        "lifting",
        "closed_log_amplitudes",
        "trial_upper_potential_coordinates",
    ):
        np.testing.assert_array_equal(fine[key], h[key])
    assert np.linalg.matrix_rank(extra) == expected


@pytest.mark.parametrize("m", [12, 16])
def test_lower_point_evaluator_keeps_the_lifting_width(monkeypatch, m):
    """The direct observer must use the same source layout as work."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import sources

    from tests.test_igrf_current_projection import dipole

    width = 2 * m + 1
    h = dict(
        coordinates=np.zeros((14 * width, 2)),
        current_amplitudes=np.zeros((14 * width, 2)),
        lifting=np.zeros((10 * width, 2)),
        current_degree=3,
        current_longitude_degree=m,
        lower_source_representation="direct-green",
        steady=np.ones(2),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_projection=np.empty((0, 0)),
    )
    points = sources.INNER * np.array([[0.6, 0, 0.8]])
    seen = []

    def inverse(geometry, table, amplitudes, *, radial_degree, longitude_degree, **kwargs):
        w = 2 * longitude_degree + 1
        assert len(amplitudes) == (3 * (radial_degree + 1) + 2) * w
        seen.append((radial_degree, longitude_degree))
        return np.zeros((1, 1)), np.zeros((1, 3, 1))

    monkeypatch.setattr(sources, "lower_current_potential", inverse)
    monkeypatch.setattr(
        sources, "potential_boundary_modes", lambda *args, **kwargs: np.zeros((1, 3, 1))
    )
    sources.boundary_values(
        h, None, dipole, dict(points=points), lower=True, source_order=8, cap_m=m
    )
    assert seen == [(3, m), (3, m)]


def test_crossed_study_embeds_rectangular_upper_coordinates_exactly(monkeypatch):
    """The smaller cell is a subspace, not a refit of its field."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    from cap_upper_check import upper_state_embedding
    from upper_refinement import upper_embedding

    coarse = dict(
        upper_interface_start=3,
        upper_interface_radial_degree=0,
        upper_potential_degree=2,
        upper_interface_longitude_degree=1,
        upper_potential_coordinates=np.eye(14, 10),
    )
    fine = dict(coarse, upper_potential_degree=3, upper_interface_longitude_degree=2)
    rows = upper_embedding(coarse, fine)
    fine["upper_potential_coordinates"] = np.zeros((25, 12))
    fine["upper_potential_coordinates"][rows, :10] = coarse["upper_potential_coordinates"]
    h = {"trial_" + k: v for k, v in coarse.items()}
    g = {"trial_" + k: v for k, v in fine.items()}
    h.update(steady=np.arange(15.0), current_amplitudes=np.eye(2))
    g.update(steady=np.zeros(17), current_amplitudes=np.eye(2))
    kept = upper_state_embedding(h, g)
    np.testing.assert_array_equal(kept, np.r_[np.arange(13), [15, 16]])
    g["trial_upper_potential_coordinates"][rows[0], 0] += 1e-8
    with pytest.raises(AssertionError):
        upper_state_embedding(h, g)


def test_interface_work_export_preserves_hall_directions_and_final_state(monkeypatch, tmp_path):
    """Reuse saved cross blocks without symmetrizing the lower work."""
    import json
    import sys

    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import interface_work_checkpoint as export

    path, old, operator, mesh, output = (
        tmp_path / name
        for name in ("state.npz", "old.npz", "operator.npz", "geometry.npz", "audit.npz")
    )
    h = dict(steady=np.arange(1.0, 5.0))
    np.savez(path, **h)
    np.savez(old, steady=np.ones(3))
    np.savez(mesh, marker=1)
    old_D = np.array([[2, 0.1, 0.2], [0.3, 3, 0.4], [0.5, 0.6, 4]])
    np.savez(operator, D=old_D, f=np.arange(1.0, 4.0))
    parts = path.with_suffix(".parts")
    parts.mkdir()
    (parts / "inputs.json").write_text(
        json.dumps(
            dict(
                options=dict(steady=str(old), preconditioner=str(operator), longitude_degree=20),
                provenance={str(p): export.digest(p) for p in (old, operator)},
            )
        )
    )
    for name, values in (
        (
            "lower-work",
            dict(
                forward=np.array([[0.4], [0.5], [0.6], [0.7]]),
                reverse=np.array([[0.8], [0.9], [0.6], [1.1]]),
            ),
        ),
        (
            "upper-work",
            dict(
                indices=np.array([1, 2, 3]),
                f=np.array([5.0, 7.0, 9.0]),
                D=np.array([[1, 0.2, 0.3], [0.2, 2, 0.4], [0.3, 0.4, 3]]),
            ),
        ),
        ("step-2", dict(state=h["steady"], work=h["steady"] / 100)),
    ):
        p = parts / (name + ".npz")
        np.savez(p, **values)
        p.with_suffix(".json").write_text(json.dumps(dict(sha256=export.digest(p))))
    work = parts / "step-2.npz"
    report = dict(
        sha256=export.digest(path),
        geometry=str(mesh),
        history=[dict(step=2)],
        work_checkpoints={str(work): export.digest(work)},
        physical_work_rule=[8, 4, 16, 4],
        physical_upper_work_rule=[8, 16, 4],
    )
    path.with_suffix(".json").write_text(json.dumps(report))
    monkeypatch.setattr(export, "read_steady", lambda p: (h, None, report))
    monkeypatch.setattr(
        export,
        "extend_interface_currents",
        lambda *args: (h, np.array([0, 1, 3]), np.array([2]), None),
    )
    monkeypatch.setattr(sys, "argv", ["export", "--steady", str(path), "--output", str(output)])
    export.main()
    with np.load(output.with_name("audit-preconditioner.npz")) as z:
        np.testing.assert_allclose(z["D"][np.ix_([0, 1, 3], [0, 1, 3])], old_D)
        np.testing.assert_allclose(z["D"][:, 2], [0.4, 0.7, 2.6, 1.1])
        np.testing.assert_allclose(z["D"][2], [0.8, 1.1, 2.6, 1.5])
        np.testing.assert_allclose(z["f"], [1, 2, 7, 3])
        np.testing.assert_array_equal(z["steady"], h["steady"])
    with np.load(output) as z:
        np.testing.assert_array_equal(z["state"], h["steady"])
        np.testing.assert_array_equal(z["work"], h["steady"] / 100)
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert metadata["steady_sha256"] == report["sha256"]
    assert metadata["complete_work_action"]
