"""Nested meridional fields, integration and reusable coupled solves."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scipy.linalg import lu_factor, lu_solve

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def refinement(monkeypatch):
    """Load the scientific experiment without executing its CLI."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("potential_refinement")


def test_cap_and_closed_insertions_preserve_all_existing_fields(refinement, geometry):
    """Retain nontrivial coordinates through alternating refinements."""
    from experiments.igrf.boundary_geometry import lower_potential_traces
    from steady_check import tube_jacobian
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    rng = np.random.default_rng(281)
    C = trial["lower_interface_coordinates"]
    trial["lower_interface_coordinates"] = C + rng.normal(size=C.shape) / len(C)
    labels = np.column_stack((rng.uniform(0.002, 1.56, 30), rng.uniform(0, 6, 30), np.ones(30)))
    for region, knots in (
        ("closed", [0.25]),
        ("cap", [0.125, 0.375]),
        ("closed", [0.25, 0.75]),
        ("cap", [0.125, 0.375, 0.625]),
    ):
        fine = refinement.refine_regional_trial(trial, knots, region=region)
        count = int(trial["upper_interface_start"])
        for r, name in enumerate(("closed", "cap")):
            x, J = tube_jacobian(geometry[name], labels)
            for leg in (0, 1):
                table = dict(
                    points=x[:, leg],
                    labels=labels,
                    surface_jacobian=J[:, :2, leg],
                    region=np.full(30, r),
                    leg=np.full(30, leg),
                )
                old = lower_potential_traces(trial, geometry, table, trial["projection"])
                new = lower_potential_traces(fine, geometry, table, fine["projection"])
                for a, b in zip(old, new, strict=True):
                    np.testing.assert_allclose(a, b[..., :count], atol=3e-13, rtol=3e-12)
                    if r != int(region == "cap"):
                        np.testing.assert_array_equal(b[..., count:], 0)
        trial = fine


def test_cap_refinement_has_exact_endpoint_order_and_full_rank(refinement, geometry):
    """Independent added amplitudes preserve interface traces."""
    from scripts.tools.check_igrf_interface_potential import regional_refinement_traces
    from steady_work import small_trial

    from tests.test_igrf_interface_potential import sphere

    h = small_trial(geometry, 1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    knots = [0.125, 0.375]
    fine = refinement.refine_regional_trial(trial, knots, region="cap")
    native = BSpline(np.r_[np.zeros(6), 0.5, np.ones(6)], np.eye(7), 5)
    for knot in knots:
        native = native.insert_knot(knot)
    C = fine["lower_cap_spline_coefficients"]
    np.testing.assert_array_equal(C[:4], 0)
    combined = np.column_stack((native.c[:, 4:], C))[4:]
    assert combined.shape[0] == combined.shape[1]
    assert np.linalg.cond(combined) < 20
    rng = np.random.default_rng(19)
    labels = np.column_stack((rng.uniform(0.02, 1.54, 60), rng.uniform(0, 6, 60)))
    legs = np.arange(60) % 2
    options = dict(
        knots=knots,
        radial_degree=5,
        radial_intervals=2,
        longitude_degree=2,
        spline_coefficients=C,
        region="cap",
    )
    _, J = sphere(labels, legs)
    value, gradient = regional_refinement_traces(labels, np.ones(60), legs, J, **options)
    for direction in range(2):
        step = 1e-6
        shifted = []
        for sign in (-1, 1):
            q = labels.copy()
            q[:, direction] += sign * step
            shifted.append(
                regional_refinement_traces(
                    q, np.ones(60), legs, None, **options, include_gradient=False
                )[0]
            )
        np.testing.assert_allclose(
            (shifted[1] - shifted[0]) / (2 * step),
            np.einsum("pci,pc->pi", gradient, J[:, direction]),
            rtol=2e-6,
            atol=2e-8,
        )


def test_cap_source_rule_splits_inserted_knots(refinement):
    """Integration must know the actual cap potential mesh."""
    from circuit_sheet_work import lower_source_rule

    trial = dict(lower_interface_intervals=2, lower_cap_knots=[0.125, 0.375])
    a, w, _ = lower_source_rule(trial, ("cap", 0), 4, 8)
    value = np.maximum(np.sin(a) - 0.125, 0) ** 2
    from scipy.integrate import quad

    expected = quad(
        lambda x: max(np.sin(x) - 0.125, 0) ** 2,
        0,
        np.pi / 2,
        points=np.arcsin(trial["lower_cap_knots"]),
    )[0]
    assert w @ value == pytest.approx(expected, rel=2e-13)


def test_local_insertion_contains_the_failed_compact_test(refinement):
    """The strongest omitted test becomes a retained direction."""
    intervals, degree = 16, 5
    count = 4 * (intervals + degree - 4) + 10 - 1
    trial = dict(
        lower_interface_intervals=intervals,
        lower_interface_order=degree,
        lower_interface_longitude_degree=0,
        lower_interface_coordinates=np.eye(count),
        projection=np.empty((0, count)),
        upper_interface_start=count,
    )
    knots = np.arange(1, 8, 2) / 32
    fine = refinement.refine_regional_trial(trial, knots, region="cap")
    native_t = np.r_[np.zeros(6), np.arange(1, 16) / 16, np.ones(6)]
    native = BSpline(native_t, np.eye(21)[:, 4:], degree)
    for knot in knots:
        native = native.insert_knot(knot)
    space = BSpline(
        native.t, np.column_stack((native.c, fine["lower_cap_spline_coefficients"])), degree
    )
    for knot in np.arange(9, 32, 2) / 32:
        space = space.insert_knot(knot)
    target = np.zeros(len(space.c))
    target[5] = 1  # Fine compact-test index one, after four exclusions.
    coefficients = np.linalg.lstsq(space.c, target, rcond=None)[0]
    np.testing.assert_allclose(space.c @ coefficients, target, atol=2e-15)


def test_nested_preconditioner_matches_dense_hall_solve(refinement, tmp_path):
    """Reuse both nonsymmetric cross blocks without a dense rebuild."""
    from balanced_steady_solve import (
        prepare_border,
        read_preconditioner,
        write_bordered_preconditioner,
    )
    from lower_work_fields import digest

    rng = np.random.default_rng(513)
    A = rng.normal(size=(9, 9)) + 7 * np.eye(9)
    kept, added = np.array([0, 2, 4, 6, 8]), np.array([1, 3, 5, 7])
    base = A[np.ix_(kept, kept)]
    scale0 = np.sqrt(np.diag(base))
    lu = lu_factor(base / scale0[:, None] / scale0)
    parent = tmp_path / "parent.json"
    np.save(parent.with_suffix(".npy"), lu[0])
    np.savez(parent.with_suffix(".npz"), scale=scale0, pivot=lu[1], drive_norm=3.0)
    parent.write_text(
        json.dumps(
            dict(
                factor_sha256=digest(parent.with_suffix(".npy")),
                scale_sha256=digest(parent.with_suffix(".npz")),
            )
        )
    )
    scale, response, reverse, schur = prepare_border(
        kept, added, lambda b: lu_solve(lu, b), scale0, A[:, added], A.T[:, added]
    )
    border = tmp_path / "border.npz"
    np.savez(border, scale=scale, response=response, reverse=reverse, schur=schur)
    border.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(border))))
    coordinates = tmp_path / "coordinates.npz"
    np.savez(coordinates, retained=kept, added_lower_potential=added)
    saved = tmp_path / "nested.json"
    write_bordered_preconditioner(saved, "state", parent, border, coordinates)
    solve, actual_scale, norm, provenance = read_preconditioner(saved)
    np.testing.assert_array_equal(actual_scale, scale)
    assert norm == 3.0 and str(parent) in provenance
    for rhs in (rng.normal(size=9), rng.normal(size=(9, 4))):
        np.testing.assert_allclose(
            solve(rhs), np.linalg.solve(A / scale[:, None] / scale, rhs), atol=3e-15
        )
    np.savez(border, scale=scale * 2)
    with pytest.raises(ValueError, match="Changed bordered preconditioner"):
        read_preconditioner(saved)


@pytest.mark.parametrize("changed", [None, "indices", "samples", "kernel", "missing_kernel"])
def test_upper_factor_reuse_changes_only_indices(refinement, tmp_path, changed):
    """Lower enrichment must neither rebuild nor modify upper fields."""
    from balanced_boundary_work import UPPER_SOURCES, reuse_upper_factor
    from lower_work_fields import digest

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    geometry, arrays = tmp_path / "geometry.npz", tmp_path / "coordinates.npz"
    np.savez(geometry, marker=1)
    retained = np.array([0, 1, 4, 5])
    np.savez(arrays, added_current=[], added_upper_potential=[])
    np.savez(old / "upper-indices.npz", indices=[2, 3])
    factor = np.arange(12.0).reshape(4, 3)
    np.save(old / "upper-000.npy", factor)
    rule = [2, 1, 2]
    provenance = {str(p): digest(p) for p in (geometry, *UPPER_SOURCES)}
    if changed == "kernel":
        provenance[str(UPPER_SOURCES[0])] = "an older numerical kernel"
    elif changed == "missing_kernel":
        del provenance[str(UPPER_SOURCES[0])]
    (old / "inputs.json").write_text(json.dumps(dict(upper_rule=rule, provenance=provenance)))
    parent = tmp_path / "state.json"
    parent.write_text(
        json.dumps(
            dict(
                upper_factor_directory=str(old),
                provenance={
                    str(p): digest(p)
                    for p in (
                        old / "inputs.json",
                        old / "upper-000.npy",
                        old / "upper-indices.npz",
                    )
                },
            )
        )
    )
    preparation = tmp_path / "preparation.json"
    preparation.write_text("{}")
    args = SimpleNamespace(
        parent_factor=old,
        upper_rule=rule,
        lower_rule=[2, 1, 4, 2],
        batch_size=2,
        output=new,
        preparation=preparation,
    )
    if changed in ("kernel", "missing_kernel"):
        with pytest.raises(ValueError, match="unverified or changed numerical kernels"):
            reuse_upper_factor(
                args, dict(steady=str(parent.with_suffix(".npz"))), arrays, retained, geometry
            )
        return
    if changed is not None:
        if changed == "indices":
            np.savez(old / "upper-indices.npz", indices=[1, 3])
        else:
            np.save(old / "upper-000.npy", factor + 1)
        with pytest.raises(ValueError, match="Changed parent upper"):
            reuse_upper_factor(
                args, dict(steady=str(parent.with_suffix(".npz"))), arrays, retained, geometry
            )
        return
    reuse_upper_factor(
        args, dict(steady=str(parent.with_suffix(".npz"))), arrays, retained, geometry
    )
    np.testing.assert_array_equal(np.load(new / "upper-000.npy"), factor)
    with np.load(new / "upper-indices.npz") as z:
        np.testing.assert_array_equal(z["indices"], [4, 5])
    assert (new / "upper-000.npy").stat().st_ino == (old / "upper-000.npy").stat().st_ino
