"""Mesh refinement preserves the physical scalar fields."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import BSpline
from scripts.tools.check_igrf_interface_potential import lower_interface_traces

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_interface_potential import sphere

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def refinement(monkeypatch):
    """Import the audit calculations without running its CLI."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    return runpy.run_path(str(path / "potential_refinement.py"))


def test_consistent_source_work_freezes_only_lower_potential(refinement, monkeypatch, tmp_path):
    """Reuse physical E, retaining every source coordinate and drive."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    calculate = runpy.run_path(str(path / "potential_block_check.py"))["fixed_current_forcing"]
    state = np.array([7.0, 8.0, 3.0, 4.0, 5.0])
    parent = dict(steady=state, trial_upper_interface_start=2, cap_longitude_degree=1)
    refined = dict(
        trial_upper_interface_start=2, trial_lower_interface_intervals=8, trial_projection=None
    )
    rule = dict(
        points=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        labels=np.array([[0.3, 0.0, 1.0], [0.3, np.pi, 1.0]]),
        weights=np.array([0.25, 0.75]),
        region=np.array([0, 1]),
        leg=np.array([0, 1]),
    )
    calls = []

    def fields(h, geometry, field, table, **options):
        np.testing.assert_array_equal(h["steady"], [0, 0, 3, 4, 5])
        assert options["source_order"] == 32
        calls.append(table["labels"][0, 1])
        K = np.array([[1, 2, 3], [4, 5, 6]]) @ h["steady"][2:]
        R = np.array([[2, -1], [1, 3]])
        E = np.r_[R @ K + [1, -2], 0][None]
        return None, E, E[..., None]

    monkeypatch.setitem(calculate.__globals__, "chart_quadrature", lambda *args, **kwargs: rule)
    monkeypatch.setitem(
        calculate.__globals__, "lower_surface_jacobian", lambda g, t: np.zeros((1, 2, 3))
    )
    monkeypatch.setitem(calculate.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(calculate.__globals__, "boundary_values", fields)
    monkeypatch.setitem(
        calculate.__globals__,
        "potential_work_moments",
        lambda h, g, t, p, E, **kw: t["weights"] @ E[:, :2],
    )
    for workers in (1, 2):
        result = calculate(
            parent,
            refined,
            {},
            order=24,
            longitudes=2,
            source_order=32,
            checkpoint=tmp_path,
            workers=workers,
        )
        np.testing.assert_array_equal(result, [-9, 210])
    assert sorted(calls) == [0, np.pi]
    np.testing.assert_array_equal(state, [7, 8, 3, 4, 5])

    # Reject a nonfinite field both before writing and when resuming.
    # Never save NaNs as completed work or accumulate a corrupt cache.
    bad = tmp_path / "lower-000.npz"
    with np.load(bad) as saved:
        corrupt = {k: saved[k] for k in saved.files}
    corrupt["components"][0, 0, 0] = np.nan
    np.savez_compressed(bad, **corrupt)
    options = dict(order=24, longitudes=2, source_order=32, workers=1)
    with pytest.raises(FloatingPointError, match="Nonfinite lower-current fields at longitude 0"):
        calculate(parent, refined, {}, checkpoint=tmp_path, **options)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    monkeypatch.setitem(
        calculate.__globals__,
        "boundary_values",
        lambda *args, **kwargs: (None, np.full((1, 3), np.nan), np.zeros((1, 3, 1))),
    )
    with pytest.raises(FloatingPointError, match="Nonfinite lower-current fields at longitude 0"):
        calculate(parent, refined, {}, checkpoint=fresh, **options)
    assert not list(fresh.iterdir())


@pytest.mark.parametrize("leg", [0, 1])
def test_fixed_current_probe_update_is_exact_for_spherical_harmonics(refinement, monkeypatch, leg):
    """Changing chi gives the known l=1 surface-Laplacian change."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    check = runpy.run_path(str(path / "potential_block_check.py"))["changed_potential_probes"]
    radius = 2.3

    def geometry(_, labels):
        angle, longitude = labels[:, :2].T
        theta = np.stack((angle, np.pi - angle), axis=1)
        phi = longitude[:, None]
        n = np.stack(
            (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1
        )
        da = radius * np.stack(
            (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)), axis=-1
        )
        da[:, 1] *= -1
        dv = radius * np.stack(
            (-np.sin(theta) * np.sin(phi), np.sin(theta) * np.cos(phi), np.zeros_like(theta)),
            axis=-1,
        )
        return radius * n, np.stack((da, dv, np.zeros_like(da)), axis=1)

    def modes(trial, _, table, projection, *, lower, amplitudes):
        n = table["points"] / radius
        axes = np.eye(3)[[2, 0]][: int(trial["upper_interface_start"])]
        gradients = (axes[None] - n[:, None] * (n @ axes.T)[..., None]) / radius
        return np.cross(n[:, None], gradients).transpose(0, 2, 1) @ amplitudes

    monkeypatch.setitem(check.__globals__, "tube_jacobian", geometry)
    monkeypatch.setitem(check.__globals__, "potential_boundary_modes", modes)
    monkeypatch.setitem(check.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        check.__globals__,
        "boundary_electric",
        lambda field, points, K, **_: (K, K, np.zeros_like(points)),
    )
    parent = dict(trial_upper_interface_start=1, trial_projection=None, steady=np.array([0.7]))
    refined = dict(trial_upper_interface_start=2, trial_projection=None)
    labels = np.array([[0.6, 0.4, 1.0]])
    points, _ = geometry(None, labels)
    table = dict(points=points[:, leg])
    n = table["points"][0] / radius
    old_E = modes(
        dict(upper_interface_start=1),
        None,
        table,
        None,
        lower=True,
        amplitudes=parent["steady"][:, None],
    )[0, :, 0]
    row = dict(
        kind="boundary",
        lower=True,
        region="closed",
        leg=leg,
        angle=0.6,
        longitude=0.4,
        step=1e-3,
        electric=old_E.tolist(),
        curl=-2 * 0.7 * n[2] / radius**2,
        relative_curl=1.0,
    )
    result = check(parent, refined, {"closed": None}, np.array([1.7, -0.3]), [row])[0]
    np.testing.assert_allclose(
        result["curl"], -2 * (1.7 * n[2] - 0.3 * n[0]) / radius**2, atol=2e-12
    )


@pytest.mark.parametrize("cap", [False, True])
@pytest.mark.parametrize("fine", [8, 12, 16])
def test_spline_refinement_is_exact_and_complete(refinement, cap, fine):
    """Retain the old splines and span the complete fine space."""
    insert, inverse, complement = refinement["spline_refinement"](5, 4, fine, cap=cap)
    x = np.linspace(0, 1, 151)
    bases = []
    for n in (4, fine):
        knots = np.r_[np.zeros(5), np.linspace(0, 1, n + 1), np.ones(5)]
        select = slice(4, None) if cap else slice(2, -2)
        bases.append(BSpline(knots, np.eye(n + 5), 5)(x)[:, select])
    np.testing.assert_allclose(bases[1] @ insert, bases[0], atol=3e-16)
    np.testing.assert_allclose(inverse @ insert, np.eye(insert.shape[1]), atol=1e-15)
    np.testing.assert_allclose(inverse @ complement, 0, atol=2e-15)
    assert np.linalg.matrix_rank(np.column_stack((insert, complement))) == len(insert)


@pytest.mark.parametrize("embedded", [False, True])
def test_direct_mesh_work_retains_paired_currents_and_both_hall_terms(
    refinement, tmp_path, monkeypatch, embedded
):
    """Cached source fields retain their physical current ordering."""
    calculate = refinement["boundary_blocks"]
    parts, logs = tmp_path / "sources", tmp_path / "logs"
    parts.mkdir()
    logs.mkdir()
    (parts / "inputs.json").write_text(json.dumps(dict(options=dict(longitudes=1))))
    rng = np.random.default_rng(54)
    normal = rng.normal(size=(4, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    modes = rng.normal(size=(4, 3, 6))
    modes -= normal[..., None] * np.einsum("pc,pci->pi", normal, modes)[:, None]
    weights = np.array([0.1, 0.3, 0.2, 0.4])
    points = refinement["INNER"] * normal
    np.savez(
        parts / "lower-000.npz",
        points=points,
        labels=np.ones((4, 3)),
        region=np.zeros(4, dtype=int),
        leg=np.zeros(4, dtype=int),
        weights=weights,
        current_gradients=modes[:, :, 2:4],
        lifting_gradients=np.zeros((4, 3, 1)),
        **({"log_current": modes[:, :, 4:5]} if embedded else {}),
    )
    np.savez(logs / "lower-000.npz", load=modes[:, :, 4:5])

    def potential(trial, *args, amplitudes=None, **kwargs):
        return modes[:, :, :2] if amplitudes is None else modes[:, :, 5:]

    monkeypatch.setitem(calculate.__globals__, "potential_boundary_modes", potential)
    monkeypatch.setitem(calculate.__globals__, "igrf_snapshot", lambda: dipole)
    monkeypatch.setitem(
        calculate.__globals__, "lower_surface_jacobian", lambda g, t: np.zeros((4, 2, 3))
    )
    h = dict(current_amplitudes=np.zeros((3, 2)), coordinates=np.zeros((3, 1)), steady=np.zeros(6))
    trial = dict(
        upper_interface_start=2, upper_potential_coordinates=np.zeros((1, 1)), projection=None
    )
    refined = dict(trial, upper_interface_start=3)
    forward, reverse, block, force = calculate(
        h, {}, trial, refined, None, source_parts=parts, log_parts=None if embedded else logs
    )
    _, E, _ = refinement["boundary_electric"](dipole, points, modes, sheet_current=modes)
    D = np.einsum("pci,pcj,p->ij", modes, E, weights)
    active = [0, 1, 3, 4, 5]
    np.testing.assert_allclose(forward[active], D[:5, 5:])
    np.testing.assert_allclose(reverse[:, active], D[5:, :5])
    np.testing.assert_allclose(block, D[5:, 5:])
    np.testing.assert_array_equal(forward[2], 0)
    np.testing.assert_array_equal(reverse[:, 2], 0)
    np.testing.assert_array_equal(force, 0)
    assert np.linalg.norm(forward - reverse.T) > 1e-3
    if embedded:
        with pytest.raises(ValueError, match="already in the source samples"):
            calculate(h, {}, trial, refined, None, source_parts=parts, log_parts=logs)


@pytest.mark.parametrize("hermite", [False, True])
def test_mesh_refinement_preserves_scalars_gradients_and_shared_traces(refinement, hermite):
    """Check all charts and the existing SH coordinate subtraction."""
    rng = np.random.default_rng(81722)
    labels = np.column_stack((rng.uniform(0.001, 1.56, 160), rng.uniform(0, 2 * np.pi, 160)))
    region = np.tile([0, 0, 1, 1], 40)
    leg = np.tile([0, 1], 80)
    _, jac = sphere(labels, leg)
    options = dict(
        radial_degree=5,
        longitude_degree=3,
        logarithmic=True,
        shared_footprints=True,
        radial_intervals=4,
        hermite_traces=hermite,
    )
    old_value, old_gradient = lower_interface_traces(labels, region, leg, jac, **options)
    count = old_value.shape[1]
    # Nontrivial coordinate conventions ensure that retaining the raw
    # splines alone is not mistaken for retaining the physical trial.
    coordinates = np.eye(count) + rng.normal(size=(count, count)) / count
    projection = rng.normal(size=(5, count))
    trial = dict(
        lower_interface_order=5,
        lower_interface_intervals=4,
        lower_interface_longitude_degree=3,
        lower_interface_coordinates=coordinates,
        projection=projection,
        upper_interface_start=count + 5,
    )
    fine = refinement["refine_trial"](trial, 8)
    value, gradient = lower_interface_traces(
        labels, region, leg, jac, **dict(options, radial_intervals=8)
    )
    kept = fine["lower_interface_coordinates"][:, :count]
    added = fine["lower_interface_coordinates"][:, count:]
    np.testing.assert_allclose(value @ kept, old_value @ coordinates, atol=3e-15)
    np.testing.assert_allclose(gradient @ kept, old_gradient @ coordinates, atol=2e-13)
    np.testing.assert_allclose(fine["projection"] @ kept, projection @ coordinates, atol=5e-15)
    np.testing.assert_allclose(fine["projection"] @ added, 0, atol=5e-15)
    assert fine["upper_interface_start"] == trial["upper_interface_start"] + added.shape[1]


@pytest.mark.parametrize("fine", [2, 4, 6])
def test_mesh_refinement_rejects_a_non_nested_mesh(refinement, fine):
    """A control must add resolution without moving existing knots."""
    with pytest.raises(ValueError, match="larger multiple"):
        refinement["spline_refinement"](5, 4, fine, cap=True)


def test_overlap_subtraction_changes_coordinates_not_the_trial(refinement):
    """Subtract all retained SH/regional fields without losing modes."""
    rng = np.random.default_rng(712)
    labels = np.column_stack((rng.uniform(0.01, 1.55, 80), rng.uniform(0, 6, 80)))
    region, leg = np.tile([0, 0, 1, 1], 20), np.tile([0, 1], 40)
    points, jac = sphere(labels, leg)
    options = dict(
        radial_degree=5,
        radial_intervals=4,
        longitude_degree=2,
        logarithmic=True,
        shared_footprints=True,
    )
    raw = lower_interface_traces(labels, region, leg, jac, **options)[0]
    count, native = raw.shape[1], 15
    trial = dict(
        lower_potential_degree=3,
        lower_interface_order=5,
        lower_interface_intervals=4,
        lower_interface_longitude_degree=2,
        lower_interface_logarithmic=True,
        lower_interface_shared_footprints=True,
        lower_interface_coordinates=np.eye(count),
        projection=rng.normal(size=(native, count)),
        upper_interface_start=count + native,
    )
    refined = refinement["refine_trial"](trial, 8)
    extra = int(refined["upper_interface_start"]) - int(trial["upper_interface_start"])
    overlap = rng.normal(size=(count + native, extra))
    changed = refinement["subtract_retained_potentials"](trial, refined, overlap)
    table = dict(points=points, labels=labels, region=region, leg=leg, surface_jacobian=jac)
    evaluate = refinement["potential_boundary_modes"]
    old = evaluate(trial, {}, table, trial["projection"], lower=True)
    new = evaluate(refined, {}, table, refined["projection"], lower=True)
    actual = evaluate(changed, {}, table, changed["projection"], lower=True)
    np.testing.assert_allclose(actual[..., : count + native], old, atol=4e-13)
    np.testing.assert_allclose(
        actual[..., count + native :], new[..., count + native :] - old @ overlap, atol=2e-12
    )
