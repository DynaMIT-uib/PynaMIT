"""Lower Fourier extension preserves fields and coupled work."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def refinement():
    """Load the numerical control without starting its command line."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    sys.path.insert(0, str(directory))
    return runpy.run_path(str(directory / "lower_longitude_refinement.py"))


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("hermite", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_lower_fourier_extension_embeds_scalars_gradients_and_gauge(
    refinement, logarithmic, hermite, shared
):
    """Keep old scalars and gradients exactly, without a sampled fit."""
    from scripts.tools.check_igrf_interface_potential import lower_interface_traces
    from steady_check import INNER

    from tests.test_igrf_interface_potential import sphere

    rng = np.random.default_rng(233)
    labels = np.column_stack((rng.uniform(0.02, 1.54, 80), rng.uniform(0, 6, 80)))
    regions, legs = np.tile([0, 0, 1, 1], 20), np.tile([0, 1], 40)
    points, jacobian = sphere(labels, legs)
    options = dict(
        radial_degree=5,
        radial_intervals=4,
        longitude_degree=2,
        logarithmic=logarithmic,
        shared_footprints=shared,
        hermite_traces=hermite,
    )
    scalar, gradient = lower_interface_traces(labels, regions, legs, jacobian, **options)
    count, native = scalar.shape[1], 3
    coordinates = np.eye(count) + rng.normal(size=(count, count)) / count
    projection = rng.normal(size=(native, count))
    trial = dict(
        lower_interface_order=5,
        lower_interface_intervals=4,
        lower_interface_longitude_degree=2,
        lower_interface_logarithmic=logarithmic,
        lower_interface_shared_footprints=shared,
        lower_interface_hermite_traces=hermite,
        lower_interface_coordinates=coordinates,
        projection=projection,
        upper_interface_start=native + count,
    )
    fine, rows = refinement["refine_longitude_trial"](trial, 4)
    fs, fg = lower_interface_traces(
        labels, regions, legs, jacobian, **dict(options, longitude_degree=4)
    )
    C = fine["lower_interface_coordinates"]
    np.testing.assert_allclose(fs @ C[:, :count], scalar @ coordinates, atol=3e-15)
    np.testing.assert_allclose(gradient @ coordinates, fg @ C[:, :count], atol=2e-14)
    np.testing.assert_array_equal(C[rows, count:], np.eye(len(rows)))
    old_rows = refinement["lower_fourier_rows"](fine, 2)
    np.testing.assert_array_equal(fine["projection"][:, old_rows], projection)
    np.testing.assert_array_equal(fine["projection"][:, rows], 0)
    np.testing.assert_array_equal(np.sort(np.r_[rows, old_rows]), np.arange(len(C)))
    # The same exact embedding also retains a nested intermediate order.
    middle_rows = refinement["lower_fourier_rows"](fine, 3)
    ms, mg = lower_interface_traces(
        labels, regions, legs, jacobian, **dict(options, longitude_degree=3)
    )
    np.testing.assert_allclose(fs[:, middle_rows], ms, atol=1e-15)
    np.testing.assert_allclose(fg[..., middle_rows], mg, atol=2e-14)
    table = dict(points=points, labels=labels, region=regions, leg=legs, surface_jacobian=jacobian)
    current = refinement["added_lower_load"](fine, {}, table, rows)
    np.testing.assert_allclose(current, np.cross(points[..., None] / INNER, fg[..., rows], axis=1))


def test_fourier_load_retains_inserted_closed_splines(refinement, geometry):
    """Complete the angular space on the actual refined radial basis."""
    from experiments.igrf.boundary_geometry import potential_boundary_modes
    from potential_refinement import refine_regional_trial
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from steady_work import small_trial

    h = small_trial(geometry, 1)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    trial = refine_regional_trial(trial, np.array([0.25, 0.75]))
    fine, rows = refinement["refine_longitude_trial"](trial, 4)
    old = int(trial["upper_interface_start"])
    amplitudes = np.eye(int(fine["upper_interface_start"]))[:, old:]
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
            expected = potential_boundary_modes(
                fine, geometry, table, fine["projection"], lower=True, amplitudes=amplitudes
            )
            actual = refinement["added_lower_load"](fine, geometry, table, rows)
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


def test_lower_refinement_resumes_work_and_preserves_hall(refinement, monkeypatch, tmp_path):
    """Resume work; preserve the old form and solve every amplitude."""
    main = refinement["main"]
    g = main.__globals__
    rng = np.random.default_rng(745)
    nold, added, lower, first = 5, 2, 2, 3
    loads = rng.normal(size=(4, 3, nold + added))
    loads[:, :, lower:first] = 0  # Upper potential adds no lower load.
    R = np.array([[2.0, -0.3, 0], [0.3, 2.0, 0], [0, 0, 1.0]])
    blocks = np.einsum("pci,cd,pdj->pij", loads, R, loads)
    D = blocks.sum(axis=0)
    D[lower, lower] = 1
    f = rng.normal(size=nold + added)
    parent_D, parent_f = D[:nold, :nold], f[:nold]
    scale = np.sqrt(np.diag(parent_D))
    from scipy.linalg import solve

    initial = solve(parent_D / scale[:, None] / scale, -parent_f / scale) / scale
    h = dict(
        steady=initial,
        trial_upper_interface_start=lower,
        trial_lower_interface_coordinates=np.eye(lower),
        trial_upper_potential_coordinates=np.eye(1),
        trial_lower_interface_longitude_degree=2,
        current_degree=0,
        current_longitude_degree=0,
        current_amplitudes=np.eye(nold - first),
        lower_source_representation=np.array("direct-green"),
    )
    source, geometry_path, output = (
        tmp_path / s for s in ("steady.npz", "geometry.npz", "fine.npz")
    )
    np.savez(source, **h, D=parent_D, f=parent_f)
    np.savez(geometry_path, marker=1)
    report = dict(
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        geometry=str(geometry_path),
        provenance={str(geometry_path): hashlib.sha256(geometry_path.read_bytes()).hexdigest()},
        physical_options={},
        work_rule=dict(longitudes=4, source_order=2),
    )
    # A four-point synthetic rule suffices here; its intended Fourier
    # bandwidth is checked separately at the real experiment boundary.
    report["work_rule"]["longitudes"] = 8
    source.with_suffix(".json").write_text(json.dumps(report))
    monkeypatch.setitem(g, "read_steady", lambda p: (dict(h), {}, report))
    monkeypatch.setitem(
        g, "lower_source_layout", lambda *a: ({}, {}, np.array([0]), np.array([1]), [])
    )
    monkeypatch.setitem(
        g,
        "refine_longitude_trial",
        lambda t, d: (
            dict(
                t,
                lower_interface_coordinates=np.eye(4),
                upper_interface_start=4,
                lower_interface_longitude_degree=d,
            ),
            np.array([2, 3]),
        ),
    )
    monkeypatch.setitem(g, "lower_fourier_rows", lambda t, d: np.arange(2 if d == 2 else 4))
    monkeypatch.setitem(g, "lower_surface_jacobian", lambda *a: np.zeros((1, 2, 3)))
    monkeypatch.setitem(g, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(g, "embedding_errors", lambda *a: dict(scalar=0.0, gradient=0.0))
    monkeypatch.setitem(
        g,
        "regional_source_block",
        lambda b, lineage, i, lower: (dict(points=np.array([[i, 0, 0]])), np.zeros((1, 3, 1)), {}),
    )
    calls = []

    def sources(geometry, table, amplitudes, **kwargs):
        calls.append(int(table["points"][0, 0]))
        return None, np.zeros((1, 3, 1))

    monkeypatch.setitem(g, "lower_current_potential", sources)
    monkeypatch.setitem(g, "added_lower_load", lambda *a: None)

    def work(h, geo, table, old, new, field):
        i = int(table["points"][0, 0])
        block = blocks[i % 4] / 2
        return block[:nold, nold:], block[nold:, :nold], block[nold:, nold:], f[nold:] / 8

    monkeypatch.setitem(g, "lower_cross_work", work)
    argv = [
        "lower_longitude_refinement",
        "--steady",
        str(source),
        "--current-source",
        str(source),
        "--degrees",
        "2",
        "3",
        "--workers",
        "2",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--stop-after", "1"])
    main()
    assert calls == [0]
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert sorted(calls) == list(range(8))
    kept = np.r_[np.arange(lower), np.arange(lower, nold) + added]
    new_indices = lower + np.arange(added)
    normalizer = np.sqrt(np.diag(D)[nold:])
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["D"][np.ix_(kept, kept)], parent_D)
        np.testing.assert_allclose(
            saved["D"][np.ix_(kept, new_indices)] * normalizer, D[:nold, nold:]
        )
        np.testing.assert_allclose(
            normalizer[:, None] * saved["D"][np.ix_(new_indices, kept)], D[nold:, :nold]
        )
        # Compare physical coordinates after undoing diagonal scaling.
        physical = np.r_[saved["steady"][kept], saved["steady"][new_indices] / normalizer]
        np.testing.assert_allclose(physical, np.linalg.solve(D, -f), rtol=2e-13, atol=2e-14)
    with np.load(output.with_suffix(".states.npz")) as saved:
        np.testing.assert_allclose(saved["states"][kept, 0], initial)
        np.testing.assert_array_equal(saved["states"][new_indices, 0], 0)
    result = json.loads(output.with_suffix(".json").read_text())
    assert not result["full_model_accepted"] and not result["dynamic_solve"]
    assert result["scaled_symmetric_work_cholesky"]
