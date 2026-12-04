"""Compact FAC trials, conserved flux and coupled work controls."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import roots_legendre

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def audit(monkeypatch):
    """Import the comparison without running its benchmark."""
    b = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(b))
    return runpy.run_path(str(b / "closed_local_sources.py")), runpy.run_path(
        str(b / "closed_local_comparison.py")
    )


def test_local_shapes_are_distinct_equal_size_enrichments(audit):
    """Recover the compact originals by an invertible basis change."""
    src, _ = audit
    p, L = src["hinge_coordinates"]()
    t = np.linspace(0, 1, 301)
    P = src["legvander"](2 * t - 1, 7)
    B = src["hinges"](t)
    R = src["radial_shapes"](t, (p, L))
    np.testing.assert_array_equal(B[t <= 0.5], 0)
    np.testing.assert_array_equal(B[t <= 0.75, 1], 0)
    np.testing.assert_allclose(R[:, 2:] @ np.linalg.inv(L) + P[:, :6] @ p, B, atol=1e-14)
    np.testing.assert_array_equal(R[:, :2], P[:, 6:])
    assert np.linalg.matrix_rank(np.c_[P[:, :6], R]) == 10
    z, w = roots_legendre(13)
    edges = np.array([0.0, 0.5, 0.75, 1.0])
    widths = np.diff(edges) / 2
    t = ((edges[:-1] + widths)[:, None] + widths[:, None] * z).ravel()
    weights = (widths[:, None] * w).ravel()
    L = src["radial_shapes"](t, (p, L))[:, 2:]
    np.testing.assert_allclose(L.T @ (weights[:, None] * L), np.eye(2), atol=2e-13)
    np.testing.assert_allclose(
        src["legvander"](2 * t - 1, 5).T @ (weights[:, None] * L), 0, atol=3e-13
    )


def test_replaced_hall_system_is_full_reassembly(audit):
    """Retain both nonsymmetric directions and the new drive."""
    _, comparison = audit
    rng = np.random.default_rng(762)
    old = rng.normal(size=(30, 10))
    new = rng.normal(size=(30, 3))
    c = np.array([8, 1, 5])
    hall = rng.normal(size=(30, 30))
    R = 3 * np.eye(30) + hall - hall.T
    E = rng.normal(size=30)
    x, r = comparison["replace_loads"](
        old.T @ R @ old, old.T @ E, c, old.T @ R @ new, new.T @ R @ old, new.T @ R @ new, new.T @ E
    )
    trial = old.copy()
    trial[:, c] = new
    np.testing.assert_allclose(x, np.linalg.solve(trial.T @ R @ trial, -trial.T @ E), atol=2e-14)
    assert r < 2e-14


def test_normal_flux_poisson_recovers_dipole_on_whole_sphere(audit):
    """Analytic -Delta(z)=2z and zero net current, with a pole gauge."""
    src, _ = audit
    k, m, nv = 12, 2, 16
    V = src["fourier"](2 * np.pi * np.arange(nv) / nv, m)[0]
    basis = src["splines"](k)
    edges = np.unique(basis.t)
    z, w = roots_legendre(8)

    def samples():
        for patch, chart in enumerate(src["CHARTS"]):
            for lo, hi in zip(edges[:-1], edges[1:], strict=True):
                for q, dq in zip((lo + hi + (hi - lo) * z) / 2, (hi - lo) * w / 2, strict=True):
                    t = (patch + (1 - q if patch < 2 else q)) / 4
                    lat = np.pi * (t - 0.5)
                    # Dual meridional/zonal vectors in a local frame.
                    dual = np.broadcast_to(
                        [[(-1 if patch < 2 else 1) * 4 / np.pi, 0, 0], [0, 1 / np.cos(lat), 0]],
                        (nv, 2, 3),
                    )
                    weight = np.full(nv, np.cos(lat) * np.pi / 4 * dq * 2 * np.pi / nv)
                    yield chart, q, dual, None, weight, 2 * np.sin(lat) * weight[:, None]

    C = src["surface_poisson"](samples(), k, m, nv, source="current_flux")
    n = len(basis.c) - 1
    for patch in range(4):
        q = np.array([0.13, 0.46, 0.72])
        block = C[patch * n : (patch + 1) * n + 1]
        field = np.einsum("qi,imf,vm->qv", basis(q), block[::-1] if patch < 2 else block, V)
        height = np.sin(np.pi * ((patch + (1 - q if patch < 2 else q)) / 4 - 0.5))
        np.testing.assert_allclose(
            field, np.broadcast_to((1 + height)[:, None], field.shape), atol=2e-7
        )


@pytest.mark.parametrize("degrees", [None, [8, 11, 15]])
def test_closed_current_matches_independent_dipole_cap_flux(audit, geometry, degrees):
    """Both hemispheres close the same analytic dipole tube current."""
    from steady_mapping_spectrum import endpoint_tables

    src, _ = audit
    a, R = src["INNER"], src["OUTER"]
    rule = (80, 3, 16, 8)
    samples = src["flux_samples"](geometry, rule[0], rule[2], rule[3], 0, degrees=degrees)
    C = src["surface_poisson"](samples, *rule[:3], source="current_flux")
    z, w = roots_legendre(24)
    for t in (0.4, 0.84, 0.975):
        u = a + (R - a) * t
        knots = a + (R - a) * src["KNOTS"]
        edges = np.r_[u, knots[knots > u], R]
        mid = (edges[1:] + edges[:-1]) / 2
        half = np.diff(edges) / 2
        radii = (mid[:, None] + half[:, None] * z).ravel()
        # jr*dS = alpha*du*dv/u^2 on a unit-strength dipole.
        t = (radii - a) / (R - a)
        shapes = (
            src["radial_shapes"](t, src["hinge_coordinates"]())
            if degrees is None
            else src["legvander"](2 * t - 1, max(degrees))[:, degrees]
        )
        flux = (half[:, None] * w).ravel() @ (shapes / radii[:, None] ** 2)
        for table, _, _ in endpoint_tables(geometry, u, np.array([0.71]), cap_leg=1):
            n = table["points"][0] / a
            sin_theta = np.linalg.norm(n[:2])
            e_theta = (n * n[2] - [0, 0, 1]) / sin_theta
            expected = -e_theta[:, None] * flux / (a * sin_theta)
            green = src["direct_closed_gradients"](geometry, table, 40, 0, degrees=degrees)[0]
            recovered = src["sheet_gradients"](C, rule, table)[0]
            np.testing.assert_allclose(green, expected, atol=4e-8)
            np.testing.assert_allclose(recovered, expected, atol=2e-5)


def test_nested_closed_comparison_preserves_hall_and_resumes(monkeypatch, tmp_path):
    """Checkpointed work agrees with direct physical assembly."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    script = runpy.run_path(str(directory / "closed_degree_comparison.py"))
    scope = script["main"].__globals__
    rng = np.random.default_rng(1812)
    G, extra = rng.normal(size=(12, 6)), rng.normal(size=(12, 3))
    hall = rng.normal(size=(12, 12))
    R, drive = 5 * np.eye(12) + hall - hall.T, rng.normal(size=12)
    D, f = G.T @ R @ G, G.T @ drive
    steady = scope["coupled_steady_state"](D, f)[0]
    h = dict(
        steady=steady,
        current_amplitudes=rng.normal(size=(5, 3)),
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.ones((1, 1)),
        current_longitude_degree=1,
    )
    reference = tmp_path / "reference.npz"
    np.savez(reference, D=D, f=f, **h)
    geometry = tmp_path / "geometry.npz"
    np.savez(geometry, sample=[1])
    parent = dict(
        sha256=scope["digest"](reference),
        geometry=str(geometry),
        provenance={str(geometry): scope["digest"](geometry)},
        work_rule=dict(longitudes=2),
    )
    parts = reference.with_suffix(".parts")
    parts.mkdir()
    (parts / "inputs.json").write_text(json.dumps(dict(options=dict(current_source="unused"))))
    gradients = np.column_stack((G[:, 3:5], extra)).reshape(4, 3, 5)
    sources = []
    for name in ("coarse", "fine"):
        path = tmp_path / f"{name}.npz"
        np.savez(path, coeff=gradients)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=scope["digest"](path),
                    geometry_sha256=scope["digest"](geometry),
                    current_m=1,
                    degrees=list(range(6, 16)),
                    rule=[4, 2, 8, 3],
                )
            )
        )
        sources.append(str(path))

    def read_steady(path):
        return dict(h), None, parent

    def samples(*args):
        current = G[:, 3:].reshape(4, 3, 3)
        return dict(weights=np.full(4, 0.5)), current[..., :2], current[..., 2:]

    def cross_work(h, geometry, table, current, added, field):
        np.testing.assert_array_equal(current, G[:, 3:].reshape(4, 3, 3))
        A = added.reshape(12, 3)
        return tuple(0.5 * value for value in (G.T @ R @ A, A.T @ R @ G, A.T @ R @ A, A.T @ drive))

    def indices(h, degree):
        return np.setdiff1d(np.arange(9), {7: [5, 6, 7], 11: [7], 15: []}[degree])

    monkeypatch.setitem(scope, "read_steady", read_steady)
    monkeypatch.setitem(scope, "added_closed_modes", lambda h, d: (np.ones((5, 3)), 2, 7))
    monkeypatch.setitem(scope, "replacement_indices", lambda h, first: np.arange(first, first + 2))
    monkeypatch.setitem(
        scope, "lower_source_layout", lambda *a: (None, None, np.arange(2), np.array([2]), [])
    )
    monkeypatch.setitem(scope, "lower_current_samples", samples)
    monkeypatch.setitem(scope, "lower_cross_work", cross_work)
    monkeypatch.setitem(scope, "closed_degree_indices", indices)
    monkeypatch.setitem(scope, "sheet_gradients", lambda c, r, t: c)
    monkeypatch.setitem(scope, "igrf_snapshot", lambda: None)
    output = tmp_path / "result.npz"
    args = [
        "comparison",
        "--steady",
        str(reference),
        "--sources",
        *sources,
        "--output",
        str(output),
        "--workers",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--stop-after", "1"])
    script["main"]()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", args)
    script["main"]()
    full = np.column_stack((G[:, :5], extra, G[:, 5:]))
    with np.load(output) as saved:
        np.testing.assert_allclose(saved["D"], full.T @ R @ full, atol=4e-14)
        np.testing.assert_allclose(saved["f"], full.T @ drive, atol=4e-15)
    with np.load(output.with_suffix(".states.npz")) as saved:
        assert saved["cases"].tolist() == ["P15-coarse", "P7-fine", "P11-fine", "P15-fine"]
        for i, degree in enumerate((15, 7, 11, 15)):
            selected = indices(None, degree)
            B = full[:, selected]
            np.testing.assert_allclose(
                saved["states"][selected, i],
                np.linalg.solve(B.T @ R @ B, -B.T @ drive),
                atol=2e-14,
            )
        np.testing.assert_array_equal(saved["states"][np.r_[:5, 8], 1], steady)
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["control_source_relative_rms"] == [0, 0]
    assert not report["full_model_accepted"]


def test_individual_work_checks_match_explicit_load_and_pedersen_power(monkeypatch, geometry):
    """Keep Hall work in each equation, but not in the total power."""
    from experiments.igrf.boundary_geometry import lower_potential_traces
    from kompe.constants import MU0
    from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M

    from tests.test_igrf_current_projection import dipole

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    audit = runpy.run_path(str(directory / "closed_work_check.py"))
    table = audit["chart_quadrature"](geometry, "inner", order=4, longitudes=8)
    trial = dict(
        lower_potential_degree=2,
        lower_interface_coordinates=np.empty((0, 0)),
        projection=np.empty((8, 0)),
    )
    n = table["points"] / audit["INNER"]
    rng = np.random.default_rng(1492)
    K = np.cross(n, rng.normal(size=n.shape))
    tests = np.cross(n[..., None], rng.normal(size=(*n.shape, 5)), axis=1)
    b = dipole(table["points"])[0]
    b /= np.linalg.norm(b, axis=1)[:, None]
    sigmaP, sigmaH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
    etaP, etaH = sigmaP / (sigmaP**2 + sigmaH**2), sigmaH / (sigmaP**2 + sigmaH**2)
    perpendicular = K - np.sum(b * K, axis=1)[:, None] * b
    E = (etaP[:, None] * perpendicular + etaH[:, None] * np.cross(K, b)) / (
        MU0 * REFERENCE_RADIUS_M
    )
    _, G = lower_potential_traces(trial, geometry, table, trial["projection"])
    all_tests = np.concatenate((np.cross(n[..., None], G, axis=1), tests), axis=-1)
    moments, power = audit["lower_work"](trial, geometry, table, dipole, K, tests)
    np.testing.assert_allclose(
        moments, np.einsum("pci,pc,p->i", all_tests, E, table["weights"]), atol=3e-15
    )
    expected_power = np.sum(table["weights"] * etaP * np.sum(perpendicular**2, axis=1)) / (
        MU0 * REFERENCE_RADIUS_M
    )
    np.testing.assert_allclose(power, expected_power, rtol=3e-15)


def test_upper_work_differences_isolate_quadrature_not_old_assembly(monkeypatch):
    """Changing rules supplies work errors, not fitted voltages."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    from closed_work_response import upper_rule_differences

    h = dict(
        steady=np.arange(8.0),
        trial_upper_interface_start=3,
        trial_upper_potential_coordinates=np.eye(2),
    )
    checks = [
        dict(order=q, longitudes=128, source_order=32, moments=m)
        for q, m in zip((32, 48, 64), ([1.0, -2.0], [1.25, -2.5], [1.3, -2.48]), strict=True)
    ]
    report = dict(complete=True, reference_sha256="fixed-state", work=checks)
    residuals, cases = upper_rule_differences(report, h, "fixed-state")
    expected = np.zeros((2, 8))
    expected[:, 3:5] = [[0.25, -0.5], [0.05, 0.02]]
    np.testing.assert_allclose(residuals, expected, atol=1e-15)
    assert cases[1]["from_rule"] == [48, 128, 32]
    assert cases[1]["to_rule"] == [64, 128, 32]
    # Uncertified and unrelated observations must never enter a solve.
    with pytest.raises(ValueError, match="identical physical state"):
        upper_rule_differences(report, h, "other-state")
    with pytest.raises(ValueError, match="completed upper work"):
        upper_rule_differences(dict(report, complete=False), h, "fixed-state")
    with pytest.raises(ValueError, match="at least two"):
        upper_rule_differences(dict(report, work=checks[:1]), h, "fixed-state")
    checks[-1]["moments"] = [0.0]
    with pytest.raises(ValueError, match="every upper-potential"):
        upper_rule_differences(report, h, "fixed-state")


@pytest.mark.parametrize(
    "split,potential,complete",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (False, False, True),
    ],
)
@pytest.mark.parametrize("fresh", [False, True])
def test_work_error_response_retains_all_unknowns_and_ribbon_sign(
    monkeypatch, tmp_path, split, fresh, potential, complete
):
    """Propagate a measured row error, not a fitted field residual."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    audit = runpy.run_path(str(directory / "closed_work_response.py"))
    scope = audit["main"].__globals__
    rng = np.random.default_rng(114)
    A = rng.normal(size=(8, 8))
    D = A.T @ A + 3 * np.eye(8) + A - A.T
    state = rng.normal(size=8)
    steady, spatial, work = (
        tmp_path / name for name in ("steady.npz", "spatial.json", "work.json")
    )
    np.savez(steady, D=D, f=-D @ state)
    steady.with_suffix(".json").write_text("{}")
    np.savez(spatial.with_suffix(".npz"), states=state[:, None])
    geometry_path = tmp_path / "geometry.npz"
    np.savez(geometry_path, placeholder=[])
    parent = dict(sha256=scope["digest"](steady), geometry=str(geometry_path))
    np.savez(
        work.with_suffix(".npz"),
        state=state,
        work=[0, 0, 0.25, 0, 0, -0.125, 0, 0],
        tested=[2, 5],
        moments=[0.375, -0.125],
        assembled=[0.125, 0.0],
        current_indices=np.arange(2, 8),
        logarithmic=[False, False, False, True, False, False],
        **(dict(lower_potential_work=[0.5, -0.2]) if potential else {}),
    )
    work.write_text(
        json.dumps(
            dict(
                options=dict(steady=str(steady)),
                steady_sha256=parent["sha256"],
                arrays_sha256=scope["digest"](work.with_suffix(".npz")),
                sha256=scope["digest"](work.with_suffix(".npz")),
                complete_work_action=complete,
            )
        )
    )
    residual = np.zeros((8, 2 + int(potential) if split else 1))
    residual[2, 0], residual[5, int(split)] = 0.25, -0.125
    if potential:
        residual[:2, -1] = [0.5, -0.2]
    expected = np.linalg.solve(D, -residual)
    strips = []
    for leg in (0, 1):
        path = tmp_path / f"leg{leg}.npz"
        np.savez(
            path,
            points=np.ones((4, 3)),
            labels=[[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]],
            region=np.zeros(4),
            leg=np.full(4, leg),
            surface_jacobian=np.ones((4, 2, 3)),
            incidence=np.ones((4, 1)),
            tangent=np.tile([1, 0, 0], (4, 1)),
        )
        strips.append(
            dict(
                longitude=0.7,
                leg=leg,
                field_file=str(path),
                field_sha256=scope["digest"](path),
                rows=[dict(case="test", apex_bounds=[1.1, 1.2])],
            )
        )
    spatial.write_text(
        json.dumps(
            dict(
                complete=True,
                reference_sha256=parent["sha256"],
                states_sha256=scope["digest"](spatial.with_suffix(".npz")),
                cases=["test"],
                strips=strips,
                ribbons=[
                    dict(
                        case="test",
                        region="closed",
                        longitude=0.7,
                        side=3,
                        apex_bounds=[1.1, 1.2],
                        ribbon_defect_V=0.4,
                    )
                ],
            )
        )
    )
    monkeypatch.setitem(
        scope,
        "read_steady",
        lambda p: (
            dict(
                steady=state,
                cap_longitude_degree=1,
                trial_lower_interface_intervals=4,
                trial_lower_closed_knots=[0.9],
            ),
            None,
            parent,
        ),
    )
    monkeypatch.setitem(scope, "igrf_snapshot", lambda: None)

    def fields(h, geometry, field, table, *, lower, amplitudes, **kwargs):
        assert lower
        # One physical field map, different known leg amplitudes.
        E = np.zeros((len(table["points"]), 3, amplitudes.shape[1]))
        E[:, 0] = (table["leg"][:, None] + 1) * amplitudes.sum(axis=0)
        return None, E, None

    monkeypatch.setitem(scope, "boundary_values", fields)

    def grid(geometry, leg, bounds, longitudes, knots, **kwargs):
        assert 0.9 in knots[0]
        with np.load(tmp_path / f"leg{leg}.npz") as saved:
            table = {
                k: saved[k] for k in ("points", "labels", "region", "leg", "surface_jacobian")
            }
            return table, saved["tangent"], saved["incidence"], None

    monkeypatch.setitem(scope, "patch_grid", grid)
    output = tmp_path / "response.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "response",
            "--work-checks",
            str(work),
            *(["--longitude", "0.7"] if fresh else ["--spatial-check", str(spatial)]),
            "--output",
            str(output),
            *(["--split-current-families"] if split else []),
        ],
    )
    audit["main"]()
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_allclose(saved["response"], expected, rtol=2e-14)
        np.testing.assert_array_equal(saved["residuals"], residual)
    result = json.loads(output.read_text())
    unit = scope["MAGNETIC_SCALE_T"] * scope["REFERENCE_RADIUS_M"] ** 2
    np.testing.assert_allclose(
        result["ribbon_change_V"], -2 * unit * expected.sum(axis=0), rtol=2e-14
    )
    families = (
        ["remaining_complete_work"]
        if complete
        else ["regular", "logarithmic"] + (["lower_potential"] if potential else [])
        if split
        else ["all"]
    )
    assert [c["family"] for c in result["response_cases"]] == families
    if fresh:
        np.testing.assert_allclose(
            result["original_ribbon"]["ribbon_defect_V"], -2 * unit * state.sum()
        )
    np.testing.assert_allclose(
        result["linear_prediction_V"],
        result["original_ribbon"]["ribbon_defect_V"] + np.array(result["ribbon_change_V"]),
    )
    assert not result["full_model_accepted"]
