"""Manufactured surface closure, including Hall and shared traces."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import roots_legendre

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def closure(monkeypatch):
    """Import the isolated boundary control."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("lower_surface_closure")


def manufactured_samples(closure, geometry, hall, *, order):
    """Prescribe a continuous scalar with analytic chart derivatives.

    Its source electric field is -R K_exact, never a matrix product.
    Shared values join the charts; normal derivatives may differ.
    The final field E=0 must obey surface Faraday and interface traces.
    """
    from closed_hodge_check import CHARTS, dual_vectors, meridian
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    nodes, weights = roots_legendre(order)
    edges = np.linspace(0, 1, 4)
    q = ((edges[:-1, None] + edges[1:, None]) + np.diff(edges)[:, None] * nodes).ravel() / 2
    wq = (np.diff(edges)[:, None] * weights).ravel() / 2
    v = 2 * np.pi * np.arange(16) / 16
    for patch, (region, leg) in enumerate(CHARTS):
        angle = (
            np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
            if region == "closed"
            else 2 * np.arcsin(np.sqrt(q / 2))
        )
        for qi, a, wi in zip(q, angle, wq, strict=True):
            labels = np.column_stack((np.full_like(v, a), v, np.ones_like(v)))
            x, J = tube_jacobian(geometry[region], labels)
            x, J = x[:, leg], J[:, :2, leg]
            table = dict(
                points=x,
                labels=labels,
                surface_jacobian=J,
                region=np.full(16, int(region == "cap")),
                leg=np.full(16, leg),
            )
            Jq = J.copy()
            Jq[:, 0] /= meridian(a, region)[1]
            dual, area = dual_vectors(Jq)
            normal, W = x / INNER, area * wi * 2 * np.pi / 16
            s = patch + (1 - qi if patch < 2 else qi)
            ds = -1 if patch < 2 else 1
            dq = ds * (
                0.2 + (4 - 2 * s) * np.cos(v) + 0.2 * s * (4 - s) * (4 - 2 * s) * np.cos(2 * v)
            )
            dv = -s * (4 - s) * np.sin(v) - 0.2 * s**2 * (4 - s) ** 2 * np.sin(2 * v)
            gradient = dual[:, 0] * dq[:, None] + dual[:, 1] * dv[:, None]
            current = np.cross(normal, gradient)
            rotation = np.cross(normal[:, :, None], np.eye(3)[None], axis=1)
            R = (1 + 0.1 * normal[:, 2, None, None]) * np.eye(3)[None]
            R += hall * (1 + 0.1 * normal[:, 0, None, None]) * rotation
            source_E = -np.einsum("pcd,pd->pc", R, current)
            yield ((region, leg), qi, dual, normal, W, R, source_E), table, current


@pytest.mark.parametrize("hall", [0.0, 0.7, -0.7])
def test_banded_surface_closure_recovers_manufactured_field(closure, geometry, hall):
    """Recover E=0 with either Hall sign on independent field points."""
    samples = (row for row, _, _ in manufactured_samples(closure, geometry, hall, order=8))
    coefficients, diagnostics = closure.surface_closure(samples, 3, 2, 16, degree=4)
    assert diagnostics["scaled_residual_norm"] < 2e-13 * diagnostics["scaled_rhs_norm"]
    for sample, table, expected in manufactured_samples(closure, geometry, hall, order=13):
        current = closure.scalar_current(coefficients, table, 3, 2, degree=4)
        np.testing.assert_allclose(current, expected, rtol=2e-11, atol=2e-11)
        R, source_E = sample[-2:]
        np.testing.assert_allclose(np.einsum("pcd,pd->pc", R, current) + source_E, 0, atol=3e-11)


def test_zero_source_needs_no_relative_residual_fallback(closure, geometry):
    """Return the exact zero field without a spurious normalization."""
    samples = (
        (*row[:-1], np.zeros_like(row[-1]))
        for row, _, _ in manufactured_samples(closure, geometry, 0.7, order=6)
    )
    coefficients, diagnostics = closure.surface_closure(samples, 3, 2, 16, degree=4)
    np.testing.assert_array_equal(coefficients, 0)
    assert diagnostics["scaled_residual_norm"] == diagnostics["scaled_rhs_norm"] == 0


def test_saved_scalar_control_preserves_sources_and_upper_boundary(
    closure, geometry, tmp_path, monkeypatch
):
    """Refine only chi and recover the analytic cancellation E=0.

    The source is an exact rotated scalar gradient, so chi must cancel
    it with either Hall sign. Check fields on fresh points, not by
    multiplying the assembled scalar matrix by its own solution.
    """
    from tests.test_igrf_current_projection import dipole

    monkeypatch.setattr(closure, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(closure, "load_tube_geometry", lambda _: geometry)
    preparation, geometry_path = tmp_path / "preparation.npz", tmp_path / "geometry.npz"
    np.savez(preparation, trial_lower_interface_intervals=3)
    np.savez(geometry_path, traced=True)
    nodes = 4 * (len(closure.splines(3, 4).c) - 1) + 1
    source = np.zeros((nodes, 5, 2))
    source[..., 1] = np.random.default_rng(361).normal(size=(nodes, 5))
    source[0, :, 1] = source[-1, 1:, 1] = 0
    saved = dict(
        amplitudes=np.array([0.3, -0.2]),
        lower_source=source,
        lower_source_charge=np.zeros(2),
        lower_scalar=np.zeros((nodes, 5, 1)),
        lower_scalar_work=np.zeros(nodes * 5),
        upper_source=2 * source,
        upper_scalar=np.ones((nodes, 5, 1)),
        upper_scalar_work=np.ones(nodes * 5),
    )
    state, output = tmp_path / "state.json", tmp_path / "refined.json"
    np.savez(state.with_suffix(".npz"), **saved)
    state.write_text(
        json.dumps(
            dict(
                sha256=closure.digest(state.with_suffix(".npz")),
                geometry=str(geometry_path),
                coordinate_system="orthogonal-fac-v1",
                current_basis={},
                options=dict(
                    steady=str(preparation), lower_source=[3, 2, 16, 8, 4], lower_scalar=[3, 2, 4]
                ),
                provenance={str(p): closure.digest(p) for p in (preparation, geometry_path)},
            )
        )
    )
    closure.refine_saved_lower_scalar(state, output, intervals=6, m=2, degree=4, order=12)
    result = json.loads(output.read_text())
    assert result["scalar_relative_work"] < 1e-12
    assert not result["coupled_solve"] and not result["all_currents_free"]
    assert not result["full_model_accepted"] and not result["current_work_rechecked"]
    assert result["relative_work"] is None
    assert result["options"]["lower_scalar"] == [6, 2, 4]
    with np.load(output.with_suffix(".npz")) as z:
        for key, value in saved.items():
            if key not in ("lower_scalar", "lower_scalar_work"):
                np.testing.assert_array_equal(z[key], value)
        scalar = z["lower_scalar"][..., 0]
    for _, table, _ in manufactured_samples(closure, geometry, 0.7, order=13):
        current = closure.hodge_fields(source, table, 3, 2, degree=4)[2][..., 0]
        current += closure.scalar_current(scalar, table, 6, 2, degree=4)
        np.testing.assert_allclose(current, 0, atol=2e-9)


def test_surface_paths_split_actual_nonuniform_knots(closure):
    """Resolve both spaces at their clustered, not uniform, knots."""
    from lower_surface_checks import path_knots

    closed, cap = path_knots((4, 5), (6, 3))
    expected = np.unique(
        np.r_[
            np.sin(np.pi / 2 * np.arange(1, 4) / 4) ** 2,
            np.sin(np.pi / 2 * np.arange(1, 6) / 6) ** 2,
        ]
    )
    np.testing.assert_allclose(closed, expected, atol=2e-16)
    np.testing.assert_allclose(cap, np.sqrt(expected * (2 - expected)), atol=2e-16)
    assert abs(closed[0] - 1 / 6) > 0.05


def test_condensed_current_work_keeps_both_hall_directions(closure):
    """Solve a two-component physical load without symmetrizing it."""
    from closed_scalar_correction import condensed_work

    R = np.array([[[2.0, -0.7, 0], [0.7, 3.0, 0], [0, 0, 1]]])
    currents = np.eye(3)[None, :, :2]
    baseline = np.array([[0.4, -0.2, 0]])
    D, r, energy = condensed_work([(currents, currents, baseline, R, np.array([1.3]))])
    np.testing.assert_allclose(D, 1.3 * R[0, :2, :2])
    np.testing.assert_allclose(r, 1.3 * (R[0] @ baseline[0])[:2])
    np.testing.assert_array_equal(D, energy)
    correction = np.linalg.solve(D, -r)
    np.testing.assert_allclose(correction, -baseline[0, :2], atol=2e-16)
    np.testing.assert_allclose(baseline + currents @ correction, 0, atol=2e-16)


def test_condensed_load_matches_the_physical_boundary_law(closure, geometry):
    """Use the full three-component resistance with the same units."""
    from lower_surface_closure import lower_resistance
    from scripts.tools.check_igrf_source_solve import boundary_electric
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    from tests.test_igrf_current_projection import dipole

    labels = np.array([[0.2, 0.7, 1], [0.8, 4.6, 1]])
    points = tube_jacobian(geometry["closed"], labels)[0][:, 0]
    current = np.cross(points, np.array([1, -2, 0.5]))
    _, electric, drive = boundary_electric(
        dipole, points, current[..., None], sheet_current=current[..., None]
    )
    actual = np.einsum("pcd,pd->pc", lower_resistance(dipole, points), current)
    np.testing.assert_allclose(actual, electric[..., 0] + drive, rtol=3e-15, atol=1e-18)


def test_added_closed_source_has_equal_and_opposite_endpoint_flux(closure, geometry):
    """Transport added currents between hemispheres, not radially."""
    from closed_local_sources import flux_samples

    charge = np.zeros((2, 5))
    for chart, _, _, _, _, flux in flux_samples(geometry, 3, 12, 8, 2, degrees=[3]):
        region, leg = chart
        if region == "closed":
            charge[leg] += flux.sum(axis=0)
        else:
            np.testing.assert_array_equal(flux, 0)
    np.testing.assert_array_equal(charge[0], -charge[1])


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("bounds", [(1.2, 1.4), (1.4, 1.6), (1.6, 1.8)])
def test_added_flux_observer_matches_the_complete_source_contract(closure, geometry, leg, bounds):
    """Check both patch orientations and the closed/cap split."""
    from closed_scalar_checks import added_normal_flux
    from potential_space_check import normal_current_flux

    degree, m, modes = 3, 1, [2, 3]
    coefficients = np.array([0.2, -0.3, 0.1, -0.7, 0.8, -0.4])
    size = (degree + 1) * (2 * m + 1)
    raw = np.zeros((3 * size + 2 * (2 * m + 1), 1))
    raw[:size, 0].reshape(degree + 1, 2 * m + 1)[modes] = coefficients.reshape(2, 3)
    h = dict(
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_amplitudes=raw,
        current_degree=degree,
        current_longitude_degree=m,
        steady=np.ones(1),
    )
    expected = normal_current_flux(h, geometry, leg, bounds, (0.5, 0.8), order=20)
    actual = added_normal_flux(geometry, leg, bounds, (0.5, 0.8), modes, m, coefficients, order=20)
    np.testing.assert_allclose(actual, expected[0], rtol=3e-15, atol=1e-17)
    assert expected[1] == 0


def test_scalar_condensation_recovers_physical_current_response(closure, geometry):
    """Eliminated scalar work vanishes with the nonsymmetric load."""
    from circuit_sheet_work import chart_gradients, lower_source_rings
    from closed_hodge_check import CHARTS, fourier, splines, surface_poisson
    from closed_local_sources import flux_samples
    from closed_scalar_correction import condensed_work
    from lower_surface_closure import lower_resistance
    from steady_check import INNER

    from tests.test_igrf_current_projection import dipole

    k, m, nv, order, degree = 4, 3, 12, 8, 3
    C = surface_poisson(
        flux_samples(geometry, k, nv, order, 0, degrees=[2]),
        k,
        m,
        nv,
        source="current_flux",
        degree=degree,
    )
    B = splines(k, degree)
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    samples = []
    for chart in CHARTS:
        for _, _, q, dual, W, table in lower_source_rings(
            {"lower_interface_intervals": 3}, geometry, chart, k, nv, order
        ):
            K = chart_gradients(C, chart, B, q, dual, V, Vv)
            R = lower_resistance(dipole, table["points"])
            samples.append((chart, q, dual, table["points"] / INNER, W, R, K))
    scalar, _ = closure.surface_closure(
        ((*row[:-1], (row[-2] @ row[-1])[..., 0]) for row in samples), k, m, nv, degree=degree
    )
    work = []
    for chart, q, dual, n, W, R, K in samples:
        gradient = chart_gradients(scalar[..., None], chart, B, q, dual, V, Vv)
        response = K + np.cross(n[..., None], gradient, axis=1)
        work.append((K, response, 2 * response[..., 0], R, W))
    D, r, energy = condensed_work(work)
    np.testing.assert_allclose(D, energy, rtol=3e-12)
    assert D[0, 0] > 0
    np.testing.assert_allclose(np.linalg.solve(D, -r), -2.0, atol=2e-15)
