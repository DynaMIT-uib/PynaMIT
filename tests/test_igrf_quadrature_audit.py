"""Independent flux and moment checks of lower-current quadrature."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scripts.tools import check_igrf_tube_field as tube
from scripts.tools.check_igrf_boundary_field import endpoint_rule, lower_current_rule
from scripts.tools.check_igrf_currents import INNER, OUTER

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_current_work_audit_uses_all_points_and_fixes_only_lower_potential(monkeypatch, tmp_path):
    """Check all work moments, not just total power."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    calculate = runpy.run_path(str(path / "quadrature_efficiency.py"))["current_work_checks"]
    state = np.array([1.0, 2.0, 3.0, 4.0])
    parent = dict(steady=state, trial_upper_interface_start=2, cap_longitude_degree=1)
    refined = dict(trial_upper_interface_start=2, trial_projection=None)
    table = dict(
        points=np.eye(3),
        labels=np.array([[0.2, 0.0, 1.0], [1.3, 0.0, 1.0], [1.569, 0.0, 1.0]]),
        weights=np.array([1.0, 2.0, 3.0]),
        region=np.array([0, 1, 1]),
        leg=np.array([0, 0, 1]),
        surface_jacobian=np.zeros((3, 2, 3)),
    )
    checkpoint = tmp_path / "old.npz"
    np.savez_compressed(checkpoint, **table, electric=np.ones((3, 3)))
    calls = []

    def fields(h, geometry, field, samples, *, source_order, **kwargs):
        np.testing.assert_array_equal(h["steady"], [0, 0, 3, 4])
        for key, value in table.items():
            np.testing.assert_array_equal(samples[key], value)
        calls.append(source_order)
        E = np.ones((3, 3)) + (source_order - 24) * np.eye(3)
        return None, E, E[..., None]

    monkeypatch.setitem(calculate.__globals__, "boundary_values", fields)
    monkeypatch.setitem(calculate.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        calculate.__globals__,
        "potential_work_moments",
        lambda h, g, t, p, E, **kw: t["weights"] @ E,
    )
    report = calculate(parent, refined, {}, checkpoint, tmp_path / "work.json")
    assert calls == [24, 32]
    assert report["points"] == report["potential_tests"] == 3
    np.testing.assert_allclose(
        report["relative_work_change_24_32"],
        np.linalg.norm([8, 16, 24]) / np.linalg.norm([14, 22, 30]),
    )
    with np.load(report["field_files"][1]) as saved:
        np.testing.assert_array_equal(saved["work"], [14, 22, 30])
        np.testing.assert_array_equal(saved["labels"], table["labels"])
    np.testing.assert_array_equal(state, [1, 2, 3, 4])


@pytest.mark.parametrize("angle", [0.2, 1.2, 1.56956654])
def test_polar_panels_preserve_area_moments_and_local_log_correction(angle):
    """Cover the source rectangle once, with its complete measure."""
    offsets, weights, correction = lower_current_rule(angle, 0.7, order=16, region="cap")
    source_angle = offsets[:, 0] + angle
    area = np.pi**2
    np.testing.assert_allclose(weights.sum(), area, rtol=2e-14)
    np.testing.assert_allclose(weights @ source_angle, area * np.pi / 4, rtol=2e-14)
    np.testing.assert_allclose(weights @ offsets[:, 1], 0, atol=2e-14)
    np.testing.assert_allclose(weights @ offsets[:, 1] ** 2, area * np.pi**2 / 3, rtol=2e-13)
    if 2 * np.cos(angle) < 1:
        outside = source_angle < np.arccos(2 * np.cos(angle))
        assert np.any(outside)
        np.testing.assert_array_equal(correction[outside], 0)


@pytest.mark.parametrize("source_logarithm", [False, True])
def test_lower_current_rule_retains_closed_source_quadrature(source_logarithm):
    """Polar panel changes must not alter the closed-chart integral."""
    options = dict(order=16, angle_breakpoints=[0.1, 0.8], source_logarithm=source_logarithm)
    actual = lower_current_rule(1.1, 0.7, region="closed", **options)
    expected = endpoint_rule(
        1.1, 0.7, normal_coordinate="sin", relative=True, logarithmic=True, **options
    )
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_lower_current_rule_retains_sub_ulp_relative_displacements():
    """Nearby footprint sources must not round onto the observation."""
    offsets, weights, _ = lower_current_rule(
        2e-7, 0.2, order=16, region="cap", angle_breakpoints=[1e-7, 3e-7]
    )
    rounded = offsets[:, 1] + 0.2 == 0.2
    assert np.any(rounded)
    assert np.all(offsets[rounded, 1] != 0)
    np.testing.assert_allclose(weights.sum(), np.pi**2, rtol=2e-14)


def test_polar_panels_preserve_scalar_gradient_and_current_continuity():
    """Exact dipole flux fixes K; scalar differencing checks psi."""
    geometry = {
        region: tube.prepare_tube_geometry(
            dipole, region, degree=20, along_degree=16, longitudes=4
        )
        for region in ("closed", "cap")
    }
    angle, step = 1.56956654, 1e-4
    labels = np.array([[angle + k * step, 0.7, 1.0] for k in (0, -2, -1, 1, 2)])
    x, jacobian = tube.tube_jacobian(geometry["cap"], labels)
    samples = dict(
        points=np.concatenate((x[:, 0], x[:, 1])),
        labels=np.tile(labels, (2, 1)),
        region=np.ones(10, int),
        leg=np.repeat([0, 1], 5),
    )
    n = samples["points"] / INNER
    sine = np.linalg.norm(n[:, :2], axis=1)
    theta = (n * n[:, 2, None] - [0, 0, 1]) / sine[:, None]
    a = samples["labels"][:, 0]
    flux = np.cos(a) ** 2 / (1 + np.sin(a))
    expected = -2 * flux[:, None] * theta / (INNER * OUTER * sine[:, None])
    potential, gradient = tube.lower_current_potential(
        geometry,
        samples,
        np.array([[0], [1], [1], [0], [0]]),
        order=24,
        radial_degree=0,
        longitude_degree=0,
    )
    np.testing.assert_allclose(gradient[..., 0], expected, rtol=3e-7, atol=1e-11)
    potential = potential[:, 0].reshape(2, 5)
    derivative = potential[:, 1:] @ np.array([1, -8, 8, -1]) / (12 * step)
    exact = np.einsum("lc,lc->l", jacobian[0, 0], expected[[0, 5]])
    np.testing.assert_allclose(derivative, exact, rtol=2e-6, atol=1e-10)
