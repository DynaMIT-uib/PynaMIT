"""Preserve fields, currents and cross terms in geometry controls."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def diagnostic(monkeypatch):
    """Import the isolated control without starting its command line."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("ribbon_geometry_check")


def test_position_tangent_attribution_keeps_the_cross_term(diagnostic):
    """The two-factor budget adds to the full voltage change."""
    rng = np.random.default_rng(74)
    old = rng.normal(size=(12, 3, 3)) * 1e-12
    new = old + rng.normal(size=old.shape) * 1e-13
    dl = rng.normal(size=(12, 3)) * 0.01
    changed_dl = dl + rng.normal(size=dl.shape) * 0.001
    result = diagnostic.voltage_changes(old, new, dl, changed_dl)
    np.testing.assert_allclose(
        result["retraced_V"] - result["original_V"],
        result["position_change_V"] + result["tangent_change_V"] + result["interaction_V"],
        rtol=3e-14,
        atol=1e-17,
    )
    assert np.linalg.norm(result["interaction_V"]) > 1e-8
    unchanged = diagnostic.voltage_changes(old, old, dl, dl)
    for key in ("position_change_V", "tangent_change_V", "interaction_V"):
        np.testing.assert_array_equal(unchanged[key], 0)


@pytest.mark.parametrize("lower", [False, True])
def test_direction_control_keeps_load_and_prescribed_drive_separate(diagnostic, lower):
    """Changing a load direction must not silently change the drive."""
    points = np.array([[0.6, 0.3, 1.2], [-0.7, 0.2, -1.0]])
    normal = points / np.linalg.norm(points, axis=1)[:, None]
    B = np.broadcast_to([0.2, 0.3, 1.0], points.shape)

    def field(_):
        return (B,)

    load = np.cross(normal[..., None], np.ones((2, 3, 2)) * [0.1, 0.2], axis=1)
    E, delta, drive_delta, error = diagnostic.load_direction_control(
        field, points, load, -B, 0, lower=lower
    )
    np.testing.assert_allclose(delta, 0, atol=1e-20)
    np.testing.assert_allclose(drive_delta, 0, atol=1e-20)
    np.testing.assert_allclose(error, 0, atol=2e-16)
    tilted = -B + np.array([0.01, 0, 0])
    same_E, delta, drive_delta, _ = diagnostic.load_direction_control(
        field, points, load, tilted, 0, lower=lower
    )
    np.testing.assert_array_equal(same_E, E)
    assert np.linalg.norm(delta) > 0
    if lower:
        np.testing.assert_array_equal(drive_delta, 0)
    else:
        assert np.linalg.norm(drive_delta) > 0
    with pytest.raises(ValueError, match="same oriented field"):
        diagnostic.load_direction_control(field, points, load, B, 0, lower=lower)


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_retracing_relabels_the_sources_at_the_displaced_point(diagnostic, monkeypatch, region):
    """Source coordinates must identify the measured physical point."""
    # An affine chart gives a transparent, exactly invertible control.
    labels = np.array([[0.2, 0.3, 1.0], [0.4, 0.5, 1.0]])
    J = np.broadcast_to(np.eye(3)[:, None, :], (2, 3, 2, 3)).copy()

    def chart(_geometry, q):
        return np.repeat(q[:, None], 2, axis=1), np.broadcast_to(J[0], (len(q), 3, 2, 3))

    def independent(geometry, q):
        x, jac = chart(geometry, q)
        return x + np.array([0.01, -0.02, 0]), jac

    monkeypatch.setattr(diagnostic, "tube_jacobian", chart)
    monkeypatch.setattr(
        diagnostic, "endpoint_labels", lambda mapping, g, p, leg, initial: (p, 0.0)
    )
    weights = np.array([[0.1, 0], [0, 0.2]])
    table, dl, source_J, error = diagnostic.retrace_endpoint(
        {"region": region}, labels, 0, weights, independent
    )
    np.testing.assert_array_equal(table["labels"], table["points"])
    assert not np.array_equal(table["labels"], labels)
    np.testing.assert_array_equal(dl, np.column_stack((weights, np.zeros(2))))
    np.testing.assert_array_equal(source_J, J[:, :, 0])
    np.testing.assert_array_equal(table["region"], int(region == "cap"))
    assert error == 0


def test_coupled_geometry_observer_preserves_an_ideal_steady_voltage(
    diagnostic, monkeypatch, tmp_path
):
    """Both ends of a tilted-dipole ribbon have one analytic voltage."""
    import coupled_current_checks
    import scripts.tools.check_igrf_tube_field as tube

    from tests.test_igrf_field_line_geometry import EQUATOR_X, exact_dipole_map, tilted_dipole

    def electric(_saved, _options, table, _field, *, upper):
        # Phi=((e1.x)^2-y^2)/r^3 is constant on dipole field lines.
        # Differentiate in Cartesian space, independently of the chart.
        x = table["points"]
        r = np.linalg.norm(x, axis=1)[:, None]
        p, q = x @ EQUATOR_X, x[:, 1]
        E = 1e-12 * (
            3 * (p * p - q * q)[:, None] * x / r**5
            - 2 * (p[:, None] * EQUATOR_X - q[:, None] * np.array([0, 1, 0])) / r**3
        )
        return np.zeros_like(E), E

    monkeypatch.setattr(coupled_current_checks, "fields", electric)
    monkeypatch.setattr(diagnostic, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(diagnostic, "traced_tube_map", lambda *a, **k: exact_dipole_map)
    monkeypatch.setattr(diagnostic, "igrf_snapshot", lambda: tilted_dipole)
    monkeypatch.setattr(
        tube, "load_tube_geometry", lambda _: {k: dict(region=k) for k in ("closed", "cap")}
    )
    state = tmp_path / "solve.npz"
    np.savez(state, amplitudes=np.ones(1))
    geometry = tmp_path / "geometry.json"
    geometry.write_text("{}")
    solve = state.with_suffix(".json")
    solve.write_text(
        json.dumps(
            dict(
                sha256=diagnostic.digest(state),
                geometry=str(geometry),
                provenance={str(geometry): diagnostic.digest(geometry)},
                options={},
            )
        )
    )
    output = tmp_path / "check.json"
    diagnostic.coupled_checks(
        SimpleNamespace(coupled_solve=solve, output=output, orders=[8], longitudes=[0.7])
    )
    result = json.loads(output.read_text())
    assert result["checks_complete"] and not result["full_model_accepted"]
    assert [r["region"] for r in result["rows"]] == ["closed", "cap"]
    assert [len(r["ribbons"]) for r in result["rows"]] == [1, 2]
    for row in result["rows"]:
        for ribbon in row["ribbons"]:
            assert abs(ribbon["original_V"]) < 1e-17
            assert abs(ribbon["retraced_V"]) < 1e-17
            assert ribbon["tracer_voltage_change_V"] == 0
