"""Constraint replacement, ideal-field norm and patch orientation."""

import runpy
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def direct(monkeypatch):
    """Import the steady control without executing the benchmark."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "direct_conjugacy.py"))


def test_conjugacy_norm_matches_explicit_common_field_fit(direct):
    """Recover the minimum full physical correction in either chart."""
    rng = np.random.default_rng(7761)
    J = rng.normal(size=(2, 8, 2, 3))
    b = rng.normal(size=(2, 8, 3))
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    w = rng.uniform(0.1, 4.0, size=(2, 8))
    E = rng.normal(size=(2, 8, 3, 4))
    E -= b[..., None] * np.einsum("lpc,lpcf->lpf", b, E)[:, :, None]
    result = direct["physical_residual"](J, b, w, E)
    changed = direct["physical_residual"](np.array([[0.3, 2], [1, -0.5]]) @ J, b, w, E)
    for p in range(8):
        rhs = np.array([[1.0, 0], [0, 1], [0, 0]])
        G = np.concatenate(
            [
                np.sqrt(w[leg, p]) * np.linalg.solve(np.vstack((J[leg, p], b[leg, p])), rhs)
                for leg in range(2)
            ]
        )
        y = (np.sqrt(w[:, p, None, None]) * E[:, p]).reshape(6, 4)
        q = np.linalg.lstsq(G, y, rcond=None)[0]
        true = np.linalg.norm(G @ q - y, axis=0)
        np.testing.assert_allclose(np.linalg.norm(result[p], axis=0), true, atol=2e-13)
        np.testing.assert_allclose(np.linalg.norm(changed[p], axis=0), true, atol=2e-13)


def test_closed_sector_includes_constant_without_replacing_cap_or_sheet(direct):
    """A mean FAC can be mixed into otherwise retained coordinates."""
    Q = np.array([[0.6, 0.8], [-0.8, 0.6]])
    raw = np.zeros((4, 4))
    raw[np.ix_([0, 3], [1, 3])] = Q
    raw[1, 0] = raw[2, 2] = 1
    h = dict(
        current_amplitudes=raw,
        current_degree=2,
        current_longitude_degree=0,
        lifting=raw[3:],
        steady=np.zeros(7),
        closed_log_amplitudes=np.ones((1, 1)),
    )
    closed, mixed, U = direct["closed_coordinates"](h, 2)
    assert set(closed) == {2, 4, 3, 6}
    np.testing.assert_array_equal(mixed, [3, 5])
    recovered = raw[:, [1, 3]] @ U
    np.testing.assert_allclose(abs(recovered[0, 0]), 1)
    np.testing.assert_allclose(recovered[[1, 2, 3], 0], 0, atol=1e-14)


def test_admissible_response_minimum_agrees_with_constrained_kkt(direct):
    """All retained Hall rows survive the direct mapped-field fit."""
    rng = np.random.default_rng(179)
    F = rng.normal(size=(20, 9))
    R = rng.normal(size=(20, 20))
    D = F.T @ (2 * np.eye(20) + R - R.T) @ F
    f = rng.normal(size=9)
    x = np.linalg.solve(D, -f)
    mixed = np.array([2, 4, 8])
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    closed = np.array([0, 2, 7])
    T, _, keep = direct["admissible_responses"](D, closed, mixed, Q)
    rot = np.eye(9)
    rot[np.ix_(mixed, mixed)] = Q
    rows = rot[:, keep].T @ D
    rhs = -rot[:, keep].T @ f
    A = rng.normal(size=(14, 9))
    g = rng.normal(size=14)
    actual = x + T @ np.linalg.lstsq(A @ T, -(A @ x + g), rcond=None)[0]
    # Independent saddle-point expression for the same minimization.
    matrix = np.block([[A.T @ A, rows.T], [rows, np.zeros((len(keep), len(keep)))]])
    exact = np.linalg.solve(matrix, np.r_[-A.T @ g, rhs])[:9]
    np.testing.assert_allclose(actual, exact, atol=2e-12)
    np.testing.assert_allclose(rows @ actual, rhs, atol=2e-12)


def test_reference_patch_current_uses_lower_endpoint_and_outward_orientation(monkeypatch):
    """Opposite chart orientations do not reverse physical FAC."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    check = runpy.run_path(str(directory / "direct_conjugacy_check.py"))["patch_currents"]
    g = check.__globals__
    unit = g["MAGNETIC_SCALE_T"] * g["REFERENCE_RADIUS_M"] / g["MU0"]

    def surface(geometry, leg, u, v):
        return (
            dict(points=np.array([[0, 0, 1]])),
            np.array([[1, 0, 0]]),
            np.array([[0, 1 - 2 * leg, 0]]),
        )

    def flux(h, geometry, leg, u, bounds, order):
        outward = (2.0 if u[0] < 1.5 else 7.0) * (1 - 2 * leg)
        return np.array([outward * (1 - 2 * leg) / unit, 0])

    monkeypatch.setitem(g, "surface_coordinates", surface)
    monkeypatch.setitem(g, "normal_current_flux", flux)
    reference = dict(
        current_patches=[
            dict(
                region=region,
                leg=leg,
                angle_bounds=[0.2, 0.33],
                longitude=0.7,
                order=order,
                endpoint_outflows=(np.array(flows) / unit).tolist(),
            )
            for order in (12, 24)
            for region, leg, flows in [("closed", 0, [-2, 2]), ("cap", 1, [-7, 7])]
        ]
    )
    _, summary = check({}, None, np.zeros((1, 2)), [reference, reference])
    for region in ("closed", "cap"):
        np.testing.assert_allclose(summary[region]["error_rms_A"], 0, atol=2e-15)
