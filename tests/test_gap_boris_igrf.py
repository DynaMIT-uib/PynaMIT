"""Wave, geometry and work checks for the traced exterior."""

import numpy as np
import pytest
from experiments.gap_native.boris_density import mass_density
from experiments.gap_native.boris_igrf import (
    RE,
    port_maps,
    profile,
    response,
    shear_admittance,
    terminals,
    traced_rays,
    wind_gap,
)
from experiments.gap_native.boris_sound import prepare_sound, pressure_admittance
from experiments.gap_native.mage_lateral_gap import close_junction
from scipy.constants import c, mu_0

from pynamit.simulation.electrodynamics.gap_crossing_chart import _transit

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_vector_uniform_line():
    """Check even and odd half-line admittances."""
    s = 0.01 + 0.31j
    dt = np.array([[2.3, 1.0, 0.4], [1.0, 4.0, 6.0]])
    Y = np.array([[3.0, -1.2], [-1.2, 0.9]])
    A, B, D = terminals(dt, np.broadcast_to(Y, (*dt.shape, 2, 2)), s)
    half = np.tanh(s * dt.sum(axis=1) / 2)[:, None, None]
    np.testing.assert_allclose(A, D, atol=1e-13)
    np.testing.assert_allclose(A + B, Y * half, atol=1e-13)
    np.testing.assert_allclose(A - B, Y / half, atol=1e-13)
    with pytest.raises(ValueError, match="causal"):
        terminals(dt, np.broadcast_to(Y, (*dt.shape, 2, 2)), 0)


def test_rotating_tensor_layers():
    """Propagate V and I through a noncommuting stack."""
    dt = np.array([[0.5, 3.0, 1.0]])
    Y = np.array([[[2.0, 0.1], [0.1, 0.8]], [[1.0, -0.3], [-0.3, 0.5]], [[0.4, 1.0], [1.0, 3.0]]])
    s = 0.15 + 0.6j
    A, B, D = terminals(dt, Y[None], s)
    total = np.block([[A[0], B[0]], [B[0].T, D[0]]])
    assert np.linalg.eigvalsh(total.real).min() > 0
    v0 = np.array([0.4j, 1.0])
    v1 = np.array([1 + 0.5j, -0.45])
    i0, i1 = np.split(total @ np.r_[v0, v1], 2)
    v, i = v1, -i1
    for adm, time in zip(Y[::-1], dt[0, ::-1], strict=True):
        a, b = np.cosh(time * s), np.sinh(time * s)
        v, i = a * v + b * np.linalg.solve(adm, i), a * i + b * adm @ v
    np.testing.assert_allclose(v, v0, atol=5e-14)
    np.testing.assert_allclose(i, i0, atol=5e-14)


def test_physical_inertia_and_speed_limit():
    """Check the vacuum and enhanced magnetic mass laws."""
    B = np.full((1, 2), 8e-6)
    rho = B**2 / (mu_0 * (2e6) ** 2)
    ray = dict(B=B, M=np.broadcast_to(np.eye(2), (1, 2, 2, 2)), ds=np.array([[4e6]]))
    for v in (c, 1e6):
        tau, Y = profile(ray, rho, v)
        np.testing.assert_allclose(tau**2, 4 + (4e6 / v) ** 2, rtol=1e-14)
        np.testing.assert_allclose(Y[0, 0] * mu_0, np.eye(2) * tau[0, 0] / 4e6, rtol=1e-14)
    with pytest.raises(ValueError, match="positive"):
        profile(ray, -rho)
    with pytest.raises(ValueError, match="positive"):
        profile(ray, rho, 2 * c)


def test_coupled_igrf_wind():
    """Check a traced wind circuit with longitudinal mixing."""
    system = wind_gap()
    ray = traced_rays(system, 32)
    chart = system["crossing_chart"]
    i = np.arange(0, len(ray["tau"]), 19)
    length = _transit(
        chart["field"], 1.5 * RE, chart["phi"][i % len(chart["phi"])], ray["tau"][i], 1.0
    )
    np.testing.assert_allclose(ray["ds"][i].sum(axis=1), length, rtol=2e-4)
    check = ray["diagnostics"]
    assert check["terminal_error"] < 1e-6
    assert check["flux_drift"] < 1e-5
    assert check["max_tilt"] < 1e-5
    np.testing.assert_allclose(np.linalg.det(ray["M"]), 1.0, atol=1e-13, rtol=0)
    assert abs(ray["M"][..., 0, 1]).max() > 0.01
    assert abs(ray["dlogV"][:, 1]).max() > 0.05
    r = ray["radius"] / RE
    rho = mass_density(r.max(axis=1, keepdims=True), r)
    s = (1 + 2j * np.pi) / 60
    maps = port_maps(system)
    gas = prepare_sound(ray, rho, 5e-10)
    P = pressure_admittance(ray, gas, s)
    answers = []
    for speed in (c, 1e6):
        line = profile(ray, rho, speed)
        Y = shear_admittance(ray, line, s)
        np.testing.assert_allclose(Y, Y.T, rtol=1e-11, atol=1e-11)
        assert np.linalg.eigvalsh(Y.real).min() > 0
        result = response(system, ray, maps, Y, P, s)
        assert result["plasma"] > 0
        assert result["defect"] < 1e-11
        assert result["residual"] < 1e-10
        # Independently eliminate the apex, convert to traveling waves
        # and recover the same coupled solution with a passive return.
        K = ray["K"]
        R, middle = close_junction(Y, P, K)
        np.testing.assert_allclose(result["center"], middle @ result["voltage"], atol=1e-9)
        np.testing.assert_allclose(result["incoming"], R @ result["outgoing"], atol=1e-9)
        assert np.linalg.eigvalsh(K - R.conj().T @ K @ R).min() > 0
        answers.append(result)
    a, b = answers
    assert np.linalg.norm(a["sheet"] - b["sheet"]) > 0.05 * np.linalg.norm(a["sheet"])
    quiet = dict(system)
    for key in ["wind", "forcing", "offset"]:
        quiet[key] = np.zeros_like(system[key])
    zero = response(quiet, ray, maps, Y, P, s)
    np.testing.assert_array_equal(zero["current"], 0)
    assert zero["joule"] == 0 and zero["residual"] == 0
