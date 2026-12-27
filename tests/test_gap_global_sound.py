"""Interchange in a dipole and independent acoustic-cell checks."""

import numpy as np
import pytest
from experiments.gap_native.boris_igrf import RE, RI
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_sound import _parallel, apex_admittance, prepare_apex
from experiments.gap_native.mage_lateral import GAMMA

from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("s", [1e-8 + 2e-8j, 0.2 + 0.7j, 1.8, 2e3 + 300j])
def test_uniform_dynamic_stiffness(s):
    """Exact distributed compression for affine label velocity."""
    K = 2.6
    m = 1.4
    mean = np.array([0.2, 0.9])
    half = np.array([-0.6, 0.4])
    x = s * np.sqrt(m / K)
    even = 2 * np.sqrt(m * K) * np.tanh(x / 2)
    odd = s * m / 3 if abs(x) < 1e-6 else 2 * np.sqrt(m * K) / np.tanh(x / 2) - 4 * K / s
    expected = even * np.outer(mean, mean) + odd * np.outer(half, half)
    for n in [2, 7, 26]:
        z = np.linspace(0, 1, n + 1)[None, :] ** np.array([[1.0], [1.7]])
        dz = np.diff(z, axis=1)
        data = dict(
            b=mean + (1 - 2 * z)[..., None] * half, delay=dz * np.sqrt(m / K), scale=K / dz
        )
        for block in _parallel(data, s):
            np.testing.assert_allclose(block, expected, rtol=1e-10, atol=abs(even) * 1e-12)


def test_loaded_nodal_response():
    """Compare acoustic elimination with a dense independent FE."""
    rng = np.random.default_rng(712)
    z = np.array([0, 0.15, 0.72, 0.86, 1.0])
    b = rng.normal(size=(5, 2))
    m = np.array([1.9, 0.6, 4.8, 0.4])
    K = 2.3
    s = 0.15 + 1.4j
    dz = np.diff(z)
    F = 1.3
    model = dict(
        b=b[None],
        scale=(K / dz)[None],
        delay=(dz * np.sqrt(m / K))[None],
        stiffness=np.array([[[1.8, -0.4], [-0.4, 0.7]]]),
        flux=np.array([F]),
    )
    Y = apex_admittance(model, s)[0]
    np.testing.assert_allclose(Y, Y.T, atol=1e-13)
    assert np.linalg.eigvalsh(Y.real).min() > 0
    # Refine the linear continuous-mass element to convergence.
    count = 100
    nodes = np.linspace(z[:-1], z[1:], count, endpoint=False).T.ravel()
    B = np.column_stack([np.interp(np.r_[nodes, 1.0], z, a) for a in b.T])
    step = np.repeat(dz / count, count)
    mass = np.repeat(m, count) * step
    M = (
        np.diag((np.r_[mass, 0.0] + np.r_[0.0, mass]) / 3)
        + np.diag(mass / 6, 1)
        + np.diag(mass / 6, -1)
    )
    D = np.diff(np.eye(len(B)), axis=0)
    A = K / s * D.T @ (D / step[:, None]) + s * M
    rhs = s * M @ B
    dyn = B.T @ rhs - rhs[1:-1].T @ np.linalg.solve(A[1:-1, 1:-1], rhs[1:-1])
    Z = model["stiffness"][0] / s + dyn
    R = np.array([[0, -1], [1, 0]])
    np.testing.assert_allclose(Y, R.T @ Z @ R / F, rtol=2e-5, atol=2e-6)


def test_dipole_volume_flux_and_fold():
    """Recover the flux, exact volume derivative and null channel."""
    rm = 2.98 * RE
    pressure = 5e-10
    rows = 24
    chart = background("dipole", 4)
    model = prepare_apex(chart, rows, rm, None, pressure, cells=32)
    b0 = np.linalg.norm(
        chart["field"].field_components(np.array([RI]), np.array([90]), np.array([0.0]))
    )
    q = np.repeat(_unit_gauss(rows)[0], 4)
    a = np.sqrt(1 - RI / rm)
    tau = a * q
    L = RI / (1 - tau**2)
    F = 2 * b0 * RI**2 * a * tau
    integral = tau - tau**3 + 3 / 5 * tau**5 - 1 / 7 * tau**7
    V = 2 * L / b0 * (L / RI) ** 3 * integral
    slope = a * (8 * tau / (1 - tau**2) + (1 - tau**2) ** 3 / integral)
    np.testing.assert_allclose(model["flux"], F, rtol=1e-12)
    K = model["stiffness"][:, 0, 0]
    np.testing.assert_allclose(K, GAMMA * pressure * V * slope**2, rtol=2e-6)
    np.testing.assert_allclose(
        K[0] / F[0] * q[0] ** 2, GAMMA * pressure / (RI * b0**2 * a), rtol=2e-4
    )
    Y = apex_admittance(model, 0.02 + 0.7j)
    np.testing.assert_allclose(Y[:, :, 0], 0.0, atol=1e-13)
    assert np.all(Y[:, 1, 1].real > 0)


def test_geographic_snapshot_and_input_conditions():
    """Use a different density in each hemisphere and longitude."""
    from scipy.interpolate import RegularGridInterpolator

    chart = background("dipole", 4)
    rho = np.ones((2, 3, 2)) * 1e-15
    rho[1] *= 3
    rho[:, 1] *= 2
    snapshot = RegularGridInterpolator(([0, 180], [-180, 0, 180], [100e3, 500e3]), rho)
    rm = 2.98 * RE
    model = prepare_apex(chart, 12, rm, snapshot, 1e-9)
    assert model["delay"][0, -1] > model["delay"][0, 0]
    np.testing.assert_allclose(model["delay"][0, 0] / model["delay"][2, 0], np.sqrt(2))
    with pytest.raises(ValueError, match="positive pressure"):
        prepare_apex(chart, 12, rm, None, 0)
    with pytest.raises(ValueError, match="whole legs"):
        prepare_apex(chart, 12, RI, None, 1e-9)
    with pytest.raises(ValueError, match="positive real"):
        apex_admittance(model, 0)
