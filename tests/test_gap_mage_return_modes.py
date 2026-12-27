"""Terminal work, charge and reciprocity on the shear path bundle."""

import numpy as np
import pytest
from experiments.gap_native.mage_return import scattering
from experiments.gap_native.mage_return_modes import (
    LATITUDE,
    band_gradients,
    dipole,
    driven_gap,
    modal_return,
    naive_gain,
)
from scipy.linalg import block_diag

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_uniform_line():
    """An impedance-matched uniform line only delays the other end."""
    ends = np.full((1, 2), 1.7)
    K = 1.7 * np.eye(2)
    gradient = np.eye(2)[None]
    for omega in (0, 0.03, 0.7):
        S = None
        if omega:
            S = scattering([[2.1]], [[1.7]], ends, omega)
        R = modal_return(K, gradient, np.ones(1), ends, S)
        np.testing.assert_allclose(R, np.exp(-1j * omega * 2.1) * np.eye(2)[::-1], atol=1e-14)


def test_unequal_admittance():
    """A common voltage and its dual preserve power."""
    p = np.linspace(-1, 1, 13)
    mode = np.column_stack((np.ones_like(p), p))
    zero = np.zeros_like(mode)
    gradient = np.stack((np.hstack((mode, zero)), np.hstack((zero, mode))), axis=1)
    weight = np.full(len(p), 2 / len(p))
    K1 = np.array([[2, 0.3], [0.3, 1]])
    K2 = np.array([[1.4, 0.1], [0.1, 0.7]])
    K = block_diag(K1, K2)
    ends = np.column_stack((1 + 0.6 * p, 2 - 0.7 * p**2))
    dt = np.ones((len(p), 2))
    S0 = scattering(dt, ends, ends, 0)
    assert naive_gain(gradient, weight, ends, S0) < 0.99

    R0 = modal_return(K, gradient, weight, ends, None)
    total = np.eye(4) + R0
    np.testing.assert_allclose(total[:2], total[2:], atol=1e-14)
    current = K @ (np.eye(4) - R0)
    np.testing.assert_allclose(current[:2], -current[2:], atol=1e-14)
    np.testing.assert_allclose(R0.T @ K @ R0, K, atol=1e-14)

    # The path reference Y differs from the actual gap stiffness.
    # Reconstruct local waves directly and check voltage and work.
    S = scattering(dt, ends, ends, 0.37)
    R = modal_return(K, gradient, weight, ends, S)
    np.testing.assert_allclose(K @ R, R.T @ K, atol=1e-13)
    np.testing.assert_allclose(R.conj().T @ K @ R, K, atol=1e-13)
    b = np.arange(4) + 0.2j
    a = R @ b
    A = gradient * np.sqrt(weight[:, None] * ends)[:, :, None]
    voltage = A @ (b + a)
    launched = np.linalg.solve(np.eye(2) + S, voltage[:, :, None])
    returned = S @ launched
    np.testing.assert_allclose((launched + returned)[:, :, 0], voltage)
    back = (A.transpose(0, 2, 1) @ (launched - returned)).sum(axis=0)[:, 0]
    np.testing.assert_allclose(K @ (b - a), back, atol=1e-13)


def test_wind_return():
    """The connected band stores energy while its cap waves escape."""
    system = dipole(6378100)
    p = np.radians(LATITUDE)
    gradient = band_gradients(system, p)
    n = gradient.shape[-1]
    K = system["interface"]["K"][:n, :n]
    weight = np.full(len(p), np.radians(2.5) * 2 * np.pi)
    ends = np.column_stack([1 + p, 2 - p])
    omega = 0.03
    delay = np.column_stack([20 * p, 25 * p])
    R = modal_return(K, gradient, weight, ends, scattering(delay, ends, ends, omega))
    joined = driven_gap(system, omega, R)
    escape = driven_gap(system, omega, np.zeros_like(R))
    assert joined["sent"] > 0
    assert joined["escape"] > 0
    np.testing.assert_allclose(joined["wind"], joined["joule"] + joined["escape"], rtol=1e-10)
    np.testing.assert_allclose(
        escape["wind"], escape["joule"] + escape["escape"] + escape["sent"], rtol=1e-10
    )
    assert abs(escape["joule"] / joined["joule"] - 1) > 0.1

    # Exponentially growing drive. Positive net work stores
    # energy in the external lines and in the gap field.
    omega -= 1j / 180
    R = modal_return(K, gradient, weight, ends, scattering(delay, ends, ends, omega))
    probe = driven_gap(system, omega, R)
    assert probe["storage_rate"] > 0
    assert 0 < probe["received"] < probe["sent"]
    np.testing.assert_allclose(
        probe["wind"],
        probe["storage_rate"]
        + probe["joule"]
        + probe["escape"]
        + probe["sent"]
        - probe["received"],
        rtol=1e-10,
    )
