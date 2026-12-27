"""Physical identities for the moving shear termination."""

import numpy as np
import pytest

from pynamit.simulation.electrodynamics.gap_connectivity import (
    GapConnections,
    ShearHistory,
    junction_scattering,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_conjugate_gradients_and_currents():
    """Join unequal metrics without creating or losing wave energy."""
    south = np.array([[2.0, 1.0], [0.0, 3.0]])
    north = np.array([[1.0, -0.2], [0.0, 0.5]])
    A = np.array([np.vstack((south, north)), np.vstack((south, south))])
    S = junction_scattering(A)
    np.testing.assert_allclose(S[1], np.eye(4)[[2, 3, 0, 1]], atol=1e-15)
    np.testing.assert_allclose(S[0].T @ S[0], np.eye(4), atol=1e-15)
    b = np.array([3.0, 4.0, -1.0, 1.0])
    a = S[0] @ b
    grad = a + b
    np.testing.assert_allclose(np.linalg.solve(south, grad[:2]), np.linalg.solve(north, grad[2:]))
    np.testing.assert_allclose(A[0].T @ (b - a), 0, atol=1e-14)


def test_connection_at_arrival():
    """Switch after launch and reopen while the return is in flight."""
    S = junction_scattering(np.vstack((np.eye(2), np.eye(2)))[None])
    c = GapConnections(
        minimum=np.array([1.0]),
        limit=np.array([3.0]),
        column=np.array([0]),
        label=np.array([2.0]),
        travel=np.array([[2.0, 3.0]]),
        scattering=S,
        voltage=np.eye(4),
        current=np.eye(4),
        evaluation=np.eye(4),
    )
    h = ShearHistory(c, 1.0)
    signal = np.array([3.0, 4.0, 0.0, 0.0])
    # Two identical pulses. Only the first arrives during closure.
    for tick in range(7):
        sent = signal if tick < 2 else np.zeros(4)
        q = np.array([1.0 if tick == 2 else 3.0])
        energy = h.energy()
        received = h.incoming()
        escaped = h.transport(sent, q)
        np.testing.assert_allclose(received, np.roll(signal, 2) if tick == 5 else 0, atol=1e-14)
        assert escaped == pytest.approx(25 if tick == 3 else 0, abs=1e-14)
        assert h.energy() + escaped + received @ received == pytest.approx(
            energy + sent @ sent, rel=2e-15, abs=1e-14
        )
    assert h.energy() == pytest.approx(0, abs=1e-14)
