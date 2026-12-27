"""Analytical and noncommuting controls for the reduced shear line."""

import numpy as np
import pytest
from experiments.gap_native.lower_lines import terminals, transfer
from experiments.gap_native.lower_tensor import reduce_leg, tensor_admittance


def _layers():
    """Use three distinct principal frames on an asymmetric leg."""
    L = np.array(
        [[[[1.0, -0.45], [-0.45, 0.4]], [[2.0, 0.5], [0.5, 0.6]], [[1.5, 0.45], [0.45, 2.0]]]]
    )
    dt = np.array([[1.0, 1.5, 0.6]])
    return dict(L=L, C=np.linalg.inv(L) * dt[..., None, None] ** 2, dt=dt)


def test_uniform_cells():
    """Check static, even and odd admittances against a uniform leg."""
    Y = np.array([[1.6, -0.33], [-0.33, 0.88]])
    time = np.array([1.0, 2.0, 3.0])[:, None]
    line = dict(L=time[..., None, None] * np.linalg.inv(Y), C=time[..., None, None] * Y, dt=time)
    model = reduce_leg(line, 4)
    K = Y / time[..., None]
    np.testing.assert_allclose(model["K"], K)
    C = model["C"] + model["coupling"].swapaxes(-1, -2) @ model["coupling"]
    np.testing.assert_allclose(C[:, :2, :2], line["C"][:, 0] / 3, atol=1e-12)
    np.testing.assert_allclose(C[:, :2, 2:], line["C"][:, 0] / 6, atol=1e-12)
    s = 0.12 + 0.55j
    A, B, D = tensor_admittance(model, s)
    half = np.tanh(s * time / 2)[..., None]
    np.testing.assert_allclose(A, D, atol=1e-12)
    np.testing.assert_allclose(A + B, Y * half, rtol=1e-11)
    np.testing.assert_allclose(A - B, Y / half, rtol=1e-11)


def test_noncommuting():
    """Retain orientation, both polarizations and positive work."""
    line = _layers()
    s = 0.1 + 0.61j
    exact = np.array(terminals(transfer(line, s)))
    assert np.linalg.norm(exact[0] - exact[2]) > 0.2
    assert np.linalg.norm(exact[1] - exact[1].swapaxes(-1, -2)) > 0.02
    errors = []
    for order in [1, 2, 3, 4]:
        model = reduce_leg(line, order)
        A, B, D = tensor_admittance(model, s)
        errors.append(np.linalg.norm(np.array([A, B, D]) - exact) / np.linalg.norm(exact))
        Y = np.block([[A, B], [B.swapaxes(-2, -1), D]])
        K = model["K"]
        Y0 = np.block([[K, -K], [-K, K]]) / s
        assert np.linalg.eigvalsh((Y - Y0).real).min() > 0
        assert model["tau2"].shape == (1, 4 * order)
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 1e-10
    reverse = {k: x[:, ::-1] for k, x in line.items()}
    a, b, d = tensor_admittance(reduce_leg(reverse, 4), s)
    np.testing.assert_allclose(a, D, atol=1e-11)
    np.testing.assert_allclose(b, B.swapaxes(-2, -1), atol=1e-11)
    np.testing.assert_allclose(d, A, atol=1e-11)


def test_coordinate_and_partition_invariance():
    """Split cells off center and change the covariant coordinates."""
    line = _layers()
    P = np.array([[1.4, -0.24], [0.15, 0.74]])
    W = np.linalg.inv(P)
    updated = dict(L=W @ line["L"] @ W.T, C=P.T @ line["C"] @ P, dt=line["dt"])
    split = {
        k: np.stack((0.28 * v, 0.72 * v), axis=2).reshape(1, 6, *v.shape[2:])
        for k, v in updated.items()
    }
    s = 0.075 + 0.86j
    for order in [1, 2, 4]:
        # Subdivision invariance applies even before convergence.
        Y = np.array(tensor_admittance(reduce_leg(line, order), s))
        y = np.array(tensor_admittance(reduce_leg(split, order), s))
        np.testing.assert_allclose(y, P.T @ Y @ P, atol=1e-10)


def test_finite_history():
    """Reject ambiguous reduction orders and undamped poles."""
    line = _layers()
    with pytest.raises(ValueError, match="positive integer"):
        reduce_leg(line, 0)
    with pytest.raises(ValueError, match="frequency"):
        tensor_admittance(reduce_leg(line, 2), 1j)
