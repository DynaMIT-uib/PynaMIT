"""Independent field traces and causal split-return propagation."""

import numpy as np
import pytest
from experiments.gap_native.fast_exterior import fast_jump, separate_return
from experiments.gap_native.mage_validation import (
    STEP,
    fast_kernel,
    projection,
    split_return,
    synthesis,
    vacuum_trace,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_oblique_shell_vacuum_subtraction():
    """An exterior dipole needs no jump on an aspherical surface."""
    rng = np.random.default_rng(1458)
    er = rng.normal(size=(60, 3))
    er /= np.linalg.norm(er, axis=1, keepdims=True)
    normal = er + 0.06 * rng.normal(size=er.shape)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    r = 1 + 0.04 * er[:, 0]
    m = np.array([0.1, -0.4, 0.8])
    vacuum = (3 * er * (er @ m)[:, None] - m) / r[:, None] ** 3
    residual = np.cross(normal, [2.0, 3.0, -1.0])
    t = np.linspace(-1, 1, 360)[:, None, None]
    db = t * vacuum + residual
    basis = np.cross(normal[:, None], np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    mesh = dict(
        xyz=r[:, None] * er,
        normal=normal,
        basis=basis,
        db=db,
        area=r**2,
        bn=np.sum(db * normal, axis=-1),
    )
    jump, error = vacuum_trace(mesh, 2)
    assert error < 1e-12
    expected = np.sum(basis * residual[:, None], axis=-1)
    np.testing.assert_allclose(jump, np.broadcast_to(expected[..., None], jump.shape), atol=2e-13)


def test_fast_step_transform():
    """Recover the radiation coefficient as the cadence shrinks."""
    s = 0.001 + 0.002j
    omega = np.array([[0.0009, 0.0015], [0.002, 0.003]])
    y = fast_jump(s, omega)
    exact = (1 - y) / (1 + y)
    sample = fast_kernel(omega, 3000)
    estimate = np.einsum("t,tij->ij", np.exp(-s * STEP * np.arange(len(sample))), sample)
    np.testing.assert_allclose(estimate, exact, rtol=5e-5)


def test_delayed_admittance_and_no_leakage():
    """Match the independently condensed continuous shear operator."""
    rng = np.random.default_rng(335)
    n, rank = 7, 3
    t = np.arange(1, n + 1) * STEP
    s = 0.025 + 0.012j
    U = np.stack(
        [np.linalg.qr(rng.normal(size=(n * 2, rank)))[0].reshape(n, 2, rank) for _ in range(2)],
        axis=1,
    )
    omega = rng.uniform(0.02, 0.13, (2, rank))
    a = rng.normal(size=(n, 2, 2))
    a -= synthesis(U, projection(U, a))
    launch = np.zeros((240, *a.shape))
    launch[0] = a
    b = split_return(launch, t, U, omega)
    measured = np.einsum("t,tnec->nec", np.exp(-s * STEP * np.arange(len(launch))), b)
    d = np.exp(-s * t)[:, None, None]
    initial = np.moveaxis(a[..., None], 1, 0)
    channels = [(U[:, j], omega[j]) for j in range(2)]
    reflection = np.zeros((2, n, 2, 2))
    expected = separate_return(channels, s, np.ones(n), d, initial, reflection, d * initial[::-1])
    np.testing.assert_allclose(measured, np.stack(expected, axis=1)[..., 0], atol=3e-14)
    # Later observations cannot alter the prediction at t or earlier.
    launch[40:] = rng.normal(size=launch[40:].shape)
    np.testing.assert_allclose(split_return(launch, t, U, omega)[:41], b[:41], atol=2e-14)
    with pytest.raises(ValueError, match="cadence"):
        split_return(launch, t / 2, U, omega)
