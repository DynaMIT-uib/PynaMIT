"""Independent physical and geometric checks on the Dong force audit."""

import numpy as np
import pytest
from experiments.gap_native import mage_lateral_budget as budget
from experiments.gap_native.mage_return import interval_kernel
from scipy.constants import mu_0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_labels_and_dipole_tangency():
    """W stays constant along either leg of an undisturbed tube."""
    x = np.array([[1.7, 1.4, 1.3], [2.8, -0.5, -0.55], [-2.0, -2.4, 0.9]])
    r = np.linalg.norm(x, axis=1)
    b = 3 * x[:, 2, None] * x / r[:, None] ** 2 - [0, 0, 1]
    W, G = budget.dipole_modes(x, 1, (2.25, 4.5))
    np.testing.assert_allclose(np.sum(b[:, None] * G, axis=2), 0, atol=2e-15)
    assert np.linalg.norm(W) > 0.5
    for k, dx in enumerate(1e-6 * np.eye(3)):
        lo, _ = budget.dipole_modes(x - dx, 1, (2.25, 4.5))
        hi, _ = budget.dipole_modes(x + dx, 1, (2.25, 4.5))
        np.testing.assert_allclose(G[:, :, k], (hi - lo) / 2e-6, atol=3e-9)


def test_transverse_momentum():
    """Recover forces and preserve the field-parallel current."""
    rng = np.random.default_rng(25)
    b, J, p, u, a = rng.normal(size=(5, 32, 3))
    rho = rng.uniform(0.1, 3, (32,))
    speed = 1000.0
    current, along, pressure, adv, local, boris = np.moveaxis(
        budget.currents(b, J, p, rho, u, a, speed), -1, 0
    )
    np.testing.assert_allclose(np.sum((current - along) * b, axis=1), 0, atol=2e-15)
    np.testing.assert_allclose(np.cross(along, b), 0, atol=1e-15)
    force = p + rho[:, None] * (u + a) + a * np.sum(b * b, axis=1)[:, None] / (mu_0 * speed**2)
    force -= b * (np.sum(force * b, axis=1) / np.sum(b * b, axis=1))[:, None]
    np.testing.assert_allclose(np.cross(pressure + adv + local + boris, b), force, atol=3e-15)


def test_stokes_and_volume_sign():
    """J = curl(0,0,x y²) matches face and volume moments."""
    # Spherical cells about x. Three distinct quadratures should
    # converge to the same signed current through the inner boundary.
    errors = []
    for n in (16, 32, 64):
        r = np.linspace(2, 4.6, n + 1)
        theta = np.linspace(0, np.pi, 2 * n + 1)
        xy = r[:, None, None] * np.stack((np.cos(theta), np.sin(theta)), axis=-1)
        phi = (np.arange(4 * n) + 0.5) * 2 * np.pi / (4 * n)
        c, s = np.cos(phi), np.sin(phi)
        R, T = np.meshgrid((r[:-1] + r[1:]) / 2, (theta[:-1] + theta[1:]) / 2, indexing="ij")
        x = (R * np.cos(T))[..., None]
        t = (R * np.sin(T))[..., None]
        xyz = np.stack(np.broadcast_arrays(x, t * c, t * s), axis=-1)
        dvol = R**2 * np.sin(T) * np.diff(r)[0] * np.diff(theta)[0] * np.diff(phi)[0]
        grid = 1, None, xy, xyz, None, dvol, c, s
        _, cap, stokes, rows, volume = budget.weights(grid, 0, (2.25, 4.5))
        a, b = ((xy[0, :-1] + xy[0, 1:]) / 2).T
        normal = np.stack(np.broadcast_arrays(a[:, None], b[:, None] * c, b[:, None] * s), axis=-1)

        def J(xyz):
            x, y, z = xyz.T
            return np.stack((2 * x * y, -(y**2), 0 * z), axis=-1)

        x, y, z = normal.reshape(-1, 3).T
        B = np.stack((0 * z, 0 * z, x * y * y), axis=-1) * mu_0
        flux = cap @ J(normal.reshape(-1, 3)).ravel()
        expected = stokes @ B.ravel()
        side = volume @ J(xyz.reshape(-1, 3)[rows]).ravel()
        assert np.linalg.norm(flux) > 0.5
        errors.append(np.linalg.norm([side - flux, expected - flux]) / np.linalg.norm(flux))
    assert errors[-1] < 0.005 and errors[-1] < errors[0] / 5


def test_batched_wave_kernel_and_forecast():
    """The vectorized path history preserves every return lag."""
    t = np.linspace(0, [14.0, 27.0, 48.0], 129).T
    Y = 1 + np.sin(t / 7.0) ** 2
    result = budget.kernels(t, Y, 8, 21)
    _, layers = budget.sections(t, Y, 8)
    for i in range(3):
        reference = interval_kernel(t[i, -1], layers[i], Y[i, [0, -1]], 10, 21)
        np.testing.assert_allclose(result[:, i], reference, atol=1e-14)
    e = np.zeros((60, 3, 2))
    e[4, 0, 0] = 1
    A = budget.respond(t, np.ones_like(Y), np.eye(3), e, e, 8, 21)
    np.testing.assert_allclose(A[4, 0, 0], -1, atol=1e-14)
    np.testing.assert_allclose(A[5:7, 0, 2], [0.6, 0.4], atol=1e-14)
    np.testing.assert_allclose(A[..., 2], A[..., 4], atol=1e-14)
    np.testing.assert_allclose(A[..., 1], 0, atol=1e-14)
