"""Independent triangular harmonic synthesis of station kernels."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import RI, _axes
from experiments.gap_native.sc_earth import RE, SPHERE
from experiments.gap_native.sc_ground import ground_rows
from experiments.gap_native.sc_station import receiver, station_rows
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from pynamit.simulation.electrodynamics.gap_volume import _basis_values

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("latitude", [-11.92, 67.0])
def test_reciprocal_rows(latitude):
    """Compare every degree for both primary and reflected fields."""
    coords = np.array([latitude, -76.87, 525.0])
    angle = 28.0
    point, direction = receiver(coords, angle)
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    degree = 16
    basis = SHBasis(degree, degree)
    n = np.asarray(basis.n)
    rng = np.random.default_rng(124)
    unit = rng.normal(size=(9, 4, 3))
    unit[0, 0] = point
    unit[1, 0] = -point
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    theta, phi, axes = _axes(unit)
    grid = SphericalGrid(theta=theta.ravel(), phi=phi.ravel())
    y, dy = _basis_values(basis, grid)
    field = rng.normal(size=(9, 4, 3, 2))
    r = 1 + rng.random((9, 4))
    h = (axes @ field).reshape(-1, 3, 2)
    grad = np.concatenate((-(n + 1) * y[None], dy))
    line = np.einsum("ijn,jik->njk", grad, h)
    line *= (r.ravel()[None, :, None] ** (-n[:, None, None] - 2)) / (4 * np.pi)
    line = line.reshape(len(n), 9, 4, 2).sum(axis=2)
    sheet = (n + 1)[:, None] * y.T / (4 * np.pi)
    direct, _ = ground_rows(coords[:, None], degree=degree)
    image, _ = ground_rows(coords[:, None], SPHERE, degree=degree)
    scale = -1e9 * MU0 / RI * n * (RE / RI) ** (n - 1)
    row = np.stack([d @ direct[0], d @ (image[0] - direct[0])]) * scale
    for source, args in [(sheet, {}), (line, dict(line=(r, field)))]:
        result = np.array(list(station_rows(point, direction, degree, unit, **args)))
        for i in range(degree):
            use = n == i + 1
            ref = row[:, use] @ source[use].reshape(use.sum(), -1)
            np.testing.assert_allclose(result[i].reshape(2, -1), ref, atol=1e-13, rtol=1e-11)


def test_direct_green_limit():
    """The primary sum gives the free-space Cartesian dipole field."""
    from experiments.gap_native.surface_modes import curl_kernel

    p, direction = receiver([-11.92, -76.87, 525.0], -1.0)
    rng = np.random.default_rng(8342)
    unit = rng.normal(size=(3, 4, 3))
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    h = rng.normal(size=(3, 4, 3, 2))
    r = 1.2 + rng.random((3, 4))
    for line in (None, (r, h)):
        if line is None:
            _, M = curl_kernel(p / RI, unit)
            # The sheet potential is minus the radial source derivative.
            field = -np.einsum("...ij,...j->...i", M, unit)
            target = field @ direction
        else:
            _, M = curl_kernel(p / RI, unit * r[..., None])
            target = np.einsum("i,rcij,rcjk->rk", direction, M, h)
        exact = 1e9 * MU0 / RI * target
        result = sum(a for a, b in station_rows(p, direction, 2200, unit, line=line))
        np.testing.assert_allclose(result, exact, rtol=2e-10, atol=5e-15)
