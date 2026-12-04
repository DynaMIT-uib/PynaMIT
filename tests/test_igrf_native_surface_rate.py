"""Check the native surface-rate inverse on a physical sphere."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.sparse import csr_array
from scipy.special import roots_legendre

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize(("upper", "radius"), [(False, 1.02), (True, 1.5)])
def test_separated_inverse_recovers_all_nonconstant_phases_on_a_round_sphere(upper, radius):
    """Use independent sphere eigenmodes and the forward energy."""
    from scripts.tools.solve_native_surface_rate import separated_self_response

    # Nonuniform meridional hats, with two regular poles. Use ordinary
    # value and gradient quadrature for the independent weak forms.
    edges = np.pi * np.array([0, 0.04, 0.15, 0.32, 0.53, 0.72, 0.92, 1.0])
    z, w = roots_legendre(12)
    h = np.diff(edges)
    theta = (edges[:-1, None] + h[:, None] * (1 + z) / 2).ravel()
    wt = (h[:, None] * w / 2).ravel()
    v = 2 * np.pi * np.arange(24) / 24
    m = 2
    n, width = len(edges), 2 * m + 1
    V = np.column_stack((np.ones_like(v), np.cos(v), np.cos(2 * v), np.sin(v), np.sin(2 * v)))
    Vp = np.column_stack(
        (np.zeros_like(v), -np.sin(v), -2 * np.sin(2 * v), np.cos(v), 2 * np.cos(2 * v))
    )
    B, D = np.zeros((len(theta), n)), np.zeros((len(theta), n))
    for j, dh in enumerate(h):
        rows = slice(j * len(z), (j + 1) * len(z))
        B[rows, j] = (1 - z) / 2
        B[rows, j + 1] = (1 + z) / 2
        D[rows, j], D[rows, j + 1] = -1 / dh, 1 / dh
    da = wt[:, None] * np.sin(theta[:, None]) * np.ones_like(v) * 2 * np.pi / len(v)
    dual = np.zeros((*da.shape, 2, 3))
    dual[..., 0, 0] = 1 / radius
    dual[..., 1, 1] = 1 / (radius * np.sin(theta[:, None]))
    fixed = np.r_[np.arange(width), np.arange((n - 1) * width + 1, n * width)]
    form = SimpleNamespace(
        shape=(n, width),
        fixed=fixed,
        degree=1,
        B=csr_array(B),
        Bq=csr_array(D),
        weights=radius**2 * da,
        dual=dual,
    )
    free = np.setdiff1d(np.arange(n * width), fixed)
    # Keep the constant in the spectral definition, then fix the
    # plotted scalar's gauge only after forming its physical work.
    all_modes = np.sort(np.r_[0, free])

    def samples(radial, phase):
        return np.einsum("qi,vj->qvij", radial, phase).reshape(da.size, n * width)[:, all_modes]

    values, dt, dv = samples(B, V), samples(D, V), samples(B, Vp)
    dv /= np.broadcast_to(np.sin(theta[:, None]), da.shape).reshape(-1, 1)
    weight = da.reshape(-1, 1)
    M = values.T @ (weight * values)
    K = dt.T @ (weight * dt) + dv.T @ (weight * dv)
    lam, Z = eigh(K, M)
    assert abs(lam[0]) < 1e-11 and lam[1] > 0
    ell = (np.sqrt(1 + 4 * lam[1:]) - 1) / 2
    forward = radius * (ell if upper else lam[1:] / (2 * ell + 1))
    coef = np.r_[0, np.random.default_rng(445).normal(size=len(free))]
    charge = (M @ Z[:, 1:]) @ (forward * (Z[:, 1:].T @ (M @ coef)))
    got = separated_self_response(form, radius, charge[1:], upper=upper, order=160)
    np.testing.assert_allclose(got, coef[1:], rtol=2e-10, atol=2e-11)
