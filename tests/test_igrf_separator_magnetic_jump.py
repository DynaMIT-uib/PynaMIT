"""Independent dipole limits of the three-component separator test."""

import numpy as np
import pytest
from kompe import SHBasis
from scipy.special import eval_legendre
from scripts.tools import observe_separator_magnetic_jump as observer
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry

from tests.test_igrf_current_projection import dipole


@pytest.fixture(scope="module")
def chart():
    """Trace a dipole with the same chart format as the IGRF."""
    return prepare_tube_geometry(dipole, "cap", degree=6, along_degree=16, longitudes=12)


def test_trace_normal_and_current_from_exact_dipole_apex_label():
    """The full grad u is not the normal within the sampling sphere."""
    r, v, d = np.array([1.12, 1.45]), [0.7, 4.6], np.array([0.04, 0.01])
    coarse = observer.separator_probes(dipole, r, v, d, step=5e-5)
    p = observer.separator_probes(dipole, r, v, d, step=1.25e-5)
    x = p["center"]
    radius = np.linalg.norm(x, axis=-1)
    rho2 = (x[..., :2] ** 2).sum(-1)
    rho = x.copy()
    rho[..., 2] = 0
    # u=r^3/rho^2 on a dipole line.
    grad = (3 * radius / rho2)[..., None] * x - (2 * radius**3 / rho2**2)[..., None] * rho
    assert np.linalg.norm(p["grad_u"] - grad) < 0.07 * np.linalg.norm(coarse["grad_u"] - grad)
    np.testing.assert_allclose(p["grad_u"], grad, atol=2e-8, rtol=4e-8)
    K = dipole(x)[0] / np.linalg.norm(grad, axis=-1, keepdims=True)
    np.testing.assert_allclose(np.cross(p["normal"], p["required_full"]), K, atol=3e-9, rtol=4e-8)
    points = p["points"]
    u = np.linalg.norm(points, axis=-1) ** 3 / np.sum(points[..., :2] ** 2, axis=-1)
    assert np.all(u[..., 0] < observer.OUTER) and np.all(u[..., 1] > observer.OUTER)
    chord = np.linalg.norm(points[..., 1, :] - points[..., 0, :], axis=-1)
    expected = 2 * r[:, None] * np.sin(d / r[:, None])
    np.testing.assert_allclose(
        chord, np.broadcast_to(expected[:, None, None], chord.shape), atol=5e-15
    )


def test_native_sheet_gives_piecewise_field_on_both_sides(chart):
    """Compare fields at finite widths, not just their limiting jump."""
    r, v = 1.27, 0.7
    p = observer.separator_probes(dipole, [r], [v], np.array([0.055, 0.018, 0.008]), step=5e-5)
    x = p["points"].reshape(-1, 3)
    b = observer.native_sheet_field(chart, r, v, x, 0, (72, 256))[:, :, :, :, 0].sum(axis=-1)
    rho2 = np.sum(x[:, :2] ** 2, axis=-1)
    inside = r**3 / rho2 < observer.OUTER
    exact = np.column_stack((-x[:, 1], x[:, 0], np.zeros_like(rho2)))
    exact *= (inside / (rho2 * observer.OUTER**2))[:, None]
    # Axisymmetric meridional FACs have no poloidal field.
    np.testing.assert_allclose(b[:, :2], 0, atol=2e-9)
    np.testing.assert_allclose(b[:, 2], exact, atol=3e-9)


def test_matched_sheet_harmonics_include_radial_current_from_each_leg(chart):
    """Project the two dipole rings using analytic Legendre values."""
    pytest.importorskip("ducc0")
    R = observer.OUTER
    rs = np.array([1.12, 1.27, 1.45])
    b = SHBasis(6, 6, legendre_method="scipy")
    loads = np.array([[[1.0, 0.7]], [[1.0, -0.4]]])
    modes = observer.finite_sheet_modes(
        {"cap": chart}, b, loads, rs, dict(radial_order=28, longitudes=64, green_order=48)
    )
    ell = np.asarray(b.n)
    c = np.sqrt(1 - rs / R)[:, None]
    expected = (
        eval_legendre(ell, c)[..., None] * loads[0, 0]
        - eval_legendre(ell, -c)[..., None] * loads[1, 0]
    )
    expected *= (-(2 * ell + 1) / (2 * ell * (ell + 1) * R**2 * rs[:, None]))[..., None]
    expected[:, np.asarray(b.m) != 0] = 0
    np.testing.assert_allclose(modes[:, :2], 0, atol=1e-10)
    np.testing.assert_allclose(modes[:, 2], expected, atol=5e-10)
    p = observer.separator_probes(dipole, rs, [0.7], np.array([0.02, 0.01]), step=5e-5)
    modes.fill(0)
    # Y10 n + grad(Y10) is the uniform Cartesian field e_z.
    modes[:, :2, (ell == 1) & (np.asarray(b.m) == 0)] = 1
    np.testing.assert_allclose(observer.field_differences(p["points"], b, modes), 0, atol=8e-15)
