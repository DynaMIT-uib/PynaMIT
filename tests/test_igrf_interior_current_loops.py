"""Independent finite-area Ampere check on a tilted dipole."""

import numpy as np
import pytest
from scipy.special import roots_legendre
from scripts.tools import observe_interior_current_loops as loops

from tests.test_igrf_field_line_geometry import AXIS, TILT, exact_dipole_map


def dipole_sphere(mu, v, sign):
    """Return a unit direction and its two analytic tangents."""
    eq = np.column_stack((np.cos(v), np.sin(v), -np.tan(TILT) * np.cos(v)))
    eqv = np.column_stack((-np.sin(v), np.cos(v), np.tan(TILT) * np.sin(v)))
    length = np.linalg.norm(eq, axis=-1, keepdims=True)
    eq = eq / length
    eqv = (eqv - eq * np.sum(eq * eqv, axis=-1, keepdims=True)) / length
    s = np.sqrt(1 - mu**2)[:, None]
    return s * eq + sign * mu[:, None] * AXIS, -mu[:, None] / s * eq + sign * AXIS, s * eqv


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("bounds", [[1.425, 1.4875], [1.4875, 1.5125], [1.5125, 1.575]])
def test_closed_circulation_matches_exact_area_curl(monkeypatch, leg, bounds):
    """Compare a perimeter with an independent surface integral."""
    monkeypatch.setattr(loops, "tube_jacobian", exact_dipole_map)
    geo = {reg: dict(region=reg) for reg in ("closed", "cap")}
    r, vb, g = 1.27, [0.62, 0.81], np.array([0.9, -0.4, 0.7])
    x, dl, labels, weight = loops.shell_contour(geo, r, leg, bounds, vb, np.linspace(0, 1, 18), 12)
    np.testing.assert_allclose(dl.sum(0), 0, atol=1e-13)
    sign = 1 - 2 * leg
    u = np.array([entry[2] for entry in labels])
    v = np.array([entry[3] for entry in labels])
    mu = np.sqrt(1 - r / u)
    n, emu, ev = dipole_sphere(mu, v, sign)
    np.testing.assert_allclose(x, r * n, atol=1e-13)
    # psi = g.x. Its toroidal field is g cross n.
    du_da = np.empty_like(u)
    cap = u > loops.OUTER
    du_da[cap] = 2 * u[cap] * np.sqrt(u[cap] / loops.OUTER - 1)
    du_da[~cap] = 2 * np.sqrt((u[~cap] - loops.INNER) * (loops.OUTER - u[~cap]))
    psi_a = r * (emu @ g) * r / (2 * u**2 * mu) * du_da
    psi_v = r * (ev @ g)
    actual = np.sum(weight * np.column_stack((psi_a, psi_v)))
    np.testing.assert_allclose(actual, np.sum(np.cross(g, n) * dl), atol=2e-13)
    # Radial curl is 2g.n/r. Integrate over the actual sphere in mu,v,
    # without using the field-line charts or the magnetic line integral.
    z, w = roots_legendre(24)
    ml, mh = np.sqrt(1 - r / np.array(bounds))
    mm, vv = np.meshgrid(
        (ml + mh + (mh - ml) * z) / 2, (sum(vb) + np.diff(vb) * z) / 2, indexing="ij"
    )
    n, emu, ev = dipole_sphere(mm.ravel(), vv.ravel(), sign)
    darea = r * r * np.sum(n * np.cross(emu, ev), axis=-1)
    exact = (
        np.dot(np.outer(w, w).ravel(), 2 / r * (n @ g) * darea)
        * (mh - ml)
        * np.diff(vb).item()
        / 4
    )
    np.testing.assert_allclose(actual, exact, rtol=5e-12, atol=3e-14)
