"""Independent data and signs for the manufactured lower closure."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import boundary_electric

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def manufactured(monkeypatch):
    """Import only the audit equations, without running its CLI."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    return runpy.run_path(str(path / "manufactured_closure.py"))


def sphere_table(a, v):
    """Use an ordinary spherical chart, independent of tube fitting."""
    a, v = np.broadcast_arrays(a, v)
    s, c, sv, cv = np.sin(a), np.cos(a), np.sin(v), np.cos(v)
    n = np.column_stack((s * cv, s * sv, c))
    ja = INNER * np.column_stack((c * cv, c * sv, -s))
    jv = INNER * np.column_stack((-s * sv, s * cv, np.zeros_like(a)))
    return dict(
        points=INNER * n,
        labels=np.column_stack((a, v, np.ones_like(a))),
        surface_jacobian=np.stack((ja, jv), axis=1),
        region=np.zeros(len(a), dtype=int),
        leg=np.zeros(len(a), dtype=int),
    )


@pytest.mark.parametrize(("region", "leg", "case"), [(0, 0, 1), (1, 1, 2)])
def test_manufactured_current_has_the_independently_differentiated_scalar(
    manufactured, region, leg, case
):
    """Check reciprocal tangents, derivatives and current sign."""
    a, v = np.array([0.2, 0.8, 1.3]), np.array([0.7, 2.1, 4.0])
    table = sphere_table(a, v)
    table["region"][:] = region
    table["leg"][:] = leg
    current = manufactured["manufactured_fields"](table)[0][..., case]
    n = table["points"] / INNER
    gradient = -np.cross(n, current)

    def scalar(a, v):
        s = np.sin(a)
        mu = s * np.sqrt(OUTER / (INNER + (OUTER - INNER) * s**2))
        radial = 16 * mu**2 * (1 - mu) ** 2 if case == 1 else 32 * s**4 * (1 - s) * np.cos(a)
        return INNER * radial * np.cos(v)

    step = 1e-5
    for coordinate in range(2):
        da, dv = step * np.eye(2)[coordinate]
        derivative = (scalar(a + da, v + dv) - scalar(a - da, v - dv)) / (2 * step)
        np.testing.assert_allclose(
            np.sum(gradient * table["surface_jacobian"][:, coordinate], axis=1),
            derivative,
            rtol=2e-8,
            atol=1e-9,
        )
    np.testing.assert_allclose(np.sum(n * current, axis=1), 0, atol=1e-15)


def test_manufactured_tensor_is_ideal_and_has_the_documented_hall_sign(manufactured):
    """Independent Cartesian tensor agrees with the sheet law."""
    table = sphere_table(np.array([0.3, 0.9, np.pi / 2, 2.2]), 0.7)
    points = table["points"]
    K = manufactured["manufactured_fields"](table)[0]
    R = manufactured["resistance"](dipole, points)
    E = np.einsum("pcd,pdk->pck", R, K)
    expected = boundary_electric(dipole, points, K, sheet_current=K)[1]
    np.testing.assert_allclose(E, expected, rtol=2e-14, atol=1e-17)
    np.testing.assert_allclose(np.einsum("pc,pck->pk", dipole(points)[0], E), 0, atol=1e-16)
    assert np.all(np.einsum("pck,pck->pk", K, E) >= -1e-17)


def test_closed_surface_gradient_identity_has_zero_work(manufactured):
    """Check analytic fields against closed-surface integration."""
    z, w = roots_legendre(16)
    phi = np.arange(32) * 2 * np.pi / 32
    a, v = np.broadcast_arrays(np.arccos(z)[:, None], phi[None])
    table = sphere_table(a.ravel(), v.ravel())
    K, gradients = manufactured["manufactured_fields"](table)
    weights = np.repeat(w, len(phi)) * INNER**2 * 2 * np.pi / len(phi)
    work = np.einsum("pc,pck,p->k", K[..., 0], gradients, weights)
    np.testing.assert_allclose(work, 0, atol=2e-14)


def test_lower_principal_part_degenerates_only_at_magnetic_equator():
    """Hall changes the equation, not its principal ellipticity."""
    bx, by, c, P, H = sp.symbols("b_x b_y c eta_P eta_H", real=True)
    b = sp.Matrix([bx, by])
    rotation = sp.Matrix([[0, -1], [1, 0]])
    R = P * (sp.eye(2) - b * b.T) - H * c * rotation
    principal = rotation.T * R * rotation
    symmetric = sp.simplify((principal + principal.T) / 2)
    # b is a unit 3-vector: |b_t|^2+c^2=1. The symmetric principal
    # eigenvalues are eta_P and eta_P*c^2, not a division by c.
    assert sp.expand(symmetric.trace() - P * (2 - bx**2 - by**2)) == 0
    assert sp.expand(symmetric.det()) == sp.expand(P**2 * (1 - bx**2 - by**2))
    assert not symmetric.has(H)


def test_steady_elliptic_principal_part_excludes_a_leading_closed_log():
    """Conditional local regularity, not a proof of junction smoothness.

    A common voltage x**2*log(x)*c(y) gives a logarithmic FAC.
    Smooth closed-region loads have no logarithmic forcing. Positive
    normal principal coefficients from the two legs add, not cancel.
    This does not exclude dynamic logs or singular boundary traces.
    """
    x = sp.symbols("x", positive=True)
    y = sp.symbols("y", real=True)
    aN, aS, bN, bS = sp.symbols("a_N a_S b_N b_S", positive=True)
    hall = sp.symbols("hall", real=True)
    c = sp.Function("c")(y)
    phi = x**2 * sp.log(x) * c
    A = sp.Matrix([[aN + aS, hall], [-hall, bN + bS]])
    flux = A * sp.Matrix([phi.diff(x), phi.diff(y)])
    residual = flux[0].diff(x) + flux[1].diff(y)
    assert sp.simplify(sp.limit(residual / sp.log(x), x, 0, dir="+") - 2 * (aN + aS) * c) == 0
    assert not sp.simplify(residual).has(hall)


def test_two_boundary_potential_correction_is_not_overdetermined():
    """Compatible current traces admit independent scalar corrections.

    This checks the conditional reconstruction in igrf_validation.rst,
    not existence of the degenerate voltage solution or FAC accuracy.
    Radii are measured in ionospheric radii; s is the outer radius.
    """
    ell = sp.symbols("ell", integer=True, positive=True)
    r, s, mu0 = sp.symbols("r s mu0", positive=True)
    chi, zeta = sp.symbols("chi zeta", real=True)
    D = -mu0 * ell * chi / (2 * ell + 1)
    A = s ** (-ell) * (mu0 * zeta - D * s ** (-ell - 1))
    C = A - (ell + 1) * D / ell
    gap = A * r**ell + D * r ** (-ell - 1)
    below = C * r**ell
    for potential in (gap, below):
        laplacian = potential.diff(r, 2) + 2 * potential.diff(r) / r
        assert sp.simplify(laplacian - ell * (ell + 1) * potential / r**2) == 0
    assert sp.simplify((gap - below).subs(r, 1) + mu0 * chi) == 0
    assert sp.simplify((gap.diff(r) - below.diff(r)).subs(r, 1)) == 0
    assert sp.simplify(gap.subs(r, s) - mu0 * zeta) == 0
    conditions = sp.Matrix([[1, 1, -1], [ell, -ell - 1, -ell], [s**ell, s ** (-ell - 1), 0]])
    assert sp.simplify(conditions.det() + (2 * ell + 1) * s**ell) == 0


def test_curved_force_free_sheet_can_evolve_with_ideal_faraday():
    """Manufacture the gap independently of any boundary discretization.

    B0=e_z, b=F(t)*e_z cross grad(psi), E=-z*F'(t)*grad(psi).
    Every transverse psi gives divergence-free b, force-free current,
    ideal E, Faraday, and local magnetic-energy conservation. The
    choice psi=abs(x-k*y^2) gives a genuinely curved stationary sheet.
    This is a gap consistency test, not a solution of the IGRF loads.
    """
    x, y, z, time, k = sp.symbols("x y z time k", real=True)
    psi = sp.Function("psi")(x, y)
    F = sp.Function("F")(time)
    background = sp.Matrix([0, 0, 1])
    gradient = sp.Matrix([psi.diff(x), psi.diff(y), 0])
    magnetic = F * background.cross(gradient)
    electric = -z * F.diff(time) * gradient

    def curl(value):
        coordinates = (x, y, z)
        return sp.Matrix(
            [
                value[(i + 2) % 3].diff(coordinates[(i + 1) % 3])
                - value[(i + 1) % 3].diff(coordinates[(i + 2) % 3])
                for i in range(3)
            ]
        )

    current = curl(magnetic)
    assert sum(magnetic[i].diff(q) for i, q in enumerate((x, y, z))) == 0
    assert sp.simplify(current - F * (psi.diff(x, 2) + psi.diff(y, 2)) * background) == sp.zeros(
        3, 1
    )
    assert current.diff(z) == sp.zeros(3, 1)
    assert electric.dot(background) == 0
    assert magnetic.diff(time) + curl(electric) == sp.zeros(3, 1)
    flux = electric.cross(magnetic)
    assert (
        sp.simplify(
            magnetic.dot(magnetic.diff(time))
            + sum(flux[i].diff(q) for i, q in enumerate((x, y, z)))
        )
        == 0
    )
    # For psi=abs(s), grad(psi)=sign(s)*grad(s). Its electric jump
    # is normal to the curved sheet, so there is no delta curl(E).
    s = x - k * y**2
    normal = sp.Matrix([s.diff(x), s.diff(y), 0])
    electric_jump = -2 * z * F.diff(time) * normal
    magnetic_jump = 2 * F * background.cross(normal)
    assert normal.cross(electric_jump) == sp.zeros(3, 1)
    assert sp.simplify(
        normal.cross(magnetic_jump) - 2 * F * normal.dot(normal) * background
    ) == sp.zeros(3, 1)
