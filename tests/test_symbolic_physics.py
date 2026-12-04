"""Exact derivations, followed by independent numerical comparisons.

SymPy is test-only. Start from constitutive laws, scalar potentials and
Cartesian geometry, not expressions imported from production operators.
These checks verify algebra under stated assumptions, not the validity
of the thin-sheet/ideal-gap model or its spatial convergence.
"""

import numpy as np
import pytest
import sympy as sp
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module
from scipy.special import roots_legendre
from scripts.tools.check_current_potential import (
    current_potential_field_operator,
    current_potential_source,
)

from pynamit.simulation.electrodynamics.alfven import alfven_surface_admittance_operator
from pynamit.simulation.electrodynamics.field_line_induction import dipole_ribbon_quadrature
from pynamit.simulation.electrodynamics.gap_field import (
    gap_current_projection_operators,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    electric_field_from_weighted_winds,
    perpendicular_resistance_tensor,
)
from pynamit.simulation.electrodynamics.magnetic_boundary import (
    poloidal_potential_to_gridded_JS_operator,
)


def _assert_unit_vector_zero(expressions, components):
    """Reduce polynomial numerators using only b dot b = 1.

    Denominators in these tests are explicitly nonzero: positive
    conductivities, or a non-grazing normal component for the load.
    No numerical near-zero test is used as an algebraic proof.
    """
    unit_constraint = sum(value**2 for value in components) - 1
    for expression in expressions:
        numerator = sp.cancel(expression).as_numer_denom()[0]
        assert sp.rem(numerator, unit_constraint, *components) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_passive_impedance_forms_and_driven_normal_field_are_identical():
    """Derive the stable tensor and ideal normal field algebraically."""
    hx, hy, C = sp.symbols("hx hy C", real=True)
    mu0, speed = sp.symbols("mu0 speed", positive=True)
    gx, gy, ex, ey = sp.symbols("gx gy ex ey", real=True)
    n = sp.Matrix([0, 0, 1])
    tangent = sp.eye(3) - n * n.T
    g, drive = sp.Matrix([gx, gy, 0]), sp.Matrix([ex, ey, 0])
    for polarity in (-1, 1):  # C=abs(c)>0; c=polarity*C.
        h = sp.Matrix([hx, hy, polarity * C])
        t, w = h - h.dot(n) * n, n.cross(h)
        Z = mu0 * speed * (tangent - t * t.T / (1 + C))
        stable = mu0 * speed * (C * tangent + w * w.T / (1 + C))
        _assert_unit_vector_zero(Z - stable, (hx, hy, C))
        E_t = stable * g + drive
        E_n = -t.dot(E_t) / (polarity * C)
        expected = -mu0 * speed * polarity * t.dot(g) - t.dot(drive) / (polarity * C)
        _assert_unit_vector_zero([E_n - expected], (hx, hy, C))


def _gradient(scalar, coordinates):
    """Physical spherical gradient in (r, theta, phi), radians."""
    r, theta, phi = coordinates
    return sp.Matrix(
        [
            sp.diff(scalar, r),
            sp.diff(scalar, theta) / r,
            sp.diff(scalar, phi) / (r * sp.sin(theta)),
        ]
    )


def _curl(vector, coordinates):
    """Physical spherical curl, independent of Kompe operators."""
    r, theta, phi = coordinates
    vr, vt, vp = vector
    return sp.Matrix(
        [
            (sp.diff(sp.sin(theta) * vp, theta) - sp.diff(vt, phi)) / (r * sp.sin(theta)),
            (sp.diff(vr, phi) / sp.sin(theta) - sp.diff(r * vp, r)) / r,
            (sp.diff(r * vt, r) - sp.diff(vr, theta)) / r,
        ]
    )


def _divergence(vector, coordinates):
    """Physical spherical divergence, with derivatives per radian."""
    r, theta, phi = coordinates
    vr, vt, vp = vector
    return sp.diff(r**2 * vr, r) / r**2 + (
        sp.diff(sp.sin(theta) * vt, theta) + sp.diff(vp, phi)
    ) / (r * sp.sin(theta))


def test_shell_neumann_green_matches_source_and_both_boundaries():
    """Derive the radial inverse, including its source jump."""
    n = sp.symbols("n", integer=True, positive=True)
    r, t, U = sp.symbols("r t U", positive=True)
    c = n / (n + 1)
    u = r**n + c * r ** (-n - 1)
    v = U ** (-n) * r**n + c * U ** (n + 1) * r ** (-n - 1)
    W = -(2 * n + 1) * c * U ** (n + 1) * (1 - U ** (-2 * n - 1))
    identities = [
        sp.diff(u, r).subs(r, 1),
        sp.diff(v, r).subs(r, U),
        sp.diff(r**2 * sp.diff(u, r), r) - n * (n + 1) * u,
        sp.diff(r**2 * sp.diff(v, r), r) - n * (n + 1) * v,
        r**2 * (u * sp.diff(v, r) - sp.diff(u, r) * v) - W,
    ]
    below = u * v.subs(r, t) / W
    above = u.subs(r, t) * v / W
    # The untruncated angular Green kernel can instead use Kelvin
    # point/line images. Check its geometric reflection sum at r<t.
    q = U ** (-2 * n - 1)
    free = r**n / t ** (n + 1)
    outer_image = (n + 1) / n / U * (r * t / U**2) ** n
    inner_image = n / (n + 1) / (r * t) * (1 / (r * t)) ** n
    cross_image = 1 / (r * U) * (t / (r * U**2)) ** n
    image_sum = free + (outer_image + inner_image + q * free + cross_image) / (1 - q)
    identities.append(below + image_sum / (2 * n + 1))
    # The bounded product used numerically is the same Green kernel,
    # not an approximation of the radial inverse or its image series.
    factored = (
        (r / t) ** n
        / t
        * (1 + c * r ** (-2 * n - 1))
        * (1 + (t / U) ** (2 * n + 1) / c)
        / (-(2 * n + 1) * (1 - U ** (-2 * n - 1)))
    )
    identities.append(below - factored)
    identities.extend(
        [(above - below).subs(r, t), t**2 * (sp.diff(above, r) - sp.diff(below, r)).subs(r, t) - 1]
    )
    assert all(sp.simplify(value) == 0 for value in identities)


def test_nonaxisymmetric_dipole_current_and_ideal_electric_field_obey_every_volume_equation():
    """Exact algebra for the independent m=2 reconstruction benchmark.

    These spherical expressions hold off the axes, 0<theta<pi.
    The electric field tends to zero at the axes but has logarithmic
    derivatives there; no uniform smoothness assertion is imported.
    """
    r, M, mu0 = sp.symbols("r M mu0", positive=True)
    theta, phi, A, Adot = sp.symbols("theta phi A Adot", real=True)
    s, c = sp.sin(theta), sp.cos(theta)
    # tan(theta/2)=sin(theta)/(1+cos(theta)) on this domain. Use
    # one trigonometric angle so exact cancellation is explicit.
    D = sp.log(s / (1 + c)) + c
    b = (
        A
        / (2 * r**3)
        * sp.Matrix(
            [s**2 * sp.sin(2 * phi), -s * c * sp.sin(2 * phi), -s * c**2 * sp.cos(2 * phi)]
        )
    )
    E = (
        Adot
        / (2 * r**2)
        * sp.Matrix(
            [
                -(s**2) * D * sp.cos(2 * phi),
                2 * s * c * D * sp.cos(2 * phi),
                s * (c - 2 * D) * sp.sin(2 * phi),
            ]
        )
    )
    B0 = M / r**3 * sp.Matrix([2 * c, s, 0])
    alpha = A * s**2 * sp.cos(2 * phi) / (mu0 * M * r)
    coordinates = r, theta, phi
    identities = [
        _divergence(b, coordinates),
        *_curl(b, coordinates) - mu0 * alpha * B0,
        *_curl(E, coordinates) + b.diff(A) * Adot,
        E.dot(B0),
        _gradient(alpha, coordinates).dot(B0),
    ]
    assert all(sp.trigsimp(sp.simplify(value)) == 0 for value in identities)


def test_coupled_poloidal_and_current_potential_history_obeys_full_faraday():
    """A smooth two-state history closes the entire curved ideal gap.

    The numerical closure test supplies the derived sheet forcing and
    incoming characteristic. Check the fields here independently of
    its operator assembly, including the normal derivatives of E.
    """
    r, a, R, M, mu0 = sp.symbols("r a R M mu0", positive=True)
    theta, phi, q, beta, qdot, betadot = sp.symbols("theta phi q beta qdot betadot", real=True)
    sine, cosine = sp.sin(theta), sp.cos(theta)
    c = ((a / r) ** 3 - (a / R) ** 3) / (1 - (a / R) ** 3)
    b = sp.Matrix(
        [
            q * c * cosine,
            q * ((a / r) ** 3 / 2 + (a / R) ** 3) / (1 - (a / R) ** 3) * sine,
            beta * (a / r) ** 3 * sine**3 / 2,
        ]
    )
    E = sp.Matrix(
        [
            -betadot * a**3 / (2 * r**2) * sine**2 * cosine,
            betadot * a**3 / r**2 * sine * cosine**2,
            -qdot * r * c * sine / 2,
        ]
    )
    coordinates = r, theta, phi
    B0 = M / r**3 * sp.Matrix([2 * cosine, sine, 0])
    alpha = beta * a**3 / (mu0 * M * r) * sine**2
    bdot = b.diff(q) * qdot + b.diff(beta) * betadot
    identities = [
        *_curl(b, coordinates) - mu0 * alpha * B0,
        *_curl(E, coordinates) + bdot,
        _divergence(b, coordinates),
        E.dot(B0),
        _gradient(alpha, coordinates).dot(B0),
        sp.diff(r * E[1], r) - sp.diff(E[0], theta) + r * bdot[2],
        sp.diff(r * E[2], r) - sp.diff(E[0], phi) / sine - r * bdot[1],
        b[0].subs(r, a) - q * cosine,
        b[0].subs(r, R),
    ]
    voltage = betadot * a**3 / R * cosine**3 / 3
    identities.append(E[1].subs(r, R) + sp.diff(voltage, theta) / R)
    assert all(sp.trigsimp(sp.simplify(value)) == 0 for value in identities)


def test_full_conductivity_inverse_sheet_limit_and_hall_power():
    """Invert finite parallel conductivity before taking its limit."""
    xp = get_array_module()
    br, bt, bp = sp.symbols("b_r b_theta b_phi", real=True)
    b = sp.Matrix([br, bt, bp])
    SigmaP, SigmaH, Sigma_parallel = sp.symbols("Sigma_P Sigma_H Sigma_parallel", positive=True)
    P = sp.eye(3) - b * b.T
    b_cross = sp.Matrix.hstack(*(b.cross(sp.eye(3)[:, i]) for i in range(3)))
    conductivity = SigmaP * P + SigmaH * b_cross + Sigma_parallel * b * b.T
    resistance = (SigmaP * P - SigmaH * b_cross) / (
        SigmaP**2 + SigmaH**2
    ) + b * b.T / Sigma_parallel
    _assert_unit_vector_zero(conductivity * resistance - sp.eye(3), b)
    R = resistance.applyfunc(lambda value: sp.limit(value, Sigma_parallel, sp.oo))
    _assert_unit_vector_zero(b.T * R, b)
    J = sp.Matrix(sp.symbols("J_r J_theta J_phi", real=True))
    expected_power = SigmaP / (SigmaP**2 + SigmaH**2) * (J.dot(J) - J.dot(b) ** 2)
    assert sp.cancel(J.dot(R * J) - expected_power) == 0
    # The full forward map is finite at br=0; the horizontal inverse
    # genuinely degenerates there. Do not infer global invertibility.
    _assert_unit_vector_zero([R[1:, 1:].det() - br**2 / (SigmaP**2 + SigmaH**2)], b)

    directions = np.array([[2 / 3, 1 / 3, 2 / 3], [-2 / 3, 2 / 3, 1 / 3], [0, 0.6, 0.8]])
    expected = sp.lambdify((SigmaP, SigmaH, br, bt, bp), R, "numpy")(2, 3, *directions.T)
    etaP, etaH = conductance_to_resistance(2, 3)
    actual = perpendicular_resistance_tensor(etaP, etaH, xp.asarray(directions.T))
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-16)


def test_weighted_wind_source_and_equal_wind_limit():
    """The Hall source follows conductivity, not resistance, sign."""
    xp = get_array_module()
    br, bt, bp = sp.symbols("b_r b_theta b_phi", real=True)
    b = sp.Matrix([br, bt, bp])
    SigmaP, SigmaH, B = sp.symbols("Sigma_P Sigma_H B", positive=True)
    upt, upp, uht, uhp = sp.symbols("u_Ptheta u_Pphi u_Htheta u_Hphi", real=True)
    uP, uH = sp.Matrix([0, upt, upp]), sp.Matrix([0, uht, uhp])
    q = SigmaP * uP.cross(B * b) + SigmaH * b.cross(uH.cross(B * b))
    E = -(SigmaP * (q - b * b.dot(q)) + SigmaH * q.cross(b)) / (SigmaP**2 + SigmaH**2)
    _assert_unit_vector_zero(E.subs({uht: upt, uhp: upp}) + uP.cross(B * b), b)
    assert sp.expand(q.dot(b)) == 0
    directions = np.array([[2 / 3, 1 / 3, 2 / 3], [-2 / 3, 2 / 3, 1 / 3], [0, 0.6, 0.8]])
    exact = sp.lambdify((SigmaP, SigmaH, B, br, bt, bp, upt, upp, uht, uhp), E, "numpy")
    expected = exact(2, 3, 4e-5, *directions.T, 40, -15, -20, 30)[:, 0]
    etaP, etaH = conductance_to_resistance(2, 3)
    actual = electric_field_from_weighted_winds(
        SigmaP=2,
        SigmaH=3,
        u_p_theta=40,
        u_p_phi=-15,
        u_h_theta=-20,
        u_h_phi=30,
        magnetic_field=xp.asarray(4e-5 * directions.T),
        magnetic_unit_vector=xp.asarray(directions.T),
        etaP=etaP,
        etaH=etaH,
    )
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=3e-14, atol=1e-18)


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_scalar_magnetic_potentials_give_ampere_jump_and_faraday(degree):
    """Differentiate magnetic potentials and E on the sphere."""
    xp = get_array_module()
    r, a, mu0 = sp.symbols("r a mu0", positive=True)
    theta, phi, k, W = sp.symbols("theta phi k W", real=True)
    coordinates = r, theta, phi
    Y = sp.legendre(degree, sp.cos(theta))
    V_below = -a * (degree + 1) * k * (r / a) ** degree * Y
    V_above = a * degree * k * (a / r) ** (degree + 1) * Y
    below, above = -_gradient(V_below, coordinates), -_gradient(V_above, coordinates)
    for magnetic in (below, above):
        assert sp.trigsimp(sp.cancel(_divergence(magnetic, coordinates))) == 0
        assert _curl(magnetic, coordinates).applyfunc(sp.trigsimp) == sp.zeros(3, 1)
    radial = sp.Matrix([1, 0, 0])
    K = (radial.cross(above - below) / mu0).subs(r, a).applyfunc(sp.trigsimp)
    assert sp.trigsimp((above[0] - below[0]).subs(r, a)) == 0
    assert sp.trigsimp(above[0].subs(r, a) - degree * (degree + 1) * k * Y) == 0
    E = W * radial.cross(r * _gradient(Y, coordinates))
    qdot = -_curl(E, coordinates)[0].subs(r, a)
    assert sp.trigsimp(qdot - degree * (degree + 1) * W * Y / a) == 0

    grid = SphericalGrid(theta=[17, 54, 101, 155], phi=[0, 30, 150, 270])
    basis = SHBasis(degree, 0)
    coefficients = xp.asarray((basis.n == degree) * 2e-9)
    operator = poloidal_potential_to_gridded_JS_operator(
        SolidHarmonicOperators(basis), SphericalTransform(basis, grid)
    )
    expected = np.zeros((2, grid.size))
    expected[1] = sp.lambdify((theta, k, mu0), K[2], "numpy")(np.deg2rad(grid.theta), 2e-9, MU0)
    np.testing.assert_allclose(operator(coefficients), expected, rtol=2e-13, atol=1e-18)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_dipole_force_free_twist_and_oriented_faraday_equation():
    """A varying F(psi,t), not only constant alpha, satisfies Ampere."""
    r, M = sp.symbols("r M", positive=True)
    theta, phi, psi = sp.symbols("theta phi psi", real=True)
    coordinates = r, theta, phi
    flux = M * sp.sin(theta) ** 2 / r
    B0 = -_gradient(M * sp.cos(theta) / r**2, coordinates)
    assert _curl(B0, coordinates).applyfunc(sp.trigsimp) == sp.zeros(3, 1)
    assert sp.trigsimp(B0.dot(_gradient(flux, coordinates))) == 0
    F = sp.Function("F")(psi)
    magnetic = sp.Matrix([0, 0, F.subs(psi, flux) / (r * sp.sin(theta))])
    assert _divergence(magnetic, coordinates) == 0
    current = _curl(magnetic, coordinates)
    assert (current - sp.diff(F, psi).subs(psi, flux) * B0).applyfunc(sp.trigsimp) == sp.zeros(
        3, 1
    )
    Omega = sp.Function("Omega")(r, theta)
    E = -Omega * _gradient(flux, coordinates)
    curl_E = _curl(E, coordinates)
    assert sp.trigsimp(E.dot(B0)) == 0
    assert sp.trigsimp(curl_E[2] + r * sp.sin(theta) * B0.dot(_gradient(Omega, coordinates))) == 0
    # Faraday therefore gives dOmega/ds=Fdot/(varpi^2*B0):
    # J_line*Fdot = Omega(end)-Omega(start), with ds along positive B0.

    # Constant alpha gives K_theta=-alpha*M*sin(theta)/a². With
    # E_phi=-etaH*b_r*K_theta, its radial Faraday rate contains modes
    # beyond a finite SH basis even though the initial twist is n=1.
    mu = sp.symbols("mu", real=True)
    geometric_curl = sp.diff(mu * (1 - mu**2) / sp.sqrt(1 + 3 * mu**2), mu)
    assert (
        sp.simplify(
            geometric_curl - (1 - 3 * mu**2 - 6 * mu**4) / (1 + 3 * mu**2) ** sp.Rational(3, 2)
        )
        == 0
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_dipole_current_sheet_satisfies_magnetic_and_electric_jump_conditions():
    """A torsional jump is admissible; Hall needs a coupled response.

    At a fixed flux surface, distributional Maxwell equations require
    grad(psi).jump(B)=0 and grad(psi)xjump(E)=0. Ampere permits the
    field-aligned sheet current grad(psi)xjump(B)/mu0. The Hall-free
    twist obeys all three. With Hall, the ionospheric azimuthal current
    must also change; retaining the torsional field alone is not enough.
    """
    r, M, mu0 = sp.symbols("r M mu0", positive=True)
    theta, phi, delta_F, delta_Omega = sp.symbols("theta phi delta_F delta_Omega", real=True)
    coordinates = r, theta, phi
    psi = M * sp.sin(theta) ** 2 / r
    normal = _gradient(psi, coordinates)
    B0 = -_gradient(M * sp.cos(theta) / r**2, coordinates)
    jump_B = sp.Matrix([0, 0, delta_F / (r * sp.sin(theta))])
    assert normal.dot(jump_B) == 0
    assert (normal.cross(jump_B) - delta_F * B0).applyfunc(sp.trigsimp) == sp.zeros(3, 1)
    assert normal.cross(-delta_Omega * normal) == sp.zeros(3, 1)

    br, bt, etaP, etaH, delta_Kt, delta_Kp = sp.symbols(
        "br bt etaP etaH delta_Kt delta_Kp", real=True
    )
    b = sp.Matrix([br, bt, 0])
    jump_K = sp.Matrix([0, delta_Kt, delta_Kp])
    jump_E = etaP * (jump_K - b * b.dot(jump_K)) + etaH * jump_K.cross(b)
    assert sp.expand(jump_E[2] - (etaP * delta_Kp - etaH * br * delta_Kt)) == 0
    # This is the required trace relation, not an added matching law.
    assert jump_E[2].subs(delta_Kp, etaH * br * delta_Kt / etaP) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_planar_hall_step_has_continuous_E_and_logarithmic_Br():
    """Sum the forced odd Fourier modes independently in closed form.

    X=x/L, z=exp(-D*t/L), D=2*etaP/mu0. For Kx=A*H(sin X),
    write q=2*C/(pi*D)*Q and Ey=C*e, where C=etaH*b_normal*A.
    Faraday requires -2*z*dQ/dz + pi*de/dX=0. At positive time
    Ey is continuous but q has a logarithmic footprint singularity.
    The zero-mean periodic pair avoids an infrared/net-flux issue.
    """
    X = sp.symbols("X", real=True)
    z = sp.symbols("z", positive=True)
    Q = (
        sp.log((1 + sp.cos(X)) / (1 - sp.cos(X)))
        - sp.log((1 + 2 * z * sp.cos(X) + z**2) / (1 - 2 * z * sp.cos(X) + z**2))
    ) / 4
    e = -sp.Rational(1, 2) - sp.atan(2 * z * sp.sin(X) / (1 - z**2)) / sp.pi
    assert sp.trigsimp(-2 * z * sp.diff(Q, z) + sp.pi * sp.diff(e, X)) == 0
    # z=1/2 is a positive time, not the incompatible initial trace.
    q_at_time, e_at_time = Q.subs(z, sp.Rational(1, 2)), e.subs(z, sp.Rational(1, 2))
    assert sp.limit(q_at_time / sp.log(X), X, 0, dir="+") == -sp.Rational(1, 2)
    for side in ("+", "-"):
        assert sp.limit(e_at_time, X, 0, dir=side) == -sp.Rational(1, 2)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_cap_current_cusp_has_opposite_side_normal_response_with_history():
    """Derive the leading cap cusp, its Hall response and its time lag.

    This is a local regularity check, not an enriched dipole solver.
    x points along e_theta, y along e_phi, and z radially outward.
    The Hilbert transform has Fourier symbol -i*sign(k). A square-root
    cap current produces a leading square-root Br on the closed side;
    that positive-time asymptotic is not an instantaneous boundary law.
    """
    a, s, c, u, mu0 = sp.symbols("a s c u mu0", positive=True)
    M, beta = sp.symbols("M beta", nonzero=True, real=True)
    m, degree = sp.symbols("m degree", integer=True, nonnegative=True)
    sin_theta = s * sp.sqrt(1 - u**2)
    numerator = beta * sin_theta**m * sp.legendre(degree, 2 * u - 1)
    alpha = a**2 * numerator / (mu0 * M * u)
    endpoint = beta * s**m * (-1) ** degree
    assert sp.limit(u * alpha, u, 0, dir="+") == a**2 * endpoint / (mu0 * M)

    # s=sin(theta_c), c=cos(theta_c). Radial Ampere fixes the leading
    # d(sin(theta)*b_phi)/du; longitude derivatives are less singular.
    for hemisphere in (1, -1):
        cos_theta = hemisphere * sp.sqrt(c**2 + s**2 * u**2)
        du_dtheta = -sin_theta * cos_theta / (s**2 * u)
        jr = 2 * M * cos_theta * alpha / a**3
        flux_slope = sp.cancel(mu0 * a * sin_theta * jr / du_dtheta)
        assert sp.simplify(sp.limit(flux_slope, u, 0) / s + 2 * s * endpoint) == 0
    # Therefore b_phi=b_phi,c-2*s*endpoint*u+O(u²), and
    # K_theta,cusp=2*s*endpoint*u/mu0 on either cap.

    # H[sqrt(x)_+] has +sqrt(-x) on the opposite side. Integrate a
    # finite interval 0<x<L: its far endpoint changes only smooth terms.
    # t=w² removes the source square root without a singularity cutoff.
    h, L, w = sp.symbols("h L w", positive=True)
    primitive_closed = -2 * w + 2 * sp.sqrt(h) * sp.atan(w / sp.sqrt(h))
    primitive_cap = -2 * w + sp.sqrt(h) * sp.log((w + sp.sqrt(h)) / (w - sp.sqrt(h)))
    assert sp.simplify(sp.diff(primitive_closed, w) - 2 * w**2 / (-h - w**2)) == 0
    assert sp.simplify(sp.diff(primitive_cap, w) - 2 * w**2 / (h - w**2)) == 0
    H_closed = primitive_closed.subs(w, sp.sqrt(L)) / sp.pi
    H_cap = primitive_cap.subs(w, sp.sqrt(L)) / sp.pi
    smooth_value = -2 * sp.sqrt(L) / sp.pi
    assert sp.limit((H_closed - smooth_value) / sp.sqrt(h), h, 0, dir="+") == 1
    assert sp.limit((H_cap - smooth_value) / sp.sqrt(h), h, 0, dir="+") == 0

    etaP, etaH = sp.symbols("etaP etaH", positive=True)
    kappa = 2 * c / (a * s)
    for polarity in (1, -1):
        for hemisphere in (1, -1):
            cap_side = -hemisphere
            br = polarity * hemisphere * 2 * c / sp.sqrt(1 + 3 * c**2)
            # Reflection reverses H, so H[sqrt(epsilon*x)_+]
            # has epsilon*sqrt(-epsilon*x)_+ as its singular term.
            Kx_amplitude = 2 * s * endpoint * sp.sqrt(kappa) / mu0
            q_amplitude = -cap_side * mu0 * etaH * br * Kx_amplitude / (2 * etaP)
            expected = polarity * etaH / etaP * 2 * c / sp.sqrt(1 + 3 * c**2)
            expected *= s * endpoint * sp.sqrt(kappa)
            assert sp.simplify(q_amplitude - expected) == 0

    # Independently derive Ky from potential fields in both half-spaces.
    # For Kx=A*t*sin(k*x), exact Faraday gives qdot+D*k*q=k*etaH*br*A*t.
    x, z, t = sp.symbols("x z t", real=True)
    k = sp.symbols("k", positive=True)
    A, br = sp.symbols("A br", nonzero=True, real=True)
    D = 2 * etaP / mu0
    decay = D * k
    source = k * etaH * br * A
    q = source * (t / decay - (1 - sp.exp(-decay * t)) / decay**2)
    potentials = (q * sp.exp(-k * z) * sp.cos(k * x) / k, -q * sp.exp(k * z) * sp.cos(k * x) / k)
    Bx = tuple(-sp.diff(potential, x).subs(z, 0) for potential in potentials)
    for potential in potentials:
        assert sp.simplify(-sp.diff(potential, z).subs(z, 0) - q * sp.cos(k * x)) == 0
    Ky = (Bx[0] - Bx[1]) / mu0
    Ey = etaP * Ky - etaH * br * A * t * sp.sin(k * x)
    assert sp.simplify(sp.diff(q, t) * sp.cos(k * x) + sp.diff(Ey, x)) == 0
    assert q.subs(t, 0) == sp.diff(q, t).subs(t, 0) == 0
    q_instantaneous = source * t / decay
    residual = sp.diff(q_instantaneous, t) + decay * q_instantaneous - source * t
    assert sp.simplify(residual * decay / source) == 1
    remainder = q - q_instantaneous
    assert (
        sp.simplify(sp.diff(remainder, t) + decay * remainder + sp.diff(q_instantaneous, t)) == 0
    )


@pytest.mark.parametrize("order", [1, 2])
def test_nonaxisymmetric_dipole_current_has_a_convergent_magnetic_reconstruction(order):
    """Derive a smooth force-free field with both normal traces zero.

    In dimensionless radii 1<=r<=2, alpha*mu0=f**(m/2)*cos(m*phi),
    with f=sin²(theta)/r and dipole moment 1. A particular field
    F*grad(phi) has the required curl. Adding grad(chi) removes its
    divergence; harmonic potential images remove both normal traces.
    No production kernel enters this analytic construction.
    """
    xp = get_array_module()
    r = sp.symbols("r", positive=True)
    theta, phi = sp.symbols("theta phi", real=True)
    coordinates = r, theta, phi
    m, k = sp.Integer(order), sp.Rational(order, 2)
    s, c = sp.sin(theta), sp.cos(theta)
    harmonic = s**m * sp.sin(m * phi)
    C = 1 / (k + 1)
    particular = sp.Matrix([0, 0, C * s ** (2 * k + 1) * sp.cos(m * phi) / r ** (k + 2)])
    D = m * C / (k * (k + 1) - m * (m + 1))
    chi = D * r ** (-k - 1) * harmonic
    radial_amplitude = -(k + 1) * D
    A = radial_amplitude * (2 ** (m - k) - 1) / (m * (2 ** (2 * m + 1) - 1))
    Q = (m * A - radial_amplitude) / (m + 1)
    potential = (A * r**m + Q * r ** (-m - 1)) * harmonic
    field = particular + _gradient(chi - potential, coordinates)
    alpha_mu0 = s**m * r**-k * sp.cos(m * phi)
    current_mu0 = alpha_mu0 / r**3 * sp.Matrix([2 * c, s, 0])
    assert (_curl(field, coordinates) - current_mu0).applyfunc(sp.trigsimp) == sp.zeros(3, 1)
    assert sp.simplify(sp.trigsimp(_divergence(field, coordinates))) == 0
    for radius in (1, 2):
        assert sp.simplify(field[0].subs(r, radius)) == 0

    field_values = [sp.lambdify(coordinates, value, "numpy") for value in field]
    current_values = [sp.lambdify(coordinates, value, "numpy") for value in current_mu0]

    def values(functions, radius, angles, longitudes):
        shape = np.broadcast_shapes(np.shape(radius), np.shape(angles), np.shape(longitudes))
        return np.stack(
            [
                np.broadcast_to(function(radius, angles, longitudes), shape)
                for function in functions
            ]
        )

    basis = SHBasis(order + 1, order)
    solid, source = SolidHarmonicOperators(basis), gauss_legendre_grid(8)
    transform = SphericalTransform(basis, source, area_weighted=True)
    rng = np.random.default_rng(293)
    radii = rng.uniform(1.01, 1.99, 150)
    angles, longitudes = rng.uniform(0.2, 2.9, 150), rng.uniform(0, 2 * np.pi, 150)
    output = SphericalGrid(theta=np.rad2deg(angles), phi=np.rad2deg(longitudes))
    expected = values(field_values, radii, angles, longitudes)
    modes = [(order, 0)]
    candidate = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        output,
        radii,
        inner_radius=1,
        outer_radius=2,
    )
    np.testing.assert_allclose(candidate(xp.ones(1)), expected, rtol=2e-12, atol=2e-15)

    def current_at_radius(radius):
        current = values(current_values, radius, np.deg2rad(source.theta), np.deg2rad(source.phi))
        return as_linear_map(
            xp.asarray(current[..., None] / MU0), input_shape=(1,), output_shape=(3, source.size)
        )

    errors = []
    for cells in (8, 16, 32):
        edges = np.linspace(1, 2, cells + 1)
        jr, jdf = gap_current_projection_operators(current_at_radius, transform, shell_edges=edges)
        reconstruction = (
            gap_radial_current_field_operator(solid, output, radii, edges) @ jr
            + gap_shell_current_field_operator(solid, output, radii, edges) @ jdf
        )
        actual = np.asarray(reconstruction(xp.ones(1)))
        errors.append(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert np.all(np.asarray(errors[1:]) < np.asarray(errors[:-1]) / 3)
    assert errors[-1] < 5e-4


@pytest.mark.parametrize("polarity", [-1, 1])
def test_ribbon_areas_from_exact_cartesian_derivatives(polarity):
    """Check both covectors, incl. reversed southern cap orientation."""
    M, psi = sp.symbols("M psi", nonzero=True, real=True)
    theta, phi = sp.symbols("theta phi", real=True)
    er = sp.Matrix([sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi), sp.cos(theta)])
    et = sp.diff(er, theta)
    ep = sp.Matrix([-sp.sin(phi), sp.cos(phi), 0])
    frame = sp.Matrix.hstack(er, et, ep)
    radius = M * sp.sin(theta) ** 2 / psi
    position = radius * er
    areas = [
        (frame.T * sp.diff(position, theta).cross(sp.diff(position, label))).applyfunc(sp.trigsimp)
        for label in (psi, phi)
    ]
    assert (areas[0] - sp.Matrix([0, 0, radius**2 / psi])).applyfunc(sp.trigsimp) == sp.zeros(3, 1)
    assert (areas[1] - radius**2 * sp.Matrix([sp.sin(theta), -2 * sp.cos(theta), 0])).applyfunc(
        lambda value: sp.trigsimp(sp.expand_trig(value))
    ) == sp.zeros(3, 1)

    moment, label, longitude, order = polarity * 8e15, polarity * 3e8, 43, 12
    for start, end in ((35, 145), (35, 65), (145, 115)):
        geometry = dipole_ribbon_quadrature(
            label, longitude, start, end, dipole_moment=moment, quadrature_order=order
        )
        nodes, weights = roots_legendre(order)
        angles = np.deg2rad((start + end + (end - start) * nodes) / 2)
        dtheta = np.deg2rad(end - start) / 2 * weights
        for index, area in enumerate(areas):
            expected = (
                np.stack(
                    [
                        np.broadcast_to(
                            sp.lambdify((M, psi, theta), value, "numpy")(moment, label, angles),
                            angles.shape,
                        )
                        for value in area
                    ]
                )
                * dtheta
            )
            scale = np.max(abs(expected))
            np.testing.assert_allclose(
                geometry["area_weights"][index, :, 0] / scale,
                expected / scale,
                rtol=3e-13,
                atol=1e-15,
            )


@pytest.mark.parametrize("polarity", [-1, 1])
def test_oblique_admittance_follows_outgoing_poynting_flux(polarity):
    """Obliquity has reciprocal factors, not a normal-speed taper."""
    xp = get_array_module()
    normal_cosine, mu0, speed = sp.symbols("normal_cosine mu0 speed", positive=True)
    bt, bp, gt, gp = sp.symbols("b_theta b_phi g_theta g_phi", real=True)
    b = sp.Matrix([polarity * normal_cosine, bt, bp])
    normal, gradient = sp.Matrix([1, 0, 0]), sp.Matrix([0, gt, gp])
    E = -gradient + normal * b.dot(gradient) / b[0]
    magnetic = polarity * b.cross(E) / speed
    outward_power = E.cross(magnetic).dot(normal) / mu0
    surface_load = (normal_cosine * sp.eye(2) + b[1:, :] * b[1:, :].T / normal_cosine) / (
        mu0 * speed
    )
    expected_power = (gradient[1:, :].T * surface_load * gradient[1:, :])[0]
    _assert_unit_vector_zero([outward_power - expected_power], [normal_cosine, bt, bp])

    direction = xp.asarray([[polarity * 0.6], [0.48], [0.64]])
    G = as_linear_map(
        xp.asarray([[[0.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]]),
        input_shape=(2,),
        output_shape=(3, 1),
    )
    Y = alfven_surface_admittance_operator(
        G, 4e-5 * direction, (4e-5 / 8e5) ** 2 / MU0, [[1.0], [0.0], [0.0]], [3e12]
    )
    expected = 3e12 * np.asarray(
        surface_load.subs({normal_cosine: 0.6, bt: 0.48, bp: 0.64, mu0: MU0, speed: 8e5}),
        dtype=float,
    )
    np.testing.assert_allclose(Y.to_matrix(), expected, rtol=3e-14)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_exterior_half_space_separates_shear_load_and_magnetic_continuation():
    """Eliminate radial cold-plasma waves into an exact boundary law.

    The exterior occupies z>0 with constant B0 along z. Laplace time
    p>0 and exp(i*k*x-kappa*z) select the decaying/outgoing branch.
    This is a boundary derivation, not a volume solver in PynaMIT.
    """
    p, k, speed, magnitude, mu0 = sp.symbols("p k v_A B0 mu0", positive=True)
    B0 = sp.Matrix([0, 0, magnitude])
    normal = sp.Matrix([0, 0, 1])
    density = magnitude**2 / (mu0 * speed**2)
    for E, decay in (
        (sp.Matrix([1, 0, 0]), p / speed),
        (sp.Matrix([0, 1, 0]), sp.sqrt(k**2 + p**2 / speed**2)),
    ):
        wavevector = sp.Matrix([k, 0, sp.I * decay])
        magnetic = -sp.I * wavevector.cross(E) / p
        velocity = E.cross(B0) / magnitude**2
        current = sp.I * wavevector.cross(magnetic) / mu0
        assert sp.simplify(density * p * velocity - current.cross(B0)) == sp.zeros(3, 1)
        assert sp.simplify(wavevector.dot(magnetic)) == 0
        assert sp.simplify(E + velocity.cross(B0)) == sp.zeros(3, 1)
        traction = -normal.cross(magnetic) / mu0
        assert sp.simplify(traction - decay / (mu0 * p) * E) == sp.zeros(3, 1)
        assert sp.simplify(p * magnetic[2] + sp.I * k * E[1]) == 0

    # The fast branch has memory: it is not a second constant load.
    # Its slow limit is magnetic potential continuation, not b_n=0.
    admittance = sp.sqrt(k**2 + p**2 / speed**2) / (mu0 * p)
    assert sp.limit(p * admittance, p, 0, dir="+") == k / mu0
    assert sp.limit(admittance, p, sp.oo) == 1 / (mu0 * speed)
    assert sp.limit(magnetic[0] / magnetic[2], p, 0, dir="+") == -sp.I


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_exterior_connector_recovers_transmission_not_independent_absorption():
    """Eliminate a uniform Alfvén connector without volume states."""
    p, length, speed, mu0 = sp.symbols("p L v_A mu0", positive=True)
    s, left, right = sp.symbols("s E_0 E_L", real=True)
    decay = p / speed
    E = (left * sp.sinh(decay * (length - s)) + right * sp.sinh(decay * s)) / sp.sinh(
        decay * length
    )
    b = -sp.diff(E, s) / p
    assert sp.simplify(sp.diff(E, s, 2) - decay**2 * E) == 0
    # Port normals point from each gap into the excluded connector.
    # Their opposite signs give positive input work for real p>0.
    traction = sp.Matrix([b.subs(s, 0), -b.subs(s, length)]) / mu0
    h = decay * length
    admittance = sp.Matrix([[sp.coth(h), -1 / sp.sinh(h)], [-1 / sp.sinh(h), sp.coth(h)]]) / (
        mu0 * speed
    )
    assert sp.simplify(traction - admittance * sp.Matrix([left, right])) == sp.zeros(2, 1)
    # This is also the exact integrated Faraday mapping equation.
    assert sp.simplify(right - left + p * sp.integrate(b, (s, 0, length))) == 0
    same = (admittance[0, 0] + admittance[0, 1]).rewrite(sp.exp)
    opposite = (admittance[0, 0] - admittance[0, 1]).rewrite(sp.exp)
    assert sp.limit(same, length, 0, dir="+") == 0
    assert sp.limit(length * opposite, length, 0, dir="+") == 2 / (mu0 * p)
    assert sp.limit(admittance[0, 1].rewrite(sp.exp), length, sp.oo) == 0
    assert sp.limit(admittance[0, 0].rewrite(sp.exp), length, sp.oo) == 1 / (mu0 * speed)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_faraday_boundary_work_requires_the_volume_term():
    """Boundary work follows Faraday only with its volume hypothesis."""
    coordinates = sp.symbols("x y z", real=True)
    E = sp.Matrix([sp.Function(name)(*coordinates) for name in ("E_x", "E_y", "E_z")])
    v = sp.Matrix([sp.Function(name)(*coordinates) for name in ("v_x", "v_y", "v_z")])
    curl_E = sp.Matrix(
        [
            sp.diff(E[(i + 2) % 3], coordinates[(i + 1) % 3])
            - sp.diff(E[(i + 1) % 3], coordinates[(i + 2) % 3])
            for i in range(3)
        ]
    )
    curl_v = sp.Matrix(
        [
            sp.diff(v[(i + 2) % 3], coordinates[(i + 1) % 3])
            - sp.diff(v[(i + 1) % 3], coordinates[(i + 2) % 3])
            for i in range(3)
        ]
    )
    surface_flux = E.cross(v)
    divergence = sum(sp.diff(surface_flux[i], coordinates[i]) for i in range(3))
    # Integrating gives v.bdot = -div(E x v) - E.curl(v).
    # E.B0=0 only removes the second term if curl(v)=mu0*alpha_v*B0.
    assert sp.expand(-v.dot(curl_E) + divergence + E.dot(curl_v)) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_field_line_transport_propagates_the_remaining_faraday_equation():
    """Two transport equations plus div(B_dot)=0 propagate the third.

    b_ij=B dot (x_i cross x_j) are magnetic two-form components,
    e_i=E dot x_i; ideality sets e_s=0. This does not assume a dipole
    chart or an electrostatic E, nor that a boundary residual is zero.
    """
    u, v, s, time = sp.symbols("u v s time")
    e1, e2, b12, bs1, bs2 = (
        sp.Function(name)(u, v, s, time) for name in ("e1", "e2", "b12", "bs1", "bs2")
    )
    remaining = sp.diff(e2, u) - sp.diff(e1, v) + sp.diff(b12, time)
    along_line = sp.diff(remaining, s).subs(
        {sp.diff(e2, s, u): -sp.diff(bs2, time, u), sp.diff(e1, s, v): -sp.diff(bs1, time, v)}
    )
    divergence = sp.diff(b12, s) - sp.diff(bs2, u) + sp.diff(bs1, v)
    assert sp.simplify(along_line - sp.diff(divergence, time)) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_ribbon_transport_retains_a_distributional_seed_defect():
    """Off-interface agreement cannot hide a transported line source.

    In any smooth field-line chart, A is an ideal one-form and
    delta_beta=dA is a solenoidal magnetic change. The electric integral
    -A satisfies all of Faraday. Adding J(v)*H(u)*dv leaves both ribbon
    equations unchanged but adds J(v)*delta(u)*du wedge dv to Faraday.
    This defect is independent of distance along the line and equals
    the seed-surface defect. No delta is discarded by testing u != 0.
    """
    u, v, s = sp.symbols("u v s", real=True)
    A1, A2 = v * s + u * s**2, u * s**2 + v**2 * s
    jump = sp.Function("J")(v)
    e1, e2 = -A1, -A2 + jump * sp.Heaviside(u)
    b12 = sp.diff(A2, u) - sp.diff(A1, v)
    bs1, bs2 = sp.diff(A1, s), sp.diff(A2, s)
    assert sp.diff(b12, s) - sp.diff(bs2, u) + sp.diff(bs1, v) == 0
    assert sp.diff(e1, s) + bs1 == 0
    assert sp.diff(e2, s) + bs2 == 0
    residual = sp.diff(e2, u) - sp.diff(e1, v) + b12
    assert sp.simplify(residual - jump * sp.DiracDelta(u)) == 0
    assert sp.diff(residual, s) == 0
    assert residual.subs(s, 0) == residual
    assert sp.simplify(residual.subs(jump, 0)) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_hall_induction_requires_an_unpaired_grazing_current_trace():
    """Derive the cap-rate mismatch from the actual sheet tensor.

    Initially u=u1*cos(theta), v=0 and F=0. Normal Faraday is degree
    one. Upper E=0 satisfies the full impedance because b_t=0 there.
    Independent termination, unlike a conjugate connector, need not
    give the two cap-current primitives the same grazing limit.
    """
    a, R, M, etaP, etaH, mu0, u1 = sp.symbols("a R M etaP etaH mu0 u1", positive=True)
    c = sp.symbols("c", positive=True)
    s = sp.sqrt(1 - c * c)
    D = sp.sqrt(1 + 3 * c * c)
    B0 = sp.Matrix([2 * c, s, 0])
    h = B0 / D
    K = sp.Matrix([0, 0, u1 * s / mu0])
    E = etaP * (K - h * h.dot(K)) + etaH * K.cross(h)
    grad_psi = M / a**2 * sp.Matrix([-s * s, 2 * s * c, 0])
    omega = sp.simplify(-E.dot(grad_psi) / grad_psi.dot(grad_psi))
    # North/south Omega_I are equal. The signed ribbon inductances
    # are opposite: +/-R^2*c/M at the limiting upper tangent.
    F_N = -omega * M / (R**2 * c)
    F_S = -omega * M / (-(R**2) * c)
    expected = 2 * a * a * etaH * u1 / (mu0 * R * R * c * D)
    assert sp.simplify(F_N - F_S - expected) == 0
    assert sp.simplify(E.dot(B0)) == 0
    assert sp.simplify(E[2] - etaP * u1 * s / mu0) == 0

    # Independent half-sheets are force-free inside the open gap.
    # In a cap: b_phi=a*R*beta*sin(theta)/r^2, with reversed sign
    # in the southern cap. Closed b is zero. At the fixed separating
    # surface grad(f) x e_phi is parallel to B0, so its sheet current
    # has the same alignment; there is no magnetic divergence source.
    r, theta, phi, beta = sp.symbols("r theta phi beta", real=True)
    b = sp.Matrix([0, 0, a * R * beta * sp.sin(theta) / r**2])
    background = M / r**3 * sp.Matrix([2 * sp.cos(theta), sp.sin(theta), 0])
    curl = _curl(b, (r, theta, phi))
    assert all(sp.simplify(v) == 0 for v in curl.cross(background))
    assert sp.simplify(_divergence(b, (r, theta, phi))) == 0
    grad_f = _gradient(a / r * sp.sin(theta) ** 2, (r, theta, phi))
    sheet = grad_f.cross(b)
    assert all(sp.trigsimp(v) == 0 for v in sheet.cross(background))


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_resonant_poisson_source_has_an_exact_logarithmic_solution():
    """The p=n radial source needs a log, not a shifted denominator."""
    r = sp.symbols("r", positive=True)
    n = sp.symbols("n", integer=True, positive=True)
    radial = -(r ** (-n - 1)) * sp.log(r) / (2 * n + 1)
    laplacian = sp.diff(r * r * sp.diff(radial, r), r) / r**2 - n * (n + 1) * radial / r**2
    assert sp.simplify(laplacian - r ** (-n - 3)) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_spherical_helmholtz_green_function_has_the_correct_jump():
    """Check the direct electric-trace kernel independently of SH.

    x=cos(theta), L_m=d_x((1-x²)d_x)-m²/(1-x²).
    G(x,t)=-h_left(min(x,t))*h_right(max(x,t))/(2m).
    Its unit flux jump fixes both its sign and the local E_phi term
    when differentiating the by-parts Helmholtz integral.
    """
    x = sp.symbols("x", real=True)
    m = sp.symbols("m", positive=True)
    left, right = sp.exp(m * sp.atanh(x)), sp.exp(-m * sp.atanh(x))
    for h in (left, right):
        residual = sp.diff((1 - x**2) * sp.diff(h, x), x) - m**2 / (1 - x**2) * h
        assert sp.simplify(residual) == 0
    wronskian = left * sp.diff(right, x) - sp.diff(left, x) * right
    assert sp.simplify(-(1 - x**2) * wronskian / (2 * m)) == 1
    # The t-derivative jumps in the opposite direction when moving
    # the split integration limit through its observation latitude.
    local = -(sp.diff(left, x) * right - left * sp.diff(right, x)) / (2 * m)
    assert sp.simplify(local + 1 / (1 - x**2)) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_magnetic_potential_traces_define_one_harmonic_boundary_problem():
    """Continuity of Br and a potential jump fix the two branches.

    This derives the normal traces from solid harmonics, independently
    of the numerical map. Magnetic energy's cross term must have the
    same coefficient from either boundary, despite opposite normals.
    """
    a, R, r = sp.symbols("a R r", positive=True)
    n = sp.symbols("n", integer=True, positive=True)
    u, v = sp.symbols("u v", real=True)
    A, B, C = sp.symbols("A B C")
    above, below = A * r**n + B * r ** (-n - 1), C * r**n
    coefficients = sp.solve(
        [
            (above - below).subs(r, a) - a * u,
            sp.diff(above - below, r).subs(r, a),
            above.subs(r, R) - R * v,
        ],
        (A, B, C),
    )
    qi = -sp.diff(above, r).subs(coefficients).subs(r, a)
    qm = -sp.diff(above, r).subs(coefficients).subs(r, R)
    expected_qi = (
        n / (2 * n + 1) * (n + 1 + n * (a / R) ** (2 * n + 1)) * u - n * (a / R) ** (n - 1) * v
    )
    expected_qm = n * (a / R) ** (n + 2) * u - n * v
    assert sp.simplify(qi - expected_qi) == 0
    assert sp.simplify(qm - expected_qm) == 0
    assert sp.simplify(a**3 * sp.diff(qi, v) + R**3 * sp.diff(qm, u)) == 0
    # The direct regional evaluator supplies the free sheet branch.
    # A regular image, not another copy of that sheet, enforces V(R).
    free = a * n / (2 * n + 1) * u * (a / r) ** (n + 1)
    image = R * (v - n / (2 * n + 1) * (a / R) ** (n + 2) * u) * (r / R) ** n
    assert sp.simplify(above.subs(coefficients) - free - image) == 0


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_logarithmic_green_benchmark_and_endpoint_moments():
    """Derive the singular source and its logarithmic moments."""
    x = sp.symbols("x", positive=True)
    flux = x * (1 - x) ** 2 * sp.log(1 - x)
    derivative = ((1 - x) ** 2 - 2 * x * (1 - x)) * sp.log(1 - x) - x * (1 - x)
    second = (6 * x - 4) * sp.log(1 - x) + 5 * x - 2
    assert sp.simplify(sp.diff(flux, x) - derivative) == 0
    assert sp.simplify(sp.diff(flux, x, 2) - second) == 0
    for value in (flux, derivative):
        assert sp.limit(value, x, 0, dir="+") == 0
        assert sp.limit(value, x, 1, dir="-") == 0
    for n in range(1, 7):
        moment = sp.integrate(sp.legendre(n, 2 * x - 1) * sp.log(x), (x, 0, 1))
        assert moment == sp.Rational((-1) ** (n + 1), n * (n + 1))


def test_zero_normal_poloidal_energy_equals_original_current_work():
    """The independent energy identity includes the boundary term.

    With Br=N*S/r² and Bcf=S'/r, multiply radial Ampere by S.
    The surface term vanishes for zero normal traces, not in general.
    Both sides are magnetic Grams; physical energy has a factor 1/2.
    """
    r, N, mu0 = sp.symbols("r N mu0", positive=True)
    S = sp.Function("S")(r)
    current = (sp.diff(S, r, 2) - N * S / r**2) / (mu0 * r)
    energy_density = sp.diff(S, r) ** 2 + N * S**2 / r**2
    original_source_work = -mu0 * r * current * S
    boundary_derivative = sp.diff(S * sp.diff(S, r), r)
    assert sp.simplify(energy_density - original_source_work - boundary_derivative) == 0
