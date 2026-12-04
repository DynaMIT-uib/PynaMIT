"""Geometric storage identities, not a general MAGE exterior solver.

The finite shell checks potential/current energy orthogonality. The
curved benchmark is an exact axisymmetric dipole twist: it has FAC
and exterior energy despite identically zero normal perturbation.
These CPU analytic oracles do not install an exterior continuation.
"""

import numpy as np
import pytest
from kompe.constants import MU0
from scipy.integrate import quad
from scipy.special import eval_legendre, roots_legendre

pytestmark = pytest.mark.parametrize("backend,data_source", [("numpy", "fallback")])


@pytest.mark.parametrize("degree", [1, 2, 5])
def test_zero_normal_current_field_is_energy_orthogonal_to_potential(degree):
    """Energy orthogonality holds after integration, not pointwise."""
    ell, R, outer = degree, 1.0, 2.7
    x, weights = roots_legendre(80)
    r = (R + (outer - R) * (x + 1) / 2)[:, None]
    mu, angular = roots_legendre(ell + 3)
    Y = eval_legendre(ell, mu)
    dY = ell * (mu * Y - eval_legendre(ell - 1, mu)) / np.sqrt(1 - mu**2)
    # Phi=r^(-l-1)*Y, b_p=-grad(Phi).
    potential = np.stack(((ell + 1) * r ** (-ell - 2) * Y, -(r ** (-ell - 2)) * dY))
    # Solenoidal poloidal field with Br=f(r)*Y and Br=0 on both
    # boundaries. Its current need not be force-free for this identity.
    f = (r - R) * (outer - r)
    derivative = R + outer - 2 * r
    current_field = np.stack((f * Y, (2 * f + r * derivative) / (ell * (ell + 1)) * dY))
    measure = r**2 * (weights * (outer - R) / 2)[:, None] * angular[None, :] * 2 * np.pi
    cross = np.sum(potential * current_field, axis=0)
    absolute_cross = np.sum(np.abs(cross) * measure)
    assert absolute_cross > 0.1
    assert abs(np.sum(cross * measure)) < 2e-13 * absolute_cross
    combined = np.sum((potential + current_field) ** 2 * measure)
    separate = np.sum((potential**2 + current_field**2) * measure)
    np.testing.assert_allclose(combined, separate, rtol=2e-13)


def _dipole_twist(radius, theta, *, R=1.0, moment=2.0, amplitude=0.2, rate=0.07):
    """Analytic b=F(psi)*grad(phi), E=-Omega*grad(psi), F=A*psi²."""
    r, s, c = np.asarray(radius), np.sin(theta), np.cos(theta)
    psi = moment * s**2 / r
    F, Fdot = amplitude * psi**2, rate * psi**2
    B0 = moment / r**3 * np.stack((2 * c, s, np.zeros_like(r)))
    grad_psi = moment / r**2 * np.stack((-(s**2), 2 * s * c, np.zeros_like(r)))
    inductance = moment / psi**2 * (np.sqrt(1 - R * psi / moment) - c)
    omega_N = 0.3 * psi**2 + 0.2 * psi
    omega = omega_N + inductance * Fdot
    b = np.stack((np.zeros_like(r), np.zeros_like(r), F / (r * s)))
    bdot = np.stack((np.zeros_like(r), np.zeros_like(r), Fdot / (r * s)))
    return b, -omega * grad_psi, B0, bdot, 2 * amplitude * psi / MU0


def test_curved_exterior_twist_obeys_faraday_ideality_and_force_free_current():
    """Differentiate the volume fields away from either endpoint."""
    theta = np.array([1.5, 1.0, 2.0, 2.6])
    radius = np.array([1.4, 2.0, 3.0, 5.0]) * np.sin(theta) ** 2
    b, E, B0, bdot, alpha = _dipole_twist(radius, theta)
    derivatives = np.zeros((2, 2, 3, radius.size))
    step = 1e-4
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        derivatives[0] += weight * np.asarray(
            _dipole_twist(radius * (1 + offset * step), theta)[:2]
        )
        derivatives[1] += weight * np.asarray(_dipole_twist(radius, theta + offset * step)[:2])
    dr, dt = derivatives[0] / (12 * step * radius), derivatives[1] / (12 * step)
    curls = []
    for i, field in enumerate((b, E)):
        curls.append(
            np.stack(
                (
                    (dt[i, 2] + field[2] / np.tan(theta)) / radius,
                    -(field[2] / radius + dr[i, 2]),
                    field[1] / radius + dr[i, 1] - dt[i, 0] / radius,
                )
            )
        )
    np.testing.assert_allclose(curls[0] / MU0, alpha * B0, rtol=3e-9, atol=1e-9)
    np.testing.assert_allclose(curls[1], -bdot, rtol=3e-9, atol=1e-11)
    np.testing.assert_allclose(np.sum(E * B0, axis=0), 0, atol=1e-15)
    np.testing.assert_array_equal(b[0], 0)
    assert np.linalg.norm(b) > 0


@pytest.mark.parametrize("equatorial_radius", [1.2, 2.0, 5.0])
def test_connected_exterior_energy_and_endpoint_work(equatorial_radius):
    """A curved connector stores FAC energy even when Br is zero."""
    R, M, req = 1.0, 2.0, equatorial_radius
    theta_N = np.arcsin(np.sqrt(R / req))

    def density(theta):
        r = req * np.sin(theta) ** 2
        varpi = r * np.sin(theta)
        B = M / r**3 * np.sqrt(1 + 3 * np.cos(theta) ** 2)
        ds = req * np.sin(theta) * np.sqrt(1 + 3 * np.cos(theta) ** 2)
        return ds / (varpi**2 * B)

    inductance, error = quad(density, theta_N, np.pi - theta_N, epsabs=0, epsrel=1e-12)
    expected = 2 * req**2 * np.cos(theta_N) / M
    np.testing.assert_allclose(inductance, expected, rtol=2e-13)
    assert error < 1e-11 * inductance
    theta = np.array([theta_N, np.pi - theta_N])
    b, E, B0, bdot, _ = _dipole_twist(np.full(2, R), theta, R=R, moment=M)
    # dpsi*dphi=|Br0|dS at each sphere crossing; both normals point
    # from the gap into the exterior. Do not reverse the southern one.
    power = np.sum(np.cross(E, b, axis=0)[0] / np.abs(B0[0])) / MU0
    F, Fdot = b[2, 0] * R * np.sin(theta_N), bdot[2, 0] * R * np.sin(theta_N)
    np.testing.assert_allclose(power, inductance * F * Fdot / MU0, rtol=2e-13)
    # The continued F must have the same value at the two crossings;
    # Independent northern/southern FAC would be a different model.
    np.testing.assert_allclose(b[2] * R * np.sin(theta), F, rtol=2e-14)
    assert inductance * F**2 / (2 * MU0) > 0


@pytest.mark.parametrize("fraction", [0.2, 0.6, 1.0])
def test_absorbed_curved_segment_has_storage_plus_outgoing_power(fraction):
    """An explicitly chosen absorbing cut adds no new FAC coordinate."""
    R, M, req, speed, F, Fdot = 1.0, 2.0, 3.0, 0.8, 0.2, -0.03
    theta_M = np.arcsin(np.sqrt(R / req))
    theta_T = theta_M + fraction * (np.pi / 2 - theta_M)
    r_T, varpi_T = req * np.sin(theta_T) ** 2, req * np.sin(theta_T) ** 3
    B_T = M / r_T**3 * np.sqrt(1 + 3 * np.cos(theta_T) ** 2)
    inductance = req**2 / M * (np.cos(theta_M) - np.cos(theta_T))
    resistance = speed / (varpi_T**2 * B_T)
    omega_T = -resistance * F
    omega_M = omega_T - inductance * Fdot
    s, c = np.sin(theta_M), np.cos(theta_M)
    E_M = -omega_M * M / R**2 * np.array([-(s**2), 2 * s * c, 0])
    b_M = np.array([0, 0, F / (R * s)])
    power = np.cross(E_M, b_M)[0] / (2 * M * c / R**3 * MU0)
    np.testing.assert_allclose(
        power, (inductance * F * Fdot + resistance * F**2) / MU0, rtol=2e-13
    )
    # At the cut the outgoing characteristic is E=-v_A*bhat cross b.
    h_T = np.array([2 * np.cos(theta_T), np.sin(theta_T), 0])
    h_T /= np.linalg.norm(h_T)
    E_T = (
        -omega_T
        * M
        / r_T**2
        * np.array([-(np.sin(theta_T) ** 2), 2 * np.sin(theta_T) * np.cos(theta_T), 0])
    )
    b_T = np.array([0, 0, F / varpi_T])
    np.testing.assert_allclose(E_T, -speed * np.cross(h_T, b_T), rtol=2e-13, atol=1e-16)
