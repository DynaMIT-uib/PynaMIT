"""Boundary-first rates, independent of the magnetic-work solve."""

import numpy as np
import pytest
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module
from scipy.special import roots_legendre
from scripts.tools.check_axisymmetric_induction import (
    axisymmetric_boundary_induction,
    axisymmetric_grazing_field,
    grazing_current_audit,
    grazing_current_energy,
)
from scripts.tools.check_gap_reconstruction import potential_trace_operators

from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator


def _manufactured(theta, radius, a, R, rates):
    """Evaluate exact potential and current induction together."""
    xp = get_array_module()
    s, c = xp.sin(theta), xp.cos(theta)
    qdot, betadot = rates
    p = ((a / radius) ** 3 - (a / R) ** 3) / (1 - (a / R) ** 3)
    return xp.stack(
        (
            -betadot * a**3 / (2 * radius**2) * s**2 * c,
            betadot * a**3 / radius**2 * s * c**2,
            -qdot * radius * p * s / 2,
        )
    ), xp.stack(
        (
            qdot * p * c,
            qdot * ((a / radius) ** 3 / 2 + (a / R) ** 3) / (1 - (a / R) ** 3) * s,
            betadot * (a / radius) ** 3 * s**3 / 2,
        )
    )


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("schmidt", [True, False])
def test_boundary_induction_recovers_both_manufactured_rates(polarity, schmidt):
    """Pass only boundary electric fields, not the expected rates."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    rates = xp.asarray([2e-11, -3e-11])
    basis = SHBasis(3, 0, schmidt_quasi_normalized=schmidt)
    normal, evaluate = axisymmetric_boundary_induction(
        basis,
        lambda theta: _manufactured(theta, a, a, R, rates)[0],
        lambda theta: _manufactured(theta, R, a, R, rates)[0],
        inner_radius=a,
        outer_radius=R,
        dipole_moment=polarity * 8e15,
        quadrature_order=12,
    )
    theta = xp.asarray([0.21, 0.81, 1.22, 1.57, 1.92, 2.39, 2.85])
    radii = xp.asarray([a, 1.2 * a, 1.7 * a, 1.3 * a, 1.5 * a, 1.2 * a, R])
    E, rate = evaluate(theta, radii)
    expected_E, expected_rate = _manufactured(theta, radii, a, R, rates)
    np.testing.assert_allclose(E, expected_E, rtol=3e-12, atol=1e-19)
    np.testing.assert_allclose(rate, expected_rate, rtol=3e-12, atol=1e-26)
    grid = SphericalGrid(theta=xp.rad2deg(theta), phi=xp.zeros_like(theta))
    np.testing.assert_allclose(
        basis.scalar_evaluation_operator(grid)(normal[0]), rates[0] * xp.cos(theta), atol=3e-26
    )
    np.testing.assert_allclose(normal[1], 0, atol=1e-28)


def test_boundary_induction_keeps_trailing_experiment_axes():
    """Apply the same geometry to a block of independent rates."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    rates = xp.asarray([[2e-11, 0, -1e-11], [-3e-11, 4e-11, 0]])
    normal, evaluate = axisymmetric_boundary_induction(
        SHBasis(3, 0),
        lambda theta: _manufactured(theta[:, None], a, a, R, rates)[0],
        lambda theta: _manufactured(theta[:, None], R, a, R, rates)[0],
        inner_radius=a,
        outer_radius=R,
        dipole_moment=8e15,
        quadrature_order=12,
    )
    theta = xp.asarray([0.3, 1.2, 1.8, 2.7])
    E, rate = evaluate(theta, 1.2 * a)
    expected = _manufactured(theta[:, None], 1.2 * a, a, R, rates)
    assert normal.shape == (2, 3, 3)
    np.testing.assert_allclose(E, expected[0], rtol=3e-12, atol=1e-19)
    np.testing.assert_allclose(rate, expected[1], rtol=3e-12, atol=1e-25)


def _loaded_state(a, R, polarity=1):
    """Apply the physical loads of an actual magnetic state.

    u=u1*cos(theta)+u2*P2(cos(theta)), v=v2*P2(cos(theta)), and
    b_phi=beta*(a/r)^2*sin(theta). No manufactured electric forcing
    or magnetic-rate correction enters these boundary fields.
    """
    xp = get_array_module()
    etaP, etaH, speed = 0.10, 0.06, 4e5
    u1, u2, v2, beta = 0.4e-9, 0.7e-9, -0.35e-9, 1.3e-9

    def sheet(theta):
        s, c = xp.sin(theta), xp.cos(theta)
        norm = xp.sqrt(1 + 3 * c * c)
        hr, ht = polarity * 2 * c / norm, polarity * s / norm
        Kt, Kp = -beta * s / MU0, (u1 + 3 * u2 * c) * s / MU0
        return xp.stack(
            (
                -etaP * ht * hr * Kt - etaH * ht * Kp,
                etaP * hr * hr * Kt + etaH * hr * Kp,
                etaP * Kp - etaH * hr * Kt,
            )
        )

    def upper(theta):
        s, c = xp.sin(theta), xp.cos(theta)
        norm = xp.sqrt(1 + 3 * c * c)
        Bp = beta * (a / R) ** 2 * s
        # The bounded one-sided ideal extension of the full load.
        return xp.stack(
            (
                -speed * xp.sign(c) * s / norm * Bp,
                speed * 2 * abs(c) / norm * Bp,
                -speed * 3 * v2 * c * s,
            )
        )

    return sheet, upper, (u1, u2, v2, beta)


@pytest.mark.parametrize("polarity", [-1, 1])
def test_loaded_hall_state_closes_local_faraday_without_a_current_fit(polarity):
    """Determine all three magnetic rates from the actual loads."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    sheet, upper, _ = _loaded_state(a, R, polarity)
    _, fields = axisymmetric_boundary_induction(
        SHBasis(64, 0),
        sheet,
        upper,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=polarity * 8e15,
        quadrature_order=128,
    )
    theta = xp.asarray([0.3, 0.7, 1.2, 1.5, 1.9, 2.4, 2.9])
    radius = xp.asarray([1.3, 1.2, 1.3, 1.6, 1.3, 1.2, 1.3]) * a
    for r, electric in ((a, sheet), (R, upper)):
        E, _ = fields(theta, r)
        np.testing.assert_allclose(E, electric(theta), rtol=2e-11, atol=1e-16)

    E, rate = fields(theta, radius)
    h, dr = 2e-5, 2e-5 * a
    Ep, _ = fields(theta + h, radius)
    Em, _ = fields(theta - h, radius)
    Erp, _ = fields(theta, radius + dr)
    Erm, _ = fields(theta, radius - dr)
    curl = xp.stack(
        (
            (xp.sin(theta + h) * Ep[2] - xp.sin(theta - h) * Em[2])
            / (2 * h * radius * xp.sin(theta)),
            -((radius + dr) * Erp[2] - (radius - dr) * Erm[2]) / (2 * dr * radius),
            (
                ((radius + dr) * Erp[1] - (radius - dr) * Erm[1]) / (2 * dr)
                - (Ep[0] - Em[0]) / (2 * h)
            )
            / radius,
        )
    )
    assert float(xp.linalg.norm(curl + rate) / xp.linalg.norm(rate)) < 2e-8
    np.testing.assert_allclose(2 * xp.cos(theta) * E[0] + xp.sin(theta) * E[1], 0, atol=2e-19)


def test_loaded_hall_rate_has_the_physical_energy_balance():
    """Integrate B.B_dot independently of the rate construction."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    sheet, upper, (u1, u2, v2, beta) = _loaded_state(a, R)
    basis = SHBasis(48, 0)
    normal_rate, fields = axisymmetric_boundary_induction(
        basis,
        sheet,
        upper,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=8e15,
        quadrature_order=96,
    )
    potentials = xp.stack((u1 * (basis.n == 1) + u2 * (basis.n == 2), v2 * (basis.n == 2)))
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    traces = normal(potentials)
    solid = SolidHarmonicOperators(basis)
    volume = 0.0
    for r, dr, grid in _dipole_energy_quadrature([a, R], 0, 36, 24):
        theta = xp.deg2rad(xp.asarray(grid.theta))
        B = gap_boundary_field_operator(solid, grid, r, inner_radius=a, outer_radius=R)(traces)
        current = xp.stack(
            (xp.zeros_like(theta), xp.zeros_like(theta), beta * (a / r) ** 2 * xp.sin(theta))
        )
        _, rate = fields(theta, r)
        volume += (
            r
            * r
            * dr
            * xp.einsum("cp,cp,p->", B + current, rate, xp.asarray(grid.area_weights))
            / MU0
        )
    norms = 4 * xp.pi / (2 * xp.asarray(basis.n) + 1)
    below = a**3 / MU0 * xp.sum(norms * traces[0] * normal_rate[0] / basis.n)
    z, w = roots_legendre(48)
    # The upper load contains abs(cos(theta)); split its exact kink.
    mu = np.r_[-(z + 1) / 2, (z + 1) / 2]
    theta, weights = xp.asarray(np.arccos(mu)), xp.asarray(np.pi * np.tile(w, 2))
    s, c = xp.sin(theta), xp.cos(theta)
    K = xp.stack((-beta * s / MU0, (u1 + 3 * u2 * c) * s / MU0))
    g = xp.stack((beta * (a / R) ** 2 * s / MU0, -3 * v2 * c * s / MU0))
    power = a * a * xp.einsum("cp,cp,p->", K, sheet(theta)[1:], weights)
    power += R * R * xp.einsum("cp,cp,p->", g, upper(theta)[1:], weights)
    assert float(power) > 0
    np.testing.assert_allclose(volume + below, -power, rtol=2e-5)


def test_boundary_induction_rejects_nonideal_input():
    """Reject a parallel electric field rather than discarding it."""
    xp = get_array_module()

    def invalid(theta):
        return xp.stack((xp.ones_like(theta), xp.zeros_like(theta), xp.zeros_like(theta)))

    with pytest.raises(ValueError, match="E dot B0"):
        axisymmetric_boundary_induction(
            SHBasis(3, 0),
            invalid,
            invalid,
            inner_radius=1.0,
            outer_radius=2.0,
            dipole_moment=1.0,
            quadrature_order=12,
        )


def test_hall_response_requires_distinct_grazing_current_limits():
    """A degree-one potential exposes a current-space restriction."""
    report = grazing_current_audit((2, 8), quadrature_order=64)
    a = report["geometry"]["inner_radius_m"]
    R = report["geometry"]["outer_radius_m"]
    fc, c = a / R, np.sqrt(1 - a / R)
    expected = 2 * 0.06 * 0.4e-9 * fc**2 / (MU0 * c * np.sqrt(1 + 3 * c * c))
    np.testing.assert_allclose(report["required_grazing_F_rate_jump_T_m_s"], expected, rtol=1e-14)
    np.testing.assert_allclose(
        report["normal_rate_T_s"], [[-2 * 0.1 * 0.4e-9 / (MU0 * a)], [0]], rtol=2e-14
    )
    # At any finite degree, the integrable cap currents have equal
    # integrals. The paired junction adds nothing on either cap.
    currents = DipoleCurrentBasis(8, 0, inner_radius=a, outer_radius=R, dipole_moment=8e15)
    cap_integrals = np.asarray(currents.embedding.to_matrix()).reshape(currents.raw_shape + (-1,))
    np.testing.assert_allclose(cap_integrals[1, 0, 0], cap_integrals[2, 0, 0], atol=3e-16)
    coarse, fine = report["cases"]
    for row in (coarse, fine):
        before = row["paired_junction"]
        after = row["independent_half_sheets"]
        assert before["grazing_F_rate_jump_T_m_s"] == 0
        assert after["state_count"] == before["state_count"] + 1
        assert (
            after["magnetic_rate_relative_energy_error"]
            < before["magnetic_rate_relative_energy_error"] / 5
        )
    assert (
        fine["independent_half_sheets"]["magnetic_rate_relative_energy_error"]
        < coarse["independent_half_sheets"]["magnetic_rate_relative_energy_error"] / 50
    )


def test_grazing_current_mode_has_finite_energy_and_balanced_total_current():
    """Balance volume FAC together with both separating half-sheets."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    c = np.sqrt(1 - a / R)
    energy = 0.0
    for r, dr, grid in _dipole_energy_quadrature([a, R], 0, 96, 24):
        theta = xp.deg2rad(xp.asarray(grid.theta))
        B = axisymmetric_grazing_field(theta, r, inner_radius=a, outer_radius=R)
        energy += r * r * dr * xp.einsum("cp,cp,p->", B, B, xp.asarray(grid.area_weights)) / MU0
    # H=integral B^2/mu0; U=beta^2*H/2. Direct radial integration
    # reduces to int_0^c (1-1/(1+x)^2)/3 dx.
    expected = 8 * np.pi * a * a * R / (3 * MU0) * c * c / (1 + c)
    np.testing.assert_allclose(energy, expected, rtol=2e-12)
    # Each hemisphere has +2*pi*a/mu0 volume current and the opposite
    # sheet current on EVERY interior sphere. Ampere: I=2*pi*[F]/mu0.
    r = 1.3 * a
    mu_h = np.sqrt(1 - r / R)
    z, w = roots_legendre(32)
    mu = (1 + mu_h + (1 - mu_h) * z) / 2
    dmu = (1 - mu_h) * w / 2
    volume_per_cap = 2 * np.pi * r * r * np.sum(dmu * 2 * a * R * mu / (MU0 * r**3))
    sheet_per_cap = -2 * np.pi * a / MU0
    np.testing.assert_allclose(volume_per_cap + sheet_per_cap, 0, atol=0.1)
    assert volume_per_cap > 0
    # At R the two half-sheets meet at the grazing circle. The
    # magnetic jump supplies their limiting normal-current line term.
    upper_line_current = -4 * np.pi * a / MU0
    np.testing.assert_allclose(2 * volume_per_cap + upper_line_current, 0, atol=0.1)


def test_boundary_induction_allows_the_same_callback_on_both_spheres():
    """Boundary location is geometry, not callable identity."""
    xp = get_array_module()

    def electric(theta):
        s, c = xp.sin(theta), xp.cos(theta)
        return 1e-4 * xp.stack((-s * s, 2 * s * c, s))

    _, fields = axisymmetric_boundary_induction(
        SHBasis(2, 0),
        electric,
        electric,
        inner_radius=6.5e6,
        outer_radius=13e6,
        dipole_moment=8e15,
        quadrature_order=12,
    )
    theta = xp.asarray([0.3, 1.2, 1.9, 2.8])
    for r in (6.5e6, 13e6):
        np.testing.assert_allclose(fields(theta, r)[0], electric(theta), rtol=3e-13, atol=1e-18)


def test_grazing_current_has_an_exact_hall_free_decay():
    """Check unforced finite-time decay with unequal cap limits."""
    xp = get_array_module()
    a, R, M, etaP, speed, time = 6.5e6, 13e6, 8e15, 0.1, 4e5, 8.0

    def decay(f):
        cI, cM = xp.sqrt(1 - f), xp.sqrt(1 - R / a * f)
        return (
            (2 * etaP * cI / (MU0 * (4 - 3 * f)) + speed / xp.sqrt(4 - 3 * R / a * f))
            * (cI + cM)
            / (R - a)
        )

    def field(theta, radius):
        f = a / radius * xp.sin(theta) ** 2
        cap = f < a / R
        # Closed current is exactly zero; the cap decay is evaluated
        # only on its domain, with no continuation above grazing.
        indices = xp.flatnonzero(cap)
        current = axisymmetric_grazing_field(theta, radius, inner_radius=a, outer_radius=R)
        values = xp.concatenate(
            (xp.exp(-decay(f[indices]) * time), xp.ones(theta.size - indices.size))
        )
        restore = xp.argsort(xp.concatenate((indices, xp.flatnonzero(~cap))))
        return current * values[restore]

    def sheet(theta):
        s, c = xp.sin(theta), xp.cos(theta)
        Kt = -field(theta, a)[2] / MU0
        return (
            etaP * Kt / (1 + 3 * c * c) * xp.stack((-2 * c * s, 4 * c * c, xp.zeros_like(theta)))
        )

    def upper(theta):
        s, c = xp.sin(theta), xp.cos(theta)
        Bp = field(theta, R)[2]
        return (
            speed
            * Bp
            / xp.sqrt(1 + 3 * c * c)
            * xp.stack((-xp.sign(c) * s, 2 * abs(c), xp.zeros_like(theta)))
        )

    normal, evaluate = axisymmetric_boundary_induction(
        SHBasis(1, 0),
        sheet,
        upper,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        quadrature_order=12,
    )
    np.testing.assert_array_equal(normal, np.zeros((2, 1)))
    theta = xp.asarray([0.2, 0.5, 2.7, 2.95])
    r = 1.3 * a
    E, rate = evaluate(theta, r)
    np.testing.assert_allclose(
        rate, -field(theta, r) * decay(a / r * xp.sin(theta) ** 2), rtol=3e-13, atol=1e-16
    )
    # Across each separating half-sheet only the normal electric
    # field jumps: the phi component is zero, the other is grad(psi).
    np.testing.assert_array_equal(E[2], xp.zeros(theta.size))


def test_grazing_current_cross_energy_matches_a_volume_integral():
    """Retain cross energy; nonzero Fourier modes cancel."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=8e15)
    cross, _ = grazing_current_energy(currents, quadrature_order=64)
    integrated = xp.zeros(currents.coefficient_count)
    for r, dr, grid in _dipole_energy_quadrature([a, R], 1, 48, 24):
        theta = xp.deg2rad(xp.asarray(grid.theta))
        grazing = axisymmetric_grazing_field(theta, r, inner_radius=a, outer_radius=R)[2]
        field = currents.toroidal_field_operator(grid, r, quadrature_order=48).to_array()[2]
        integrated += (
            r
            * r
            * dr
            / MU0
            * xp.einsum("pk,p,p->k", field, grazing, xp.asarray(grid.area_weights))
        )
    assert float(xp.linalg.norm(cross)) > 0
    assert float(xp.linalg.norm(cross - integrated) / xp.linalg.norm(cross)) < 2e-7
