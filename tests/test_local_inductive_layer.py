"""Exact local startup layer of a resistive sheet, with no gap inertia.

Potential magnetic half-spaces occupy z>0 and z<0. The background is
vertical, E is along y, x/L is 2pi-periodic, and eta is the Pedersen
resistance. U=V_above-V_below is the magnetic potential jump in T m.
This checks the local high-frequency part of the curved problem, not
its global current, upper impedance or native geometry.
"""

import numpy as np
from kompe.constants import MU0
from kompe.math import diagonal_linear_map, get_array_module
from scipy.special import roots_legendre

from pynamit.workflows.mage.gap import evolve_gap_history


def _sheet_spectrum(n, t, *, length, eta, drive):
    """Solve Faraday plus Ohm for a held square-wave electric drive."""
    xp = get_array_module(n, t)
    decay_rate = 2 * eta / (MU0 * length)
    forcing = 4 * drive / (xp.pi * n)  # positive odd sine modes
    change = -xp.expm1(-decay_rate * n * t)
    potential = -MU0 * length / eta * forcing / n * change
    electric = forcing * xp.exp(-decay_rate * n * t)
    return potential, -2 * electric, electric, forcing


def test_local_layer_satisfies_both_half_spaces_and_sheet_work():
    """Independently check the volume equations, Ohm and energy."""
    xp = get_array_module()
    length, eta, drive = 1e5, 0.2, 0.05
    n = xp.arange(1, 256, 2, dtype=float)
    U, rate, E, forcing = _sheet_spectrum(n, 0.03, length=length, eta=eta, drive=drive)
    K = n * U / (MU0 * length)
    np.testing.assert_allclose(eta * K + forcing, E, atol=1e-17)
    # Above: V=U*cos(nx/L)*exp(-nz/L)/2; below the sign reverses.
    # Both have Br=n*U/(2L) at z=0, Bx_above-Bx_below=n*U/L.
    # E_z=0 supplies ideality for a vertical background.
    x = xp.asarray([0.11, 0.54, 1.31, 2.72, 3.65])

    def magnetic(x, z, coefficients):
        amplitude = n / (2 * length) * xp.exp(-n * abs(z)) * coefficients
        return xp.stack(
            (np.sign(z) * (xp.sin(x[:, None] * n) @ amplitude), xp.cos(x[:, None] * n) @ amplitude)
        )

    def electric(x, z):
        return xp.sin(x[:, None] * n) @ (E * xp.exp(-n * abs(z)))

    # Differentiate sampled fields independently of the analytic rates.
    # x,z here are scaled by L; restore physical spatial derivatives.
    h = 2e-6
    for side in (-1, 1):
        z = side * 0.2
        dx = (magnetic(x + h, z, U) - magnetic(x - h, z, U)) / (2 * h * length)
        dz = (magnetic(x, z + h, U) - magnetic(x, z - h, U)) / (2 * h * length)
        scale = np.linalg.norm(dx) + np.linalg.norm(dz)
        assert np.linalg.norm(dx[0] + dz[1]) < 2e-9 * scale
        assert np.linalg.norm(dz[0] - dx[1]) < 2e-9 * scale
        Bdot = magnetic(x, z, rate)
        minus_curl_E = xp.stack(
            (electric(x, z + h) - electric(x, z - h), -(electric(x + h, z) - electric(x - h, z)))
        ) / (2 * h * length)
        np.testing.assert_allclose(Bdot, minus_curl_E, rtol=2e-8, atol=1e-20)
    # Energy per period per unit y length: sum pi*n*U_n²/(4*mu0).
    energy_rate = xp.sum(xp.pi * n * U * rate / (2 * MU0))
    boundary_work = -xp.pi * length * xp.sum(eta * K**2 + forcing * K)
    np.testing.assert_allclose(energy_rate, boundary_work, rtol=3e-15)
    assert energy_rate > 0  # the external drive supplies this energy


def test_local_layer_matches_the_gap_history_integrator():
    """Exercise the time solve with the governing modal equations."""
    xp = get_array_module()
    length, eta, drive = 1e5, 0.2, 0.05
    n = xp.arange(1, 64, 2, dtype=float)
    times = np.array([0.0, 0.001, 0.03, 0.2])
    _, _, _, forcing = _sheet_spectrum(n, 0, length=length, eta=eta, drive=drive)
    operator = diagonal_linear_map(-2 * eta / (MU0 * length) * n)
    computed = evolve_gap_history(
        operator,
        times[[0, -1]],
        xp.broadcast_to(-2 * forcing[:, None], (n.size, 2)),
        xp.zeros(n.size),
        times,
    )
    expected = _sheet_spectrum(n[:, None], xp.asarray(times), length=length, eta=eta, drive=drive)[
        0
    ]
    np.testing.assert_allclose(computed, expected, rtol=3e-12, atol=1e-17)


def test_local_step_has_poisson_evolution_not_heat_diffusion():
    """Magnetic energy gives exp(-nu|k|t), not artificial k² damping."""
    xp = get_array_module()
    length, eta, drive = 1e5, 0.2, 0.05
    decay_rate = 2 * eta / (MU0 * length)
    n = xp.arange(1, 4096, 2, dtype=float)
    x = xp.asarray([0.005, 0.02, 0.6, 1.9, 3.13, 3.15, 4.3, 6.27])
    for tau in (0.01, 0.1, 0.5):
        _, _, E, _ = _sheet_spectrum(n, tau / decay_rate, length=length, eta=eta, drive=drive)
        exact = 2 * drive / xp.pi * xp.arctan(xp.sin(x) / xp.sinh(tau))
        np.testing.assert_allclose(xp.sin(x[:, None] * n) @ E, exact, rtol=2e-13, atol=2e-16)
        heat = xp.sin(x[:, None] * n) @ (4 * drive / (xp.pi * n) * xp.exp(-(n**2) * tau))
        assert np.max(abs(heat - exact)) > 0.002


def test_local_step_has_continuous_B_and_integrated_faraday():
    """An initial electric step need not jump magnetic flux."""
    xp = get_array_module()
    length, eta, drive = 1e5, 0.2, 0.05
    decay_rate = 2 * eta / (MU0 * length)
    x = xp.asarray([0.02, 0.4, 1.1, 2.8, 3.2, 5.7])
    nodes, weights = (xp.asarray(v) for v in roots_legendre(128))
    maxima = []
    for tau in (0.2, 0.02, 0.002, 0):
        # Closed form of sum over odd n of (1-exp(-n*tau))*cos(nx)/n.
        # log1p and sinh avoid subtraction of the initial field; no
        # displaced coordinate or finite sheet width is introduced.
        s = xp.sinh(tau / 2)
        B = (
            drive
            / (xp.pi * decay_rate * length)
            * (xp.log1p((s / xp.cos(x / 2)) ** 2) - xp.log1p((s / xp.sin(x / 2)) ** 2))
        )
        time = tau / decay_rate * (nodes + 1) / 2
        sinh = xp.sinh(decay_rate * time)
        curl = (
            2
            * drive
            / (xp.pi * length)
            * sinh
            * xp.cos(x[:, None])
            / (sinh**2 + xp.sin(x[:, None]) ** 2)
        )
        integral = tau / (2 * decay_rate) * (curl @ weights)
        np.testing.assert_allclose(B, -integral, rtol=3e-13, atol=1e-23)
        maxima.append(float(xp.max(xp.abs(B))))
    assert np.all(np.diff(maxima) < 0)
    assert maxima[-1] == 0
