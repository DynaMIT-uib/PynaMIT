"""Fixed remote excitation across moving cuts in a radial plasma."""

import numpy as np
import pytest
from experiments.gap_native.radial_transfer import radial_exterior_transfer, radial_fast_jump
from kompe.constants import EARTH_RADIUS_M, MU0
from kompe.math import get_array_module
from scipy.integrate import solve_ivp
from scipy.special import spherical_kn

from pynamit.simulation.electrodynamics.alfven import radial_cold_plasma_admittance


def test_loaded_cut_matches_bessel_fields():
    """Check both transport factors and the sign of vacuum storage."""
    xp = get_array_module()
    n = xp.asarray([1, 2, 8, 20])[:, None]
    a, b, v = 1.3e7, 2.2e7, 1e6
    s = xp.asarray([0.1, 0.01 + 0.2j, 0.03 - 1.0j])
    jump, transfer = radial_exterior_transfer(n, a, b, v, s)
    assert jump.shape == transfer.shape == (2, 4, 3)
    full = radial_cold_plasma_admittance(n, a, v, s).diagonal().reshape(jump.shape)
    np.testing.assert_allclose(jump[0], full[0], rtol=2e-14)
    np.testing.assert_allclose(jump[1] + n / (MU0 * s * a), full[1], rtol=2e-14)
    np.testing.assert_allclose(radial_fast_jump(n, s * a / v), MU0 * v * jump[1], rtol=2e-14)
    assert xp.all(jump.real > 0)
    # SciPy reference evaluated on the CPU.
    ell, p = np.asarray(n), np.asarray(s)
    wave = b * spherical_kn(ell, p * b / v) / (a * spherical_kn(ell, p * a / v))
    np.testing.assert_allclose(transfer[1], wave, rtol=4e-13)
    np.testing.assert_allclose(
        transfer[0], np.broadcast_to(np.exp(-p * (b - a) / v), wave.shape), rtol=2e-14
    )


def test_quasistatic_drive_and_jump():
    """Preserve tiny inertial jumps and geometric source attenuation."""
    n = np.array([1, 4, 100])
    a, b, v = 1e7, 2e7, 1e6
    x = 2e-13
    jump, transfer = radial_exterior_transfer(n, a, b, v, x * v / a)
    np.testing.assert_allclose(MU0 * v * jump[1], x / (2 * n - 1), rtol=3e-13)
    np.testing.assert_allclose(transfer[1], (a / b) ** n, rtol=3e-13)


@pytest.mark.parametrize("degree", [1, 4, 8])
@pytest.mark.parametrize("period", [60, 10, 5])
def test_hall_sheet_independent_of_cut(degree, period):
    """Shoot from a loaded RI to four cuts with the same outer sheet."""
    R, v = EARTH_RADIUS_M, 1e6
    s = (1 + 2j * np.pi) / period
    k, Z = s * R / v, MU0 * v
    ri = 6500e3 / R
    cuts = np.array([1.5, 2.0, 2.98, 4.0])
    L = np.array([0, degree * (degree + 1)])

    def radial_ode(h, fields):
        # h = r/R. The columns span both independent RI voltages.
        u, w = fields.reshape(2, 2, 2)
        return np.stack((-k * w, -(k + L[:, None] / (k * h**2)) * u)).ravel()

    # At RI the sheet has 5 S Pedersen and 8 S Hall conductance.
    # Include the regular interior potential in the fast channel.
    load = np.array([[5, -8], [8, 5]], dtype=complex)
    load[1, 1] += (degree + 1) / (Z * k * ri)
    start = np.vstack((np.eye(2), -Z * load))
    sol = solve_ivp(
        radial_ode,
        (ri, cuts[-1]),
        start.ravel(),
        method="DOP853",
        t_eval=cuts,
        rtol=2e-13,
        atol=1e-14,
    )
    assert sol.success
    # Independently drive shear and fast channels with b*K = 1 A.
    # A matrix of RI responses retains all phases and Hall conversion.
    answers = []
    for h, fields in zip(cuts, sol.y.T, strict=True):
        u, w = fields.reshape(2, 2, 2)
        jump, transfer = radial_exterior_transfer(degree, R * h, R * cuts[-1], v, s)
        potential = np.array([0, degree / (k * h)])
        outgoing = Z * np.asarray(jump) + potential
        answers.append(np.linalg.solve(w - outgoing[:, None] * u, Z * np.diag(transfer)))
    for answer in answers[:-1]:
        np.testing.assert_allclose(answer, answers[-1], rtol=2e-11, atol=0)

    # Omitting source transport while keeping the correct admittance
    # must change the RI voltage in this driven control.
    _, gain = radial_exterior_transfer(degree, R * cuts[-2], R * cuts[-1], v, s)
    frozen = answers[-2] / np.asarray(gain)
    assert np.linalg.norm(frozen - answers[-1]) > 0.5 * np.linalg.norm(answers[-1])


@pytest.mark.parametrize(
    "args", [(0, 1, 2, 3, 4), (1, 2, 1, 3, 4), (1, 1, 2, 0, 4), (1, 1, 2, 3, 4j)]
)
def test_transfer_domain(args):
    """Reject invalid harmonics, reversed cuts, speed and frequency."""
    with pytest.raises(ValueError):
        radial_exterior_transfer(*args)
