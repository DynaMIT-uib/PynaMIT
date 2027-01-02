"""Check the two interior responses against analytic dipole limits."""

import json

import numpy as np
import pytest
from experiments.gap_native import interior_response as I
from experiments.gap_native import magnetic_continuity as M
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RATE = 2j * np.pi / 180


def test_empty_layer():
    """Recover both axial winds on open and closed tubes."""
    z = 0.09
    for closed in (False, True):
        q = (1 + z * z if closed else 1 - z * z) / I.RM
        F = I.axial(z, RATE, 5e5, 0, 0, closed=closed)[0]
        reference = [
            M.axial_current(1 / q, not closed, transfer, "original") for transfer in (True, False)
        ]
        np.testing.assert_allclose(F, reference, rtol=2e-13)


@pytest.mark.parametrize("strength,drag", [(0, 0), (0.5, 0), (1, 0), (1, 0.01)])
def test_endpoint_derivative(strength, drag):
    """Check radial pole coefficients by a one-sided differentiation."""
    args = RATE, 5e5, strength, drag
    F = I.axial(0, *args)[0]
    closed = I.axial(0, *args, closed=True)[0]
    assert np.all(abs(F - closed) > 8000)
    h = 1e-5
    slope = (-3 * F + 4 * I.axial(h, *args)[0] - I.axial(2 * h, *args)[0]) / (2 * h)
    m = np.sqrt(1 - I.RI / I.RM)
    pole = -m * I.RM / I.RI**3 * slope
    np.testing.assert_allclose(pole, I.axial_pole(*args), rtol=2e-6, atol=1e-17)
    if strength == 1 and not drag:
        np.testing.assert_allclose(pole, 0, atol=1e-17)
    else:
        assert np.min(abs(pole)) > 1e-12


def test_spherical_projection():
    """Check both the harmonic normalization and common-sheet work."""
    x, w = I.G._unit_gauss(64)
    Y, g, h = I.modes(x, 12)
    theta, east = I.horizontal(g, h)
    for take in (slice(0, None, 2), slice(1, None, 2)):
        basis = Y[:, take]
        np.testing.assert_allclose((basis.T * w) @ basis, np.eye(6), atol=1e-12)
    np.testing.assert_allclose((theta.T * w) @ theta + (east.T * w) @ east, np.eye(12), atol=1e-12)
    L, M1 = I.upper_sheet(12, 48)
    L2, M2 = I.upper_sheet(12, 80)
    np.testing.assert_allclose(L, L.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(L)) > 0
    np.testing.assert_allclose(L, L2, atol=1e-11)
    np.testing.assert_allclose(M1, M2, atol=1e-11)


@pytest.mark.parametrize("rate", [0j, RATE, -RATE])
def test_isotropic_logarithmic_shell(rate):
    """Compare every boundary map with the exact two radial powers."""
    n = 10
    conductance = 1.7
    k = rate * MU0 * I.RM
    H = I.radial_equations(n, 48, k, conductance, conductance)
    response, _ = I.radial_maps(H, 6)
    ell = np.arange(1, n + 1)
    s = np.sqrt((ell + 0.5) ** 2 + k * conductance)
    d = I.LOG_DEPTH
    u = s / np.tanh(s * d)
    v = s / np.sinh(s * d)
    # v_D = F'/Sigma, v_T = U'+U, primes in log radius.
    diagonal = np.where(ell % 2, 0.5, -0.5)
    factor = np.where(ell % 2, 1, 1 / conductance)
    exact = np.block(
        [
            [np.diag(factor * (diagonal - u)), np.diag(factor * v * np.exp(d / 2))],
            [np.diag(-factor * v * np.exp(-d / 2)), np.diag(factor * (diagonal + u))],
        ]
    )
    np.testing.assert_allclose(response, exact, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("sign", [1, -1])
def test_archived_winds(sign):
    """Replay the independent calculation with its stored inputs."""
    data = json.loads(I.ARCHIVE.read_text())
    case = next(
        c for c in data["winds"] if c["sgn"] == sign and c["n"] == 24 and c["parallel"] == 10
    )
    rate = sign * RATE
    # The archive kept the positive reactive part for both signs.
    transverse = complex(*case["perp"])
    energy, states, H = I.shell(24, rate, 10, transverse, rows=112, depth=9, samples=7)
    # Test the gap-side magnetic trace at a different Gauss order.
    y, v = np.split(states[-1], 2)
    F, P = y[1::2], v[::2]
    loss, stream = I.upper_sheet(24, 80)
    np.testing.assert_allclose(P, stream @ F, rtol=1e-9, atol=1e-7)
    outward = -np.vdot(F, v[1::2]) + np.vdot(P, -rate * MU0 * I.RM * y[::2])
    np.testing.assert_allclose(outward, np.vdot(F, loss @ F), rtol=1e-10)
    drive, lower, _, upper, bulk = energy
    assert np.min(energy) > 0
    assert abs((lower + upper + bulk) / drive - 1) < 2e-7
    np.testing.assert_allclose(
        energy, [case[k] for k in ("drive", "bottom", "belt", "top", "bulk")], rtol=1e-6
    )
    for location, state in zip(case["loc"], states[::64], strict=True):
        r = location["r"]
        point = I.section(state, H, r, np.sqrt(max(0, 1 - r / I.RM)), rate, 10, transverse)[0]
        reference = np.array(location["center"])
        np.testing.assert_allclose(
            point, reference[:, 0] + 1j * reference[:, 1], rtol=1e-6, atol=2e-8
        )


def test_travelling_winds():
    """Check the signed westward response for a real inertia law."""
    rate = -RATE
    transverse = I.RM * (rate + 0.01) / (MU0 * I.SPEED**2)
    energy, _, H = I.shell(24, rate, 10, transverse, rows=112, depth=9, samples=7)
    # Only the volume law conjugates here. The fixed longitudinal
    # harmonic and Hall terms still distinguish the two directions.
    east = I.radial_equations(24, 112, RATE * MU0 * I.RM, 10, transverse.conjugate())
    np.testing.assert_allclose(H, east.conj(), atol=1e-12)
    # Independent multiple shooting on 64 intervals with four-point
    # Gauss quadrature for the volume work, in MW.
    reference = [12748.27280861, 12053.22784877, 2809.44986440, 402.45112163, 292.59383821]
    np.testing.assert_allclose(energy, reference, rtol=1e-6)
    drive, lower, _, upper, bulk = energy
    assert abs((lower + upper + bulk) / drive - 1) < 2e-7
