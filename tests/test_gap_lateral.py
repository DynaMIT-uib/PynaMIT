"""Independent pressure, sound, causal timing and work checks."""

import numpy as np
import pytest
from experiments.gap_native.mage_lateral import (
    GAMMA,
    acoustic_impedance,
    interchange,
    pressure_kernel,
    sound_modes,
)
from experiments.gap_native.mage_lateral_gap import (
    LATITUDE,
    close_junction,
    legs,
    pressure_admittance,
    response,
    shear_admittance,
    wind_gap,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_signed_entropy_exchange():
    """Displace entropy and integrate the cell FAC."""
    # Increasing north latitude, negative radial B. For constant
    # F the launch Chi=cos(m phi) translates p by -Chi_phi/F.
    m, F = 3, 2.5
    p, a, b = 0.1, 1.1, -0.7
    phi = np.arange(96) * 2 * np.pi / 96
    V, P = np.exp(a * p), np.exp(b * p)
    u = m * np.sin(m * phi) / F
    eps = 1e-5

    # The outward pressure current at fixed p is -V_p P_phi/F.
    # Compare its cosine moment by parts after a finite displacement.
    def moment(d):
        moved = np.exp((GAMMA * a + b) * (p - d * u)) / V**GAMMA
        return -2 * a * V * m * np.mean(np.sin(m * phi) * moved) / F

    tangent = (moment(eps) - moment(-eps)) / (2 * eps)
    assert tangent == pytest.approx(interchange(V, P, a, b) * m**2 / F**2, rel=1e-9)
    assert interchange(V, P, a, -GAMMA * a) == 0
    assert interchange(V, P, a, -2 * GAMMA * a) < 0
    assert interchange(V, P, a, b, beta=0.4) == pytest.approx(
        P * V * (b + GAMMA * a) * (a - 0.2 * b) / (1 + 0.2 * GAMMA)
    )


def test_uniform_tube_single_acoustic_mode():
    """A sinusoidal shift excites only the exact first sine mode."""
    z = np.linspace(0, 1, 129)
    B, V, rho, P = 2.0, 3.0, 5.0, 6.0
    shift = 7 * np.sin(np.pi * z)
    w2, mass, edge = sound_modes(z, B + 0 * z, rho + 0 * z, shift, V, P)
    exact = (np.pi / (B * V)) ** 2 * GAMMA * P / rho
    assert w2[0] == pytest.approx(exact, rel=6e-5)
    assert mass[0] == pytest.approx(rho * V * 49 / 2)
    assert mass[1:].sum() + edge < 1e-17
    s = 0.17 + 1.2j
    Z = acoustic_impedance(s, w2, mass, edge, keep=1)
    assert Z == pytest.approx(mass[0] * s * exact / (s * s + exact), rel=1e-4)
    assert Z.real > 0


def test_parallel_force_and_energy():
    """Verify modal elimination against the independent nodal solve."""
    z = np.linspace(0, 1, 33) ** 1.3
    B, rho, h = 2 + z, 1 + z**2, np.cos(3 * z)
    V, P = 2.0, 7.0
    w2, mass, edge = sound_modes(z, B, rho, h, V, P)
    dz = np.diff(z)
    w = rho * V * (np.r_[dz, 0] + np.r_[0, dz]) / 2
    A = (B * V)[:, None] * np.eye(len(z))[:, 1:-1]
    D = np.diff(np.eye(len(z)), axis=0)[:, 1:-1]
    S = GAMMA * P * V * D.T @ (D / dz[:, None])
    for s in (0.05 + 0.1j, 1j, 0.2 + 9j):
        eta = np.linalg.solve(S + s**2 * A.T @ (w[:, None] * A), -(s**2) * A.T @ (w * h))
        force = s * np.dot(h * w, h + A @ eta)
        assert acoustic_impedance(s, w2, mass, edge) == pytest.approx(force, rel=2e-10)
        total = np.dot(w, abs(s * (h + A @ eta)) ** 2) + np.vdot(eta, S @ eta).real
        assert force.real * abs(s) ** 2 == pytest.approx(s.real * total, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("sound", [False, True])
def test_discrete_center_reflection(sound):
    """Compare to an analytic bilinear impedance and propagation."""
    tau = np.linspace(0, 8, 129)[None, :]
    y = 1.6
    spring = np.array([0.27])
    modes = (np.array([[0.6]]), np.array([[0.15]]), np.array([0.02])) if sound else None
    kernel = pressure_kernel(
        tau, np.full_like(tau, y), spring, count=8, bins=160, step=1.0, modes=modes, pair=True
    )
    # Symmetric excitation, identical uniform lines. Both before
    # and after central reflection the wave takes four ticks.
    np.testing.assert_allclose(kernel[:8], 0.0, atol=5e-15)
    for s in (0.3, 0.2 + 0.4j, 0.18 + 1j):
        h = 2 * np.tanh(s / 2)
        load = spring / h
        if sound:
            load = load + acoustic_impedance(h, *modes)
        gain = (2 * y - load) / (2 * y + load)
        numerical = np.exp(-s * np.arange(len(kernel))) @ kernel[:, 0]
        np.testing.assert_allclose(numerical / np.sqrt(y), gain[0] * np.exp(-8 * s), atol=1e-11)
    with pytest.raises(ValueError, match="stable"):
        pressure_kernel(tau, np.full_like(tau, y), -spring, count=8, bins=16)


def test_gap_with_tied_edges_and_parallel_motion():
    """Test wind work and reciprocity on uniform rays."""
    re = 6378100.0
    system = wind_gap(re)
    lat, lon = np.meshgrid(LATITUDE, np.arange(15, 360, 30))
    n = lat.size
    shape = n, 33
    xyz = np.zeros((*shape, 3))
    xyz[..., 0] = 1.5 * re
    paths = dict(
        lat_deg=lat.ravel(),
        lon_deg=lon.ravel(),
        valid=np.ones(n, bool),
        ca_m_s=np.full(n, 1e6),
        va_m_s=np.full(shape, 1e6),
        xyz_m=xyz,
        B_T=np.ones(shape) * 1e-5,
        br_T=np.ones(shape) * -5e-6,
        width_m=np.full(shape, 1e7),
        s_m=np.broadcast_to(np.linspace(0, 1e7, 33), shape),
    )
    tubes = dict(
        index=np.arange(n),
        flux=np.full(n, 3e8),
        stiffness=np.full(n, 1e6),
        omega2=np.full((n, 1), 0.02),
        mass=np.full((n, 1), 1e7),
        edge_mass=np.zeros(n),
    )
    line = legs(system, paths, tubes, count=4)
    G = line["pressure_gradient"]
    s = 0.01 + 0.03j
    pressure = pressure_admittance(tubes, G, s, sound=1)
    # No azimuthal derivative means no entropy displacement.
    m0 = [j for j, ix in enumerate(line["north"]) if system["interface"]["labels"][ix][0] == 0]
    np.testing.assert_array_equal(pressure[m0], 0)
    shear = shear_admittance(line, s)
    K = line["K"]
    R, _ = close_junction(shear, pressure, K)
    np.testing.assert_allclose(K @ R, (K @ R).T, atol=1e-9)
    assert np.linalg.eigvalsh(K - R.conj().T @ K @ R).min() > 0
    state = response(system, line, shear, pressure, s)
    assert state["defect"] < 1e-10 and state["residual"] < 1e-9
    assert state["pressure_work"] > 0
    assert np.linalg.norm(line["edge_drop"] @ state["incoming"]) > 1e-5


def test_both_terminal_channels():
    """Independent equal and opposite voltages on a uniform leg."""
    s = 0.2 + 0.5j
    y = 1.7
    length = 3.0
    dt = np.full((1, 6), length / 6)
    ends = np.full((1, 2), y)
    gradient = np.full((1, 2, 1, 1), np.sqrt(y))
    line = dict(
        north=np.array([0]),
        branches=[(np.array([k]), dt, np.full_like(dt, y), ends, gradient) for k in (0, 1)],
    )
    Y = shear_admittance(line, s)
    a = y / np.tanh(s * length)
    b = -y / np.sinh(s * length)
    np.testing.assert_allclose(Y, [[a, 0, b], [0, a, b], [b, b, 2 * a]], rtol=1e-12)
    R, _ = close_junction(Y, np.zeros((1, 1)), np.eye(2) * y)
    np.testing.assert_allclose(R, np.exp(-2 * s * length) * np.eye(2)[::-1], atol=1e-13)


def test_power_kernel_on_unequal_ends():
    """Check causality, reciprocal work and prefix power."""
    tau = np.array([np.linspace(0, 15.5, 65)])
    Y = 1 + np.sin(tau / 12)
    spring = np.array([0.08])
    modes = (np.array([[0.07, 1.3]]), np.array([[0.2, 0.04]]), np.array([0.01]))
    args = dict(count=8, bins=80, step=2.0, modes=modes)
    R = pressure_kernel(tau, Y, spring, **args)[:, 0]
    np.testing.assert_allclose(R, R.transpose(0, 2, 1), atol=1e-13)
    np.testing.assert_array_equal(R[:7, 0, 1], 0)
    pair = pressure_kernel(tau, Y, spring, **args, pair=True)[:, 0]
    np.testing.assert_allclose(R @ np.sqrt(Y[0, [0, -1]]), pair, atol=1e-13)
    b = np.random.default_rng(12).normal(size=(80, 2))
    a = np.zeros_like(b)
    for i, matrix in enumerate(R):
        a[i:] += b[: len(b) - i] @ matrix.T
    assert np.min(np.cumsum(np.sum(b**2 - a**2, axis=-1))) >= 0
