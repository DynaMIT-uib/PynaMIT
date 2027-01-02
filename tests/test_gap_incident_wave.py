"""Power transfer and passive exterior checks for stiff-line caps."""

import numpy as np
import pytest
from experiments.gap_native.incident_wave import panel_modes, transfer

from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss


def samples(n, columns=4):
    """Return one finite continuous launch for both hemispheres."""
    u, w = _unit_gauss(n // 3)
    profile = (1 + u + 1j * u**4) * np.sqrt(w)
    y = np.concatenate([profile * np.sqrt(a) for a in [u, 1 - u, 1 - u]])
    return np.broadcast_to(y[None, :, None, None], (2, n, columns, 2)).ravel()


@pytest.mark.parametrize("a,b", [(18, 36), (72, 18), (54, 36), (36, 72)])
def test_finite_fields(a, b):
    """Launch a known continuous function and compare point values."""
    y, loss = transfer(samples(a), a, b, modes=6, columns=4)
    np.testing.assert_allclose(y, samples(b), atol=3e-14)
    assert loss < 1e-23


def test_power_and_adjoint():
    """Unitary on shared modes, with loss recorded on the complement."""
    rng = np.random.default_rng(417)
    x, z = [rng.normal(size=(2, 3, n * 4)) + 1j * rng.normal(size=(2, 3, n * 4)) for n in (36, 18)]
    y, loss = transfer(x, 36, 18, modes=6, columns=1)
    v, zero = transfer(z, 18, 36, modes=6, columns=1)
    np.testing.assert_allclose(np.vdot(x, v), np.vdot(y, z), atol=1e-12)
    np.testing.assert_allclose(np.sum(abs(x) ** 2, -1), np.sum(abs(y) ** 2, -1) + loss, rtol=1e-13)
    assert zero.max() < 1e-23
    np.testing.assert_allclose(transfer(v, 36, 18, modes=6, columns=1)[0], z, atol=1e-13)


def test_no_transport_between_panels():
    """A returning-side input cannot leak into the escaping panel."""
    u = np.zeros((2, 18, 2, 2))
    u[1, 6:12, 0, 0] = 1
    y, _ = transfer(u.ravel(), 18, 36, modes=6, columns=2)
    y = y.reshape(2, 36, 2, 2)
    np.testing.assert_allclose(np.linalg.norm(y[1, 12:24, 0, 0]), np.sqrt(6))
    y[1, 12:24, 0, 0] = 0
    assert not np.any(y)


def test_passivity_of_projected_return():
    """Power lost from a unitary return equals its unresolved part."""
    rng = np.random.default_rng(77)
    a = rng.normal(size=72) + 1j * rng.normal(size=72)
    P = panel_modes(36, 6) @ panel_modes(18, 6).T
    np.testing.assert_allclose(P.T @ P, np.eye(18), atol=4e-14)
    u, _ = transfer(a, 18, 36, modes=6, columns=1)
    b = (u.reshape(2, -1)[::-1] * np.exp(1j * np.linspace(0, 11, 72))).ravel()
    v, loss = transfer(b, 36, 18, modes=6, columns=1)
    assert loss > 0
    np.testing.assert_allclose(np.linalg.norm(v) ** 2 + loss, np.linalg.norm(a) ** 2)


@pytest.mark.parametrize("args", [(17, 3), (18, 0), (18, 7), (18, 2.5)])
def test_invalid_panel(args):
    """Reject an unrepresentable subspace."""
    with pytest.raises(ValueError):
        panel_modes(*args)


def test_channels_required():
    """Reject a missing polarization or a wrong longitude count."""
    with pytest.raises(ValueError):
        transfer(samples(18), 18, 36, modes=6, columns=8)


def test_negative_harmonic_fast_return():
    """Only the reflected fast wave returns from an open panel."""
    from experiments.gap_native.incident_wave import projected_return

    a = np.eye(12)[4]
    tau = np.full(3, np.inf)
    f = np.array([1.0])
    b = projected_return(-2j, tau, a[:, None], f, 3)(a)
    np.testing.assert_allclose(b, 1j * (2 - np.sqrt(3)) * a, atol=1e-14)


@pytest.mark.parametrize("s", [0.012, 0.003 + 0.21j, 0.003 - 0.21j])
def test_fine_return_compression(s):
    """Compare to explicit extension, scattering and testing."""
    from experiments.gap_native.fast_exterior import fast_jump
    from experiments.gap_native.incident_wave import projected_return

    rng = np.random.default_rng(48)
    n, m, cols = 36, 18, 2
    U = np.linalg.qr(rng.normal(size=(4 * n * cols, 11)))[0]
    f = np.linspace(0.04, 0.9, U.shape[1])
    tau = np.r_[np.linspace(0.0, 120.0, 24), np.full(12, np.inf)]
    v = rng.normal(size=(5, 4 * m * cols)) + 1j * rng.normal(size=(5, 4 * m * cols))
    op = projected_return(s, tau, U, f, m)
    d = np.r_[np.exp(-s * tau[:24]), np.zeros(12)]

    def delay(a):
        return (a.reshape(2, n, -1)[::-1] * d[:, None]).reshape(a.shape)

    g = transfer(v, m, n, modes=6, columns=cols)[0].T
    X = U + delay(U)
    H = X @ np.linalg.solve(U.T @ X, X.T @ g)
    short = U @ ((2 / (1 + fast_jump(s, f)))[:, None] * (U.T @ g))
    y = delay(g) - H + short
    expected = transfer(y.T, n, m, modes=6, columns=cols)[0]
    np.testing.assert_allclose(op(v), expected, atol=1e-13)
    np.testing.assert_allclose(op(v[0]), expected[0], atol=1e-13)
    assert np.all(np.linalg.norm(op(v), axis=1) <= np.linalg.norm(v, axis=1))


@pytest.mark.parametrize(("s", "t0"), [(0.0, 3.0), (1.0j, 0.0), (1.0j, np.pi)])
def test_projected_return_tied_channels(s, t0):
    """A tied shear current cannot change the scattered wave."""
    from experiments.gap_native.incident_wave import projected_return

    # First polarization on row 0 is fast on both caps. Its orthogonal
    # complement has the unmodified cross-cap delay, including escape.
    eye = np.eye(12)
    tau = np.array([t0, 0.7, np.inf])
    U = eye[:, [0, 6]]
    op = projected_return(s, tau, U, np.array([0.0, 2.0]), 3)
    expected = (
        eye.reshape(12, 2, 3, 2)[:, ::-1]
        * np.array([np.exp(-s * t0), np.exp(-s * 0.7), 0])[:, None]
    ).reshape(12, 12)
    expected[[0, 6]] = 0
    y = s / (np.sqrt(4 + s * s) + 2)
    expected[6, 6] = (1 - y) / (1 + y)
    result = op(eye)
    np.testing.assert_allclose(result, expected, atol=2.0e-14, rtol=0.0)
    assert np.linalg.norm(result, ord=2) <= 1 + 1.0e-14


def test_projected_return_pure_null():
    """An antisymmetric fast column can have (1+D)U = 0 on every row."""
    from experiments.gap_native.incident_wave import projected_return

    q = (np.eye(12)[0] - np.eye(12)[6]) / np.sqrt(2)
    op = projected_return(0.0, np.zeros(3), q[:, None], np.ones(1), 3)
    np.testing.assert_allclose(op(q), q, atol=2.0e-14)
    np.testing.assert_allclose(op(np.eye(12)[2]), np.eye(12)[8], atol=2.0e-14)


@pytest.mark.parametrize("freq", [-1.0, np.nan, np.inf])
def test_projected_return_rejects_nonphysical_frequency(freq):
    """Reject invalid transverse frequencies before scattering."""
    from experiments.gap_native.incident_wave import projected_return

    with pytest.raises(ValueError, match="frequenc"):
        projected_return(1j, np.ones(3), np.eye(12)[:, :1], np.array([freq]), 3)
