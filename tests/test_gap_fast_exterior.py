"""Outgoing fast admittance, lossless shear power and the common cut."""

import numpy as np
import pytest
from experiments.gap_native.continuity_return import RM, sample_radii
from experiments.gap_native.fast_exterior import fast_channels, fast_jump, separate_return
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.matched_study import FILL, TOP, delays, smooth_wave
from kompe.constants import MU0
from scipy.linalg import block_diag

from pynamit.simulation.electrodynamics.alfven import cold_plasma_half_space_admittance

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("angle", [0, 30, 45, 60, 75])
def test_reflected_power(angle):
    """A uniform outgoing fast wave sees no artificial reflection."""
    v, B = 1e6, 3e-5
    s = 1e-13 - 1j
    k = np.sin(np.radians(angle)) / v
    adm = cold_plasma_half_space_admittance([0.0, 0.0, B], B**2 / (MU0 * v**2), [k, 0.0], s)
    fast = MU0 * v * adm(np.array([0.0, 1.0]))[1]
    vacuum = v * k / s
    original = 1 + vacuum
    fixed = fast_jump(s, v * k) + vacuum
    assert abs((fast - fixed) / (fast + fixed)) < 1e-12
    power = abs((fast - original) / (fast + original)) ** 2
    assert power == pytest.approx(np.tan(np.radians(angle) / 2) ** 2, abs=1e-12)


def test_harmonic_fast_radiation():
    """Both signed harmonics must radiate outward above cutoff."""
    f = np.array([0.0, 1.0, 2.0, 3.0])
    y = fast_jump(-2j, f)
    np.testing.assert_allclose(y, fast_jump(2j, f).conj(), atol=1e-15)
    np.testing.assert_allclose(y[:3], [1, (np.sqrt(3) - 1j) / 2, -1j], atol=1e-15)
    assert y[3].real == 0 and y[3].imag < 0
    assert np.all(abs((1 - y) / (1 + y)) <= 1 + 1e-15)


@pytest.mark.parametrize("lossless", [False, True])
def test_projected_load(lossless):
    """Compare the condensed waves with direct voltage projection.

    Use different polarizations on the two ends and a different
    delay on every ray. In the harmonic limit the fast modes are
    evanescent, so all of the incident power has to come back.
    """
    rng = np.random.default_rng(75231)
    rays, rank = 7, 4
    size = rays * 4
    s = 0.7j if lossless else 0.04 + 0.7j
    weight = rng.uniform(0.2, 1.0, rays)
    t = np.linspace(0.1, 4.0, rays)
    d = np.exp(-s * t)
    zero = np.zeros((2 * rays, 2 * rays))
    delays = np.diag(np.repeat(d, 2))
    D = np.block([[zero, delays], [delays, zero]])
    W = np.tile(np.repeat(weight, 2), 2)
    eye = np.eye(size)
    channels = []
    for _ in range(2):
        u = np.linalg.qr(rng.normal(size=(rays * 2, rank)))[0] / np.sqrt(W[: 2 * rays, None])
        channels.append((u.reshape(rays, 2, rank), rng.uniform(1.0, 2.0, rank)))
    U = block_diag(*(u.reshape(rays * 2, rank) for u, _ in channels))
    analysis = U.T * W
    Q = eye - U @ analysis
    omega = np.concatenate([f for _, f in channels])
    y = (np.sqrt(omega**2 + s**2) - omega) / s
    Y = Q @ np.linalg.solve(eye + D, eye - D) @ Q + (U * y) @ analysis
    S = np.linalg.solve(eye + Y, eye - Y)
    if lossless:
        np.testing.assert_allclose(S.conj().T @ (W[:, None] * S), np.diag(W), atol=2e-14)
    else:
        assert np.linalg.eigvalsh(np.diag(W) - S.conj().T @ (W[:, None] * S))[0] >= -1e-14
    # Local feedback has no particular symmetry in the Hall problem.
    R = rng.normal(size=(2, rays, 2, 2)) * 0.1
    feedback = block_diag(*R.reshape(-1, 2, 2))
    expected = np.linalg.solve(eye - S @ feedback, S)
    paired = np.linalg.solve(eye - D @ feedback, D)
    shape = (2, rays, 2, size)
    actual = separate_return(
        channels, s, weight, d[:, None, None], eye.reshape(shape), R, paired.reshape(shape)
    )
    np.testing.assert_allclose(np.vstack(actual).reshape(size, size), expected, atol=3e-14)


@pytest.fixture(scope="module")
def chart():
    """Use the same tube labels for each test."""
    return background("dipole", columns=12)


def test_no_gradient_leakage(chart):
    """No direct fast projection of a gradient applied on either cap."""
    model = assemble(chart, degree=2, order=3, radial=2, cells=8, rows=40, fast_modes=(4, 2))
    for (u, freq), leg in zip(model["fast"], model["legs"][2:], strict=True):
        root = np.linalg.cholesky(leg["terminal"])
        gradient = smooth_wave(leg["side"], leg["q"], leg["terminal_phi"])
        v = np.linalg.solve(root, gradient[..., None])[..., 0]
        work = np.einsum("ijk,ij,i->k", u, v, leg["w"])
        assert np.linalg.norm(work) < 1e-12 * np.sqrt(np.sum(leg["w"][:, None] * v**2))
        assert np.all(freq > 0)
        np.testing.assert_allclose(
            np.einsum("ijk,ijl,i->kl", u, u, leg["w"]), np.eye(len(freq)), atol=1e-12
        )
    for invalid in [(0, 1), (2, 6), (42, 0)]:
        with pytest.raises(ValueError):
            fast_channels(model["legs"][2:], invalid)


def test_cut_and_probes(chart):
    """Recutting with the same source preserves the complex state."""
    s = (1 + 2j * np.pi) / 60
    for cut in (None, 1.5 * RE, RM):
        model = assemble(
            chart,
            degree=2,
            order=4,
            radial=2,
            cells=12,
            rows=18,
            fast_modes=(3, 2),
            arc_top=TOP,
            plasmapause=FILL,
            cut=cut,
            incoming=smooth_wave,
            speed=0,
            sample_apex=sample_radii(RM).ravel() if cut else None,
        )
        x = solve(model, s, return_time=delays(model))
        v = diagnose(model, x, s)
        assert v["open"] > 0 and v["error"] < 1e-11 and v["div"] < 1e-10
        if cut is None:
            ref = x["z"]
        else:
            assert np.linalg.norm(x["z"] - ref) < 1e-10 * np.linalg.norm(ref)
            assert max(np.max(t["error"]) for t in exchange(model, x, s)) < 1e-10


def test_terminal_limits(chart):
    """Treat exact ties and freely escaping channels without damping."""
    model = assemble(chart, degree=2, radial=2, cells=10, order=3, rows=12, fast_modes=(2, 1))
    s = (1 + 2j * np.pi) / 60
    t = model["legs"][2]["q"]
    escape = solve(model, s)
    fixed = solve(model, s, return_time=np.full_like(t, np.inf))
    np.testing.assert_array_equal(escape["z"], fixed["z"])
    tie = solve(model, s, return_time=np.zeros_like(t))
    v = diagnose(model, tie, s)
    assert v["open"] >= 0 and v["error"] < 1e-10


@pytest.mark.parametrize("fast", [None, (2, 1)])
def test_reference_feedback(chart, fast):
    """Replay a pair, then predict a change in the sheet."""
    from experiments.gap_native.global_induction import terminal_fields, with_reference

    opts = dict(
        degree=2,
        radial=2,
        cells=10,
        order=4,
        rows=16,
        fast_modes=fast,
        arc_top=TOP,
        plasmapause=FILL,
        speed=0,
        cut=1.5 * RE,
    )
    s = (1 + 2j * np.pi) / 60
    driven = assemble(chart, **opts, incoming=smooth_wave)
    delay = delays(driven)
    x = solve(driven, s, return_time=delay)
    voltage, current = terminal_fields(driven, x)
    for pedersen in (5.0, 7.0):
        base = assemble(chart, **opts, pedersen=pedersen)
        expected = assemble(chart, **opts, incoming=smooth_wave, pedersen=pedersen)
        ref = with_reference(base, voltage, current)
        y = solve(ref, s, return_time=delay)
        direct = solve(expected, s, return_time=delay)
        v, i = terminal_fields(ref, y)
        work = diagnose(ref, y, s)
        assert work["error"] < 1e-11
        assert max(np.max(t["error"]) for t in exchange(ref, y, s)) < 1e-10
        assert np.linalg.norm(y["z"] - direct["z"]) < 1e-10 * np.linalg.norm(direct["z"])
        assert all(leg["source"] is None for leg in base["legs"][2:])
        w = ref["legs"][2]["w"]
        assert work["open"] - work["injected"] == pytest.approx(
            np.vdot(i, w[None, :, None] * v).real, rel=1e-10
        )
        if pedersen == 5:
            assert abs(work["open"]) < 1e-20 * work["joule"]
            # The same observed pair must replay even for a different
            # choice of incremental response.
            z = solve(ref, s, return_time=2 * delay)
            assert np.linalg.norm(z["z"] - x["z"]) < 1e-10 * np.linalg.norm(x["z"])
        else:
            assert work["open"] > 0.0
    with pytest.raises(ValueError, match="incoming generator"):
        with_reference(driven, voltage, current)
    with pytest.raises(ValueError, match="both cap"):
        with_reference(base, voltage[:1], current)


def test_zero_frequency_fast_jump():
    """Take the DC limit at fixed wave number."""
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(fast_jump(0.0, np.array([0.0, 0.1, 1.0])), [1.0, 0.0, 0.0])
        assert fast_jump(0.0, 0.0) == 1.0
        np.testing.assert_array_equal(fast_jump(np.array([-1j, 0, 1j]), 0.0), [1.0, 1.0, 1.0])


@pytest.mark.parametrize("theta", [0.0, np.pi, 1e-6, np.pi - 1e-6])
def test_tied_shear_with_feedback(theta):
    """A fast channel on both caps decouples at any shear phase."""
    d = np.exp(-1j * theta)
    channels = [(np.array([[[1.0], [0.0]]]), np.array([2.0]))] * 2
    D = np.kron([[0, d], [d, 0]], np.eye(2))
    eye = np.eye(4)
    R = block_diag([[0.2, 0.1], [-0.3, 0.2]], [[0.1, -0.4], [0.1, -0.1]])
    shape = (2, 1, 2, 4)
    waves = np.linalg.solve(eye - D @ R, D)
    S = D.copy()
    S[::2, ::2] = np.eye(2) * np.exp(-1j * np.pi / 6)
    expected = np.linalg.solve(eye - S @ R, S)
    result = separate_return(
        channels,
        1j,
        np.ones(1),
        np.array([[[d]]]),
        eye.reshape(shape),
        np.stack([R[:2, :2], R[2:, 2:]])[:, None],
        waves.reshape(shape),
    )
    np.testing.assert_allclose(np.array(result).reshape(4, 4), expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-7, 0.7])
def test_small_angle_on_tied_caps(angle):
    """Resolve independent polarizations before forming the Gram."""
    from experiments.gap_native.incident_wave import projected_return

    eye = np.eye(12)
    u = eye[0]
    v = np.cos(angle) * eye[6] + np.sin(angle) * eye[7]
    U = np.column_stack((u, v))
    launch = eye.reshape(2, 3, 2, 12)
    # At DC the shear term is twice the projector onto the even
    # combinations. The second polarization disappears at alignment.
    Q = (eye[:2] + eye[6:8]).T[:, : 2 if angle else 1] / np.sqrt(2)
    expected = launch[::-1].reshape(12, 12) - 2 * Q @ Q.T + 2 * U @ U.T
    op = projected_return(0, np.ones(3), U, np.ones(2), 3)
    caps = [(x.reshape(3, 2, 1), np.ones(1)) for x in (u[:6], v[6:])]
    reflected = separate_return(
        caps, 0, np.ones(3), np.ones((3, 1, 1)), launch, np.zeros((2, 3, 2, 2)), launch[::-1]
    )
    for S in (op(eye), np.reshape(reflected, (12, 12))):
        np.testing.assert_allclose(S, expected, atol=1e-13, rtol=0)
        np.testing.assert_allclose(S.T @ S, eye, atol=1e-13, rtol=0)


def test_jump_integer_frequencies():
    """Promote integer frequencies before squaring."""
    f = np.array([256], dtype=np.int16)
    np.testing.assert_allclose(fast_jump(1j, f), 1j / (np.sqrt(256.0**2 - 1) + 256))
