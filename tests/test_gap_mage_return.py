"""Causal and energetic checks of the incremental MAGE shear path."""

import numpy as np
import pytest
from experiments.gap_native.mage_return import (
    advance,
    incoming_wave,
    interval_kernel,
    junctions,
    profile,
    scattering,
    sections,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_two_moments_and_orientation():
    """Check storage, flight and first frequency derivative."""
    t = np.linspace(0, 1, 97) ** 1.4 * 27
    Y = 0.1 + (1 - t / 27) ** 3 + 0.5 * np.sin(t / 4) ** 2
    dt, fine = sections(t, Y, None)
    ends = Y[[0, -1]]
    d, reduced = sections(t, Y, 8)
    np.testing.assert_allclose(
        [d.sum(), d @ reduced, d @ (1 / reduced)], [t[-1], dt @ fine, dt @ (1 / fine)], rtol=1e-13
    )
    rev = sections(t[-1] - t[::-1], Y[::-1], 8)[1]
    np.testing.assert_allclose(rev, reduced[::-1], rtol=1e-12)
    # Exact DC from a common voltage and zero summed current.
    v = np.sqrt(ends / ends.sum())
    dc = 2 * np.outer(v, v) - np.eye(2)
    np.testing.assert_allclose(scattering(d, reduced, ends, 0), dc, atol=1e-14)
    w = 1e-7
    derivative = scattering(dt, fine, ends, w).imag / w
    np.testing.assert_allclose(scattering(d, reduced, ends, w).imag / w, derivative, rtol=2e-10)


def test_time_power_and_return():
    """Repeated lossless junctions reproduce the frequency solution."""
    y = np.array([1.0, 1.2, 3.0, 2.0, 0.75, 0.6, 2.0, 1.5])
    ends = np.array([0.6, 1.2])
    junction = junctions(y, ends)
    dt = 1.25
    rng = np.random.default_rng(16)
    state = rng.normal(size=(len(y), 2))
    for wave in rng.normal(size=(30, 2)):
        returned, future = advance(state, wave, junction)
        np.testing.assert_allclose(
            np.sum(future**2) + returned @ returned, np.sum(state**2) + wave @ wave, rtol=1e-14
        )
        state = future
    kernel = interval_kernel(dt * len(y), y, ends, dt, 512)
    np.testing.assert_array_equal(kernel[: len(y), 0, 1], 0.0)
    assert kernel[len(y), 0, 1] > 0
    np.testing.assert_allclose(kernel, kernel.transpose(0, 2, 1), atol=1e-14)
    omega = np.array([0.0, 0.02, 0.7, 1.4, 0.23 - 0.01j])
    numerical = np.einsum(
        "ft,tij->fij", np.exp(-1j * dt * np.outer(omega, np.arange(len(kernel)))), kernel
    )
    analytic = scattering(np.full_like(y, dt), y, ends, omega)
    np.testing.assert_allclose(analytic, numerical, atol=1e-11)
    np.testing.assert_allclose(
        analytic[:-1].conj().transpose(0, 2, 1) @ analytic[:-1],
        np.broadcast_to(np.eye(2), analytic[:-1].shape),
        atol=1e-12,
    )
    assert np.linalg.norm(analytic[-1], ord=2) < 1.0


def test_interval_means_and_prompt_reflection():
    """A fractional lag splits a pulse by interval overlap."""
    y = np.ones(8)
    kernel = interval_kernel(12.5, y, np.ones(2), 5, 6)
    expected = np.zeros_like(kernel)
    expected[2:4] = np.array([[0, 0.5], [0.5, 0]])
    np.testing.assert_allclose(kernel, expected)
    # Interior impedance jump at 1.5 s. A matched incident end
    # still gets a reflection after 3 s of a 12 s transit.
    kernel = interval_kernel(12, np.r_[1.0, np.full(7, 3.0)], np.array([1.0, 3.0]), 5, 20)
    assert kernel[0, 0, 0] == pytest.approx(-0.5 * (5 - 3) / 5)
    np.testing.assert_array_equal(kernel[:2, 0, 1], 0)
    # Power through a finite horizon is bounded even for two
    # simultaneous, interfering inputs and a noncommensurate clock.
    wave = np.random.default_rng(3).normal(size=(20, 2))
    result = np.zeros_like(wave)
    for lag, h in enumerate(kernel):
        result[lag:] += wave[: len(wave) - lag] @ h.T
    assert np.all(np.cumsum((result**2).sum(axis=1)) <= np.cumsum((wave**2).sum(axis=1)))


def test_metric_and_speed_limit():
    """A conformally expanding ribbon preserves the metric factor."""
    B = np.array([[4.0, 1.0, 4.0]])
    paths = dict(
        valid=np.array([True]),
        ca_m_s=np.array([1e6]),
        B_T=B,
        br_T=-B,
        xyz_m=np.array([[[1.0, 0.0, 0.0]] * 3]),
        lat_deg=np.array([0.0]),
        width_m=2 / np.sqrt(B),
        s_m=np.array([[0.0, 1e6, 3e6]]),
        va_m_s=np.full_like(B, 1e6),
    )
    t, y = profile(paths, 0, "boris")
    np.testing.assert_allclose(t, [0, np.sqrt(2), 3 * np.sqrt(2)])
    np.testing.assert_allclose(y, y[0])
    paths["ca_m_s"][0] = np.nan
    with pytest.raises(ValueError, match="Boris"):
        profile(paths, 0, "boris")
    paths["valid"][0] = False
    with pytest.raises(ValueError, match="southern return"):
        profile(paths, 0)


def test_increment_about_driven_history():
    """Replaying the launch preserves independent forcing."""
    kernel = interval_kernel(15, np.ones(8), np.ones(2), 10, 19)
    rng = np.random.default_rng(923)
    b0, a0 = rng.normal(size=(2, 19, 2))
    np.testing.assert_array_equal(incoming_wave(kernel, b0, b0, a0), a0)
    b = b0.copy()
    b[2, 1] += 2
    expected = a0.copy()
    expected[3:5, 0] += 1
    np.testing.assert_allclose(incoming_wave(kernel, b, b0, a0), expected)
    with pytest.raises(ValueError, match="aligned"):
        incoming_wave(kernel[:-1], b, b0, a0)


def test_finite_wind_spectrum():
    """Compare the analytic waveform with independent quadrature."""
    from experiments.gap_native.mage_return_pulse import pulse_transform
    from scipy.integrate import quad_vec

    s = 0.01 + 1j * np.array([0, 0.05, 2 * np.pi / 60, np.pi / 3])
    exact, _ = quad_vec(lambda t: np.sin(np.pi * t / 60) ** 4 * np.exp(-s * t), 0, 60)
    np.testing.assert_allclose(pulse_transform(s, 60), exact, atol=1e-13)
