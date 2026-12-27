"""Reciprocity, passivity and time of flight on paired IGRF ports."""

import shutil

import numpy as np
import pytest
from experiments.gap_native import crossing_igrf_echo as echo
from scipy.linalg import eigvalsh

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.skipif(shutil.which("cc") is None, reason="Fixed IGRF uses a native evaluator.")
def test_igrf_band_echo():
    """Test the DC join and every causal return through 40 s."""
    system = echo.wind_system()
    transport = echo.band_transport(system)
    K, R = transport["K"], transport["junction"]
    n = len(K) // 2
    identity = np.eye(len(K))

    # The two hemispherical loads really differ. A pure swap can
    # amplify a wave. A local junction loses power on projection
    # and its two projected DC voltages disagree.
    swap = np.roll(identity, n, axis=0)
    local = transport["local"]
    assert eigvalsh(swap.T @ K @ swap, K).max() > 1.1
    assert eigvalsh(local.T @ K @ local, K).min() < 0.98
    assert np.linalg.norm((identity + local)[:n] - (identity + local)[n:]) > 1e-3

    # At DC every outgoing excitation gives equal joined voltages
    # and opposite currents. Check on the whole resolved space.
    step = 0.25
    delay = echo.half_delay(transport, step)
    D0 = delay.sum(axis=0)
    np.testing.assert_allclose(D0, identity, atol=1e-11)
    dc = D0 @ R @ D0
    voltage, current = identity + dc, K @ (identity - dc)
    np.testing.assert_allclose(voltage[:n], voltage[n:], atol=1e-11)
    np.testing.assert_allclose(current[:n], -current[n:], atol=1e-10)
    np.testing.assert_allclose(eigvalsh(dc.T @ K @ dc, K), 1, atol=1e-11, rtol=0)

    # Positive lag weights totalling K ensure contractivity at
    # all frequencies. Check reciprocity and gain after both
    # propagations at finite frequencies as well.
    work = K @ delay
    np.testing.assert_allclose(work, work.transpose(0, 2, 1), atol=1e-10)
    assert np.linalg.eigvalsh(work).min() > -1e-10
    for omega in (0.1, 1.0, 4.0):
        phase = np.exp(-1j * omega * step * np.arange(len(delay)))
        D = np.einsum("l,lij->ij", phase, delay)
        response = D @ R @ D
        np.testing.assert_allclose(K @ response, response.T @ K, atol=1e-10)
        assert eigvalsh(response.conj().T @ K @ response, K).max() <= 1 + 1e-11

    # Delays are traced per tube. The shortest untied arc fixes
    # a strict lower bound on the arrival of each return.
    assert echo.INTERVAL < transport["flight"].min() < echo.INTERVAL + step
    assert transport["flight"].max() > 2 * echo.INTERVAL
    result = echo.echo_currents(system, transport, step)
    times, line, gain = result["times"], result["terms"], result["gain"]
    assert np.all((gain > 0) & (gain <= 1))
    assert len(line) == 20
    for k, signal in enumerate(line):
        t0 = k * echo.INTERVAL
        np.testing.assert_allclose(signal[:, times <= t0], 0, atol=1e-12)
        if k <= 3:
            assert abs(signal[:, times == t0 + step]).max() > 1e-10

    # The independent solution with the summed incident wave
    # includes every return, including the tail beyond term 3.
    total = result["total"]
    np.testing.assert_allclose(total, line.sum(axis=0), rtol=1e-9, atol=1e-8)
    assert abs(total - line[:4].sum(axis=0)).max() > 0.01 * abs(total).max()
    assert result["recurrence"] < 1e-10
    assert np.all(result["received"] <= result["sent"])
    assert np.all(result["sent"] <= result["emitted"])
    assert 0 < result["received"][-1] < result["sent"][-1] < result["emitted"][-1]

    # Reuse geometry. Refine the complete response on every OCB
    # longitude and common sample, including wave interference.
    coarse = echo.echo_currents(system, transport, 2 * step)
    error = abs(coarse["total"] - total[:, ::2]).max()
    assert error < 0.003 * abs(total).max()
