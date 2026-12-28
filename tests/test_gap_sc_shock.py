"""Check the planar upstream control independently of the MAGE files."""

import numpy as np
import pytest
from experiments.gap_native.sc_shock import _conservative, _flux, _wave, propagate, shock, states
from scipy.integrate import quad


def test_units_and_orientation():
    """An arbitrary normal requires an actually transverse field."""
    n = np.array([1, 0, 0])
    q = states(np.array([1]), np.array([[400, -50, 30]]), np.array([[0, 10, 0]]), [0.2], n)[0]
    assert q[0] == pytest.approx(1.67262e-6, rel=1e-5)
    assert _flux(q)[1] == pytest.approx(q[0] * 400**2 + 0.2 + 1 / (8 * np.pi))
    with pytest.raises(ValueError, match="normal field"):
        states(np.array([1]), np.array([[400, 0, 0]]), np.array([[1, 0, 0]]), [0.2], n)


@pytest.mark.parametrize("b", [0, 0.2])
def test_rarefaction(b):
    """Compare to quadrature at fixed entropy and frozen flux."""
    q = [1.2, 0, 0.7, np.sqrt(2 * b)]
    r = 0.72
    jump, ratio = _wave(0.7 * r ** (5 / 3) + b * r**2, q)
    exact = quad(lambda s: np.sqrt((5 / 3 * 0.7 * s ** (2 / 3) + 2 * b * s) / 1.2) / s, 1, r)[0]
    assert ratio == pytest.approx(r, abs=1e-11)
    assert jump == pytest.approx(exact, abs=1e-11)


def test_perpendicular_shock():
    """Check a single r=2 shock including all conserved fluxes."""
    # rho=1, p=1, magnetic pressure=0.5. Conservation gives
    # P*=5.75, S-u=sqrt(8.5), and the field doubles.
    q = np.array([1.0, 5.0, 1.0, 0.6, 0.8])
    r = np.array([2.0, 5.0 + np.sqrt(8.5) / 2, 3.75, 1.2, 1.6])
    speed, u, p, forward, backward = shock(q, r)
    np.testing.assert_allclose(
        [speed, u, p, forward, backward], [5 + np.sqrt(8.5), r[1], 5.75, 2, 1], rtol=1e-11
    )
    np.testing.assert_allclose(
        _flux(r) - _flux(q), speed * (_conservative(r) - _conservative(q)), rtol=1e-11
    )


def test_sod():
    """Recover the gamma 5/3 hydro shock and expansion."""
    speed, u, p, r, left = shock([0.125, 0, 0.1], [1, 0, 1])
    np.testing.assert_allclose([speed, u, p], [1.84447, 0.841195, 0.293945], rtol=1e-5)
    assert r > 1 > left


def test_front_time_and_plateau():
    """Compare the evolution with an exact two-wave solution."""
    a = np.array([1.0, 6.0, 1.0, 0.6, 0.8])
    b = np.array([2.0, 7.0, 5.0, 1.2, 1.6])
    speed, u, total, ratio, _ = shock(a, b)
    t = np.arange(0, 0.36, 0.0002)
    y = propagate([0.0, 0.05], [a, b], [1.0], t, 256)[:, 0]
    np.testing.assert_allclose(y[0], a, atol=1e-12)
    assert t[np.argmax(y[:, 1] > (a[1] + u) / 2)] == pytest.approx(0.05 + 1 / speed, abs=0.001)
    center = np.searchsorted(t, 0.05 + 0.5 * (1 / speed + 1 / u))
    np.testing.assert_allclose(y[center, :3], [ratio, u, total - 0.5 * ratio**2], rtol=3e-3)
    np.testing.assert_allclose(y[-1], b, rtol=1e-6)


def test_flow_domain():
    """Reject a subfast inflow instead of extrapolating upwind."""
    with pytest.raises(ValueError, match="superfast"):
        propagate([0, 1], [[1, 4, 1], [1, 1, 1]], [1], [0, 1.1])
    with pytest.raises(ValueError, match="compressive"):
        shock([1, 1, 1], [1, 1, 1])


def test_wind_clock(monkeypatch, tmp_path):
    """Held marker lookup can move backwards as wind speed increases."""
    import h5py
    from experiments.gap_native import sc_driver
    from experiments.gap_native.sc_shock import RE, wind_inlet

    sec = np.arange(0, 3601, 60)
    v = np.zeros((sec.size, 3))
    # Set travel advances of 150 and 70 s on either side of 1860.
    v[:, 0] = -15 * RE / np.where(sec < 1860, 150, 70)
    data = (sec, np.ones_like(sec), v, np.zeros_like(v), {"p": sec / 1000}, 0)
    monkeypatch.setattr(sc_driver, "wind_series", lambda *_: data)
    path = tmp_path / "wind.h5"
    with h5py.File(path, "w") as file:
        file["T"] = sec + 64800
        file["ByC"] = file["BzC"] = 0.0
        file["xBS"] = np.full_like(sec, 13.0)
        file["yBS"] = file["zBS"] = np.zeros_like(sec)
    inward, times, knots, q = wind_inlet(path, None)
    np.testing.assert_allclose(inward, [-1, 0, 0])
    index = np.searchsorted(times, 1860)
    np.testing.assert_allclose(times[index - 1 : index + 2], [1830, 1860, 1910])
    np.testing.assert_array_equal(knots[index - 1 : index + 2], [1980, 1920, 1980])
    np.testing.assert_allclose(q["p"][:, 2], knots / 1000)
