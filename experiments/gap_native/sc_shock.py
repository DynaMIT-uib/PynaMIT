"""Planar upstream control for the 2011-10-24 MAGE event.

Use km, s, nPa. A primitive state is (rho, u, p, *h) with inward
normal velocity u, gas pressure p and transverse field scaled so
that h.h / 2 is magnetic pressure. There is no magnetosphere here.
"""

import numpy as np
from scipy.constants import mu_0, proton_mass
from scipy.optimize import brentq

GAMMA = 5 / 3
RE = 6378.1  # km in this GAMERA archive


def states(n, v, b, p, inward):
    """Project km/s and scale protons/cm^3 and transverse nT."""
    np.testing.assert_allclose(inward @ inward, 1, rtol=1e-12)
    if np.any(abs(b @ inward) > 1e-9):
        raise ValueError("The planar reduction needs zero normal field.")
    return np.column_stack((n * (1e21 * proton_mass), v @ inward, p, b * np.sqrt(1e-9 / mu_0)))


def _wave(total, state):
    """Return signed velocity jump and density ratio for one wave."""
    rho, _, p, *field = state
    b = np.dot(field, field) / 2
    initial = p + b
    if total > initial:
        # Hugoniot with frozen h/rho. Multiply through the pole at r=4.
        a = (GAMMA - 1) / 2

        def residual(r):
            return (total - r * initial) + (r - 1) * ((GAMMA - 2) * b * r - a * (initial + total))

        r = brentq(residual, 1, 4)
        return np.sqrt((total - initial) * (1 - 1 / r) / rho), r
    r = brentq(lambda z: p * z**GAMMA + b * z**2 - total, 0, 1)
    # Integral of c_fast d(log rho), also regular at b=0.
    z = np.cbrt(r)
    x, y = np.sqrt(GAMMA * p + 2 * b * np.array([z, 1]))
    return 2 * (z - 1) * (x * x + x * y + y * y) / ((x + y) * np.sqrt(rho)), r


def shock(upstream, downstream):
    """Solve the perpendicular Riemann problem with a forward shock.

    Return normal speed, common velocity, total pressure and the
    density ratios behind the forward and reverse waves.
    """
    pair = np.asarray([upstream, downstream], dtype=float)
    if not np.all(np.isfinite(pair)) or not np.all(pair[:, [0, 2]] > 0):
        raise ValueError("Need finite states with positive density and pressure.")
    rho, u, p, *field = pair[0]
    initial = p + np.dot(field, field) / 2

    def residual(total):
        return _wave(total, upstream)[0] + _wave(total, downstream)[0] - (downstream[1] - u)

    if residual(initial) >= 0:
        raise ValueError("The leading wave must be compressive.")
    high = 2 * initial
    while residual(high) < 0:
        high *= 2
    total = brentq(residual, initial, high, xtol=1e-14)
    jump, r = _wave(total, upstream)
    return u + jump * r / (r - 1), u + jump, total, r, _wave(total, downstream)[1]


def _magnetic(q):
    return 0.5 * np.sum(q[3:] ** 2, axis=0)


def _conservative(q):
    state = q.copy()
    state[1] *= q[0]
    state[2] = q[2] / (GAMMA - 1) + _magnetic(q) + 0.5 * state[1] * q[1]
    return state


def _primitive(state):
    q = state.copy()
    q[1] /= q[0]
    q[2] = (GAMMA - 1) * (state[2] - _magnetic(q) - 0.5 * state[1] * q[1])
    return q


def _flux(q):
    total = q[2] + _magnetic(q)
    flux = _conservative(q) * q[1]
    flux[1] += total
    flux[2] += q[1] * total
    return flux


def _rate(q, inlet):
    # Limited linear reconstruction. All characteristics enter at
    # the outer wall, so use the left physical flux at every face.
    d = np.diff(q, axis=1)
    left, right = d[:, :-1], d[:, 1:]
    half = (left + right) / 4
    face = q.copy()
    face[:, 1:-1] += np.where(
        left * right > 0,
        np.sign(half) * np.minimum(abs(half), np.minimum(abs(left), abs(right))),
        0,
    )
    _max_speed(face)
    flux = _flux(face)
    flux[:, 1:] = flux[:, :-1] - flux[:, 1:]
    flux[:, 0] = _flux(inlet) - flux[:, 0]
    return flux


def _max_speed(q):
    if not np.all(q[[0, 2]] > 0):
        raise ValueError("Need positive density and gas pressure.")
    fast = np.sqrt((GAMMA * q[2] + 2 * _magnetic(q)) / q[0])
    if not np.all(q[1] > fast):
        raise ValueError("Require superfast solar wind.")
    return np.max(q[1] + fast)


def propagate(times, boundary, distance, samples, cells=256):
    """Advance held inlet states on a uniform grid to probe distances.

    Initialize with the first inlet state. Sample nearest cell centers
    with linear interpolation in time. Return (time, probe, variable).
    """
    times, boundary, distance, samples = map(np.asarray, (times, boundary, distance, samples))
    if (
        times.ndim != 1
        or not times.size
        or boundary.ndim != 2
        or boundary.shape[1] < 3
        or distance.ndim != 1
        or not distance.size
        or samples.ndim != 1
        or not samples.size
        or not all(np.all(np.isfinite(x)) for x in (times, boundary, distance, samples))
        or len(times) != len(boundary)
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(samples) <= 0)
        or samples[0] < times[0]
        or np.any(distance < 0)
        or np.max(distance) <= 0
        or cells < 3
    ):
        raise ValueError("Check inlet times, sample times and grid.")
    boundary = boundary.astype(float)
    _max_speed(boundary.T)
    dx = distance.max() / (cells - 1.5)
    idx = (distance / dx).astype(int)
    q = np.repeat(boundary[0, :, None], cells, axis=1)
    out = np.empty((len(samples), len(distance), q.shape[0]))
    t = times[0]
    i = 0
    while i < len(samples):
        j = np.searchsorted(times, t, side="right") - 1
        inlet = boundary[j]
        end = t + 0.45 * dx / max(_max_speed(q), _max_speed(inlet))
        if j + 1 < len(times):
            end = min(end, times[j + 1])
        step = (end - t) / dx
        state = _conservative(q)
        stage = state + step * _rate(q, inlet)
        updated = _primitive(0.5 * (state + stage + step * _rate(_primitive(stage), inlet)))
        while i < len(samples) and samples[i] <= end:
            w = (samples[i] - t) / (end - t)
            out[i] = ((1 - w) * q[:, idx] + w * updated[:, idx]).T
            i += 1
        q, t = updated, end
    return out


def wind_inlet(wind, moments):
    """Reconstruct the held 28 R_E inlet for the upstream comparison."""
    import h5py

    from .sc_driver import wind_series

    sec, n, v, b, pressures, _ = wind_series(wind, moments)
    with h5py.File(wind) as f:
        plane = np.array([1, -f["ByC"][()], -f["BzC"][()]])
        take = np.isin(f["T"][:] - 64800, sec)
        marker = np.column_stack([f[a + "BS"][:][take] for a in "xyz"])
    inward = -plane / np.linalg.norm(plane)
    advance = (28 - marker @ plane) * RE / np.linalg.norm(v, axis=1)
    times, knots = [], []
    for j in np.flatnonzero((sec >= 960) & (sec <= 2040)):
        # Marker and front velocity change at unshifted file times.
        # The delayed lookup can even revisit an earlier knot.
        shifted = sec - advance[j]
        changes = shifted[(shifted > sec[j]) & (shifted < sec[j + 1])]
        for t in [sec[j], *changes]:
            k = np.searchsorted(shifted, t, side="right") - 1
            if not knots or k != knots[-1]:
                times.append(t)
                knots.append(k)
    return (
        inward,
        np.array(times),
        sec[knots],
        {name: states(n, v, b, p, inward)[knots] for name, p in pressures.items()},
    )
