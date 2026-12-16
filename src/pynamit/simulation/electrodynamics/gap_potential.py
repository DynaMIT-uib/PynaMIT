"""Reconstruct a continuous voltage on the field-line coordinates.

On either sphere W = -R (E_t + dA_t/dt) is an angular gradient in
volts. A sheet can change its transverse component at a footprint.
Use one scalar trace and independent one-sided slopes. Project the
pulled-back one-form on the reference sphere, where longitude modes
decouple. Return the mismatch in physical components on the actual
sphere. No current or magnetic degree of freedom is changed here.
"""

import numpy as np
from numpy.polynomial import legendre

from pynamit.simulation.electrodynamics.gap_stream import stream_profiles


def _profiles(x, edge, degree):
    """Return values and x derivatives for x = sin(label latitude)."""
    if edge == 0:
        # Upper legs share one value at grazing. The Mie potential
        # includes induction, so its derivative need not vanish there.
        f = np.zeros((len(x), 2 * degree + 1))
        df = np.zeros_like(f)
        f[:, 0] = 1
        primitive = legendre.legint(np.eye(degree), lbnd=-1) / 2
        for side, sign in enumerate((-1, 1)):
            rows = x < 0 if side == 0 else x >= 0
            cols = slice(1 + side * degree, 1 + (side + 1) * degree)
            t = 2 * sign * x[rows] - 1
            f[rows, cols] = legendre.legvander(t, degree) @ primitive
            df[rows, cols] = sign * legendre.legvander(t, degree - 1)
        return f, df

    # The lower scalar uses exactly the continuous stream space.
    f = np.empty((len(x), 3 * degree + 1))
    df = np.empty_like(f)
    region = np.sign(x) * (abs(x) > edge)
    for k in (-1, 0, 1):
        rows = region == k
        if np.any(rows):
            f[rows], df[rows] = stream_profiles(x[rows], edge, degree, k)
    return f, df


def _modes(x, edge, degree, order):
    """Yield voltage, south derivative and east derivative per i."""
    f, df = _profiles(x, edge, degree)
    x = x[:, None]
    s = np.sqrt(1 - x**2)
    yield f, -s * df, np.zeros_like(f)
    for m in range(1, order + 1):
        a = 2 - m % 2
        south = s ** (a - 1) * (a * x * f - s**2 * df)
        yield s**a * f, south, m * s ** (a - 1) * f


def project_voltage(x, edge, gradient_map, area, W, degree):
    """Fit the angular gradient W (south, east) on full longitude rows.

    The columns run eastward from zero, equally spaced. Omit the
    Nyquist frequency, whose sine cannot be sampled independently.
    For the zonal mode fix the first edge value while fitting, then
    set the physical area mean to zero. The last axis holds snapshots.
    """
    columns = len(area) // len(x)
    order = min(degree, (columns - 1) // 2)
    # A = J^(-T) takes label gradients to physical gradients.
    (a, b), (c, d) = gradient_map
    det = a * d - b * c
    if np.any(det <= 0):
        raise ValueError("The surface voltage requires an oriented coordinate map.")
    south, east = W
    pullback = (
        np.stack((d[:, None] * south - b[:, None] * east, a[:, None] * east - c[:, None] * south))
        / det[:, None]
    )
    weights = (area * det).reshape(len(x), columns).mean(axis=1)
    weight = np.sqrt(np.tile(weights / weights.mean(), 2))[:, None]
    modes = np.fft.rfft(pullback.reshape(2, len(x), columns, -1), axis=2, norm="forward")
    count = (2 if edge == 0 else 3) * degree + 1
    coefficients = np.zeros((order + 1, count, W.shape[-1]), complex)
    for m, (_, south, east) in enumerate(_modes(x, edge, degree, order)):
        first = int(m == 0)
        G = np.vstack((south, east))[:, first:]
        target = np.vstack((modes[0, :, m], -1j * modes[1, :, m]))
        solution, _, rank, _ = np.linalg.lstsq(weight * G, weight * target, rcond=None)
        if rank < G.shape[1]:
            raise ValueError("Reduce potential_degree or increase the surface sampling.")
        coefficients[m, first:] = solution
    voltage, gradient = voltage_on_rows(x, edge, gradient_map, degree, coefficients)
    mean = np.average(voltage, weights=area, axis=0)
    coefficients[0, : 1 if edge == 0 else 2] -= mean
    return coefficients, voltage - mean, gradient


def voltage_on_rows(x, edge, gradient_map, degree, coefficients):
    """Evaluate voltage and angular gradient on a product grid."""
    columns = gradient_map.shape[-1] // len(x)
    order = len(coefficients) - 1
    if 2 * order >= columns:
        raise ValueError("Resolve both phases of every voltage order.")
    values = np.zeros((3, len(x), order + 1, coefficients.shape[-1]), complex)
    for m, (f, south, east) in enumerate(_modes(x, edge, degree, order)):
        values[0, :, m] = f @ coefficients[m]
        values[1, :, m] = south @ coefficients[m]
        values[2, :, m] = 1j * (east @ coefficients[m])
    wave = np.fft.irfft(values, n=columns, axis=2, norm="forward")
    samples = wave.reshape(3, -1, coefficients.shape[-1])
    return samples[0], np.einsum("abp,bpt->apt", gradient_map, samples[1:])


def voltage_at_points(x, longitude, edge, degree, coefficients):
    """Sample voltage at paired labels, with longitude in radians."""
    f, _ = _profiles(x, edge, degree)
    s = np.sqrt(1 - x**2)
    value = f @ coefficients[0, :, 0].real
    for m, phase in enumerate(coefficients[1:, :, 0], 1):
        value += 2 * s ** (2 - m % 2) * (np.exp(1j * m * longitude) * (f @ phase)).real
    return value
