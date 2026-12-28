"""Bound the effect of moving saved northern ReMIX conductances.

Transpose the linear ground measurement once. Each entry then gives
the signed nT per siemens for one cell at one 10 s knot. Fixed electric
field, fixed contribution from all other sources. See SC_OVERLAP.md.
"""

from datetime import datetime

import numpy as np
from kompe.constants import MU0
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from experiments.gap_native.sc_aurora import MIX_RADIUS, pair_frame
from experiments.gap_native.sc_earth import SPHERE
from experiments.gap_native.sc_inverse import minute_response
from pynamit.geomagnetism.kaiju_geopack import kaiju_geopack_sm


def _frame(theta, nlon):
    """SM unit vectors on the northern cap, east longitude from zero."""
    az = np.arange(nlon) * (2 * np.pi / nlon)
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    x, y = np.cos(az), np.sin(az)
    radial = np.stack(np.broadcast_arrays(s * x, s * y, c), axis=-1)
    south = np.stack(np.broadcast_arrays(c * x, c * y, -s), axis=-1)
    east = np.stack((-y, x, np.zeros_like(y)), axis=-1)
    return radial, south, east


def _sample_weights(steps):
    """Two equal 5 s increments per 10 s change, then difference."""
    pairs = steps.reshape(*steps.shape[:-1], -1, 2).mean(axis=-1)
    return -np.diff(pairs, axis=-1, prepend=0, append=0)


def pair_kernel(coords, axis, theta, *, degree=160, delay=45, earth="BC", nlon=360):
    """Transpose the last signed minute change summed over two sites.

    Supply the GEO unit tangent at the pair midpoint, and colatitudes
    in radians. Output axes are time, (east, north), theta, longitude.
    Use the same fixed SM frame, cell weights and Earth memory as the
    forward projection. No local approximation to magnetic propagation.
    """
    up, km, _ = pair_frame(coords)
    mid = up.sum(axis=0)
    mid /= np.linalg.norm(mid)
    if not np.isclose(axis @ mid, 0, atol=1e-10) or not np.isclose(axis @ axis, 1):
        raise ValueError("Expected a unit tangent at the station midpoint.")
    tangent = axis - (mid + up) * (up @ axis / (1 + up @ mid))[:, None]
    rot = kaiju_geopack_sm(datetime(2011, 10, 24, 18, 25)).geo_to_sm_matrix
    direct, image = minute_response(degree, earth=earth, delay=delay)
    direct, image = _sample_weights(direct[-1]), _sample_weights(image[:, -1])
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite Earth response. Check the harmonic cutoff.")
    radial, south, east = _frame(theta, nlon)
    edges = np.r_[0, (theta[1:] + theta[:-1]) / 2, theta[-1]]
    area = -np.diff(np.cos(edges))[:, None] / nlon
    n = np.arange(1, degree + 1)[:, None]
    result = np.zeros((len(direct), 2, len(theta), nlon))
    modes = np.empty((degree, *result.shape[1:]))
    for y, r, z in zip(up @ rot.T, km * 1000, tangent @ rot.T, strict=True):
        a, b = radial @ y, radial @ z
        sy = np.stack(np.broadcast_arrays(south @ y, east @ y))
        sz = np.stack(np.broadcast_arrays(south @ z, east @ z))
        # Mixed source and receiver derivatives of P_l(x dot y).
        # P'_(l+1) - P'_(l-1) = (2l+1) P_l, also at a = 1.
        p0, p1 = 1, a
        d0, d1 = 0, 1
        dd0, dd1 = 0, 0
        for ldeg in range(1, degree + 1):
            modes[ldeg - 1] = area * (d1 * sz + b * dd1 * sy)
            factor = 2 * ldeg + 1
            dd0, dd1 = dd1, dd0 + factor * d1
            d0, d1 = d1, d0 + factor * p1
            p0, p1 = p1, (factor * a * p1 - ldeg * p0) / (ldeg + 1)
        scale = -1e9 * MU0 / (2 * n) * (r / (1000 * MIX_RADIUS)) ** (n - 1)
        response = direct + n / (n + 1) * (SPHERE / r) ** (2 * n + 1) * image
        result += ((scale * response).T @ modes.reshape(degree, -1)).reshape(result.shape)
    return result


def conductance_weights(kernel, theta, et, ep):
    """Apply the transpose of northern Ohm's law at fixed E (V/m)."""
    ke, kn = kernel[:, 0], kernel[:, 1]
    c = np.cos(theta)[:, None]
    d = -2 * c / np.sqrt(1 + 3 * c**2)
    return ke * ep - kn * et / d**2, (ke * et + kn * ep) / d


def relocation_gain(weights, conductances, theta, radius_km, window_s):
    """Upper bound on added nT from moving the stored conductances.

    Maximize independently at every target and time for P and H.
    Stored donors can be reused. Include both ends of the window.
    This relaxes any common, paired or conservative displacement.
    """
    if radius_km < 0 or radius_km > np.pi * MIX_RADIUS or window_s < 0 or window_s % 10:
        raise ValueError("Use a valid arc radius and a nonnegative multiple of 10 s.")
    xyz = _frame(theta, conductances[0].shape[-1])[0]
    tree = cKDTree(xyz.reshape(-1, 3))
    chord = 2 * np.sin(radius_km / (2 * MIX_RADIUS))
    neighbors = tree.sparse_distance_matrix(tree, chord, output_type="coo_matrix").tocsr()
    cols, starts = neighbors.indices, neighbors.indptr[:-1]
    width = 1 + 2 * int(window_s // 10)
    gain = 0.0
    for weight, field in zip(weights, conductances, strict=True):
        flat = field.reshape(len(field), -1)
        low = np.array([np.minimum.reduceat(x[cols], starts) for x in flat]).reshape(field.shape)
        high = np.array([np.maximum.reduceat(x[cols], starts) for x in flat]).reshape(field.shape)
        low = minimum_filter1d(low, width, axis=0, mode="nearest")
        high = maximum_filter1d(high, width, axis=0, mode="nearest")
        gain += np.sum(weight * (np.where(weight > 0, high, low) - field))
    return gain
