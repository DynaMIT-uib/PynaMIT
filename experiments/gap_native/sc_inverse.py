"""Equivalent sheet changes from the 24 October 2011 ground records.

A minimum-norm inverse for the observations only. Nothing inferred
here enters the forward solver. Pair the real records with synthetic
observations at identical stations to measure spatial resolution.
"""

import numpy as np
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native.sc_aurora import MIX_RADIUS, equivalent_stream
from experiments.gap_native.sc_earth import PROFILES, SPHERE, reflection
from experiments.gap_native.sc_ground import _positions, ground_rows, minute_means
from experiments.gap_native.sc_replay import TIMES, contour


def resolved_change(coords, changes, radius=MIX_RADIUS):
    """Rotate ground NED changes (site, 3, time) in nT into sheet units.

    Return Cartesian GEO components in A/m. For a perfectly conducting
    ground sphere through a site this is the Poisson average of the
    equivalent sheet at radius (km). With finite conductivity the
    observable also contains the Earth's temporal response.
    """
    lat, lon, rho, z = _positions(coords)
    r = np.hypot(rho, z)
    up = np.column_stack((rho * np.cos(lon), rho * np.sin(lon), z)) / r[:, None]
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    tilt = (lat - np.arctan2(z, rho))[:, None]
    north = changes[:, 0] * np.cos(tilt) - changes[:, 2] * np.sin(tilt)
    k = east[..., None] * north[:, None] - np.cross(up, east)[..., None] * changes[:, 1:2]
    return (1e-9 * r / (1000 * radius * MU0))[:, None, None] * k


def minute_response(degree, earth="BC", delay=45):
    """Map 5 s steps in applied Br to minute changes, with Earth memory.

    Columns are unit steps at every knot after the initial reference.
    Use the same Laplace contour, baseline and filter as in the replay.
    The image uses the perfect-sphere spatial rows minus the external
    rows, leaving a positive reflection factor of one for a perfect
    conductor. Both outputs map increments to four differences.
    """
    t = np.arange(TIMES[0], TIMES[-1] + 1, 5)
    steps = np.tri(len(t))[:, 1:]
    measure = np.diff(minute_means(t, np.eye(len(t)), delay), axis=-1).T
    direct = measure @ steps
    if earth in ("perfect", "external"):
        image = direct if earth == "perfect" else np.zeros_like(direct)
        return direct, np.broadcast_to(image, (degree, *direct.shape))
    _, s, (drive,), recover = contour(t, [steps])
    response = reflection(s, degree, PROFILES[earth])
    image = recover(drive[:, None, :] * response[:, :, None])
    return direct, measure @ image.transpose(1, 0, 2)


def reconstruct(coords, changes, *, power=1, degree=180, earth="BC", delay=45, radius=MIX_RADIUS):
    """Infer filtered applied Br changes (nT) in the ground basis.

    changes has axes (station, NE or NED, four minutes, case), in nT.
    Minimize the sum over steps of the squared sheet change weighted
    by [n(n+1)]**power. Zero minimizes current, one its radial curl.
    Output axes are (harmonic, minute, case). radius is in km.
    Return also the observation Gram matrix for station deletion.
    This interpolates noiseless data and requires independent rows.
    """
    y = np.asarray(changes, dtype=float)
    if (
        y.ndim != 4
        or y.shape[1] not in (2, 3)
        or y.shape[2] != 4
        or coords.shape != (3, len(y))
        or not np.isfinite(y).all()
    ):
        raise ValueError("Supply station by NE or NED by four differences by case.")
    if not np.isfinite(power) or power < 0:
        raise ValueError("Use a nonnegative spatial power.")
    direct, image = minute_response(degree, earth, delay)
    regular, n = ground_rows(coords, degree=degree, vertical=y.shape[1] == 3)
    perfect, _ = ground_rows(coords, SPHERE, degree=degree, vertical=y.shape[1] == 3)
    # Inverse squared norm of a unit applied harmonic. Schmidt
    # normalization contributes 1/(2n+1) to the mean on the sphere.
    chi = equivalent_stream(np.ones(len(n)), n, radius)
    variance = (2 * n + 1) / ((n * (n + 1.0)) ** (1 + power) * chi**2)
    space = [r.reshape(-1, len(n)) for r in (regular, perfect - regular)]
    time = [np.broadcast_to(direct, image.shape), image]

    # For each degree the observation is a sum of just two products
    # B X T^T, with X the Br increments for all orders at that degree.
    # Contract the Gram matrix in data space, ordered minute first.
    rows = 4 * space[0].shape[0]
    gram = np.zeros((rows, rows))
    for k in range(degree):
        mask = n == k + 1
        r, j = (b[:, mask] for b in space)
        c, d = direct, image[k]
        v = variance[mask][0]
        cross = np.kron(c @ d.T, r @ j.T)
        gram += v * (np.kron(c @ c.T, r @ r.T) + np.kron(d @ d.T, j @ j.T) + cross + cross.T)

    rhs = y.transpose(2, 0, 1, 3).reshape(rows, -1)
    weights = cho_solve(cho_factor(gram), rhs).reshape(4, -1, y.shape[-1])
    # Apply the adjoint, then observe only the applied minute changes.
    br = np.zeros((len(n), 4, y.shape[-1]))
    for b, t in zip(space, time, strict=True):
        a = (b.T @ weights).transpose(1, 0, 2)
        br += (direct @ t.transpose(0, 2, 1))[n - 1] @ a
    return br * variance[:, None, None], gram


def withheld(gram, changes):
    """Predict each station from the others, omitting all its times.

    The residual at block i equals (G^-1)_ii^-1 (G^-1 y)_i.
    """
    count, dim, minutes, cases = changes.shape
    blocks = (
        np.arange(len(gram)).reshape(minutes, count, dim).transpose(1, 0, 2).reshape(count, -1)
    )
    precision = cho_solve(cho_factor(gram), np.eye(len(gram)))
    data = changes.transpose(2, 0, 1, 3).reshape(len(gram), cases)
    residual = np.linalg.solve(
        precision[blocks[:, :, None], blocks[:, None, :]], (precision @ data)[blocks]
    )
    return changes - residual.reshape(count, minutes, dim, cases).transpose(0, 2, 1, 3)
