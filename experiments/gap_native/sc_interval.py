"""Continuous-time loads for a linear sudden-commencement replay.

Work with consecutive changes of the measured pair (V0, I0). Each
change drives its own ramp, starting at the earlier frame. Once the
ramp has finished, the change persists. Subtracting the initial
frame and holding the last frame are implicit in this construction.
"""

import numpy as np


def ramp_weights(s, seconds, fractions):
    """Laplace weights for one ramp per row of fractions.

    Divide each interval into equally long pieces. Each entry gives
    the signed fraction of the total increment applied in that piece.
    Rows sum to one. Symmetric rows preserve the trapezoidal interval
    integral. Negative entries permit reversals.

    Return (frequency, ramp) weights relative to each ramp's start.
    The derivative is a sequence of boxes. Integrating its transform
    divides by s once, without differencing any terminal voltages.
    """
    s = np.asarray(s)
    f = np.asarray(fractions, dtype=float)
    if s.ndim != 1 or not np.all(np.isfinite(s) & (s.real > 0)):
        raise ValueError("Supply a vector of frequencies with positive real part.")
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a positive interval in seconds.")
    if f.ndim != 2 or not f.shape[1] or not np.allclose(f.sum(1), 1, rtol=0, atol=1e-12):
        raise ValueError("Supply rows of fractions summing to one.")
    z = s * (seconds / f.shape[1])
    box = -np.expm1(-z) / z
    phase = np.exp(-z[:, None] * np.arange(f.shape[1]))
    return (box / s)[:, None] * (phase @ f.T)


def interval_weights(s, seconds, fractions):
    """Include the start time of each consecutive interval.

    The first frame defines time zero. Contract the result against
    the transform responses to the spatial increments. A common
    temporal shape may equivalently be applied after summation over
    the drivers, with the start factors kept inside the sum.
    """
    weights = ramp_weights(s, seconds, fractions)
    return weights * np.exp(-np.asarray(s)[:, None] * seconds * np.arange(weights.shape[1]))


def _simplex(rows):
    """Project each row onto the probability simplex."""
    order = np.sort(rows, axis=1)[:, ::-1]
    offset = (order.cumsum(1) - 1) / np.arange(1, rows.shape[1] + 1)
    return (rows - offset.max(1, keepdims=True)).clip(0)


def timing_bounds(changes, residual, *, tolerance=2e-7, iterations=5000):
    """Bound the best fractional squared-error gain from retiming.

    changes[j, k, :] is the change in the observable if only interval j
    switches to profile k. Choose a convex combination independently
    in each interval. Supply real vectors on the same observation grid,
    with residual = observation minus baseline. No fitting per station.

    Projected acceleration finds a feasible improvement. Minimizing
    the tangent to the convex loss over each simplex separately bounds
    all remaining improvement, even on early termination. The bounds
    apply only to the supplied profiles and linear response model.
    """
    a = np.asarray(changes)
    y = np.asarray(residual)
    if a.ndim != 3 or not all(a.shape) or y.shape != a.shape[2:]:
        raise ValueError("Supply interval, profile, observation changes and one residual vector.")
    if not (np.isrealobj(a) and np.isrealobj(y) and np.isfinite(a).all() and np.isfinite(y).all()):
        raise ValueError("Use finite real changes and residuals.")
    if iterations < 1 or tolerance < 0:
        raise ValueError("Use positive iterations and nonnegative tolerance.")
    count, profiles, size = a.shape
    b = a.reshape(-1, size).astype(float, copy=False)
    y = y.astype(float, copy=False)
    norm = y @ y
    if norm == 0:
        raise ValueError("A fractional improvement needs nonzero baseline error.")
    gram = b @ b.T
    drive = b @ y
    scale = np.linalg.eigvalsh(gram)[-1]
    if scale == 0:
        return 0.0, 0.0
    x = extrapolated = np.full((count, profiles), 1 / profiles)
    for i in range(iterations):
        step = (gram @ extrapolated.ravel() - drive).reshape(x.shape)
        new = _simplex(extrapolated - step / scale)
        extrapolated = new + i / (i + 3) * (new - x)
        x = new
        if i % 50 == 0 or i + 1 == iterations:
            error = x.ravel() @ b - y
            gradient = (2 * (b @ error)).reshape(x.shape)
            gap = np.sum(x * (gradient - gradient.min(1, keepdims=True))) / norm
            if gap <= tolerance:
                break
    reduction = 1 - (error @ error) / norm
    return reduction, min(1.0, reduction + gap)
