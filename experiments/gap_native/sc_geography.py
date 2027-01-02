"""Differential timing of sudden commencements at 1 Hz."""

import numpy as np


def peak_times(seconds, xy, width=20, bounds=(-60, 120)):
    """Measure vector and signed rate peaks and their ambiguity.

    Supply xy as (station, time, 2) in geographic north and east.
    Times are seconds from the catalog. Ties use the first time.
    Exclude nonpositive signed maxima to study positive peaks.
    """
    t = np.asarray(seconds)
    b = np.asarray(xy, dtype=float)
    if t.ndim != 1 or not np.all(np.diff(t) == 1) or b.ndim != 3 or b.shape[1:] != (len(t), 2):
        raise ValueError("Expected one-second times and (station, time, 2) samples")
    if width <= 0 or width % 2 or width >= len(t) or not np.isfinite(b).all():
        raise ValueError("Expected positive even width and finite samples")
    centers = t[width // 2 : -width // 2]
    start, end = bounds
    if centers[0] > min(start, -180) or centers[-1] < max(end, -90) or end - start < 60:
        raise ValueError("Insufficient coverage for baseline, peak and rival")
    inside = (centers >= start) & (centers <= end)
    base = (centers >= -180) & (centers <= -90)
    g = np.linalg.norm(b[:, width:] - b[:, :-width], axis=-1) / width
    h = np.linalg.norm(b, axis=-1)
    dh = ((h[:, width:] - h[:, :-width]) / width)[:, inside]
    time = centers[inside]
    peak = time[g[:, inside].argmax(axis=1)]
    distinct = np.abs(time - peak[:, None]) >= 30
    return dict(
        peak=peak,
        amplitude=g[:, inside].max(axis=1),
        rival=np.where(distinct, g[:, inside], 0).max(axis=1),
        noise=np.sqrt(np.mean(g[:, base] ** 2, axis=1)),
        signed=time[dh.argmax(axis=1)],
        signed_amplitude=dh.max(axis=1),
    )


def matches(mlt, first, second, *, separation=1):
    """Find ordered pairs within a circular MLT separation."""
    x = np.asarray(mlt)
    distance = np.abs((x[:, None] - x + 12) % 24 - 12)
    return np.nonzero(
        np.outer(first, second) & (distance <= separation) & ~np.eye(len(x), dtype=bool)
    )


def predict_contrasts(event, year, cell, times):
    """Predict deviations using cell means learned in other years.

    Remove event means from design and response. Fit least squares
    with equal event weights. Center the held-out design by station
    coverage alone. All cells must be connected in each training set.
    """
    event, year, cell, times = map(np.asarray, (event, year, cell, times))
    if (
        times.ndim != 1
        or not all(v.shape == times.shape for v in (event, year, cell))
        or not np.isfinite(times).all()
    ):
        raise ValueError("Expected aligned arrays and finite times")
    _, row = np.unique(event, return_inverse=True)
    _, column = np.unique(cell, return_inverse=True)
    n = np.bincount(row)
    counts = np.zeros((len(n), column.max() + 1))
    np.add.at(counts, (row, column), 1)
    x = np.eye(counts.shape[1])[column] - (counts / n[:, None])[row]
    y = times - (np.bincount(row, weights=times) / n)[row]
    w = 1 / np.sqrt(n[row])
    pred = np.empty_like(y)
    for fold in np.unique(year):
        test = year == fold
        if np.intersect1d(row[test], row[~test]).size:
            raise ValueError("An event cannot appear in multiple folds")
        coef, _, rank, _ = np.linalg.lstsq((x * w[:, None])[~test], (y * w)[~test], rcond=1e-10)
        if rank != x.shape[1] - 1:
            raise ValueError("Missing or disconnected cells in training sample")
        pred[test] = x[test] @ coef
    return y, pred
