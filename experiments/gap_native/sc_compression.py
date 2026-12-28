"""Test a common temporal correction to the archived SC forcing.

All data use time last. A scalar convolution commutes with a fixed
linear time-invariant response, including magnetic induction in Earth.
These are retrospective diagnostics. See SC_COMPRESSION.md.
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.linalg import solve_triangular, toeplitz
from scipy.signal import lfilter


def match_increments(model, observed):
    """Match the increments on one satellite by a one-sided filter.

    Start immediately before the first modeled rise. Give the two
    equally spaced field magnitude histories with clocks aligned.
    Nothing measured at a ground station enters this calculation.
    """
    simulated = np.asarray(model, dtype=float)
    measured = np.asarray(observed, dtype=float)
    if simulated.ndim != 1 or simulated.size < 2 or simulated.shape != measured.shape:
        raise ValueError("Expected paired scalar time series.")
    x, y = np.diff(simulated), np.diff(measured)
    if not np.isfinite([x, y]).all() or abs(x[0]) <= np.finfo(float).eps * np.max(abs(x)):
        raise ValueError("Need finite increments and a resolved initial rise.")
    design = toeplitz(x, np.r_[x[0], np.zeros(len(x) - 1)])
    return solve_triangular(design, y, lower=True)


def filter_change(values, taps, stride=1):
    """Filter perturbations with constant prehistory in the input.

    A stride of two applies 10 s taps to 5 s records. The result is a
    change relative to the initial value. Do not add the original.
    """
    if not isinstance(stride, (int, np.integer)) or stride < 1 or not len(taps):
        raise ValueError("Need a positive integer stride and at least one tap.")
    coeff = np.zeros(1 + (len(taps) - 1) * stride)
    coeff[::stride] = taps
    x = np.asarray(values)
    return lfilter(coeff, [1.0], x - x[..., :1], axis=-1)


def delayed_rates(times, values, centers, delay, *, width=20, spacing=5):
    """Build all nonzero columns for a common delay filter.

    Use the same centered differences as the forward experiment.
    Each last-axis column delays every site by another spacing.
    Allow delays back to the start of the archived time series.
    """
    if width <= 0 or spacing <= 0 or not np.all(np.diff(times) > 0):
        raise ValueError("Require increasing times and positive intervals.")
    end = np.asarray(centers) + width / 2 - delay
    if end.max() > times[-1] or end.max() <= times[0]:
        raise ValueError("Last rate lies outside the record.")
    lags = np.arange(0, end.max() - times[0], spacing)
    sample = interp1d(times, values, bounds_error=False, fill_value=values[..., 0])
    return (sample(end[:, None] - lags) - sample(end[:, None] - width - lags)) / width


def projection_ceiling(network, measured, target, observed, *, budget=None):
    """Upper bound on matching an independent vector record.

    Network columns have the same leading shape as measured. Target
    has shape (2, time, taps) and observed (2, time). Bound the ratio
    of predicted projection onto the observation to observed energy.
    Allow any constant sensor azimuth, even reversed handedness.

    Budget is the maximum Euclidean norm of the network residual.
    Default to the original network error. A ceiling below one implies
    a relative target error of at least one minus the ceiling.
    """
    if network.shape[:-1] != measured.shape or observed.ndim != 2 or observed.shape[0] != 2:
        raise ValueError("Check network dimensions and target components.")
    n = network.shape[-1]
    if target.shape != (*observed.shape, n) or not np.linalg.norm(observed):
        raise ValueError("Need matching delay columns and a nonzero observation.")
    h, g = network.reshape(-1, n), measured.ravel()
    q, r = np.linalg.qr(h, mode="reduced")
    if np.linalg.matrix_rank(r) < n:
        raise ValueError("The network must resolve all delay columns.")
    z = q.T @ g
    # The allowed values of R c lie in a ball about Q.T g.
    if budget is None:
        radius = np.linalg.norm(r[:, 0] - z)
    else:
        best = np.linalg.norm(g - q @ z)
        if budget < best:
            raise ValueError("Infeasible network error budget.")
        radius = np.sqrt((budget - best) * (budget + best))
    field = target[0] + 1j * target[1]
    y = observed[0] + 1j * observed[1]

    def bound(ref):
        row = (ref @ field) / np.vdot(ref, ref).real
        c = np.stack([row.real, row.imag])
        d = solve_triangular(r, c.T, trans="T").T
        return np.linalg.norm(d @ z) + radius * np.linalg.norm(d, ord=2)

    return max(bound(y), bound(y.conj()))
