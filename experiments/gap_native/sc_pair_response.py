"""Compare signed ground responses with a common uncertain driver."""

import numpy as np


def _rescale(x, axes):
    """Scale by powers of two before computing a norm."""
    x = x.astype(np.result_type(x, np.float64), copy=False)
    peak = np.maximum(abs(x.real), abs(x.imag)).max(axis=axes, keepdims=True, initial=0)
    exponent = np.frexp(peak)[1]
    y = np.ldexp(x.real, -exponent)
    if np.iscomplexobj(x):
        y = y + 1j * np.ldexp(x.imag, -exponent)
    return y


def pair_loss(observed, predicted):
    """Fraction of two-station energy outside the predicted response.

    Arrays have shape (..., frequency, 2). Use the same Fourier weights
    on both observations, e.g. sqrt(2) on interior real FFT bins. No
    particular normalization of the prediction is required. Each bin
    permits one complex scalar multiplying both model components. This
    eliminates a shared source spectrum but cannot eliminate changes of
    source geometry. A vanishing prediction explains zero energy.
    """
    o, m = np.asarray(observed), np.asarray(predicted)
    if o.ndim < 2 or o.shape[-1] != 2 or o.shape[-2:] != m.shape[-2:]:
        raise ValueError("Use pairs on the same frequency grid")
    if not (np.isfinite(o).all() and np.isfinite(m).all()):
        raise ValueError("Nonfinite station signal")
    # One common factor per observed event preserves the relative
    # energy of its bins. The model direction is free in each bin.
    o = _rescale(o, (-2, -1))
    m = _rescale(m, -1)
    energy = (abs(o) ** 2).sum(axis=-1)
    total = energy.sum(axis=-1)
    if (total == 0).any():
        raise ValueError("No observed power in the chosen band")
    # The squared distance to span(m) is the squared modulus of the
    # determinant divided by the energy of m. Avoid Y/G at a Guam null.
    norm = np.hypot(abs(m[..., 0]), abs(m[..., 1]))
    unit = m / np.where(norm > 0, norm, 1)[..., None]
    delta = o[..., 0] * unit[..., 1] - o[..., 1] * unit[..., 0]
    return np.where(norm > 0, abs(delta) ** 2, energy).sum(axis=-1) / total
