"""Same incident characteristic on different three-panel cap grids.

Inputs are Cholesky power coordinates of sc_replay.incident_reference,
including the square root of the quadrature weights. The coordinate
order on the last axis is side, row, longitude, polarization.
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import block_diag
from scipy.special import eval_jacobi

from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss


@lru_cache(maxsize=32)
def panel_modes(rows, modes):
    """Orthonormal common modes for each panel, with Gauss weights.

    The tube cross-section vanishes linearly at the grazing rim and
    at the pole. Finite transverse fields thus have a square-root
    taper in power coordinates. On the middle panel the Jacobian
    dq/du supplies the square-root taper at its right endpoint.
    Within-panel constants in the measure cancel by normalization.
    The weighted products have degree at most 2*modes-1.
    """
    if (
        not all(isinstance(i, (int, np.integer)) for i in (rows, modes))
        or rows % 3
        or not 1 <= modes <= rows // 3
    ):
        raise ValueError("Use three equal panels with at least one node per retained mode.")
    u, w = _unit_gauss(rows // 3)
    j = np.arange(modes)

    def basis(a, b):
        p = eval_jacobi(j[None, :], a, b, 2 * u[:, None] - 1)
        return p * np.sqrt((w * (1 - u) ** a * u**b)[:, None] * (2 * j + 2))

    rim, outer = basis(0, 1), basis(1, 0)
    matrix = block_diag(rim, outer, outer)
    matrix.flags.writeable = False
    return matrix


def transfer(wave, source, target, *, modes, columns=24):
    """Transfer only the specified common subspace and report loss.

    Return the target incident characteristic and squared norm of the
    discarded source component, per sample. Do not rescale the retained
    coefficients to conceal unresolved power. Swapping the grid sizes
    gives the adjoint map. No mode crosses the return/escape boundary.
    """
    src = panel_modes(source, modes)
    dst = panel_modes(target, modes)
    g = np.asarray(wave)
    if (
        not isinstance(columns, (int, np.integer))
        or columns < 1
        or not g.ndim
        or g.shape[-1] != 4 * source * columns
    ):
        raise ValueError("Supply both polarizations and both caps in power coordinates.")
    q = g.reshape(*g.shape[:-1], 2, source, 2 * columns)
    c = src.T @ q
    loss = np.sum(abs(q - src @ c) ** 2, axis=(-3, -2, -1))
    return (dst @ c).reshape(*g.shape[:-1], 4 * target * columns), loss


def projected_return(s, delays, channels, frequency, rows):
    """Return the coarse action Pᵀ S P in terminal power coordinates.

    Supply one delay per fine radial row (seconds, +inf for escape).
    The real, quadrature-weighted orthonormal fast columns on both
    caps are ordered as in transfer. Frequency is v|k| in rad/s.
    This assumes the same delays at all longitudes. The returned
    function accepts one launch per row, or a single launch vector.

    Projection preserves passivity. Returned power outside the trial
    space is lost and cannot be interpreted as physical dissipation.
    """
    from experiments.gap_native.fast_exterior import _tied_shear, fast_jump

    tau = np.asarray(delays)
    U = np.asarray(channels)
    f = np.asarray(frequency)
    if tau.ndim != 1 or not tau.size or not np.isrealobj(tau) or not np.all(tau >= 0):
        raise ValueError("Supply nonnegative row delays.")
    if (
        U.ndim != 2
        or not np.isrealobj(U)
        or f.shape != (U.shape[1],)
        or not U.shape[0]
        or U.shape[0] % (4 * len(tau))
    ):
        raise ValueError("Supply a real two-cap basis and one frequency per channel.")
    if np.ndim(s) or not np.isfinite(s) or np.real(s) < 0:
        raise ValueError("Use a finite scalar in the closed right half plane.")
    P = panel_modes(len(tau), rows // 3) @ panel_modes(rows, rows // 3).T
    d = np.zeros(len(tau), complex)
    good = np.isfinite(tau)
    d[good] = np.exp(-s * tau[good])
    D = P.T @ (d[:, None] * P)
    size = U.shape[0] // len(tau) * rows

    def restrict(X):
        return (P.T @ X.reshape(2, len(tau), -1)).reshape(size, -1)

    # Keep the small inverse on the original quadrature. Only the
    # external legs of the two low-rank terms are projected.
    caps = U.reshape(2, len(tau), len(U) // (2 * len(tau)), U.shape[1])
    if U.shape[1] and np.any(abs(d.real) == 1):
        shear, gram = _tied_shear(caps, d, np.ones_like(tau, dtype=float))
        X = np.reshape(shear, (len(U), len(gram)))
    else:
        X = U + (d[:, None, None] * caps[::-1]).reshape(U.shape)
        gram = U.T @ X
    A, B = restrict(X), restrict(U)
    F = 2 / (1 + fast_jump(s, f))
    V = np.linalg.solve(gram, A.T)

    def apply(wave):
        y = np.asarray(wave)
        if not y.ndim or y.shape[-1] != size:
            raise ValueError("Give one coarse two-cap launch per row.")
        a = y.reshape(-1, size).T
        swapped = (D @ a.reshape(2, rows, -1)[::-1]).reshape(a.shape)
        result = swapped - A @ (V @ a) + B @ (F[:, None] * (B.T @ a))
        return result.T.reshape(y.shape)

    return apply
