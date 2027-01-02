"""Passive zonal polarization correction below the reference shell.

Work in the magnetic east direction. The thin sheet already eliminates
one height-independent polarization field. Resolve the layers on short
arcs separately, retaining a common field on the rest of the column.
The local approximation assumes a broad zonal drive and omits the
variation of that drive between conjugate points within the layer.
"""

import numpy as np


def excess_conductance(pedersen, hall, fraction):
    """Additional conductance (S) above the existing sheet Cowling term.

    The last axis is height. P and H include thickness. Use the
    portion of each layer on field lines with apex below the sheet. This
    is a weighted variance of H/P with one ratio for the other
    layers. The variance form avoids subtracting two large conductances.
    """
    p, h, f = np.broadcast_arrays(pedersen, hall, fraction)
    if (
        p.ndim == 0
        or not all(np.isrealobj(a) and np.isfinite(a).all() for a in (p, h, f))
        or np.any(p < 0)
        or np.any((p == 0) & (h != 0))
        or np.any((f < 0) | (f > 1))
    ):
        raise ValueError(
            "Use finite real layer conductances, P ≥ 0, H=0 if P=0 and fractions in [0,1]."
        )

    def ratio(h, p):
        return np.divide(h, p, out=np.zeros_like(p, dtype=float), where=p > 0)

    total = p.sum(-1)
    mean = ratio(h.sum(-1), total)
    long_p = ((1 - f) * p).sum(-1)
    long_h = ((1 - f) * h).sum(-1)
    short = (f * p * (ratio(h, p) - mean[..., None]) ** 2).sum(-1)
    return short + long_p * (ratio(long_h, long_p) - mean) ** 2


def add_zonal_response(foot, excess):
    """Put d e (e·E) in parallel with the original sheet law.

    e is magnetic east in (south, east). Solve E=R(K−d e eᵀE) without
    inverting R, which becomes singular at the dip equator. The radial
    row acts on the same residual current. Hall makes R nonsymmetric.
    """
    d = np.asarray(excess)
    R = foot["R"]
    if d.shape != (len(R),) or not np.isrealobj(d) or not np.all(np.isfinite(d) & (d >= 0)):
        raise ValueError("Supply one nonnegative finite excess conductance per ray.")
    active = d > 0
    if not active.any():
        return foot
    bt, bp = foot["field"][active, 1:].T
    norm = np.hypot(bt, bp)
    if np.any(norm == 0):
        raise ValueError("Magnetic east is undefined at a vertical field.")
    east = np.column_stack((bp, -bt)) / norm[:, None]
    row = np.einsum("ri,rij->rj", east, R[active])
    scale = d[active] / (1 + d[active] * np.sum(row * east, axis=1))
    split = np.eye(2) - scale[:, None, None] * east[:, :, None] * row[:, None, :]
    adjusted, radial = R.copy(), foot["radial"].copy()
    adjusted[active] = R[active] @ split
    radial[active] = np.einsum("ri,rij->rj", radial[active], split)
    return dict(foot, R=adjusted, radial=radial)
