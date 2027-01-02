"""Reciprocal Earth load on the magnetic potential trace.

The layered Earth is eliminated inside the sheet. Use this on the
original magnetic work, before any dual image columns are appended.
"""

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RI
from experiments.gap_native.sc_earth import SPHERE


def boundary_work(model, degree, order):
    """Restrict the interior Dirichlet form to the responding band.

    Return harmonic degrees, active columns, and the total potential
    trace U on those columns. Both cap potentials and the sheet
    stream are included even after radial compression.
    """
    space = model["space"]
    basis = space["interior_basis"]
    n, m = np.asarray(basis.n), np.asarray(basis.m)
    if not 0 <= order <= degree <= max(n) or degree < 1:
        raise ValueError("Choose a band in the interior expansion.")
    use = (n <= degree) & (m <= order)
    u = np.column_stack((space["projection"][use] @ space["low"], space["stream_projection"][use]))
    if u.shape[1] != len(model["H"]):
        raise ValueError("Use the unmodified magnetic form without Earth columns.")
    cols = np.where(u.any(axis=0))[0]
    return n[use], cols, u[:, cols]


def robin_increment(n, reflection):
    """Change in magnetic work per squared trace coefficient.

    At RI the regular and reflected potentials sum to (1+a)c,
    where a = n β/(n+1) and β is minus the radial image ratio.
    The outward radial derivative is n(1−β)c in RI units.
    Subtract the free-interior work already present in H.
    """
    n = np.asarray(n)
    g = np.asarray(reflection)
    if g.ndim != 1 or len(g) < max(n):
        raise ValueError("Supply reflection for each degree starting at one.")
    beta = g[n - 1] * (SPHERE / RI) ** (2 * n + 1)
    a = n * beta / (n + 1)
    return -4 * np.pi * MU0 * RI * a / (1 + a)


def load_earth(model, boundary, reflection):
    """Apply the symmetric trace update without new unknowns."""
    n, cols, u = boundary
    w = robin_increment(n, reflection)
    h = model["H"].astype(np.result_type(model["H"], w))
    h[np.ix_(cols, cols)] += u.T @ (w[:, None] * u)
    return dict(model, H=h)
