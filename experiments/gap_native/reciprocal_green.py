"""Opt-in magnetic work for a stiff-line model on a spherical sheet.

Start with the exterior solution at *zero* normal flux on the sheet.
Add the work returned here once, in place of the interior trace and
its Robin update. Harmonics use the Schmidt normalization of sc_robin.
Matrices have harmonics in rows and real current coordinates in columns.
"""

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RI
from experiments.gap_native.sc_earth import SPHERE


def zero_flux_gram(model):
    """Remove the old interior work from an unloaded magnetic model.

    For upper scalar tests with Gram G, line coupling B and direct
    work L, elimination gives L - B G⁻¹ Bᵀ. Use that line block and
    the reciprocal trace work together. An already loaded H would
    apply the Earth response twice.
    """
    space = model["space"]
    basis = space["interior_basis"]
    n = np.asarray(basis.n)
    weight = 4 * np.pi * MU0 * RI * n / (2 * n + 1)
    H = model["H"]
    U = np.column_stack((space["projection"] @ space["low"], space["stream_projection"]))
    k = len(model["R"])
    if H.shape != (U.shape[1], U.shape[1]) or not 0 < k < len(H):
        raise ValueError("Use the original potential and stream blocks.")
    upper = H - U.T @ (weight[:, None] * U)
    if np.linalg.norm(upper[-k:]) > 1e-11 * np.linalg.norm(H[-k:]):
        raise ValueError("The stream block must contain only unloaded interior work.")
    return upper[:-k, :-k]


def _degrees(n):
    n = np.asarray(n)
    if n.ndim != 1 or n.dtype.kind not in "iu" or not n.size or min(n) < 1:
        raise ValueError("Supply positive integer harmonic degrees.")
    return n.astype(np.int64, copy=False)


def line_trace(n, regular):
    """Convert regular potentials to equivalent streams."""
    n = _degrees(n)
    regular = np.asarray(regular)
    if regular.ndim != 2 or regular.shape[0] != len(n):
        raise ValueError("One positive degree per harmonic is required.")
    return ((2 * n + 1) / (n + 1))[:, None] * regular


def work_weights(n, reflection=None):
    """Twice the free magnetic energy per squared equivalent stream.

    For complex frequency use the indicated reflection at the Earth,
    indexed by degree starting at 1, with arbitrary leading batch axes.
    Both the interior and exterior changes are included. For a unit
    stream the regular potential is (n+1)/(2n+1), the exterior potential
    is -n/(2n+1), and the reflected normal flux fraction at RI is -beta.
    """
    n = _degrees(n)
    free = 4 * np.pi * MU0 * RI * n * (n + 1) / (2 * n + 1) ** 2
    if reflection is None:
        return free
    g = np.asarray(reflection)
    if g.ndim == 0 or g.shape[-1] < max(n):
        raise ValueError("Supply reflection for each degree starting at one.")
    return free * (1 - g[..., n - 1] * (SPHERE / RI) ** (2 * n + 1))


def transfer_defect(line, sheet, J, E):
    """Correction before folding closed legs into one through current.

    (J,-E) spans equivalent representations of zero physical current.
    With a left inverse P of J, add transfer_defect(...) @ P to line.
    For partial legs restrict P to that span. This corrects
    the trace only. It cannot remove projection errors in the exterior.
    """
    return sheet @ E - line @ J


def trace_forces(line, sheet, weights, current, stream):
    """Return both derivatives of one reciprocal quadratic form.

    Use this action after eliminating the exterior scalar. Arrays of
    currents have coordinates on the last axis. Multiply the result by
    the Laplace frequency to obtain the inductive voltage terms. In the
    real trial basis reciprocity requires transpose even at complex s.
    """
    flux = weights * (current @ line.T + stream @ sheet.T)
    return flux @ line, flux @ sheet
