"""Conserve the dipole grazing linkage in the finite work equations.

Verification only. One longitude order (m=1), both real phases.
The lower circuits stay in their native basis. Two scalar magnetic
linkages at R_M are constants of motion for compatible data.
Reconstruct the field, energy and linkage with their initial
values. No grazing coefficient enters the scalar Alfven load.
"""

import numpy as np
from scipy.special import eval_jacobi, roots_legendre

from experiments.gap_native import operators as O
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution


def upper_fields(basis, norms, radius):
    """Return grazing radial coefficients and all-space magnetic work.

    Each column represents one real phase of the upper sheet.
    Normalize its first degree to one tesla in the unit-normalized
    real harmonic. Project the meridional point measure by inverting
    the surface Laplacian. Its stream shape is exp(-|atanh(t)|).
    Multiplication by the polar factor gives 1-|t| on each branch.
    """
    n = np.asarray(basis.n)
    if not (np.max(basis.m) == 1 and np.min(n) == 1 and np.all(norms > 0)):
        raise ValueError("Use the mean-free dipole basis through order one.")
    degree = np.arange(1, n.max() + 1, 2)
    x, w = roots_legendre((int(degree[-1]) + 3) // 2)
    t = (1 + x) / 2
    derivative = (degree[:, None] + 1) * eval_jacobi(degree[:, None] - 1, 1, 1, t) / 2
    # Projection on s P'_n followed by n(n+1)/(2n+1).
    moment = derivative @ (w * (1 - t))
    amplitude = moment * np.sqrt(3 * degree * (degree + 1) / (2 * (2 * degree + 1)))
    modes = np.zeros((len(n), 2))
    for j, a in zip(degree, amplitude, strict=True):
        pair = np.flatnonzero((n == j) & (basis.m == 1))
        modes[pair, [0, 1]] = a / np.sqrt(norms[pair])
    metric = radius**3 * norms * (2 * n + 1) / (O.MU0 * n * (n + 1))
    # Exact energy of the complete sheet, including the part above
    # the retained magnetic band and the decaying exterior field.
    work = 1.5 * radius**3 / O.MU0 * (16 / np.pi - 4)
    return modes, metric, work


def magnetic_blocks(H, F, basis, norms, radius):
    """Eliminate the two conserved linkages from the rate equation.

    The column z is the upper mode's two degree-one amplitudes (T).
    For upper radial input e in T and circuit amplitudes y,
    lambda = C.T y + work z + V e, in J/T. Keep lambda constant.
    """
    modes, metric, work = upper_fields(basis, norms, radius)
    C = F @ modes
    V = modes.T * metric
    reduced = H - (C / work) @ C.T
    projected = F - (C / work) @ V
    np.linalg.cholesky(reduced)
    return dict(H=reduced, F=projected, C=C, V=V, work=work, modes=modes)


def reconstruct(blocks, y, e, linkage):
    """Return the grazing amplitudes (T) and magnetic energy (J).

    Supply histories in columns. For complex peak amplitudes the
    returned quadratic energy needs a factor 1/2 for time averaging.
    """
    C, V, work = blocks["C"], blocks["V"], blocks["work"]
    free = np.asarray(linkage).reshape(2, 1) - V @ e
    z = (free - C.T @ y) / work
    ordinary = np.sum(y.conj() * (blocks["H"] @ y), axis=0).real
    energy = (ordinary + np.sum(abs(free) ** 2, axis=0) / work) / 2
    return z, energy


def evolve(blocks, D, knots, e, forcing, times, *, initial_y, initial_z):
    """Advance native lower amplitudes and restore both magnetic fields.

    The imposed radial coefficient histories use tesla. Initial
    amplitudes precede any jump at the first knot. An initial
    static incident field is allowed, with independent stored flux.
    """
    C, V, work = blocks["C"], blocks["V"], blocks["work"]
    e = np.asarray(e, float)
    initial_z = np.asarray(initial_z, float)
    if initial_z.shape != (2,):
        raise ValueError("Supply both real grazing amplitudes in tesla.")
    linkage = C.T @ initial_y + V @ e[:, 0] + work * initial_z
    result = gap_linkage_evolution(
        blocks["H"], blocks["F"], D, knots, e, forcing, times, initial_amplitudes=initial_y
    )
    # Interpolate on the right side of every input jump.
    knots = np.asarray(knots)
    left = np.searchsorted(knots, times, side="right") - 1
    right = np.minimum(left + 1, len(knots) - 1)
    dt = knots[right] - knots[left]
    fraction = np.divide(times - knots[left], dt, out=np.zeros_like(dt, float), where=dt > 0)
    field = e[:, left] + fraction * (e[:, right] - e[:, left])
    y = result["amplitudes"]
    z, energy = reconstruct(blocks, y, field, linkage)
    return dict(
        amplitudes=y,
        grazing=z,
        linkage=result["linkage"] + (C @ linkage / work)[:, None],
        conserved=linkage,
        energy=energy,
    )
