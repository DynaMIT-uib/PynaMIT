"""Passive two-component return for a traced shear leg.

Use the series inductance L and polarization capacitance C integrated
over each homogeneous cell. Both are symmetric positive matrices.
The two voltage components stay in a common covariant frame, and
currents point into the line at either end. CPU reference in SI.
"""

import numpy as np
from numpy.polynomial import legendre


def _prefix(x):
    """Sum the preceding cells, without the current cell."""
    out = np.empty_like(x)
    out[:, 0] = 0
    np.cumsum(x[:, :-1], axis=1, out=out[:, 1:])
    return out


def _panels(L, C, order):
    """Build one batch of exact polynomial moments of uniform cells."""
    nr, nc = L.shape[:2]
    # The last voltage profile has degree 2*order+1 in a cell.
    # Gauss integrates the resulting quadratic energy exactly.
    n = 2 * order + 2
    z, w = legendre.leggauss(n)
    t, w = (1 + z) / 2, w / 2
    p = legendre.legvander(z, n - 1)
    integrals = legendre.legint(np.eye(n), lbnd=-1) / 2
    J = legendre.legval(z, integrals).T @ np.linalg.inv(p)
    J2 = J * (t[:, None] - t[None, :])
    T = t[:, None, None]
    root = np.sqrt(w)[:, None, None]
    # Static voltage varies linearly in cumulative inductance.
    K = np.linalg.inv(L.sum(axis=1))
    H = _prefix(L)[:, :, None] + T * L[:, :, None]
    right = H @ K[:, None, None]
    S = np.concatenate((np.eye(2) - right, right), axis=-1)
    RC = np.linalg.cholesky(C).swapaxes(-2, -1)[:, :, None]
    RL = np.linalg.cholesky(L).swapaxes(-2, -1)[:, :, None]
    original = (root * (RC @ S)).reshape(nr, -1, 4)
    latest = original
    voltage = np.empty((nr, original.shape[1], 4 * order))
    slope = np.empty_like(voltage)
    for j in range(order):
        # Solve -(L^-1 v')'=f with v=0 at both ends. Integrate
        # locally by polynomial primitives and propagate the two
        # integration constants by ordinary prefix sums.
        force = RC.swapaxes(-2, -1) @ (latest.reshape(nr, nc, n, 2, 4) / root)
        f = force.reshape(nr, nc, n, 8)
        first = (J @ f).reshape(force.shape)
        second = (J2 @ f).reshape(force.shape)
        edge = _prefix((w @ f).reshape(nr, nc, 2, 4))
        moment = ((w * (1 - t)) @ f).reshape(nr, nc, 2, 4)
        start = K @ (L @ (edge + moment)).sum(axis=1)
        flux = start[:, None] - edge
        left = _prefix(L @ (flux - moment))
        v = left[:, :, None] + L[:, :, None] @ (T * flux[:, :, None] - second)
        d = (root * (RL @ (flux[:, :, None] - first))).reshape(nr, -1, 4)
        v = (root * (RC @ v)).reshape(nr, -1, 4)
        # Orthonormalize the internal profiles in magnetic energy.
        # The static columns are already stiffness-orthogonal.
        old = slice(0, 4 * j)
        new = slice(4 * j, 4 * j + 4)
        if j:
            for _ in range(2):
                coeff = slope[:, :, old].swapaxes(-2, -1) @ d
                d -= slope[:, :, old] @ coeff
                v -= voltage[:, :, old] @ coeff
        q, r = np.linalg.qr(d)
        latest = v @ np.linalg.inv(r)
        slope[:, :, new] = q
        voltage[:, :, new] = latest

    # Unit magnetic stiffness in the internal basis. Diagonalize
    # the remaining inertial matrix once. Store the positive
    # residual capacitance by projecting in the mass norm.
    tau2, U = np.linalg.eigh(voltage.swapaxes(-2, -1) @ voltage)
    if not np.all(tau2 > 0):
        raise ArithmeticError("Degenerate line modes. Reduce the projection order.")
    modes = (voltage @ U) / np.sqrt(tau2)[:, None, :]
    coupling = modes.swapaxes(-2, -1) @ original
    rest = original - modes @ coupling
    return K, rest.swapaxes(-2, -1) @ rest, tau2, coupling


def reduce_leg(line, order):
    """Project both components onto 4*order internal profiles per ray.

    Supply a complete leg from lower_lines.wave_line. Use one
    or more static inverse iterations on the inertial forcing.
    Internal profiles vanish at both ends. End voltages and
    the full static magnetic energy remain exact.
    """
    L, C = (np.asarray(line[k], float) for k in ("L", "C"))
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Supply a positive integer projection order.")
    if (
        L.ndim != 4
        or L.shape[-2:] != (2, 2)
        or C.shape != L.shape
        or not L.size
        or not np.isfinite(L).all()
        or not np.isfinite(C).all()
    ):
        raise ValueError("Supply complete tensor cells on every leg.")
    # Limit temporary arrays for large traced quadratures.
    batches = [_panels(L[i : i + 96], C[i : i + 96], order) for i in range(0, len(L), 96)]
    K, C0, tau2, coupling = (np.concatenate(group) for group in zip(*batches, strict=True))
    return dict(K=K, C=C0, tau2=tau2, coupling=coupling)


def tensor_admittance(model, s):
    """Return the self, cross and far-end current blocks in siemens."""
    if not (np.ndim(s) == 0 and np.isfinite(s) and np.real(s) > 0):
        raise ValueError("Supply a finite frequency with Re(s)>0.")
    U = model["coupling"]
    response = U.swapaxes(-2, -1) @ (U / (1 + s**2 * model["tau2"])[..., None])
    Y = s * (model["C"] + response)
    K = model["K"] / s
    return K + Y[:, :2, :2], -K + Y[:, :2, 2:], K + Y[:, 2:, 2:]
