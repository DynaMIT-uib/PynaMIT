"""Mass-matrix evolution of the full equivalent sheet.

The common dipole experiment uses the exponential propagator.
At degree 80 in all orders, a single dense real operator takes
335 MiB. Store the diagonal sheet self inductances explicitly,
factor one real stage in place and retain the flux linkage.
Keep all independent FAC and equivalent currents in every solve.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigvalsh, lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, gmres


def magnetic_blocks(model, Q, basis, inner, outer):
    """Return H and F on the free FAC circuits and all sheet modes.

    Q acts only on field-aligned items. The equivalent-current
    coordinates are already independent. For a unit sheet harmonic
    the scalar on R_I is mu0 R_I / (2n+1). Its continuation to R_M
    is multiplied by (R_I/R_M)^(n+1).
    """
    from kompe.constants import MU0

    if model["equivalent_index"].size:
        raise ValueError("Start with the FAC-only magnetic operators.")
    n = np.asarray(basis.n)
    work = model["norms"] * inner**2 * n * (n + 1)
    return dict(
        fac=Q.T @ model["H"] @ Q,
        mutual=(Q.T @ model["P_inner"]) * work,
        sheet=MU0 * inner * work / (2 * n + 1),
        external=Q.T @ model["F"],
        incident=model["norms"] * outer * inner**2 * (inner / outer) ** n,
    )


def magnetic_flux(H, y):
    """Apply H to columns of currents without a dense sheet block."""
    n = len(H["fac"])
    return np.vstack(
        (
            H["fac"] @ y[:n] + H["mutual"] @ y[n:],
            H["mutual"].T @ y[:n] + H["sheet"][:, None] * y[n:],
        )
    )


def imposed_flux(H, e):
    """Return the linkage F e of imposed radial harmonics."""
    return np.vstack((H["external"] @ e, H["incident"][:, None] * e))


def magnetic_solve(H, flux):
    """Recover both currents from H y by a scaled Schur solve."""
    n = len(H["fac"])
    coupling = H["mutual"] / H["sheet"]
    reduced = H["fac"] - coupling @ H["mutual"].T
    scale = np.sqrt(np.diag(reduced))
    factor = cho_factor(reduced / scale[:, None] / scale)
    rhs = flux[:n] - coupling @ flux[n:]
    fac = cho_solve(factor, rhs / scale[:, None]) / scale[:, None]
    sheet = (flux[n:] - H["mutual"].T @ fac) / H["sheet"][:, None]
    return np.vstack((fac, sheet))


def magnetic_spectrum(H, trial=None):
    """Bound Jacobi-scaled H or the relative energy change.

    The full sheet diagonal scales to identity. Outside the joint row
    space of the mutual blocks the eigenvalues are exactly one,
    or zero for the difference. Use a thin QR only for this
    diagnostic, never to change the current coordinates.
    """
    d = np.sqrt(np.diag(H["fac"]))
    sheet = np.sqrt(H["sheet"])
    cross = H["mutual"] / d[:, None] / sheet
    if trial is not None:
        if not np.array_equal(trial["sheet"], H["sheet"]):
            raise ValueError("Relative energy needs the same sheet basis.")
        cross = np.vstack((cross, trial["mutual"] / d[:, None] / sheet))
    projection = np.linalg.qr(cross.T, mode="r").T
    del cross
    identity = np.eye(projection.shape[1])
    coupling = projection[: len(d)]
    base = np.block([[H["fac"] / d[:, None] / d, coupling], [coupling.T, identity]])
    if trial is None:
        values = eigvalsh(base)
    else:
        difference = (trial["fac"] - H["fac"]) / d[:, None] / d
        delta = projection[len(d) :] - coupling
        values = eigvalsh(np.block([[difference, delta], [delta.T, 0 * identity]]), base)
    return float(values[0]), float(values[-1])


def stage_factor(H, D, weight, *, mapped=False):
    """Factor H + weight D in the sole dense, Fortran-order buffer.

    H is kept in blocks for the linkage update. Diagonal scaling
    balances units in the solve. The input D is consumed.
    For the M1 comparison alone, omit the rate term in FAC rows.
    """
    if not D.flags.f_contiguous or D.dtype != np.float64 or weight <= 0:
        raise ValueError("Pass a Fortran-order double D and a positive weight.")
    n = len(H["fac"])
    D *= weight
    if not mapped:
        D[:n, :n] += H["fac"]
        D[:n, n:] += H["mutual"]
    D[n:, :n] += H["mutual"].T
    k = n + np.arange(H["sheet"].size)
    D[k, k] += H["sheet"]
    scale = np.sqrt(np.diag(D))
    D /= scale[:, None]
    D /= scale
    # A single degree-80 finite check costs another 50 MiB.
    for first in range(0, len(D), 128):
        if not np.isfinite(D[:, first : first + 128]).all():
            raise ValueError("Nonfinite scaled linkage matrix.")
    factor = lu_factor(D, overwrite_a=True, check_finite=False)
    if not np.shares_memory(factor[0], D):
        raise RuntimeError("The dense stage must factor in place.")
    return factor, scale


def stage_solve(stage, rhs):
    """Solve a real stage for real or complex columns."""
    factor, scale = stage
    scaled = rhs / scale[:, None]
    if not np.isfinite(scaled).all():
        raise ValueError("Nonfinite linkage forcing.")
    if np.iscomplexobj(scaled):
        solution = lu_solve(factor, scaled.real, check_finite=False) + 1j * lu_solve(
            factor, scaled.imag, check_finite=False
        )
    else:
        solution = lu_solve(factor, scaled, check_finite=False)
    return solution / scale[:, None]


GAMMA = 1.0 - 1.0 / np.sqrt(2.0)


def harmonic_response(H, stage, weight, frequency, rhs, *, mapped=False, extra_voltage=None):
    """Solve (D + i omega H) y = rhs using one real stage.

    Left multiply by weight (H + weight D)^-1. The residual in
    these coordinates is useful only to iterate. Evaluate the
    original equation independently after releasing the factor.
    For a frequency-dependent load eliminated before the solve,
    extra_voltage is a pair of low-rank factors of its impedance.
    """
    scale = np.sqrt(np.r_[np.diag(H["fac"]), H["sheet"]])
    factor = 1j * frequency * weight - 1.0

    def apply(z):
        y = (z / scale)[:, None]
        flux = magnetic_flux(H, y.real) + 1j * magnetic_flux(H, y.imag)
        if mapped:
            flux[: len(H["fac"])] = 0.0
        if extra_voltage is not None:
            left, right = extra_voltage
            voltage = factor * flux + weight * (left @ (right @ y))
            return z + scale * stage_solve(stage, voltage)[:, 0]
        return z + factor * scale * stage_solve(stage, flux)[:, 0]

    matrix = LinearOperator((len(scale), len(scale)), matvec=apply, dtype=complex)
    f = weight * scale * stage_solve(stage, rhs[:, None])[:, 0]
    z, info = gmres(matrix, f, restart=60, rtol=1e-11, atol=0.0, maxiter=20)
    if info or not np.isfinite(z).all():
        raise ValueError("The harmonic response did not converge.")
    return z / scale


def advance(H, stage, h, p, imposed, source):
    """Advance p = H y + F e by the L-stable SDIRK2 scheme.

    stage factors H + gamma h D. imposed and source are pairs of
    endpoint values of F e and s. Interpolate both linearly.
    Process each jump separately by adding its voltage impulse to
    p and taking the new e for the next interval.
    """
    a = GAMMA
    f0, f1 = imposed
    s0, s1 = source
    f = (1 - a) * f0 + a * f1
    s = (1 - a) * s0 + a * s1
    y_first = stage_solve(stage, p - f + a * h * s)
    dp_first = magnetic_flux(H, y_first) + f - p
    y = stage_solve(stage, p - f1 + ((1 - a) / a) * dp_first + a * h * s1)
    return magnetic_flux(H, y) + f1, y
