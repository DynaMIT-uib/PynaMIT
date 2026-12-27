"""Resolve a step in the same current space as both travelling winds.

For H y' + D y = f, a decay mode of H^-1 D with rate b carries
fractions b/(b+i omega) and 1-exp(-bt) of its steady amplitude.
Apply the same expansion to both independent voltage equations.
Check the expansion against the work equation, the initial rate
and a separate matrix exponential on the nested current space.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.linalg.lapack import dgecon, dgeev, dlange

from experiments.gap_native import changing_winds as W
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.regional_response import FREQUENCIES, TIMES


def convolution(a, b, time):
    """Integrate exp(-a(t-s)) exp(-bs) on 0 <= s <= t.

    Anchor at the slower exponential. The divided difference
    tends to t exp(-at) at equal rates, even for a Hall pair.
    """
    d = (a - b) * time
    slower = d.real > 0
    delta = np.where(slower, -d, d)
    ratio = np.divide(np.expm1(delta), delta, out=np.ones_like(delta), where=delta != 0)
    return time * np.exp(-time * np.where(slower, b, a)) * ratio


def decay_modes(decay, steady):
    """Resolve the equilibrium in the real LAPACK eigenvector basis.

    A Hall pair occupies consecutive real and imaginary columns.
    Keep this real array to avoid a second dense complex matrix.
    The input decay array can be overwritten.
    """
    real, imag, _, vectors, info = dgeev(
        decay, compute_vl=0, overwrite_a=1, lwork=128 * len(decay)
    )
    if info != 0 or np.min(real) <= 0:
        raise ArithmeticError(f"Decay spectrum failed, info={info}, min={np.min(real)}.")
    # Reuse the spent decay matrix for the LU factors. The
    # eigenvectors themselves are needed for the time evolution.
    decay[:] = vectors
    factor = lu_factor(decay, overwrite_a=True)
    reciprocal, info = dgecon(factor[0], dlange("1", vectors))
    if info != 0 or reciprocal <= np.finfo(float).eps:
        raise ArithmeticError("Could not resolve the decay modes.")
    # Solve for both wind phases using the real factorization.
    z = lu_solve(factor, steady.real) + 1j * lu_solve(factor, steady.imag)
    pair = np.flatnonzero(imag > 0)
    u, v = z[pair], z[pair + 1]
    z[pair], z[pair + 1] = (u - 1j * v) / 2, (u + 1j * v) / 2
    return real + 1j * imag, vectors, z, 1 / reciprocal


def modal_product(vectors, weights, pair):
    """Sum complex modes using paired real columns for both winds."""
    w = weights.copy()
    u, v = weights[pair], weights[pair + 1]
    w[pair], w[pair + 1] = u + v, 1j * (u - v)
    return vectors @ w.real + 1j * (vectors @ w.imag)


def voltages(a, M, N, y, rates, vectors, z, times):
    """Solve q' + a q = M y + N y' with zero initial voltage trace."""
    a = a.reshape(-1, 1)
    M, N = M.reshape(len(a), -1), N.reshape(len(a), -1)
    pair = np.flatnonzero(rates.imag > 0)
    static = M @ y[:, :1] / a
    omega = 1j * FREQUENCIES
    harmonic = (M @ y[:, 1:3] + omega * (N @ y[:, 1:3])) / (a + omega)
    # Each exponential drives (b N - M) times its steady amplitude.
    terms = []
    for operator in (M, N):
        trace = (operator @ vectors).astype(complex)
        left, right = trace[:, pair], trace[:, pair + 1]
        trace[:, pair], trace[:, pair + 1] = left + 1j * right, left - 1j * right
        terms.append(trace)
    forcing = (terms[1] * rates - terms[0]) * z
    steps = []
    for time in times:
        transient = (convolution(a, rates, time) * forcing).sum(axis=1)
        steps.append((-static * np.expm1(-time * a)).ravel() + transient)
    return np.column_stack((static, harmonic, *steps))


def response(H, D, f, equations, times=TIMES):
    """Evaluate phasors, steps and their differential residuals."""
    source = np.column_stack((f.real, f.imag))
    factors = lu_factor(D)
    phases = lu_solve(factors, source)
    # The fastest modes amplify roundoff in the equilibrium when
    # reconstructing the initial rate. Refine both wind phases.
    for _ in range(2):
        residual = source - D @ phases
        phases += lu_solve(factors, residual)
    del factors
    steady = phases[:, 0] + 1j * phases[:, 1]
    energy = cho_factor(H)
    initial = cho_solve(energy, f.real) + 1j * cho_solve(energy, f.imag)
    decay = cho_solve(energy, D)
    del energy
    rates, vectors, z, condition = decay_modes(decay, steady)
    del decay
    pair = np.flatnonzero(rates.imag > 0)
    b = rates[:, None]
    omega = 1j * FREQUENCIES
    periodic = z[:, None] * b / (b + omega)
    steps = -z[:, None] * np.expm1(-b * times)
    weights = np.column_stack((z, periodic, steps))
    y = modal_product(vectors, weights, pair)
    derivatives = np.column_stack((b.ravel() * z, omega * periodic, b * (z[:, None] - steps)))
    dy = modal_product(vectors, derivatives, pair)
    diagnostics = dict(
        condition=float(condition),
        min_decay_s=float(rates.real.min()),
        max_decay_s=float(rates.real.max()),
        equilibrium=float(np.linalg.norm(y[:, 0] - steady) / np.linalg.norm(steady)),
        initial_rate=float(np.linalg.norm(dy[:, 0] - initial) / np.linalg.norm(initial)),
    )
    y[:, 0] = steady
    dy[:, 0] = 0
    q = []
    for a, M, N in equations:
        # Only the voltage traces require the modal convolution.
        M = M.reshape(a.size, -1)
        N = N.reshape(a.size, -1)
        for start in range(0, a.size, 16):
            rows = slice(start, start + 16)
            q.append(voltages(a.ravel()[rows], M[rows], N[rows], y, rates, vectors, z, times))
    del vectors
    residual = f[:, None] - (D @ y.real + 1j * (D @ y.imag))
    defect = H @ dy.real + 1j * (H @ dy.imag) - residual
    diagnostics["work"] = (np.linalg.norm(defect, axis=0) / np.linalg.norm(f)).tolist()
    energy = cho_factor(H)
    rate = cho_solve(energy, residual.real) + 1j * cho_solve(energy, residual.imag)
    del energy
    atol = 1e-7 * np.max(abs(y))
    fraction = np.max(abs(rate - dy) / (atol + 1e-6 * abs(dy)))
    return y, rate, np.vstack(q), fraction, diagnostics


def wind(root, maximum, cap, *, order=S.ALIGNED, closed_count=8, name=None):
    """Save the physical state and checks for one current space."""
    if np.ndim(cap) and not name:
        raise ValueError("Name the run when cap degrees vary with order.")
    label = str(cap) if name is None else name
    with np.load(root / "system.npz") as system:
        if not 0 <= order <= S.ALIGNED:
            raise ValueError("Use a retained longitude order.")
        ids, scale, H, D, f = W.restrict(
            system, order, cap, maximum=maximum, closed_count=closed_count
        )
        equations = [
            (
                system[name + "_a"],
                system[name + "_M"][..., ids] * scale,
                system[name + "_N"][..., ids] * scale,
            )
            for name in ("ordinary", "through")
        ]
        y, rate, q, fraction, diagnostics = response(H, D, f, equations)
        del H, D, equations
        print(cap, diagnostics, fraction)
        if not (
            fraction < 1
            and max(diagnostics["work"]) < 1e-8
            and diagnostics["initial_rate"] < 1e-8
            and diagnostics["equilibrium"] < 1e-10
        ):
            raise ArithmeticError("Inadequate modal accuracy.")
        W.save_response(root / f"wind-{order}-{label}", system, ids, scale, y, rate, q, fraction)
        tag = label if order == S.ALIGNED else f"{order}-{label}"
        (root / f"modes-{tag}.json").write_text(json.dumps(diagnostics, allow_nan=False) + "\n")


if __name__ == "__main__":
    folder, maximum, cap, *args = sys.argv[1:]
    (order,) = args or [S.ALIGNED]
    wind(Path(folder), int(maximum), int(cap), order=int(order))
