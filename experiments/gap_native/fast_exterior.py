"""Outgoing fast modes and a separate, power-conserving shear return.

The reference exterior is uniform and normal to a transverse screen.
Using the actual tube cross sections to define that screen on each
cap is an approximation. The two caps communicate through the shear
delay. No component of the vacuum continuation is added here.
"""

import numpy as np
from kompe.constants import MU0
from scipy.linalg import solve_triangular

from experiments.gap_native.angular_basis import profiles


def fast_jump(s, frequency):
    """Return fast jump admittance in units of 1/(mu0 v).

    frequency = v |k| in rad/s. Rationalize (sqrt(s²+ω²)−ω)/s
    to avoid cancellation against the potential continuation.
    """
    root = np.sqrt(s**2 + frequency**2 + 0j)
    # Take the limit from Re(s) > 0. On the propagating cut the
    # imaginary part of the outgoing root must have the sign of Im(s).
    root = np.where((root.real == 0) & (np.imag(s) < 0), -1j * abs(root.imag), root)
    return s / (root + frequency)


def fast_channels(legs, modes):
    """Resolve rotational currents on each terminal in its power norm.

    Use stream functions h on the label pair (q, phi). A current
    J=(∂phi h,−∂q h) has zero divergence and does no integrated work
    against gradient voltages. Modes vanish through second order in
    excess apex radius at the join. The generalized eigenvalues of
    the mass relative to the Dirichlet form are 1/k² in m².

    Return power-orthonormal columns U and v|k| on each cap. Weights
    are for dq dphi. Off-grid probes enter synthesis only.
    """
    if not (
        isinstance(modes, tuple)
        and len(modes) == 2
        and all(isinstance(i, int) for i in modes)
        and modes[0] > 0
        and modes[1] >= 0
    ):
        raise ValueError("Supply (positive profile count, nonnegative azimuthal order).")
    channels = []
    for leg in legs:
        q, phi, w = leg["q"], leg["terminal_phi"], leg["w"]
        if len(np.unique(phi)) <= 2 * modes[1] or len(np.unique(q[w > 0])) < modes[0]:
            raise ValueError("Resolve the fast modes in the cap quadrature.")
        angle = np.pi * q / 2
        h, dl, dp = profiles(np.cos(angle), phi, modes).transpose(1, 0, 2)
        j = np.stack((dp, -np.pi * np.tan(angle)[:, None] * dl), axis=1)
        root = np.linalg.cholesky(leg["terminal"])
        speed = leg["terminal_speed"]
        u = (root.swapaxes(1, 2) @ j) / np.sqrt(MU0 * speed)
        # Orthogonalize in the Dirichlet form without squaring its
        # condition number. The scalar SVD gives 1/k directly.
        n = h.shape[1]
        R = np.linalg.qr((np.sqrt(w)[:, None, None] * u).reshape(-1, n), mode="r")
        scaled = solve_triangular(R, h.T, trans="T").T
        mass = np.sqrt(w * leg["terminal_area"])[:, None] * scaled
        _, length, vt = np.linalg.svd(mass, full_matrices=False)
        if length[-1] <= length[0] * np.finfo(float).eps * max(mass.shape):
            raise ValueError("Fast modes are linearly dependent on this quadrature.")
        channels.append((u @ solve_triangular(R, vt.T), speed / length))
    return channels


def separate_return(channels, s, weight, d, outgoing, reflection, waves):
    """Replace just the rotational part of the delay admittance.

    In power coordinates let D swap opposite ends with delay d,
    P=UUᵀW, Q=1-P. Impose Q Y_delay Q + U y UᵀW, with y the
    vacuum-subtracted fast jump. The auxiliary shear voltage has
    zero projection on U. The returning wave is b=S a, where

      S = D − (1+D)U [1+UᵀW D U]⁻¹ UᵀW(1+D) + U 2/(1+y) UᵀW.

    This preserves lossless shear work even for nonuniform delays.
    The incoming series source stays on the plasma side of S.
    Given a=A+R b and the original paired solution b0, eliminate
    the rays via (1−D R)⁻¹. Only twice the total fast rank remains.
    Transpose the complex delay without conjugation at Laplace s.
    """
    (un, fn), (us, fs) = channels
    if (fn is None) != (fs is None):
        raise ValueError("Use the same fast boundary treatment on both caps.")
    k = un.shape[-1]
    zeros = np.zeros_like(un)
    U = [np.concatenate((un, zeros), axis=2), np.concatenate((zeros, us), axis=2)]
    B = [np.concatenate((u + d * other, u), axis=2) for u, other in zip(U, U[::-1], strict=True)]
    rn, rs = reflection
    hn = np.linalg.solve(np.eye(2) - d**2 * (rs @ rn), B[0] + d * (rs @ B[1]))
    hs = B[1] + d * (rn @ hn)
    # H=(1−D R)⁻¹B, c=C BᵀW a, b=b0+Hc.
    # With an explicit magnetic boundary, retain only the shear load.
    y = np.zeros(2 * k) if fn is None else fast_jump(s, np.r_[fn, fs])
    system = np.zeros((4 * k, 4 * k), dtype=complex)
    system[: 2 * k, : 2 * k] = -np.eye(2 * k)
    diag = np.arange(2 * k, 4 * k)
    system[diag, diag] = (1 + y) / 2
    rhs = 0
    for u, other, b, h, a, r, wave in zip(
        U, U[::-1], B, (hn, hs), outgoing, reflection, waves, strict=True
    ):
        test = (b * weight[:, None, None]).reshape(-1, 4 * k).T
        system[: 2 * k, : 2 * k] -= u.reshape(-1, 2 * k).T @ (
            weight[:, None, None] * d * other
        ).reshape(-1, 2 * k)
        system -= test @ (r @ h).reshape(-1, 4 * k)
        rhs += test @ (a + r @ wave).reshape(-1, a.shape[-1])
    if np.any((d[:, 0, 0] == 1) & (weight > 0)):
        # A zero-time tie on identical channels leaves an arbitrary
        # antisymmetric shear current. Drop only exact null columns
        # of (1+D)U on the weighted rays, before back-substitution.
        trial = np.vstack(
            [(np.sqrt(weight)[:, None, None] * b[:, :, : 2 * k]).reshape(-1, 2 * k) for b in B]
        )
        _, values, vt = np.linalg.svd(trial, full_matrices=False)
        null = vt[values <= np.finfo(float).eps * max(trial.shape) * values[0]]
        system[: 2 * k, : 2 * k] -= null.T @ null
    c = np.linalg.solve(system, rhs)
    return [waves[0] + hn @ c, waves[1] + hs @ c]
