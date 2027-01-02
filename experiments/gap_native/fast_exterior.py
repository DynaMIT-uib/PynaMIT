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
    For a spatially uniform channel the jump is one for all Re(s)>0.
    At DC continue each channel at fixed transverse wave number.
    """
    frequency = np.asarray(frequency)
    if not np.isrealobj(frequency) or not np.all(np.isfinite(frequency) & (frequency >= 0)):
        raise ValueError("Use finite nonnegative transverse frequencies.")
    frequency = frequency.astype(np.result_type(frequency, np.float64), copy=False)
    s = np.asarray(s, dtype=np.result_type(s, np.float64))
    root = np.sqrt(s**2 + frequency**2 + 0j)
    # Take the limit from Re(s) > 0. On the propagating cut the
    # imaginary part of the outgoing root must have the sign of Im(s).
    root = np.where((root.real == 0) & (np.imag(s) < 0), -1j * abs(root.imag), root)
    return np.divide(s, root + frequency, out=np.ones_like(root), where=frequency != 0)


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


def _tied_shear(caps, delay, weight):
    """Condition the shear constraint before squaring small angles.

    In even/odd coordinates I+D has eigenvalues a=1±d. Form the
    weighted rows Z=sqrt(w |a|) U in these coordinates. The Gram
    is Zᵀ diag(a/|a|) Z. At a tie, a vanishing singular value of
    Z represents invisible shear current. Use the left singular
    basis for the remaining constraints and transform both legs
    of the return identically. Keep zero-weight probe rows for
    synthesis only. The fast response retains its original basis.
    """
    north, south = caps
    delay = np.asarray(delay, dtype=np.result_type(delay, np.float64))
    a = np.stack((1 + delay, 1 - delay))
    a = np.where(abs(a) <= 2 * np.finfo(float).eps, 0, a)
    phase = np.divide(a, abs(a), where=a != 0, out=np.zeros_like(a))
    even_odd = np.stack((north + south, north - south)) / np.sqrt(2)
    w = np.sqrt(weight)[None, :, None, None]
    scale = np.sqrt(abs(a))[:, :, None, None]
    z = (w * scale * even_odd).reshape(-1, north.shape[-1])
    q, sigma, vt = np.linalg.svd(z, full_matrices=False)
    # Orthonormal U gives ||Z|| <= sqrt(2), even at a total tie.
    r = np.count_nonzero(sigma > np.finfo(float).eps * max(z.shape) * np.sqrt(2))
    q = q[:, :r].reshape(*even_odd.shape[:-1], r)
    h = phase[:, :, None, None] * q
    gram = q.reshape(len(z), r).T @ h.reshape(len(z), r)
    x = np.divide(h * scale, w, out=np.zeros_like(h), where=w != 0)
    probe = weight == 0
    if probe.any():
        x[:, probe] = (a[:, probe, None, None] * even_odd[:, probe]) @ (vt[:r].T / sigma[:r])
    even, odd = x / np.sqrt(2)
    return (even + odd, even - odd), gram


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
    tied = np.any((abs(d[:, 0, 0].real) == 1) & (weight > 0))
    if tied:
        shear, gram = _tied_shear(U, d[:, 0, 0], weight)
    else:
        shear = [u + d * v for u, v in zip(U, U[::-1], strict=True)]
        gram = np.eye(2 * k, dtype=complex)
    B = [np.concatenate((x, u), axis=2) for x, u in zip(shear, U, strict=True)]
    rn, rs = reflection
    hn = np.linalg.solve(np.eye(2) - d**2 * (rs @ rn), B[0] + d * (rs @ B[1]))
    hs = B[1] + d * (rn @ hn)
    # H=(1−D R)⁻¹B, c=C BᵀW a, b=b0+Hc.
    # With an explicit magnetic boundary, retain only the shear load.
    y = np.zeros(2 * k) if fn is None else fast_jump(s, np.r_[fn, fs])
    n = len(gram) + 2 * k
    system = np.zeros((n, n), dtype=complex)
    system[: len(gram), : len(gram)] = -gram
    diag = np.arange(len(gram), n)
    system[diag, diag] = (1 + y) / 2
    rhs = 0
    for u, other, b, h, a, r, wave in zip(
        U, U[::-1], B, (hn, hs), outgoing, reflection, waves, strict=True
    ):
        if not tied:
            system[: 2 * k, : 2 * k] -= u.reshape(-1, 2 * k).T @ (
                weight[:, None, None] * d * other
            ).reshape(-1, 2 * k)
        test = (b * weight[:, None, None]).reshape(-1, n).T
        system -= test @ (r @ h).reshape(-1, n)
        rhs += test @ (a + r @ wave).reshape(-1, a.shape[-1])
    c = np.linalg.solve(system, rhs)
    return [waves[0] + hn @ c, waves[1] + hs @ c]
