"""Local ocean induction for a broad horizontal magnetic field.

The receiver assumes a plane wave over a periodic coastal patch.
It preserves both polarizations of the layered substrate and omits
feedback on ionospheric currents. Use metres for water depths and
spacing, kilometres for layer tops and S/m for seawater conductivity.
"""

import numpy as np
from scipy.fft import fft2, ifft2
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres

_MU = 4e-7 * np.pi


def _admittance(k, s, profile):
    """Return longitudinal and transverse H_t over E cross up."""
    top, rho = (np.asarray(v, dtype=float) for v in profile)
    if (
        top.ndim != 1
        or top.size == 0
        or rho.shape != top.shape
        or top[0] != 0
        or not np.all(np.diff(top) > 0)
        or not np.all(rho > 0)
        or not np.isfinite(top).all()
        or not np.isfinite(rho).all()
    ):
        raise ValueError(
            "Supply layer tops in km starting at zero and positive resistivities in ohm m."
        )
    for i in reversed(range(len(top))):
        q = np.sqrt(k * k + _MU * s / rho[i])
        b = np.stack([q / (_MU * s), 1 / (rho[i] * q)])
        if i == len(top) - 1:
            a = b
        else:
            t = np.tanh((top[i + 1] - top[i]) * 1e3 * q)
            a = b * (a + b * t) / (b + a * t)
    return a


def ocean_transfer(
    depth, spacing, s, profile, *, height=0.0, conductivity=3.2, thin=False, rtol=2e-7
):
    """Map horizontal input to north, east and down at frequency s.

    Supply depths in m on a uniform periodic grid with
    shape (2, N, N). Indices increase northward and eastward. Depths in
    planes 0 and 1 are sampled half a cell north and east of the grid
    nodes respectively. The receiver is above node (N//2, N//2). Use
    the same layered profile format as sc_earth.reflection.

    Time convention exp(s t). The input is the broad horizontal ground
    field in the absence of lateral variation, already including the
    layered response. The vertical output is the local anomaly only.
    The full horizontal output replaces the background horizontal field.

    thin=True uses conductivity times water depth. Otherwise match the
    exact water column input admittance at zero horizontal wavenumber.
    This approximation omits lateral diffusion inside the water column.
    Returns the complex 3 by 2 map and iterations and relative residual
    of the transformed system, maximized over the two polarizations.
    """
    depth = np.asarray(depth, dtype=float)
    if (
        depth.ndim != 3
        or depth.shape[0] != 2
        or depth.shape[1] != depth.shape[2]
        or depth.shape[1] < 3
        or not np.all(np.isfinite(depth))
        or np.any(depth < 0)
    ):
        raise ValueError("Expected finite nonnegative depths of shape (2,N,N).")
    if (
        not np.isfinite([spacing, s, height, conductivity, rtol]).all()
        or spacing <= 0
        or height < 0
        or conductivity <= 0
        or s == 0
        or s.real < 0
        or not 0 < rtol < 1
    ):
        raise ValueError(
            "Require positive spacing and conductivity, nonnegative height, nonzero s in the closed right half-plane and 0 < rtol < 1."
        )
    n = depth.shape[-1]
    D = np.expm1(2j * np.pi * np.fft.fftfreq(n)) / spacing
    D = np.stack(np.broadcast_arrays(D[:, None], D[None, :]))
    k = np.sqrt(np.sum(abs(D) ** 2, axis=0))
    L = D / np.where(k > 0, k, 1.0)
    te, tm = _admittance(k, s, profile)
    rock = te[0, 0]
    te = te + k / (s * _MU)
    # TE and TM are degenerate at k=0.
    if thin:
        sheet = conductivity * depth
    else:
        q = np.sqrt(s * _MU * conductivity)
        y = conductivity / q
        t = np.tanh(q * depth)
        sheet = y * (rock + y * t) / (y + rock * t) - rock
    # Solve (A + sheet) u = h with u = E cross up. A is diagonal
    # in the two Fourier polarizations. The change of variable
    # x=(sheet+b)u avoids division by the water depth on land.
    b = np.sqrt(np.min(abs(tm)) * np.max(abs(sheet + rock)))
    R = (sheet - b) / (sheet + b)
    rl = (te - b) / (te + b)
    rt = (tm - b) / (tm + b)

    def project(q):
        return (L.conj() * q).sum(0)

    def apply(v):
        q = fft2(R * v.reshape(depth.shape))
        return v - ifft2(rt * q + (rl - rt) * L * project(q)).ravel()

    A = LinearOperator((depth.size, depth.size), matvec=apply, dtype=complex)
    site = n // 2
    out = np.empty((3, 2), complex)
    stats = []
    for i, h in enumerate(np.eye(2)):
        rhs = np.broadcast_to((2 * b / (rock + b)) * h[:, None, None], depth.shape).ravel()
        calls = 0

        def count(_):
            nonlocal calls
            calls += 1

        x, info = bicgstab(A, rhs, rtol=rtol, callback=count, maxiter=300)
        if info or np.linalg.norm(A @ x - rhs) > 5 * rtol * np.linalg.norm(rhs):
            x, info = gmres(
                A, rhs, rtol=rtol, callback=count, callback_type="pr_norm", restart=25, maxiter=20
            )
        err = np.linalg.norm(A @ x - rhs) / np.linalg.norm(rhs)
        if info or not np.isfinite(err) or err > 5 * rtol:
            raise ArithmeticError(
                f"Ocean solve failed after {calls} iterations, relative residual {err}."
            )
        stats.append((calls, err))
        u = x.reshape(depth.shape) / (sheet + b)
        # Continue the anomalous magnetic field in the insulating air.
        down = -k / (s * _MU) * project(fft2(u)) * np.exp(-k * height)
        north, east = ifft2(L * down)
        out[:, i] = [
            h[0] + 0.5 * (north[site, site] + north[site - 1, site]),
            h[1] + 0.5 * (east[site, site] + east[site, site - 1]),
            ifft2(down)[site, site],
        ]
    return out, np.max(stats, axis=0)
