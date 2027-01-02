"""Earth induction in the Dong replay, in geographic Schmidt harmonics.

All currents lie outside the sphere. A layered, nonmagnetic conductor
reflects each regular Br coefficient into one irregular coefficient.
Use the observation alone or also return its work to the currents.
"""

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.special import ive, kve

from experiments.gap_native.global_fields import RE, RI
from experiments.gap_native.global_induction import diagnose, solve, with_reference
from experiments.gap_native.matched_study import delays
from experiments.gap_native.sc_replay import contour
from experiments.gap_native.surface_modes import current_trace

SPHERE = 6350e3  # m, below every observatory
# NERC 2012 GMD report, figure 10. Layer tops (km), resistivity (ohm m).
PROFILES = {
    "Quebec": ([0, 15, 25, 150, 350], [20000, 200, 1000, 100, 3]),
    "BC": ([0, 4, 10, 15, 35, 100, 400, 600], [500, 150, 20, 100, 300, 100, 10, 1]),
}


def _ratio_reflection(s, n, radii, rho):
    """Propagate admittance using adjacent-order Bessel ratios.

    For nu=n+1/2, p=z I_(nu+1)/I_nu and k=z K_(nu+1)/K_nu.
    Recur down for I and up for K. Only the change in K/I across
    a layer enters. The degree-zero ratio follows from sinh and exp.
    """
    q = np.sqrt(s * MU0 / np.asarray(rho))
    inner = q[:, :-1] * radii[1:]
    outer = q * radii
    z = np.concatenate((inner, outer), axis=1)
    z2 = z * z
    N = len(n)
    # A zero tail 32 orders beyond N is sufficient at |z| <= N/2.
    # At larger arguments use the well-scaled terminal ratio.
    p = np.zeros((N + 1, *z.shape), dtype=z.dtype)
    for j in range(N + 31, N - 1, -1):
        p[N] = z2 / (2 * j + 3 + p[N])
    big = abs(z) > N / 2
    b = z[big]
    p[N][big] = b * ive(N + 1.5, b) / ive(N + 0.5, b)
    for j in range(N, 0, -1):
        p[j - 1] = z2 / (2 * j + 1 + p[j])
    k = np.empty_like(p)
    k[0] = z + 1
    for j in range(1, N + 1):
        k[j] = 2 * j + 1 + z2 / k[j - 1]

    # y is the excess over n+1, avoiding low-frequency cancellation.
    y = p[1:, :, -1]
    for j in range(len(rho) - 2, -1, -1):
        i, o = j, j + len(rho) - 1
        a, b = z[:, i], z[:, o]
        change = np.exp(2 * (a - b)) * np.expm1(-2 * a) / np.expm1(-2 * b)
        factor = (k[:-1, :, o] / k[:-1, :, i]) * (p[:-1, :, i] / p[:-1, :, o])
        ratio = (p[1:, :, i] - y) / (y + k[1:, :, i]) * change * np.cumprod(factor, axis=0)
        y = (p[1:, :, o] - ratio * k[1:, :, o]) / (1 + ratio)
    return y.T / (2 * n + 1 + y.T)


def reflection(s, degree, profile):
    """Return minus induced over applied Br at the sphere, degrees 1..N.

    Propagate y = r u'/u for u = r² Br across constant conductivity
    layers from the regular centre. In each layer u is a combination
    of sqrt(r) times I and K of order n+1/2. Match u and u' at each
    interface. Use scaled Bessel functions on the replay contour.
    """
    depth, rho = profile
    radii = SPHERE - 1000 * np.asarray(depth)
    s = np.atleast_1d(s)[:, None]
    if (
        len(rho) != len(radii)
        or radii[0] != SPHERE
        or radii[-1] <= 0
        or np.any(np.diff(radii) >= 0)
        or min(rho) <= 0
        or np.any(s.real <= 0)
    ):
        raise ValueError("Use positive resistivities, increasing depths and Re(s) > 0.")
    n = np.arange(1, degree + 1)
    nu = n + 0.5

    # At very high degree in a resistive layer the scaled I values can
    # underflow. Even a finite quotient may then be wrong.
    # Check the smallest argument at the largest order in the stack.
    rmin = np.r_[radii[1:], radii[-1]]
    zmin = np.min(rmin / np.sqrt(rho)) * np.sqrt(s * MU0)
    tiny = np.finfo(float).tiny / np.finfo(float).eps
    if np.any(np.abs(ive(degree + 1.5, zmin)) < tiny):
        return _ratio_reflection(s, n, radii, rho)

    def modes(z):
        i, k = ive(nu, z), kve(nu, z)
        return i, k, n + 1 + z * ive(nu + 1, z) / i, n + 1 - z * kve(nu + 1, z) / k

    z = radii[-1] * np.sqrt(s * MU0 / rho[-1])
    y = n + 1 + z * ive(nu + 1, z) / ive(nu, z)
    for j in range(len(rho) - 2, -1, -1):
        q = np.sqrt(s * MU0 / rho[j])
        zi, zo = radii[j + 1] * q, radii[j] * q
        ii, ki, hi, gi = modes(zi)
        io, ko, ho, go = modes(zo)
        # Ratio of K and I contributions, first at the inner edge.
        ratio = (hi - y) / (y - gi)
        dz = zo - zi
        ratio *= (ko / ki) * (ii / io) * np.exp(-dz - dz.real)
        y = ho + ratio / (1 + ratio) * (go - ho)
    return (y - (n + 1)) / (y + n)


def induced(run, profile, *, degree=48, dt=5):
    """Return induced Br in nT at RE for prescribed currents."""
    times, s, (br,), recover = contour(run["times"], [run["br"]], dt=dt)
    n = np.asarray(SHBasis(degree, degree).n)
    if br.shape[1] != len(n):
        raise ValueError("Supply the full triangular Br spectrum for this degree.")
    g = reflection(s, max(n), profile)
    if not np.isfinite(g).all():
        raise ArithmeticError("Nonfinite Earth reflection on this contour.")
    return times, recover(-br * g[:, n - 1] * (SPHERE / RE) ** (2 * n + 1))


def _reaction(model, degree):
    """Append algebraic columns dual to the regular potential Cx.

    At perfect reflection the block is [H C.T; C D^-1]. At finite
    conductivity replace D by D g(s). Its Schur complement subtracts
    the reciprocal image inductance, including sheet-line cross terms.
    """
    space = model["space"]
    n = np.asarray(space["trace_basis"].n)
    if not 1 <= degree <= max(n):
        raise ValueError("The feedback degree must be present in the current trace.")
    keep = n <= degree
    n = n[keep]
    d = 4 * np.pi * MU0 * RI * n / (n + 1) * (SPHERE / RI) ** (2 * n + 1)
    m = space["low"].shape[1]
    q = len(n)
    extra = m + np.arange(q)
    old = np.r_[0:m, m + q : len(model["H"]) + q]
    H = np.zeros((len(old) + q,) * 2)
    H[np.ix_(old, old)] = model["H"]
    H[extra, extra] = 1 / d
    H[extra, m + q :] = ((n + 1) / (2 * n + 1))[:, None] * space["trace_projection"][keep]
    H[m + q :, extra] = H[extra, m + q :].T
    legs = []
    for leg in model["legs"]:
        w = leg["w"]
        if np.any(w <= 0):
            raise ValueError("Use the replay quadrature without probes.")
        B = np.concatenate((leg["B"], leg["moments"][..., keep] / w[:, None, None]), axis=2)
        legs.append(dict(leg, B=B))
    space = dict(space, low=np.pad(space["low"], ((0, 0), (0, q))))
    # C is evaluated independently of the magnetic trial space. Check
    # positive energy even for the strongest (perfect) subtraction.
    gram = H.copy()
    for leg in legs:
        B = leg["B"]
        L = np.linalg.cholesky(leg["L"])
        x = np.linalg.solve(L, B) * np.sqrt(leg["w"])[:, None, None]
        x = x.reshape(-1, m + q)
        gram[: m + q, : m + q] -= x.T @ x
    # A coarse magnetic observation can leave exact null directions.
    scales = np.sqrt(abs(gram.diagonal()))
    scales[scales == 0] = 1
    eigenvalues = np.linalg.eigvalsh(gram / np.outer(scales, scales))
    if eigenvalues[0] < -100 * len(gram) * np.finfo(float).eps * eigenvalues[-1]:
        raise ValueError("Negative magnetic energy in the perfect-image limit.")
    return dict(model, space=space, H=H, legs=legs), extra, keep, d


def feedback(model, times, voltage, current, profile, *, degree=48, dt=5):
    """Return Earth work to the currents at fixed MAGE reference.

    Separate the field of the new currents from the induced field.
    Restrict feedback only, always observe the whole current trace.
    """
    extended, extra, keep, d = _reaction(model, degree)
    delay = delays(model)
    knots, s, (v, i), recover = contour(times, [voltage, current], dt=dt)
    space = model["space"]
    n = np.asarray(space["trace_basis"].n)
    basis = space["interior_basis"]
    select = (basis.n <= max(n)) & (basis.m <= max(space["trace_basis"].m))
    radial = -1e9 * MU0 / RI * n * (RE / RI) ** (n - 1)
    g = reflection(s, max(n), profile)[:, n - 1]
    primary, work, residual = [], [], []
    for z, vt, it, r in zip(s, v, i, g, strict=True):
        H = extended["H"].astype(complex)
        H[extra, extra] = 1 / (d * r[keep])
        driven = with_reference(dict(extended, H=H), vt, it)
        state = solve(driven, z, return_time=delay)
        c = current_trace(driven, state)
        primary.append(radial * c)
        y = state["z"][extra]
        target = -d * r[keep] * c[keep]
        residual.append(np.linalg.norm(y - target) / max(np.linalg.norm(target), 1e-30))
        # Add the reciprocal image term to the original work.
        raw = dict(state, z=np.delete(state["z"], extra))
        a = diagnose(with_reference(model, vt, it), raw, z)
        power = a["wind"] + a["injected"] - a["joule"] - a["open"] - a["gas"]
        stored = z.real * (a["magnetic"] + a["kinetic"]) + (z * np.vdot(c[keep], y)).real
        work.append(abs(power - stored) / max(abs(a["injected"]) + abs(a["wind"]), 1e-30))
    br = np.zeros((len(knots), len(select)))
    secondary = np.zeros_like(br)
    br[:, select] = recover(np.stack(primary))
    secondary[:, select] = recover(-np.stack(primary) * g * (SPHERE / RE) ** (2 * n + 1))
    return dict(times=knots, br=br, induced=secondary, work=max(work), residual=max(residual))
