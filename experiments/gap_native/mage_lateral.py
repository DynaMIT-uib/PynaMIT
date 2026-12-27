"""Pressure exchange between neighboring closed dipole labels.

Frozen, axisymmetric background, no mean convection. p is north
latitude at the cut and phi is longitude in radians. F is positive
magnetic flux per dp dphi. The voltage Phi gives pdot = -Phi_phi/F.
Power is the sum of terminal voltage times current into the tube.

Use SI throughout. Keep parallel gas motion in the pressure branch.
Transverse inertia belongs exclusively to the two shear legs.
"""

import numpy as np
from scipy.constants import mu_0
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import eigh_tridiagonal

from experiments.gap_native.mage_return import sections

GAMMA = 5 / 3


def interchange(volume, pressure, dlogV, dlogP, beta=0.0):
    """Stiffness for a common displacement in p, per weber.

    V is volume per flux (m³/Wb), P in Pa. Log derivatives
    are with respect to p. For fixed field geometry beta=0.
    The optional thin-filament correction assumes instantaneous
    transverse pressure balance. It is a separate sensitivity.
    A negative result is an available source of energy.
    """
    entropy_slope = dlogP + GAMMA * dlogV
    volume_slope = (dlogV - 0.5 * beta * dlogP) / (1 + 0.5 * GAMMA * beta)
    return pressure * volume * entropy_slope * volume_slope


def sound_modes(z, B, rho, parallel_shift, volume, pressure):
    """Eliminate internal longitudinal displacements on one path.

    z is cumulative volume fraction from 0 to 1. The shift h is
    the along-path component of dx/dp at fixed z, in m/radian.
    A displacement u in p and a relative displacement eta in z
    give physical parallel displacement h u + B V eta. Enforce
    eta=0 at the end surfaces, so particles can slide along the
    spheres. The extra potential energy per weber is
    gamma P V integral |d eta/dz|² dz / 2.

    Return squared frequencies, effective masses and the endpoint
    quadrature mass. This last contribution tends to zero on
    refinement. Diagonal mass uses the dual volume of each node.
    """
    z, B, rho, h = (np.asarray(a, float) for a in (z, B, rho, parallel_shift))
    if (
        z.ndim != 1
        or len(z) < 3
        or z[0] != 0
        or z[-1] != 1
        or np.any(np.diff(z) <= 0)
        or not all(a.shape == z.shape and np.isfinite(a).all() for a in (z, B, rho, h))
        or not np.all((B > 0) & (rho > 0))
        or not (np.isfinite(volume) and volume > 0 and np.isfinite(pressure) and pressure > 0)
    ):
        raise ValueError("Use a complete tube with positive field, mass, pressure and volume.")
    dz = np.diff(z)
    weight = 0.5 * volume * rho * (np.r_[0, dz] + np.r_[dz, 0])
    sqrt_mass = (np.sqrt(weight) * B * volume)[1:-1]
    spring = GAMMA * pressure * volume / dz
    diagonal = (spring[1:] + spring[:-1]) / sqrt_mass**2
    off = -spring[1:-1] / (sqrt_mass[:-1] * sqrt_mass[1:])
    omega2, modes = eigh_tridiagonal(diagonal, off)
    if np.min(omega2) <= 0:
        raise ArithmeticError("The fixed-end sound operator must be positive.")
    coupling = np.sqrt(weight) * h
    mass = (modes.T @ coupling[1:-1]) ** 2
    return omega2, mass, np.sum(coupling[[0, -1]] ** 2)


def acoustic_impedance(s, omega2, mass, edge_mass, keep=None):
    """Parallel force per label velocity at Laplace frequency s.

    Retain low modes explicitly. Higher modes comove with the
    material chart in their low-frequency limit. Lump their
    positive masses into the inertial term to preserve its slope.
    """
    if keep is not None and not 0 <= keep <= omega2.shape[-1]:
        raise ValueError("The retained mode count must fit the discretization.")
    if keep is not None:
        edge_mass = edge_mass + mass[..., keep:].sum(axis=-1)
        omega2, mass = omega2[..., :keep], mass[..., :keep]
    s = np.asarray(s)
    moving = mass * omega2 / (s[..., None] ** 2 + omega2)
    return s * (edge_mass + moving.sum(axis=-1))


def tube_background(paths, step, latitude, *, stride=1):
    """Read traced Dong tubes and compute a ring equilibrium.

    The pressure model uses longitude means of V and effective
    P. Evaluate the shift and acoustic spectra on each path.
    Keep the measured geometry and density for the shear legs.
    Include an extra ring on both sides for spatial derivatives.
    """
    p = np.asarray(latitude, float)
    dp = p[1] - p[0]
    if not np.allclose(np.diff(p), dp) or dp <= 0:
        raise ValueError("Require evenly spaced north latitude in degrees.")
    lat = np.r_[p[0] - dp, p, p[-1] + dp]
    lon = np.arange(15, 360, 30)
    i = np.flatnonzero(
        (paths["run"] == "dong") & (paths["step"] == step) & np.isin(paths["lat_deg"], lat)
    )
    i = i[np.lexsort((paths["lon_deg"][i], paths["lat_deg"][i]))].reshape(len(lat), len(lon))
    if (
        not np.all(paths["lat_deg"][i] == lat[:, None])
        or not np.all(paths["lon_deg"][i] == lon)
        or not np.all(paths["valid"][i] & (paths["open_flags"][i] == 0))
        or stride <= 0
        or (paths["s_m"].shape[1] - 1) % stride
    ):
        raise ValueError("Require full screened rings, both neighbors and both endpoints.")
    s, B, rho, P = (paths[k][i][..., ::stride] for k in ("s_m", "B_T", "rho_kg_m3", "pressure_Pa"))
    xyz = paths["xyz_m"][i][..., ::stride, :]
    index = i[1:-1].ravel()
    br = abs(paths["br_T"][index, 0])
    radius = np.linalg.norm(paths["xyz_m"][index, 0], axis=-1)
    F = br * radius**2 * np.cos(np.radians(paths["lat_deg"][index]))
    data = ring_profiles(np.radians(dp), s, B, rho, P, xyz)
    return dict(index=index, flux=F, **{k: v[len(lon) : -len(lon)] for k, v in data.items()})


def ring_profiles(dp, s, B, rho, P, xyz):
    """Return the spring and parallel modes for equally spaced rings.

    The label can be north latitude (rad) or dipole L. Input
    shape is ring, longitude, path node, with a final Cartesian
    axis for positions in metres. Differentiate on the same path
    parameter across the rings. Output flattens the first two axes.
    """
    partial = cumulative_trapezoid(1 / B, s, axis=-1, initial=0)
    V = partial[..., -1]
    z = partial / V[..., None]
    # Adiabatically mix along the tube conserving integral P^(1/gamma)
    # dV and diagnose how far this is from the mean pressure.
    P_eff = np.trapezoid(P ** (1 / GAMMA), z, axis=-1) ** GAMMA
    mean_P = np.trapezoid(P, z, axis=-1)
    mean_V = V.mean(axis=1)
    Pe = P_eff.mean(axis=1)
    beta = 2 * mu_0 * Pe[:, None] * np.trapezoid(B**-2, z, axis=-1)

    def slope(a):
        return np.gradient(a, dp, axis=0, edge_order=2)

    # Convert positions differentiated at fixed path parameter
    # to the derivative at fixed fractional volume. dl/dz = B V.
    tangent = np.gradient(xyz, axis=2, edge_order=2)
    tangent /= np.linalg.norm(tangent, axis=-1, keepdims=True)
    h = (tangent * slope(xyz)).sum(axis=-1) - (B * V[..., None]) * slope(z)
    kargs = (mean_V, Pe, slope(np.log(mean_V)), slope(np.log(Pe)))
    k = interchange(*kargs)
    kb = interchange(*kargs, beta.mean(axis=1))
    modes = [
        sound_modes(z[j, k], B[j, k], rho[j, k], h[j, k], V[j, k], Pe[j])
        for j in range(len(V))
        for k in range(V.shape[1])
    ]
    omega2, mass, edge = (np.stack(x) for x in zip(*modes, strict=True))

    sound = np.trapezoid(np.sqrt(rho / (GAMMA * P)), s, axis=-1)
    return dict(
        entropy_slope=np.repeat(kargs[3] + GAMMA * kargs[2], V.shape[1]),
        stiffness=np.repeat(k, V.shape[1]),
        balanced=np.repeat(kb, V.shape[1]),
        omega2=omega2,
        mass=mass,
        edge_mass=edge,
        volume=V.ravel(),
        pressure=P_eff.ravel(),
        pressure_ratio=(P_eff / mean_P).ravel(),
        beta=beta.ravel(),
        sound_s=sound.ravel(),
    )


def _pulse(tau, Y, spring, launch, *, count, bins, step, modes):
    """Propagate a specified terminal impulse.

    A line tick dt=T/count propagates waves exactly. The central
    spring current is k integral v dt. For each parallel mode use
    d'=v-u and u'=omega² d, giving reaction m omega² d. Implicit
    midpoint gives current = history + admittance * v on this
    tick. This update conserves the sum of wave and load energy.
    """
    dt, layers = sections(tau, Y, count)
    tick = dt[:, 0]
    half = tick / 2
    y = np.column_stack((Y[:, 0], layers, Y[:, -1])).T
    left, right = y[:-1], y[1:]
    r = (left - right) / (left + right)
    h = 2 * np.sqrt(left * right) / (left + right)
    j = count // 2
    lroot, rroot = np.sqrt(left[j]), np.sqrt(right[j])
    pos, neg = np.zeros_like(r), np.zeros_like(r)
    pos[0], neg[-1] = launch.T
    state = np.zeros_like(tick)
    admittance = spring * half
    if modes is not None:
        omega2, mass, extra = modes
        factor = 1 / (1 + half[:, None] ** 2 * omega2)
        force = omega2 * mass
        tangent = (force * factor).sum(axis=1)
        admittance = admittance + half * tangent + extra / half
        d, u = np.zeros_like(mass), np.zeros_like(mass)
        old_v = np.zeros_like(tick)
    total = left[j] + right[j] + admittance
    out = np.zeros((bins, len(tick), 2))
    for n in range(int(np.ceil(bins * step / tick.min()))):
        a, b = r * pos + h * neg, h * pos - r * neg
        history = spring * state
        if modes is not None:
            base = (d - half[:, None] * u) * factor
            history = history + (force * base).sum(axis=1) - extra * old_v / half
        v = (2 * (lroot * pos[j] + rroot * neg[j]) - history) / total
        a[j] = lroot * v - pos[j]
        b[j] = rroot * v - neg[j]
        state += tick * v
        if modes is not None:
            mid = base + (half * v)[:, None] * factor
            u += tick[:, None] * omega2 * mid
            d = 2 * mid - d
            old_v = 2 * v - old_v
        pos[1:] = b[:-1]
        neg[:-1] = a[1:]
        pos[0] = neg[-1] = 0
        lag = tick * n / step
        i = lag.astype(int)
        for k in (i, i + 1):
            ix = np.flatnonzero(k < bins)
            w = 1 - np.abs(lag[ix] - k[ix])
            out[k[ix], ix, 0] += w * a[0, ix]
            out[k[ix], ix, 1] += w * b[-1, ix]
    return out


def pressure_kernel(tau, Y, spring, *, count, bins, step=10.0, modes=None, pair=False):
    """Causal return of the azimuthal component on each path.

    Supply path by node flight times and admittances and the
    per-path pressure stiffness divided by F in S/s. Optional
    modes are squared frequencies, modal masses divided by F
    and unresolved mass divided by F. Output axes are lag,
    path, receiving end, launching end. Order is north, south.

    For pair=True apply terminal sqrt(Y) weights at reception
    by reciprocity, reducing the kernel to lag, path and launch.
    """
    tau, Y, spring = (np.asarray(a, float) for a in (tau, Y, spring))
    if (
        tau.ndim != 2
        or tau.shape != Y.shape
        or spring.shape != (len(tau),)
        or not len(tau)
        or not np.isfinite(step)
        or step <= 0
        or bins < 1
    ):
        raise ValueError("Require complete paths, positive step and lag count.")
    if not np.all(np.isfinite(spring) & (spring >= 0)):
        raise ValueError("Passive forecast requires a stable equilibrium.")
    if modes is not None:
        modes = tuple(np.asarray(x, float) for x in modes)
        omega2, mass, edge = modes
        if (
            omega2.ndim != 2
            or omega2.shape != mass.shape
            or omega2.shape[0] != len(tau)
            or edge.shape != spring.shape
            or not all(np.isfinite(x).all() for x in modes)
            or np.any(omega2 <= 0)
            or np.any(mass < 0)
            or np.any(edge < 0)
        ):
            raise ValueError("Use positive frequencies and nonnegative masses on each path.")
    options = dict(count=count, bins=bins, step=step, modes=modes)
    if pair:
        return _pulse(tau, Y, spring, np.sqrt(Y[:, [0, -1]]), **options)
    launches = np.broadcast_to(np.eye(2)[:, None, :], (2, len(tau), 2))
    return np.stack([_pulse(tau, Y, spring, b, **options) for b in launches], axis=-1)
