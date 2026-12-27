"""Distributed shear inertia from the footprint to a fixed termination.

CPU reference in SI. Travel is ordered outward on each leg. The state
contains two covariant voltage derivatives and the two dual currents
flowing outward. Keep these components on each ray until the two sides
of the exchange surface have been matched.
"""

import numpy as np
from scipy.constants import c, mu_0

from pynamit.simulation.electrodynamics.gap_tubes import _direction


def geographic_angles(e):
    """Return geocentric colatitude and longitude in degrees."""
    return np.degrees(np.arccos(e[..., 2])), np.degrees(np.arctan2(e[..., 1], e[..., 0]))


def geometry(chart, side, apex, slope, stop, cells):
    """Trace a leg at fixed apex radius and longitude.

    apex is in m, slope contains its q and phi derivatives. Angles
    are absolute dipole-equivalent latitude. The full tube ends at
    the apex or the specified upper sphere, whichever comes first.
    """
    ri = chart["ri"]
    rb = chart["r0"] * ri
    if not (cells >= 2 and np.all(apex > rb) and stop > rb):
        raise ValueError("Resolve a positive length with at least two cells.")
    start = np.arccos(np.sqrt(rb / apex))
    end = np.arccos(np.sqrt(np.minimum(1.0, stop / apex)))
    # Quadratic clustering resolves the F layer near the lower end.
    knots = start[:, None] + (end - start)[:, None] * np.linspace(0, 1, cells + 1) ** 2
    angles = (knots[:, :-1] + knots[:, 1:]) / 2
    angles = np.column_stack((start, angles, end))
    radius = apex[:, None] * np.cos(angles) ** 2
    columns = len(chart["phi"])
    r = radius / ri
    e, er, ea, ep = [
        v.reshape(cells + 2, -1, 3).swapaxes(0, 1)
        for v in _direction(chart, side, r.T.reshape(-1, columns), angles.T.reshape(-1, columns))
    ]
    radial = e + r[..., None] * er
    tangent = radius[..., None] * (ea - 2 * np.tan(angles)[..., None] * radial)
    length = np.linalg.norm(tangent, axis=-1)
    t = tangent / length[..., None]
    # The perpendicular metric is independent of the chosen parameter
    # on a line. At fixed angle, only the radial change of L remains.
    x = radial[:, :, None, :] * (np.cos(angles) ** 2)[:, :, None, None] * slope[:, None, :, None]
    x[:, :, 1] += radius[..., None] * ep
    x -= np.sum(x * t[:, :, None, :], axis=-1, keepdims=True) * t[:, :, None, :]
    g = x @ x.swapaxes(-1, -2)
    area = np.sqrt(np.linalg.det(g))
    M = area[..., None, None] * np.linalg.inv(g)
    theta, phi = geographic_angles(e)
    B = np.linalg.norm(chart["field"].field_components(radius, theta, phi), axis=0)
    flux = B * area
    return dict(
        theta=theta[:, 1:-1],
        phi=phi[:, 1:-1],
        knots=knots,
        apex=apex,
        radius=radius[:, 1:-1],
        B=B[:, 1:-1],
        length=length[:, 1:-1] * (knots[:, :-1] - knots[:, 1:]),
        M=M[:, 1:-1],
        base=M[:, 0],
        top=M[:, -1],
        drift=abs(flux / flux[:, [0]] - 1).max(),
    )


def wave_line(leg, rho):
    """Form the series magnetic and shunt polarization matrices.

    L = mu0 dl M^-1, C = (rho/B² + epsilon0) dl M, LC = dt² I.
    Use physical mass in kg/m³, dl in m, B in T. The light speed
    is physical. There is no independent fitted line impedance.
    """
    rho = np.asarray(rho, float)
    if rho.shape != leg["B"].shape or not np.all((rho > 0) & np.isfinite(rho)):
        raise ValueError("Supply positive mass per volume at every leg midpoint.")
    dx = leg["length"]
    dt = dx * np.hypot(np.sqrt(mu_0 * rho) / leg["B"], 1 / c)
    L = np.linalg.inv(leg["M"]) * (mu_0 * dx)[..., None, None]
    C = leg["M"] * (dt**2 / (mu_0 * dx))[..., None, None]
    return dict(L=L, C=C, dt=dt, light=dx / c, knots=leg["knots"], apex=leg["apex"])


def lower_fractions(line, cut):
    """Return the fraction below the cut in every fixed angular cell."""
    if not (np.ndim(cut) == 0 and np.isfinite(cut) and cut > 0):
        raise ValueError("Supply a positive exchange radius in m.")
    k = line["knots"]
    angle = np.arccos(np.sqrt(np.minimum(1.0, cut / line["apex"])))
    return np.clip((k[:, :-1] - angle[:, None]) / (k[:, :-1] - k[:, 1:]), 0, 1)


def transfer(line, s, fraction=None, *, vacuum=False):
    """Propagate [V,I] from the far end to the near end of the span.

    Every homogeneous cell has an exact exponential. For the vacuum
    control retain its magnetic compliance and remove material inertia.
    vacuum is a bool or one bool per ray.
    A segment of zero length gives the identity even at the fold.
    """
    if not (np.ndim(s) == 0 and np.isfinite(s) and s.real > 0):
        raise ValueError("Use a finite Laplace frequency in the right half-plane.")
    L, C, dt = line["L"], line["C"], line["dt"]
    if fraction is None:
        fraction = np.ones_like(dt)
    T = np.broadcast_to(np.eye(4, dtype=complex), (len(dt), 4, 4)).copy()
    if np.any(vacuum):
        mask = np.broadcast_to(vacuum, (len(dt),))
        transit = np.where(mask[:, None], line["light"], dt)
        C = C * ((transit / dt) ** 2)[..., None, None]
        dt = transit
    if (np.sum(fraction * dt, axis=1) * s.real).max() > 12:
        raise ValueError("Use a less shifted contour for this transfer representation.")
    use = np.flatnonzero(np.any(fraction > 0, axis=0))
    for j in use:
        step = s * fraction[:, j]
        z = step * dt[:, j]
        a = np.cosh(z)[:, None, None]
        b = (np.sinh(z) / dt[:, j])[:, None, None]
        left = T[:, :, :2]
        right = T[:, :, 2:]
        T[:, :, :2], T[:, :, 2:] = (
            a * left + b * (right @ C[:, j]),
            a * right + b * (left @ L[:, j]),
        )
    return T


def spans(line, s, cut=None, *, vacuum_below=False):
    """Compute the two independent spans, or the unsplit reference."""
    if cut is None:
        if np.any(vacuum_below):
            raise ValueError("The vacuum control requires a cut.")
        return transfer(line, s), None
    below = lower_fractions(line, cut)
    return transfer(line, s, below, vacuum=vacuum_below), transfer(line, s, 1 - below)


def terminals(T):
    """Give the two-terminal current blocks, positive into the line."""
    B = np.linalg.inv(T[:, :2, 2:])
    return T[:, 2:, 2:] @ B, -B.swapaxes(-1, -2), B @ T[:, :2, :2]


def terminate(T, Y):
    """Transport a passive outgoing load to the base of an open leg."""
    v = T[:, :2, :2] + T[:, :2, 2:] @ Y
    i = T[:, 2:, :2] + T[:, 2:, 2:] @ Y
    return i @ np.linalg.inv(v)
