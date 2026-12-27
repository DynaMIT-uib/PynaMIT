"""Paired tube labels for a spherical cut below the returning apex.

Use the same apex radius L and longitude phi for both legs. The
coordinates q within each current region have fixed limits even when
the transit-time contour and the open-closed boundary vary in phi.
A crossing cosine sqrt(1-r_c/L) is a tube label in a traced field.
It equals the sine of crossing latitude only on a centered dipole.
"""

import numpy as np
from kompe import SphericalGrid

from pynamit.geomagnetism.open_flux import _apex, _descend
from pynamit.simulation.electrodynamics.gap_connector import connector_limit, dipole_arc_length
from pynamit.simulation.electrodynamics.gap_tubes import _direction, _periodic, traced_tube_chart


def _transit(field, rc, phi, tau, speed):
    """One-way time (s) along the entire exterior arc, leg to leg."""
    if field.kind == "dipole":
        return dipole_arc_length(rc, tau) / speed
    apex, _ = _apex(field, rc / (1 - tau**2), phi)
    side = np.repeat([-1.0, 1.0], len(phi))
    _, lengths = _descend(
        field, np.tile(apex, (2, 1)), np.full_like(side, rc), side, return_length=True
    )
    return lengths.reshape(2, -1).sum(axis=0) / speed


def _transit_contour(field, rc, phi, outer, interval, speed):
    """Solve T(tau,phi) = interval inside each returning band."""
    last = _transit(field, rc, phi, outer, speed)
    if np.all(last <= interval):
        return outer
    if np.any(last <= interval):
        raise NotImplementedError("The untied band ends at only some apex longitudes.")

    # Start from a dipole, then update the slope by secants. A
    # bracket keeps each trial strictly on the closed branch.
    guess = connector_limit(rc, outer.max(), interval, speed)
    if field.kind == "dipole":
        return np.full_like(phi, guess)
    lo, hi = np.zeros_like(outer), outer.copy()
    tau = np.where(guess < hi, guess, hi * interval / last)
    slope = 2 * (rc / speed * np.sqrt(1 + 3 * tau**2) + tau * interval) / (1 - tau**2)
    error = _transit(field, rc, phi, tau, speed) - interval
    for _ in range(20):
        active = abs(error) > 1e-9
        if not np.any(active):
            return tau
        lo = np.where(error < 0, tau, lo)
        hi = np.where(error > 0, tau, hi)
        trial = tau - error / slope
        trial = np.where((trial > lo) & (trial < hi), trial, (lo + hi) / 2)
        trial = np.where(active, trial, tau)
        updated = _transit(field, rc, phi, trial, speed) - interval
        np.divide(updated - error, trial - tau, out=slope, where=active & (updated != error))
        tau, error = trial, updated
    raise ArithmeticError("The exterior transit-time contour did not converge.")


def _join_apices(chart, rc):
    """Use a common angular endpoint for the two interpolated legs.

    On each radius both Legendre series must approach the same
    apex as |lambda| tends to zero. Preserve their mean and fix
    the position at the actual grazing curve by B_r = 0. Extend
    each endpoint correction as (1 - 2 |lambda| / pi)², the
    quadratic preserving both the pole and its derivative.
    """
    tables = chart["tables"]
    nr, nt = tables[1][0].shape[1:3]
    endpoint = (-1.0) ** np.arange(nt)
    limits = {s: np.einsum("pntk,t->pnk", tables[s][0], endpoint) for s in (-1, 1)}
    common = (limits[-1] + limits[1]) / 2
    phi = chart["phi"]
    apex, _ = _apex(chart["field"], np.full_like(phi, rc), phi)
    radial = np.polynomial.legendre.legvander(2 * chart["ri"] / rc - 1, nr - 1)[0]
    common[:, 0] += apex / rc - np.einsum("pnk,n->pk", common, radial)
    joined = {}
    lift = np.array([1 / 3, -1 / 2, 1 / 6])
    for side, limit in limits.items():
        table = tables[side][0].copy()
        table[:, :, :3] += (common - limit)[:, :, None] * lift[:, None]
        joined[side] = table, _periodic(table, 1)
    return joined


def crossing_chart(field, ri, rc, rim, interval, speed, *, chart=None):
    """Locate active wave and connector patches at each longitude.

    Radii ri and rc are in m, interval in s and speed in m/s.
    The stored radii r0, rim and tie are in units of ri. The
    scalar tau_o and tau_tie index the reference basis. Use the
    per-longitude physical_o and physical_tie for positions.
    """
    phi = np.asarray(rim.longitude)
    if not ri < rc < np.min(rim.radius):
        raise ValueError("The cut must lie above RI and below every last returning apex.")
    if not np.isfinite(interval) or interval < 0:
        raise ValueError("Supply a finite nonnegative coupling interval in s.")
    if interval and (speed is None or not np.isfinite(speed) or speed <= 0):
        raise ValueError("Supply a finite positive arc speed in m/s.")
    if chart is not None and (
        chart["field"] is not field or chart["ri"] != ri or not np.array_equal(phi, chart["phi"])
    ):
        raise ValueError("Reuse a chart only with the same field, radius and longitude grid.")
    outer = np.sqrt(1 - rc / rim.radius)
    tau_o = float(np.sqrt(1 - rc / rim.reference_radius))
    if interval:
        tied = _transit_contour(field, rc, phi, outer, interval, speed)
        if np.array_equal(tied, outer):
            tau_tie = tau_o
        else:
            tau_tie = connector_limit(rc, tau_o, interval, speed)
            if tau_tie == tau_o:
                # The reference dipole can have a shorter last
                # arc than every physical arc. Match mean width.
                tau_tie = tau_o * np.mean(tied / outer)
    else:
        tied = np.zeros_like(outer)
        tau_tie = 0.0
    if chart is None:
        chart = traced_tube_chart(field, ri, phi)
    if "tables" in chart and chart.get("r0") != rc / ri:
        chart = dict(chart, tables=_join_apices(chart, rc))
    return dict(
        chart,
        r0=rc / ri,
        rim=rim.radius / ri,
        tie=rc / ri / (1 - tied**2),
        physical_o=outer,
        physical_tie=tied,
        tau_o=tau_o,
        tau_tie=tau_tie,
    )


def _grid(unit):
    """Geocentric directions to model colatitude and longitude."""
    phi = np.arctan2(unit[:, 1], unit[:, 0])
    theta = np.arctan2(np.hypot(unit[:, 0], unit[:, 1]), unit[:, 2])
    return SphericalGrid(theta=np.degrees(theta), phi=np.degrees(phi) % 360)


def crossing_edge(chart, side, edge):
    """Return an edge on the cut in order of apex longitude."""
    rho = chart["r0"]
    if edge == "tie":
        tau = chart["physical_tie"]
    elif edge == "ocb":
        tau = chart["physical_o"]
    else:
        raise ValueError("Choose the tie or ocb edge.")
    if not np.any(tau):
        # At grazing there is just one point shared by both legs.
        r = np.full_like(tau, rho * chart["ri"])
        position, _ = _apex(chart["field"], r, chart["phi"])
        return _grid(position)
    angle = np.arcsin(tau)[None, :]
    unit = _direction(chart, side, np.full_like(angle, rho), angle)[0]
    return _grid(unit[0])


def crossing_patch(chart, rho, side, region, t, w):
    """Integrate a region on the sphere of radius rho in units of RI.

    The nodes t in (0,1) have weights w. q is normalized inverse
    apex radius in the closed and tied regions, normalized crossing
    cosine in the free band and normalized cap angle on the open
    tubes. The quadrature resolves the fold in sqrt(q-q_min).

    Return the area in RI² and gradients gp, gq and glat of apex
    longitude, q and |lambda| in units 1/RI, in radial, south and
    east components. Here cos²(lambda) = r/L. Longitude varies
    fastest. The one-dimensional dq is dq/dt on this shell.
    """
    phi, r0 = chart["phi"], chart["r0"]
    a, b = chart["physical_tie"], chart["physical_o"]
    t, w = np.asarray(t), np.asarray(w)
    u = t[:, None]
    ratio = rho / r0
    tau = None
    # Differentiate |lambda| on a fixed sphere in t and phi.
    # For q(t) the longitude derivative is also at fixed q.
    if region == "closed":
        z = (1 - 1 / rho) / (1 - 1 / r0)
        q, dq = z + (1 - z) * t**2, 2 * (1 - z) * t
        sine = np.broadcast_to(u * np.sqrt(1 - ratio), (len(t), len(phi)))
        cosine = np.sqrt(1 - sine**2)
        at = np.sqrt(1 - ratio) / cosine
        ap = np.zeros_like(at)
    elif region in ("tied", "band"):
        if region == "tied":
            q, dq = t**2, 2 * t
            tau, dt, dp = u * a, a, u * _periodic(a, 1)
        else:
            q, dq = t, np.ones_like(t)
            tau, dt = a + u * (b - a), b - a
            dp = (1 - u) * _periodic(a, 1) + u * _periodic(b, 1)
        sine = np.sqrt((1 - ratio) + ratio * tau**2)
        cosine = np.sqrt(ratio * (1 - tau**2))
        derivative = ratio * tau / (sine * cosine)
        at, ap = derivative * dt, derivative * dp
    elif region == "cap":
        q, dq = t, np.ones_like(t)
        rim = chart["rim"]
        scale = np.sqrt(rho / rim)
        cosine = scale * np.cos(np.pi * u / 2)
        sine = np.sqrt(1 - cosine**2)
        at = scale * (np.pi / 2) * np.sin(np.pi * u / 2) / sine
        ap = cosine / (2 * sine) * _periodic(rim, 1) / rim
        tau = np.sqrt(1 - (r0 / rim) * np.cos(np.pi * u / 2) ** 2)
    else:
        raise ValueError("Choose a closed, tied, band or cap patch.")

    angle = np.arctan2(sine, cosine)
    e, er, ea, ep = _direction(chart, side, np.full_like(angle, rho), angle)
    X = np.stack((e + rho * er, rho * ea, rho * ep), axis=-2)
    jac = -side * np.linalg.det(X)
    if not np.all((jac > 0) & (at > 0)):
        raise ValueError("The crossing patch must have positive width and preserve orientation.")
    area = jac * at * w[:, None] * (2 * np.pi / len(phi))
    gr, ga, gp = np.moveaxis(np.linalg.inv(X), -1, 0)
    # At fixed L, d|lambda|/d rho = -cot(|lambda|)/(2 rho).
    ar = -cosine / (2 * rho * sine)
    gq = (ga - ar[..., None] * gr - ap[..., None] * gp) * (dq[:, None] / at)[..., None]
    unit = e.reshape(-1, 3)
    grid = _grid(unit)
    lon = np.radians(grid.phi)
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    axes = np.stack((unit, np.cross(east, unit), east))

    def components(v):
        return np.einsum("ipc,pc->ip", axes, v.reshape(-1, 3))

    return dict(
        grid=grid,
        axes=axes,
        area=area.ravel(),
        t=t,
        q=q,
        dq=dq,
        side=side,
        region=region,
        angle=angle,
        gp=components(gp),
        gq=components(gq),
        glat=components(ga),
        physical_tau=None if tau is None else tau.ravel(),
    )
