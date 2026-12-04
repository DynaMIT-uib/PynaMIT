"""Adjacent ionospheric patches with shared edges and oriented areas.

Coordinates are field-line apex radius u and apex longitude v, not
geographic latitude/longitude. Each rectangle is positively oriented
in (u,v); its area vector need not point radially outward on both legs.
Lengths and areas use the benchmark's Earth-radius units.

Sharing an edge means evaluating its physical field only once. The
signed incidence array cancels internal edges exactly when cells are
joined. No field interpolation or smoothing is involved.
"""

import numpy as np
from experiments.igrf.surface_scalar import splines
from scipy.special import roots_legendre
from steady_check import INNER, OUTER, tube_jacobian


def potential_knots(h):
    """Split field-line paths at both boundaries' scalar knots.

    The patch rules use normalized dipole mu, not spline coordinates.
    On an upper cap q=2*angle/pi, whereas mu=sin(angle). Include these
    mapped knots for both electric perimeters and magnetic flux areas.
    This refines quadrature only, not the field or observation path.
    """
    intervals = int(h["trial_lower_interface_intervals"])
    native = np.arange(1, intervals) / intervals
    closed = np.union1d(native, h.get("trial_lower_closed_knots", ()))
    cap = np.union1d(native, h.get("trial_lower_cap_knots", ()))
    if "trial_upper_spline_intervals" in h:
        upper = splines(
            int(h["trial_upper_spline_intervals"]), int(h["trial_upper_spline_degree"])
        )
        q = np.unique(upper.t)[1:-1]
        cap = np.union1d(cap, np.sin(q * np.pi / 2))
    return closed, cap


def surface_coordinates(geometry, leg, u, v):
    """Lower-sphere points and derivatives with respect to (u,v)."""
    u, v = np.broadcast_arrays(u, v)
    u, v = u.ravel(), v.ravel()
    region = (u > OUTER).astype(int)
    angle = np.empty_like(u)
    points = np.empty((len(u), 3))
    jacobian = np.empty((len(u), 2, 3))
    du = np.empty_like(points)
    for r, name in enumerate(("closed", "cap")):
        selected = region == r
        if not np.any(selected):
            continue
        ui, vi = u[selected], v[selected]
        a = (
            np.arcsin(np.sqrt((ui - INNER) / (OUTER - INNER)))
            if r == 0
            else np.arcsin(np.sqrt(1 - OUTER / ui))
        )
        labels = np.column_stack((a, vi, np.ones_like(a)))
        x, J = tube_jacobian(geometry[name], labels)
        da_du = (1 / (OUTER - INNER) if r == 0 else OUTER / ui**2) / (2 * np.sin(a) * np.cos(a))
        angle[selected], points[selected] = a, x[:, leg]
        jacobian[selected] = J[:, :2, leg]
        du[selected] = J[:, 0, leg] * da_du[:, None]
    return (
        dict(
            points=points,
            labels=np.column_stack((angle, v, np.ones_like(angle))),
            region=region,
            leg=np.full(len(u), leg),
            surface_jacobian=jacobian,
        ),
        du,
        jacobian[:, 1],
    )


def patch_grid(geometry, leg, apex_edges, longitude_bounds, knots, *, order):
    """All contiguous rectangles in one strip, using shared edge nodes.

    Return the point table, weighted positive edge tangents, signed
    point/patch incidence and (first,last) apex-edge indices. Cell and
    combined-loop integrals use exactly the same internal edge values.
    Split crossing edges at the interface and all potential knots.
    """
    edges = np.asarray(apex_edges, dtype=float)
    v0, v1 = longitude_bounds
    if (
        len(edges) < 2
        or np.any(np.diff(edges) <= 0)
        or edges[0] <= INNER
        or np.any(edges == OUTER)
        or not v0 < v1
        or order < 2
    ):
        raise ValueError("Use ordered interior apex edges off the interface and a positive width.")
    patches = np.array([(i, j) for i in range(len(edges) - 1) for j in range(i + 1, len(edges))])
    closed, cap = knots
    breaks = np.unique(
        np.r_[OUTER, INNER * OUTER / (OUTER - (OUTER - INNER) * closed**2), OUTER / (1 - cap**2)]
    )
    z, w = roots_legendre(order)
    tables, tangents, incidence = [], [], []

    def append(u, v, weights, signs, *, along_u):
        table, du, dv = surface_coordinates(geometry, leg, u, v)
        tables.append(table)
        tangents.append((du if along_u else dv) * weights[:, None])
        incidence.append(np.broadcast_to(signs, (len(u), len(patches))))

    for k, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        split = np.r_[left, breaks[(breaks > left) & (breaks < right)], right]
        members = (patches[:, 0] <= k) & (patches[:, 1] > k)
        for a, b in zip(split[:-1], split[1:], strict=True):
            u = (a + b) / 2 + (b - a) / 2 * z
            for v, sign in ((v0, 1), (v1, -1)):
                append(u, np.full_like(u, v), (b - a) / 2 * w, sign * members, along_u=True)
    v = (v0 + v1) / 2 + (v1 - v0) / 2 * z
    for k, u in enumerate(edges):
        signs = (patches[:, 1] == k).astype(int) - (patches[:, 0] == k)
        append(np.full_like(v, u), v, (v1 - v0) / 2 * w, signs, along_u=False)
    return (
        {key: np.concatenate([t[key] for t in tables]) for key in tables[0]},
        np.concatenate(tangents),
        np.concatenate(incidence),
        patches,
    )


def patch_area(geometry, leg, apex_bounds, longitude_bounds, knots, *, order):
    """Independent interior quadrature for the magnetic-flux-rate term.

    Return the field table and weighted oriented area vectors. With
    audit units, integral(E.dl) + integral(db/dt.dS) is directly zero;
    both terms convert to volts by the same factor B* L**2 / second.
    This evaluates no electric field and uses no evolution matrix.
    """
    u0, u1 = apex_bounds
    v0, v1 = longitude_bounds
    closed, cap = knots
    interior = np.r_[
        OUTER, INNER * OUTER / (OUTER - (OUTER - INNER) * closed**2), OUTER / (1 - cap**2)
    ]
    edges = np.unique(np.r_[u0, interior[(interior > u0) & (interior < u1)], u1])
    z, w = roots_legendre(order)
    v = (v0 + v1) / 2 + (v1 - v0) / 2 * z
    tables, areas = [], []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        u = (left + right) / 2 + (right - left) / 2 * z
        table, du, dv = surface_coordinates(geometry, leg, u[:, None], v[None, :])
        weights = ((right - left) * (v1 - v0) / 4 * w[:, None] * w[None, :]).ravel()
        tables.append(table)
        areas.append(np.cross(du, dv) * weights[:, None])
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}, np.concatenate(areas)
