"""Current primitives and geometry on a stationary, shaped two-cap gap.

On the reference field use labels L (apex radius), phi (apex
longitude) and lambda = +/- acos(sqrt(r/L)). Before the scalar
magnetic solve the circulation one-form is h dphi - d(u P), in A.
Its exterior derivative is current. All policy about topology and
the external load belongs to the boundary. CPU quadrature.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M
from numpy.polynomial import legendre as leg

from pynamit.geomagnetism.open_flux import _apex, _descend, tube_crossing_radius
from pynamit.simulation.electrodynamics.gap_currents import (
    ClosedFluxProfile,
    _fac_profile,
    _longitude_factor,
    sheet_current_matrix,
)
from pynamit.simulation.electrodynamics.gap_elements import ElementCurrent, PiecewisePrimitive
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss


def _periodic(values, order):
    """Differentiate or take a zero-mean primitive along longitude."""
    n = len(values)
    freq = np.fft.rfftfreq(n, 1 / n)
    coeff = np.fft.rfft(values, axis=0)
    coeff[0] = 0
    if n % 2 == 0:
        coeff[-1] = 0
    coeff[1:] *= ((1j * freq[1:]) ** order).reshape((-1,) + (1,) * (values.ndim - 1))
    return np.fft.irfft(coeff, n=n, axis=0)


def _analysis(count):
    z, w = leg.leggauss(count)
    return z, (leg.legvander(z, count - 1) * w[:, None]).T * (np.arange(count)[:, None] + 0.5)


def traced_tube_chart(field, inner_radius, longitude, *, radial=12, latitude=28):
    """Tabulate directions on each leg in RI/r and |lambda|.

    Only directions are interpolated. The flux comes independently
    from the apex surface. The same table serves all shapes and
    quadratures with this background and longitude grid.
    """
    phi = np.asarray(longitude, dtype=float)
    if (
        phi.ndim != 1
        or len(phi) < 3
        or not np.allclose(phi, 360 * np.arange(len(phi)) / len(phi), atol=1e-10, rtol=0)
    ):
        raise ValueError("Use uniform apex longitudes from zero, omitting 360 degrees.")
    if field.kind == "dipole":
        return dict(field=field, ri=inner_radius, phi=phi, offset=0.0)
    if not getattr(field, "traced", False) or radial < 3 or latitude < 5:
        raise ValueError("Supply a traced field and resolve radius and apex angle.")
    x, A = _analysis(radial)
    y, B = _analysis(latitude)
    radius, angle, lon = np.broadcast_arrays(
        2 * inner_radius / (1 + x[:, None, None]), np.pi / 4 * (1 + y[None, :, None]), phi
    )
    L = radius / np.cos(angle) ** 2
    apex, _ = _apex(field, L.ravel(), lon.ravel())
    tables = {}
    for side in (-1, 1):
        pos = _descend(field, apex, radius.ravel(), np.full(radius.size, side))
        e = pos.reshape((*radius.shape, 3)) / radius[..., None]
        table = np.einsum("ij,kl,jlpc->pikc", A, B, e, optimize=True)
        tables[side] = (table, _periodic(table, 1))
    return dict(
        field=field,
        ri=inner_radius,
        phi=phi,
        tables=tables,
        offset=field.apex.RE * 1e3 - EARTH_RADIUS_M,
    )


def _direction(chart, side, r, angle):
    """Evaluate rhat and derivatives in r/RI, |lambda| and phi."""
    if "tables" not in chart:
        phi = np.radians(chart["phi"])
        c, s = np.cos(phi), np.sin(phi)
        ca, sa = np.cos(angle), side * np.sin(angle)
        e = np.stack((ca * c, ca * s, sa), axis=-1)
        lat = side * np.stack((-sa * c, -sa * s, ca), axis=-1)
        east = np.stack((-ca * s, ca * c, np.zeros_like(sa)), axis=-1)
        return e, np.zeros_like(e), lat, east
    tab, dphi = chart["tables"][side]
    nr, nt = tab.shape[1:3]
    R = leg.legvander(2 / r - 1, nr - 1).transpose(1, 0, 2)
    T = leg.legvander(4 / np.pi * angle - 1, nt - 1).transpose(1, 0, 2)
    dR = (R[:, :, :-1] @ leg.legder(np.eye(nr))) * (-2 / r.T**2)[:, :, None]
    dT = T[:, :, :-1] @ (leg.legder(np.eye(nt)) * 4 / np.pi)

    def evaluate(a, b, c):
        v = (a @ c.reshape(len(c), nr, nt * 3)).reshape(len(c), -1, nt, 3)
        return np.einsum("ijk,ijkc->jic", b, v)

    raw = evaluate(R, T, tab)
    scale = np.linalg.norm(raw, axis=-1, keepdims=True)
    e = raw / scale

    def tangent(d):
        return (d - e * (d * e).sum(axis=-1, keepdims=True)) / scale

    return (
        e,
        tangent(evaluate(dR, T, tab)),
        tangent(evaluate(R, dT, tab)),
        tangent(evaluate(R, T, dphi)),
    )


def _tube_profiles(items, phi, kind, t, *, physical=None):
    """Return the active alpha profiles at each row and longitude."""
    active = np.array([i for i, k in enumerate(items) if k[0] == kind])
    density = np.empty((len(t), len(phi), len(active)))
    for j, i in enumerate(active):
        _, p, m, parity = items[i]
        if kind == "closed":
            if not isinstance(p, ClosedFluxProfile):
                raise ValueError("Use normalized closed flux modes for a shaped gap.")
            value = leg.legval(2 * t[:, 0] - 1, np.eye(p.index + 1)[-1])
        else:
            label = t if physical is None or isinstance(p, ElementCurrent) else physical
            value = _fac_profile(kind, p, m, np.sin(np.pi / 2 * label))
        density[:, :, j] = value.reshape(len(t), -1) * _longitude_factor(m, parity, phi)
    return active, density


def footprint_density(items, longitude, patch, amplitudes):
    """Evaluate regular radial FAC at the lower quadrature nodes.

    The closed coordinate on the inner shell is chi = t². On each
    cap the primitive uses t directly. Keep line measures separate.
    """
    t = patch["t"][:, None]
    kind = "north" if patch["side"] == 1 else "south"
    if patch["closed"]:
        kind, t = "closed", t**2
    active, density = _tube_profiles(items, longitude, kind, t, physical=patch.get("physical_t"))
    return patch["field"][0, :, None] * (density.reshape(-1, len(active)) @ amplitudes[active])


def _primitive(chart, items, rim, kind, rows, elements=None):
    """Integrate alpha J_a dL from rim to tube, one phase at a time."""
    ri, phi, delta = chart["ri"], chart["phi"], chart["offset"]
    physical = None
    if elements is not None and kind != "closed":
        t = elements.rule(rows)[0][:, None]
    else:
        z, analysis = _analysis(rows)
        t = (z[:, None] + 1) / 2
    if kind == "closed":
        L = ri / (1 - (1 - ri / rim) * t)
        derivative = L**2 * (1 / ri - 1 / rim)
    else:
        physical = t
        stretch = 1.0
        if elements is not None and elements.contour:
            physical, weights, _ = elements.physical_rule(rows)
            stretch = weights / elements.rule(rows)[1][:, None]
        L = (rim + delta) / np.cos(physical * np.pi / 2) ** 2 - delta
        derivative = (L + delta) * np.pi * np.tan(physical * np.pi / 2) * stretch
    _, jac = _apex(chart["field"], L.ravel(), np.tile(phi, rows))
    weight = jac.reshape(L.shape) * derivative
    active, density = _tube_profiles(items, phi, kind, t, physical=physical)
    density *= weight[..., None]
    if elements is not None and kind != "closed":
        return active, PiecewisePrimitive(elements, t[:, 0], density)
    coeff = (analysis @ density.reshape(rows, -1)) / 2
    F = leg.legint(coeff, lbnd=1 if kind == "closed" else -1)
    return active, F.reshape(rows + 1, len(phi), -1)


def _evaluate(series, t, count):
    active, F = series
    if isinstance(F, PiecewisePrimitive):
        v = F.values(t)
        h = np.zeros((*v.shape[:2], count))
        h[:, :, active] = v
        return h
    h = np.zeros((len(t), F.shape[1], count))
    V = leg.legvander(2 * np.asarray(t) - 1, len(F) - 1)
    h[:, :, active] = (V @ F.reshape(len(F), -1)).reshape(len(t), F.shape[1], -1)
    return h


def tube_currents(chart, items, boundary, *, rows=40):
    """Recover magnetic circulation and the physical line measures.

    The mean of the two rim values fixes a common integration
    constant. A periodic exact differential on each cap removes
    the remaining pole circulation, leaving the curl unchanged.
    Edge pairs eliminated in the load have no physical line.
    """
    top = boundary["upper"]
    surface = top["surface"]
    phi = chart["phi"]
    if len(phi) != len(surface["longitude_deg"]) or not np.allclose(
        phi, surface["longitude_deg"], rtol=0, atol=1e-10
    ):
        raise ValueError("Use the boundary longitude grid in the tube chart.")
    count = len(items)
    rim = surface["rim_radius"]
    # Use identical FAC quadrature for transported current and load.
    elements = top.get("elements")
    cap_rows = len(surface["tau"]) if elements is not None else rows
    parts = {"closed": _primitive(chart, items, rim, "closed", rows)}
    for kind in ("north", "south"):
        parts[kind] = _primitive(chart, items, rim, kind, cap_rows, elements)
    lines, limits = {}, {}
    for side, name in [(1, "north"), (-1, "south")]:
        lines[side] = (
            sheet_current_matrix(items, phi, "sheet_" + name) * top["rim_profile"][:, None]
        )
        limits[side] = side * lines[side] - _evaluate(parts[name], [1.0], count)[0]
    common = (limits[1] + limits[-1]) / 2
    pole = {side: common - v for side, v in limits.items()}
    return dict(
        count=count,
        parts=parts,
        elements=top.get("elements"),
        common=common,
        lines=lines,
        pole=pole,
        primitive={s: _periodic(v, -1) for s, v in pole.items()},
        rim=rim / chart["ri"],
        r0=top["radius"] / chart["ri"],
        power=surface["shape_power"],
        delta=chart["offset"] / chart["ri"],
    )


def tube_strip_currents(tubes, half_widths):
    """Integrate signed A/rad in strips, counting each line once."""
    b = tubes["rim"]
    d = tubes["delta"]
    edge = np.arccos(np.sqrt((1 + d) / (b + d)))
    widths = np.radians(np.atleast_1d(half_widths))
    if widths.ndim != 1 or not np.all(np.isfinite(widths)):
        raise ValueError("Supply finite strip half widths in degrees.")
    widths = widths[:, None]
    if np.any(widths < 0) or np.any(widths > np.minimum(edge, np.pi / 2 - edge)):
        raise ValueError("Keep both ends of each strip inside its branch.")
    L = (1 + d) / np.cos(edge - widths) ** 2 - d
    closed = (1 - 1 / L) / (1 - 1 / b)
    cap = 2 / np.pi * np.arccos(np.clip(np.cos(edge + widths) / np.cos(edge), 0, 1))
    mesh = tubes.get("elements")
    if mesh is not None and mesh.contour:
        v = mesh.reference_u(np.sin(cap * np.pi / 2) ** 2)
        cap = 2 / np.pi * np.arcsin(np.sqrt(v))

    def value(kind, t):
        active, F = tubes["parts"][kind]
        out = np.zeros((*t.shape, tubes["count"]))
        if isinstance(F, PiecewisePrimitive):
            out[:, :, active] = F.values(t)
        else:
            out[:, :, active] = np.einsum("ijk,kjl->ijl", leg.legvander(2 * t - 1, len(F) - 1), F)
        out[widths[:, 0] == 0] = 0
        return out

    belt = value("closed", closed)
    return dict(
        line=np.stack([tubes["lines"][s] for s in (1, -1)]),
        closed=np.stack((belt, -belt)),
        open=np.stack((-value("north", cap), value("south", cap))),
    )


def shell_patch(chart, tubes, rho, side, closed, rows, *, quadrature=None):
    """Integrate a patch in dimensionless coordinates x/RI.

    rho is polar radius in units of RI. The apex radius touching
    this layer is affine in inverse radius in the flux coordinate.
    Derive the metric at fixed physical r and dipole angle lambda,
    then change integration variables to rho and the current label.
    A custom (t, weight) rule may split the unit interval at fixed
    current knots. Cap elements already supply their own rule.
    """
    mesh = None if closed else tubes.get("elements")
    if quadrature is None:
        t, w = _unit_gauss(rows) if mesh is None else mesh.rule(rows)
    else:
        if mesh is not None:
            raise ValueError("Use the quadrature of the cap elements.")
        t, w = (np.asarray(v, dtype=float) for v in quadrature)
        if (
            t.shape != (rows,)
            or w.shape != t.shape
            or not np.all((0 < t) & (t < 1))
            or not np.all(w > 0)
            or not np.isclose(w.sum(), 1.0, rtol=1e-12, atol=1e-14)
        ):
            raise ValueError("Supply interior shell nodes and positive weights summing to one.")
    physical_t = None
    weight_t = w[:, None]
    b, r0, d, k = tubes["rim"], tubes["r0"], tubes["delta"], tubes["power"]
    phi = chart["phi"]
    z = (1 - 1 / rho) / (1 - 1 / r0)
    L0 = 1 / (1 - z * (1 - 1 / b))
    L0r = L0**2 * (1 - 1 / b) / (rho**2 * (1 - 1 / r0))
    L0p = z * (L0 / b) ** 2 * _periodic(b, 1)
    if closed:
        chi = z + (1 - z) * t**2
        L = 1 / (1 - chi[:, None] * (1 - 1 / b))
        Lt = 2 * (1 - z) * t[:, None] * L**2 * (1 - 1 / b)
        h = _evaluate(tubes["parts"]["closed"], chi, tubes["count"]) + tubes["common"]
    else:
        physical_t = t[:, None]
        if mesh is not None and mesh.contour:
            physical_t, weight_t, _ = mesh.physical_rule(rows)
        u = np.sin(physical_t * np.pi / 2) ** 2
        L = (b + d) / np.cos(physical_t * np.pi / 2) ** 2 - d
        Lt = np.pi * np.tan(physical_t * np.pi / 2) * (L + d)
        h = _evaluate(tubes["parts"]["north" if side == 1 else "south"], t, tubes["count"])
        h += tubes["common"] - side * tubes["lines"][side]
        h -= u[..., None] * tubes["pole"][side]
    r = tube_crossing_radius(rho, L0, L, k)
    angle = np.arccos(np.sqrt(r / L))
    e, er, ea, ep = _direction(chart, side, r, angle)
    X = np.stack((e + r[..., None] * er, r[..., None] * ea, r[..., None] * ep), axis=-2)
    dual = np.swapaxes(np.linalg.inv(X), -1, -2)
    gr, ga, gp = np.moveaxis(dual, -2, 0)
    ca = (r / L) ** k
    dr = 1 + (L0r - 1) * ca
    da = -2 * k * (r - rho) * np.tan(angle)
    dp = L0p * ca
    grad = (gr - da[..., None] * ga - dp[..., None] * gp) / dr[..., None]
    # Change from lambda to the integration variable on this shell.
    at = Lt * (r / L) / (2 * np.tan(angle) * (r - k * (r - rho)))
    jac = -side * np.linalg.det(X)
    if not np.all((jac > 0) & (dr > 0) & (at > 0)):
        raise ValueError("The resolved tube chart must preserve orientation.")
    weight = weight_t * (2 * np.pi / len(phi)) * at * jac * dr
    if closed:
        gu = None
    else:
        gL = (L / r)[..., None] * gr + (2 * L * np.tan(angle))[..., None] * ga
        gu = ((1 - u)[..., None] * gL - _periodic(b, 1)[None, :, None] * gp) / (L + d)[..., None]
    unit = e.reshape(-1, 3)
    a = np.arctan2(unit[:, 1], unit[:, 0])
    grid = SphericalGrid(theta=np.degrees(np.arccos(unit[:, 2])), phi=np.degrees(a) % 360)
    east = np.column_stack((-np.sin(a), np.cos(a), np.zeros_like(a)))
    axes = np.stack((unit, np.cross(east, unit), east))

    def components(v):
        return np.einsum("ipc,pc->ip", axes, v.reshape(-1, 3))

    return dict(
        grid=grid,
        axes=axes,
        weight=weight.ravel(),
        r=r.ravel(),
        grad=components(grad),
        gp=components(gp),
        h=h,
        gu=None if closed else components(gu),
        t=t,
        physical_t=physical_t,
        side=side,
        closed=closed,
        area=(weight / dr).ravel(),
        glat=components(ga),
        angle=angle,
    )


def circulation(patch, tubes, component):
    """Component of RI H_p, with axes (points, current items)."""
    h = patch["h"]
    out = patch["gp"][component, :, None] * h.reshape(-1, h.shape[-1])
    if not patch["closed"]:
        v = patch["gu"][component].reshape(h.shape[:2])
        out.reshape(h.shape)[:] -= v[:, :, None] * tubes["primitive"][patch["side"]]
    return out
