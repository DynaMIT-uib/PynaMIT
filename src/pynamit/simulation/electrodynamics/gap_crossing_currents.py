"""Current per tube label on a traced spherical coupling cut.

Use dq dphi as current coordinates on each patch, with phi in
radians of apex longitude. A regular current coefficient multiplies
the current along B (south to north). Line coefficients are outward
on their own branch, with a passing sheet outward in the north.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as leg

from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_patch
from pynamit.simulation.electrodynamics.gap_currents import FluxCapProfile, sheet_current_matrix
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _analysis, _periodic


@lru_cache(maxsize=256)
def _cap_integral(index, order):
    """Primitive in cap angle q, where normalized flux is cos²(πq/2)."""
    x, transform = _analysis(max(32, 3 * (index + order + 2)))
    angle = np.pi / 2 * (x + 1)
    density = FluxCapProfile(index, order).at_flux(np.cos(angle / 2) ** 2)
    return leg.legint(transform @ (np.pi / 4 * np.sin(angle) * density), lbnd=-1)


def crossing_density(items, phi, side, region, q, *, integral=False):
    """Return A per dq dphi or its integral from 0 to q.

    The axes are row, longitude and item. Input longitudes are
    degrees. Signed current through a sphere is -side times this
    density with the true area Jacobian divided out. The same
    element of current crosses every shell along a given leg.
    """
    name = "north" if side == 1 else "south"
    kind = {"band": "band_" + name, "cap": name}.get(region, region)
    azimuth = np.radians(phi)
    q = np.asarray(q)
    out = np.zeros((len(q), len(phi), len(items)))
    for i, (label, profile, m, phase) in enumerate(items):
        if label != kind:
            continue
        j = profile.index
        if region == "cap":
            if integral:
                value = leg.legval(2 * q - 1, _cap_integral(j, m))
            else:
                value = profile.cap.at_flux(np.cos(np.pi / 2 * q) ** 2)
                value *= (np.pi / 2) * np.sin(np.pi * q)
        else:
            mode = np.eye(j + 1)[j]
            if integral:
                mode = leg.legint(mode, lbnd=-1) / 2
            value = leg.legval(2 * q - 1, mode)
            if region == "band":
                value *= np.sqrt(2 * j + 1)
        angular = np.cos if phase == "cos" else np.sin
        out[:, :, i] = value[:, None] * angular(m * azimuth)
    return out


def crossing_tubes(chart, items):
    """Integrate the circulation from the fold to both poles.

    In each region H_p . dx = h dphi before removing the polar
    singularity. A line of outward current I gives the jump
    -side I in h. Subtract an exact differential on the caps,
    using periodicity of the pole primitive on neutral circuits.
    """
    phi = chart["phi"]
    regions = ["closed"]
    if chart["tau_tie"]:
        regions.append("tied")
    if chart["tau_tie"] < chart["tau_o"]:
        regions.append("band")
    regions.append("cap")
    start, end, lines = {}, {}, {}
    for side, name in ((1, "sheet_north"), (-1, "sheet_south")):
        h = np.zeros((len(phi), len(items)))
        for region in regions:
            if region in ("band", "cap"):
                tau = chart["tau_tie" if region == "band" else "tau_o"]
                line = sheet_current_matrix(items, phi, name, tau=tau)
                lines[side, region] = line
                h = h - side * line
            start[side, region] = h
            h = h + crossing_density(items, phi, side, region, [1.0], integral=True)[0]
        end[side] = h
    common = -(end[1] + end[-1]) / 2
    pole = {side: value + common for side, value in end.items()}
    return dict(
        items=items,
        count=len(items),
        regions=regions,
        rim=chart["rim"],
        tau_o=chart["tau_o"],
        tau_tie=chart["tau_tie"],
        edges=tuple(sorted({0.0, chart["tau_tie"], chart["tau_o"], 1.0})),
        r0=chart["r0"],
        start={key: value + common for key, value in start.items()},
        lines=lines,
        pole=pole,
        primitive={s: _periodic(p, -1) for s, p in pole.items()},
    )


def crossing_shell(chart, tubes, rho, side, region, rows):
    """Give shell geometry and particular field on one current patch."""
    t, w = _unit_gauss(rows)
    p = crossing_patch(chart, rho, side, region, t, w)
    h = crossing_density(tubes["items"], chart["phi"], side, region, p["q"], integral=True)
    h += tubes["start"][side, region]
    if region == "cap":
        # Subtract d(sin²(pi q/2) P) where P' is pole circulation.
        h -= np.sin(np.pi / 2 * t)[:, None, None] ** 2 * tubes["pole"][side]
        p["gu"] = p["gq"] * np.repeat(np.pi / 2 * np.sin(np.pi * t), len(chart["rim"]))
    p.update(h=h, closed=region != "cap")
    return p


def crossing_label(chart, region, q):
    """Return the reference crossing cosine tau and d(tau²)/dq.

    The stream and voltage profiles use the same fixed reference
    intervals. The physical gradient of q comes from the local
    chart, including motion of both limits with apex longitude.
    """
    a, b = chart["tau_tie"], chart["tau_o"]
    if region == "tied":
        return a * np.sqrt(q), a**2
    if region == "band":
        tau = a + (b - a) * q
        return tau, 2 * tau * (b - a)
    # The normalized open flux on the reference cap is cos²(pi q/2).
    tau = np.sqrt(1 - (1 - b**2) * np.cos(np.pi / 2 * q) ** 2)
    return tau, (1 - b**2) * np.pi / 2 * np.sin(np.pi * q)


def crossing_stream_coordinate(patch, chart):
    """Get footprint x and its gradient for a continuous stream.

    Fixed label intervals permit independent slopes at real current
    sheets. gq includes the longitude motion of both physical limits.
    """
    side = patch["side"]
    q, region = patch["q"], patch["region"]
    r0 = chart["r0"]
    edge = np.sqrt(1 - 1 / r0)
    if region == "closed":
        x = side * edge * patch["t"]
        return x, side * patch["glat"] * np.cos(patch["angle"]).ravel(), None
    tau, derivative = crossing_label(chart, region, q)
    x = side * np.sqrt(edge**2 + tau**2 / r0)
    gx = patch["gq"] * np.repeat(derivative / (2 * r0 * x), len(chart["rim"]))
    return x, gx, tau


def crossing_strips(chart, tubes, widths):
    """Outward A/rad within each half-width in apex latitude.

    Use the geometric label acos(sqrt(RI/L)) on either leg.
    Include all interior line measures crossed by the closed strip.
    """
    widths = np.radians(np.atleast_1d(widths))
    edge = np.arccos(np.sqrt(1 / chart["rim"]))
    if widths.ndim != 1 or not np.all(np.isfinite(widths) & (widths >= 0)):
        raise ValueError("Supply finite nonnegative strip widths in degrees.")
    if np.max(widths) > np.min(np.minimum(edge, np.pi / 2 - edge)):
        raise ValueError("Keep both ends of each strip inside its branch.")
    lower = np.cos(edge - widths[:, None]) ** 2
    higher = np.cos(edge + widths[:, None]) ** 2
    qcap = 2 / np.pi * np.arccos(np.sqrt(np.clip(chart["rim"] * higher, 0, 1)))
    qclosed = (1 - lower) / (1 - 1 / chart["r0"])
    coord = {"cap": qcap, "closed": qclosed}
    tau = np.sqrt(np.maximum(0, 1 - chart["r0"] * lower))
    if "tied" in tubes["regions"]:
        coord["tied"] = (tau / chart["physical_tie"]) ** 2
    if "band" in tubes["regions"]:
        coord["band"] = (tau - chart["physical_tie"]) / (
            chart["physical_o"] - chart["physical_tie"]
        )

    def current(side, region, q):
        # The two strip limits can vary with longitude.
        return np.stack(
            [
                crossing_density(
                    tubes["items"], [lon], side, region, np.clip(q[:, i], 0, 1), integral=True
                )[:, 0]
                for i, lon in enumerate(chart["phi"])
            ],
            axis=1,
        )

    closed, opened = [], []
    for s in (1, -1):
        outer = -s * current(s, "cap", qcap)
        inner = np.zeros_like(outer)
        for region in tubes["regions"][:-1]:
            q = coord[region]
            inner -= s * (current(s, region, np.ones_like(q)) - current(s, region, q))
            if region == "band":
                inner += (q <= 0)[..., None] * tubes["lines"][s, region]
        outer[widths == 0] = inner[widths == 0] = 0
        closed.append(inner)
        opened.append(outer)
    return dict(
        line=np.stack([tubes["lines"][s, "cap"] for s in (1, -1)]),
        closed=np.stack(closed),
        open=np.stack(opened),
    )
