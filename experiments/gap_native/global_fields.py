"""Particular magnetic fields on whole lines and a free RI sheet.

SI units. Geometry vectors and lengths in the quadrature are in
units of RI. A current I in amperes produces the particular field
H_p=(D I) x t / (RI A) along a leg directed from RI to its top.
The orientation matters for both the curl and the sheet jump.
"""

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from numpy.polynomial import legendre
from scipy.constants import c

from experiments.gap_native.boris_igrf import RE, RI
from experiments.gap_native.lower_density import mass_density, open_density, tie_density
from pynamit import InputPreparation
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_crossing_chart import _join_apices
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_ionosphere import gap_sheet_tensors
from pynamit.simulation.electrodynamics.gap_tubes import _direction, traced_tube_chart
from pynamit.simulation.electrodynamics.gap_volume import _basis_values


def background(kind="igrf", columns=24, *, epoch=2020.0, radial=14, latitude=32):
    """Use a common apex on both branches, including the RI fold."""
    if kind == "igrf":
        a = InputPreparation(
            Nmax=3,
            Mmax=3,
            Ncs=4,
            RI=RI,
            RM=2.98 * RE,
            main_field_kind="igrf",
            main_field_epoch=epoch,
        )
        field = IGRFTraceField(a.main_field, RI)
    elif kind == "dipole":
        field = MainField(B0=3e-5)
    else:
        raise ValueError("Choose igrf or dipole.")
    chart = traced_tube_chart(
        field, RI, np.arange(columns) * 360 / columns, radial=radial, latitude=latitude
    )
    if kind == "igrf":
        chart["tables"] = _join_apices(chart, RI)
    return dict(chart, r0=1.0)


def harmonics(degree, radial, rm, *, max_order=None):
    """Regular and decaying vacuum energies for a scalar potential.

    Inside the shell the radial functions are Legendre polynomials
    in scaled inverse radius. Include radial derivatives at degree
    zero with the potential gauge fixed to zero at RM.
    """
    if not (1 <= degree and 1 <= radial and RI < rm <= 4 * RE):
        raise ValueError("Use positive orders and RI < RM <= 4 RE.")
    basis = SHBasis(degree, degree if max_order is None else max_order)
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    k = len(n)
    m = (radial + 1) * k + radial
    low = np.zeros((k, m))
    high = np.zeros_like(low)
    for j in range(radial + 1):
        low[:, j * k : (j + 1) * k] = np.eye(k)
        high[:, j * k : (j + 1) * k] = (-1) ** j * np.eye(k)
    inner = n * norm
    outer = (rm / RI) * (n + 1) * norm
    vacuum = (low.T * inner) @ low + (high.T * outer) @ high
    return dict(basis=basis, inner=inner, low=low, high=high, vacuum=vacuum, radial=radial, rm=rm)


def _axes(e):
    theta = np.degrees(np.arccos(e[..., 2]))
    phi = np.arctan2(e[..., 1], e[..., 0])
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    return theta, np.degrees(phi), np.stack((e, np.cross(east, e), east), axis=-2)


def gradients(space, r, theta, phi):
    """Return RI grad psi in radial, south and east components."""
    grid = SphericalGrid(theta=theta.ravel(), phi=phi.ravel())
    y, dy = _basis_values(space["basis"], grid)
    order = space["radial"]
    n = order + 1
    a = 2 / (1 - RI / space.get("arc_top", space["rm"]))
    u = 1 - a * (1 - 1 / r.ravel())
    p = legendre.legvander(u, order)
    dp = (p[:, :-1] @ legendre.legder(np.eye(n))) * (-a / r.ravel() ** 2)[:, None]
    g = np.zeros((len(u), 3, space["low"].shape[1]))
    full = g
    if "surface_count" in space:
        from experiments.gap_native.surface_modes import surface_gradients

        start = space["surface_start"]
        full[:, :, start:] = surface_gradients(space, r, y, dy, p, dp)
        y, dy = y[:, space["core"]], dy[:, :, space["core"]]
        g = full[:, :, :start]
    g[:, 0, -order:] = dp[:, 1:]
    g[:, 0, :-order] = (dp[:, :, None] * y[:, None, :]).reshape(len(u), -1)
    for j in range(2):
        g[:, j + 1, :-order] = ((p / r.reshape(-1, 1))[:, :, None] * dy[j, :, None, :]).reshape(
            len(u), -1
        )
    return full.reshape(*r.shape, 3, -1)


def geometry(
    chart,
    rm,
    rows,
    cells,
    opened,
    side,
    *,
    sample_apex=None,
    arc_top=None,
    flux_modes=None,
    separatrix=None,
    magnetic_labels=False,
):
    """Cover a full leg without a tied region or a finite inner gap.

    The closed label q is proportional to sin(|lambda_I|).
    On the cap, L=RM/cos²(pi q/2). The Legendre nodes are interior
    so zero-length, pole and tangent rays need no point values.
    """
    if not (side in (-1, 1) and cells >= 2 and rows >= 2 and chart["ri"] == RI):
        raise ValueError("Supply an RI chart, hemisphere and resolved leg quadrature.")
    if opened and separatrix is not None:
        from experiments.gap_native.angular_basis import cap_rule

        q, w = cap_rule(rows, rm, arc_top, separatrix)
    else:
        q, w = _unit_gauss(rows)
    if sample_apex is not None:
        # Extra rays interrogate the solution at a specified footprint.
        # They have no weight in the magnetic energy or sheet work.
        a = np.asarray(sample_apex)
        if a.ndim != 1 or not np.all(np.isfinite(a) & (a > RI) & (a != rm)):
            raise ValueError("Use finite sample apex radii above RI and off the rim.")
        if opened:
            probe = (2 / np.pi) * np.arccos(np.sqrt(rm / a[a > rm]))
        else:
            probe = np.sqrt((1 - RI / a[a < rm]) / (1 - RI / rm))
        q, idx = np.unique(np.r_[q, probe], return_index=True)
        w = np.r_[w, np.zeros(len(probe))][idx]
    cols = len(chart["phi"])
    q = np.repeat(q, cols)
    weight = np.repeat(w * 2 * np.pi / cols, cols)
    if opened:
        alpha = q * np.pi / 2
        apex = rm / np.cos(alpha) ** 2
        slope = apex * np.pi * np.tan(alpha)
    else:
        a2 = 1 - RI / rm
        apex = RI / (1 - a2 * q**2)
        slope = 2 * a2 * q * apex**2 / RI
    start = np.arccos(np.sqrt(RI / apex))
    stop = np.arccos(np.sqrt(np.minimum(rm / apex, 1)))
    if arc_top is not None and opened:
        from experiments.gap_native.matched_arc import end_angle

        stop = end_angle(apex, rm, arc_top)
    u = np.linspace(0, 1, cells + 1)
    grid = u**2
    if arc_top is not None:
        # Keep quadratic resolution at both ends of the same grid.
        grid = grid / (grid + (1 - u) ** 2)
    knots = start[:, None] + (stop - start)[:, None] * grid
    if arc_top is not None:
        knots[:, -1] = stop
    angle = np.column_stack((start, 0.5 * (knots[:, :-1] + knots[:, 1:]), stop))
    r = (apex[:, None] / RI) * np.cos(angle) ** 2
    e, er, ea, ep = [
        v.reshape(cells + 2, -1, 3).swapaxes(0, 1)
        for v in _direction(chart, side, r.T.reshape(-1, cols), angle.T.reshape(-1, cols))
    ]
    radial = e + r[..., None] * er
    tangent = r[..., None] * (2 * np.tan(angle)[..., None] * radial - ea)
    length = np.linalg.norm(tangent, axis=-1)
    t = tangent / length[..., None]
    x = np.stack(
        (radial * (slope[:, None] / RI * np.cos(angle) ** 2)[..., None], r[..., None] * ep),
        axis=-1,
    )
    D = x - t[..., None] * (t[..., None, :] @ x)
    area = np.linalg.norm(np.cross(D[..., 0], D[..., 1]), axis=-1)
    theta, phi, axes = _axes(e)
    # H_p=(DI)x t / A. At RI the horizontal jump n x H_p
    # supplies exactly the current carried by the line closure.
    H = axes @ np.cross(D, t[..., None], axis=-2) / area[..., None, None]
    jump = np.stack((-H[:, 0, 2], H[:, 0, 1]), axis=1)
    ar = area[:, 0] / np.sum(e[:, 0] * t[:, 0], axis=-1)
    components = np.stack(chart["field"].field_components(RI * r, theta, phi), axis=-1)
    B = np.linalg.norm(components, axis=-1)
    flux = B * area
    if not (np.all(ar > 0) and np.all(np.isfinite(H))):
        raise ArithmeticError("Invalid outward tube chart.")
    M = area[..., None, None] * np.linalg.inv(D.swapaxes(-2, -1) @ D)
    ix = slice(1, -1)
    leg = dict(
        weight=weight,
        q=q,
        apex=apex,
        side=side,
        opened=opened,
        knots=knots,
        length=RI * length[:, ix] * (knots[:, :-1] - knots[:, 1:]),
        M=M[:, ix],
        top=M[:, -1],
        top_area=RI**2 * area[:, -1],
        radius=RI * r[:, ix],
        B=B[:, ix],
        theta=theta[:, ix],
        phi=phi[:, ix],
        area=area[:, ix],
        H=H[:, ix],
        sheet=dict(theta=theta[:, 0], phi=phi[:, 0], area=ar, field=components[:, 0], jump=jump),
        drift=np.max(abs(flux / flux[:, [0]] - 1)),
    )

    if magnetic_labels or (opened and flux_modes is not None):
        from experiments.gap_native.angular_basis import label_gradients

        leg["sigma"] = side * np.sin(angle[:, ix])
        dual = label_gradients(e, er, ea, ep, axes, r, angle, side)
        leg["dual"] = dual[:, ix]
    if magnetic_labels:
        leg["label_phi"] = np.tile(chart["phi"], len(q) // cols)
        leg["sheet"].update(
            sigma=side * np.sin(start), label_phi=leg["label_phi"], dual=dual[:, 0, 1:]
        )
    return leg


def label_pullback(r, sigma, dual):
    """Convert apex angular gradients to physical components."""
    cos = np.sqrt(1 - sigma**2)
    return np.stack(
        (-r[..., None] / cos[..., None] * dual[..., 2], (r * cos)[..., None] * dual[..., 1]),
        axis=-1,
    )


def label_harmonics(space, r, sigma, phi, dual):
    """Evaluate gradients in the signed apex-angle chart."""
    theta = np.degrees(np.arccos(sigma))
    g = gradients(space, r, theta, np.broadcast_to(phi[:, None], r.shape))
    result = label_pullback(r, sigma, dual) @ g[..., 1:, :]
    result[..., 0, :] += g[..., 0, :]
    return result


def medium(
    leg,
    *,
    snapshot=None,
    case="day",
    scale_m=140e3,
    omit_below=None,
    light_background=False,
    plasmapause=None,
):
    """Specify the same plasma on either side of any numerical cut."""
    # Also sample just above the ionosphere for the endpoint
    # polarization current. The first midpoint can be kilometres away.
    foot = leg["sheet"]
    radius = np.column_stack((np.full(len(leg["q"]), RI), leg["radius"]))
    r = radius / RE
    L = leg["apex"][:, None] / RE

    def mass(label, radius):
        if snapshot is not None:
            return tie_density(
                snapshot,
                np.column_stack((foot["theta"], leg["theta"])),
                np.column_stack((foot["phi"], leg["phi"])),
                radius,
                L=label,
                short=True,
                scale_m=scale_m,
            )
        if label is None:
            return open_density(radius, case=case)
        return mass_density(label, radius, case=case, short=True)

    if plasmapause is None and not light_background:
        rho = mass(None if leg["opened"] else L, r)
    else:
        # The light control is calibrated only up to 3 RE.
        # Explicitly continue it as r^-3 in the wider shell.
        anchor = np.minimum(r, 3.0)
        rho = mass(None, anchor) * (anchor / r) ** 3
    if plasmapause is not None:
        # The two prescribed plasma populations are independent of
        # the exchange radius and of the extent of the retained arc.
        inner, outer = plasmapause
        u = np.clip((leg["apex"][:, None] - inner) / (outer - inner), 0, 1)
        empty = u**2 * (3 - 2 * u)
        rho = (1 - empty) * mass(np.minimum(L, outer / RE), r) + empty * rho
    if omit_below is not None:
        if not np.isfinite(omit_below) or omit_below < RI:
            raise ValueError("Supply a finite mass cutoff at or above RI in metres.")
        # Select whole midpoint cells for this independent mass control.
        rho = np.where(radius < omit_below, 0.0, rho)
    epsilon = 1 / (MU0 * c**2)
    C = (rho[:, 1:] / leg["B"] ** 2 + epsilon) * leg["length"]
    polar = rho[:, 0] / np.sum(foot["field"] ** 2, axis=1) + epsilon
    transit = np.sqrt(MU0 * C * leg["length"])
    return dict(
        C=C[..., None, None] * leg["M"],
        apex=leg["apex"],
        knots=leg["knots"],
        transit=transit,
        polar=polar,
    )


def sheet(basis, foot, *, pedersen=5.0, hall=8.0, speed=100.0, wind_order=1, stream=None):
    """R_I K, Ohm tensor and R_I u x B in south and east components."""
    if not (
        np.isfinite(speed)
        and np.all(np.isfinite(pedersen) & (np.asarray(pedersen) > 0))
        and np.all(np.isfinite(hall))
    ):
        raise ValueError("Supply positive Pedersen and finite Hall conductances and wind.")
    if stream is None:
        if "sigma" in foot:
            # The sheet jump must use the same scalar as its vacuum
            # continuation. Pull the gradient back before rotating it.
            y = foot["sigma"]
            grid = SphericalGrid(theta=np.degrees(np.arccos(y)), phi=foot["label_phi"])
            _, grad = _basis_values(basis, grid)
            J = label_pullback(np.ones_like(y), y, foot["dual"])
            grad = (J @ grad.swapaxes(0, 1)).swapaxes(0, 1)
        else:
            grid = SphericalGrid(theta=foot["theta"], phi=foot["phi"])
            _, grad = _basis_values(basis, grid)
        stream = np.stack((-grad[1], grad[0]), axis=1)
    eta = np.ones(len(foot["field"])) / (pedersen**2 + hall**2)
    resistance, _ = gap_sheet_tensors(foot["field"].T, eta * pedersen, eta * hall)
    east = (
        speed
        * np.sin(np.radians(foot["theta"])) ** 2
        * np.cos(wind_order * np.radians(foot["phi"]))
    )
    emf = np.column_stack((RI * east * foot["field"][:, 0], np.zeros(len(east))))
    # Complete the radial row of E = eta_P K_perp + eta_H K x b
    # - u x B. This remains regular where b_r vanishes.
    br, bt, bp = (foot["field"] / np.linalg.norm(foot["field"], axis=1, keepdims=True)).T
    radial = eta[:, None] * np.column_stack(
        (-pedersen * br * bt + hall * bp, -pedersen * br * bp - hall * bt)
    )
    return dict(
        stream=stream,
        R=resistance.transpose(2, 0, 1),
        emf=emf,
        radial=radial,
        wind_radial=east * foot["field"][:, 1],
        **foot,
    )


def interior_coefficients(space, z):
    """Regular scalar potential at RI in geographic harmonics (A)."""
    m = space["low"].shape[1]
    if "stream_projection" in space:
        return space["stream_projection"] @ z[m:] + space["projection"] @ (space["low"] @ z[:m])
    value = z[m:] + space["low"] @ z[:m]
    return space["projection"] @ value if "projection" in space else value


def interior_field(space, z, grid, radius=RE):
    """Evaluate regular B (T) below RI in radial, south, east order.

    The free sheet and the common potential both contribute.
    The field excludes telluric induction and any background.
    """
    coefficient = interior_coefficients(space, z)
    basis = space.get("interior_basis", space["basis"])
    return regular_field(basis, coefficient, grid, radius)


def regular_field(basis, coefficient, grid, radius=RE):
    """Synthesize interior B (T) from RI scalar coefficients (A)."""
    if not (0 < radius <= RI):
        raise ValueError("Supply a positive geocentric radius up to RI.")
    n = np.asarray(basis.n)
    weights = -MU0 / RI * (radius / RI) ** (n - 1) * coefficient
    y, grad = _basis_values(basis, grid)
    return np.vstack((y @ (n * weights), grad @ weights))
