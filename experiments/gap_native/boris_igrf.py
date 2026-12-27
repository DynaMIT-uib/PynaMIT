"""Shear and adiabatic interchange above a traced IGRF coupling sphere.

CPU reference experiment in SI. Shared flux labels are normalized free
band coordinate q (poleward) and apex longitude phi (radians).
"""

import numpy as np
from scipy.constants import c, mu_0

from pynamit import InputPreparation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_band import band_voltage_functions
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction, _periodic, traced_tube_chart
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)

RI = 6.5e6
RE = 6371.2e3


def wind_gap(n=3, columns=32, order=1, degree=7, *, interval=10.0, speed=1e6, cap=2, closed=3):
    """Apply an m=1 eastward wind with zero incident waves and flux."""
    a = InputPreparation(
        Nmax=n,
        Mmax=n,
        Ncs=max(4, n + 1),
        RI=RI,
        RM=2.98 * RE,
        main_field_kind="igrf",
        main_field_epoch=2020.0,
    )
    g = a.model_grid
    one = np.ones(g.size)
    a.set_conductance(pedersen=5 * one, hall=8 * one, grid=g)
    a.set_neutral_wind(
        0 * one, 100 * np.sin(np.radians(g.theta)) ** 2 * np.cos(np.radians(g.phi)), grid=g
    )
    field = IGRFTraceField(a.main_field, RI)
    chart = traced_tube_chart(field, RI, np.arange(columns) * 360 / columns)
    return assemble_gap(
        a,
        [0, 1],
        chart=chart,
        alfven_speed=speed,
        coupling_radius=1.5 * RE,
        arc_speed=1e6,
        coupling_interval=interval,
        cap_degree=cap,
        closed_count=closed,
        max_order=order,
        load_order=order + 1,
        load_degree=degree,
        stream_degree=n + 1,
        radial_pieces=5,
        radial_nodes_per_piece=4,
        reconstruct=True,
    )


def _leg(chart, side, tau, derivatives, cells):
    """Differentiate x=L cos²(lambda) rhat at fixed angle fraction f."""
    columns = len(chart["phi"])
    ri = chart["ri"]
    L = ri * chart["r0"] / (1 - tau**2)
    dL = (2 * L * tau / (1 - tau**2))[:, None] * derivatives
    f = np.linspace(0.0, 1.0, cells + 1)
    angle = np.arcsin(tau)[:, None] * f
    radius = L[:, None] * np.cos(angle) ** 2
    # Chart evaluation uses longitude as the last sample axis.
    r = radius / ri
    args = [a.T.reshape(-1, columns) for a in (r, angle)]
    e, er, ea, ep = [
        v.reshape(cells + 1, -1, 3).swapaxes(0, 1) for v in _direction(chart, side, *args)
    ]
    radial = e + r[..., None] * er
    tangent = radius[..., None] * (ea - 2 * np.tan(angle)[..., None] * radial)
    speed = np.linalg.norm(tangent, axis=-1)
    length = speed * np.arcsin(tau)[:, None]
    # The tangent points from north to south along the exterior arc.
    t = -side * tangent / speed[..., None]
    x = radial[:, :, None, :] * (np.cos(angle) ** 2)[:, :, None, None] * dL[:, None, :, None]
    x[:, :, 1] += radius[..., None] * ep
    x += (
        tangent[:, :, None, :]
        * f[None, :, None, None]
        * (derivatives / np.sqrt(1 - tau**2)[:, None])[:, None, :, None]
    )
    shift = np.einsum("pjik,pjk->pji", x, t)
    x -= shift[..., None] * t[:, :, None, :]
    metric = x @ x.swapaxes(-1, -2)
    area = np.sqrt(np.linalg.det(metric))
    M = area[..., None, None] * np.linalg.inv(metric)
    theta = np.arccos(e[..., 2])
    phi = np.arctan2(e[..., 1], e[..., 0])
    br, bt, bp = chart["field"].field_components(radius, np.degrees(theta), np.degrees(phi))
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    b = br[..., None] * e + bt[..., None] * np.cross(east, e) + bp[..., None] * east
    B = np.linalg.norm(b, axis=-1)
    tilt = np.linalg.norm(np.cross(t, b), axis=-1) / B
    return dict(B=B, radius=radius, metric=M, flux=area * B, tilt=tilt, length=length, shift=shift)


def _label_gradient(values, nodes, weights, columns):
    """Differentiate in sqrt(q) and Fourier longitude (radians)."""
    z = 2 * nodes - 1
    poly = np.polynomial.legendre
    analysis = poly.legvander(z, len(z) - 1).T * ((2 * np.arange(len(z)) + 1)[:, None] * weights)
    # dz/dq = 1/sqrt(q)
    D = poly.legval(z, poly.legder(analysis)).T / nodes[:, None]
    v = values.reshape(len(nodes), columns, -1)
    dq = D @ v.reshape(len(nodes), -1)
    dp = _periodic(v.swapaxes(0, 1), 1).swapaxes(0, 1)
    return np.stack((dq.reshape(values.shape), dp.reshape(values.shape)), axis=-1)


def project(G, local, weight):
    """Project both components onto the dual current modes."""
    n = G.shape[-1]
    return G.reshape(-1, n).T @ ((local @ G) * weight[:, None, None]).reshape(-1, n)


def traced_rays(system, cells=24):
    """North to south quadrature, aligned with the traced gap work port.

    Each leg uses cells intervals. z is cumulative volume per unit flux,
    h the parallel shift per label at fixed z. The two untied patches
    have independent constant voltage gauges, removed by the gap basis.
    """
    attr, chart = system["attrs"], system["crossing_chart"]
    port, top = system["interface"], system["upper"]
    a0, b0 = chart["tau_tie"], chart["tau_o"]
    if not 0 < a0 < b0 or cells < 2:
        raise ValueError("Use a partially tied traced band and at least two cells per leg.")
    columns = len(chart["phi"])
    nodes, weights = _unit_gauss(attr["upper_cap_rows"])
    weight = np.repeat(2 * nodes * weights * 2 * np.pi / columns, columns)
    q = nodes[:, None] ** 2
    a, b = chart["physical_tie"], chart["physical_o"]
    tau = (a + q * (b - a)).ravel()
    du = np.stack(
        [
            np.broadcast_to(b - a, (len(nodes), columns)),
            (1 - q) * _periodic(a, 1) + q * _periodic(b, 1),
        ],
        axis=-1,
    ).reshape(-1, 2)
    i = np.flatnonzero(top["band"] & (top["branch"] > 0))
    if not np.allclose(top["physical_tau"][i], tau, atol=1e-12, rtol=0):
        raise ValueError("Ray quadrature and traced labels disagree.")
    ref = top["tau"][i]
    _, grad, labels = band_voltage_functions(
        ref,
        np.ones_like(ref),
        top["longitude"][i],
        b0,
        attr["load_order"],
        attr["load_degree"],
        tau_tie=a0,
    )
    size = len(labels)
    if labels != port["labels"][:size] or size != system["load"]["band_count"]:
        raise ValueError("Expected the traced two-patch Legendre port.")
    north = np.array([j for j, (_, _, name) in enumerate(labels) if name.startswith("north")])
    south = np.array(
        [
            labels.index((m, p, k.replace("north", "south")))
            for m, p, k in (labels[j] for j in north)
        ]
    )
    cosine = np.sqrt(1 - ref**2)[:, None]
    G = np.stack((-grad[0, north].T * (b0 - a0) / cosine, grad[1, north].T * cosine), axis=1)
    start, end = [_leg(chart, side, tau, du, cells) for side in (1, -1)]
    arc = {k: np.concatenate([v[:, ::-1], end[k][:, 1:]], axis=1) for k, v in start.items()}
    # Integrate on the two legs separately at their common apex.
    ds = np.concatenate(
        [
            ((v["length"][:, 1:] + v["length"][:, :-1]) / (2 * cells))[:, ::step]
            for v, step in ((start, -1), (end, 1))
        ],
        axis=1,
    )
    B = arc["B"]
    volume = ds * (1 / B[:, 1:] + 1 / B[:, :-1]) / 2
    V = volume.sum(axis=1)
    z = np.column_stack((np.zeros(len(V)), volume.cumsum(axis=1) / V[:, None]))
    z[:, -1] = 1
    h = arc["shift"] - (B * V[:, None])[..., None] * _label_gradient(z, nodes, weights, columns)
    dlogV = _label_gradient(np.log(V), nodes, weights, columns)
    K = port["K"][:size, :size]
    tests = []
    for endpoint, ix in ((0, north), (-1, south)):
        gram = project(G, arc["metric"][:, endpoint], weight) / (mu_0 * attr["alfven_speed_m_s"])
        tests.append(np.linalg.norm(gram - K[np.ix_(ix, ix)]) / np.linalg.norm(gram))
    drift = np.max(abs(arc["flux"] / arc["flux"][:, [cells]] - 1))
    return dict(
        G=G,
        weight=weight,
        flux=arc["flux"][:, cells],
        K=K,
        north=north,
        south=south,
        V=V,
        z=z,
        h=h,
        dlogV=dlogV,
        B=B,
        ds=ds,
        radius=arc["radius"],
        M=arc["metric"],
        tau=tau,
        diagnostics=dict(terminal_error=max(tests), flux_drift=drift, max_tilt=arc["tilt"].max()),
    )


def profile(ray, rho, light_speed=c):
    """One-way segment travel times (s) and characteristic matrices (S).

    Physical mass only in rho (kg/m³). The displacement current adds
    B²/(mu_0 c²) to transverse inertia, nowhere else. Use the true c
    unless deliberately reproducing a numerical speed limit.
    """
    B = ray["B"]
    rho = np.asarray(rho, float)
    if (
        rho.shape != B.shape
        or not np.all(np.isfinite(rho) & (rho > 0))
        or np.ndim(light_speed) != 0
        or not 0 < light_speed <= c
    ):
        raise ValueError("Supply positive nodal mass density and 0 < light_speed <= c in SI.")
    slow = np.hypot(np.sqrt(mu_0 * rho) / B, 1 / light_speed)
    travel = ray["ds"] * (slow[:, 1:] + slow[:, :-1]) / 2
    Y = ray["M"] * (slow / mu_0)[..., None, None]
    return travel, (Y[:, 1:] + Y[:, :-1]) / 2


def terminals(travel, Y, s):
    """Two-port currents into a stack of homogeneous tensor lines.

    On each layer the exact self and mutual admittances are Y coth
    and -Y csch. Eliminate interior voltages in ray order, matching
    both covariant components without rotating the wave frame.
    """
    if not np.isfinite(s) or np.real(s) <= 0:
        raise ValueError("Use a finite causal history with Re(s)>0.")
    decay = np.exp(-s * travel)[..., None, None]
    scale = Y / (-np.expm1(-2 * s * travel)[..., None, None])
    single, mutual = scale * (1 + decay**2), -2 * scale * decay
    A = D = single[:, 0]
    B = mutual[:, 0]
    for j in range(1, travel.shape[1]):
        L, T = single[:, j], mutual[:, j]
        inverse = np.linalg.inv(D + L)
        through = B @ inverse
        A, B, D = A - through @ B.swapaxes(-1, -2), -through @ T, L - T @ inverse @ T
    return A, B, D


def shear_admittance(ray, line, s):
    """Assemble both legs in conjugate voltage and current modes."""
    travel, Y = line
    G, weight = ray["G"], ray["weight"]
    n = G.shape[-1]
    joint = np.zeros((3 * n, 3 * n), complex)
    center = np.arange(2 * n, 3 * n)
    cells = travel.shape[1] // 2
    for ix, j in ((ray["north"], slice(None, cells)), (ray["south"], slice(None, cells - 1, -1))):
        A, B, D = terminals(travel[:, j], Y[:, j], s)
        joint[np.ix_(ix, ix)] = project(G, A, weight)
        joint[np.ix_(ix, center)] = project(G, B, weight)
        joint[np.ix_(center, ix)] = joint[np.ix_(ix, center)].T
        joint[np.ix_(center, center)] += project(G, D, weight)
    return joint


def port_maps(system):
    """Keep instantaneous transfer currents at the band edges."""
    port = system["interface"]
    n = system["load"]["band_count"]
    bulk, edge = port["values"][:n].T, port["edge_values"][:n].T
    zero = np.zeros((len(system["H"]), n))
    transfer = gap_interface_state(system, zero, potential=bulk, edge_potential=edge)
    free = gap_interface_state(system, np.eye(len(zero)))
    return (
        gap_interface_forcing(system, bulk, edge),
        free["coefficients"],
        transfer["coefficients"],
    )


def response(system, ray, maps, shear, pressure, s):
    """Solve directly for gap current y, generator 2a and apex voltage.

    Use the first wind sample as the amplitude. No imposed flux.
    Work voltage w = 2a + drop. Outward current K drop must equal
    the terminal currents. Passive open caps have zero incoming wave.
    Reconstruct the algebraic stream offset when measuring Joule work.
    """
    drive, free, edge = maps
    H, D, K = system["H"], system["D"], ray["K"]
    n = len(K)
    Y, T, Z = shear[:n, :n], shear[:n, n:], shear[n:, n:] + pressure
    V = np.eye(n) + edge[:n]
    mixed = np.block(
        [
            [D + s * H, -drive, np.zeros((len(H), len(Z)))],
            [(Y - K) @ free[:n], Y @ V - K @ edge[:n], T],
            [T.T @ free[:n], T.T @ V, Z],
        ]
    )
    scale = np.sqrt(np.r_[np.diag(D), np.diag(K), np.diag(K)[ray["north"]]])
    rhs = np.r_[system["forcing"][:, 0], np.zeros(n + len(Z))]
    sol = np.linalg.solve(mixed / np.outer(scale, scale), rhs / scale) / scale
    y, g, center = np.split(sol, [len(H), len(H) + n])
    drop = free @ y + edge @ g
    voltage = g + drop[:n]
    current = K @ drop[:n]
    q = pressure @ center
    full = np.r_[voltage, center]
    load = shear @ full
    current_scale = max(np.linalg.norm(current), np.linalg.norm(q), np.finfo(float).tiny)
    residual = np.linalg.norm(load - np.r_[current, -q]) / current_scale
    bottom = system["currents"]
    state = system["lift"] @ (system["Q"] @ y) + system["offset"][:, 0]
    sheet = bottom["current"].transpose(0, 2, 1) @ state
    electric = np.einsum("ijp,jp->ip", system["resistance"], sheet)
    joule = np.vdot(sheet, electric * bottom["area"]).real
    wind = np.vdot(state, system["wind"][:, 0]).real
    escape = np.vdot(drop[n:], system["interface"]["K"][n:, n:] @ drop[n:]).real
    stored = s.real * np.vdot(y, H @ y).real
    plasma = np.vdot(center, q).real
    waves = np.vdot(full, load).real
    defect = abs(wind - joule - stored - escape - waves - plasma) / max(wind, np.finfo(float).tiny)
    if not (
        residual < 1e-7
        and defect < 1e-8
        and wind >= 0
        and min(plasma, waves, escape) >= -1e-10 * wind
    ):
        raise ArithmeticError(f"Check interface work and current balance: {defect=}, {residual=}.")
    return dict(
        incoming=g / 2,
        outgoing=g / 2 + drop[:n],
        current=current,
        voltage=voltage,
        q=q,
        center=center,
        joule=joule,
        wind=wind,
        waves=waves,
        plasma=plasma,
        escape=escape,
        stored=stored,
        residual=residual,
        defect=defect,
        sheet=sheet,
        pair=current[ray["north"]] + current[ray["south"]],
        y=y,
    )
