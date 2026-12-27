"""Attach complete closed and outgoing shear paths to a thin IGRF gap.

The native solver keeps its inductive current closure in a fixed
layer next to RI. The rest of each path has magnetic stiffness and
plasma inertia exactly once. A second, movable surface is used for
passing voltages and currents between the two parts of each path.
All frequencies are Laplace frequencies in inverse seconds.
"""

import numpy as np
from scipy.constants import mu_0
from scipy.linalg import null_space, solve_triangular

from experiments.gap_native import lower_density, lower_lines
from experiments.gap_native.boris_igrf import RE, RI, project, traced_rays
from experiments.gap_native.boris_sound import prepare_sound, pressure_admittance
from pynamit import InputPreparation
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_band import cap_voltage_functions
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction, _periodic, traced_tube_chart
from pynamit.simulation.inductive_gap import assemble_gap


def wind_system(
    *,
    n=3,
    order=2,
    degree=9,
    columns=32,
    height=100.0,
    tie=1.0,
    cap=3,
    closed=4,
    radial=14,
    latitude=32,
):
    """Use the same IGRF, conductances and wind as the Boris check.

    height (m) is the thickness of the residual magnetic layer.
    tie (s at the reference speed) fixes the short fold connector.
    Both are independent of the movable shear exchange radius.
    """
    a = InputPreparation(
        Nmax=n,
        Mmax=n,
        Ncs=n + 1,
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
    chart = traced_tube_chart(
        field, RI, np.arange(columns) * 360 / columns, radial=radial, latitude=latitude
    )
    return assemble_gap(
        a,
        [0, 1],
        chart=chart,
        alfven_speed=1e6,
        coupling_radius=RI + height,
        arc_speed=1e6,
        coupling_interval=tie,
        cap_degree=cap,
        closed_count=closed,
        max_order=order,
        load_order=order + 1,
        load_degree=degree,
        stream_degree=n + 1,
        radial_pieces=2,
        radial_nodes_per_piece=4,
        reconstruct=True,
    )


def sheet_port(system):
    """Remove the temporary reference load and impose rim continuity.

    Voltage tests P have unit reference work and no nonconstant
    band-to-cap jump. Unresolved neutral edge currents are recovered
    from the load, rather than constrained to vanish.
    """
    port = system["interface"]
    K = port["K"]
    J = port["J"] @ system["Q"][: len(system["items"])]
    U = port["edge_values"] @ port["neutral_edge_tests"].T
    R = np.linalg.cholesky(K)
    P = solve_triangular(R.T, null_space(solve_triangular(R, U, lower=True).T))
    D = system["D"] - J.T @ np.linalg.solve(K, J)
    return dict(P=P, J=J, D=D, edge=U, root=R)


def paths(system, cells=48, *, gas_cells=32):
    """Construct the shared label frame and midpoint quadrature.

    Closed labels lie between the fixed tie and the last closed apex.
    Open labels increase from that rim to the pole and terminate at
    RM. Only this experiment's spherical rim is used here.
    """
    a = system["attrs"]
    port = system["interface"]
    chart = system["crossing_chart"]
    if not np.allclose(chart["rim"] * RI, a["RM_m"], rtol=1e-12, atol=1e-8):
        raise ValueError("Use a spherical outer termination.")
    ray = traced_rays(system, gas_cells)
    nband = len(ray["K"])
    col = len(chart["phi"])
    rb = a["coupling_radius_m"]
    t, w = _unit_gauss(a["upper_cap_rows"])
    angles = np.tile(np.radians(chart["phi"]), len(t))
    q = np.repeat(t, col)
    alpha = np.pi * q / 2
    c0 = np.sqrt(1 - chart["tau_o"] ** 2)
    tau = np.sqrt(1 - (c0 * np.cos(alpha)) ** 2)
    _, grad, labels = cap_voltage_functions(
        tau, np.ones_like(tau), angles, chart["tau_o"], a["load_order"], a["load_degree"]
    )
    if labels != port["labels"][nband:]:
        raise ValueError("Inconsistent cap voltage basis.")
    north = np.array([j for j, (_, _, k) in enumerate(labels) if k.startswith("north")])
    south = np.array(
        [
            labels.index((m, p, k.replace("north", "south")))
            for m, p, k in (labels[j] for j in north)
        ]
    )
    G = np.stack(
        (
            -grad[0, north].T * (np.pi * c0 / 2 * np.sin(alpha) / tau)[:, None],
            grad[1, north].T * (c0 * np.cos(alpha))[:, None],
        ),
        axis=1,
    )
    cap = dict(
        G=G, weight=np.repeat(w * 2 * np.pi / col, col), north=north + nband, south=south + nband
    )
    legs = []
    for opened, domain in [(False, ray), (True, cap)]:
        if opened:
            L = a["RM_m"] / np.cos(alpha) ** 2
            slope = np.column_stack((L * np.pi * np.tan(alpha), np.zeros_like(L)))
        else:
            tau = ray["tau"]
            L = rb / (1 - tau**2)
            lo, hi = chart["physical_tie"], chart["physical_o"]
            du = np.column_stack(
                (
                    np.tile(hi - lo, len(t)),
                    (1 - q**2) * np.tile(_periodic(lo, 1), len(t))
                    + q**2 * np.tile(_periodic(hi, 1), len(t)),
                )
            )
            slope = (2 * L * tau / (1 - tau**2))[:, None] * du
        for side, key in [(1, "north"), (-1, "south")]:
            ix = domain[key]
            frame = lower_lines.geometry(chart, side, L, slope, a["RM_m"], cells)
            if not opened:
                # The separate acoustic grid is uniform in apex angle.
                radius = ray["radius"][:, ::side][:, : gas_cells + 1]
                angle = np.arccos(np.sqrt(np.minimum(1.0, radius / L[:, None])))
                u = _direction(
                    chart, side, (radius / RI).T.reshape(-1, col), angle.T.reshape(-1, col)
                )[0]
                frame["gas_coordinates"] = lower_lines.geographic_angles(
                    u.reshape(gas_cells + 1, -1, 3).swapaxes(0, 1)
                )
            G, weight = domain["G"], domain["weight"]
            gram = project(G, frame["base"], weight) / (mu_0 * a["alfven_speed_m_s"])
            err = np.linalg.norm(gram - port["K"][np.ix_(ix, ix)]) / np.linalg.norm(gram)
            legs.append(
                dict(frame, ix=ix, G=G, weight=weight, opened=opened, side=side, gram_error=err)
            )
    return ray, legs


def plasma(
    ray, legs, *, case="day", pressure_pa=5e-10, terminal_speed=1e6, snapshot=None, scale_m=140e3
):
    """Use physical c for the line and a fixed outgoing cap load.

    A uniform equilibrium pressure uses the same whole closed path
    at every exchange radius. Select zero pressure for cold shear.
    """
    if not np.isfinite(terminal_speed) or terminal_speed <= 0:
        raise ValueError("Supply the outgoing terminal speed in m/s.")
    waves = []

    def density(leg, radius, *, gas=False):
        r = radius / RE
        L = leg["apex"][:, None] / RE
        if snapshot is not None:
            theta, phi = leg["gas_coordinates"] if gas else (leg["theta"], leg["phi"])
            return lower_density.tie_density(
                snapshot,
                theta,
                phi,
                r,
                L=None if leg["opened"] else L,
                short=True,
                scale_m=scale_m,
            )
        if leg["opened"]:
            return lower_density.open_density(r, case=case)
        return lower_density.mass_density(L, r, case=case, short=True)

    for leg in legs:
        line = lower_lines.wave_line(leg, density(leg, leg["radius"]))
        waves.append(
            dict(line, load=leg["top"] / (mu_0 * terminal_speed) if leg["opened"] else None)
        )
    sound = None
    if pressure_pa != 0:
        center = ray["B"].shape[1] // 2
        rho = np.column_stack(
            (
                density(legs[0], ray["radius"][:, : center + 1], gas=True),
                density(legs[1], ray["radius"][:, ::-1][:, : center + 1], gas=True)[:, -2::-1],
            )
        )
        sound = prepare_sound(ray, rho, pressure_pa)
    return waves, sound


def load_matrix(system, ray, legs, medium, s, cut=None, *, vacuum_below=False):
    """Eliminate open terminations and retain the apex junction.

    Use vacuum_below=True to remove lower shear inertia on all
    rays or supply one Boolean mask per leg for a regional test.
    """
    a = system["attrs"]
    if cut is not None and not a["coupling_radius_m"] <= cut <= a["RM_m"]:
        raise ValueError("Place the exchange sphere between the fixed boundaries.")
    waves, sound = medium
    traces = []
    blocks = []
    masks = [vacuum_below] * len(legs) if np.isscalar(vacuum_below) else vacuum_below
    for leg, line, mask in zip(legs, waves, masks, strict=True):
        lo, hi = lower_lines.spans(line, s, cut, vacuum_below=mask)
        if leg["opened"]:
            load = line["load"] if hi is None else lower_lines.terminate(hi, line["load"])
            blocks.append((lower_lines.terminate(lo, load), None, None))
            traces.append((lo, hi, load))
        else:
            T = lo if hi is None else lo @ hi
            blocks.append(lower_lines.terminals(T))
            traces.append((lo, hi, blocks[-1]))
    Y = _project_load(system, ray, legs, sound, s, blocks)
    return Y, (cut, traces)


def reduced_load(system, ray, legs, medium, models, s):
    """Compute just the footprint and apex load using whole-leg modes.

    Use load_matrix for independent voltage and current samples
    on a movable exchange sphere.
    """
    from experiments.gap_native.lower_tensor import tensor_admittance

    waves, sound = medium
    blocks = []
    for line, model in zip(waves, models, strict=True):
        A, B, D = tensor_admittance(model, s)
        if line["load"] is not None:
            A = A - B @ np.linalg.solve(D + line["load"], B.swapaxes(-1, -2))
        blocks.append((A, B, D))
    return _project_load(system, ray, legs, sound, s, blocks)


def _project_load(system, ray, legs, sound, s, blocks):
    """Pair both voltage derivatives with the terminal currents."""
    n = len(system["interface"]["K"])
    j = np.arange(n, n + len(ray["north"]))
    Y = np.zeros((n + len(j), n + len(j)), complex)
    for leg, (A, B, D) in zip(legs, blocks, strict=True):
        G, w, i = leg["G"], leg["weight"], leg["ix"]
        if not leg["opened"]:
            Y[np.ix_(i, j)] = project(G, B, w)
            Y[np.ix_(j, i)] = Y[np.ix_(i, j)].T
            Y[np.ix_(j, j)] += project(G, D, w)
        Y[np.ix_(i, i)] = project(G, A, w)
    if sound is not None:
        Y[np.ix_(j, j)] += pressure_admittance(ray, sound, s)
    return Y


def solve(system, port, Y, s):
    """Solve the sheet, both caps and paired return in power units."""
    P, J, D = port["P"], port["J"], port["D"]
    n = len(P)
    W = Y[:n, :n]
    middle = None
    if len(Y) > n:
        middle = -np.linalg.solve(Y[n:, n:], Y[n:, :n])
        W = W + Y[:n, n:] @ middle
    coupling = P.T @ J
    mixed = np.block([[D + s * system["H"], coupling.T], [-coupling, P.T @ W @ P]])
    scale = np.sqrt(np.r_[np.diag(system["D"]), np.ones(P.shape[1])])
    rhs = np.r_[system["forcing"][:, 0], np.zeros(P.shape[1])]
    x = np.linalg.solve(mixed / np.outer(scale, scale), rhs / scale) / scale
    y = x[: len(D)]
    v = P @ x[len(D) :]
    i = W @ v
    apex = middle @ v if middle is not None else None
    currents = system["currents"]
    state = system["lift"] @ (system["Q"] @ y) + system["offset"][:, 0]
    sheet = currents["current"].transpose(0, 2, 1) @ state
    E = np.einsum("ijp,jp->ip", system["resistance"], sheet)
    joule = np.vdot(sheet, E * currents["area"]).real
    wind = np.vdot(state, system["wind"][:, 0]).real
    stored = s.real * np.vdot(y, system["H"] @ y).real
    flow = np.vdot(v, i).real
    error = abs(wind - joule - stored - flow) / max(abs(wind), np.finfo(float).tiny)
    defect = np.linalg.norm(P.T @ (i - J @ y)) / max(np.linalg.norm(P.T @ i), np.finfo(float).tiny)
    if not (min(flow, joule) >= -1e-9 * wind and error < 1e-8 and defect < 1e-7):
        raise ArithmeticError(f"Check current and power balance {error=}, {defect=}.")
    return dict(
        voltage=v,
        current=i,
        center=apex,
        y=y,
        sheet=sheet,
        wind=wind,
        joule=joule,
        stored=stored,
        flow=flow,
        error=error,
        defect=defect,
    )


def exchange(result, ray, legs, medium, segments):
    """Recover the two-component exchange and test both sides.

    Return only true crossings. Keep the apex on the lower side
    for a tube ending exactly at the cut. The same label derivatives
    apply on either side, currents point away from the ionosphere.
    Voltage derivatives are in V, dual currents in A per label area.
    """
    cut, traces = segments
    waves, _ = medium
    data = []
    for leg, wave, (lo, hi, blocks) in zip(legs, waves, traces, strict=True):
        if hi is None:
            raise ValueError("Request an explicit exchange sphere in load_matrix.")
        near = leg["G"] @ result["voltage"][leg["ix"]]
        if leg["opened"]:
            v = np.linalg.solve(lo[:, :2, :2] + lo[:, :2, 2:] @ blocks, near[..., None])[..., 0]
            far = np.linalg.solve(hi[:, :2, :2] + hi[:, :2, 2:] @ wave["load"], v[..., None])
            out = np.concatenate((far, wave["load"] @ far), axis=1)
            current = lower_lines.terminate(lo, blocks) @ near[..., None]
        else:
            A, B, D = blocks
            far = (ray["G"] @ result["center"])[..., None]
            current = A @ near[..., None] + B @ far
            out = np.concatenate((far, -B.swapaxes(-1, -2) @ near[..., None] - D @ far), axis=1)
        base = np.concatenate((near[..., None], current), axis=1)
        left = np.linalg.solve(lo, base)
        right = hi @ out
        crossed = leg["opened"] | (leg["apex"] > cut)
        # The non-crossing row is an apex, never a source on r_c.
        weight = leg["weight"]

        def power(x, weight=weight):
            return np.sum(weight * (x[:, :2, 0].conj() * x[:, 2:, 0]).real.sum(axis=1))

        error = []
        for group in (slice(2), slice(2, 4)):
            den = max(
                np.linalg.norm(left[:, group]),
                np.linalg.norm(right[:, group]),
                np.finfo(float).tiny,
            )
            error.append(np.linalg.norm(left[:, group] - right[:, group]) / den)
        data.append(
            dict(
                ix=np.flatnonzero(crossed),
                voltage=left[crossed, :2, 0],
                current=left[crossed, 2:, 0],
                opened=leg["opened"],
                side=leg["side"],
                error=error,
                lower_work=power(base) - power(left),
                upper_work=power(right) - power(out),
                input_work=power(base),
                through_W=np.sum(
                    weight[crossed]
                    * (left[crossed, :2, 0].conj() * left[crossed, 2:, 0]).real.sum(axis=1)
                ),
            )
        )
    return data
