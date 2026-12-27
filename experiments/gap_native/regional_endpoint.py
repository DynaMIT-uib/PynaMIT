"""Check ordinary radial current and the separatrix sheet voltages.

The common sheet gives q_dot + a q = M x + N x_dot at each
longitude. Here q is ordinary radial current in A/m² on either
leg, or half the difference of their sheet currents in A/rad.
Use the magnetic state x for an independent voltage prediction.
No current coefficient is imposed in the circuit equations.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.linalg import cho_factor, cho_solve, expm

from experiments.gap_native import (
    apex_shells,
    common_ribbons,
    paired_boundary,
    paired_traces,
    rim_dipole,
)
from experiments.gap_native import common_pole as pole
from experiments.gap_native import common_trace as trace
from experiments.gap_native.igrf_pairing import RI, RM


def sheet_equation(line, R, L, scale, fixed, changing):
    """Eliminate the common closed apex field between two legs.

    Number the legs south then north. L and R use dimensionless
    apex height, so multiply each radial field by scale in metres.
    The upper current closes the sum of the two lines. Predict the
    half-difference using both voltages and the known half-sum.
    """
    common = (line[1] + line[0]) / 2
    through = (line[1] - line[0]) / 2
    resistance = R[1] + R[0]
    inductance = L[1] + L[0]
    M = scale * (fixed[0] - fixed[1]) - (R[1] - R[0])[:, None] * common
    N = scale * (changing[0] - changing[1]) - (L[1] - L[0])[:, None] * common
    return through, resistance / inductance, M / inductance[:, None], N / inductance[:, None]


def endpoint_equations(field, top, basis, load, order, degree, aligned, outer, *, spline=None):
    """Return the two voltage equations in circuit coordinates."""
    columns = len(top["sheet_longitude"]) // 2
    grid = paired_boundary.paired_grid(top, columns)
    index, z, _, longitude = grid
    near = index.reshape(2, len(z), -1)[:, :7]
    direct = paired_traces.edge(top["jr"].T[near], z, 0) @ aligned
    line = (top["sheet_current"].T @ aligned).reshape(2, columns, -1)
    if field.kind == "dipole":
        # Exact dipole Green kernel at longitude zero. Generate
        # other meridians from the order-one cosine and sine.
        if basis.max_order != 1:
            raise ValueError("The exact dipole endpoint check requires order one.")
        east = np.stack((np.cos(longitude), np.sin(longitude)), axis=-1)
        sign = np.array([-1, 1])[:, None, None]
        B, fields = [], []
        for phi in (0.0, np.pi / 2):
            shifted = dict(
                top, longitude=top["longitude"] - phi, sheet_longitude=top["sheet_longitude"] - phi
            )
            green = rim_dipole.green_fields(shifted, basis, aligned, outer, outer_rate=outer)
            fields.append(green.transpose(1, 0, 2) * 1e-3)
            equator = SphericalGrid(theta=np.array([90.0]), phi=np.array([np.rad2deg(phi)]))
            derivative = basis.scalar_evaluation_array(
                equator, gradient_component="phi", persist=False
            )[0]
            exterior = -(derivative * basis.n / RM) @ outer
            # The kernel returns radial E. In the grazing limit
            # K_south = -branch E_r/(mu0 v_A) for the closing sheet.
            K = -sign[:, 0] * green[:, :, 0].T * 1e-3 / trace.IMPEDANCE
            B.append(exterior + MU0 * K)
        bphi = np.einsum("pm,mbk->bpk", east, np.array(B))
        edge = np.sqrt(1 - RI / RM)
        L = MU0 * RM * edge
        lower = 0.4 * edge / (1 + 3 * edge**2)
        R = lower + trace.IMPEDANCE
        ordinary = direct, np.full(direct.shape[:2], R / L), np.zeros_like(bphi), -sign * bphi / L
        Er = np.einsum("pm,mbkj->jbpk", east, fields)
        transfer = sheet_equation(
            line, np.full(line.shape[:2], lower), np.full(line.shape[:2], L), RM, *Er
        )
        return ordinary, transfer

    # B and the closing sheet depend on x. The second stream
    # follows from Faraday and depends on x_dot.
    inv = cho_factor(load["K"])
    phi = cho_solve(inv, load["J"] @ aligned)
    beta = basis.n[:, None] * outer
    Y = basis.scalar_evaluation_array(top["grid"], persist=False)
    flux = (load["cap_values"] * top["area"]) @ Y
    psi = -cho_solve(inv, flux @ ((basis.n[:, None] + 1) * beta / RM)) / trace.IMPEDANCE**2
    signed = dict(top, theta=top["grid"].theta, phi=top["grid"].phi)

    equations, _ = igrf_equations(
        field, signed, grid, basis, order, degree, direct, line, phi, psi, beta, spline=spline
    )
    return equations


def limit_fields(
    field,
    longitude,
    geometry,
    basis,
    order,
    degree,
    phi,
    psi,
    beta,
    spline,
    *,
    currents=None,
    flux_rate=None,
):
    """Take analytic upper voltage limits at a simple IGRF fold.

    In signed south coordinates U is opposite the field at the
    apex. A regular sheet becomes U F/J there. Its circulating
    part has normal flux d_lambda psi/R and adds a² R F_psi
    to the along-edge voltage. Only the closing sheet enters B.
    """
    apex, _ = apex_shells.apex_surface(field, RM, np.rad2deg(longitude))
    grid = apex_shells._grid(apex)
    B = np.asarray(field.evaluate(grid, RM))
    axis = -B[1:] / np.linalg.norm(B, axis=0)
    rotation = common_ribbons.gradient_rotation(basis, grid, beta)
    projected = np.einsum("ip,ikp->pk", axis, rotation)
    if not np.iscomplexobj(beta):
        projected = projected.real
    sign = np.array([-1, 1])[:, None, None]
    ratio = (geometry["d"] / geometry["J"])[..., None]
    a = trace.IMPEDANCE
    series = pole.potential_series(
        phi, longitude, order, degree, spline=spline, amplitudes=currents
    )
    surface, F = pole.density_limit(geometry, series)
    fixed = dict(
        F=F,
        along=np.broadcast_to(-series[0], F.shape),
        Er=-sign * a * ratio * F,
        B=MU0 * ratio * F - projected / RM,
    )
    stream = pole.potential_series(
        psi, longitude, order, degree, spline=spline, amplitudes=flux_rate
    )
    _, circulation = pole.density_limit(geometry, stream)
    loop = np.broadcast_to(stream[0] / RM, F.shape)
    changing = dict(F=loop, along=a**2 * RM * circulation, Er=-sign * a * ratio * loop)
    return fixed, changing, surface


def igrf_equations(
    field, signed, grid, basis, order, degree, direct, line, phi, psi, beta, *, spline=None
):
    """Predict the current traces from the common IGRF sheet."""
    _, z, _, longitude = grid
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    R, L = pole.leg_impedances(field, longitude, 20)
    geo = pole.rim_coefficients(signed, grid, 1)

    if spline is not None:
        fixed, changing, _ = limit_fields(
            field, longitude, geo, basis, order, degree, phi, psi, beta, spline
        )
        return leg_equations(scale, R, L, geo, direct, line, fixed, changing)

    def limits(p, s, b):
        blocks = []
        # Limit the number of circuit columns in the point fields.
        block = min(160, max(32, 46000 // (14 * len(longitude))))
        for start in range(0, p.shape[1], block):
            j = slice(start, start + block)
            values = pole.upper_limits(
                signed, grid, p[:, j], s[:, j], b[:, j], basis, order=order, degree=degree
            )
            blocks.append({k: paired_traces.edge(v, z, 1).real for k, v in values.items()})
            del values
        return {k: np.concatenate([b[k] for b in blocks], axis=-1) for k in blocks[0]}

    zero = np.broadcast_to(0.0, psi.shape)
    fixed = limits(phi, zero, beta)
    changing = limits(zero, psi, np.broadcast_to(0.0, beta.shape))
    return leg_equations(scale, R, L, geo, direct, line, fixed, changing)


def leg_equations(scale, R, L, geo, direct, line, fixed, changing):
    """Apply the ordinary and line voltage laws on both legs."""
    sign = np.array([-1, 1])[:, None, None]
    factor = -sign / (RM**2 * geo["J"] * L)[..., None]

    def voltage(values):
        return (
            -RM * geo["dr"][..., None] * values["F"]
            + sign * geo["dc"][..., None] * values["along"]
        )

    M = factor * voltage(fixed)
    N = factor * (voltage(changing) + RM * scale * geo["d"][..., None] * fixed["B"])
    ordinary = direct, (R + geo["r"]) / L, M, N
    transfer = sheet_equation(line, R, L, scale, fixed["Er"], changing["Er"])
    boundary = [
        (RM * (v["F"][0] - v["F"][1]), v["along"][1] - v["along"][0]) for v in (fixed, changing)
    ]
    return (ordinary, transfer), boundary


def endpoint_response(equation, decay, steady, periodic, frequency, times):
    """Solve the endpoint ODE for harmonic winds and a step from rest.

    Write h = q - N x, so that h_dot = (M-a N)x - a h.
    The pair (x,h) starts at zero. Subtract the equilibrium
    solution and evolve the homogeneous equations exactly.
    """
    direct, a, M, N = equation
    a = a.ravel()
    M = M.reshape(len(a), -1)
    N = N.reshape(len(a), -1)
    harmonic = (M @ periodic + (N @ periodic) * (1j * frequency)) / (a[:, None] + 1j * frequency)
    static = (M @ steady) / a
    norm = np.max(abs(N)) + np.max(abs(M) / a[:, None])
    if norm == 0:
        return np.zeros((*direct.shape[:-1], 1 + len(frequency) + len(times)))
    count = len(steady)
    evolution = np.zeros((count + len(a),) * 2)
    evolution[:count, :count] = -decay
    evolution[count:, :count] = (M - a[:, None] * N) / norm
    np.fill_diagonal(evolution[count:, count:], -a)
    equilibrium = np.r_[steady, (static - N @ steady) / norm]
    values = []
    for dt in times:
        response = equilibrium - expm(dt * evolution) @ equilibrium
        values.append(norm * response[count:] + N @ response[:count])
    return np.column_stack((static, harmonic, *values)).reshape(*direct.shape[:-1], -1)
