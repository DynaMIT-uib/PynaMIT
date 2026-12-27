"""Magnetic energy and lower-sheet work for a stationary shaped gap.

A prescribed circulation fixes Ampere's law on every tube, including
the sheets. Minimize over curl-free corrections to enforce div B = 0.
Use local radial polynomials and condense each interval before
assembling the next. No magnetic-potential unknowns enter the ODE.
All dense solves here use the CPU geometry quadrature.
"""

import numpy as np
from kompe.constants import MU0
from numpy.polynomial import legendre as leg
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from pynamit.simulation.electrodynamics.gap_crossing_currents import (
    crossing_density,
    crossing_shell,
    crossing_stream_coordinate,
)
from pynamit.simulation.electrodynamics.gap_inductance import _rotated_harmonic_blocks, _unit_gauss
from pynamit.simulation.electrodynamics.gap_shape import surface_derivatives
from pynamit.simulation.electrodynamics.gap_stream import stream_profiles, stream_projection
from pynamit.simulation.electrodynamics.gap_tubes import (
    _evaluate,
    _periodic,
    circulation,
    shell_patch,
)


def _basis_values(basis, grid):
    """Values, south and east derivatives on the unit sphere."""
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    grad = np.empty((2, *Y.shape))
    for rows, (a, b) in _rotated_harmonic_blocks(basis, grid):
        grad[0, rows], grad[1, rows] = b, -a
    return Y, grad


def _crossing_jump(chart, tubes, basis, moments, rows):
    """Match the cut to the decaying exterior of the lower currents.

    Subtract the particular closure -n x H_p from the required
    return. The integral covers the whole sphere, including tied
    tubes which have magnetic work but no wave load.
    """
    M = moments.T.copy()
    for side in (-1, 1):
        for region in tubes["regions"][1:]:
            p = crossing_shell(chart, tubes, chart["r0"], side, region, rows)
            _, grad = _basis_values(basis, p["grid"])
            for i in (1, 2):
                M -= (grad[i - 1].T * (p["area"] / chart["r0"])) @ circulation(p, tubes, i)
    ell = np.asarray(basis.n)
    return M, np.diag(ell * (ell + 1) * (4 * np.pi / (2 * ell + 1)))


def _top_jump(boundary, tubes, basis):
    """Project the particular top sheet -n x H_p with W_k.

    Integrate W wedge H_p in (t, phi) with orientation -side.
    Use the actual boundary geometry and include both derivatives
    of the exact differential in the open-tube circulation.
    """
    top = boundary["upper"]
    s = top["surface"]
    t = s["latitude_nodes"] * 2 / np.pi
    nr, nc = len(t), len(s["longitude_deg"])
    unit = s["position"] / s["radius"][:, None]
    e = unit.reshape(2, nr, nc, 3)
    dt, dp = surface_derivatives(s, e)
    a = np.deg2rad(top["grid"].phi)
    east = np.column_stack((-np.sin(a), np.cos(a), np.zeros_like(a)))
    south = np.cross(east, unit)
    _, grad = _basis_values(basis, top["grid"])
    scale = (s["reference_radius"] / s["radius"][:, None]) ** np.asarray(basis.n)

    def one_form(d):
        v = d.reshape(-1, 3)
        return scale * (
            (south * v).sum(axis=1)[:, None] * grad[1] - (east * v).sum(axis=1)[:, None] * grad[0]
        )

    Wt, Wp = one_form(dt), one_form(dp)
    M = boundary["moments"].T.copy()
    w = (s["weights"] if "weights" in s else _unit_gauss(nr)[1]).reshape(nr, -1) * (2 * np.pi / nc)
    t = t.reshape(nr, -1)
    u = np.sin(t * np.pi / 2) ** 2
    du = np.sin(t * np.pi) * np.pi / 2
    for i, (side, name) in enumerate([(-1, "south"), (1, "north")]):
        h = _evaluate(tubes["parts"][name], s.get("reference_nodes", t[:, 0]), tubes["count"])
        h += tubes["common"] - side * tubes["lines"][side]
        h -= u[..., None] * tubes["pole"][side]
        rows = slice(i * nr * nc, (i + 1) * nr * nc)
        M += side * Wt[rows].T @ (h * w[:, :, None]).reshape(nr * nc, -1)
        M += (
            side
            * np.einsum("ij,ijk->kj", du * w, Wp[rows].reshape(nr, nc, -1))
            @ tubes["primitive"][side]
        )
    Y = np.asarray(basis.scalar_evaluation_array(top["grid"], persist=False))
    B = (Y.T * top["solid_angle"]) @ boundary["magnetic"]["flux"]
    return M, B


def _sheet_stream(patch, tubes, degree, order, longitude, V, physical, cap_stream_degree):
    """Return -rhat x grad f for continuous piecewise stream f."""
    t = patch["t"]
    sign = patch["side"]
    edge = np.sqrt(1 - 1 / tubes["r0"])
    b = tubes["rim"]
    if "region" in patch:
        x, gx, tau = crossing_stream_coordinate(patch, tubes)
        region = sign * tubes["regions"].index(patch["region"])
    elif patch["closed"]:
        x = sign * edge * t
        scale = sign * edge / np.sqrt(1 - 1 / b)
        gx = patch["glat"] * (np.cos(patch["angle"]) * scale).ravel()
        gx += patch["gp"] * (x[:, None] * (-0.5 * _periodic(b, 1) / (b * (b - 1)))).ravel()
        region = 0
    else:
        x = sign * np.sqrt(edge**2 + (1 - edge**2) * np.sin(t * np.pi / 2) ** 2)
        gv = patch["gu"]
        mesh = tubes.get("elements")
        if mesh is not None and mesh.contour:
            # The magnetic circulation uses physical u. Only the
            # stream follows v, with its full longitudinal derivative.
            _, stretch, tilt = mesh.physical_u(np.sin(t[:, None] * np.pi / 2) ** 2)
            gv = (gv - patch["gp"] * tilt.ravel()) / stretch.ravel()
        gx = gv * np.repeat((1 - edge**2) / (2 * x), len(b))
        region = sign
    if "region" in patch:
        f, df = stream_profiles(x, edge, degree, region, crossing_edges=tubes["edges"], tau=tau)
    elif cap_stream_degree is None:
        f, df = stream_profiles(x, edge, degree, region)
    else:
        f, df = stream_profiles(
            x, edge, degree, region, cap_degree=cap_stream_degree, elements=tubes["elements"]
        )
    s = np.sqrt(1 - x**2)[:, None]
    f0 = np.zeros((len(t), len(f[0]) - 1))

    def fill(j, dx, dphi, a=0, profile=None):
        end = j + dx.shape[1]
        for axis, component, orientation in [(0, 2, 1), (1, 1, -1)]:
            value = gx[component, :, None] * dx + patch["gp"][component, :, None] * dphi
            if physical and a:
                # Differentiate cos(lambda)^a in the physical chart.
                v = patch["angle"].ravel()
                value *= np.cos(v)[:, None] ** a
                slope = -a * np.sin(v) * np.cos(v) ** (a - 1)
                value += (slope * patch["glat"][component])[:, None] * profile
            V[axis, :, j:end] = orientation * value
        return end

    j = fill(0, np.repeat(df[:, 1:], len(b), axis=0), np.repeat(f0, len(b), axis=0))
    for m in range(1, order + 1):
        a = 2 - m % 2
        v = s**a * f
        derivative = s**a * df - a * x[:, None] * s ** (a - 2) * f
        c, u = np.cos(m * longitude), np.sin(m * longitude)
        for phase, dp in ((c, -m * u), (u, m * c)):
            if physical:
                j = fill(
                    j,
                    np.kron(df, phase[:, None]),
                    np.kron(f, dp[:, None]),
                    a,
                    np.kron(f, phase[:, None]),
                )
            else:
                j = fill(j, np.kron(derivative, phase[:, None]), np.kron(v, dp[:, None]))


def shaped_sheet_patches(
    chart,
    tubes,
    basis,
    *,
    rows=32,
    stream_degree,
    stream_order,
    physical=True,
    cap_stream_degree=None,
):
    """Compute currents (A/m), field (T) and area (m²) at the sheet.

    The trial stream has units A. Its projection is in coefficients
    of -rhat x grad_Omega Y / RI. The particular closure is already
    part of the magnetic volume, so only project the free stream.
    """
    if stream_order < np.max(abs(basis.m)) or 2 * stream_order >= len(chart["phi"]):
        raise ValueError("Resolve all retained magnetic orders in the sheet stream.")
    ri = chart["ri"]
    count = tubes["count"]
    cap_modes = (
        stream_degree
        if cap_stream_degree is None
        else cap_stream_degree + tubes["elements"].voltage_count
    )
    size = (stream_degree + 1 + 2 * cap_modes) * (2 * stream_order + 1) - 1
    N = rows * len(chart["phi"])
    for side, closed in [(-1, False), (-1, True), (1, True), (1, False)]:
        patch = shell_patch(chart, tubes, 1.0, side, closed, rows)
        current = np.empty((2, count + size, N))
        current[0, :count] = -circulation(patch, tubes, 2).T
        current[1, :count] = circulation(patch, tubes, 1).T
        _sheet_stream(
            patch,
            tubes,
            stream_degree,
            stream_order,
            np.radians(chart["phi"]),
            current[:, count:].transpose(0, 2, 1),
            physical,
            cap_stream_degree,
        )
        grid = patch["grid"]
        projection = stream_projection(basis, grid, patch["area"], current[:, count:])
        field = np.array(chart["field"].field_components(ri, grid.theta, grid.phi))
        current /= ri
        yield dict(
            current=current,
            t=patch["t"],
            physical_t=patch["physical_t"],
            stream_projection=projection,
            area=patch["area"] * ri**2,
            field=field,
            grid=grid,
            side=side,
            closed=closed,
        )
        del patch, current


def crossing_sheet_patches(chart, tubes, basis, *, rows, stream_degree, stream_order):
    """Yield the lower closure, stream currents and outward FAC.

    The current axes correspond to the raw tube items and then
    continuous stream functions. Sheet amplitudes are in A.
    """
    ri, phi = chart["ri"], chart["phi"]
    count = tubes["count"]
    intervals = 2 * len(tubes["regions"]) - 1
    size = (intervals * stream_degree + 1) * (2 * stream_order + 1) - 1
    _, weights = _unit_gauss(rows)
    for side in (-1, 1):
        for region in tubes["regions"][::side]:
            p = crossing_shell(chart, tubes, 1.0, side, region, rows)
            grid = p["grid"]
            current = np.empty((2, count + size, grid.size))
            current[0, :count] = -circulation(p, tubes, 2).T
            current[1, :count] = circulation(p, tubes, 1).T
            _sheet_stream(
                p,
                tubes,
                stream_degree,
                stream_order,
                np.radians(phi),
                current[:, count:].transpose(0, 2, 1),
                True,
                None,
            )
            projection = stream_projection(basis, grid, p["area"], current[:, count:])
            area = p["area"] * ri**2
            density = crossing_density(tubes["items"], phi, side, region, p["q"])
            density *= (-side * 2 * np.pi / len(phi) * weights * p["dq"])[:, None, None]
            current /= ri
            yield dict(
                grid=grid,
                area=area,
                field=np.array(chart["field"].field_components(ri, grid.theta, grid.phi)),
                current=current,
                stream_projection=projection,
                jr=density.reshape(-1, count).T / area,
                closed=region != "cap",
                band=region in ("tied", "band"),
            )
            del current, p, density


def _shell_energy(chart, tubes, basis, rho, rows):
    """Gram of H_p, -grad Y and -Y grad log rho at one radius.

    The derivative of the angular constant enforces zero total
    magnetic flux on each layer. Its value is a gauge.
    """
    n = len(basis.n)
    count = tubes["count"]
    A = np.zeros((count + 2 * n + 1,) * 2)
    for side in (-1, 1):
        for region in tubes.get("regions", (True, False)):
            if "regions" in tubes:
                p = crossing_shell(chart, tubes, rho, side, region, rows)
                p["weight"] = p["area"]
                p["r"] = np.full_like(p["area"], rho)
                p["grad"] = np.zeros_like(p["gp"])
                p["grad"][0] = 1
            else:
                p = shell_patch(chart, tubes, rho, side, region, rows)
            Y, grad = _basis_values(basis, p["grid"])
            w = np.sqrt(p["weight"] * rho)
            X = np.empty((len(w), len(A)))
            for i in range(3):
                X[:, :count] = circulation(p, tubes, i)
                X[:, count : count + n] = 0 if i == 0 else -grad[i - 1] / p["r"][:, None]
                g = -p["grad"][i] / rho
                X[:, count + n : -1] = g[:, None] * Y
                X[:, -1] = g
                X *= w[:, None]
                A += X.T @ X
    return A[:-1, :-1] - np.outer(A[-1, :-1], A[-1, :-1]) / A[-1, -1]


def _eliminate(matrix, keep):
    """Minimize over trailing curl-free fields by scaled Cholesky."""
    x = matrix[keep:, keep:]
    scale = np.sqrt(x.diagonal())
    A = x / scale / scale[:, None]
    L = cho_factor(A, lower=True)
    rhs = matrix[keep:, :keep] / scale[:, None]
    v = solve_triangular(L[0], rhs, lower=True)
    out = matrix[:keep, :keep] - v.T @ v
    return (out + out.T) / 2


def shaped_inductance(chart, tubes, boundary, *, rows=20, intervals=6, order=3):
    """Assemble the shaped interior and match the two exterior fields.

    Raw columns are FAC items, then the harmonic lower stream in A.
    Use only on the separately neutral subspace. C maps to exterior
    trace coefficients in Wb. The potential in the gap has harmonic
    angular dependence in physical directions and piecewise polynomial
    dependence on log polar radius. Condense it at assembly time.
    """
    mag = boundary["magnetic"]
    basis = mag["basis"]
    n = len(basis.n)
    m = tubes["count"]
    r0 = tubes["r0"]
    if intervals < 1 or order < 1 or rows < 4:
        raise ValueError("Resolve radial elements, polynomial order and shell angles.")
    # Earth potential psi_I - s, with s the lower stream.
    ell = np.asarray(basis.n)
    earth = ell * 4 * np.pi / (2 * ell + 1)
    size = m + n
    A = np.zeros((size + n,) * 2)
    D = np.diag(earth)
    A[m:, m:] = np.block([[D, -D], [-D, D]])
    # Hierarchical polynomials. The first two columns are the left
    # and right trace, the others vanish at both ends.
    t, w = _unit_gauss(order + 1)
    boundaries = np.log(r0) * np.sin(np.linspace(0, np.pi / 2, intervals + 1)) ** 2
    slopes = leg.legvander(2 * t - 1, order - 1)[:, 1:]
    v = leg.legvander(2 * t - 1, order) @ leg.legint(np.eye(order)[:, 1:], lbnd=-1) / 2
    V = np.column_stack((1 - t, t, v))
    slopes = np.column_stack((-np.ones_like(t), np.ones_like(t), slopes))
    for k, step in enumerate(np.diff(boundaries)):
        dV = slopes / step
        # Retain circuits + right trace. Eliminate left and bubbles.
        local = np.zeros((size + n * (order + 1),) * 2)
        left = np.r_[0:size, size + n : size + 2 * n]
        local[np.ix_(left, left)] = A
        for i, z in enumerate(t):
            rho = np.exp(boundaries[k] + z * step)
            block = _shell_energy(chart, tubes, basis, rho, rows) * (step * w[i])
            local[:m, :m] += block[:m, :m]
            T = np.stack((V[i], dV[i]))[:, [1, 0, *range(2, order + 1)]]
            cross = block[:m, m:].reshape(m, 2, n)
            local[:m, size:] += np.einsum("ib,kij->kbj", T, cross).reshape(m, -1)
            mat = block[m:, m:].reshape(2, n, 2, n)
            local[size:, size:] += np.einsum("ia,jb,ikjl->akbl", T, T, mat, optimize=True).reshape(
                len(local) - size, -1
            )
        local[size:, :m] = local[:m, size:].T
        A = _eliminate(local, size + n)
    if "regions" in tubes:
        M, B = _crossing_jump(chart, tubes, basis, boundary["moments"], rows)
    else:
        M, B = _top_jump(boundary, tubes, basis)
    # E c = M - M_p + B^T psi_top. Use energy-normalized decaying
    # fields. No growing solid harmonics are needed in the gap.
    E = mag["exterior_form"]
    R = np.linalg.cholesky(E)
    rhs = np.column_stack((M, np.zeros((n, n)), B.T))
    Z = solve_triangular(R, rhs, lower=True)
    A += r0 * (Z.T @ Z)
    scale = np.sqrt(A.diagonal()[size:])
    S = A[size:, size:] / scale / scale[:, None]
    psi = -cho_solve(cho_factor(S), A[size:, :size] / scale[:, None]) / scale[:, None]
    c = solve_triangular(R.T, Z[:, :size] + Z[:, size:] @ psi, lower=False)
    H = A[:size, :size] + A[:size, size:] @ psi
    H = MU0 * chart["ri"] * (H + H.T) / 2
    # Vary the lower stream s at fixed FAC. By stationarity only
    # the Earth term |psi_I - s|² contributes. Thus dW/ds_lm =
    # RI² int Y_lm Br dOmega. Retain this trace after condensation.
    norm = 4 * np.pi / (2 * ell + 1)
    return dict(
        H=H,
        Br=H[m:] / (chart["ri"] ** 2 * norm[:, None]),
        C=MU0 * chart["ri"] * r0 * c,
        condition=np.linalg.cond(S),
        exterior_condition=np.linalg.cond(E),
    )


def crossing_inductance(chart, tubes, basis, moments, arcs, Q, *, rows, intervals, order):
    """Couple two closed source systems through the spherical cut.

    Every passing current closes on the cut at fixed apex longitude.
    The exterior ribbon carries the opposite closure there. Only the
    two trace fluxes (Wb) are needed for their mutual work. F pairs
    with imposed radial field on the cut in T. The imposed field
    must be regular throughout the region occupied by the ribbons.
    """
    ri, rc = chart["ri"], chart["ri"] * chart["r0"]
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    factor = rc**2 / (n * (n + 1))
    G = 4 * np.pi * n * (n + 1) / (MU0 * rc)
    exterior = np.diag(norm * n**2 * (n + 1))
    magnetic = dict(basis=basis, exterior_form=exterior)
    if arcs is not None:
        moments = moments + arcs["path"]
    lower = shaped_inductance(
        chart,
        tubes,
        dict(magnetic=magnetic, moments=moments),
        rows=rows,
        intervals=intervals,
        order=order,
    )
    H = Q.T @ lower["H"] @ Q
    C = lower["C"] @ Q
    Br = lower["Br"] @ Q
    if arcs is not None:
        # The two legs of a unit edge loop cancel exactly below
        # the cut. Enforce this before adding the O(T³) fluxes.
        aligned = Q[: tubes["count"]]
        sheet = [
            j for j, (name, _, m, _) in enumerate(tubes["items"]) if name == "sheet_tied" and m
        ]
        loops = np.nonzero(aligned[sheet])[1]
        H[loops] = H[:, loops] = 0
        C[:, loops] = Br[:, loops] = 0
    F = C.T * G
    if arcs is not None:
        regular = arcs["C"] @ aligned
        mutual = F @ regular
        H += aligned.T @ arcs["H"] @ aligned + mutual + mutual.T
        F += aligned.T @ arcs["F"]
        C += regular
        Br += ((ri / rc) ** (n - 1) / factor)[:, None] * regular
    inner = Br.T * (ri / (n * (n + 1)))
    return (H + H.T) / 2, F * factor, (inner, C.T / rc)
