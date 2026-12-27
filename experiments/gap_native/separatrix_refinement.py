"""Refine the lower stream across the two IGRF cap edges.

Hold the field-aligned and upper orders at 12, magnetic degree
at 16 and upper load degree at 48. Keep the same magnetic, upper
and line work as the longitude refinement. Only the ionospheric
work, projection and wind need to be integrated again.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.linalg import block_diag, solve

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_checks as C
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import lower_igrf as I
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import rim_igrf as U
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

ALIGNED, ORDER = 12, 16
ITEMS = gap_current_items(ALIGNED, S.CLOSED, S.CAP)


def geometry(
    base,
    folder,
    rows,
    columns,
    *,
    items=ITEMS,
    polar=False,
    balance="load-12-48.npz",
    amplitudes=None,
    store_parts=(0, 1, 2, 3),
):
    """Trace all coupled charts and write the selected parts in A/m."""
    folder.mkdir()
    field, reference = fields(fixed_igrf=True)
    if amplitudes is None:
        with np.load(base / balance) as data:
            free = S.balanced(data["net"])
    else:
        free = amplitudes
    caps = G.gap_cap_footprints(reference, items[:1], RI, RM, rows, columns)
    labels = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, caps, rows)
    parts, lines = next(A.quadratures(field, items[:1], RI, RM, [RI], rows, rows, columns))
    profile = U.sheet_factor(field, columns)
    # The polar primitive needs both azimuths and a separate tail
    # integral on the two caps. Leave room for its interpolation.
    block = min(96, (220000 if polar else 480000) // (rows * columns))
    for start in range(0, free.shape[1], block):
        take = slice(start, start + block)
        # An individual basis column uses only itself and the pivot.
        active = np.flatnonzero(np.any(free[:, take], axis=1))
        B.traced_sources(
            field,
            [items[j] for j in active],
            (parts, lines),
            RI,
            columns,
            free[active, take],
            profile,
        )
        charts = I.chart(parts, lines, labels, 2, polar=polar)
        for i, (current, _, piola, phi, error) in enumerate(charts):
            if i not in store_parts:
                continue
            # Touch only the current columns being written.
            path = folder / f"part-{i}.npy"
            if start == 0:
                part = parts[i]
                grid = part["grid"]
                np.savez(
                    folder / f"sheet-{i}",
                    theta=grid.theta,
                    phi=grid.phi,
                    field=part["field"],
                    solid_angle=part["solid_angle"],
                    x=labels[0][i]["rule"]["x"],
                    longitude=phi,
                    piola=piola,
                    error=error,
                )
                store = np.lib.format.open_memmap(
                    path, mode="w+", shape=(free.shape[1], 2, grid.size)
                )
            else:
                store = np.load(path, mmap_mode="r+")
            store[take] = current.transpose(2, 0, 1)
            del store
        print(start, B.peak_mib())


def profiles(region, degree):
    """Select edge values and the slopes supported on one region."""
    if region == "belt":
        return np.arange(degree + 1)
    start = {"south": degree + 1, "north": 2 * degree + 1}[region]
    return np.r_[0:2, start : start + degree]


def integrate(
    base,
    folder,
    degree,
    i,
    cap_splines=0,
    maximum_order=ORDER,
    magnetic_degree=S.N,
    *,
    balance="load-12-48.npz",
    piece=0,
    pieces=1,
):
    """Keep all aligned currents but only local interior streams."""
    region = ("south", "belt", "belt", "north")[i]
    if not 0 <= piece < pieces or (pieces > 1 and not magnetic_degree):
        raise ValueError("Split a magnetic projection into consecutive pieces.")
    with np.load(base / balance) as data:
        # Regional sheets contribute only the rotated harmonics.
        # The aligned current is carried unchanged outside this sum.
        free = np.empty((0, len(data["net"]) - 1))
    with np.load(folder / f"sheet-{i}.npz") as data:
        grid = SphericalGrid(theta=data["theta"], phi=data["phi"])
        part = dict(grid=grid, solid_angle=data["solid_angle"], field=data["field"])
        x = data["x"]
        if "current" in data:
            current = data["current"]
        else:
            current = folder / f"part-{i}.npy"
        modes = I.stream_modes(
            x, np.full(x.size, region == "belt"), degree, cap_splines=cap_splines
        )
        chart = current, modes, data["piola"], data["longitude"], data["error"]
    output = folder / ("half.npz" if i == 1 else f"{region}.npz")
    initial = None
    if piece or i == 2:
        with np.load(output if piece else folder / "half.npz") as first:
            if not piece and int(first.get("completed", 1)) != int(first.get("pieces", 1)):
                raise ValueError("Complete the first half of the belt first.")
            if piece and (int(first["completed"]) != piece or int(first["pieces"]) != pieces):
                raise ValueError("Complete the preceding sheet integral first.")
            initial = first["D"], first["wind"], first["P"] if magnetic_degree else None
    P, work, _, wind, _ = I.sheet_integrals(
        SHBasis(magnetic_degree, magnetic_degree) if magnetic_degree else None,
        free,
        [(part, chart)],
        degree,
        maximum_order,
        profiles=profiles(region, degree),
        piece=piece,
        pieces=pieces,
        initial=initial,
    )
    del current, chart
    # The two halves of the belt share all their slopes. Both
    # caps share the edge values with the belt.
    if P is None:
        P = np.empty((0, len(work)))
    np.savez(
        output,
        completed=piece + 1,
        pieces=pieces,
        D=work,
        P=P,
        wind=wind,
        degree=degree,
        cap_splines=cap_splines,
        order=maximum_order,
    )
    print(i, len(work), B.peak_mib())


def local_columns(width, count, order=ORDER):
    """List the two edge values, then the retained interior slopes."""
    if not 2 < count <= width:
        raise ValueError("Resolve the requested slopes in the regional work.")
    row = width * np.arange(2 * order + 1)[:, None]
    edge = (row + np.arange(2)).ravel()[1:] - 1
    slopes = (row + np.arange(2, count)).ravel() - 1
    return edge, slopes


def slope_response(lower, rhs, wind):
    """Solve local Ohm's law for stream slopes and both wind phases.

    The two arrays are workspaces. The last two columns of rhs
    are reserved for the real and imaginary wind components.
    """
    scale = np.sqrt(lower.diagonal())
    lower /= scale[:, None]
    lower /= scale
    rhs[:, -2:] = np.column_stack((wind.real, wind.imag))
    rhs /= scale[:, None]
    solution = solve(lower, rhs, overwrite_a=True, overwrite_b=True)
    np.divide(solution, scale[:, None], out=rhs)
    return rhs[:, :-2], rhs[:, -2] + 1j * rhs[:, -1]


def eliminate(D, wind, shared):
    """Eliminate the interior coordinates of a mixed work matrix.

    The last variables of D have no associated magnetic flux.
    Return the reduced work and forcing and the affine lift of
    these eliminated variables. Keep the Hall part in both blocks.
    """
    lower = np.array(D[shared:, shared:], order="F")
    rhs = np.empty((len(lower), shared + 2), order="F")
    np.negative(D[shared:, :shared], out=rhs[:, :shared])
    X, offset = slope_response(lower, rhs, wind[shared:])
    del rhs, lower
    cross = D[:shared, shared:]
    reduced = cross @ X
    reduced += D[:shared, :shared]
    # Keep the block of real Hall and Pedersen terms real when
    # applying it to the two phases of a wind.
    response = cross @ offset.real + 1j * (cross @ offset.imag)
    return reduced, wind[:shared] - response, X, offset


def region_work(folder, region, degree, order, *, items=ITEMS):
    """Form the local current equations with a common multiplier.

    The multiplier is the magnetic voltage conjugate to the
    projected lower current. Its test imposes -P y + p = 0 after
    summing over regions. The interior slopes are last.
    """
    with np.load(folder / f"{region}.npz") as data:
        if int(data.get("completed", 1)) != int(data.get("pieces", 1)):
            raise ValueError("The sheet integral is incomplete.")
        maximum = int(data["degree"])
        if order > int(data.get("order", ORDER)):
            raise ValueError("Assemble the requested lower longitude order first.")
        width = len(profiles(region, maximum))
        edge, slopes = local_columns(width, len(profiles(region, degree)), order)
        n = len(items) - 1
        fixed = np.r_[:n, n + edge]
        local = n + slopes
        P, force, D = data["P"], data["wind"], data["D"]
    # Eliminate the slopes before allocating the mixed matrix.
    # For fixed currents u and voltage v their equation is
    # D_ll s = f_l - D_lu u - P_l.T v.
    shared = len(fixed)
    h = shared + len(P)
    lower = np.empty((len(local), len(local)), order="F")
    rhs = np.empty((len(local), h + 2), order="F")
    for start in range(0, len(local), 128):
        block = slice(start, start + 128)
        rows = local[block]
        lower[block] = D[np.ix_(rows, local)]
        rhs[block, :shared] = -D[np.ix_(rows, fixed)]
        rhs[block, shared:h] = -P[:, rows].T
    X, offset = slope_response(lower, rhs, force[local])
    del lower, rhs
    # Use the other Hall coupling for the back reaction. Voltage
    # rows test the negative projection of the entire current.
    mixed = np.empty((h, h))
    wind = np.empty(h, complex)
    for start in range(0, shared, 128):
        block = slice(start, min(start + 128, shared))
        rows = fixed[block]
        coupling = D[np.ix_(rows, local)]
        mixed[block] = coupling @ X
        mixed[block, :shared] += D[np.ix_(rows, fixed)]
        mixed[block, shared:] += P[:, rows].T
        wind[block] = force[rows] - coupling @ offset
    del D
    mixed[shared:] = -P[:, local] @ X
    mixed[shared:, :shared] -= P[:, fixed]
    wind[shared:] = P[:, local] @ offset
    return mixed, wind, X, offset


def lower_equations(mixed, forcing, n, nm):
    """Eliminate edge values and the multiplier at fixed (a,p).

    a are free aligned currents and p are the *total* rotated
    magnetic coefficients on the ionosphere. The last nm rows
    specify the projection. The negative multiplier is the lower
    work in the p rows, with the sign fixed by virtual work.
    """
    rhs = np.zeros((len(mixed) - n, n + nm + 2))
    rhs[:, :n] = -mixed[n:, :n]
    rhs[-nm:, n : n + nm] = -np.eye(nm)
    rhs[:, -2:] = np.column_stack((forcing[n:].real, forcing[n:].imag))
    scale = np.sqrt(mixed.diagonal()[n:])
    if not np.all(scale > 0):
        raise ValueError("Positive work and full lower projection are required.")
    lifted = solve(mixed[n:, n:] / np.outer(scale, scale), rhs / scale[:, None]) / scale[:, None]
    X = lifted[:, :-2]
    offset = lifted[:, -2] + 1j * lifted[:, -1]
    D = np.vstack((mixed[:n, n:] @ X, -X[-nm:]))
    D[:n, :n] += mixed[:n, :n]
    f = np.r_[forcing[:n] - mixed[:n, n:] @ offset, offset[-nm:]]
    return D, f, X, offset


def magnetic(base, magnetic_degree=S.N):
    """Use the magnetic coordinates of the order-twelve jump."""
    nf = len(ITEMS)
    load_file = base / "load-12-48.npz"
    _, net, _, _, _, upper, H, inner, outer, _ = I.magnetic_terms(
        base, magnetic_degree, np.arange(nf), load_file
    )
    free = S.balanced(net)
    Q = block_diag(free, np.eye(len(H) - nf))
    return Q, Q.T @ H @ Q, free.T @ upper @ free, Q.T @ inner, Q.T @ outer


def regional_power(folder, destination, x, z, upper, order, regions):
    """Recover each lower current and check the periodic work in MW.

    Use the uncondensed sheet forms for both complex wind phases.
    The magnetic projection must reproduce the lower magnetic state.
    """
    n = len(ITEMS) - 1
    h = n + 2 * (2 * order + 1) - 1
    degree = max(d for _, d in regions)
    width = 1 + 3 * degree
    stream = np.zeros((width * (2 * order + 1) - 1, 2), complex)
    edge, _ = local_columns(width, width, order)
    stream[edge] = z[n:h]
    projection = np.zeros_like(x[n:])
    received = np.zeros(2)
    heat = []
    phase = width * np.arange(2 * order + 1)[:, None]
    for region, d in regions:
        with np.load(destination / f"{region}.npz") as data:
            slopes = data["X"] @ z + data["offset"][:, None]
        count = len(profiles(region, d)) - 2
        index = profiles(region, degree)[2 : 2 + count]
        stream[(phase + index).ravel() - 1] = slopes
        with np.load(folder / f"{region}.npz") as data:
            size = len(profiles(region, int(data["degree"])))
            edge_ids, local = local_columns(size, count + 2, order)
            y = np.zeros((len(data["wind"]), 2), complex)
            y[np.r_[:n, n + edge_ids, n + local]] = np.vstack((z[:h], slopes))
            projection += data["P"] @ y
            received += (data["wind"].conj() @ y).real
            # Keep the real work matrix real for both wind phases.
            W = data["D"]
            heat.append(0.5e-6 * (C.power(y.real, W) + C.power(y.imag, W)))
            del W
    load = 0.5e-6 * C.power(x[:n], upper)
    balance = abs((sum(heat) + load) / (0.5e-6 * received) - 1)
    projected = C.norm(projection - x[n:]) / C.norm(x[n:])
    return stream, heat, load, balance, projected


def winds(base, folder, cap, belt, order=ORDER):
    """Solve the same two winds after regional static condensation."""
    name = f"c{cap}b{belt}k{order}"
    destination = folder / name
    destination.mkdir()
    n = len(ITEMS) - 1
    nm = S.N * (S.N + 2)
    h = n + 2 * (2 * order + 1) - 1
    mixed = np.zeros((h + nm, h + nm))
    forcing = np.zeros(h + nm, complex)
    with np.load(folder / "south.npz") as data:
        cap_splines = int(data.get("cap_splines", 0))
    if cap_splines and cap_splines != cap:
        raise ValueError("Assemble the chosen spline space before solving.")
    regions = [("south", cap), ("belt", belt), ("north", cap)]
    for region, degree in regions:
        work, rhs, X, offset = region_work(folder, region, degree, order)
        mixed += work
        forcing += rhs
        np.savez(destination / region, X=X, offset=offset)
        del work, rhs, X, offset
    D, f, X, offset = lower_equations(mixed, forcing, n, nm)
    Q, H, upper, _, _ = magnetic(base)
    D[:n, :n] += upper
    scale = np.sqrt(D.diagonal())
    states = []
    for omega in R.OMEGA:
        matrix = (D + 1j * omega * H) / np.outer(scale, scale)
        states.append(solve(matrix, f / scale) / scale)
    x = np.column_stack(states)
    field = Q @ x
    del matrix
    z = np.vstack((x[:n], X @ x + offset[:, None]))
    multiplier = z[h:]
    rate = 1j * R.OMEGA * (H @ x)
    error = C.norm(multiplier - rate[n:]) / C.norm(rate[n:])
    stream, heat, load, balance, projected = regional_power(
        folder, destination, x, z, upper, order, regions
    )
    if max(np.max(error), np.max(balance), np.max(projected)) > 1e-8:
        raise ArithmeticError("The reconstructed state violates work or linkage.")
    report = dict(
        aligned=ALIGNED,
        lower=order,
        load=S.LOAD,
        degree=S.DEGREE,
        cap_slopes=cap,
        belt_slopes=belt,
        cap_splines=cap_splines,
        closed_MW=heat[1].tolist(),
        sheet_MW=sum(heat).tolist(),
        load_MW=load.tolist(),
        balance=balance.tolist(),
        projection=projected.tolist(),
        multiplier=error.tolist(),
        energy_MJ=(0.25e-6 * C.power(x, H)).tolist(),
        currents=n + (2 * order + 1) * (1 + 2 * cap + belt) - 1,
        linkage=len(H),
    )
    print(name, report["closed_MW"], report["balance"], B.peak_mib())
    np.savez(destination / "currents", stream=stream, field=field)
    np.savez(destination / "reduced", D=D, f=f, X=X, offset=offset)
    (destination / "wind.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    stage, directory, parent, *args = sys.argv[1:]
    root = Path(directory)
    base = Path(parent) / "high" / "r24"
    if stage == "geometry":
        geometry(base, root / args[0], *map(int, args[1:]))
    elif stage == "integrate":
        integrate(base, root / args[0], *map(int, args[1:]))
    elif stage == "winds":
        winds(base, root / args[0], *map(int, args[1:]))
    else:
        raise ValueError(stage)
