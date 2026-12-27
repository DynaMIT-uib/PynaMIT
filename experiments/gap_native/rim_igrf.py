"""Measure one-sided fields for travelling winds in the 2020 IGRF.

Keep native radial shells in separate files. Integrate the toroidal
and poloidal currents on independent longitude rules. Use the same
item order on all shells and enforce the one net-flux condition
only on assembling the complete circuit.
"""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_trace as T
from experiments.gap_native import current_convergence as C
from experiments.gap_native import operators as O
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import row_work
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import peak_mib
from experiments.gap_native.production_magnetic import toroidal_pairing
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import _load_integrals, gap_grazing_gradient
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def sheet_factor(field, columns):
    """Return the reference-normalized flux per apex height at R_M."""
    longitude = np.arange(columns) * 360.0 / columns
    _, flux = A.apex_surface(field, np.full(columns, RM), longitude)
    return flux / (O.BE * O.RE**3 / RM**2)


def radial_panels(degree, count):
    """Split the first radial interval in crossing cosine.

    The current of a cap row contains 1/sqrt(sigma² + z²
    - sigma² z²) and the line term contains 1/sigma. Integrate
    in sigma with dr = -2 R_M sigma d sigma. The inner panels
    retain the nodes of the original magnetic rule.
    """
    base = G.gap_radial_rule(RI, RM, degree, nodes_per_piece=count)
    edges = np.r_[0.0, 0.0004, 0.003, 0.02, 0.1, base["edges"][1:]]
    if not np.all(np.diff(edges) > 0):
        raise ValueError("The first magnetic panel is too narrow.")
    nodes, w = np.polynomial.legendre.leggauss(count)
    scale = (np.diff(edges) / 2)[:, None]
    sigma = edges[:-1, None] + scale * (1 + nodes)
    dr = 2 * RM * sigma * scale
    weight = (dr * w).ravel()
    above = np.tril(np.broadcast_to(weight, (weight.size, weight.size))).copy()
    for j, row in enumerate(dr):
        take = slice(count * j, count * (j + 1))
        above[take, take] = G.cumulative_matrix(count) * row
    return dict(
        radius=RM * (1 - sigma.ravel() ** 2), weight=weight, above=above, below=weight - above
    )


def shells(
    folder,
    stage,
    n,
    order,
    cap,
    closed,
    radial,
    rows,
    band,
    columns,
    batch,
    weighted=0,
    *,
    slope=1,
    panels=False,
):
    """Project the current in each spherical shell from the apex."""
    field, reference = fields(fixed_igrf=True)
    rule = (
        radial_panels(n, radial)
        if panels
        else G.gap_radial_rule(RI, RM, n, nodes_per_piece=radial)
    )
    basis = SHBasis(n, n)
    items = gap_current_items(order, closed, cap)
    folder.mkdir(exist_ok=True)
    ids = [i for i in range(len(rule["radius"])) if not (folder / f"{stage}-{i}.npy").exists()][
        :batch
    ]
    if not ids:
        print(stage, "complete")
        return
    radii = rule["radius"][ids]
    start = perf_counter()
    active = items if stage == "tor" else items[:1]
    caps = A.shell_rows(field, RM, 1, rows, columns, radii, rim=True, slope=slope)
    stream = A.quadratures(field, active, RI, RM, radii, rows, band, columns, cap_rows=caps)
    if stage == "tor":
        base = A.reference_caps(reference, items[:1], RI, RM, rows, columns, slope)
    for i, r, (parts, sheets) in zip(ids, radii, stream, strict=True):
        if weighted:
            for sheet in sheets:
                key = "current" if stage == "tor" else "line_weight"
                sheet[key] = sheet[key] * sheet_factor(field, columns)
        if stage == "tor":
            ref = G.gap_shell_quadrature(reference, items[:1], RI, RM, r, base, band)
            value = MU0 * rule["weight"][i] * toroidal_pairing(parts, sheets, ref, r)
        else:
            value = C.source(field, items, basis, r, parts, sheets, columns, slope=slope)
        if not np.isfinite(value).all():
            raise ArithmeticError("Non-finite shell work.")
        np.save(folder / f"{stage}-{i}.npy", value)
        del value, parts, sheets
        print(stage, i, round(perf_counter() - start, 2), round(peak_mib(), 1))
        if peak_mib() > 480:
            break
        start = perf_counter()


def magnetic(
    folder, n, order, cap, closed, radial, first=1, last=None, *, toroidal=None, panels=False
):
    """Integrate FAC magnetic work and the two poloidal traces."""
    size = len(gap_current_items(order, closed, cap))
    rule = (
        radial_panels(n, radial)
        if panels
        else G.gap_radial_rule(RI, RM, n, nodes_per_piece=radial)
    )
    integrate_sources(folder, n, size, rule, first, last, toroidal=toroidal)


def integrate_sources(folder, n, size, rule, first=1, last=None, *, toroidal=None, source_min=1):
    """Pair stored shell sources on a specified radial rule."""
    basis = SHBasis(n, n)
    degree = basis.n
    norms = 4 * np.pi / (2 * degree + 1)
    shells = len(rule["radius"])
    last = n if last is None else last
    if not 1 <= source_min <= first <= last <= n:
        raise ValueError("Invalid degree range.")
    # Extension runs store only the new harmonics, in basis order.
    columns = np.cumsum(degree >= source_min) - 1
    if first == 1:
        H = np.zeros((size, size)) if toroidal is None else np.load(toroidal)
        inner = np.zeros((size, len(degree)))
        outer = np.zeros_like(inner)
        if toroidal is None:
            for i in range(shells):
                H += np.load(folder / f"tor-{i}.npy")
        np.save(folder / "toroidal", H)
    else:
        H = np.load(folder / f"magnetic-{first - 1}.npy")
        with np.load(folder / f"traces-{first - 1}.npz") as data:
            inner, outer = data["inner"], data["outer"]
    # The two Green integrals retain several shell arrays per
    # mode. Target 6 MiB per array for large panels.
    batch = min(16, max(1, (6 * 2**17) // (size * shells)))
    for k in range(first, last + 1):
        modes = np.flatnonzero(degree == k)
        for start in range(0, len(modes), batch):
            j = modes[start : start + batch]
            sample = columns[j]
            source = np.empty((shells, size, len(j)))
            for i in range(shells):
                source[i] = np.load(folder / f"source-{i}.npy", mmap_mode="r")[:, sample]
            work, inner[:, j], outer[:, j] = G.gap_poloidal_terms(
                source, k, norms[j], RI, RM, rule
            )
            H += work
            del source, work
        if k in (6, 12, 16, 20, 24, 32, last):
            np.save(folder / f"magnetic-{k}", H)
    np.savez(folder / ("traces" if last == n else f"traces-{last}"), inner=inner, outer=outer)


def closure(folder, order, cap, closed, rows, band, columns, weighted=0):
    """Reconstruct the lower FAC closures in blocks of circuits."""
    field, reference = fields(fixed_igrf=True)
    items = gap_current_items(order, closed, cap)
    parts, sheets = next(A.quadratures(field, items, RI, RM, [RI], rows, band, columns))
    base = G.gap_cap_footprints(reference, items[:1], RI, RM, rows, columns)
    ref = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, base, band)
    if weighted:
        for sheet in sheets:
            sheet["current"] *= sheet_factor(field, columns)
    x, q = G._shell_points(parts, sheets, RI)
    u, _ = G._shell_points(*ref, RI)
    potential = row_work.correction(x, u, q, columns)
    del q
    area = RI**2 * np.concatenate([p["solid_angle"].ravel() for p in parts])
    field = np.hstack([p["field"].reshape(3, -1) for p in parts])
    theta = np.concatenate([p["grid"].theta for p in parts])
    phi = np.concatenate([p["grid"].phi for p in parts])
    belt = np.repeat([False, True, True, False], [p["grid"].size for p in parts])
    np.savez(folder / "nodes", field=field, area=area, theta=theta, phi=phi, belt=belt)
    path = folder / "current.npy"
    store = np.lib.format.open_memmap(path, "w+", float, (len(items), 2, len(area)))
    del store
    for i in range(0, len(items), 24):
        take = slice(i, i + 24)
        local = [dict(p, jr=p["jr"][take]) for p in parts]
        rim = [dict(p, current=p["current"][take]) for p in sheets]
        K = G.gap_closure_sheet_by_subtraction(
            local, rim, *ref, RI, "inner", correction=potential[:, take]
        )
        store = np.load(path, mmap_mode="r+")
        store[take] = np.concatenate([v.reshape(2, v.shape[1], -1) for v in K], axis=2).transpose(
            1, 0, 2
        )
        del K, store
    print("closure", len(area), peak_mib())


def ground(folder, n):
    """Compute work and forcing on both footprint regions."""
    basis = SHBasis(n, n)
    with np.load(folder / "nodes.npz") as d:
        area, belt, B = d["area"], d["belt"], d["field"]
        grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
    currents = dict(field=B, grid=grid, area=area, current=np.empty((2, 0, len(area))))
    model = dict(
        currents=currents,
        order=1,
        latitude=90 - grid.theta,
        longitude=np.deg2rad(grid.phi),
        Q=np.empty((0, 0)),
    )
    electric, _ = O.neutral_wind(model, 100)
    unit = B / np.linalg.norm(B, axis=0)
    R = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
    path = folder / "current.npy"
    size = np.load(path, mmap_mode="r").shape[0] + len(basis.n)
    D = np.zeros((2, size, size))
    wind = np.zeros(size, complex)
    for rows, equivalent in W.sheet_blocks(basis, grid, batch=256):
        fac = np.load(path, mmap_mode="r")[:, :, rows].transpose(1, 2, 0).copy()
        current = np.concatenate((fac, equivalent), axis=2)
        weighted = current * area[None, rows, None]
        E = np.einsum("abp,bpj->apj", R[:, :, rows], current)
        wind += np.einsum("api,ap->i", weighted, -electric[:, rows])
        for i in (0, 1):
            keep = belt[rows] == i
            if np.any(keep):
                D[i] += weighted[:, keep].reshape(-1, size).T @ E[:, keep].reshape(-1, size)
    np.savez(folder / f"ground-{n}", ion=D.sum(axis=0), closed=D[1], wind=wind)


def upper(
    folder,
    n,
    order,
    cap,
    closed,
    rows,
    columns,
    load_order,
    size,
    weighted=0,
    *,
    nested=False,
    items=None,
):
    """Compute the weak load, its rotation and the stream source."""
    import gc

    field, _ = fields(fixed_igrf=True)
    if items is None:
        items = gap_current_items(order, closed, cap)
    basis = SHBasis(n, n)
    prefix = "signed" if nested else "top"
    path = folder / f"{prefix}-{rows}-{columns}.npz"
    if not path.exists():
        top = A.upper_crossings(field, items, RI, RM, rows, columns)
        if weighted:
            top["sheet_current"] *= np.tile(sheet_factor(field, columns), 2)
        if nested:
            top["gradient_map"] = gap_grazing_gradient(top, columns)
        grid = top.pop("grid")
        del top["sheet_grid"]
        np.savez(path, theta=grid.theta, phi=grid.phi, **top)
        if nested:
            return
    else:
        with np.load(path) as d:
            top = dict(d)
        grid = SphericalGrid(theta=top["theta"], phi=top["phi"])
    area = top["area"]
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    net = top["jr"] @ area + top["sheet_current"] @ top["sheet_weight"]
    # A large nested rule can resume the same row sum in a new
    # guarded worker. Preserve the monopole until the last batch.
    partial = folder / "partial.npz"
    start = 0
    if nested and partial.exists():
        with np.load(partial) as saved:
            start = int(saved["start"])
            K, J, magnetic, flux, weight, mean = [
                saved[key] for key in ("K", "J", "magnetic", "flux", "weight", "mean")
            ]
        grid = SphericalGrid(theta=grid.theta[start:], phi=grid.phi[start:])
    batch = 96
    for block, tests in W.sheet_blocks(basis, grid, batch=batch, scalar=True):
        take = slice(block.start + start, block.stop + start)
        values, rim, work, moments = _load_integrals(
            top, take, density[take], load_order, size, None, -tests[:2]
        )
        if take.start == 0:
            K = np.zeros_like(work)
            J = (rim * top["sheet_weight"]) @ top["sheet_current"].T
            weight = np.zeros(len(K))
            magnetic = np.zeros_like(moments)
            flux = np.zeros_like(moments)
            mean = np.zeros(len(basis.n))
        K += work
        magnetic += moments
        source = values * area[take]
        J += source @ top["jr"][:, take].T
        weight += source.sum(axis=1)
        flux += source @ tests[2]
        mean += area[take] @ tests[2]
        del moments, work, values, source
        if take.start % (3 * batch) == 0:
            gc.collect()
        if nested and take.stop < len(area) and peak_mib() >= 410:
            np.savez(
                partial,
                start=take.stop,
                K=K,
                J=J,
                magnetic=magnetic,
                flux=flux,
                weight=weight,
                mean=mean,
            )
            print("Integrated upper rows through", take.stop)
            return
    K = (K + K.T) / 2
    J -= np.outer(weight / area.sum(), net)
    flux -= np.outer(weight / area.sum(), mean)
    if nested:
        np.savez(folder / "surface", K=K, J=J, magnetic=magnetic, flux=flux, net=net)
        return
    factor = cho_factor(K)
    phi = cho_solve(factor, J)
    upper = J.T @ phi
    moment = phi.T @ magnetic
    print("load", K.shape, "flux monopole", np.max(abs(mean / area.sum())), peak_mib())
    np.savez(
        folder / f"load-{size}-{load_order}-{rows}-{columns}",
        K=K,
        phi=phi,
        work=(upper + upper.T) / 2,
        moment=moment,
        net=net,
        flux=flux,
    )


def localized(items, net, cut, collar):
    """Refine only the cap currents close to the grazing curve.

    Use the same test on the polynomial part as for the dipole.
    Remove the net current after forming all new combinations.
    """
    from pynamit.simulation.electrodynamics.gap_currents import current_free_basis

    cap = max(k for kind, k, _, _ in items if kind == "north")
    modes, vectors = R.rim_modes(cut, cap, collar)
    identity = np.eye(len(items))
    columns = [
        identity[:, i]
        for i, (name, j, _, _) in enumerate(items)
        if name not in ("north", "south") or j <= cut
    ]
    groups = sorted(
        {(name, m, phase) for name, _, m, phase in items if name in ("north", "south")}
    )
    for name, m, phase in groups:
        rows = [items.index((name, k, m, phase)) for k in modes]
        for vector in vectors.T:
            column = np.zeros(len(items))
            column[rows] = vector
            columns.append(column)
    Q = np.column_stack(columns)
    return Q @ current_free_basis(net @ Q)


def solve(
    folder, n, order, cap, closed, size, load_order, rows, columns, magnetic, lower, refine=0
):
    """Eliminate the lower rotational currents for both wind senses.

    At fixed magnetic and equivalent degrees this Schur complement
    is common to every nested aligned-current space. Conjugating
    the westward equation gives one positive-frequency solve with
    two right-hand sides. Save the original phasor convention.
    """
    from scipy.linalg import lu_factor, lu_solve

    if not 0 < lower <= magnetic <= n:
        raise ValueError("Require positive, resolved lower and magnetic degrees.")
    name = f"{size}-{load_order}-{rows}-{columns}"
    basis = SHBasis(n, n)
    items = gap_current_items(order, closed, cap)
    nf = len(items)
    degree = basis.n
    norm = 4 * np.pi / (2 * degree + 1)
    k = np.flatnonzero(degree <= lower)
    keep = degree <= magnetic
    with np.load(folder / f"load-{name}.npz") as data:
        net = data["net"]
        load = data["work"]
        potential = data["phi"]
        sheet = data["moment"] * keep
        stream = cho_solve(cho_factor(data["K"]), data["flux"]) / T.IMPEDANCE**2
    with np.load(folder / "traces.npz") as source:
        outer = source["outer"] * keep
        inner = source["inner"][:, k]
    added, delta = G.gap_upper_sheet_work(degree, norm, outer, sheet, RM)
    fac_energy = np.load(folder / f"magnetic-{magnetic}.npy") + added
    outer += delta
    del delta, added
    # A unit equivalent current produces a regular interior field
    # and a decaying exterior field. Include both mutual terms.
    ell = degree[k]
    weight = RI**2 * norm[k] * ell * (ell + 1)
    low = MU0 * RI / (2 * ell + 1)
    high = low * (RI / RM) ** (ell + 1)
    mutual = inner * weight + sheet[:, k] * (RM**2 * high)
    del sheet, inner
    with np.load(folder / f"ground-{n}.npz") as source:
        ion = source["ion"]
        wind = source["wind"]
    frequency = 1j * R.OMEGA[0]
    forcing = np.column_stack((wind, wind.conj()))
    bottom = nf + k
    diagonal = np.arange(len(k))
    impedance = np.array(ion[np.ix_(bottom, bottom)], dtype=complex, order="F")
    impedance[diagonal, diagonal] += frequency * (low * weight)
    lu = lu_factor(impedance, overwrite_a=True)
    driven = lu_solve(lu, forcing[bottom])
    response = lu_solve(lu, ion[bottom, :nf] + frequency * mutual.T)
    coupling = ion[:nf, bottom] + frequency * mutual
    Z = ion[:nf, :nf] + load + frequency * fac_energy - coupling @ response
    rhs = forcing[:nf] - coupling @ driven
    del lu, impedance, coupling, forcing, mutual
    with np.load(folder / f"ground-{n}.npz") as data:
        band = data["closed"]
    cases = {(order, cap, closed, 0)}
    if refine:
        cases.update(
            (order, p, closed, 0)
            for p in (8, 10, 12, 15, 18, 20, 22, 24, 26, 28, 30, 32)
            if p < cap
        )
        cases.update((m, cap, closed, 0) for m in range(1, order))
        cases.update((order, cap, c, 0) for c in (6, 10, 12, 16, 20) if c < closed)
        cases.update((order, 12, closed, width) for width in (5, 15, 30))
    states = []
    for m, p, c, width in sorted(cases):
        if width:
            Q = localized(items, net, p, width / 100)
        else:
            active, free = C.subspace(net, m, p, c, available=items)
            Q = np.zeros((nf, free.shape[1]))
            Q[active] = free
        scale = np.sqrt(np.sum(Q * (fac_energy @ Q), axis=0))
        Q /= scale
        fac = Q @ np.linalg.solve(Q.T @ Z @ Q, Q.T @ rhs)
        error = np.linalg.norm(Q.T @ (Z @ fac - rhs), axis=0) / np.linalg.norm(Q.T @ rhs, axis=0)
        y = np.zeros((len(ion), 2), complex)
        y[:nf] = fac
        y[bottom] = driven - response @ fac
        y[:, 1] = y[:, 1].conj()
        fac = y[:nf]
        field = outer.T @ fac
        field[k] += high[:, None] * y[bottom]
        phi = potential @ fac
        rate = (degree * (degree + 1) / RM)[:, None] * field * (1j * R.OMEGA)
        psi = -(stream @ rate)
        loss = 0.5e-6 * (y.conj() * (ion @ y)).sum(axis=0).real
        belt = 0.5e-6 * (y.conj() * (band @ y)).sum(axis=0).real
        supply = 0.5e-6 * (y.conj() * wind[:, None]).sum(axis=0).real
        upper = 0.5e-6 * (fac.conj() * (load @ fac)).sum(axis=0).real
        power = np.column_stack((belt, loss - belt, upper, supply))
        balance = np.max(abs((loss + upper - supply) / supply))
        case = (magnetic, lower, m, p, c, width)
        if max(balance, max(error)) > 1e-8:
            raise ArithmeticError("Resolve the linear system and power balance.")
        states.append((case, y, phi, psi, field, power, max(error), balance))
    print(name, case, np.round(belt, 4), peak_mib())
    keys = "case y phi psi outer power residual error".split()
    result = dict(zip(keys, map(np.array, zip(*states, strict=True)), strict=True))
    np.savez(folder / f"wind-{name}-{magnetic}-{lower}", **result)


def gather(folder, size, order, rows, columns, levels):
    """Collect explicitly requested (magnetic, lower) pairs."""
    key = f"{size}-{order}-{rows}-{columns}"
    runs = []
    for magnetic, lower in levels:
        with np.load(folder / f"wind-{key}-{magnetic}-{lower}.npz") as data:
            runs.append(dict(data))
    full = {name: np.concatenate([x[name] for x in runs]) for name in runs[0]}
    np.savez(folder / f"states-{key}", **full)


def traces(folder, size, order, rows, columns):
    """Reconstruct the radial limits directly and by conservation.

    For the independent estimate, integrate div Q = j with a
    smooth cap window. Here Q = K + J G psi. The second term has
    zero divergence. Its flux is an independent check on the
    convergence of the two contributions to the radial field.
    """
    key = f"{size}-{order}-{rows}-{columns}"
    with np.load(folder / f"top-{rows}-{columns}.npz") as d:
        top = dict(d)
    with np.load(folder / f"states-{key}.npz") as d:
        cases = d["case"]
        power = d["power"]
        fac = np.vstack(d["y"].transpose(0, 2, 1))[:, : len(top["jr"])]
        coefficients = np.vstack(
            (np.vstack(d["phi"].transpose(0, 2, 1)), np.vstack(d["psi"].transpose(0, 2, 1)))
        )
    values = radial_limits(top, fac, coefficients, size, order, rows, columns)
    terms = values["terms"]
    strength = rms(terms.sum(axis=1)).reshape(len(cases), 2, 2)
    error = np.max(rms(values["other"] - terms[:, :, None]), axis=(1, 2, 3))
    for case, a, e in zip(cases, strength, error.reshape(-1, 2), strict=True):
        print(*case, *np.round(a.ravel(), 5), *np.round(e, 5))
    np.savez(folder / f"limits-{key}.npz", cases=cases, power=power, **values)


def radial_limits(top, fac, coefficients, size, order, rows, columns):
    """Recover both terms from potential derivatives and current flux.

    Pass one row per wind in fac, with columns matching top.
    Stack the potential rows above the stream rows in coefficients.
    """
    from experiments.gap_native.grazing_overlap import potential_derivative

    tau = top["tau"]
    s = np.sqrt(1 - tau**2)
    b = top["field"] / np.linalg.norm(top["field"], axis=0)
    g = top["gradient_map"]
    jac = RM**2 / abs(g[0, 0] * g[1, 1] - g[0, 1] * g[1, 0])
    factor = -jac * s / RM
    count = len(fac)
    step = rows * columns
    edge_rows = 5
    near = slice(step - edge_rows * columns, step + edge_rows * columns)
    nodes = tau[step::columns][:edge_rows]
    weights = np.linalg.solve(
        np.vander(nodes / nodes[-1], increasing=True).T, np.eye(edge_rows)[0]
    )

    def edge(values):
        rings = values.reshape(*values.shape[:-1], 2, edge_rows, columns)
        return np.stack((weights @ rings[..., 0, ::-1, :], weights @ rings[..., 1, :, :]), axis=-2)

    def field(direction):
        values = potential_derivative(
            tau[near], top["branch"][near], top["longitude"][near], direction[:, near], order, size
        )
        return coefficients.real @ values.T + 1j * (coefficients.imag @ values.T)

    south, east = map(field, g)
    E = np.stack((south[:count], east[:count]))
    stream = np.stack((south[count:], east[count:]))
    _, radial, load, loop = T.total_field(b[:, None, near], E, stream)
    scale = -1e3 * T.IMPEDANCE * np.sign(b[0, near])
    direct = edge(1e3 * radial)
    circulation = edge(scale * np.sum(b[1:, None, near] * loop, axis=0))
    line = fac @ top["sheet_current"]
    line = sum(np.split(line, 2, axis=1))
    flux = edge(factor[near] * np.sum(g[:, 0, None, near] * (load + loop), axis=0))
    jump = flux[:, 1] - flux[:, 0] - line
    geometry = edge(factor[near] * np.sum(g[:, 0, near] * b[1:, near], axis=0))
    convert = -1e3 * T.IMPEDANCE * np.sign(edge(b[0, near] / tau[near])) / geometry
    source = fac.real @ top["jr"] + 1j * (fac.imag @ top["jr"])
    w = np.polynomial.legendre.leggauss(rows)[1] / 2
    wave = np.fft.fftfreq(columns, 1 / columns)
    direction = np.array([-1.0, 1.0])[:, None]

    def integrate(values):
        return w @ values.reshape(2, rows, columns)

    def independent(phi, psi, j):
        E = T.passive_field(top, phi, order, size)
        F = T.passive_field(top, psi, order, size)
        _, radial, K, L = T.total_field(b, E, F)
        estimates = []
        for current, divergence in ((K, j), (L, 0)):
            fu = factor * (g[:, 0] * current).sum(axis=0)
            fv = jac / (RM * s) * (g[:, 1] * current).sum(axis=0)
            values = []
            for p in (3, 8, 16):
                window = (1 - tau) ** p
                derivative = -p * (1 - tau) ** (p - 1)
                longitude = np.fft.ifft(1j * wave * np.fft.fft(integrate(window * fv)))
                flux = -direction * (integrate(window * jac * divergence) - longitude) - integrate(
                    derivative * fu
                )
                values.append(convert * flux)
            estimates.append(values)
        return estimates, edge(radial[near]) * 1e3

    alternative, fit = zip(
        *(
            independent(phi, psi, j)
            for phi, psi, j in zip(coefficients[:count], coefficients[count:], source, strict=True)
        ),
        strict=True,
    )
    terms = np.stack((direct - circulation, circulation), axis=1)
    return dict(
        terms=terms,
        flux=flux,
        line=line,
        jump=jump,
        fit=np.asarray(fit),
        other=np.asarray(alternative),
    )


def rms(x):
    """Return the rms over magnetic label longitude."""
    return np.sqrt(np.mean(abs(x) ** 2, axis=-1))


def summarize(folder, key):
    """Compare signed complex fields at equal label longitudes."""
    with np.load(folder / f"states-{key}.npz") as d:
        residual, balance = d["residual"], d["error"]
    with np.load(folder / f"limits-{key}.npz") as data:
        cases = data["cases"]
        power = data["power"]
        terms = data["terms"]
        flux = data["flux"]
        line = data["line"]
        charge = data["jump"]
        alternate = data["other"]
        interpolated = data["fit"]
    total = terms.sum(axis=1)
    jump = total[:, 1] - total[:, 0]
    delta = rms(terms[:, :, None] - alternate)
    scale = np.max(rms(flux), axis=-1)
    result = []
    for index, case in enumerate(cases):
        w = slice(2 * index, 2 * index + 2)
        result.append(
            dict(
                case=case.tolist(),
                power_MW=power[index].tolist(),
                amplitude_mVm=rms(total[w]).tolist(),
                jump_mVm=rms(jump[w]).tolist(),
                complex_mVm=np.stack(
                    (terms[w, :, :, 0].real, terms[w, :, :, 0].imag), axis=-1
                ).tolist(),
                term_mVm=rms(terms[w]).tolist(),
                disagreement_mVm=np.max(delta[w], axis=(2, 3)).tolist(),
                interpolation_mVm=np.max(rms(interpolated[w] - total[w]), axis=1).tolist(),
                line_rms_A_rad=rms(line[w]).tolist(),
                flux_residual=(rms(charge[w]) / scale[w]).tolist(),
                balance=float(balance[index]),
                residual=float(residual[index]),
            )
        )
    return result, terms.reshape(len(cases), 2, 2, 2, -1)


def archive(root):
    """Store both complex terms and compare with the baseline."""
    import json

    from scipy.signal import resample

    base = "44-8-64-64"
    report = dict(
        geometry="2020 IGRF, 6481.2 and 9556.8 km",
        forcing="180 s, 100 m/s, exp(i omega t - i longitude), east then west",
        label="load degree, load order, upper rows and longitudes",
        case="magnetic and lower degrees, FAC order, cap degree, closed count, local width in percent",
        axes="wind, [potential and circulation], south and north, [real and imaginary at longitude zero]",
        power="closed, caps, upper and supplied cycle mean MW",
        jump="north minus south, rms over longitude of complex amplitudes",
        error="max side and window rms for each term from independent conservation integrals",
        comparator="maximum rms over longitude across sides and terms against the full r24 state",
        profiles="n36, [wind, term, side, label longitude in 4.5 degree steps, real and imaginary]",
        runs={},
    )
    _, ref = summarize(root / "r24", base)
    for label, grid in (
        ("r24", base),
        ("w24", base),
        ("g24", base),
        ("q24", base),
        ("v24", base),
        ("r24", "44-6-64-64"),
        ("r24", "44-10-64-64"),
        ("r24", "38-8-64-64"),
        ("r24", "52-8-64-64"),
        ("r24", "44-8-64-80"),
        ("r24", "44-8-80-64"),
        ("n36", "50-8-72-80"),
    ):
        results, values = summarize(root / label, grid)
        delta = values - resample(ref[-1], values.shape[-1], axis=-1)
        changes = np.max(rms(delta), axis=(2, 3))
        for run, change in zip(results, changes, strict=True):
            run["change_mVm"] = change.tolist()
        if label == "n36":
            report["profile_mVm"] = np.stack((values[-1].real, values[-1].imag), axis=-1).tolist()
        report["runs"][f"{label}/{grid}"] = results
        summary = results[-1]
        print(
            label, grid, np.round(np.ravel(summary["amplitude_mVm"]), 6), np.round(changes[-1], 5)
        )
    (root / "rim_igrf.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, folder, *options = sys.argv[1:]
    if stage == "archive":
        archive(Path(folder))
    elif stage in ("tor", "source"):
        shells(Path(folder), stage, *map(int, options))
    elif stage == "magnetic":
        magnetic(Path(folder), *map(int, options))
    elif stage == "closure":
        closure(Path(folder), *map(int, options))
    elif stage == "ground":
        ground(Path(folder), int(options[0]))
    elif stage == "upper":
        upper(Path(folder), *map(int, options))
    elif stage == "solve":
        solve(Path(folder), *map(int, options))
    elif stage == "traces":
        levels = np.asarray(list(map(int, options[4:]))).reshape(-1, 2)
        gather(Path(folder), *map(int, options[:4]), levels)
        traces(Path(folder), *map(int, options[:4]))
    else:
        raise ValueError(stage)
