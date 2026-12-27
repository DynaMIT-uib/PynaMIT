"""Compare three lower current spaces in the travelling dipole.

Use the same magnetic cutoff, field-aligned profiles and upper load.
Project the rotational currents only for their magnetic action.
Keep their full one-sided values in Ohm's law and in sheet work.
The free stream has a continuous potential with independent slopes
on the two sides of each edge. No voltage jump is prescribed to it.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from numpy.polynomial.legendre import legint, legvander
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_trace as T
from experiments.gap_native import operators as O
from experiments.gap_native import rim_dipole as R
from experiments.gap_native.igrf_pairing import RI, RM
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_ionosphere import gap_ionosphere_currents
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

EDGE = np.sqrt(1 - RI / RM)


def cap_profiles(count):
    """Return local basis functions for df/d(tau²) on a cap."""
    degree = 7
    if count < degree + 1:
        raise ValueError("Resolve at least one complete spline interval.")
    grid = np.linspace(0, 1, count - degree + 1)
    knots = np.pad(grid, degree, mode="edge")
    return BSpline(knots, np.eye(count), degree, extrapolate=False)


def primitives(x, closed, degree, *, cap_splines=0, edge=EDGE):
    """Return f, df/dx with continuous values at both edges.

    Write the stream (A/m) as s f times cosine or sine longitude,
    s = sqrt(1-x²), x = sine latitude. On the closed belt expand
    df/dx in Legendre polynomials. On each cap expand df/d(tau²)
    in Legendre polynomials of tau or local splines. Integrate
    starting at the edge, so every free normal current is
    continuous by construction.
    """
    columns = 2 + degree - 1 + 2 * degree
    f = np.zeros((x.size, columns))
    slope = np.zeros_like(f)
    # Two independent values at the edges, linear between them.
    z = x[closed] / edge
    f[:, 1] = np.clip((x / edge + 1) / 2, 0, 1)
    f[:, 0] = 1 - f[:, 1]
    slope[closed, :2] = np.array([-1, 1]) / (2 * edge)
    modes = np.eye(degree)[:, 1:]
    f[closed, 2 : degree + 1] = legvander(z, degree) @ legint(modes, lbnd=-1)
    slope[closed, 2 : degree + 1] = legvander(z, degree - 1)[:, 1:] / edge

    # d(tau²)/dz = (1+z)/2 with z = 2 tau - 1.
    k = np.arange(degree)
    density = np.eye(degree + 1, degree) / 2
    density[k + 1, k] = (k + 1) / (4 * k + 2)
    density[k[1:] - 1, k[1:]] = k[1:] / (4 * k[1:] + 2)
    primitive = legint(density, lbnd=-1)
    for i, sign in enumerate((-1, 1)):
        cap = ~closed & (sign * x > 0)
        block = slice(1 + (i + 1) * degree, 1 + (i + 2) * degree)
        tau = np.sqrt((x[cap] ** 2 - edge**2) / (1 - edge**2))
        if cap_splines:
            if cap_splines > degree:
                raise ValueError("The free stream needs space for all cap slopes.")
            block = slice(block.start, block.start + cap_splines)
            basis = cap_profiles(cap_splines)
            # Integral of 2 tau B(tau) from the edge, by parts.
            first = basis.antiderivative()
            f[cap, block] = 2 * (tau[:, None] * first(tau) - first.antiderivative()(tau))
            slope[cap, block] = 2 * x[cap, None] / (1 - edge**2) * basis(tau)
            continue
        f[cap, block] = legvander(2 * tau - 1, degree + 1) @ primitive
        slope[cap, block] = 2 * x[cap, None] / (1 - edge**2) * legvander(2 * tau - 1, degree - 1)
    return f, slope


def free_stream(x, longitude, closed, degree, *, edge=EDGE):
    """Return the order-one currents -J grad(s f) in both phases."""
    f, slope = primitives(x, closed, degree, edge=edge)
    east = (1 - x[:, None] ** 2) * slope - x[:, None] * f
    c, s = np.cos(longitude)[:, None], np.sin(longitude)[:, None]
    return np.stack((np.column_stack((-s * f, c * f)), np.column_stack((c * east, s * east))))


def hall_current(x, columns, closure):
    """Rotate the gradient of (8/5) b u for K_D = grad_Omega u.

    The order-one primitive u follows from its longitude derivative
    shifted west by a quarter turn. Keep the product derivative:
    gamma J K_D alone would inject a spurious radial current.
    """
    h = np.sqrt(1 + 3 * x**2)
    sine = np.sqrt(1 - x**2)
    gamma = -(16 / 5) * x / h
    derivative = (16 / 5) * sine / h**3
    east = closure[1].reshape(-1, columns, closure.shape[-1])
    u = sine[:, None] * np.roll(east, columns // 4, axis=1).reshape(closure.shape[1:])
    extra = T.rotate(closure) * gamma[None, :, None]
    extra[1] += derivative[:, None] * u
    return extra


def dipole_nodes(items, basis, rows, columns, *, outer_radius=RM, wind_degree=2):
    """Build the sheet samples for a fixed quadrature."""
    data = gap_ionosphere_currents(
        R.FIELD,
        items,
        RI,
        outer_radius,
        basis,
        equivalent_degree=basis.max_degree,
        cap_count=rows,
        closed_count=rows,
        longitude_count=columns,
    )
    grid = data["grid"]
    longitude = np.deg2rad(grid.phi)
    x = np.cos(np.deg2rad(grid.theta))
    model = dict(
        currents=dict(field=data["field"], area=data["area"], current=np.empty((2, 0, len(x)))),
        order=1,
        latitude=90 - grid.theta,
        longitude=longitude,
        Q=np.empty((0, 0)),
    )
    wind, _ = O.neutral_wind(model, 100, degree=wind_degree)
    K = data["current"].transpose(0, 2, 1)
    B0 = data["field"]
    unit = B0 / np.linalg.norm(B0, axis=0)
    resistance = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
    return dict(
        x=x,
        edge=np.sqrt(1 - RI / outer_radius),
        longitude=longitude,
        columns=columns,
        closed=data["closed"],
        area=data["area"],
        closure=K[:, :, : len(items)],
        smooth=K[:, :, len(items) :],
        wind=wind,
        resistance=resistance,
    )


def currents(nodes, basis, kind, degree):
    """Form the local currents and their magnetic coordinate map."""
    closure = nodes["closure"]
    smooth = nodes["smooth"]
    nf = closure.shape[2]
    if kind == "free":
        eq = free_stream(
            nodes["x"], nodes["longitude"], nodes["closed"], degree, edge=nodes["edge"]
        )
    else:
        keep = np.flatnonzero((basis.m == 1) & (basis.n <= degree))
        eq = smooth[:, :, keep]
    if kind == "hall":
        closure = closure + hall_current(nodes["x"], nodes["columns"], closure)
    elif kind not in ("free", "smooth"):
        raise ValueError(kind)
    K = np.concatenate((closure, eq), axis=2)
    Q = np.zeros((nf + len(basis.n), K.shape[2]))
    Q[:nf, :nf] = np.eye(nf)
    # Only the rotational part contributes to the magnetic map.
    # The closure itself is orthogonal to rotated gradients.
    n = basis.n
    norm = RI**2 * 4 * np.pi * n * (n + 1) / (2 * n + 1)
    if kind == "free":
        Q[nf:, nf:] = projection(smooth, eq, nodes["area"], norm)
    else:
        Q[nf + keep, nf + np.arange(len(keep))] = 1
        if kind == "hall":
            Q[nf:, :nf] = projection(smooth, closure - nodes["closure"], nodes["area"], norm)
    return K, Q


def projection(smooth, extra, area, norm):
    """Project a sheet onto the retained rotated harmonics."""
    return sum((k.T * area) @ u for k, u in zip(smooth, extra, strict=True)) / norm[:, None]


def solve(H, D, wind):
    """Solve for the two phasors with positive dissipative scaling."""
    scale = np.sqrt(D.diagonal())
    states = []
    error = 0
    for omega in R.OMEGA:
        A = (D + 1j * omega * H) / np.outer(scale, scale)
        rhs = wind / scale
        y = np.linalg.solve(A, rhs)
        error = max(error, np.linalg.norm(A @ y - rhs) / np.linalg.norm(rhs))
        states.append(y / scale)
    return np.column_stack(states), float(error)


def sheet_work(nodes, K, load):
    """Pair local currents with both work forms and the wind."""
    area = nodes["area"]
    Rk = np.einsum("abp,bpk->apk", nodes["resistance"], K)
    weighted = K * area[None, :, None]
    D = sum(a.T @ b for a, b in zip(weighted, Rk, strict=True))
    nf = len(load)
    D[:nf, :nf] += load
    force = -np.einsum("api,ap->i", weighted, nodes["wind"])
    return Rk, D, force


def response(nodes, K, Q, magnetic, load):
    """Compute heating from both regional electric fields."""
    area = nodes["area"]
    nf = len(load)
    Rk, D, force = sheet_work(nodes, K, load)
    H = Q.T @ magnetic @ Q
    y, residual = solve(H, D, force)
    E = Rk @ y
    heating = 0.5e-6 * np.sum((K @ y).conj() * E, axis=0).real
    total = area @ heating
    closed = (area * nodes["closed"]) @ heating
    upper = 0.5e-6 * np.sum(y[:nf].conj() * (load @ y[:nf]), axis=0).real
    supplied = 0.5e-6 * (force.conj() @ y).real
    balance = max(abs(total + upper - supplied) / supplied)
    return y, dict(
        closed_MW=closed.tolist(),
        sheet_MW=total.tolist(),
        load_MW=upper.tolist(),
        balance=float(balance),
        residual=residual,
    )


def dipole_magnetic(
    path, n, p, c, size, upper, *, outer_radius=RM, upper_load=gap_alfven_load, cap_layout=()
):
    """Reuse the meridian integrals at a specified magnetic cutoff."""
    with np.load(path) as f:
        if not np.array_equal(f.get("cap_layout", ()), cap_layout):
            raise ValueError("Cap coordinates must agree in the volume and on both spheres.")
        if float(f.get("outer_radius", RM)) != outer_radius:
            raise ValueError("The magnetic archive and the upper sphere have different radii.")
        maximum, cap, closed, _, band, radial, rows, power = map(int, f["parameters"])
        if n > maximum or c > closed or p > cap:
            raise ValueError("The meridian archive does not cover these cutoffs.")
        items = [i for i in gap_current_items(1, c, p) if i[2]]
        all_items = [i for i in gap_current_items(1, closed, cap) if i[2:] == (1, "cos")]
        q = [all_items.index(i) for i in items if i[-1] == "cos"]
        data = dict(
            tor=f["tor"][np.ix_(q, q)],
            pol=f["pol"][np.ix_(np.arange(n), q, q)],
            inner=f["inner"][q, :n],
            outer=f["outer"][q, :n],
        )
    basis = SHBasis(n, 1)
    top = gap_upper_boundary(R.FIELD, items, RI, outer_radius, cap_count=upper, longitude_count=4)
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    load = upper_load(top, density, load_degree=size, sheet_basis=basis)
    H, P = R.connect(data, basis, n, load["sheet_moments"], outer_radius=outer_radius)
    return dict(
        items=items,
        basis=basis,
        top=top,
        load=load,
        H=H,
        P=P,
        size=size,
        meridian=(maximum, radial, rows, band, power),
    )


def dipole(folder, path, n, p, c, size, upper, rows, degrees):
    """Refine the lower representation separately from magnetism."""
    folder.mkdir(parents=True)
    model = dipole_magnetic(path, n, p, c, size, upper)
    items, basis = model["items"], model["basis"]
    top, load = model["top"], model["load"]
    nodes = dipole_nodes(items, basis, rows, 4)
    cases = [("smooth", n), ("hall", n)] + [("free", d) for d in degrees]
    runs = []
    for kind, degree in cases:
        K, Q = currents(nodes, basis, kind, degree)
        y, run = response(nodes, K, Q, model["H"], load["D"])
        projected = Q @ y
        outer = model["P"].T @ projected
        fac = y[: len(items)]
        terms = R.green_fields(top, basis, fac, outer)
        jumps = abs(np.diff(terms.sum(axis=-1), axis=1)[:, 0])
        run.update(kind=kind, degree=degree, jumps_mVm=jumps.tolist())
        print(
            kind,
            degree,
            np.round(run["closed_MW"], 5),
            np.round(run["sheet_MW"], 5),
            np.round(jumps, 5),
            run["balance"],
            flush=True,
        )
        np.savez(folder / f"state-{len(runs)}", y=y, projected=projected)
        runs.append(run)
        del K, Q
    report = dict(n=n, p=p, c=c, size=size, upper=upper, rows=rows, runs=runs)
    (folder / "solution.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def cutoffs(folder, path, rows, p, c, size, upper, degree, cutoffs):
    """Vary the smooth current and magnetic cutoffs independently.

    In the reference, the sheet still dissipates locally beyond
    the retained magnetic expansion. Measure the area error in
    Ohm's law and the exact finite-degree voltage jump separately.
    """
    maximum = max(cutoffs)
    full = SHBasis(maximum, 1)
    items = [i for i in gap_current_items(1, c, p) if i[2]]
    line = [items.index(("sheet_north", 0, 1, phase)) for phase in ("cos", "sin")]
    hall = 16 / 89 * EDGE / np.sqrt(1 + 3 * EDGE**2)
    nodes = dipole_nodes(items, full, rows, 4)
    runs = []
    for n in cutoffs:
        model = dipole_magnetic(path, n, p, c, size, upper)
        nf = len(items)
        keep = np.r_[np.arange(nf), nf + np.flatnonzero(full.n <= n)]
        cases = [("free", degree)] + [("smooth", d) for d in cutoffs]
        for kind, d in cases:
            K, Q = currents(nodes, full, kind, d)
            Q = Q[keep]
            y, run = response(nodes, K, Q, model["H"], model["load"]["D"])
            current = K @ y
            E = np.einsum("abp,bpj->apj", nodes["resistance"], current) + nodes["wind"][:, :, None]
            if kind == "free":
                reference = E
            else:
                run["trace_V"] = (hall * np.linalg.norm(y[line], axis=0)).tolist()
            area = nodes["area"]
            error = np.sqrt(
                (area @ np.sum(abs(E - reference) ** 2, axis=0))
                / (area @ np.sum(abs(reference) ** 2, axis=0))
            )
            outer = model["P"].T @ (Q @ y)
            terms = R.green_fields(model["top"], model["basis"], y[:nf], outer)
            jump = abs(np.diff(terms.sum(axis=-1), axis=1)[:, 0])
            run.update(
                n=n, kind=kind, degree=d, field_error=error.tolist(), jumps_mVm=jump.tolist()
            )
            runs.append(run)
            print(n, kind, d, np.round(jump, 6), np.round(error, 6), flush=True)
            del K, Q
    result = dict(p=p, c=c, size=size, upper=upper, rows=rows, runs=runs)
    (folder / "cutoffs.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def dipole_fields(model, states, p, c):
    """Recover the two poloidal traces and both upper potentials."""
    basis = model["basis"]
    n = basis.n
    nf = len(model["items"])
    load = model["load"]
    fac = states[:nf]
    omega = np.tile(R.OMEGA, states.shape[1] // 2)
    rate = 1j * omega * states
    P = model["P"].T @ rate
    norm = 4 * np.pi / (2 * n + 1)
    inner = (model["H"][nf:] @ rate) / (RI**2 * norm * n * (n + 1))[:, None]
    factor = cho_factor(load["K"])
    phi = cho_solve(factor, load["J"] @ fac)
    flux, _ = T.magnetic_moments(model["top"], basis, P, 1, model["size"])
    psi = -cho_solve(factor, flux) / T.IMPEDANCE**2
    rotation = (
        MU0 * RM / (4 * np.pi * n * (n + 1))[:, None] * (load["sheet_moments"].T @ rate[:nf])
    )
    maximum, radial, rows, band, power = model["meridian"]
    rule = G.gap_radial_rule(RI, RM, maximum, nodes_per_piece=radial)
    source = R.meridian_sources(rule, basis.max_degree, p, c, rows, band, power)
    projected = np.zeros((len(source), len(omega), len(n)), complex)
    cos, sin = np.split(np.flatnonzero(basis.m == 1), 2)
    projected[:, :, sin] = rate[: nf // 2].T @ source
    projected[:, :, cos] = -rate[nf // 2 : nf].T @ source
    return dict(
        wind=states,
        rate=rate,
        lower=inner,
        upper=P,
        phi=phi,
        psi=psi,
        rotation=rotation,
        rule=rule,
        basis=basis,
        incident=np.zeros_like(P),
        items=model["items"],
        source=projected,
    )


def dipole_sheet(folder, cases, items, basis, rows, columns):
    """Sample the solved lower currents on a new meridian grid."""
    nodes = dipole_nodes(items, basis, rows, 4)
    fields = []
    for i, run in enumerate(cases):
        with np.load(folder / f"state-{i}.npz") as data:
            y = data["y"]
        K, _ = currents(nodes, basis, run["kind"], run["degree"])
        fields.append(K @ y)
        del K
    # Synthesize the sole longitude mode on the arc grid.
    field = np.concatenate(fields, axis=2)
    phi = np.arange(columns) * (2 * np.pi / columns)
    x = field[:, ::4, None] * np.cos(phi)[:, None] + field[:, 1::4, None] * np.sin(phi)[:, None]
    return x.reshape(2, -1, field.shape[-1])


def observe_dipole(folder, path, rows, columns):
    """Recompute all three families on the given observer grid."""
    report = json.loads((folder / "solution.json").read_text())
    n, p, c, size, upper = [report[k] for k in ("n", "p", "c", "size", "upper")]
    model = dipole_magnetic(path, n, p, c, size, upper)
    items, basis = model["items"], model["basis"]
    cases = report["runs"]
    projected = []
    for i in range(len(cases)):
        with np.load(folder / f"state-{i}.npz") as data:
            projected.append(data["projected"])
    field = dipole_fields(model, np.hstack(projected), p, c)
    save_paths(folder, field, 1, c, p, model["meridian"][0], model["meridian"][1])
    sheet = dipole_sheet(folder, cases, items, basis, rows, columns)
    bottom, detour, seam, raw = B.lower(R.FIELD, None, basis, field, rows, columns, sheet=sheet)
    top, ideal, work = B.upper(R.FIELD, None, basis, field, rows, columns, order=1, degree=size)
    np.savez(
        folder / f"arcs-{rows}-{columns}",
        bottom=bottom,
        detour=detour,
        seam=seam,
        raw=raw,
        top=top,
        ideal=ideal,
        work=work,
    )


def save_paths(folder, field, m, c, p, maximum, radial):
    """Store the magnetic inputs of the separate line quadrature."""
    keys = ("rate", "source", "rotation", "incident")
    np.savez(
        folder / "magnetic",
        settings=[field["basis"].max_degree, m, c, p, maximum, radial],
        **{k: field[k] for k in keys},
    )


def legs(folder, sides, longitudes, points, batch, *, grazing=False, starts=8):
    """Restart line integration independently of both sheet grids."""
    with np.load(folder / "magnetic.npz") as data:
        field = dict(data)
    n, m, c, p, maximum, radial = map(int, field.pop("settings"))
    field["rule"] = G.gap_radial_rule(RI, RM, maximum, nodes_per_piece=radial)
    field["basis"] = SHBasis(n, 1 if folder.name == "dipole" else n)
    items = gap_current_items(m, c, p)
    field["items"] = [i for i in items if i[2]] if folder.name == "dipole" else items
    for level in (2,) if grazing else range(3):
        B.line_voltage(
            folder.parent,
            folder.name,
            level,
            sides,
            longitudes,
            points,
            batch,
            state=field,
            starts=longitudes if grazing else starts,
        )
        if B.peak_mib() > 420:
            break


def compare(folder, a, b):
    """Report the original family scale and a second path."""
    fine = B.loops(folder, b[:2], b[2:])[:3]
    other = B.loops(folder, a[:2], a[2:])[:3]
    alternate = B.loops(folder, b[:2], b[2:], "detour")[:3]
    result = json.loads((folder / "solution.json").read_text())
    with np.load(folder / f"arcs-{b[0]}-{b[1]}.npz") as data:
        predicted, measured = np.moveaxis(data["seam"], 1, 0)
        work = data["work"] * 0.5e-6
    for i, case in enumerate(result["runs"]):
        sl = slice(2 * i, 2 * i + 2)
        case.update(
            trace_V=np.sqrt(np.mean(abs(measured[:, sl]) ** 2, axis=2)).tolist(),
            normal_V=np.sqrt(np.mean(abs(predicted[:, sl]) ** 2, axis=2)).tolist(),
            load_change=(work[sl] / case["load_MW"] - 1).tolist(),
        )
        print(case["kind"], case["degree"], "trace", np.round(case["trace_V"][0], 6))
        for name, part in (
            ("closed", slice(0, 3)),
            ("south", slice(3, 6)),
            ("north", slice(6, 9)),
        ):
            tor, pol, E = fine[:, sl, part]
            scale = rms(np.maximum(abs(tor), abs(pol)))
            residual = tor + pol + E
            detour = alternate[:, sl, part].sum(axis=0)
            observer = residual - other[:, sl, part].sum(axis=0)
            case[name] = dict(
                scale_V=scale.tolist(),
                rms=(rms(residual) / scale).tolist(),
                worst=(np.max(abs(residual), axis=(1, 2)) / scale).tolist(),
                detour=(rms(detour) / scale).tolist(),
                path=(rms(detour - residual) / scale).tolist(),
                observer=(rms(observer) / scale).tolist(),
                by_arc_V=np.sqrt(np.mean(abs(residual) ** 2, axis=2)).tolist(),
            )
            if name != "north":
                print(name, *[np.round(case[name][k], 7) for k in ("rms", "detour", "observer")])
    result.update(observers=[a.tolist(), b.tolist()])
    (folder / "checks.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def rms(z):
    """Take the root mean square of a family of loops."""
    return np.sqrt(np.mean(abs(z) ** 2, axis=(1, 2)))


def eighths(folder):
    """Test a width sensitive to order four using the same legs.

    A quarter turn cancels m=4. Two adjacent eighths must sum
    to the original complex voltage, separately for each term.
    The alternating sample contains Fourier orders 4 modulo 8.
    """
    result = json.loads((folder / "checks.json").read_text())
    a, b = result["observers"]
    other = B.loops(folder, a[:2], a[2:], steps=1)[:3]
    fine = B.loops(folder, b[:2], b[2:], steps=1)[:3]
    original = B.loops(folder, b[:2], b[2:])[:3]
    mismatch = np.max(abs(fine + np.roll(fine, -1, axis=-1) - original))
    if mismatch > 1e-6:
        raise ArithmeticError(f"Adjacent arcs fail to add by {mismatch} V.")
    study = dict(additivity_V=float(mismatch))
    for name, part in (("closed", slice(0, 3)), ("south", slice(3, 6)), ("north", slice(6, 9))):
        tor, pol, E = fine[:, -2:, part]
        scale = rms(np.maximum(abs(tor), abs(pol)))
        residual = tor + pol + E
        sensitivity = residual - other[:, -2:, part].sum(axis=0)
        alternating = np.mean(residual * (-1.0) ** np.arange(8), axis=-1, keepdims=True)
        study[name] = dict(
            scale_V=scale.tolist(),
            rms=(rms(residual) / scale).tolist(),
            observer=(rms(sensitivity) / scale).tolist(),
            residual_V=rms(residual).tolist(),
            alternating_V=rms(alternating).tolist(),
        )
        print(
            name,
            np.round(study[name]["rms"], 6),
            np.round(study[name]["alternating_V"], 2),
            mismatch,
        )
    (folder / "eighths.json").write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")


def line_refinement(folder, rule):
    """Separate changes of the surface and field-line quadratures."""
    a, b = json.loads((folder / "checks.json").read_text())["observers"]
    study = dict(rule=rule, surface_rule=[84, 80])
    for steps, width in ((1, "45"), (2, "90")):
        legs = B.loops(folder, b[:2], rule, steps=steps)[:3, -2:]
        fine = B.loops(folder, study["surface_rule"], rule, steps=steps)[:3, -2:]
        base = B.loops(folder, b[:2], b[2:], steps=steps)[:3, -2:]
        coarse = B.loops(folder, b[:2], a[2:], steps=steps)[:3, -2:]
        surfaces = B.loops(folder, a[:2], b[2:], steps=steps)[:3, -2:]
        study[width] = {}
        for name, part in (
            ("closed", slice(0, 3)),
            ("south", slice(3, 6)),
            ("north", slice(6, 9)),
        ):
            tor, pol, E = fine[:, :, part]
            scale = rms(np.maximum(abs(tor), abs(pol)))
            changes = [
                rms(delta[:, :, part].sum(axis=0)) / scale
                for delta in (
                    surfaces - base,
                    coarse - base,
                    base - legs,
                    legs - fine,
                    base - fine,
                )
            ]
            study[width][name] = dict(
                rms=(rms(tor + pol + E) / scale).tolist(),
                surface=changes[0].tolist(),
                first=changes[1].tolist(),
                second=changes[2].tolist(),
                surface_final=changes[3].tolist(),
                combined_final=changes[4].tolist(),
            )
            print(width, name, np.round(np.array(changes), 7))
    (folder / "line_refinement.json").write_text(
        json.dumps(study, indent=2, allow_nan=False) + "\n"
    )


def grazing_spectrum(folder, rule):
    """Resolve the longitude content of the two grazing loops.

    Use the same magnetic legs for both widths. All 32 starts
    are present. Compare the direct and meridian voltages at
    tau zero before any restriction to eight longitudes.
    """
    rows, columns, nodes = rule
    voltage = 0.0
    for i in range(nodes):
        with np.load(folder / f"paths-2-{rows}-{columns}-{nodes}-{i}.npz") as data:
            voltage = voltage + data["line"].sum(axis=0)
    result = json.loads((folder / "solution.json").read_text())
    result.update(rule=rule, starts=columns, surface=[72, 64])
    modes = np.abs(np.fft.fftfreq(columns, 1 / columns)).astype(int)
    group = modes[None] == np.arange(columns // 2 + 1)[:, None]
    for steps, name in ((1, "eighths"), (2, "arcs")):
        with np.load(folder / f"{name}-72-64.npz") as data:
            top = data["top"].sum(axis=0)
            direct = data["bottom"].sum(axis=0)[:, 3:]
            detour = data["detour"].sum(axis=0)[:, 3:]
        legs = voltage - np.roll(voltage, -steps * columns // 8, axis=-1)
        for i, run in enumerate(result["runs"]):
            arcs = {}
            for key, field in (
                ("direct", legs + top + direct),
                ("detour", legs + top + detour),
                ("path", direct - detour),
            ):
                sides = field[2 * i : 2 * i + 2, ::3]
                power = abs(np.fft.fft(sides, axis=-1) / columns) ** 2
                arcs[key] = np.sqrt(power @ group.T).tolist()
                if key == "direct":
                    print(
                        steps,
                        run["order"],
                        np.round(np.sqrt(power.sum(axis=-1)), 3),
                        np.argmax(power @ group.T, axis=-1),
                    )
            run[str(45 * steps)] = arcs
    (folder / "spectrum.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def archive(root):
    """Collect the independent spatial tests and both observers."""
    report = dict(
        geometry="Dipole 30 microtesla and 2020 IGRF, R_I 6481.2 km, R_M 9556.8 km",
        wind="180 s, 100 m/s, exp(i omega t - i longitude), east then west",
        loop="Relative to family rms of larger toroidal or poloidal voltage magnitude",
        trace="Quarter-turn lower voltage mismatch in V rms, south then north",
        observers="Sheet rows, columns, line shell cap rows, columns, radial points",
        chart="Relative monopole, Nyquist, maximum and rms determinant error over parts",
        smooth_MW="Closed, total sheet, upper, supplied",
        terms_mVm="Rms by wind, then load and circulation, then south and north",
        dipole=[],
        igrf=[],
        cutoffs=json.loads((root / "cutoffs.json").read_text()),
        spectrum=json.loads((root / "grazing" / "igrf" / "spectrum.json").read_text()),
        joined_spectrum=json.loads(
            (root / "joint-grazing" / "igrf" / "spectrum.json").read_text()
        ),
        reduced_spectra=[
            json.loads((root / f"held-{m}" / "igrf" / "spectrum.json").read_text()) for m in (4, 5)
        ],
        spectrum_V="Rms over 32 starts grouped by absolute Fourier order, wind then side then mode",
        upper_strips_V="Rms over 32 starts by lower order (6,8), wind, side and strip width. Wind runs fastest within each order.",
    )
    for n in (16, 24, 36, 48, 64, 80):
        folder = root / f"d{n}" / "dipole"
        name = "checks.json" if n <= 48 else "solution.json"
        report["dipole"].append(json.loads((folder / name).read_text()))
    for name in ("order-2", "order-3", "order-4", "order-5", "order-6", "cap-20", "joint"):
        folder = root / name / "igrf"
        case = json.loads((folder / "checks.json").read_text())
        fields = json.loads((folder / "limits.json").read_text())
        if name == "order-6":
            case["line_refinement"] = json.loads((folder / "line_refinement.json").read_text())
        if case["p"] == 12:
            case["eighths"] = json.loads((folder / "eighths.json").read_text())
        case["smooth_MW"] = fields["smooth_MW"]
        case["smooth_upper"] = fields["runs"][0]
        for run, upper in zip(case["runs"], fields["runs"][1:], strict=True):
            run["upper"] = upper
        if name == "joint":
            report["joined"] = case
            report["upper_strips"] = json.loads((root / "strips.json").read_text())
        else:
            report["igrf"].append(case)
    report["quadrature"] = []
    for name in ("rows-32", "rows-44", "rows-52", "rows-52-refined"):
        folder = root / name / "igrf"
        case = json.loads((folder / "solution.json").read_text())
        with np.load(folder / "arcs-56-48.npz") as data:
            trace = np.sqrt(np.mean(abs(data["seam"][:, 1]) ** 2, axis=2))
        for i, run in enumerate(case["runs"]):
            run["trace_V"] = trace[:, 2 * i : 2 * i + 2].tolist()
        report["quadrature"].append(case)
    (root / "lower_reference.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    stage, root, *args = sys.argv[1:]
    if stage == "archive":
        archive(Path(root))
        sys.exit()
    path, *args = args
    if stage == "dipole":
        dipole(Path(root) / "dipole", Path(path), *map(int, args[:6]), list(map(int, args[6:])))
    elif stage == "cutoffs":
        cutoffs(Path(root), Path(path), *map(int, args[:6]), list(map(int, args[6:])))
    elif stage == "arcs":
        observe_dipole(Path(root) / "dipole", Path(path), *map(int, args))
    elif stage in ("legs", "grazing"):
        legs(Path(root) / path, *map(int, args), grazing=stage == "grazing")
    elif stage == "spectrum":
        grazing_spectrum(Path(root) / path, list(map(int, args)))
    elif stage == "refine":
        line_refinement(Path(root) / path, list(map(int, args)))
    elif stage == "eighths":
        eighths(Path(root) / path)
    elif stage == "compare":
        compare(Path(root) / path, *np.array(args, int).reshape(2, 5))
    else:
        raise ValueError(stage)
