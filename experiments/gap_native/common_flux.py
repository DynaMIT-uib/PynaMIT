"""Integrate the poloidal current of all tubes in one flux chart.

Let a denote geocentric apex radius, r a magnetic shell, and d the
apex reference offset. Use the signed angle chi with sin² chi =
(a-r)/(a+d), positive north. Project the same smooth angular
factor on both sides of the separatrix and on its two lines.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from numpy.polynomial import legendre

from experiments.gap_native import apex_shells as A
from experiments.gap_native import operators as O
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_identity as R
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.rim_dipole import OMEGA
from experiments.gap_native.split_current import response
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def angular_factor(field, radius, basis, order, count, columns, offset):
    """Project (a+d)² Phi' |sin chi| B_h/|B_r| on rotated gradients.

    Use Gauss nodes in chi spanning both hemispheres. No node
    touches the fold. The inverse square in the apex flux and
    the simple zero of B_r cancel before interpolation.
    """
    if count % 2 or columns <= 2 * order:
        raise ValueError("Use an even number of rows and resolve the longitude phases.")
    angle = legendre.leggauss(count)[0] * (np.pi / 2)
    chi = angle[count // 2 :]
    drop = np.repeat((radius + offset) * np.tan(chi) ** 2, columns)
    phi = np.arange(columns) * (2 * np.pi / columns)
    apex, flux = A.apex_surface(field, radius + drop, np.tile(np.rad2deg(phi), len(chi)))
    grids = next(A.descending_crossings(field, apex, [radius], first_drop=drop))
    flux = ((radius + drop + offset) ** 2 * flux).reshape(len(chi), columns)
    flux *= np.sin(chi)[:, None] * (2 * np.pi / columns)
    phases = [np.ones(columns)]
    for m in range(1, order + 1):
        phases.extend((np.cos(m * phi), np.sin(m * phi)))
    result = []
    for grid in grids:
        main = np.asarray(field.evaluate(grid, radius))
        tangent = main[1:] / abs(main[0])
        projection = np.empty((len(phases), len(chi), len(basis.n)))
        for rows, test in W.sheet_blocks(basis, grid, tangent, batch=4 * columns):
            take = slice(rows.start // columns, min(rows.stop, grid.size) // columns)
            weighted = flux[take, :, None] * test.reshape(-1, columns, len(basis.n))
            projection[:, take] = np.einsum("mj,ujk->muk", phases, weighted)
        result.append(projection)
    n = basis.n
    norm = 4 * np.pi * n * (n + 1) / (2 * n + 1)
    return np.concatenate((result[0][:, ::-1], result[1]), axis=1) / norm


def tabulate(folder, count, columns, radial, order=6, magnetic_degree=16):
    """Interpolate only the smooth geometry in radius and angle."""
    field, _ = fields(fixed_igrf=True)
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    folder.mkdir(exist_ok=True)
    settings = dict(
        offset=offset,
        count=count,
        columns=columns,
        radial=radial,
        order=order,
        magnetic_degree=magnetic_degree,
    )
    chart = folder / "chart.npz"
    if chart.exists():
        with np.load(chart) as saved:
            previous = {"order": 6, "magnetic_degree": 16, **saved}
        if any(previous[name] != value for name, value in settings.items()):
            raise ValueError(
                "The saved flux chart uses a different grid or longitude order, or different magnetic degree."
            )
    elif any(folder.glob("geometry-*.npy")):
        raise ValueError("The existing flux samples have no chart metadata.")
    else:
        np.savez(chart, **settings)
    nodes = G._unit_gauss(radial)[0]
    basis = SHBasis(magnetic_degree, magnetic_degree)
    for i, r in enumerate(RI + (RM - RI) * nodes):
        path = folder / f"geometry-{i}.npy"
        if path.exists():
            continue
        values = angular_factor(field, r, basis, order, count, columns, offset)
        if not np.isfinite(values).all():
            raise ArithmeticError("Non-finite angular moment.")
        np.save(path, values)
        print(i, np.linalg.norm(values))


def flux_weights(radius, s, offset, count, order, cap, closed, points, *, cap_profile=None):
    """Integrate the signed current against angular cardinal functions.

    The return array has axes (longitude phase, profile, angle).
    The profile order is that of gap_current_items. Both closed
    legs contribute to the same polynomial. Each open leg keeps
    its own cap and outward line. The latter is in A/rad before
    the flux rescaling of rim_igrf.sheet_factor.
    """
    phases = 2 * order + 1
    size = closed + 2 * (cap + 1) + 2
    matrix = np.zeros((phases, size, count))
    z0 = RM + offset
    # One integral from the turning point to each edge.
    t, w = G._unit_gauss(points)
    u = s * t
    a = radius + (radius + offset) * u**2 / (1 - u**2)
    latitude = 2 * (a - RI) / (RM - RI) - 1
    profile = legendre.legvander(latitude, closed - 1)
    north = G._interpolation_rows(count, 2 * np.arcsin(u) / np.pi)
    matrix[:, :closed] = (profile.T * (2 * s * w / (radius + offset))) @ (north[:, ::-1] + north)

    # dz / sqrt(s²+(1-s²)z²) = dv / k. A quadratic approach to
    # the pole removes the remaining odd square roots there.
    k = np.sqrt(1 - s**2)
    end = np.arcsinh(k / s)
    z = s * np.sinh(end * t * (2 - t)) / k
    x = np.hypot(s, k * z)
    weights = 4 * end * (1 - t) * w / (k * z0)
    profile = legendre.legvander(2 * z - 1, cap) * np.sqrt(2 * np.arange(cap + 1) + 1)
    north = G._interpolation_rows(count, 2 * np.arcsin(x) / np.pi)
    for m in range(order + 1):
        factors = (
            profile
            if cap_profile is None or m == 0
            else cap_profile(np.arange(cap + 1), m, z[:, None])
        )
        block = (factors.T * (weights * (1 - z**2) ** (m / 2))) @ north
        phase = slice(max(2 * m - 1, 0), 2 * m + 1)
        matrix[phase, closed : closed + cap + 1] = block
        matrix[phase, closed + cap + 1 : -2] = block[:, ::-1]

    edge = G._interpolation_rows(count, 2 * np.arcsin(s) / np.pi)[0]
    edge /= z0**2 * s * (O.BE * O.RE**3 / RM**2)
    matrix[:, -2] = -edge
    matrix[:, -1] = edge[::-1]
    return matrix


def sources(chart, count, points, outer, *, cap_profile=None, cap=28):
    """Apply flux weights at the original radial quadrature nodes."""
    with np.load(chart / "chart.npz") as data:
        radial, rows = int(data["radial"]), int(data["count"])
        offset = float(data["offset"])
        order = int(data.get("order", 6))
    # Load one radius at a time. Keeping every mapped file open
    # alongside the table can double the resident geometry.
    for i in range(radial):
        sample = np.load(chart / f"geometry-{i}.npy", mmap_mode="r")
        if i == 0:
            table = np.empty((radial, *sample.shape), dtype=sample.dtype)
        if sample.shape != table.shape[1:] or sample.dtype != table.dtype:
            raise ValueError("Use identical geometry axes and precision at each radius.")
        table[i] = sample
        del sample
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=count)
    radius = rule["radius"]
    sigma = np.concatenate(
        [G._piece_sigma(rule["edges"], count, i)[0] for i in range(len(rule["edges"]) - 1)]
    )
    s = sigma * np.sqrt(RM / (RM + offset))
    radial_rows = G._interpolation_rows(radial, 2 * (radius - RI) / (RM - RI) - 1)
    items = gap_current_items(order, 8, cap)
    for i in range(count if outer else len(radius)):
        moments = np.tensordot(radial_rows[i], table, axes=1)
        weights = flux_weights(
            radius[i], s[i], offset, rows, order, cap, 8, points, cap_profile=cap_profile
        )
        source = (weights @ moments).reshape(len(items), -1) / radius[i] ** 2
        if not np.isfinite(source).all():
            raise ArithmeticError("Non-finite angular integral.")
        yield source


def project(folder, chart, count, points, outer, *, cap_profile=None):
    """Store the current moments one shell at a time."""
    folder.mkdir(exist_ok=True)
    shells = sources(chart, count, points, outer, cap_profile=cap_profile)
    for i, source in enumerate(shells):
        np.save(folder / f"source-{i}", source)
    print(folder.name, count, points)


def radial_gram(rule, n):
    """Factor the complete radial Green energy into positive squares.

    Columns are the lower sheet, densities Q on shells, and
    upper sheet, all in the same rotated spherical harmonic.
    The first row gives the outer moment. The others give the
    weighted running moment from R_I to each interior radius.
    """
    r, w = rule["radius"], rule["weight"]
    rho = r / RM
    radial = r**2 * rho**n
    factor = np.zeros((len(r) + 1, len(r) + 2))
    factor[:, 0] = RI**2 * (RI / RM) ** n
    factor[0, 1:-1] = w * radial
    factor[0, -1] = RM**2
    factor[1:, 1:-1] = rule["below"] * radial
    factor[1:] *= (np.sqrt((2 * n + 1) * w / RM) * rho ** (-n - 1))[:, None]
    return factor


def combined_work(base, folder, lower):
    """Add both boundary currents before taking any energy product."""
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=24)
    degree = SHBasis(16, 16).n
    with np.load(base / "load-12-48.npz") as data:
        moment, net = data["moment"], data["net"]
    fac = S.balanced(net)
    pivot = np.argmax(np.count_nonzero(fac, axis=1))
    nf = fac.shape[1]
    size = nf + len(degree)
    H = np.zeros((size, size))
    H[:nf, :nf] = fac.T @ np.load(base / "toroidal.npy") @ fac
    outer = np.empty((len(degree), size))
    for n in np.unique(degree):
        modes = np.flatnonzero(degree == n)
        gram = radial_gram(rule, n)
        norm = 4 * np.pi * n * (n + 1) / (2 * n + 1)
        coefficient = MU0 / ((2 * n + 1) * RM)
        for j in range(0, len(modes), 4):
            ids = modes[j : j + 4]
            # A balanced item is one old item plus a multiple
            # of the eliminated cap profile.
            raw = np.empty((len(rule["radius"]) + 2, len(ids), len(net)))
            raw[0] = 0
            raw[-1] = moment[:, ids].T / norm
            for i in range(len(rule["radius"])):
                raw[i + 1] = np.load(base / f"source-{i}.npy", mmap_mode="r")[:, ids].T
            basis = np.delete(raw, pivot, axis=-1) + raw[:, :, pivot, None] * fac[pivot]
            del raw
            values = np.zeros((len(gram), len(ids), size))
            values[:, :, :nf] = (gram @ basis.reshape(len(gram) + 1, -1)).reshape(
                len(gram), len(ids), nf
            )
            values[:, np.arange(len(ids)), nf + ids] = gram[:, 0, None]
            outer[ids] = n * coefficient * values[0]
            flat = values.reshape(-1, size)
            H += coefficient * norm * (flat.T @ flat)
            del flat, values, basis
    with np.load(base / "maps.npz") as data:
        beta = data["beta"]
    with np.load(base / "trace.npz") as archive:
        data = dict(archive)
    delta = H - data["H"]
    check = dict(
        outer=np.linalg.norm(outer - beta) / np.linalg.norm(beta),
        matrix=np.linalg.norm(delta) / np.linalg.norm(H),
    )
    with np.load(lower / "reduced.npz") as archive:
        D, f = archive["D"], archive["f"]
    check["applied"] = []
    for omega in OMEGA:
        x = response(D, f, data, omega)[:, 0]
        check["applied"].append(np.linalg.norm(delta @ x) / np.linalg.norm(H @ x))
    del D, f, delta
    print(check)
    data["H"] = H
    folder.mkdir(exist_ok=True)
    np.save(folder / "H", H)
    (folder / "check.json").write_text(json.dumps(check, allow_nan=False) + "\n")
    result = R.measure(data, lower, 6, 28, 28, 6)
    (folder / "p28.json").write_text(json.dumps(result, allow_nan=False) + "\n")


def change_toroidal(base, old, output, lower):
    """Vary the toroidal work while retaining the common projection."""
    with np.load(base / "trace.npz") as archive:
        data = dict(archive)
    with np.load(base / "load-12-48.npz") as load:
        fac = S.balanced(load["net"])
    nf = fac.shape[1]
    delta = np.load(old / "toroidal.npy") - np.load(base / "toroidal.npy")
    data["H"][:nf, :nf] += fac.T @ delta @ fac
    result = R.measure(data, lower, 6, 28, 28, 6)
    output.mkdir(exist_ok=True)
    np.save(output / "H", data["H"])
    (output / "p28.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, folder, *args = sys.argv[1:]
    if stage == "tor":
        change_toroidal(Path(args[0]), Path(args[1]), Path(folder), Path(args[2]))
    elif stage == "energy":
        combined_work(Path(args[0]), Path(folder), Path(args[1]))
    elif stage == "chart":
        tabulate(Path(folder), *map(int, args))
    elif stage == "project":
        project(Path(folder), Path(args[0]), *map(int, args[1:]))
    else:
        raise ValueError(stage)
