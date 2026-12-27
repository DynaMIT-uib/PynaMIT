"""Trace unprojected Faraday voltages in the degree-80 IGRF run.

The constrained FAC work is only a finite set of moments of the
voltage residual. Test the pointwise relation separately. Neither
a linkage residual nor an energy measurement replaces this test.
"""

import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import cap_work as C
from experiments.gap_native import linkage as L
from experiments.gap_native import operators as O
from experiments.gap_native import sheet_work as W
from experiments.gap_native import traced_verification as V
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import CLOSED, DEGREE, P_COLUMNS, T_COLUMNS, N, _save
from experiments.gap_native.production_evolution import model
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics import gap_voltage
from pynamit.simulation.electrodynamics.gap_evolution import gap_energy_factor


def prepare(folder, field, items):
    """Contract radial sources with the jump and switch states."""
    start = time.perf_counter()
    H, raw, Q, basis = model(folder)
    n = basis.n
    de = np.zeros((len(n), 2))
    de[np.flatnonzero((n == 1) & (basis.m == 1))[0], 0] = 1.0
    rhs = -L.imposed_flux(H, de)
    with np.load(folder / "upper-0.npz") as boundary:
        rhs[: Q.shape[1], 1] = boundary["switch"]
    y = L.magnetic_solve(H, rhs)
    fac, sheet = Q @ y[: Q.shape[1]], y[Q.shape[1] :]
    scale = np.sqrt(np.sum(y * rhs, axis=0))
    S = H["fac"] - (H["mutual"] / H["sheet"]) @ H["mutual"].T
    # A test residual acts only on the field-aligned entries.
    test = np.linalg.solve(gap_energy_factor(S), Q.T)
    cap = np.array([i[0] != "closed" for i in items])
    toroidal = test @ (cap[:, None] * (raw["toroidal"] @ fac)) / scale
    applied = test @ (cap[:, None] * (raw["F"] @ de)) / scale
    applied[:, 1] = -np.linalg.solve(gap_energy_factor(S), rhs[: len(S), 1]) / scale[1]
    P = raw["P_outer"].T @ fac
    P += (MU0 * RI / (2 * n + 1) * (RI / RM) ** (n + 1))[:, None] * sheet
    projected = np.linalg.solve(gap_energy_factor(S), (L.magnetic_flux(H, y) - rhs)[: len(S)])
    upper = A.upper_crossings(field, items, RI, RM, 64, P_COLUMNS)
    grid = upper["sheet_grid"]
    B = np.asarray(field.evaluate(grid, RM))
    tangent = B[1:] / np.linalg.norm(B, axis=0)
    incoming = RM * de / (n * (n + 1))[:, None]
    trace = []
    for rows, K in W.sheet_blocks(basis, grid):
        trace.extend(np.einsum("cp,cpk->pk", tangent[:, rows], K) @ (P + incoming))
    rms = np.array([RM / np.sqrt(6), 1e3 / RM])
    # The B.14 switch and its gradient vanish at tau=0.
    grazing = np.max(np.abs(trace), axis=0) / rms
    del upper
    rule = G.gap_radial_rule(RI, RM, DEGREE)
    sources = np.empty((len(rule["radius"]), 2, len(n)))
    for i in range(len(sources)):
        with np.load(folder / f"sources-{i}.npz") as d:
            sources[i] = fac.T @ d["source"]
    _save(
        folder,
        "lines",
        0,
        start,
        fac=fac,
        sheet=sheet,
        external=de,
        scale=scale,
        sources=sources,
        test=test,
        toroidal=toroidal,
        applied=applied,
        grazing=grazing,
        projected=np.linalg.norm(projected, axis=0) / scale,
    )
    print("grazing", grazing)


def radial_potentials(data, basis, radii, nodes_per_piece=16):
    """Return induced and external P (T m) on arbitrary shells."""
    n = basis.n[None, :]
    rule = G.gap_radial_rule(RI, RM, DEGREE, nodes_per_piece=nodes_per_piece)
    model = dict(radial_rule=rule, degree=basis.n, sources=data["sources"])
    internal = gap_voltage._poloidal_scalar(model, radii, RM)
    r = radii[:, None]
    sheet = MU0 * RI / (2 * n + 1) * (RI / r) ** (n + 1)
    internal += sheet[:, None, :] * data["sheet"].T
    external = r / (n * (n + 1)) * (r / RM) ** (n - 1)
    return internal, external[:, None, :] * data["external"].T


def point_test(folder, field, reference, items, group, samples=32, nodes=16, nodes_per_piece=16):
    """Use the same offset closed, mid-cap and near-rim paths as V5."""
    start = time.perf_counter()
    with np.load(folder / "lines-0.npz") as archive:
        data = dict(archive)
    basis = SHBasis(DEGREE, DEGREE)
    label = np.array([0.0, 0.6, 0.06])[group]
    sep = G.separatrix_magnetic_latitude(field, RI, RM)
    longitude = (37 + np.arange(samples) * 360.0 / samples) % 360
    if group == 0:
        apex = 0.85 * RM
        latitude = G.separatrix_magnetic_latitude(field, RI, apex)
        top = 0.0
    else:
        latitude = np.rad2deg(np.arccos(np.cos(np.deg2rad(sep)) * np.sqrt(1 - label**2)))
        apex = float(G.apex_radius(field, latitude, RI))
        top = np.sqrt((apex - RM) / (apex - RI))
    z, w = np.polynomial.legendre.leggauss(nodes)
    z = top + (1 - top) * (z + 1) / 2
    radii = RI + (apex - RI) * (1 - z**2)
    dr = (apex - RI) * (1 - top) * w * z
    induced, incident = radial_potentials(data, basis, radii, nodes_per_piece)
    apex_points, _ = A.apex_surface(field, np.full(samples, apex), longitude)
    targets = A.descending_crossings(field, apex_points, radii)
    stream = A.quadratures(field, items, RI, RM, radii, N, CLOSED, T_COLUMNS)
    base = G.gap_cap_footprints(reference, items[:1], RI, RM, N, T_COLUMNS)
    drives = data["fac"].shape[1]
    total = np.zeros((2, samples, drives))
    imposed = np.zeros_like(total)
    for i, (grids, (parts, sheets)) in enumerate(zip(targets, stream, strict=True)):
        r = radii[i]
        source = [
            dict(
                p,
                jr=(data["fac"].T @ p["jr"].reshape(len(items), -1)).reshape(
                    (drives,) + p["solid_angle"].shape
                ),
            )
            for p in parts
        ]
        jumps = [dict(s, current=data["fac"].T @ s["current"]) for s in sheets]
        ref = G.gap_shell_quadrature(reference, items[:1], RI, RM, r, base, CLOSED)
        original, pulled, rim = G._pulled_back(source, jumps, *ref)
        x, q = G._shell_points(source, jumps, r)
        u, _ = G._shell_points(original, ref[1], r)
        if group:
            t = label
            cosine = np.sqrt(1 - r / RM * (1 - t**2))
        else:
            pivot = G.separatrix_magnetic_latitude(field, RI, r)
            t = (
                G.crossing_cosine(latitude, pivot)
                * original[1]["rule"]["tau_max"]
                / G.crossing_cosine(sep, pivot)
            )
            cosine = t
        for j, grid in enumerate(grids):
            index = (0, 3)[j] if group else (1, 2)[j]
            signed = np.full(samples, (-1, 1)[j] * cosine)
            chi = gap_voltage._line_potential(
                pulled, rim, r, np.full(samples, index), t, signed, longitude
            )
            dipole, _ = G._shell_crossings(reference, np.rad2deg(np.arcsin(signed)), longitude, r)
            targets_r = G._shell_vectors(grid), G._shell_vectors(dipole)
            for k, (point, origin) in enumerate(zip(*targets_r, strict=True)):
                chi[k] += gap_voltage._line_correction(
                    x, u, q, T_COLUMNS, point, origin, longitude[k]
                )
            B = np.asarray(field.evaluate(grid, r))
            for rows, projection in W.sheet_blocks(basis, grid, B[1:] / B[0]):
                total[j, rows] += dr[i] * (projection @ induced[i].T + MU0 * r**2 * chi[rows])
                imposed[j, rows] += dr[i] * (projection @ incident[i].T)
    if group:
        for j, sign in enumerate((-1, 1)):
            imposed[j, :, 1::2] = V._drive(sign * label, np.deg2rad(longitude))[:, None]
        residual = (total + imposed).reshape(-1, drives)
    else:
        # South to north: reverse the outward northern leg.
        residual = total[0] + imposed[0] - total[1] - imposed[1]
    _save(folder, f"paths-{nodes}", group, start, imposed=imposed, residual=residual)


TEST_CAP, LEG_NODES = 48, 16


def weak_toroidal(folder, field, reference, items, data):
    """Integrate toroidal work on a separate 16-node radial rule."""
    rule = G.gap_radial_rule(RI, RM, 6, nodes_per_piece=LEG_NODES)
    start = time.perf_counter()
    indices = [i for i in range(LEG_NODES) if not (folder / f"tor-work-{i}.npz").exists()][:4]
    if not indices:
        print("tor-work complete")
        return
    values = C.toroidal_work(
        field,
        reference,
        items,
        RI,
        RM,
        rule["radius"][indices],
        data["fac"],
        N,
        CLOSED,
        T_COLUMNS,
        (TEST_CAP,),
    )
    for i, (work,) in zip(indices, values, strict=True):
        T = data["test"] @ work * rule["weight"][i] / data["scale"]
        _save(folder, "tor-work", i, start, T=T)
        start = time.perf_counter()


def weak_poloidal(folder, field, items, data):
    """Test the poloidal and incident fields on upper lines.

    Integrate from R_I outward on both branches. Use a separate
    Gauss rule in sqrt((r_apex - r)/(r_apex - R_I)) for each leg.
    Include both rim measures at tau=0. Test the imposed and
    induced voltages independently in the same dual norm.
    """
    start = time.perf_counter()
    indices = [i for i in range(TEST_CAP + 1) if not (folder / f"pol-work-{i}.npz").exists()][:8]
    if not indices:
        print("pol-work complete")
        return
    basis = SHBasis(DEGREE, DEGREE)
    lines, tau, flux, _ = C.cap_paths(field, items, RI, RM, [RM], TEST_CAP, T_COLUMNS)
    x, w = np.polynomial.legendre.leggauss(LEG_NODES)
    for i in indices:
        south = i * T_COLUMNS + np.arange(T_COLUMNS)
        pair = np.r_[south, south + (TEST_CAP + 1) * T_COLUMNS]
        longitude = lines[south, 1]
        apex = RM if i == 0 else float(G.apex_radius(field, -lines[south[0], 0], RI))
        top = np.sqrt((apex - RM) / (apex - RI))
        z = top + (1 - top) * (x + 1) / 2
        radii = RI + (apex - RI) * (1 - z**2)
        dr = (apex - RI) * (1 - top) * w * z
        induced, incident = radial_potentials(data, basis, radii)
        points, _ = A.apex_surface(field, np.full(T_COLUMNS, apex), longitude)
        poloidal = np.zeros((pair.size, 2))
        imposed = np.zeros_like(poloidal)
        imposed[:, 1] = V._drive(tau[pair], np.deg2rad(lines[pair, 1]))
        for j, grids in enumerate(A.descending_crossings(field, points, radii)):
            for branch, grid in enumerate(grids):
                B = np.asarray(field.evaluate(grid, radii[j]))
                for rows, projection in W.sheet_blocks(basis, grid, B[1:] / B[0]):
                    idx = branch * T_COLUMNS + np.arange(T_COLUMNS)[rows]
                    poloidal[idx] += dr[j] * (projection @ induced[j].T)
                    imposed[idx] += dr[j] * (projection @ incident[j].T)
        test = data["test"] @ flux[:, pair]
        P = test @ poloidal / data["scale"]
        E = test @ imposed / data["scale"]
        _save(folder, "pol-work", i, start, P=P, E=E)
        start = time.perf_counter()


def compare(folder):
    """Report the three line families and the separate upper work."""
    with np.load(folder / "lines-0.npz") as archive:
        data = dict(archive)
    with np.load(folder / "paths-16-1.npz") as mid:
        unit = np.max(abs(mid["imposed"]), axis=(0, 1))
    report = dict(
        drives=["jump", "switch"],
        applied=unit.tolist(),
        grazing=data["grazing"].tolist(),
        projected=data["projected"].tolist(),
    )
    for j, name in enumerate(("closed", "mid-cap", "near-rim")):
        with np.load(folder / f"paths-16-{j}.npz") as d:
            v = d["residual"] / unit
            report[name] = dict(
                max=np.max(abs(v), axis=0).tolist(), rms=np.sqrt(np.mean(v**2, axis=0)).tolist()
            )
    T = np.zeros_like(data["toroidal"])
    P, E = np.zeros_like(T), np.zeros_like(T)
    for i in range(LEG_NODES):
        with np.load(folder / f"tor-work-{i}.npz") as d:
            T += d["T"]
    for i in range(TEST_CAP + 1):
        with np.load(folder / f"pol-work-{i}.npz") as d:
            P += d["P"]
            E += d["E"]
    report["upper work"] = {
        key: np.linalg.norm(value, axis=0).tolist()
        for key, value in (
            ("total", P + T + E),
            ("toroidal", T - data["toroidal"]),
            ("poloidal", P + data["toroidal"] + data["applied"]),
            ("imposed", E - data["applied"]),
        )
    }
    return report


if __name__ == "__main__":
    import json

    folder, stage = Path(sys.argv[1]), sys.argv[2]
    items = O.gap_current_items(1, 6, 6)
    field, reference = fields(fixed_igrf=True)
    if stage == "prepare":
        prepare(folder, field, items)
    elif stage in ("toroidal", "poloidal"):
        with np.load(folder / "lines-0.npz") as archive:
            data = dict(archive)
        if stage == "toroidal":
            weak_toroidal(folder, field, reference, items, data)
        else:
            weak_poloidal(folder, field, items, data)
    elif stage == "check":
        print(json.dumps(compare(folder), allow_nan=False))
    else:
        point_test(folder, field, reference, items, int(stage))
