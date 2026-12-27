"""Resolve whole families of closed lines and both upper legs.

Use both the instantaneous rate at a one-kV switch and the impulse
for a unit model-x magnetic jump. Every column pair uses exactly
the same traced paths and independently evaluated vector potential.
The source magnetic degree changes only the harmonics included in
the poloidal energy, the equivalent sheet and their fields.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import current_convergence as C
from experiments.gap_native import production_magnetic as M
from experiments.gap_native import row_work
from experiments.gap_native import sheet_work as W
from experiments.gap_native import traced_verification as V
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import DEGREE, _save
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics import gap_voltage
from pynamit.simulation.electrodynamics.gap_evolution import gap_energy_factor

SPACES = [(m, p, 6) for m in (1, 3, 6, 8) for p in (6, 9, 12)]
SPACES += [(m, p, c) for m, p in ((1, 6), (3, 9), (8, 12)) for c in (8, 10)]
TRUNCATION = [(1, 6, 6), (3, 9, 6), (8, 12, 6), (8, 12, 10)]
TAU = (0.0, 0.001, 0.003, 0.01, 0.03, 0.06, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99)
# u measures the fraction of the gap height attained at the apex.
CLOSED = (0.05, 0.25, (0.85 * RM - RI) / (RM - RI), 0.75, 0.9, 0.99, 0.999, 0.9999, 0.999999)


def impulses(folder, degree, *, items=C.ITEMS, spaces=None):
    """Eliminate the equivalent sheet using frozen flux on R_I.

    Form the unrestricted Schur complement once per degree. Impose
    one net-current constraint after selecting each nested space.
    """
    start = time.perf_counter()
    raw = M.magnetic_operators(folder, C.radial_rule())
    with np.load(folder / "top-0.npz") as d:
        net, switch = d["net"], d["switch"]
    basis = SHBasis(DEGREE, DEGREE)
    modes = np.flatnonzero(basis.n <= degree)
    if spaces is None:
        spaces = SPACES if degree == DEGREE else TRUNCATION
    if degree != DEGREE:
        with np.load(folder / f"truncation-{degree}.npz") as d:
            raw["H"] = raw["toroidal"] + d["H"]
    n = basis.n[modes]
    k = np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]
    forcing = np.column_stack((-raw.pop("F")[:, k], switch))
    selection = slice(None) if degree == DEGREE else modes
    inner = raw.pop("P_inner")[:, selection]
    outer = raw.pop("P_outer")[:, selection]
    unit = MU0 * RI / (2 * n + 1)
    feedback = inner * (RI**2 * n * (n + 1) * raw["norms"][modes] / unit)
    reduced = raw["H"] - feedback @ inner.T
    forcing[:, 0] += feedback[:, k] * (RI / 2)
    del feedback
    fac = np.zeros((len(items), 2 * len(spaces)))
    checks = []
    for i, space in enumerate(spaces):
        ids, Q = C.subspace(net, *space, available=items)
        H = Q.T @ reduced[np.ix_(ids, ids)] @ Q
        rhs = Q.T @ forcing[ids]
        factor = gap_energy_factor(H)
        free = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
        fac[ids, 2 * i : 2 * i + 2] = Q @ free
        residual = np.linalg.solve(factor, H @ free - rhs)
        scale = np.linalg.norm(np.linalg.solve(factor, rhs), axis=0)
        checks.append(np.linalg.norm(residual, axis=0) / scale)
    sheet = -inner.T @ fac
    sheet[k, ::2] -= RI / 2
    P = outer.T @ fac + (RI / RM) ** (n[:, None] + 1) * sheet
    P[k, ::2] += RM / 2
    sheet /= unit[:, None]
    field, _ = fields(fixed_igrf=True)
    longitude = np.arange(256) * 360.0 / 256
    position, _ = A.apex_surface(field, np.full_like(longitude, RM), longitude)
    grid = A._grid(position)
    B = np.asarray(field.evaluate(grid, RM))
    trace = np.empty((len(longitude), fac.shape[1]))
    for rows, projection in W.sheet_blocks(
        basis, grid, B[1:] / np.linalg.norm(B, axis=0), batch=32
    ):
        trace[rows] = projection[:, modes] @ P
    trace[:, ::2] /= RM / np.sqrt(6)
    trace[:, 1::2] /= 1e3 / RM
    _save(
        folder,
        "states",
        degree,
        start,
        fac=fac,
        sheet=sheet,
        modes=modes,
        spaces=spaces,
        trace=trace,
        residual=checks,
    )


def project_sources(folder, degrees=(DEGREE, 48, 24)):
    """Contract all jump and switch states with the saved sources."""
    start = time.perf_counter()
    basis = SHBasis(DEGREE, DEGREE)
    spaces, fac, sheet, mask, trace, residual = [], [], [], [], [], []
    for degree in degrees:
        with np.load(folder / f"states-{degree}.npz") as d:
            spaces.extend([(*a, degree) for a in d["spaces"]])
            fac.append(d["fac"])
            trace.append(d["trace"])
            residual.append(d["residual"])
            y = np.zeros((basis.n.size, fac[-1].shape[1]))
            y[d["modes"]] = d["sheet"]
            sheet.append(y)
            mask.extend([degree] * y.shape[1])
    fac = np.hstack(fac)
    keep = basis.n[:, None] <= mask
    shape = (len(C.radial_rule()["radius"]), len(basis.n), fac.shape[1])
    path = folder / "driven.npy"
    tmp = path.with_suffix(".partial.npy")
    data = np.lib.format.open_memmap(tmp, mode="w+", dtype=float, shape=shape)
    del data
    for i in range(shape[0]):
        with np.load(folder / f"sources-{i}.npz") as d:
            values = d["source"].T @ fac
        data = np.load(tmp, mmap_mode="r+")
        data[i] = values * keep
        del data
    tmp.replace(path)
    _save(
        folder,
        "drives",
        0,
        start,
        fac=fac,
        sheet=np.hstack(sheet),
        spaces=spaces,
        trace=np.hstack(trace),
        residual=np.vstack(residual),
    )


def radial_scalars(folder, basis, radii, sheet):
    """Synthesize the radial Green solution on the leg quadrature."""
    rule = C.radial_rule()
    above, below = G._radial_rows(rule, radii)
    r = rule["radius"]
    ratio = r[None] / radii[:, None]
    P = np.empty((len(radii), *sheet.shape))
    for ell in range(1, DEGREE + 1):
        modes = np.flatnonzero(basis.n == ell)
        low = below * ratio**ell
        high = above * ratio ** (-ell - 1)
        kernel = MU0 * (low + high) * r[None] ** 2 / ((2 * ell + 1) * radii[:, None])
        stored = np.load(folder / "driven.npy", mmap_mode="r")
        values = stored[:, modes].copy()
        del stored
        field = (kernel @ values.reshape(len(r), -1)).reshape(len(radii), len(modes), -1)
        scalar = MU0 * RI / (2 * ell + 1) * (RI / radii) ** (ell + 1)
        P[:, modes] = field + scalar[:, None, None] * sheet[modes]
    return P


RINGS = [("upper", t) for t in TAU] + [("closed", u) for u in CLOSED]
RIM_TAU = (0.0001, 0.0003)


def leg_rule(field, kind, label, nodes):
    """Integrate dr outward with z^2 = (apex-r)/(apex-R_I)."""
    sep = G.separatrix_magnetic_latitude(field, RI, RM)
    if kind == "upper":
        latitude = np.rad2deg(np.arccos(np.cos(np.deg2rad(sep)) * np.sqrt(1 - label**2)))
        apex = float(G.apex_radius(field, latitude, RI)) if label else RM
        top = np.sqrt((apex - RM) / (apex - RI))
    elif kind == "closed":
        apex = RI + label * (RM - RI)
        latitude = G.separatrix_magnetic_latitude(field, RI, apex)
        top = 0.0
    else:
        raise ValueError("Expected an upper leg or a closed line.")
    z, w = np.polynomial.legendre.leggauss(nodes)
    z = top + (1 - top) * (z + 1) / 2
    radii = RI + (apex - RI) * (1 - z**2)
    dr = (apex - RI) * (1 - top) * w * z
    return latitude, apex, radii, dr


def apply_currents(field, r, parts, sheets, columns, fac, items=C.ITEMS):
    """Insert the contracted area and line currents on one shell."""
    for region, part in zip(C.REGIONS, (*parts, *sheets), strict=True):
        ids, jr = C.active_current(field, items, region, r, part, columns)
        values = fac[ids].T @ jr
        if "line_weight" in part:
            part["current"] = r**2 * values
        else:
            part["jr"] = values.reshape(-1, *part["solid_angle"].shape)


def path(folder, ring, nodes, refinement=1, offset=0, *, items=C.ITEMS, rows=(C.CAP, C.BAND)):
    """Trace outward legs and reverse the northern closed leg."""
    start = time.perf_counter()
    field, reference = fields(fixed_igrf=True)
    with np.load(folder / "drives-0.npz") as data:
        fac, sheet = data["fac"], data["sheet"]
    basis = SHBasis(DEGREE, DEGREE)
    k = np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]
    kind, label = (RINGS + [("upper", t) for t in RIM_TAU])[ring]
    upper = kind == "upper"
    sep = G.separatrix_magnetic_latitude(field, RI, RM)
    latitude, apex, radii, dr = leg_rule(field, kind, label, nodes)
    P = radial_scalars(folder, basis, radii, sheet)
    columns = C.AZIMUTH
    longitude = (offset + np.arange(columns) * (360.0 / columns)) % 360
    position, _ = A.apex_surface(field, np.full(columns, apex), longitude)
    targets = A.descending_crossings(field, position, radii)
    cap, band = rows[0] * refinement, rows[1] * refinement
    stub = items[:1]
    stream = A.quadratures(field, stub, RI, RM, radii, cap, band, columns)
    base = G.gap_cap_footprints(reference, stub, RI, RM, cap, columns)
    total = np.zeros((2, columns, fac.shape[1]))
    imposed = np.zeros((2, columns, 2))
    for i, (grids, (parts, sheets)) in enumerate(zip(targets, stream, strict=True)):
        r = radii[i]
        apply_currents(field, r, parts, sheets, columns, fac, items)
        ref = G.gap_shell_quadrature(reference, stub, RI, RM, r, base, band)
        original, pulled, rim = G._pulled_back(parts, sheets, *ref)
        x, q = G._shell_points(parts, sheets, r)
        u, _ = G._shell_points(original, ref[1], r)
        if upper:
            t = label
            cosine = np.sqrt(1 - r / RM * (1 - t**2))
        else:
            pivot = G.separatrix_magnetic_latitude(field, RI, r)
            t = G.crossing_cosine(latitude, pivot) / G.crossing_cosine(sep, pivot)
            t *= original[1]["rule"]["tau_max"]
            cosine = t
        signed = np.repeat([-cosine, cosine], columns)
        phi = np.tile(longitude, 2)
        indices = np.repeat([0, 3] if upper else [1, 2], columns)
        chi = gap_voltage._line_potential(pulled, rim, r, indices, t, signed, phi)
        dipole, _ = G._shell_crossings(reference, np.rad2deg(np.arcsin(signed)), phi, r)
        a = np.vstack([G._shell_vectors(grid) for grid in grids])
        b = G._shell_vectors(dipole)
        if offset:
            for j in range(len(a)):
                chi[j] += gap_voltage._line_correction(x, u, q, columns, a[j], b[j], phi[j])
        else:
            chi += row_work.correction(x, u, q, columns, targets=(a, b))
        total += dr[i] * MU0 * r**2 * chi.reshape(total.shape)
        for j, grid in enumerate(grids):
            B = np.asarray(field.evaluate(grid, r))
            for rows, projection in W.sheet_blocks(basis, grid, B[1:] / B[0]):
                total[j, rows] += dr[i] * (projection @ P[i])
                imposed[j, rows, 0] += dr[i] * projection[:, k] * r / 2
    if upper:
        for j, sign in enumerate((-1, 1)):
            imposed[j, :, 1] = V._drive(sign * label, np.deg2rad(longitude))
    total = total.reshape(2, columns, -1, 2) + imposed[:, :, None, :]
    residual = total.reshape(2 * columns, -1, 2) if upper else total[0] - total[1]
    if not np.isfinite(residual).all():
        raise ValueError("Invalid voltage residual.")
    tag = f"leg-{nodes}-{refinement}-{offset}"
    _save(folder, tag, ring, start, imposed=imposed, residual=residual, longitude=longitude)


def report(folder, old):
    """Compare ring maxima and RMS on a fixed voltage scale."""
    with np.load(folder / "drives-0.npz") as data:
        spaces = [tuple(a.tolist()) for a in data["spaces"]]
        trace = data["trace"].reshape(-1, len(spaces), 2)
        solve = data["residual"]
        fac = data["fac"]
        sheet = data["sheet"]
    with np.load(folder / f"leg-16-1-0-{TAU.index(0.6)}.npz") as d:
        scale = np.max(abs(d["imposed"]), axis=(0, 1))
    residuals, checks, peaks = [], {}, []
    for i, (kind, t) in enumerate(RINGS):
        with np.load(folder / f"leg-16-1-0-{i}.npz") as d:
            raw = d["residual"]
            peaks.append(float(d["peak"]))
        residuals.append(raw / scale)
        for name in ("32-1-0", "16-2-0", "32-2-0"):
            filename = folder / f"leg-{name}-{i}.npz"
            if filename.exists():
                with np.load(filename) as d:
                    change = np.max(abs(d["residual"] - raw), axis=0) / scale
                    peaks.append(float(d["peak"]))
                checks[f"{kind} {t} {name}"] = dict(
                    all_max=change.max(axis=0).tolist(), finest=change[len(SPACES) - 1].tolist()
                )
    from experiments.gap_native import production_sensitivity as S

    common = [spaces.index((m, p, 6, 80)) for m, p in S.SPACES]
    ids = [C.ITEMS.index(a) for a in C.O.gap_current_items(3, 6, 9)]
    columns = np.ravel([[2 * i, 2 * i + 1] for i in common])
    agreement = {}
    with np.load(old / "lines-0.npz") as d:
        for key, values in (("fac", fac[ids]), ("sheet", sheet)):
            delta = values[:, columns] - d[key]
            agreement[key] = (np.linalg.norm(delta, axis=0) / np.linalg.norm(d[key], axis=0)).max()
    base = M.magnetic_operators(old, C.radial_rule())
    full = M.magnetic_operators(folder, C.radial_rule())
    for key in ("H", "toroidal", "F", "P_inner", "P_outer"):
        reduced = full[key][ids]
        if key in ("H", "toroidal"):
            reduced = reduced[:, ids]
        agreement[key] = np.linalg.norm(reduced - base[key]) / np.linalg.norm(base[key])
    del full, base
    fixed = []
    for group, i in enumerate((len(TAU) + 2, TAU.index(0.6), TAU.index(0.06))):
        with np.load(folder / f"leg-16-2-37-{i}.npz") as d:
            offset = d["residual"]
            peaks.append(float(d["peak"]))
        with np.load(folder / f"leg-16-1-37-{i}.npz") as d:
            change = (d["residual"] - offset) / scale
        with np.load(old / f"paths-16-{group}.npz") as d:
            diff = offset[:, common] - d["residual"].reshape(offset[:, common].shape)
        agreement[f"offset_{group}"] = np.max(abs(diff) / scale, axis=(0, 1)).tolist()
        with np.load(old.parent / f"paths-16-{group}.npz") as d:
            fine = d["residual"].reshape(-1, 2)
        fixed.append(
            dict(
                group=group,
                fixed_1_6_6_80_104_to_208_shells_max_change=np.max(
                    abs(fine - offset[:, 0]) / scale, axis=0
                ).tolist(),
                test_rows_change_max=np.max(abs(change), axis=(0, 1)).tolist(),
                offset_finest_max=np.max(abs(offset[:, len(SPACES) - 1]) / scale, axis=0).tolist(),
            )
        )
    maxima = np.array([np.max(abs(r), axis=0) for r in residuals])
    rms = np.array([np.sqrt(np.mean(r**2, axis=0)) for r in residuals])
    upper = len(TAU)
    levels = []
    for j, space in enumerate(spaces):
        levels.append(
            dict(
                m_p_c_n=space,
                trace_max=np.max(abs(trace[:, j]), axis=0).tolist(),
                trace_rms=np.sqrt(np.mean(trace[:, j] ** 2, axis=0)).tolist(),
                upper_max=maxima[:upper, j].tolist(),
                closed_max=maxima[upper:, j].tolist(),
                upper_rms=rms[:upper, j].tolist(),
                closed_rms=rms[upper:, j].tolist(),
            )
        )
    return dict(
        drive=["model-x 1 T impulse", "B.14 1 kV switch"],
        scales_Wb_V=scale.tolist(),
        upper_tau=TAU,
        closed_height=CLOSED,
        longitude_samples=C.AZIMUTH,
        trace_samples=len(trace),
        peak_paths_MiB=max(peaks),
        max_relative_solve=solve.max(axis=0).tolist(),
        common_space_checks=agreement,
        offset_controls=fixed,
        quadrature_changes=checks,
        levels=levels,
    )


if __name__ == "__main__":
    folder, stage = Path(sys.argv[1]), sys.argv[2]
    if stage == "solve":
        impulses(folder, int(sys.argv[3]))
    elif stage == "project":
        project_sources(folder)
    elif stage == "path":
        path(folder, *map(int, sys.argv[3:]))
    elif stage == "report":
        print(json.dumps(report(folder, Path(sys.argv[3])), allow_nan=False))
    else:
        raise ValueError("Unknown voltage test.")
