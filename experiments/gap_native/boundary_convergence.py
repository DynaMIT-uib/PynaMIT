"""Evaluate the lower closure once across nested IGRF currents.

Use the lower nodes and complete sheet-sheet resistance from the
degree-80 production_sensitivity run. Only the field-aligned
columns and their two distinct Hall couplings require new work.
Keep the correction by source region and differentiate on all
four target parts, retaining both separately weighted rims.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid

from experiments.gap_native import current_convergence as C
from experiments.gap_native import operators as O
from experiments.gap_native import row_work, sheet_work
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import DEGREE, _save, peak_mib
from experiments.gap_native.production_boundary import CAP
from pynamit.simulation.electrodynamics import gap_inductance as G


def geometry(old):
    """Read the magnetic positions, flux and area in region order."""
    parts = []
    for i in range(6):
        with np.load(old / f"part-{i}.npz") as d:
            grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
            part = dict(grid=grid, field=d["field"])
            if i < 4:
                part["solid_angle"] = d["solid_angle"]
            else:
                part["line_weight"] = d["line_weight"]
            parts.append(part)
    if parts[0]["solid_angle"].shape != (CAP, C.COLUMNS):
        raise ValueError("Expected the production_sensitivity footprint rule.")
    return parts


def correction(folder, old, i, items=C.ITEMS):
    """Integrate the regular kernel difference from one source part."""
    start = time.perf_counter()
    field, reference = fields(fixed_igrf=True)
    caps = G.gap_cap_footprints(reference, items[:1], RI, RM, CAP, C.COLUMNS)
    parts = geometry(old)
    closed = parts[1]["solid_angle"].shape[0]
    ref = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, caps, closed)
    x = np.vstack([G._shell_vectors(p["grid"]) for p in parts])
    u, _ = G._shell_points(*ref, RI)
    p = parts[i]
    first = sum(a["grid"].theta.size for a in parts[:i])
    rows = slice(first, first + p["grid"].theta.size)
    ids, q = C.active_current(field, items, C.REGIONS[i], RI, p, C.COLUMNS)
    q *= p["solid_angle"].ravel() if i < 4 else p["line_weight"]
    value = row_work.correction(x[rows], u[rows], q, C.COLUMNS, targets=(x, u))
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite kernel correction.")
    np.save(folder / f"potential-{i}.npy", value.T)
    _save(folder, "correction", i, start, ids=ids)


def closure(folder, old, available=C.ITEMS):
    """Compute K_theta and K_phi on the lower sphere in A per m."""
    field, reference = fields(fixed_igrf=True)
    parts = geometry(old)
    caps = G.gap_cap_footprints(reference, available[:1], RI, RM, CAP, C.COLUMNS)
    closed = parts[1]["solid_angle"].shape[0]
    ref = G.gap_shell_quadrature(reference, available[:1], RI, RM, RI, caps, closed)
    indices = []
    for i in range(6):
        with np.load(folder / f"correction-{i}.npz") as d:
            indices.append(d["ids"])
    nodes = sum(p["grid"].theta.size for p in parts)
    for first in range(0, len(available), BLOCK):
        if (folder / f"closure-{first}.npz").exists():
            continue
        start = time.perf_counter()
        items = available[first : first + BLOCK]
        potential = np.zeros((len(items), nodes))
        for i, (region, p, ids) in enumerate(zip(C.REGIONS, parts, indices, strict=True)):
            keep = np.flatnonzero((ids >= first) & (ids < first + len(items)))
            take = ids[keep] - first
            jr = np.zeros((len(items), p["grid"].theta.size))
            if keep.size:
                potential[take] += np.load(folder / f"potential-{i}.npy", mmap_mode="r")[keep]
                local, value = C.active_current(field, items, region, RI, p, C.COLUMNS)
                if not np.array_equal(local, take):
                    raise ValueError("Different correction and current indices.")
                jr[take] = value
            if i < 4:
                p["jr"] = jr.reshape(len(items), *p["solid_angle"].shape)
            else:
                p["current"] = jr * RI**2
        K = G.gap_closure_sheet_by_subtraction(
            parts[:4], parts[4:], *ref, RI, "inner", correction=potential.T
        )
        values = np.concatenate([k.reshape(2, len(items), -1) for k in K], axis=2)
        if not np.isfinite(values).all():
            raise ValueError("Invalid closure.")
        np.save(folder / f"sheet-{first}.npy", values.transpose(0, 2, 1).copy())
        _save(folder, "closure", first, start, count=len(items))
        del values, K, potential
        if peak_mib() > 400:
            break


BLOCK = 16


def resistance(field):
    """Return the horizontal resistance for 5 S Pedersen, 8 S Hall."""
    unit = field / np.linalg.norm(field, axis=0)
    return np.asarray(
        O.perpendicular_resistance_tensor(*O.conductance_to_resistance(5.0, 8.0), unit)
    )[1:, 1:]


def lower_blocks(folder, old, items=C.ITEMS):
    """Integrate K_test dot R K and minus K_test dot E_wind."""
    start = time.perf_counter()
    with np.load(old / "nodes-0.npz") as d:
        grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
        wind, area, R = d["wind"], d["area"], resistance(d["field"])
    basis = SHBasis(DEGREE, DEGREE)
    n = len(items)
    shape = (2, len(area), n)
    path = folder / "closure.npy"
    tmp = path.with_suffix(".partial.npy")
    data = np.lib.format.open_memmap(tmp, mode="w+", dtype=float, shape=shape)
    del data
    for i in range(0, len(area), 2048):
        rows = slice(i, i + 2048)
        data = np.load(tmp, mmap_mode="r+")
        for j in range(0, n, BLOCK):
            with np.load(folder / f"closure-{j}.npz") as d:
                if d["count"] != min(BLOCK, n - j):
                    raise ValueError("Wrong number of currents.")
            data[:, rows, j : j + BLOCK] = np.load(folder / f"sheet-{j}.npy", mmap_mode="r")[
                :, rows
            ]
        del data
    tmp.replace(path)
    ff = np.zeros((n, n))
    fe = np.zeros((n, len(basis.n)))
    ef = np.zeros_like(fe)
    source = np.zeros(n, complex)
    for rows, sheet in sheet_work.sheet_blocks(basis, grid, batch=128):
        K = np.load(path, mmap_mode="r")[:, rows].copy()
        tensor = R[:, :, rows] * area[rows]
        RK = np.einsum("abp,bpk->apk", tensor, K).reshape(-1, n)
        RTK = np.einsum("bap,bpk->apk", tensor, K).reshape(-1, n)
        K = K.reshape(-1, n)
        S = sheet.reshape(-1, len(basis.n))
        ff += K.T @ RK
        fe += RTK.T @ S
        ef += RK.T @ S
        source -= K.T @ (wind[:, rows] * area[rows]).ravel()
        if rows.start % 4096 == 0:
            print(rows.start, peak_mib(), flush=True)
            if peak_mib() > 520:
                raise MemoryError("Reduce the sheet integration block.")
    _save(folder, "lower", 0, start, ff=ff, fe=fe, ef=ef.T, wind=source)


def check(folder, old):
    """Check the common Hall blocks and load conditioning."""
    with np.load(old / "upper-0.npz") as d:
        free, upper = d["Q"], d["D"]
    ids = [C.ITEMS.index(a) for a in O.gap_current_items(3, 6, 9)]
    Q = np.zeros((len(C.ITEMS), free.shape[1]))
    Q[ids] = free
    n = len(upper)
    with np.load(old / "wind-0.npz") as d:
        wind = d["source"][:n]

    def relative(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    with np.load(folder / "upper-3.npz") as top:
        test = dict(upper=relative(Q.T @ top["D"] @ Q, upper))
    with np.load(folder / "lower-0.npz") as d:
        path = old / "load-transpose.npy"
        full = np.load(path, mmap_mode="r").T
        test["ff"] = relative(Q.T @ d["ff"] @ Q, full[:n, :n] - upper)
        test["ef"] = relative(d["ef"] @ Q, full[n:, :n])
        test["wind"] = relative(Q.T @ d["wind"], wind)
        del full
        prior = np.empty((n, DEGREE * (DEGREE + 2)))
        for j in range(0, prior.shape[1], 128):
            prior[:, j : j + 128] = np.load(path, mmap_mode="r")[n + j : n + j + 128, :n].T
        test["fe"] = relative(Q.T @ d["fe"], prior)
    checks = {}
    for name in ("3", "8-20", "8"):
        with np.load(folder / f"upper-{name}.npz") as d:
            K, J, D = d["K"], d["J"], d["D"]
            scaling = np.sqrt(np.diag(K))
            values = d["spectrum"]
            normalized = K / scaling[:, None] / scaling
            moment = J / scaling[:, None]
            other = moment.T @ np.linalg.solve(normalized, moment)
            checks[name] = dict(
                min=float(values[0]),
                condition=float(values[-1] / values[0]),
                rescaled=relative(other, D),
            )
            if name == "8":
                # Inspect upper dissipation on actual solved states.
                eig, U = np.linalg.eigh(normalized)
                worst = []
                for label in ("response", "mapped"):
                    with np.load(folder / f"{label}-8-6.npz") as y:
                        z = y["fac"]
                    power = np.sum(z.conj() * (D @ z), axis=0).real
                    projection = U.T @ (moment @ z)
                    resolved = abs(projection) ** 2 / eig[:, None]
                    weak = eig < eig[-1] * 1e-10
                    worst.append(
                        dict(
                            scaled=float(
                                np.max(
                                    abs(np.sum(z.conj() * (other @ z), axis=0).real / power - 1)
                                )
                            ),
                            eigen=float(np.max(abs(resolved.sum(axis=0) / power - 1))),
                            weakest_share=float(np.max(resolved[weak].sum(axis=0) / power)),
                        )
                    )
                checks[name]["dissipation"] = worst
    return dict(common_load_blocks=test, stiffness=checks)


if __name__ == "__main__":
    folder, old, stage = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if stage == "correction":
        correction(folder, old, int(sys.argv[4]))
    elif stage == "closure":
        closure(folder, old)
    elif stage == "check":
        print(json.dumps(check(folder, old), allow_nan=False))
    elif stage == "lower":
        lower_blocks(folder, old)
    else:
        raise ValueError("Unknown boundary stage.")
