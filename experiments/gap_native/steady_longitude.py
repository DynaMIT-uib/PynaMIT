"""Refine longitude in the steady two-surface IGRF problem.

Use the same physical currents and voltage tests as the inductive
solve. At zero frequency the magnetic coordinates can be omitted
entirely. Keep all cap slopes independent of the belt slopes.
"""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve
from scipy.linalg.lapack import dgecon
from scipy.special import eval_jacobi

from experiments.gap_native import apex_shells as A
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_igrf as U
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native import static_rim as T
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.radial_report import projected_errors
from experiments.gap_native.rim_identity import current_indices
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import (
    _load_integrals,
    gap_grazing_gradient,
    load_spline,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

ALIGNED = 12
CAP = 28
ITEMS = gap_current_items(ALIGNED, 8, CAP)
COLUMNS = 64


def jacobi_profile(k, m, t):
    """Orthogonalize for (1-t)^m, keeping both endpoint signs."""
    return np.sqrt(2 * k + 1) * eval_jacobi(k, m, 0, 2 * t - 1)


def profiles(jacobi, items=ITEMS):
    """Leave the closed, zonal and line profiles unchanged."""
    return [
        (
            kind,
            partial(jacobi_profile, k, m) if jacobi and m and kind in ("north", "south") else k,
            m,
            phase,
        )
        for kind, k, m, phase in items
    ]


def trace(folder, jacobi):
    """Obtain the signed normal field at the upper crossings."""
    folder.mkdir()
    U.upper(
        folder, 16, ALIGNED, CAP, 8, 64, COLUMNS, 12, 48, 1, nested=True, items=profiles(jacobi)
    )
    with np.load(folder / "signed-64-64.npz") as top:
        net = top["jr"] @ top["area"] + top["sheet_current"] @ top["sheet_weight"]
    np.savez(folder / "balance", net=net, measured=net, jacobi=jacobi, rows=64, local=False)
    print("Current coordinates", len(net))


def signed_surface(rows, items, columns=COLUMNS):
    """Return the two upper branches, omitting volume samples."""
    # Retain only the signed crossing geometry. Evaluate the
    # prescribed radial currents a few rings at a time.
    field, _ = fields(fixed_igrf=True)
    top = A.upper_crossings(field, items[:1], RI, RM, rows, columns)
    top["gradient_map"] = gap_grazing_gradient(top, columns)
    grid = top.pop("grid")
    del top["sheet_grid"], top["jr"]
    longitude = 360 * np.arange(columns) / columns
    lines = [
        G.sheet_current_matrix(items, longitude, "sheet_" + side).T for side in ("south", "north")
    ]
    top["sheet_current"] = np.hstack(lines) * np.tile(U.sheet_factor(field, columns), 2)
    return dict(theta=grid.theta, phi=grid.phi, **top)


def radial_currents(top, items):
    """Yield j_r in successive strips of complete latitude rings."""
    columns = len(top["sheet_weight"]) // 2
    longitude = 360 * np.arange(columns) / columns
    for start in range(0, len(top["area"]), columns * 16):
        side = "south" if top["branch"][start] < 0 else "north"
        block = slice(start, start + columns * 16)
        rule = dict(tau=top["tau"][block][::columns], longitude=longitude)
        values = G.fac_rule_matrix(items, rule, side, None)
        values *= top["field"][0, block, None]
        yield block, values


def local_grid(folder, rows, *, currents=ITEMS):
    """Refine the upper quadrature at fixed balanced lower currents."""
    if rows < 16 or rows % 16:
        raise ValueError("Trace a whole number of 16-ring strips per leg.")
    folder.mkdir()
    with np.load(folder.parent / "balance.npz") as data:
        net = data["net"]
        jacobi = bool(data["jacobi"])
    items = profiles(jacobi, currents)
    top = signed_surface(rows, items)
    total = top["sheet_current"] @ top["sheet_weight"]
    store = np.lib.format.open_memmap(
        folder / "radial.npy", mode="w+", shape=(len(top["area"]), len(items))
    )
    for block, values in radial_currents(top, items):
        total += top["area"][block] @ values
        store[block] = values
    del store
    mismatch = np.linalg.norm(total - net) / np.linalg.norm(net)
    print("relative change of total current functional", mismatch)
    np.savez(folder / f"signed-{rows}-64", **top)
    np.savez(folder / "balance", net=net, jacobi=jacobi, rows=rows, measured=total, local=True)


def surface(folder, order, degree, first, *, accumulate=False):
    """Integrate the upper voltage tests without magnetic moments."""
    with np.load(folder / "balance.npz") as data:
        rows = int(data["rows"])
        spline = load_spline(degree) if bool(data["local"]) else None
        net = data["measured"]
    with np.load(folder / f"signed-{rows}-64.npz") as data:
        top = dict(data)
    jr = np.load(folder / "radial.npy", mmap_mode="r") if spline is not None else top["jr"].T
    area = top["area"]
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    count = (2 * degree - 1) * (2 * order + 1) - 1
    target = folder / ("surface.npz" if accumulate else f"strip-{first}.npz")
    if accumulate and first:
        with np.load(target) as previous:
            if (previous["order"], previous["degree"], previous["stop"]) != (order, degree, first):
                raise ValueError("Complete the preceding voltage strip first.")
            K, J = previous["K"], previous["J"]
    else:
        K = np.zeros((count, count))
        J = np.zeros((count, len(net)))
    means = np.zeros(count)
    stop = first + 1024
    if first < 0 or stop > len(area) or first % 1024:
        raise ValueError("Use complete strips of sixteen rings.")
    for j in range(first, stop, 96):
        block = slice(j, min(j + 96, stop))
        values, rim, work, _ = _load_integrals(
            top, block, density[block], order, degree, None, spline=spline
        )
        K += work
        del work
        source = values * area[block]
        J += source @ jr[block]
        means += source.sum(axis=1)
    if first == 0:
        J += (rim * top["sheet_weight"]) @ top["sheet_current"].T
    J -= np.outer(means / area.sum(), net)
    np.savez(target, K=K, J=J, stop=stop, order=order, degree=degree)


def combine(folder, order, degree):
    """Add all latitude strips before solving for the load."""
    count = (2 * degree - 1) * (2 * order + 1) - 1
    K = np.zeros((count, count))
    J = np.zeros((count, len(ITEMS)))
    with np.load(folder / "balance.npz") as data:
        rows = int(data["rows"])
    for first in range(0, 2 * rows * COLUMNS, 1024):
        with np.load(folder / f"strip-{first}.npz") as d:
            K += d["K"]
            J += d["J"]
    np.savez(folder / "surface", K=(K + K.T) / 2, J=J, order=order, degree=degree)


def voltage(folder, order, degree):
    """Eliminate the voltage in a selected subspace of upper tests."""
    with np.load(folder / "balance.npz") as data:
        free = S.balanced(data["net"])
        local = bool(data["local"])
        points = 2 * int(data["rows"]) * COLUMNS
    with np.load(folder / "surface.npz") as data:
        if int(data.get("stop", points)) != points:
            raise ValueError("The voltage integral is incomplete.")
        if local and int(data["degree"]) != degree:
            raise ValueError("Resolve each voltage spline space separately.")
        ids = S.load_indices(order, degree, int(data["order"]), max_degree=int(data["degree"]))
        if int(data["order"]) == order and int(data["degree"]) == degree:
            K = data["K"]
            J = data["J"] @ free
        else:
            K = data["K"][np.ix_(ids, ids)]
            J = data["J"][ids] @ free
        del free
    if local:
        scale = np.sqrt(K.diagonal())
        K /= scale[:, None]
        K /= scale
        factor = cho_factor(K.T, overwrite_a=True)
        phi = cho_solve(factor, J / scale[:, None], overwrite_b=True) / scale[:, None]
        del factor
    else:
        phi = cho_solve(cho_factor(K.T, overwrite_a=True), J)
    np.savez(folder / f"upper-{order}-{degree}", phi=phi, D=J.T @ phi)


def reduced_work(folder, stream):
    """Eliminate the shared rim values after all three regions."""
    reduced = folder / f"o{stream}"
    n = len(ITEMS) - 1
    total = n + 4 * stream + 1
    D = np.zeros((total, total))
    f = np.zeros(total, complex)
    for region in ("south-36", "belt-32", "north-36"):
        with np.load(reduced / f"{region}.npz") as sheet:
            D += sheet["D"]
            f += sheet["f"]
    return F.eliminate(D, f, n)[:2]


def scaled_solve(D, f, ids):
    """Compare both phases and estimate the scaled conditioning."""
    s = np.sqrt(D.diagonal()[ids])
    A = D[np.ix_(ids, ids)] / np.outer(s, s)
    b = np.column_stack((f[ids].real, f[ids].imag)) / s[:, None]
    # Factor the contiguous transpose. Its infinity norm
    # equals the original one-norm. Preserve the Hall sign.
    norm = np.linalg.norm(A, 1)
    factor = lu_factor(A.T, overwrite_a=True)
    rcond, info = dgecon(factor[0], norm, norm="I")
    if info or rcond <= 0:
        raise ValueError("Unresolved stationary work.")
    x = lu_solve(factor, b, trans=1)
    return (x[:, 0] + 1j * x[:, 1]) / s, 1 / rcond


def solve(folder, stream, order, degree):
    """Restrict aligned modes while retaining all surface tests."""
    with np.load(folder / "balance.npz") as d:
        free = S.balanced(d["net"])
        rows = int(d["rows"])
        spline = load_spline(degree) if bool(d["local"]) else None
    pivot = np.argmax(np.count_nonzero(free, axis=1))
    D, f = reduced_work(folder if spline is None else folder.parent, stream)
    with np.load(folder / f"upper-{order}-{degree}.npz") as upper:
        D += upper["D"]
        phi = upper["phi"]
    orders = (6, 8, 10, 12)
    runs = {}
    for m in orders:
        x = np.zeros((len(f), len(T.DEGREES)), complex)
        cond = []
        for j, p in enumerate(T.DEGREES):
            keep = current_indices(dict(pivot=pivot), ALIGNED, CAP, p, m)
            ids = keep[keep < len(f)]
            x[ids, j], k = scaled_solve(D, f, ids)
            cond.append(k)
        # P_k^(m,0)(-1) and P_k(-1) share the value (-1)^k.
        report, traces = T.steady_traces(
            folder / f"signed-{rows}-64.npz",
            ITEMS,
            order,
            degree,
            phi @ x,
            free @ x,
            spline=spline,
        )
        inside, outside = projected_errors(
            traces["direct"], traces["predicted"], traces["br"], traces["longitude"], m
        )
        report.update(
            condition=cond, in_span_nA_m2=inside.tolist(), outside_nA_m2=outside.tolist()
        )
        print(
            "order",
            m,
            "cond",
            np.round(np.log10(cond), 2),
            "error",
            np.round(report["current_error_nA_m2"], 7),
            "inside",
            np.round(inside, 7),
            flush=True,
        )
        np.savez(folder / f"wind-{stream}-{order}-{degree}-{m}", **traces, x=x)
        runs[m] = report
    record = dict(stream=stream, order=order, degree=degree, cap=T.DEGREES, runs=runs)
    (folder / f"wind-{stream}-{order}-{degree}.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    stage, dest, *args = sys.argv[1:]
    root = Path(dest)
    if stage == "trace":
        trace(root, bool(int(args[0])))
    elif stage == "lower":
        with np.load(root / "balance.npz") as config:
            items = profiles(bool(config["jacobi"]))
        F.geometry(
            root, root / "lower", int(args[0]), 56, items=items, polar=True, balance="balance.npz"
        )
    elif stage == "integrate":
        i = int(args[0])
        F.integrate(
            root,
            root / "lower",
            32 if i in (1, 2) else 36,
            i,
            maximum_order=20,
            magnetic_degree=0,
            balance="balance.npz",
        )
    elif stage == "eliminate":
        stream = int(args[0])
        reduced = root / f"o{stream}"
        reduced.mkdir(exist_ok=True)
        side = args[1]
        T.lower(root / "lower", side, 32 if side == "belt" else 36, reduced, stream, items=ITEMS)
    elif stage == "local":
        local_grid(root, int(args[0]))
    elif stage == "surface":
        surface(root, *map(int, args))
    elif stage == "accumulate":
        surface(root, *map(int, args), accumulate=True)
    elif stage == "combine":
        combine(root, *map(int, args))
    elif stage == "voltage":
        voltage(root, *map(int, args))
    elif stage == "solve":
        solve(root, *map(int, args))
    else:
        raise ValueError(stage)
