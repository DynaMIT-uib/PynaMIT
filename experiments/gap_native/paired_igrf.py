"""Measure the paired boundary on the native 2020 IGRF charts.

Reuse the shell, lower-current and wind integrals of order_study.
The upper sheet, its magnetic moments and the reciprocal energy
are recomputed. Separate workers bound the peak resident memory.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M
from scipy.linalg import block_diag, lu_factor, lu_solve

from experiments.gap_native import common_checks as C
from experiments.gap_native import lower_igrf
from experiments.gap_native import order_study as S
from experiments.gap_native import paired_boundary as P
from experiments.gap_native import rim_dipole as R
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def native_grid(base, items, nodes=(64, 64)):
    """Read the existing signed chart, restricting radial sources."""
    rows, columns = nodes
    with np.load(base / f"signed-{rows}-{columns}.npz") as raw:
        top = {key: raw[key] for key in raw.files if key not in ("jr", "sheet_current")}
        for key in ("jr", "sheet_current"):
            top[key] = raw[key][: len(items)].copy()
    return top, P.paired_grid(top, columns)


def free_currents(items, net, width):
    """Retain both line tests unless their sum has infinite loss.

    The through line on every longitude harmonic remains free.
    Eliminate the largest zonal cap monopole as in order_study.
    """
    pivot = S.balance_pivot(net)
    keep = np.delete(np.arange(len(items)), pivot)
    if not width:
        return S.balanced(net), np.eye(len(keep))
    if items[pivot][0] not in ("north", "south"):
        raise ValueError("Balance the area sources with an ordinary cap mode.")
    cols = [i for i in keep if items[i][0] != "sheet_south"]
    amplitudes = np.eye(len(items))[:, cols]
    for k, i in enumerate(cols):
        if items[i][0] == "sheet_north":
            amplitudes[i + 1, k] = -1
    amplitudes[pivot] = -(net @ amplitudes) / net[pivot]
    return amplitudes, amplitudes[keep]


def common_check(base, folder, order, degree):
    """Compare the first three real phases with the potential solve."""
    items = gap_current_items(1, S.CLOSED, S.CAP)
    top, grid = native_grid(base, items)
    with np.load(base / "load-12-48.npz") as ref:
        amplitudes = S.balanced(ref["net"][: len(items)])
        phi = ref["phi"][:, : len(items)] @ amplitudes
        loss = phi.T @ ref["K"] @ phi
        moment = amplitudes.T @ ref["moment"][: len(items), SHBasis(24, 24).n <= 6]
    current = P.upper_work(top, grid, amplitudes, SHBasis(6, 6), order, degree, 0.0)
    report = dict(
        order=order,
        degree=degree,
        loss=np.linalg.norm(current["resistance"] - loss) / np.linalg.norm(loss),
        moment=np.linalg.norm(current["moment"] - moment) / np.linalg.norm(moment),
    )
    print(report)
    (folder / f"common-{order}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def upper(
    base,
    folder,
    aligned,
    order,
    degree,
    width,
    *,
    match_tilt=True,
    nodes=(64, 64),
    sheet_solver=P.upper_work,
):
    """Compute an independent surface solve for one truncation."""
    with np.load(base / "surface.npz") as src:
        cap = int(src["cap"]) if "cap" in src else S.CAP
        items = gap_current_items(aligned, S.CLOSED, cap)
        net = src["net"][: len(items)]
    top, grid = native_grid(base, items, nodes)
    free, convert = free_currents(items, net, width)
    field, _ = fields(fixed_igrf=True)
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    load = sheet_solver(
        top, grid, free, SHBasis(S.N, S.N), order, degree, width, offset, match_tilt=match_tilt
    )
    folder.mkdir()
    np.savez(folder / "upper", free=free, convert=convert, **load)
    spec = dict(
        aligned=aligned,
        cap=cap,
        order=order,
        degree=degree,
        width=width,
        apex_offset_m=offset,
        match_tilt=match_tilt,
        nyquist=float(load["omitted"]),
    )
    if "rim_slope" in top:
        spec.update(nodes=nodes, rim_slope=float(top["rim_slope"]))
    print(spec)
    (folder / "upper.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")


def circuits(base, folder, lower, cap_degree=S.SLOPE):
    """Assemble both magnetic mutual terms before the positive solve."""
    with np.load(folder / "upper.npz") as raw:
        free, convert = raw["free"], raw["convert"]
        resistance, moment, storage = raw["resistance"], raw["moment"], raw["storage"]
    nf, p = free.shape
    ell = SHBasis(S.N, S.N).n
    nh = len(ell)
    _, H, inner, outer = lower_igrf.open_magnetic_terms(base, S.N, np.arange(nf))
    lift = block_diag(free, np.eye(nh))
    H = lift.T @ H @ lift
    outer = lift.T @ outer
    moments = np.zeros_like(outer)
    moments[:p] = moment
    added, delta = G.gap_upper_sheet_work(ell, 4 * np.pi / (2 * ell + 1), outer, moments, RM)
    H += added
    outer += delta
    correction, v = P.magnetic_storage(storage, outer, ell)
    H += correction
    # The lower work used a single eliminated zonal cap source.
    saved = np.load(base / "Q.npy", mmap_mode="r")
    count = len(saved) - nh
    ns = (2 * lower + 1) * (1 + S.SLOPE + 2 * cap_degree) - 1
    if ns + count - 1 > saved.shape[1] or nf > count:
        raise ValueError("The requested lower currents are absent from the archive.")
    cols = np.r_[0 : nf - 1, count - 1 : count - 1 + ns]
    projection = saved[np.ix_(np.r_[0:nf, count : count + nh], cols)]
    if not np.allclose(projection[:nf, : nf - 1] @ convert, free, atol=1e-13):
        raise ArithmeticError("Inconsistent lower flux balance.")
    Q = np.zeros((p + nh, p + ns))
    Q[:p, :p] = np.eye(p)
    Q[p:, :p] = projection[nf:, : nf - 1] @ convert
    Q[p:, p:] = projection[nf:, nf - 1 :]
    lower_work = []
    for name in ("D", "belt"):
        original = np.load(base / f"{name}.npy", mmap_mode="r")[np.ix_(cols, cols)]
        work = np.empty((len(cols) + p - nf + 1,) * 2)
        work[:p, :p] = convert.T @ original[: nf - 1, : nf - 1] @ convert
        work[:p, p:] = convert.T @ original[: nf - 1, nf - 1 :]
        work[p:, :p] = original[nf - 1 :, : nf - 1] @ convert
        work[p:, p:] = original[nf - 1 :, nf - 1 :]
        lower_work.append(work)
    wind = np.load(base / "wind.npy")[cols]
    force = np.r_[convert.T @ wind[: nf - 1], wind[nf - 1 :]]
    return dict(
        free=free,
        Q=Q,
        H=H,
        correction=correction,
        v=v,
        outer=outer,
        inner=lift.T @ inner + delta * (RI / RM) ** ell,
        delta=delta,
        load=resistance,
        ion=lower_work[0],
        belt=lower_work[1],
        wind=force,
    )


def wind_response(system, restrict=None):
    """Solve for both winds, optionally in a nested FAC space."""
    p = system["free"].shape[1]
    Q, H, ion, load, force = (system[key] for key in ("Q", "H", "ion", "load", "wind"))
    if restrict is None:
        D = ion.copy()
        D[:p, :p] += load
    else:
        # Only the aligned currents change. Keep the lower
        # block without forming its dense identity matrix.
        r = restrict.shape[1]
        size = r + len(ion) - p
        D = np.empty((size, size))
        D[:r, :r] = restrict.T @ (ion[:p, :p] + load) @ restrict
        D[:r, r:] = restrict.T @ ion[:p, p:]
        D[r:, :r] = ion[p:, :p] @ restrict
        D[r:, r:] = ion[p:, p:]
        Q = np.column_stack((Q[:, :p] @ restrict, Q[:, p:]))
        force = np.r_[restrict.T @ force[:p], force[p:]]
    scale = np.sqrt(D.diagonal())
    inductance = Q.T @ H @ Q
    matrix = np.empty(D.shape, dtype=complex, order="F")
    matrix.real = D
    np.multiply(inductance, R.OMEGA[0], out=matrix.imag)
    del inductance
    matrix /= scale
    matrix /= scale[:, None]
    rhs = np.column_stack((force, force.conj())) / scale[:, None]
    y = lu_solve(lu_factor(matrix, overwrite_a=True), rhs) / scale[:, None]
    del matrix
    y[:, 1] = y[:, 1].conj()
    x = Q @ y
    residual = (D @ y + 1j * R.OMEGA * (Q.T @ (H @ x)) - force[:, None]) / scale[:, None]
    supplied = (y.conj().T @ force).real
    if restrict is not None:
        y = np.vstack((restrict @ y[:r], y[r:]))
    total = C.power(y, ion)
    loss = C.power(x[:p], load)
    report = dict(
        closed_MW=(0.5e-6 * C.power(y, system["belt"])).tolist(),
        sheet_MW=(0.5e-6 * total).tolist(),
        load_MW=(0.5e-6 * loss).tolist(),
        energy_MJ=(0.25e-6 * C.power(x, H)).tolist(),
        added_MJ=(0.25e-6 * C.power(x, system["correction"])).tolist(),
        residual=(C.norm(residual) / np.linalg.norm(force / scale)).tolist(),
        balance=abs((total + loss) / supplied - 1).tolist(),
    )
    if max(report["residual"] + report["balance"]) > 1e-8:
        raise ArithmeticError("Check the projected wind and power equations.")
    return report, dict(
        fac=x[:p],
        stream=y[p:],
        P=system["outer"].T @ x,
        v=system["v"].T @ x,
        field=system["free"] @ x[:p],
    )


def winds(base, folder, lower, cap_degree=S.SLOPE):
    """Compare eastward and westward waves and retain both solutions."""
    report, solution = wind_response(circuits(base, folder, lower, cap_degree))
    if cap_degree != S.SLOPE:
        report["lower_cap_degree"] = cap_degree
    report.update(lower=lower)
    print(report)
    np.savez(folder / "winds", **solution)
    (folder / "winds.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    command, source, destination, *args = sys.argv[1:]
    base, folder = Path(source), Path(destination)
    if command in ("upper", "unmatched"):
        upper(base, folder, *map(int, args[:3]), float(args[3]), match_tilt=command == "upper")
    elif command == "common":
        common_check(base, folder, *map(int, args))
    elif command == "winds":
        winds(base, folder, *map(int, args))
    else:
        raise ValueError(command)
