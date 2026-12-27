"""Test a finite field-aligned voltage drop at a common surface.

At the two upper ends use i = sign(B_r) gamma in A/Wb and
delta V = B_ref i / K, with K in S/m² referred to B_ref. The
same differential slope on both legs is a hypothesis for small
perturbations. The gap itself remains ideal. This experiment
does not assign an auroral plasma to the coupling radius.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe.constants import EARTH_RADIUS_M, MU0
from numpy.polynomial import legendre
from scipy.linalg import block_diag, solve_banded

from experiments.gap_native import common_pole as P
from experiments.gap_native import lower_reference as L
from experiments.gap_native import operators as O
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_identity as R
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native.common_checks import power
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.magnetic_continuity import MOMENT
from experiments.gap_native.surface_storage import IMPEDANCE
from pynamit.geomagnetism.field_lines import apex_surface
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

REFERENCE = O.BE * (O.RE / RM) ** 3
ORDER, CAP, CLOSED = 6, 28, 8
ITEMS = gap_current_items(ORDER, CLOSED, CAP)


def axial_voltage(period, conductance, count):
    """Test a common voltage and continuous b_phi separately.

    Use t = 1 - R_M q in [0, 1] from the join to the axis.
    Each row sums the equation over a control interval.
    The pole has F = 0. At the join either prescribe F from
    the closed tube or allow F to vary with zero end voltage.
    """
    t = np.linspace(0, 1, count + 1) ** 2
    h = np.diff(t)
    volume = (h + np.r_[0, h[:-1]]) / 2
    z = np.sqrt(t[:-1])
    u = 1 - t[:-1]
    m = np.sqrt(1 - RI * u / RM)
    p = 0j if period is None else 2j * np.pi / period
    low = 0.4 * m / (u * (1 + 3 * m**2))
    inertia = p * MU0 * RM * (m - z) / u**2
    cap = IMPEDANCE / (u * np.sqrt(1 + 3 * z**2))
    scale = 100 * MOMENT / (RI * RM)
    g = scale * m
    required = g[0] / (low[0] + inertia[0])
    upper_bound = 2 * scale / IMPEDANCE
    # The field-aligned voltage is the end reaction of the
    # gradient term. Use the original physical conductance.
    slope = 1 / (conductance * RM**2 * h)
    system = np.zeros((3, count), complex)
    system[1] = volume * (low + inertia + cap) + slope + np.r_[0, slope[:-1]]
    system[0, 1:] = system[2, :-1] = -slope[:-1]
    force = volume * g
    free = solve_banded((1, 1), system, force)
    interior = force[1:].astype(complex)
    interior[0] += slope[0] * required
    fixed = solve_banded((1, 1), system[:, 1:], interior)
    voltage = system[1, 0] * required - slope[0] * fixed[0] - force[0]
    return dict(
        conductance=conductance,
        period_s=period,
        intervals=count,
        closed_A=abs(required),
        bound_A=upper_bound,
        common_A=abs(free[0]),
        maximum_A=np.max(abs(free)),
        continuous_jump_V=2 * abs(voltage),
    )


def flux_loss(z, longitude, measure, order, cap):
    """Pair regular cap currents in the positive flux measure.

    Return the loss matrix at unit conductance for one leg.
    Columns follow the real longitude phases, then polynomial
    degree zero through cap-1. No 1/z factor remains.
    """
    phase = [np.ones(len(longitude))]
    for m in range(1, order + 1):
        phase.extend((np.cos(m * longitude), np.sin(m * longitude)))
    basis = legendre.legvander(2 * z - 1, cap - 1) * np.sqrt(2 * np.arange(cap) + 1)
    polar = (1 - z[:, None] ** 2) ** (np.repeat(np.arange(order + 1), [1] + [2] * order) / 2)
    values = np.einsum("zm,ml,zk->zlmk", polar, phase, basis)
    values *= np.sqrt(REFERENCE * measure)[:, :, None, None]
    rows = values.reshape(z.size * len(longitude), -1)
    return rows.T @ rows


def coordinates(net, p, loss):
    """Use finite-power trial functions and eliminate net current.

    A nonzero pole costs integral dz/z. A line costs infinite
    work in this measure. Both drop out of the form domain.
    Keep every closed mode and every finite cap polynomial.
    """
    block = P.cap_coordinates(CAP, CLOSED, bounded=True)
    keep = np.r_[: CLOSED + p, CLOSED + CAP : CLOSED + CAP + p]
    raw = block_diag(*([block[:, keep]] * (2 * ORDER + 1)))
    free = S.balanced(net @ raw)
    fac = raw @ free
    work = np.zeros((len(free), len(free)))
    columns = np.arange((2 * ORDER + 1) * CAP).reshape(-1, CAP)[:, :p].ravel()
    for leg in range(2):
        ids = (
            np.arange(len(free))
            .reshape(-1, CLOSED + 2 * p)[:, CLOSED + leg * p : CLOSED + (leg + 1) * p]
            .ravel()
        )
        work[np.ix_(ids, ids)] = loss[np.ix_(columns, columns)]
    return fac, free, free.T @ work @ free


def drop_limits(regular, p, longitude):
    """Evaluate outward i and its positive z derivative on both legs."""
    phases = regular.reshape(2 * ORDER + 1, CLOSED + 2 * p, -1)
    k = np.arange(p)
    samples = (-1) ** k * np.sqrt(2 * k + 1)
    value, slope = np.zeros((2, 2, len(longitude), regular.shape[-1]), complex)
    for j, phase in enumerate(phases):
        m = (j + 1) // 2
        angle = np.cos if j == 0 or j % 2 else np.sin
        wave = angle(m * longitude)[:, None]
        for leg, first in enumerate((CLOSED + p, CLOSED)):
            coeff = phase[first : first + p]
            value[leg] += (-1) ** leg * wave * (samples @ coeff)
            slope[leg] += (-1) ** leg * wave * ((-k * (k + 1) * samples) @ coeff)
    return value, slope


def sweep(root, base, lower, degrees, rows=64, columns=64):
    """Solve for both travelling winds with the same magnetic work."""
    field, _ = fields(fixed_igrf=True)
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    z, w = G._unit_gauss(rows)
    longitude = 2 * np.pi * np.arange(columns) / columns
    height = scale * z**2 / (1 - z**2)
    _, flux = apex_surface(
        field, RM + np.repeat(height, columns), np.tile(np.rad2deg(longitude), rows)
    )
    measure = (
        flux.reshape(rows, -1)
        * (2 * scale * z * w / (1 - z**2) ** 2)[:, None]
        * (2 * np.pi / columns)
    )
    loss = flux_loss(z, longitude, measure, ORDER, CAP)
    with np.load(base / "maps.npz") as data:
        net, H = data["net"], data["H"]
    with np.load(base / "trace.npz") as data:
        pivot, bands, phi = int(data["pivot"]), data["bands"], data["longitude"]
    with np.load(lower / "reduced.npz") as data:
        D, f = data["D"], data["f"]
    nh = len(D) + 1 - len(net)
    reports, winds = [], []
    for p in degrees:
        fac, free, added = coordinates(net, p, loss)
        Q = block_diag(np.delete(fac, pivot, axis=0), np.eye(nh))
        magnetic = Q.T @ H @ Q
        passive = Q.T @ D @ Q
        force = Q.T @ f
        nf = len(added)
        for K in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6):
            resistance = passive.copy()
            resistance[:nf, :nf] += added / K
            y, error = L.solve(magnetic, resistance, force)
            x = Q @ y
            work = power(x, D)
            extra = power(y[:nf], added) / K
            balance = np.max(abs((work + extra) / (x.conj().T @ f).real - 1))
            values, slopes = drop_limits(free @ y[:nf], p, phi)
            voltage = REFERENCE / K * values
            derivative = REFERENCE / K * slopes
            current = bands @ x
            report = dict(
                cap=p,
                conductance=K,
                residual=error,
                balance=balance,
                access_MW=(0.5e-6 * extra).tolist(),
                drop_V=R.longitude_rms(voltage.transpose(2, 0, 1)).tolist(),
                jump_V=R.longitude_rms((voltage[1] - voltage[0]).T).tolist(),
                slope_V=R.longitude_rms(derivative.transpose(2, 0, 1)).tolist(),
                band_A_rad=R.longitude_rms(current.transpose(3, 0, 1, 2)).tolist(),
            )
            print(
                p,
                K,
                error,
                balance,
                np.max(report["drop_V"]),
                np.max(report["jump_V"]),
                np.max(report["slope_V"]),
            )
            reports.append(report)
            winds.append(x)
    # The ordinary common law, with both current sheets free.
    x, error = L.solve(H, D, f)
    winds.append(x)
    reports.append(dict(cap=CAP, conductance=None, residual=error, access_MW=[0, 0]))
    np.save(root, np.column_stack(winds))
    root.with_suffix(".json").write_text(json.dumps(reports, allow_nan=False) + "\n")


def lower_heat(output, folder, x, order):
    """Recover regional heating and wind work in MW.

    Undo elimination of the lower stream. The forced part of
    that current does work even at fixed magnetic coordinates.
    """
    n = len(ITEMS) - 1
    nm = len(x) - n
    h = n + 2 * (2 * order + 1) - 1
    mixed = np.zeros((h + nm, h + nm))
    wind = np.zeros(h + nm, complex)
    regions = (("south", 36), ("belt", 32), ("north", 36))
    for region, degree in regions:
        matrix, rhs, lift, offset = F.region_work(folder, region, degree, order, items=ITEMS)
        mixed += matrix
        wind += rhs
        np.savez(output / f"lift-{region}", lift=lift, offset=offset)
        del lift, matrix
    _, _, X, offset = F.lower_equations(mixed, wind, n, nm)
    z = np.vstack((x[:n], X @ x + offset[:, None]))
    del mixed, X
    received = np.zeros(x.shape[1])
    projection = np.zeros_like(x[n:])
    losses = []
    for region, degree in regions:
        with np.load(output / f"lift-{region}.npz") as data:
            slopes = data["lift"] @ z + data["offset"][:, None]
        with np.load(folder / f"{region}.npz") as data:
            width = len(F.profiles(region, int(data["degree"])))
            edge, local = F.local_columns(width, len(F.profiles(region, degree)), order)
            y = np.zeros((len(data["wind"]), x.shape[1]), complex)
            y[np.r_[:n, n + edge, n + local]] = np.vstack((z[:h], slopes))
            projection += data["P"] @ y
            received += 0.5e-6 * (data["wind"].conj() @ y).real
            W = data["D"]
            losses.append(0.5e-6 * (power(y.real, W) + power(y.imag, W)))
            del W
    projected = np.linalg.norm(projection - x[n:], axis=0) / np.linalg.norm(x[n:], axis=0)
    return losses, received, projected


def heat(root, base, folder, *, order=20):
    """Check the work of both sheets and the field-aligned voltage."""
    rows = json.loads(root.with_suffix(".json").read_text())
    x = np.load(root.with_suffix(".npy"))
    losses, received, projected = lower_heat(root.parent, folder, x, order)
    with np.load(base / "maps.npz") as data:
        phi = data["phi"] @ x
    with np.load(base / "load-12-48.npz") as data:
        upper = 0.5e-6 * power(phi, data["K"])
    access = np.array([row["access_MW"] for row in rows]).ravel()
    balance = abs((sum(losses) + upper + access) / received - 1)
    if not np.all(np.maximum(balance, projected) < 1e-8):
        raise ArithmeticError(
            f"Physical work {balance.max()} or projection {projected.max()} failed."
        )
    for i, row in enumerate(rows):
        cols = slice(2 * i, 2 * i + 2)
        row.update(
            sheet_MW=sum(losses)[cols].tolist(),
            closed_MW=losses[1][cols].tolist(),
            upper_MW=upper[cols].tolist(),
            wind_MW=received[cols].tolist(),
            work_error=balance[cols].tolist(),
            projection_error=projected[cols].tolist(),
        )
    print(root.name, balance.max(), projected.max(), sum(losses)[-2:], losses[1][-2:])
    root.with_suffix(".json").write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, root, base, lower, *args = sys.argv[1:]
    if stage == "solve":
        rows, columns, *degrees = map(int, args)
        sweep(Path(root), Path(base), Path(lower), degrees, rows, columns)
    elif stage == "heat":
        heat(Path(root), Path(base), Path(lower))
    else:
        raise ValueError(stage)
