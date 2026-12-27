"""Assemble both boundary operators of the native IGRF run.

Use production_boundary DIR STAGE in a fresh guarded worker for
each of footprints, upper, correction, closure, wind and load. Repeat
correction and closure until complete. The last stage streams
the complete lower sheet basis through the resistance tensor. It
uses one dense real array, subsequently consumed by a stage solve.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.linalg.blas import dgemm

from experiments.gap_native import apex_shells as A
from experiments.gap_native import operators as O
from experiments.gap_native import row_work, sheet_work
from experiments.gap_native import traced_boundary as B
from experiments.gap_native import traced_verification as V
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import CLOSED, DEGREE, P_COLUMNS, _save, peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G

CAP = 64
CLOSURE_BATCH = 11
CORRECTION_BATCH = 6 * CLOSURE_BATCH


def footprints(folder, field, items, columns=P_COLUMNS, *, closed_count=CLOSED):
    """Store the exact same nodes for the wind, D and load transfer."""
    start = time.perf_counter()
    parts, sheets = next(A.quadratures(field, items, RI, RM, [RI], CAP, closed_count, columns))
    for i, part in enumerate(parts + sheets):
        grid = part.pop("grid")
        _save(folder, "part", i, start, **part, theta=grid.theta, phi=grid.phi)
        start = time.perf_counter()


def _lower(folder, selection=slice(None)):
    """Read the four surface parts and two separately weighted rims."""
    parts = []
    for i in range(6):
        with np.load(folder / f"part-{i}.npz") as d:
            raw = dict(grid=SphericalGrid(theta=d["theta"], phi=d["phi"]), field=d["field"])
            if i < 4:
                raw.update(jr=d["jr"][selection].copy(), solid_angle=d["solid_angle"])
            else:
                raw.update(current=d["current"][selection].copy(), line_weight=d["line_weight"])
            parts.append(raw)
    return parts[:4], parts[4:]


def upper_boundary(folder, field, items):
    """Assemble the stiffness and transfer the reference flux."""
    start = time.perf_counter()
    upper = A.upper_crossings(field, items, RI, RM, CAP, P_COLUMNS)
    Q, _, _ = O.circuit_basis(field, items, RI, RM, 0, upper=upper)
    load, checks = V._load_checks(upper, 24)
    parts, _ = _lower(folder)
    current = dict(
        jr=np.hstack([part["jr"].reshape(len(items), -1) for part in parts]),
        area=RI**2 * np.hstack([part["solid_angle"].ravel() for part in parts]),
    )
    del parts
    checks.update(B.flux_transfer(current, upper, load, Q))
    net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    checks["relative net"] = float(np.linalg.norm(net @ Q) / np.linalg.norm(net))
    voltage = V._drive(upper["branch"] * upper["tau"], upper["longitude"])
    switch = Q.T @ O.gap_upper_potential_forcing(upper, voltage, upper["sheet_weight"] * 0.0)
    # The uniform x increment of traced_boundary.rapid_ramp.
    delta = np.array([1e-8 / np.sqrt(4 * np.pi / 3), 0.0, 0.0])
    psi = -0.5 * RM**2 * np.cross(delta, [0.0, 0.0, 1.0])
    ramp = Q.T @ O.gap_upper_potential_forcing(
        upper, G._shell_vectors(upper["grid"]) @ psi, G._shell_vectors(upper["sheet_grid"]) @ psi
    )
    regular = Q.T @ load["D"] @ Q
    _save(
        folder,
        "upper",
        0,
        start,
        Q=Q,
        D=regular,
        switch=switch,
        ramp=ramp,
        checks=json.dumps(checks),
    )
    print(checks)


def closure_potential(folder, items, reference):
    """Integrate one lower correction block at the actual row width.

    Use groups of six 11-current derivative batches. One pass
    suffices for production. Repeat for larger sensitivity spaces.
    """
    start = time.perf_counter()
    for first in range(0, len(items), CORRECTION_BATCH):
        path = folder / f"correction-{first}.npz"
        if not path.exists():
            break
        with np.load(path) as d:
            if "columns" not in d or d["columns"] != reference[0][0]["solid_angle"].shape[1]:
                raise ValueError("Regenerate the correction on a fresh matching grid.")
    else:
        print("correction complete")
        return
    parts, sheets = _lower(folder, slice(first, first + CORRECTION_BATCH))
    columns = parts[0]["solid_angle"].shape[1]
    if any(p["solid_angle"].shape[1] != columns for p in (*parts, *reference[0])):
        raise ValueError("Traced and reference longitudes must agree.")
    x, q = G._shell_points(parts, sheets, RI)
    del parts, sheets
    u, _ = G._shell_points(*reference, RI)
    potential = row_work.correction(x, u, q, columns)
    if not np.isfinite(potential).all():
        raise ValueError("Nonfinite lower correction.")
    _save(folder, "correction", first, start, potential=potential, columns=columns)


def closure_currents(folder, items, reference):
    """Differentiate each part of the lower potential separately."""
    start = time.perf_counter()
    for i in range(0, len(items), CLOSURE_BATCH):
        if (folder / f"closure-{i}.npz").exists():
            continue
        selection = slice(i, i + CLOSURE_BATCH)
        first = i - i % CORRECTION_BATCH
        with np.load(folder / f"correction-{first}.npz") as d:
            if "columns" not in d or d["columns"] != reference[0][0]["solid_angle"].shape[1]:
                raise ValueError("Regenerate the correction on a fresh matching grid.")
            potential = d["potential"][:, i - first : i - first + CLOSURE_BATCH].copy()
        parts, sheets = _lower(folder, selection)
        K = G.gap_closure_sheet_by_subtraction(
            parts, sheets, *reference, RI, "inner", correction=potential
        )
        currents = np.concatenate([a.reshape(2, a.shape[1], -1) for a in K], axis=2)
        if not np.isfinite(currents).all():
            raise ValueError("Nonfinite closure current.")
        _save(folder, "closure", i, start, K=currents)
        return
    print("closure complete")


def lower_currents(folder, items):
    """Read the four regions in south-to-north order."""
    parts, _ = _lower(folder)
    points = sum(part["solid_angle"].size for part in parts)
    grid = SphericalGrid(
        theta=np.hstack([p["grid"].theta for p in parts]),
        phi=np.hstack([p["grid"].phi for p in parts]),
    )
    current = np.empty((2, len(items), points))
    for i in range(0, len(items), CLOSURE_BATCH):
        with np.load(folder / f"closure-{i}.npz") as d:
            current[:, i : i + CLOSURE_BATCH] = d["K"]
    return dict(
        current=current,
        grid=grid,
        area=RI**2 * np.hstack([p["solid_angle"].ravel() for p in parts]),
        field=np.hstack([p["field"].reshape(3, -1) for p in parts]),
    )


def ionospheric_blocks(currents, Q, basis, wind, *, batch=128, closure_file=None):
    """Integrate the Pedersen and Hall work in physical components.

    Stream all K at a block of points. Accumulate the resistance
    directly into one Fortran-order matrix. The impressed wind
    field contributes minus the work of K on E_wind.
    """
    field = currents["field"]
    unit = field / np.linalg.norm(field, axis=0)
    R = np.asarray(
        O.perpendicular_resistance_tensor(*O.conductance_to_resistance(5.0, 8.0), unit)
    )[1:, 1:]
    n = Q.shape[1]
    total = n + basis.n.size
    D = np.zeros((total, total), order="F")
    source = np.zeros(total, dtype=wind.dtype)
    for rows, sheet in sheet_work.sheet_blocks(basis, currents["grid"], batch=batch):
        size = sheet.shape[1]
        K = np.empty((2, size, total))
        if closure_file is None:
            K[:, :, :n] = currents["current"][:, :, rows].transpose(0, 2, 1) @ Q
        else:
            # Release the mapping before the next block. The entire
            # 74 MiB closure grid need never coexist with dense D.
            K[:, :, :n] = np.load(closure_file, mmap_mode="r")[:, rows, :]
        K[:, :, n:] = sheet
        weighted = np.einsum("abp,bpk->apk", R[:, :, rows], K)
        weighted *= currents["area"][None, rows, None]
        K = K.reshape(2 * size, total)
        work = weighted.reshape(2 * size, total)
        update = dgemm(1.0, K.T, work.T, trans_b=1, beta=1.0, c=D, overwrite_c=1)
        if not np.shares_memory(update, D):
            raise RuntimeError("The load must accumulate in place.")
        electric = (wind[:, rows] * currents["area"][rows]).ravel()
        source -= K.T @ electric.real
        if np.iscomplexobj(electric):
            source.imag -= K.T @ electric.imag
        del K, weighted, work, sheet
        if closure_file is not None and rows.start % (batch * 32) == 0:
            print("load", rows.start, peak_mib(), flush=True)
            if peak_mib() > 650:
                raise MemoryError("Reduce the integration block.")
    return D, source


def prepare_wind(folder, items):
    """Save the independent closure currents and the 100 m/s wind."""
    start = time.perf_counter()
    currents = lower_currents(folder, items)
    with np.load(folder / "upper-0.npz") as d:
        Q = d["Q"]
    model = dict(
        Q=Q,
        order=1,
        currents=currents,
        longitude=np.deg2rad(currents["grid"].phi),
        latitude=90.0 - currents["grid"].theta,
    )
    wind, _ = O.neutral_wind(model, 100.0)
    reduced = currents["current"].transpose(0, 2, 1) @ Q
    np.save(folder / "closure-free.npy", reduced)
    _save(
        folder,
        "nodes",
        0,
        start,
        field=currents["field"],
        area=currents["area"],
        theta=currents["grid"].theta,
        phi=currents["grid"].phi,
        wind=wind,
    )


def load_matrix(folder):
    """Accumulate the full load and wind work in a fresh process."""
    start = time.perf_counter()
    with np.load(folder / "nodes-0.npz") as d:
        grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
        currents = dict(field=d["field"], area=d["area"], grid=grid)
        wind = d["wind"]
    with np.load(folder / "upper-0.npz") as d:
        Q, upper = d["Q"], d["D"]
    basis = SHBasis(DEGREE, DEGREE)
    D, source = ionospheric_blocks(
        currents, Q, basis, wind, closure_file=folder / "closure-free.npy"
    )
    D[: len(upper), : len(upper)] += upper
    np.save(folder / "load-transpose.npy", D.T)
    _save(folder, "wind", 0, start, source=source, wind=wind)


if __name__ == "__main__":
    folder, stage = Path(sys.argv[1]), sys.argv[2]
    items = O.gap_current_items(1, 6, 6)
    if stage in ("footprints", "upper"):
        field, _ = fields(fixed_igrf=True)
        if stage == "footprints":
            footprints(folder, field, items)
        else:
            upper_boundary(folder, field, items)
    elif stage in ("correction", "closure"):
        reference = O.MainField(kind="dipole", epoch=2020)
        base = G.gap_cap_footprints(reference, items[:1], RI, RM, CAP, P_COLUMNS)
        rule = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, base, CLOSED)
        if stage == "correction":
            closure_potential(folder, items, rule)
        else:
            closure_currents(folder, items, rule)
    elif stage == "wind":
        prepare_wind(folder, items)
    elif stage == "load":
        load_matrix(folder)
    else:
        raise ValueError("Unknown boundary stage.")
