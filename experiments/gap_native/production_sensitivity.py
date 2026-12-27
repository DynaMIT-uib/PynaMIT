"""Change FAC resolution at fixed degree-80 magnetic truncation.

Reuse the 104-shell rule of production_response. Use the full
degree-24, order-three Alfven load in every subspace. Form one
Hall operator including every equivalent sheet. Restrict only
the FAC coordinates and compare the two travelling drives with
the inductive correction in the largest space.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import linkage as L
from experiments.gap_native import operators as O
from experiments.gap_native import production_boundary as B
from experiments.gap_native import production_magnetic as M
from experiments.gap_native import production_response as R
from experiments.gap_native import traced_verification as V
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import CLOSED, DEGREE, _save
from pynamit.simulation.electrodynamics import gap_inductance as G

COLUMNS = 164
SPACES = ((3, 9), (1, 6), (3, 6), (1, 9))


def upper_load(folder, field, items):
    """Use the same single current constraint in every restriction."""
    start = time.perf_counter()
    top = A.upper_crossings(field, items, RI, RM, B.CAP, COLUMNS)
    Q, _, _ = O.circuit_basis(field, items, RI, RM, 0, upper=top)
    strength = np.linalg.norm(top["field"], axis=0)
    load = O.gap_alfven_load(top, (strength / 1e6) ** 2 / MU0, load_degree=24)
    spaces = {}
    for i, (m, p) in enumerate(SPACES):
        sub = V._restricted_basis(field, items, RI, RM, 0, top, m, p)
        embed = Q.T @ sub
        if np.linalg.norm(Q @ embed - sub) > 1e-10:
            raise ValueError("The currents must satisfy the common flux constraint.")
        spaces[f"embed{i}"] = embed
    _save(folder, "upper", 0, start, Q=Q, D=Q.T @ load["D"] @ Q, **spaces)


def magnetic(folder, basis, index):
    """Return H on the selected FAC space and all 6560 sheets."""
    with np.load(folder / "upper-0.npz") as d:
        embed = d[f"embed{index}"]
        Q = d["Q"] @ embed
    rule = G.gap_radial_rule(RI, RM, DEGREE, nodes_per_piece=8)
    raw = M.magnetic_operators(folder, rule)
    return L.magnetic_blocks(raw, Q, basis, RI, RM), embed


def restrict_load(folder, embed, count):
    """Restrict the two Hall couplings separately and copy D_EE."""
    m, n = embed.shape
    path = folder / "load-transpose.npy"
    D = np.empty((n + count, n + count), order="F")
    full = np.load(path, mmap_mode="r").T
    D[:n, :n] = embed.T @ full[:m, :m] @ embed
    D[n:, :n] = full[m:, :m] @ embed
    del full
    for start in range(0, count, 128):
        # Release the mapped pages after each group of columns.
        sheet = np.load(path, mmap_mode="r")[m + start : m + start + 128].T
        column = slice(n + start, n + start + 128)
        D[:n, column] = embed.T @ sheet[:m]
        D[n:, column] = sheet[m:]
        del sheet
    return D


def solve(folder, basis, index, mapped):
    """Solve both drives, checking the original equations in blocks."""
    start = time.perf_counter()
    H, embed = magnetic(folder, basis, index)
    m, n = embed.shape
    low, high = L.magnetic_spectrum(H)
    if low <= 0:
        raise ValueError("Inductance must be positive definite.")
    rhs, omega, _ = R.forcing(folder, basis, H, embed=embed, mapped=mapped)
    weight = 20.0
    D = restrict_load(folder, embed, len(basis.n))
    stage = L.stage_factor(H, D, weight, mapped=mapped)
    print("factored", time.perf_counter() - start, B.peak_mib(), flush=True)
    states = np.empty_like(rhs)
    for j, w in enumerate(omega):
        states[:, j] = L.harmonic_response(H, stage, weight, w, rhs[:, j], mapped=mapped)
    del stage, D
    full = np.vstack((embed @ states[:n], states[n:]))
    work = R.load_action(folder, full)
    tested = np.vstack((embed.T @ work[:m], work[m:]))
    rate = L.magnetic_flux(H, states) * (1j * omega)
    if mapped:
        rate[:n] = 0

    def norm(a):
        return np.sqrt(np.sum(a.conj() * L.magnetic_solve(H, a), axis=0).real)

    error = norm(tested + rate - rhs) / (norm(tested) + norm(rate))
    if not np.isfinite(error).all() or error.max() > 1e-7:
        raise ValueError(f"Unresolved harmonic solution {error}")
    _save(
        folder,
        "mapped" if mapped else "space",
        index,
        start,
        states=full,
        low=low,
        high=high,
        error=error,
        independent=n,
    )


def compare(folder, basis):
    """Normalize changes by the inductive correction and total field."""
    H, embed = magnetic(folder, basis, 0)
    if not np.allclose(embed, np.eye(len(embed)), atol=1e-12):
        raise ValueError("The largest space must retain all coordinates.")
    _, _, external = R.forcing(folder, basis, H)
    levels, checks = [], {}
    for name, index in [("space", 0), ("mapped", 0)] + [
        ("space", i) for i in range(1, len(SPACES))
    ]:
        with np.load(folder / f"{name}-{index}.npz") as d:
            levels.append((H, embed, d["states"], None, None))
            checks[f"{name} {index}"] = dict(
                independent=int(d["independent"]),
                scaled_min=float(d["low"]),
                scaled_condition=float(d["high"] / d["low"]),
                max_relative_residual=float(np.max(d["error"])),
                seconds=float(d["seconds"]),
                peak_MiB=float(d["peak"]),
            )
    return dict(
        spaces=SPACES,
        drivers=["wind", "external"],
        periods=R.PERIODS,
        checks=checks,
        differences=R.band_fields(folder, basis, levels, external),
    )


def line_states(folder, field, items, basis):
    """Use the same magnetic rules and line geometry in all spaces."""
    from experiments.gap_native import sheet_work as W
    from pynamit.simulation.electrodynamics.gap_evolution import gap_impulse_response

    start = time.perf_counter()
    top = A.upper_crossings(field, items, RI, RM, B.CAP, COLUMNS)
    voltage = V._drive(top["branch"] * top["tau"], top["longitude"])
    forcing = np.zeros((len(items), 2))
    forcing[:, 1] = O.gap_upper_potential_forcing(top, voltage, 0 * top["sheet_weight"])
    grid = top["sheet_grid"]
    del top
    rule = G.gap_radial_rule(RI, RM, DEGREE, nodes_per_piece=8)
    raw = M.magnetic_operators(folder, rule)
    n = basis.n
    de = np.zeros((n.size, 2))
    de[np.flatnonzero((n == 1) & (basis.m == 1))[0], 0] = 1
    states = []
    with np.load(folder / "upper-0.npz") as d:
        for i in range(len(SPACES)):
            Q = d["Q"] @ d[f"embed{i}"]
            states.append(gap_impulse_response(raw, basis, RI, RM, Q, de, forcing))
    fac, sheet, P = (np.hstack(values) for values in zip(*states, strict=True))
    external = np.tile(de, len(SPACES))
    P += (RM / (n * (n + 1)))[:, None] * external
    background = np.asarray(field.evaluate(grid, RM))
    tangent = background[1:] / np.linalg.norm(background, axis=0)
    trace = []
    for rows, K in W.sheet_blocks(basis, grid):
        trace.extend(np.einsum("cp,cpk->pk", tangent[:, rows], K) @ P)
    grazing = np.max(np.abs(trace), axis=0).reshape(-1, 2) / [RM / np.sqrt(6), 1e3 / RM]
    sources = np.empty((len(rule["radius"]), fac.shape[1], n.size))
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
        external=external,
        grazing=grazing,
        sources=sources,
    )


def line_check(folder):
    """Report pointwise sensitivity with a common incident scale."""
    with np.load(folder / "paths-16-1.npz") as d:
        scale = np.max(abs(d["imposed"]), axis=(0, 1))
    with np.load(folder / "lines-0.npz") as d:
        report = dict(spaces=SPACES, drives=["jump", "switch"], grazing=d["grazing"].tolist())
    for i, name in enumerate(("closed", "mid-cap", "near-rim")):
        with np.load(folder / f"paths-16-{i}.npz") as d:
            report[name] = (np.max(abs(d["residual"]), axis=0) / scale).reshape(-1, 2).tolist()
    return report


if __name__ == "__main__":
    folder, stage = Path(sys.argv[1]) / "coarse", sys.argv[2]
    items = O.gap_current_items(3, 6, 9)
    basis = SHBasis(DEGREE, DEGREE)
    if stage in ("footprints", "upper"):
        field, _ = fields(fixed_igrf=True)
        if stage == "footprints":
            B.footprints(folder, field, items, columns=COLUMNS)
        else:
            upper_load(folder, field, items)
    elif stage in ("correction", "closure"):
        reference = O.MainField(kind="dipole", epoch=2020)
        caps = G.gap_cap_footprints(reference, items[:1], RI, RM, B.CAP, COLUMNS)
        base = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, caps, CLOSED)
        if stage == "correction":
            B.closure_potential(folder, items, base)
        else:
            B.closure_currents(folder, items, base)
    elif stage == "wind":
        B.prepare_wind(folder, items)
    elif stage == "load":
        B.load_matrix(folder)
    elif stage == "check":
        print(json.dumps(compare(folder, basis), allow_nan=False))
    elif stage == "lines":
        line_states(folder, fields(fixed_igrf=True)[0], items, basis)
    elif stage == "line-check":
        print(json.dumps(line_check(folder), allow_nan=False))
    elif stage in ("path0", "path1", "path2"):
        from experiments.gap_native.production_lines import point_test

        field, reference = fields(fixed_igrf=True)
        point_test(folder, field, reference, items, int(stage[-1]), nodes_per_piece=8)
    elif stage == "M1":
        solve(folder, basis, 0, True)
    else:
        solve(folder, basis, int(stage), False)
