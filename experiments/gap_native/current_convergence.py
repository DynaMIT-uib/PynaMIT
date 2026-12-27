"""Nested IGRF current spaces at fixed degree-80 quadrature.

Use the 104-shell rule of production_response with the same 28
cap and 24 closed rows. Keep the 164-column poloidal projections
and 32-column toroidal integration distinct. Only the nonzero
currents of one region enter its poloidal source projection.
"""

import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import operators as O
from experiments.gap_native import production_magnetic as M
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import DEGREE, _save, peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G

CAP, BAND, AZIMUTH, COLUMNS = 28, 24, 32, 164
ITEMS = O.gap_current_items(8, 10, 12)


def radial_rule():
    """Use the same test shells for all current and magnetic degrees."""
    return G.gap_radial_rule(RI, RM, DEGREE, nodes_per_piece=8)


def active_current(field, items, region, r, part, columns):
    """Return item indices and signed radial current in A/m^2.

    For sheets use the line current per radian divided by r^2.
    Area rows follow the same south-to-north order as quadratures.
    """
    longitude = np.arange(columns) * (360.0 / columns)
    _, name = region
    ids = [i for i, entry in enumerate(items) if entry[0] == name]
    keep = [items[i] for i in ids]
    if name.startswith("sheet"):
        return ids, G.sheet_current_matrix(keep, longitude, name).T / r**2
    if not ids:
        return ids, np.empty((0, part["solid_angle"].size))
    rows = part["solid_angle"].shape[0]
    jr = tube_profiles(field, keep, region, r, rows, longitude).T
    jr *= part["field"][0].ravel()
    return ids, jr


def tube_profiles(field, items, region, r, rows, longitude):
    """Evaluate alpha on area rows, in order from south to north."""
    side, name = region
    sep = G.separatrix_magnetic_latitude(field, RI, RM)
    tau = 0.5 * (1.0 + np.polynomial.legendre.leggauss(rows)[0])
    if side < 0:
        tau = tau[::-1]
    if name == "closed":
        pivot = G.separatrix_magnetic_latitude(field, RI, r) if r > RI else 0.0
        t = tau * G.crossing_cosine(sep, pivot)
        lat = np.rad2deg(np.arccos(np.cos(np.deg2rad(pivot)) * np.sqrt(1 - t**2)))
        rule = dict(latitude=lat, longitude=longitude)
    else:
        rule = dict(tau=tau, longitude=longitude)
    return G.fac_rule_matrix(items, rule, name, sep)


REGIONS = (
    (-1, "south"),
    (-1, "closed"),
    (1, "closed"),
    (1, "north"),
    (-1, "sheet_south"),
    (1, "sheet_north"),
)


def source(field, items, basis, r, parts, sheets, columns, *, slope=1):
    """Project each region's field-aligned current onto all modes."""
    src = np.zeros((len(items), len(basis.n)))
    if slope == 1:
        weights = G._poloidal_weights(parts, sheets)
    else:
        count = parts[0]["solid_angle"].shape[0]
        factor = A.projection_factors(count, parts[1]["rule"]["tau_max"], slope)
        weights = [
            part["solid_angle"] * scale
            for part, scale in zip(parts, (factor[::-1, None], 1, 1, factor[:, None]), strict=True)
        ]
        weights.extend(sheet["line_weight"] for sheet in sheets)
    for region, part, weight in zip(REGIONS, (*parts, *sheets), weights, strict=True):
        ids, measure = active_current(field, items, region, r, part, columns)
        measure *= weight.ravel()
        B = part["field"].reshape(3, -1)
        block = np.zeros((len(ids), len(basis.n)))
        for rows, sheet in W.sheet_blocks(basis, part["grid"], B[1:] / B[0], batch=128):
            block += measure[:, rows] @ sheet
        src[ids] += block
        del measure, block, sheet
    n = basis.n
    src /= 4 * np.pi / (2 * n + 1) * n * (n + 1)
    return src


def shells(folder, stage, items=ITEMS, *, cap=CAP, band=BAND):
    """Assemble one serial batch and retain the full radial sources."""
    start = time.perf_counter()
    field, reference = fields(fixed_igrf=True)
    rule = radial_rule()
    radii = rule["radius"]
    ids = [i for i in range(len(radii)) if not (folder / f"{stage}-{i}.npz").exists()][:4]
    if not ids:
        print(stage, "complete")
        return
    stub = items[:1]
    if stage == "toroidal":
        caps = G.gap_cap_footprints(reference, stub, RI, RM, cap, AZIMUTH)
        stream = A.quadratures(field, stub, RI, RM, radii[ids], cap, band, AZIMUTH)
    else:
        basis = SHBasis(DEGREE, DEGREE)
        stream = A.quadratures(field, stub, RI, RM, radii[ids], cap, band, COLUMNS)
    for i, (parts, sheets) in zip(ids, stream, strict=True):
        r = radii[i]
        if stage == "toroidal":
            ref = G.gap_shell_quadrature(reference, stub, RI, RM, r, caps, band)
            # The tracing generator need only retain geometry. Populate
            # each region from its nonzero currents at the crossing.
            for region, part in zip(REGIONS[:4], parts, strict=True):
                active, jr = active_current(field, items, region, r, part, AZIMUTH)
                shape = part["solid_angle"].shape
                part["jr"] = np.zeros((len(items), *shape))
                part["jr"][active] = jr.reshape(len(active), *shape)
            longitude = np.arange(AZIMUTH) * (360.0 / AZIMUTH)
            for (_, name), sheet in zip(REGIONS[4:], sheets, strict=True):
                sheet["current"] = G.sheet_current_matrix(items, longitude, name).T
            del jr
            value = M.toroidal_pairing(parts, sheets, ref, r) * (MU0 * rule["weight"][i])
            key = "T"
        else:
            value = source(field, items, basis, r, parts, sheets, COLUMNS)
            key = "source"
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite shell contribution.")
        _save(folder, stage, i, start, radius=r, **{key: value})
        del value, parts, sheets
        if peak_mib() > 410:
            break
        start = time.perf_counter()


def degree_blocks(folder, rule, items=ITEMS):
    """Write full-precision sources in harmonic order within each shell.

    The complete 104 by 646 by 6560 array takes 3.28 GiB. Lay it
    out once so that a contiguous degree block from each shell
    can be read into a fixed buffer with no full-array mapping.
    """
    start = time.perf_counter()
    basis = SHBasis(DEGREE, DEGREE)
    order = np.argsort(basis.n, kind="stable")
    name = folder / "ordered.npy"
    shape = (len(rule["radius"]), len(order), len(items))
    partial = name.with_suffix(".partial.npy")
    stream = np.lib.format.open_memmap(partial, mode="w+", dtype=float, shape=shape)
    del stream
    for i, r in enumerate(rule["radius"]):
        with np.load(folder / f"sources-{i}.npz") as d:
            if d["radius"] != r:
                raise ValueError("Incorrect radial node.")
            current = d["source"]
        target = np.load(partial, mmap_mode="r+")
        for first in range(0, len(order), 256):
            rows = slice(first, first + 256)
            target[i, rows] = current.T[order[rows]]
        del current, target
        if peak_mib() > 490:
            raise MemoryError("Release pages between radial sources.")
    partial.replace(name)
    _save(folder, "layout", 0, start, order=order)


CUTS = (0, 624, 1584, 2400, 3360, 4320, 5280, 6240, 6560)


def poloidal(folder, rule, items=ITEMS):
    """Compute one block of the radial Green integral per worker."""
    start = time.perf_counter()
    basis = SHBasis(DEGREE, DEGREE)
    norms = 4 * np.pi / (2 * basis.n + 1)
    with np.load(folder / "layout-0.npz") as d:
        order = d["order"]
    energy = np.zeros((len(items), len(items)))
    intervals = list(zip(CUTS[:-1], CUTS[1:], strict=True))
    for start_mode, right in intervals:
        if not (folder / f"green-{right}.npz").exists():
            left = start_mode
            break
    else:
        inner = np.empty((len(items), len(order)))
        outer = np.empty_like(inner)
        for left, right in intervals:
            j = order[left:right]
            with np.load(folder / f"green-{right}.npz") as d:
                inner[:, j], outer[:, j] = d["inner"], d["outer"]
                energy += d["H"]
            if right in (624, 2400):
                _save(folder, "truncation", int(basis.n[j[-1]]), start, H=energy)
        F = outer * (norms * RM**2 * (2 * basis.n + 1) / MU0)
        _save(
            folder, "poloidal", 0, start, P_inner=inner, P_outer=outer, norms=norms, H=energy, F=F
        )
        return
    inner = np.empty((len(items), right - left))
    outer = np.empty_like(inner)
    shells = len(rule["radius"])
    buffer = np.empty((shells, len(items), 24))
    for first in range(left, right, 24):
        j = order[first : min(first + 24, right)]
        for i in range(shells):
            stored = np.load(folder / "ordered.npy", mmap_mode="r")
            buffer[i, :, : len(j)] = stored[i, first : first + len(j)].T
            del stored
        for degree in np.unique(basis.n[j]):
            modes = np.flatnonzero(basis.n[j] == degree)
            for offset in range(0, len(modes), 4):
                take = modes[offset : offset + 4]
                ids = j[take]
                column = first - left + take
                part, inner[:, column], outer[:, column] = G.gap_poloidal_terms(
                    buffer[:, :, take], degree, norms[ids], RI, RM, rule
                )
                energy += part
            if peak_mib() > 550:
                raise MemoryError("Reduce modes per radial pass.")
    _save(folder, "green", right, start, H=energy, inner=inner, outer=outer)


def subspace(net, m, p, closed, *, available=ITEMS):
    """Select physical currents before imposing one flux constraint."""
    active = [
        i
        for i, (name, j, order, _) in enumerate(available)
        if order <= m and (j < closed if name == "closed" else j <= p)
    ]
    items = [available[i] for i in active]
    if items != O.gap_current_items(m, closed, p):
        raise ValueError("The requested current space is not available.")
    Q, _, _ = O.circuit_basis(None, items, RI, RM, 0, net_current=net[active])
    return active, Q


def upper_nodes(folder, items=ITEMS):
    """Store the 64 by 64 cap rule including separate rim measures."""
    from experiments.gap_native import traced_verification as V

    start = time.perf_counter()
    field, _ = fields(fixed_igrf=True)
    top = A.upper_crossings(field, items, RI, RM, 64, 64)
    flux = top["jr"] @ top["area"] + top["sheet_current"] @ top["sheet_weight"]
    voltage = V._drive(top["tau"] * top["branch"], top["longitude"])
    switch = O.gap_upper_potential_forcing(top, voltage, np.zeros_like(top["sheet_weight"]))
    del top["grid"], top["sheet_grid"]
    _save(folder, "top", 0, start, net=flux, switch=switch, **top)


def upper(folder, order, degree=24, batch=128):
    """Accumulate K and J in blocks, removing one shared gauge."""
    import gc

    from pynamit.simulation.electrodynamics.gap_alfven import _load_integrals

    start = time.perf_counter()
    with np.load(folder / "top-0.npz") as d:
        top = dict(d)
    flux, switch = top["net"], top["switch"]
    strength = np.linalg.norm(top["field"], axis=0)
    density = (strength / 1e6) ** 2 / MU0
    area = top["area"]
    for first in range(0, len(area), batch):
        rows = slice(first, first + batch)
        values, rim, local, _ = _load_integrals(top, rows, density[rows], order, degree, None)
        if first == 0:
            K = np.zeros_like(local)
            J = rim @ (top["sheet_current"] * top["sheet_weight"]).T
            mean = np.zeros(len(rim))
        K += local
        J += values @ (top["jr"][:, rows] * area[rows]).T
        mean += values @ area[rows]
        if first % 512 == 0:
            gc.collect()
            if peak_mib() > 510:
                raise MemoryError("Split the upper integration.")
    J -= np.outer(mean / area.sum(), flux)
    K = 0.5 * (K + K.T)
    D = J.T @ np.linalg.solve(K, J)
    d = np.sqrt(np.diag(K))
    spectrum = np.linalg.eigvalsh(K / d[:, None] / d)
    if spectrum[0] <= 0:
        raise ValueError("Indefinite upper load stiffness.")
    print("scaled K", spectrum[[0, -1]], flush=True)
    _save(
        folder,
        "upper",
        order if degree == 24 else f"{order}-{degree}",
        start,
        net=flux,
        switch=switch,
        D=0.5 * (D + D.T),
        spectrum=spectrum,
        K=K,
        J=J,
    )


if __name__ == "__main__":
    folder, stage = Path(sys.argv[1]), sys.argv[2]
    folder.mkdir(exist_ok=True)
    if stage in ("toroidal", "sources"):
        shells(folder, stage)
    elif stage == "layout":
        degree_blocks(folder, radial_rule())
    elif stage == "poloidal":
        poloidal(folder, radial_rule())
    elif stage == "top":
        upper_nodes(folder)
    elif stage == "upper":
        upper(folder, *map(int, sys.argv[3:]))
    else:
        raise ValueError("Unknown assembly stage.")
