"""Assemble the full order-one 2020 IGRF experiment in serial batches.

Use a fresh scratch directory, with the macOS launcher::

    python -m experiments.gap_native.guarded production DIR caps
    python -m experiments.gap_native.guarded production DIR sources

Repeat a stage until it reports all shells. The stages use a fixed
field, radii, current basis, angular quadrature and radial rule.
The scratch files contain full double precision values. No radial
or harmonic interpolation is used between shells.
"""

import resource
import sys
import time
from pathlib import Path

import numpy as np

PERIODS = (30, 120, 600)
N, CLOSED, T_COLUMNS, P_COLUMNS = 56, 48, 32, 328
DEGREE = 80


def peak_mib():
    """Return the macOS worker high-water mark in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _caps(folder, indices, radii):
    """Read paired cap crossings including both grazing limits."""
    from kompe import SphericalGrid

    for i in indices:
        with np.load(folder / f"caps-{i}.npz") as d:
            if radii[i] != d["radius"]:
                raise ValueError("Inconsistent radial nodes.")
            yield tuple(
                SphericalGrid(theta=t, phi=p) for t, p in zip(d["theta"], d["phi"], strict=True)
            )


def assemble(folder, stage):
    """Trace the cap stream, or evaluate one set of shell integrals."""
    from kompe import SHBasis

    from experiments.gap_native import apex_shells as A
    from experiments.gap_native import sheet_work as W
    from experiments.gap_native.igrf_pairing import RI, RM, fields
    from pynamit.simulation.electrodynamics import gap_inductance as G
    from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

    start = time.perf_counter()
    field, reference = fields(fixed_igrf=True)
    items = gap_current_items(1, 6, 6)
    basis = SHBasis(DEGREE, DEGREE)
    norms = 4.0 * np.pi / (2 * basis.n + 1)
    rule = G.gap_radial_rule(RI, RM, DEGREE)
    radii = rule["radius"]
    limit = {"caps": 32, "sources": 6}[stage]
    missing = [i for i in range(len(radii)) if not (folder / f"{stage}-{i}.npz").exists()]
    if not missing:
        print(stage, "complete", len(radii))
        return
    indices = missing[:limit]
    if stage == "caps":
        rows, flux = A.shell_rows(field, RM, 1.0, N, P_COLUMNS, radii[indices], rim=True)
        for i, grids in zip(indices, rows, strict=True):
            theta = np.stack([g.theta for g in grids])
            phi = np.stack([g.phi for g in grids])
            if not np.isfinite(theta + phi).all():
                raise ValueError("Nonfinite cap crossing.")
            _save(folder, stage, i, start, radius=radii[i], flux=flux, theta=theta, phi=phi)
            if peak_mib() > 450:
                break
            start = time.perf_counter()
    elif stage == "sources":
        with np.load(folder / f"caps-{indices[0]}.npz") as d:
            flux = d["flux"]
        stream = A.quadratures(
            field,
            items,
            RI,
            RM,
            radii[indices],
            N,
            CLOSED,
            P_COLUMNS,
            cap_rows=(_caps(folder, indices, radii), flux),
        )
        for i, (parts, sheets) in zip(indices, stream, strict=True):
            source = W.poloidal_source(parts, sheets, basis, radii[i], norms)
            if not np.isfinite(source).all():
                raise ValueError("Nonfinite harmonic source.")
            _save(folder, stage, i, start, radius=radii[i], source=source)
            del parts, sheets, source
            if peak_mib() > 480:
                break
            start = time.perf_counter()


def _save(folder, stage, index, start, **values):
    """Publish a complete shell only while below the worker limit."""
    path = folder / f"{stage}-{index}.npz"
    seconds = time.perf_counter() - start
    temporary = path.with_suffix(".partial.npz")
    np.savez(temporary, seconds=seconds, peak=peak_mib(), **values)
    if peak_mib() > 680:
        raise MemoryError("Reduce the shell batch.")
    temporary.replace(path)
    print(stage, index, f"{seconds:.2f} s, {peak_mib():.1f} MiB", flush=True)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(exist_ok=True)
    assemble(directory, sys.argv[2])
