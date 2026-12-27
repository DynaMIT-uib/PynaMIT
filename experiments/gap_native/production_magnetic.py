"""Complete the magnetic operators of the all-order native run.

After production DIR sources, repeat production_magnetic DIR toroidal
to completion. Then use production_magnetic DIR poloidal to combine
the full radial rule with the saved poloidal current scalars.
"""

import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import row_work
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import CLOSED, DEGREE, T_COLUMNS, N, _save, peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def toroidal_pairing(parts, sheets, reference, radius):
    """Pair pulled measures and add the resolved row correction."""
    original, pulled, rim = G._pulled_back(parts, sheets, *reference)
    exact = G.shell_current_pairing(pulled, rim, radius)
    del pulled, rim
    x, q = G._shell_points(parts, sheets, radius)
    u, _ = G._shell_points(original, reference[1], radius)
    columns = original[-1]["solid_angle"].shape[1]
    pairing = q @ row_work.correction(x, u, q, columns)
    return exact + 0.5 * radius**4 * (pairing + pairing.T)


def toroidal(folder, items, rule):
    """Integrate a batch of shells with the 32-column longitude rule."""
    radii = rule["radius"]
    ids = [i for i in range(len(radii)) if not (folder / f"toroidal-{i}.npz").exists()]
    if not ids:
        print("toroidal complete", len(radii))
        return
    start = time.perf_counter()
    field, reference = fields(fixed_igrf=True)
    # Only the positions and weights of the reference are needed.
    caps = G.gap_cap_footprints(reference, items[:1], RI, RM, N, T_COLUMNS)
    indices = ids[:8]
    stream = A.quadratures(field, items, RI, RM, radii[indices], N, CLOSED, T_COLUMNS)
    for i, (parts, sheets) in zip(indices, stream, strict=True):
        base = G.gap_shell_quadrature(reference, items[:1], RI, RM, radii[i], caps, CLOSED)
        T = toroidal_pairing(parts, sheets, base, radii[i]) * (MU0 * rule["weight"][i])
        if not np.isfinite(T).all():
            raise ValueError("Invalid toroidal work.")
        _save(folder, "toroidal", i, start, radius=radii[i], T=T)
        if peak_mib() > 480:
            break
        start = time.perf_counter()


def poloidal(folder, items, rule, basis):
    """Integrate P_inner, P_outer, H and F in small degree groups."""
    start = time.perf_counter()
    radii = rule["radius"]
    norms = 4.0 * np.pi / (2.0 * basis.n + 1)
    inner = np.empty((len(items), basis.n.size))
    outer = np.empty_like(inner)
    H = np.zeros((len(items), len(items)))
    # Reuse a fixed read buffer. Only twelve harmonic columns at
    # once need both radial primitives and their Green products.
    source = np.empty((len(radii), len(items), 3 * (2 * basis.max_degree + 1)))
    for first in range(1, basis.max_degree + 1, 3):
        modes = np.flatnonzero((basis.n >= first) & (basis.n < first + 3))
        for i, r in enumerate(radii):
            with np.load(folder / f"sources-{i}.npz") as d:
                if d["radius"] != r:
                    raise ValueError("Wrong source radius.")
                source[i, :, : len(modes)] = d["source"][:, modes]
        for degree in range(first, min(first + 3, basis.max_degree + 1)):
            keep = np.flatnonzero(basis.n[modes] == degree)
            for start_mode in range(0, keep.size, 12):
                group = keep[start_mode : start_mode + 12]
                j = modes[group]
                energy, inner[:, j], outer[:, j] = G.gap_poloidal_terms(
                    source[:, :, group], degree, norms[j], RI, RM, rule
                )
                H += energy
        print(first, peak_mib(), flush=True)
        if peak_mib() > 510:
            raise MemoryError("Reduce the number of degrees per pass.")
    F = norms * RM**2 * (2.0 * basis.n + 1.0) * outer / MU0
    _save(folder, "poloidal", 0, start, H=H, F=F, P_inner=inner, P_outer=outer, norms=norms)


def magnetic_operators(folder, rule):
    """Load the FAC blocks. Equivalent self-inductance is diagonal."""
    with np.load(folder / "poloidal-0.npz") as d:
        model = {k: d[k] for k in ("H", "F", "P_inner", "P_outer", "norms")}
    T = np.zeros_like(model["H"])
    for i, r in enumerate(rule["radius"]):
        with np.load(folder / f"toroidal-{i}.npz") as d:
            if r != d["radius"]:
                raise ValueError("Wrong toroidal radius.")
            T += d["T"]
    model["H"] += T
    model["toroidal"] = T
    model["equivalent_index"] = np.empty(0, dtype=int)
    return model


if __name__ == "__main__":
    folder, stage = Path(sys.argv[1]), sys.argv[2]
    basis = SHBasis(DEGREE, DEGREE)
    rule = G.gap_radial_rule(RI, RM, DEGREE)
    items = gap_current_items(1, 6, 6)
    if stage == "toroidal":
        toroidal(folder, items, rule)
    elif stage == "poloidal":
        poloidal(folder, items, rule, basis)
    else:
        raise ValueError("Choose toroidal or poloidal.")
