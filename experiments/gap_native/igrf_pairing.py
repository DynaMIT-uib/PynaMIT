"""Hybrid toroidal pairing on traced IGRF shells: convergence and cost.

Step 6.2, after the controlled benchmarks (``hybrid_dynamics``: an
axisymmetric deformation; ``tilted_pairing``: labels that are not the
field's symmetric coordinates). IGRF has no exact pairing, so the checks
are self-convergence, structure and cost:

* ``shells`` (default): on a low, a middle and an upper shell, the
  pairing at 16, 32 and 64 longitudes (56/48 tau nodes) and with
  28/24, 56/48 and 112/96 tau nodes (32 longitudes); Jacobi-scaled
  differences and energy differences over all item combinations
  (generalized eigenvalues) against the finest of each series; seconds
  and the near-field arrays' size per shell; the Fourier content of the
  pulled-back measures beyond the items' orders.
* ``radial``: the radially integrated toroidal inductance with the
  radial rules of degree 20 and 40 (16 longitudes, 28/24 tau nodes):
  their difference, symmetry and positive definiteness over
  current-free combinations, and the total time.

The reference shells are a centered dipole's with the same rules; the
correction depends only on distances within each geometry, so the
frames need not agree. Run from the repository root (native: needs
ApexPy and ppigrf)::

    export PYTHONPATH=src:../kompe/src
    python -m experiments.gap_native.igrf_pairing shells
    python -m experiments.gap_native.igrf_pairing radial

Append ``--fixed-igrf`` to use ppigrf's 2020 coefficients with the
serial fixed-epoch evaluator (requires a C compiler). The same tests
otherwise use ppigrf directly.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe.constants import EARTH_RADIUS_M

from experiments.gap_native.operators import energy_difference
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_current_items,
    gap_footprint_grids,
    net_radial_current,
)

RESULTS = Path(__file__).parent / "results" / "igrf_pairing_2026-12-12.json"
HEIGHT_KM = 110.0
RI = EARTH_RADIUS_M + 1e3 * HEIGHT_KM
RM = 1.5 * EARTH_RADIUS_M
SHELLS = (6700e3, 8000e3, 9300e3)


def fields(*, fixed_igrf=False):
    """Return the traced IGRF and the centered reference dipole."""
    if fixed_igrf:
        from experiments.gap_native.fixed_igrf import FixedIGRF

        base = FixedIGRF(HEIGHT_KM)
    else:
        base = MainField(kind="igrf", epoch=2020, ionosphere_height_km=HEIGHT_KM)
    return TracedMainField(base, RI, step=1e-2), MainField(kind="dipole", epoch=2020)


def shell_pairing(field, reference, items, radius, longitudes, caps, closed):
    """Return the hybrid pairing of one shell, its cost and spectrum."""
    clock = time.perf_counter()
    traced = G.gap_cap_footprints(field, items, RI, RM, caps, longitudes)
    base = G.gap_cap_footprints(reference, items, RI, RM, caps, longitudes)
    parts, sheets = G.gap_shell_quadrature(field, items, RI, RM, radius, traced, closed)
    ref_parts, ref_sheets = G.gap_shell_quadrature(reference, items, RI, RM, radius, base, closed)
    geometry = time.perf_counter() - clock
    high, total = 0.0, 0.0
    for part in parts:
        if part["grid"] is None:
            continue
        spectrum = np.abs(np.fft.rfft(part["jr"] * part["solid_angle"][None], axis=-1)) ** 2
        high, total = high + spectrum[..., 2:].sum(), total + spectrum.sum()
    clock = time.perf_counter()
    pairing = G.shell_current_pairing_by_subtraction(parts, sheets, ref_parts, ref_sheets, radius)
    seconds = time.perf_counter() - clock
    rows = sum(p["solid_angle"].shape[0] for p in parts if p["grid"] is not None) + len(sheets)
    offsets = G._row_rule(longitudes)[0].size
    batch = G._row_batch_size(rows, longitudes, offsets)
    # Two geometries, each with three Cartesian components per point.
    row_mb = 2 * longitudes * offsets * 3 * np.dtype(float).itemsize / 1e6
    cost = {
        "geometry seconds": geometry,
        "pairing seconds": seconds,
        "near-field arrays (MB)": batch * row_mb,
        "all rows without batching (MB)": rows * row_mb,
        "pulled-back energy beyond order 1": float(high / total),
    }
    return pairing, cost


def shells(*, fixed_igrf=False):
    """Per-shell convergence in longitude and tau, and cost."""
    field, reference = fields(fixed_igrf=fixed_igrf)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    out = {}
    for radius in SHELLS:
        row = {}
        values = {}
        for key in ((16, 56, 48), (32, 56, 48), (64, 56, 48), (32, 28, 24), (32, 112, 96)):
            name = f"{key[0]} longitudes, {key[1]}/{key[2]} tau: cost"
            values[key], row[name] = shell_pairing(field, reference, items, radius, *key)
            print(f"{radius / 1e3:.0f} km, {name} {json.dumps(row[name])}", flush=True)
        for key in ((16, 56, 48), (32, 56, 48)):
            finest = values[(64, 56, 48)]
            row[f"{key[0]} against 64 longitudes"] = energy_difference(
                values[key] - finest, finest
            )
        for key in ((32, 28, 24), (32, 56, 48)):
            name = f"{key[1]}/{key[2]} against 112/96 tau"
            finest = values[(32, 112, 96)]
            row[name] = energy_difference(values[key] - finest, finest)
        out[f"{radius / 1e3:.0f} km"] = row
        print(f"{radius / 1e3:.0f} km: {json.dumps(row)}", flush=True)
    return out


def radial(*, fixed_igrf=False):
    """Radially integrated toroidal inductance at two radial rules."""
    field, reference = fields(fixed_igrf=fixed_igrf)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    grids = gap_footprint_grids(field, RI, RM, 2000)
    free = current_free_basis(net_radial_current(items, field, grids, RI, RM))
    out, toroidal = {}, {}
    for degree in (20, 40):
        clock = time.perf_counter()
        rule = G.gap_radial_rule(RI, RM, degree)
        # The cap footprints are common to all shells of a radial rule.
        total = G.gap_toroidal_inductance(
            field,
            items,
            RI,
            RM,
            rule,
            longitude_count=16,
            cap_count=28,
            closed_count=24,
            reference_field=reference,
        )
        toroidal[degree] = total
        reduced = free.T @ total @ free
        scale = 1.0 / np.sqrt(np.diag(reduced))
        out[f"degree {degree}"] = {
            "shells": int(rule["radius"].size),
            "seconds": time.perf_counter() - clock,
            "asymmetry": float(np.max(np.abs(total - total.T)) / np.max(np.abs(total))),
            "smallest eigenvalue, current-free, scaled": float(
                np.linalg.eigvalsh(scale[:, None] * reduced * scale[None, :]).min()
            ),
        }
    change = toroidal[20] - toroidal[40]
    out["degree 20 against 40"] = energy_difference(change, toroidal[40])
    out["degree 20 against 40, current-free"] = energy_difference(
        free.T @ change @ free, free.T @ toroidal[40] @ free
    )
    print(json.dumps(out), flush=True)
    return out


def main(argv=()):
    """Run the requested studies and write the results."""
    fixed_igrf = "--fixed-igrf" in argv
    studies = tuple(arg for arg in argv if arg != "--fixed-igrf") or ("shells",)
    out = {}
    if RESULTS.exists():
        out = json.loads(RESULTS.read_text())
    for study in studies:
        run = {"shells": shells, "radial": radial}[study]
        out[study] = run(fixed_igrf=fixed_igrf)
        out[study]["field evaluation"] = "fixed ppigrf 2020" if fixed_igrf else "ppigrf"
    RESULTS.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
