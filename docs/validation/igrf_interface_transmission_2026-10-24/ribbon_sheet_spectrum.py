"""Separate the physical sheet's share of a ribbon's angular spectrum.

On each sphere the radial vector potential satisfies
-Delta_Omega A_r = r² j_r. Its sheet source is a signed line measure
on each traced separating curve, not a volume density in a thin cell.
This calculation attributes an observed band; it does not re-solve,
omit any current from the model, or bound the unobserved spectrum.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.toroidal_energy import sheet_current_curves
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from magnetic_fields import read_arrays
from regular_cap_enrichment import regular_cap_modes
from ribbon_field_projection import footprint_moments
from scripts.tools.check_igrf_spectral_energy import source_pairings


def sheet_potential(geometry, radius, basis, amplitudes, longitudes):
    """Return the two sheets' positive-degree A_r coefficients."""
    dv = 2 * np.pi / longitudes
    position, _, charge = sheet_current_curves(
        geometry["cap"],
        radius,
        dv * np.arange(longitudes),
        amplitudes,
        longitude_degree=(amplitudes.shape[1] - 1) // 2,
    )
    moments = source_pairings(
        position.reshape(-1, 3), basis, dv * charge.reshape(-1, charge.shape[-1]), method="ducc"
    )
    ell = np.asarray(basis.n)
    return moments / (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]


def measure(output, solution, step, radial, footprints, comparison, band, *, blocks, longitudes):
    """Measure total and sheet voltages on the same radial blocks."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents"])
    g, gm = read_arrays(radial, pr, keys=["radii", "weights"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "centres"])
    _, cm = read_arrays(comparison, pr, keys=[])
    b, bm = read_arrays(
        band, pr, keys=["block_at_shell", "radii", "cutoffs", "block_V", "fixed_drive"]
    )
    assert cm["sha256"] == bm["comparison_sha256"] and cm["step_sha256"] == km["sha256"]
    assert cm["footprints_sha256"] == fm["sha256"] and km["solution_sha256"] == sm["sha256"]
    assert gm["sha256"] == km["radial_sha256"]
    np.testing.assert_array_equal(b["radii"], g["radii"])

    geo, native, _, gh = physical_current_sources(solution.parent, pr)
    assert all(x["geometry_sha256"] == gh for x in (sm, fm, gm))
    m = native["m"]
    width = 2 * m + 1
    # Of the other source families only the regular cap basis even has
    # sheet coordinates. Verify those rows are zero on this trial.
    cap, modes, _ = regular_cap_modes(solution.parent, geo, pr)
    cap_map = cap.coordinates(modes)
    np.testing.assert_array_equal(cap_map["regular"][-2 * (2 * cap_map["m"] + 1) :], 0)
    rows = s["old_indices"]
    sheet = native["regular"][-2 * width :]
    inherited = np.flatnonzero(rows < sheet.shape[1])
    rates = np.concatenate(k["old_physical_currents"][[0, -1]], axis=1)
    amplitude = (sheet[:, rows[inherited]] @ rates[inherited]).reshape(2, width, -1)

    low, high = b["cutoffs"]
    h = SHBasis(int(high), int(high), legendre_method="scipy")
    keep = np.asarray(h.n) > low
    pairs = f["endpoints"][1:]  # control excluded from the comparison
    total = b["block_V"]
    if blocks is None:
        blocks = np.arange(len(total))
    if len(np.unique(blocks)) != len(blocks) or any(not 0 <= i < len(total) for i in blocks):
        raise ValueError("Select distinct radial blocks of the measured band.")
    sheet_V = np.zeros_like(total[blocks])
    for j, group in enumerate(blocks):
        voltage = sheet_V[j].reshape(len(pairs), -1)
        for i in np.flatnonzero(b["block_at_shell"] == group):
            r, dr = g["radii"][i], g["weights"][i]
            A = sheet_potential(geo, r, h, amplitude, longitudes)[keep]
            for t in np.flatnonzero(r < (pairs[..., 0] + pairs[..., 2]).max(axis=1)):
                moment, _ = footprint_moments(geo, r, pairs[t], h, cm["quadrature"])
                voltage[t] += (fm["voltage_unit"] * dr) * (moment[keep] @ A)
        print(f"Measured sheet band on radial block {group}", flush=True)
    write_packet(
        output,
        dict(
            blocks=blocks,
            cutoffs=b["cutoffs"],
            total_V=total[blocks],
            sheet_V=sheet_V,
            fixed_drive=b["fixed_drive"],
            drives=k["drives"],
        ),
        dict(
            scope=__doc__,
            band_sha256=bm["sha256"],
            step_sha256=km["sha256"],
            longitudes=longitudes,
            quadrature=cm["quadrature"],
            directions=cm["directions"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "solution", "step", "radial", "footprints", "comparison", "band"):
        p.add_argument(name, type=Path)
    p.add_argument("--blocks", nargs="+", type=int, help="Default: all radial blocks.")
    p.add_argument("--longitudes", type=int, required=True)
    measure(**vars(p.parse_args()))
