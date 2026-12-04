"""Resolve a disjoint harmonic band on two fixed closed ribbons.

No energy or work residual enters the flux. Keep free lower potential,
remaining potential, particular poloidal and particular toroidal fields
separate. This allows replacement of the lower source contribution
without adding its newly resolved harmonics a second time.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_ribbon_observer import ribbon_loop
from dynamic_ribbon_checks import coordinate_tangent, ribbon_surface
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from steady_check import INNER, OUTER, read_steady


def flux_by_harmonic(x, area, current, chi, upper, green_order):
    """Flux per harmonic and field component for one ODE rate."""
    basis = current["basis"]
    ell = np.asarray(basis.n)
    flux = np.zeros((4, len(ell)))
    for first in range(0, len(x), 8):
        part = slice(first, first + 8)
        r, n, Y, G = spherical_arrays(x[part], basis)
        dS = area[part]
        radial = (dS * n).sum(axis=1)[:, None] * Y
        cf = np.einsum("pc,pck->pk", dS, G)
        df = np.einsum("pc,pck->pk", np.cross(dS, n), G)
        b = magnetic_field_coefficients(current, r, quadrature_order=green_order)[..., 0]
        potential = np.stack([potential_modes(ell, ri, chi, upper) for ri in r])[..., 0]
        lower = ell / (2 * ell + 1) * (INNER / r[:, None]) ** (ell + 1) * chi[:, 0] / r[:, None]
        free = (cf - (ell + 1) * radial) * lower
        flux[0] += free.sum(axis=0)
        flux[1] += (radial * potential[:, 0] + cf * potential[:, 1] - free).sum(axis=0)
        flux[2] += (radial * b[:, 0] + cf * b[:, 1]).sum(axis=0)
        flux[3] += (df * b[:, 2]).sum(axis=0)
    return flux


def main():
    """Match all inputs before adding their signed band increments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lower-source-report", type=Path, required=True)
    parser.add_argument("--mixed-band", type=Path, required=True)
    parser.add_argument("--cutoffs", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report.")
    lower = json.loads(args.lower_source_report.read_text())
    baseline_path = Path(lower["options"]["baseline"])
    baseline = json.loads(baseline_path.read_text())
    history_path = Path(baseline["options"]["history"])
    provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.lower_source_report, baseline_path, Path(__file__))
    }
    if provenance[str(baseline_path)] != lower["provenance"][str(baseline_path)]:
        parser.error("Changed ribbon baseline.")
    history, hr = read_arrays(history_path, provenance)
    band, br = read_arrays(args.mixed_band, provenance)
    current_path = Path(br["options"]["current_band"])
    current_report = json.loads(current_path.with_suffix(".json").read_text())
    (source_path,) = map(Path, current_report["options"]["sources"])
    sources, sr = read_arrays(source_path, provenance)
    low, high = br["band"]
    if (
        not baseline["history_sha256"] == lower["history_sha256"] == hr["sha256"]
        or hr["reference_sha256"] != br["reference_sha256"]
        or hr["geometry_sha256"] != br["geometry_sha256"]
        or br["provenance"][str(current_path.with_suffix(".json"))]
        != hashlib.sha256(current_path.with_suffix(".json").read_bytes()).hexdigest()
        or current_report["provenance"][str(source_path)] != sr["sha256"]
        or br["provenance"][hr["options"]["energy"]] != hr["provenance"][hr["options"]["energy"]]
        or low != max(baseline["options"]["degrees"]) + 1
        or (low, high) != (int(sources["min_degree"]), int(sources["degree"]))
        or not all(low <= k <= high for k in args.cutoffs)
    ):
        parser.error("Use the immediate next band of the same magnetic trial and history.")
    fields = np.column_stack((history["state"].T, history["rate"].T))
    np.testing.assert_array_equal(band["state_amplitudes"], fields)
    nc = sources["field_amplitudes"].shape[0]
    np.testing.assert_array_equal(sources["field_amplitudes"], fields[-nc:])
    basis = SHBasis(high, high, min_degree=low, legendre_method="scipy")
    ell = np.asarray(basis.n)
    np.testing.assert_array_equal(ell, band["degrees"])
    h, geometry, parent = read_steady(Path(hr["options"]["reference"]))
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Changed reference.")
    intervals = int(h["trial_lower_interface_intervals"])
    knots = (np.arange(1, intervals) / intervals,) * 2
    order = lower["options"]["order"]
    rows = []
    for obs in lower["rows"]:
        lon, time = obs["longitude"], obs["time_s"]
        ti = history["times"].tolist().index(time) + len(history["times"])
        upper = (
            band["upper_total"][:, ti : ti + 1]
            - OUTER * band["current_boundary"][1, 1, :, ti : ti + 1]
        )
        current = dict(
            basis=basis,
            coefficients=sources["coefficients"][..., ti : ti + 1],
            source="independent-segments",
            current_field="free",
        )
        ends, _, _ = ribbon_loop(geometry, lon, knots, order)
        flux = np.zeros((4, len(ell)))
        for leg, (table, dl) in enumerate(ends):
            x, area = ribbon_surface(
                geometry["closed"],
                table["labels"],
                coordinate_tangent(table, dl),
                leg,
                order=order,
            )
            flux += (-1, 1)[leg] * flux_by_harmonic(
                x,
                area,
                current,
                band["lower_jump"][:, ti : ti + 1],
                upper,
                baseline["options"]["green_order"],
            )
        flux *= MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
        for cutoff in args.cutoffs:
            components = flux[:, ell <= cutoff].sum(axis=1)
            total = obs["old_total_flux_rate_V"] + components.sum()
            complete_lower = obs["corrected_total_flux_rate_V"] + components[1:].sum()
            voltage = obs["end_voltage_V"] - obs["start_voltage_V"]
            rows.append(
                dict(
                    longitude=lon,
                    time_s=time,
                    cutoff=cutoff,
                    band_low=low,
                    lower_free_increment_V=components[0],
                    other_potential_increment_V=components[1],
                    current_poloidal_increment_V=components[2],
                    current_toroidal_increment_V=components[3],
                    voltage_difference_V=voltage,
                    harmonic_flux_V=total,
                    harmonic_defect_V=voltage + total,
                    source_lower_flux_V=complete_lower,
                    source_lower_defect_V=voltage + complete_lower,
                )
            )
            print(rows[-1], flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                provenance=provenance,
                rows=rows,
                full_model_accepted=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
