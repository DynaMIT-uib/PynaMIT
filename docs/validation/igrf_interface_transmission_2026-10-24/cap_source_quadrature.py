"""Separate the two cap integration axes on actual solved IGRF currents.

The spherical field degree, cap footprints, sheet, current coordinates
and rates do not change. Compare the error of each cap family with the
independently stored change in the *total* radial current spectrum.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import ring_pairs
from longitude_current_shell_work import physical_current_sources
from poloidal_current_spectrum import combined_cap_patches
from regular_cap_enrichment import regular_cap_modes
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_fields import read_arrays


def compare(output, solution, step, ring, shell_pairs):
    """Separate cap integration errors in meridian and longitude."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    k, km = read_arrays(step, pr, keys=["old_physical_currents"])
    o, om = read_arrays(ring, pr, keys=["fixed_drive"])
    assert km["sha256"] == om["step_sha256"] and sm["sha256"] == km["solution_sha256"]
    geo, native, _, gh = physical_current_sources(solution.parent, pr)
    assert gh == sm["geometry_sha256"]
    reg, coords, _ = regular_cap_modes(solution.parent, geo, pr)
    reg = reg.coordinates(coords)
    cap, _ = full_trial(solution.parent, 16)  # Only the physical bands and return.
    idx = s["old_indices"]
    rates = k["old_physical_currents"]
    p = rates[0] @ o["fixed_drive"]
    change = (rates[-1] - rates[0]) @ o["fixed_drive"]
    raw = np.zeros((idx[-1] + 1, 2))
    raw[idx] = np.column_stack((p, change))[: len(idx)]
    # Original volume/sheet sources, then five pairs and 85 smooth FACs.
    start = native["regular"].shape[1] + 90
    end = start + reg["regular"].shape[1]
    cap_count = sum(2 * count * len(modes) for count, _, _, modes, _ in cap.bands)
    cap_count -= int(bool(len(cap.transfers)))
    reg_rates, patch_rates = raw[start:end], raw[end : end + cap_count]

    h = None
    ids, radii, totals, cap_fields = [], [], [], []
    for index, coarse, refined in shell_pairs:
        pair = []
        for path, scale in ((coarse, 1), (refined, 1.5)):
            a, am = read_arrays(Path(path), pr)
            assert am["step_sha256"] == km["sha256"] and am.get("source_refinement", 1) == scale
            i = a["indices"].tolist().index(int(index))
            old, new = a["jr"][i].transpose(1, 0, 2)
            pair.append(np.column_stack((old @ o["fixed_drive"], (new - old) @ o["fixed_drive"])))
            if h is None:
                h = SHBasis(int(max(a["degree"])), int(max(a["order"])), legendre_method="scipy")
            np.testing.assert_array_equal(h.n, a["degree"])
            np.testing.assert_array_equal(h.m, a["order"])
            if len(pair) == 1:
                radius = a["radii"][i]
            else:
                np.testing.assert_equal(radius, a["radii"][i])
        ids.append(int(index))
        radii.append(radius)
        totals.append(pair[0] - pair[1])
        cap_fields.append(np.empty((4, 2, len(h.n), 2)))

    # The uniform regular-cap longitude rule and the localized
    # Gaussian longitude rule represent different physical profiles.
    # Vary the two axes independently without repartitioning any FAC.
    rules = [(96, 512, 96), (144, 512, 96), (96, 768, 144), (144, 768, 144)]
    for rule_index, (qa, nv, qv) in enumerate(rules):
        patches = [
            patch
            for count, bounds, half, modes, grazing in cap.bands
            for patch in ring_pairs(
                count, qa, modes, bounds, half, grazing=grazing, longitude_order=qv
            )
        ]
        cells = combined_cap_patches(geo, patches, cap.transfers, patch_rates)
        for r, fields in zip(radii, cap_fields, strict=True):
            op, _ = shell_current_operator(
                geo, h, r, reg, order=qa, longitudes=nv, method="ducc", radial_only=True
            )
            fields[rule_index, 0] = op(reg_rates)
            area = r**2 * 4 * np.pi / (2 * h.n + 1)
            fields[rule_index, 1] = sum(
                source_pairings(x, h, flux, method="ducc") / area[:, None]
                for x, _, flux in cells.shell_elements(r)
            )
    cap_fields = np.stack(cap_fields)
    write_packet(
        output,
        dict(
            indices=ids,
            radii=radii,
            degree=h.n,
            order=h.m,
            total_source_difference=totals,
            cap_source_difference=cap_fields[:, :-1] - cap_fields[:, -1:],
            rules=rules,
            fixed_drive=o["fixed_drive"],
        ),
        dict(
            scope=compare.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=gh,
            axes="shell, rule minus both refined, regular / localized cap, harmonic, parent / current change",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "solution", "step", "ring"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--shell",
        dest="shell_pairs",
        nargs=3,
        action="append",
        required=True,
        metavar=("INDEX", "BASE_SPECTRUM", "REFINED_SPECTRUM"),
    )
    compare(**vars(parser.parse_args()))
