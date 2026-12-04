"""Measure the toroidal field of each of the five compact FAC pairs.

Measure the joined-shell field inside a geographic harmonic band.
Independently invert the spherical Laplacian on the physical current
crossing each sphere in that same band. Work per unit current applies
to all 81 solved drives. Neither current shapes nor rates are refitted.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from regular_cap_magnetic_work import bundle_loads
from ribbon_field_projection import footprint_moments, projected_pairing
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def measure(folder, output, solution, reference, degree, field_rule, crossing_order):
    """Return both fields' signed work via the selected packet."""
    pr = {}
    state, sm = read_arrays(solution, pr, keys=["old_indices", "rate"])
    controls, cm = read_arrays(reference, pr, keys=["radii", "paths", "drive", "drive_paths"])
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    assert (
        cm["solution_sha256"] == sm["sha256"]
        and cm["geometry_sha256"] == sm["geometry_sha256"] == gh
    )
    bundles = bundles[:5]
    # The five pairs follow the 83 mapped currents and sheets.
    physical_ids = np.arange(83, 83 + len(bundles))
    old = state["old_indices"].tolist()
    ids = [old.index(j) for j in physical_ids]
    ends = np.asarray(cm["endpoints"])
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    K, M, _, _ = field_rule
    nv, q = cm["observation_rule"]
    geographic, joined = [], []
    for r in controls["radii"]:
        footprint = np.column_stack([footprint_moments(geo, r, pair, h, 56)[0] for pair in ends])
        # dI = n . dl at each oriented field-line crossing.
        charge = np.zeros((len(ell), len(bundles)))
        for j, bundle in enumerate(bundles):
            for x, dl, _ in bundle.shell_crossings(geo, r, crossing_order):
                dI = np.einsum("pc,pc->p", x, dl) / np.linalg.norm(x, axis=1)
                charge[:, j] += source_pairings(x, h, dI[:, None], method="ducc")[:, 0]
        geographic.append(
            projected_pairing(ell, footprint, charge / (ell * (ell + 1))[:, None], [degree])[0]
        )

        # Remove the joined potential's arbitrary constant before
        # measuring its geographic spherical harmonics.
        form = shell_current_source(geo, native, r, field_rule).form
        form.factor()
        psi = form.solve(bundle_loads(form, r, bundles))
        obs = shell_current_source(geo, native, r, (K, M, nv, q)).form
        psi = obs.values(psi)
        area = obs.weights / r**2
        psi -= np.einsum("ij,ijd->d", area, psi) / area.sum()
        field = source_pairings(
            obs.normal.reshape(-1, 3),
            h,
            (area[..., None] * psi).reshape(-1, len(bundles)),
            method="ducc",
        )
        joined.append(projected_pairing(ell, footprint, field, [degree])[0])
        del form, obs, psi
    write_packet(
        output,
        dict(
            **controls,
            geographic_work=geographic,
            joined_work=joined,
            compact_rate=state["rate"][-1, ids],
            physical_ids=physical_ids,
        ),
        dict(
            scope=__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            degree=degree,
            field_rule=list(field_rule),
            observation_rule=[nv, q],
            crossing_order=crossing_order,
            voltage_unit=sm["voltage_unit"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "solution", "reference"):
        p.add_argument(name, type=Path)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--field-rule", type=int, nargs=4, required=True)
    p.add_argument("--crossing-order", type=int, default=64)
    a = p.parse_args()
    measure(a.folder, a.output, a.solution, a.reference, a.degree, a.field_rule, a.crossing_order)
