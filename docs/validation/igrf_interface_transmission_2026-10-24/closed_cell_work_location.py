"""Locate measured closed-current work in traced apex coordinates.

At the undriven closed-circuit switch, the current equations give a
linear functional on the resolved FAC density. Integrate its squared
smooth and additional cell parts on the physical source domain. This
is not a magnetic-energy integral or a change to the model.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import phase_indices
from closed_fac_coverage import panel_rule
from experiments.igrf.closed_tube_currents import apex_patch_longitudes, apex_patch_profiles
from extend_longitude_potentials import write_packet
from footprint_current_work import smooth_apex_profiles
from localized_cap_currents import cell_fourier_moments
from scripts.tools.observe_coupled_fields import read_arrays


def work_by_region(fine, coarse, breaks, riesz, coeff):
    """Integrate both work densities and their mutual term by apex."""
    u, du = panel_rule(np.unique(np.r_[fine, breaks]), 8)
    radial, lobes = smooth_apex_profiles(u, fine), apex_patch_profiles(u, coarse)[0]
    mean, waves = [
        A @ np.linalg.lstsq(np.sqrt(du[:, None]) * A, np.sqrt(du[:, None]) * lobes, rcond=None)[0]
        for A in (radial[:, 1:], radial)
    ]
    count, drives = coeff.shape[1:]
    order = (riesz.shape[1] - 1) // 2
    phase, norm = phase_indices(order, order)
    width = 2 * np.pi / count
    moments = cell_fourier_moments(width * np.arange(count), width, order, 0)[
        :, phase, 0
    ] / np.sqrt(norm)
    smooth_density = np.einsum("ui,imd,m->umd", radial, riesz, np.sqrt(norm), optimize=True)
    cell_density = np.empty_like(smooth_density)
    for modes, projected in ((slice(0, 1), mean), (slice(1, None), waves)):
        cell_density[:, modes] = np.einsum(
            "ui,ijd,jm->umd", lobes - projected, coeff, moments[:, modes], optimize=True
        )
    both = np.concatenate((smooth_density, cell_density), axis=-1)
    v, dv = panel_rule(np.linspace(0, 2 * np.pi, count + 1), 8)
    G = apex_patch_longitudes(v, count)
    # Parseval: the compact lobe's total minus its represented modes
    # gives the entire longitude tail, without extrapolation.
    tail = G.T @ (dv[:, None] * G) - moments @ moments.T
    raw = np.einsum("ui,ijd->ujd", lobes, coeff)
    gram = np.zeros((len(breaks) - 1, order + 2, 2 * drives, 2 * drives))
    for i, (lo, hi) in enumerate(zip(breaks[:-1], breaks[1:], strict=True)):
        take = (u > lo) & (u < hi)
        by_phase = np.einsum("u,umd,ume->mde", du[take], both[take], both[take], optimize=True)
        gram[i, 0] = by_phase[0]
        gram[i, 1:-1] = by_phase[1::2] + by_phase[2::2]
        gram[i, -1, drives:, drives:] = np.einsum(
            "u,ujd,jk,uke->de", du[take], raw[take], tail, raw[take], optimize=True
        )
    return gram


def locate(output, cells, smooth, footprints, mesh):
    """Locate resolved current work relative to the footprints."""
    pr = {}
    c, cm = read_arrays(cells, pr)
    s, sm = read_arrays(smooth, pr, keys=["work_density", "apex_edges"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    _, mm = read_arrays(mesh, pr, keys=[])
    assert cm["step_sha256"] == sm["steps_sha256"][-1]
    assert sm["sha256"] in cm["provenance"].values() and mm["sha256"] in cm["provenance"].values()
    assert fm["sha256"] == cm["footprints_sha256"] == sm["footprints_sha256"]
    # The physical footprints have equal FWHM in km, not in u or v.
    ends = f["endpoints"][1:]
    extent = [(ends[..., 0] - ends[..., 2]).min(), (ends[..., 0] + ends[..., 2]).max()]
    coarse = np.array(mm["coarse_edges"])
    breaks = np.unique(np.r_[coarse, extent])
    gram = work_by_region(
        s["apex_edges"], coarse, breaks, s["work_density"][:, :, -1], c["lobe_coefficients"]
    )
    drives = c["drives"].shape[1]
    total = gram.sum(axis=(0, 1))
    np.testing.assert_allclose(
        total[:drives, :drives], c["smooth_work_gram"], rtol=1e-11, atol=1e-14
    )
    np.testing.assert_allclose(
        total[drives:, drives:], c["complement_work_gram"], rtol=1e-11, atol=1e-14
    )
    np.testing.assert_allclose(total[:drives, drives:], 0, atol=2e-13)
    write_packet(
        output,
        dict(
            apex_breaks=breaks,
            coarse_edges=coarse,
            footprint_extent=extent,
            gram_by_apex_and_order=gram,
            drives=c["drives"],
        ),
        dict(
            scope=__doc__,
            axes="apex-radius bin, longitude orders 0 through cutoff then the entire tail, smooth drives followed by cell-complement drives (both matrix axes)",
            step_sha256=cm["step_sha256"],
            footprints_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "cells", "smooth", "footprints", "mesh"):
        parser.add_argument(name, type=Path)
    locate(**vars(parser.parse_args()))
