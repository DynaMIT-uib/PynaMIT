"""Independent finite-area Faraday tests of a pure-gradient switch.

The test current is a smooth, balanced distribution of upper-to-lower
field lines. Its upper electric work is -integral Phi j_r dS. At this
switch both normal-rate increments vanish: its magnetic work is just
the toroidal plus poloidal work in the gap. Reconstruct the physical
sources of the saved response, including the closed currents and sheets;
do not read its magnetic matrix, its observation matrix or any ribbon.
"""

import argparse
from pathlib import Path

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.closed_tube_currents import (
    closed_shell_source_moments,
    local_longitude_transport,
    longitude_transport,
    meridional_transport,
)
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from global_current_refinement import extension_modes
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.fft import dct
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import poloidal_green_array
from scripts.tools.closed_ribbon_bundle import perimeter_harmonics
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def voltage_probes(coverage, seeds, potential_norm):
    """Choose tests by upper voltage overlap, not by flux error."""
    G, work = coverage["current_gram"], coverage["upper_and_lower_work"][0] @ seeds
    labels = coverage["labels_leg_p_phase"]
    rows, projected = [], {}
    for p, m in ((1, 2), (2, 2), (2, 3), (2, 4), (2, 5), (5, 3), (5, 5)):
        keep = (labels[:, 1] <= p) & (labels[:, 2] <= 2 * m)
        v = np.zeros_like(work)
        v[keep] = -solve(G[np.ix_(keep, keep)], work[keep], assume_a="pos")
        rows.append(
            dict(
                p=p,
                m=m,
                captured_potential_power=(-np.sum(work * v, axis=0) / potential_norm).tolist(),
            )
        )
        projected[p, m] = v
    # First two are members of the 41 added regular currents. The last
    # two contain only the part of the larger physical test not captured
    # by those 41, in the actual surface-current L² inner product.
    coarse, fine = projected[2, 3], projected[5, 5]
    return np.column_stack((coarse, fine - coarse)), rows


def closed_meridian_rule(radius, order, *, turn_panels=1, apex_edges=None):
    """Integrate turning angle, preserving the closed apex knots."""
    z, w = roots_legendre(order)
    apex = (np.linspace(INNER, OUTER, 9) if apex_edges is None else np.asarray(apex_edges))[1:-1]
    turns = np.arcsin(np.sqrt((apex[apex > radius] - radius) / (OUTER - radius)))
    cuts = np.unique(np.r_[turns, np.linspace(0, np.pi / 2, turn_panels + 1)])
    b = ((cuts[1:] + cuts[:-1])[:, None] + np.diff(cuts)[:, None] * z).ravel() / 2
    bw = (np.diff(cuts)[:, None] * w).ravel() / 2
    return b, bw


def closed_shell_nodes(radius, order, nv):
    """Turn-regular shell rule split at the closed spline cells."""
    b, bw = closed_meridian_rule(radius, order)
    b, v = (x.ravel() for x in np.broadcast_arrays(b[:, None], 2 * np.pi * np.arange(nv) / nv))
    return b, v, np.repeat(bw, nv) * (2 * np.pi / nv)


def distributed_closed_fac(u, v):
    """Evaluate the 85 distributed returns in physical source order."""
    extended, _ = extension_modes()
    md = meridional_transport(u, v, 3, 3)[1]
    phase = longitude_transport(u, v, 16)[1]
    local = local_longitude_transport(u, v, 8, 32)[1]
    return np.column_stack(
        (md[:, ~extended], phase[:, :16], local, md[:, extended], phase[:, 16:])
    )


def closed_rate_moments(geo, basis, radius, amplitudes, bundles, order, nv, path):
    """Reintegrate the compact and distributed closed currents."""
    b, v, weights = closed_shell_nodes(radius, order, nv)

    def transport(u, v):
        return None, distributed_closed_fac(u, v) @ amplitudes[5:]

    t = np.sqrt(OUTER - radius)
    jr, df = closed_shell_source_moments(geo, basis, transport, t, b, v, weights)
    ell = np.asarray(basis.n)
    area = radius**2 * (4 * np.pi / (2 * ell + 1))
    for bundle, amp in zip(bundles[:5], amplitudes[:5], strict=True):
        for x, line, _ in bundle.shell_crossings(geo, radius, path):
            value, _ = perimeter_harmonics(x, line, None, basis)
            jr += (value[0] / area)[:, None] * amp
            df += (t * value[2] / (area * ell * (ell + 1)))[:, None] * amp
    return jr, df


def check(folder, switch, output, degree, radial, angular, longitudes, panel):
    """Compare work reconstructed from the volume and each endpoint."""
    provenance = {}
    geo, native, bundles, gh = physical_current_sources(folder, provenance)
    cov, cm = read_arrays(folder / "regular-open-cap-current-coverage-20261119.npz", provenance)
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        provenance,
        keys=["selected_seed", "selected_sh_potential", "harmonic_degree"],
    )
    state, sm = read_arrays(
        switch, provenance, keys=["selected_seed", "p2m3_current_rate", "source_labels"]
    )
    _, hm = read_arrays(
        folder / "periodic-FAC-m9-16-coupled-k64-m80-fine-20261119.npz", provenance, keys=[]
    )
    assert (
        gh
        == cm["geometry_sha256"]
        == dm["geometry_sha256"]
        == sm["geometry_sha256"]
        == hm["geometry_sha256"]
    )
    seeds = drive["selected_seed"]
    np.testing.assert_array_equal(state["selected_seed"], seeds)
    units = hm["units"]
    strength = (
        dm["RMS_step_mV_per_m"] * 1e-3 / (units["magnetic_scale_T"] * units["reference_radius_m"])
    )
    rates = state["p2m3_current_rate"] @ seeds / strength
    ell = drive["harmonic_degree"]
    nz = ell != 0  # A potential constant can do no work on a balanced current.
    power = np.sum(
        (4 * np.pi * OUTER**2 / (2 * ell[nz] + 1))[:, None]
        * (drive["selected_sh_potential"][nz] / strength) ** 2,
        axis=0,
    )
    probes, coverage = voltage_probes(cov, seeds, power)
    labels = cov["labels_leg_p_phase"]
    mask = (labels[:, 1] <= 2) & (labels[:, 2] <= 6)
    np.testing.assert_array_equal(labels[mask], state["source_labels"])
    basis = CurrentBasis(geo, **cm["current_basis"])
    orig = basis.coordinates()
    modes = cov["native_cap_modes"]
    test, response = dict(orig), dict(orig)
    for name in ("regular", "logarithmic"):
        new = orig[name] @ modes
        test[name] = new @ probes
        response[name] = native[name] @ rates[:83] + new[:, mask] @ rates[173:]
    harmonics = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(harmonics.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)

    def sources(r, coords):
        op, _ = shell_current_operator(
            geo, harmonics, r, coords, order=angular, longitudes=longitudes, method="ducc"
        )
        return op(np.eye(coords["regular"].shape[1]))

    # Only the smooth *test* requires a radial interpolant. Integrate
    # the response directly on shells split at every compact support.
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(radial) + 0.5) / radial)) / 2
    df = np.stack([u * sources(OUTER - u * u, test)[2] for u in t])
    a = dct(df, type=2, axis=0) / radial
    a[0] /= 2
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    r, w = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    G = poloidal_green_array(
        np.arange(1, degree + 1),
        radial,
        r,
        source="independent-segments",
        current_field="zero-normal",
        quadrature_order=max(48, 2 * radial),
    )
    combined = dict(
        orig, **{k: np.column_stack((test[k], response[k])) for k in ("regular", "logarithmic")}
    )
    P = np.zeros((degree, 4, 2))
    T = np.zeros_like(P)
    for i, (radius, dr) in enumerate(zip(r, w, strict=True)):
        current = sources(radius, combined)
        closed_r, closed_d = closed_rate_moments(
            geo, harmonics, radius, rates[83:173], bundles, panel + 2, longitudes, angular
        )
        jr = current[0, :, 4:] + closed_r
        jdf = current[2, :, 4:] + closed_d / np.sqrt(OUTER - radius)
        for k in range(degree):
            ix = ell == k + 1
            br = np.tensordot(G[i, 0, k], a[:, ix], axes=1)
            P[k] -= dr * radius**3 * norm[ix][0] * (br.T @ jdf[ix])
            T[k] += dr * radius**4 * norm[ix][0] / N[ix][0] * (current[0, ix, :4].T @ jr[ix])
        if i % 16 == 0:
            print("Independent full current shell", i + 1, "/", len(r), flush=True)
    electric = probes.T @ cov["upper_and_lower_work"][0] @ seeds
    electric_lower = probes.T @ cov["upper_and_lower_work"][1] @ seeds
    data = dict(
        test_coefficients=probes,
        electric=electric,
        mapped_electric=electric_lower,
        poloidal_by_degree=P,
        toroidal_by_degree=T,
    )
    rows = []
    for cutoff in sorted({degree // 2, degree}):
        magnetic = (P[:cutoff] + T[:cutoff]).sum(0)
        rows.append(
            dict(
                degree=cutoff,
                electric=electric.tolist(),
                magnetic=magnetic.tolist(),
                relative_signed_defect=(
                    (electric + magnetic) / np.linalg.norm(electric, axis=1)[:, None]
                ).tolist(),
            )
        )
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            switch_sha256=sm["sha256"],
            rule=[degree, radial, angular, longitudes, panel],
            tests=[
                "represented seed 7",
                "represented seed 8",
                "complement for seed 7",
                "complement for seed 8",
            ],
            coverage=coverage,
            rows=rows,
            provenance=provenance,
        ),
        source=__file__,
    )
    print("Independent magnetic and electrical work:", rows[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "switch", "output"):
        p.add_argument(key, type=Path)
    for key in ("degree", "radial", "angular", "longitudes", "panel"):
        p.add_argument("--" + key, required=True, type=int)
    check(**vars(p.parse_args()))
