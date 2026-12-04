"""Magnetic work of smooth upper-connected current refinements.

Compare voltage-selected currents with ordinary, drive-independent
longitude orders. No ribbon selects a source. Only the new and test
fields need a radial Green inversion; reciprocity supplies their
mutual work with every old current.
"""

import argparse
from pathlib import Path

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from finite_ribbon_balance import radial_path_weights
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from regular_cap_weak_faraday import closed_rate_moments
from scipy.fft import dct
from scripts.tools.check_igrf_current_reconstruction import poloidal_green_array
from scripts.tools.closed_circuit_work import sampled_perimeter_moments
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def fixed_trial(folder, reference, output, meridional):
    """Add ordinary longitude and meridional orders on both caps."""
    pr = {}
    cap, cm = read_arrays(
        folder / "regular-open-cap-current-coverage-20261119.npz", pr, keys=["labels_leg_p_phase"]
    )
    weak, wm = read_arrays(reference, pr, keys=["test_coefficients"])
    assert cm["geometry_sha256"] == wm["geometry_sha256"]
    labels = cap["labels_leg_p_phase"]
    phase = (labels[:, 2] + 1) // 2
    index = np.concatenate([np.flatnonzero((phase == m) & (labels[:, 1] <= 2)) for m in (4, 5)])
    for p in range(3, meridional + 1):
        index = np.r_[index, np.flatnonzero(labels[:, 1] == p)]
    # The first two columns are checks only. The trial columns
    # depend on the field-line chart, not on any drive or observable.
    write_packet(
        output,
        dict(
            test_coefficients=np.column_stack(
                (weak["test_coefficients"][:, 2:], np.eye(len(labels))[:, index])
            ),
            trial_labels=labels[index],
        ),
        dict(
            scope=fixed_trial.__doc__,
            geometry_sha256=cm["geometry_sha256"],
            meridional=meridional,
            provenance=pr,
        ),
        source=__file__,
    )


def regular_cap_modes(folder, geometry, provenance):
    """Build the physical p3,m5 cap sources before removing overlaps."""
    cap, cm = read_arrays(
        folder / "regular-open-cap-current-coverage-20261119.npz",
        provenance,
        keys=["native_cap_modes", "labels_leg_p_phase"],
    )
    fixed, fm = read_arrays(
        folder / "regular-open-cap-fixed-p3m5-20261125.npz", provenance, keys=["test_coefficients"]
    )
    assert cm["geometry_sha256"] == fm["geometry_sha256"]
    labels = cap["labels_leg_p_phase"]
    old = (labels[:, 1] <= 2) & (labels[:, 2] <= 6)
    modes = np.column_stack(
        (
            cap["native_cap_modes"][:, old],
            cap["native_cap_modes"] @ fixed["test_coefficients"][:, 2:],
        )
    )
    return CurrentBasis(geometry, **cm["current_basis"]), modes, fm


def parent_cap_sources(folder, geometry, native, provenance):
    """Join the inherited sources and regular p3,m5 cap trial."""
    basis, modes, fm = regular_cap_modes(folder, geometry, provenance)
    base = basis.coordinates(modes)
    full = dict(native)
    for key in ("regular", "logarithmic", "lifting"):
        full[key] = np.column_stack((native[key], base[key]))
    full["count"] = full["regular"].shape[1]
    return full, fm


def measure(folder, reference, output, degree, radial, angular, longitudes, panel):
    """Integrate each physical source against the smooth test fields."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    cov, cm = read_arrays(folder / "regular-open-cap-current-coverage-20261119.npz", pr)
    test, tm = read_arrays(reference, pr, keys=["test_coefficients"])
    _, bm = read_arrays(folder / "coupled-regular-cap-n083-L096-20261118.npz", pr, keys=[])
    _, pm = read_arrays(
        folder / "full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80-20261119.npz",
        pr,
        keys=[],
    )
    finite, fm = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz",
        pr,
        keys=["degrees", "orders", "radii", "radial_flux"],
    )
    assert all(s["geometry_sha256"] == gh for s in (cm, tm, pm, fm, bm))
    labels = cov["labels_leg_p_phase"]
    old = (labels[:, 1] <= 2) & (labels[:, 2] <= 6)
    probe = test["test_coefficients"][:, 2:]
    held = np.column_stack(
        [
            np.all(labels == label, axis=1)
            for label in ((0, 1, 7), (1, 1, 8), (0, 3, 9), (1, 3, 10), (0, 4, 7), (1, 4, 10))
        ]
    ).astype(float)
    np.testing.assert_array_equal(held.sum(0), 1)
    probes = np.column_stack((probe, test["test_coefficients"][:, :2], held))
    count = probes.shape[1]
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    original = CurrentBasis(geo, **cm["current_basis"]).coordinates()
    all_native, smooth = dict(native), dict(original)
    for k in ("regular", "logarithmic"):
        modes = original[k] @ cov["native_cap_modes"]
        smooth[k] = modes @ probes
        all_native[k] = np.column_stack((native[k], modes[:, old], smooth[k]))

    def source(r, current):
        return shell_current_operator(
            geo, h, r, current, order=angular, longitudes=longitudes, method="ducc"
        )[0]

    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(radial) + 0.5) / radial)) / 2
    df = (
        dct(
            np.stack([u * source(OUTER - u * u, smooth)(np.eye(count))[2] for u in t]),
            type=2,
            axis=0,
        )
        / radial
    )
    df[0] /= 2
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    r, w = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    green = poloidal_green_array(
        np.arange(1, degree + 1),
        radial,
        r,
        source="independent-segments",
        current_field="zero-normal",
        quadrature_order=max(48, 2 * radial),
    )
    # Columns: native 83, closed 90, regular cap 41, new and test FACs.
    P = np.zeros((count, 214 + count))
    T = np.zeros_like(P)
    for i, (radius, dr) in enumerate(zip(r, w, strict=True)):
        br = np.empty((len(ell), count))
        for k in range(degree):
            ix = ell == k + 1
            br[ix] = np.tensordot(green[i, 0, k], df[:, ix], axes=1)
        jr = source(radius, smooth)(np.eye(count))[0]
        pol = -dr * radius**3 * norm[:, None] * br
        tor = (dr * radius**4 * norm / N)[:, None] * jr
        weights = np.zeros((3, len(ell), 2 * count))
        weights[2, :, :count], weights[0, :, count:] = pol, tor
        native_work = source(radius, all_native).adjoint()(weights).T
        closed_r, closed_d = closed_rate_moments(
            geo, h, radius, np.eye(90), bundles, panel + 2, longitudes, angular
        )
        closed_work = np.vstack((pol.T @ closed_d / np.sqrt(OUTER - radius), tor.T @ closed_r))
        work = np.column_stack((native_work[:, :83], closed_work, native_work[:, 83:]))
        P += work[:count]
        T += work[count:]
        if i % 16 == 0:
            print("Physical mutual-work shell", i + 1, "/", len(r), flush=True)
    # A_t = -r Br (n x grad Y)/N. Its boundary-arc integral vanishes
    # on both zero-normal spheres. Retain the complete curved legs.
    perimeters = []
    for region, leg, _, _, ub, vb in pm["paths"]:
        _, x, r, dl = ribbon_paths(
            geo, region, leg, ub, vb, observation_knots(bm["options"]), order=angular
        )
        inside = (r != INNER) & (r != OUTER)
        r, m = sampled_perimeter_moments(h, x[inside], r[inside], dl[inside])
        z = radial_path_weights(
            dict(radii=[r], radial_flux=[-r[:, None] * m[:, 1] / N]), ell, radial
        )
        perimeters.append(z.ravel() @ df.reshape(-1, count))
    keep = finite["degrees"] <= degree
    np.testing.assert_array_equal(h.m, finite["orders"][keep])
    z = radial_path_weights(
        dict(radii=finite["radii"], radial_flux=finite["radial_flux"][:, :, keep]), ell, radial
    )
    flux = np.vstack((*perimeters, z.reshape(len(z), -1) @ df.reshape(-1, count)))
    write_packet(
        output,
        dict(
            poloidal=P,
            spectral_toroidal=T,
            poloidal_flux=flux,
            probes=probes,
            source_work=probes.T @ cov["upper_and_lower_work"][0],
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            reference_sha256=tm["sha256"],
            added=probe.shape[1],
            check_columns=[
                "reference 1",
                "reference 2",
                "leg 0 p1 cos4",
                "leg 1 p1 sin4",
                "leg 0 p3 cos5",
                "leg 1 p3 sin5",
                "leg 0 p4 cos4",
                "leg 1 p4 sin5",
            ],
            rule=[degree, radial, angular, longitudes, panel],
            paths=pm["paths"],
            bundles=fm["bundles"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(required=True)
    init = cmds.add_parser("fixed")
    init.add_argument("--meridional", choices=(2, 3, 4, 5), type=int, required=True)
    p = cmds.add_parser("work")
    for cmd, method in ((p, measure), (init, fixed_trial)):
        cmd.set_defaults(action=method)
        for key in ("folder", "reference", "output"):
            cmd.add_argument(key, type=Path)
    for key in ("degree", "radial", "angular", "longitudes", "panel"):
        p.add_argument("--" + key, type=int, required=True)
    args = vars(parser.parse_args())
    args.pop("action")(**args)
