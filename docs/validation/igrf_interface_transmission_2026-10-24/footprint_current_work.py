"""Identify the closed-current equations contributing to switch voltage.

Project the *test current*, never its voltage, in apex measure du dv.
Evaluate wider tests on the same magnetic rates. Only at the present
zero-normal-rate switch does changing the lower-surface return leave
the enclosed flux increment unchanged.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from apex_height_observation import smooth_switch_test_work
from apex_height_work import height_profiles, phase_indices
from closed_fac_coverage import axis_pair_projection, longitude_pair_projection, panel_rule
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import (
    apex_patch_longitudes,
    apex_patch_profiles,
    apex_prolongation,
    longitude_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from localized_cap_currents import cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cho_factor, cho_solve, eigvalsh, solve_triangular
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_fields import read_arrays


def selected_projection(target, patterns, radial_metric, phase_norm):
    """Project onto FACs after removing their coarse components."""
    duals = np.einsum("ij,jma,m->ima", radial_metric, patterns, phase_norm, optimize=True)
    gram = patterns.reshape(-1, patterns.shape[-1]).T @ duals.reshape(-1, patterns.shape[-1])
    rhs = np.einsum("ima,im->a", duals, target)
    amplitudes = np.linalg.solve(gram, rhs)
    return patterns @ amplitudes, rhs @ amplitudes


def current_family_spectrum(density, du, work, coarse_count):
    """Measure work on the closed FAC space without choosing a loop.

    Work is a linear functional on densities in du dv. In an
    orthonormal basis its squared norm is the sum of squared tests.
    Order the coarse functions first: the remainder then measures
    *only* the part orthogonal to the complete coarse family.
    """
    nr, phases, fields = work.shape
    gram = np.zeros((2, (phases + 1) // 2, fields, fields))
    riesz = np.zeros_like(work)
    for mean in (True, False):
        # The first radial source has unit integral. Its longitude mean
        # is inadmissible: it would inject net current into the gap.
        start = int(mean)
        angular = slice(0, 1) if mean else slice(1, None)
        measure = 2 * np.pi if mean else np.pi
        R = np.linalg.qr(np.sqrt(du[:, None]) * density[:, start:], mode="r")
        block = work[start:, angular]
        dual = solve_triangular(R.T, block.reshape(nr - start, -1), lower=True)
        riesz[start:, angular] = solve_triangular(R, dual).reshape(block.shape) / measure
        old, added = np.split(dual.reshape(block.shape), [coarse_count - start], axis=0)
        orders = ((np.arange(phases) + 1) // 2)[angular]
        for g, tests in zip(gram, (old, added), strict=True):
            np.add.at(g, orders, np.einsum("imd,ime->mde", tests, tests) / measure)
    return gram, riesz


def smooth_apex_profiles(u, edges):
    """Unit-integral return and zero-integral apex redistributions."""
    return np.column_stack(
        (longitude_transport(u, 0, 1)[1][:, 0], spline_meridional_transport(u, 0, edges, 0)[1])
    )


def footprint_apex_work(ends, edges, coeff, phase, riesz):
    """Separate physical apex support from the projected lobe's tail."""
    apex, _, width, _ = ends[0]
    u, du = panel_rule(np.unique(np.r_[edges, apex - width, apex + width]), 8)
    B = smooth_apex_profiles(u, edges)
    projected = B @ np.r_[1.0, coeff]
    compact = _density((u - apex) / width) / width
    lobes = np.stack((projected, projected * (abs(u - apex) > width), compact))
    angular = np.pi * phase  # longitude pair has zero mean
    return np.einsum("ji,imf,m->jf", (lobes * du) @ B, riesz, angular, optimize=True)


def cell_work_complement(radial, du, lobes, angular_gram, moments, pairs, riesz, measured):
    """Work on balanced cell FACs orthogonal to smooth currents.

    Everything here is in the physical source measure du dv, not the
    magnetic-energy metric. A cell lobe is a product in u and v, so no
    two-dimensional collocation matrix is needed. The longitude mean
    excludes the radial profile carrying net charge.
    """
    cross = radial.T @ (du[:, None] * lobes)
    full = np.kron(lobes.T @ (du[:, None] * lobes), angular_gram)
    projected = np.zeros_like(full)
    for start, modes, phase_norm in ((1, slice(0, 1), 2 * np.pi), (0, slice(1, None), np.pi)):
        R = np.linalg.qr(np.sqrt(du[:, None]) * radial[:, start:], mode="r")
        overlap = solve_triangular(R.T, cross[start:], lower=True)
        projected += np.kron(
            overlap.T @ overlap, moments[:, modes] @ moments[:, modes].T / phase_norm
        )
        if start == 0:
            nonzero_phase_projection = solve_triangular(R, overlap)
    gram = pairs @ (full - projected) @ pairs.T
    smooth = np.einsum("ia,imd,bm->abd", cross, riesz, moments, optimize=True)
    work = measured - pairs @ smooth.reshape(-1, measured.shape[-1])
    coefficients = cho_solve(cho_factor(gram), work)
    return dict(
        complement_work=work,
        complement_work_gram=work.T @ coefficients,
        lobe_coefficients=(pairs.T @ coefficients).reshape(lobes.shape[1], len(moments), -1),
        remaining_cell_norm2_fraction=eigvalsh(gram, pairs @ full @ pairs.T),
    ), nonzero_phase_projection


def cell_footprint_overlap(ends, fine, coarse, count, projection, moments):
    """Pair a held-out footprint with the unsmoothed lobe remainder."""
    (a, left, hu, hv), (b, right, ku, kv) = ends
    if (a, hu, hv) != (b, ku, kv):
        raise ValueError("Use a longitude pair with equal apex and support widths.")
    u, du = panel_rule(np.unique(np.r_[fine, a - hu, a + hu]), 8)
    w = du * _density((u - a) / hu) / hu
    radial = smooth_apex_profiles(u, fine)
    apex = w @ apex_patch_profiles(u, coarse)[0]
    smooth_apex = w @ radial @ projection
    centres = np.array([left, right])
    edges = np.unique(
        np.r_[
            2 * np.pi * np.arange(count + 1) / count,
            (centres - hv) % (2 * np.pi),
            (centres + hv) % (2 * np.pi),
        ]
    )
    v, dv = panel_rule(edges, 8)
    pair = _density(((v[:, None] - centres + np.pi) % (2 * np.pi) - np.pi) / hv) / hv
    angular = (dv * (pair[:, 0] - pair[:, 1])) @ apex_patch_longitudes(v, count)
    order = (moments.shape[1] - 1) // 2
    at = phase_indices(order, order)[0][1:]
    target = cell_fourier_moments(centres, hv, order, 0)[:, at, 0]
    smooth_angular = moments[:, 1:] @ ((target[0] - target[1]) / np.pi)
    return np.outer(apex, angular) - np.outer(smooth_apex, smooth_angular)


def cell_survey(output, solution, survey, equations, footprints):
    """Measure current work beyond the smooth closed FAC space."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    _, bm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    z, zm = read_arrays(survey, pr)
    a, am = read_arrays(equations, pr, keys=["current_equation_residual", "applied", "drives"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
    assert am["step_sha256"] == zm["steps_sha256"][-1]
    assert sm["baseline_sha256"] == bm["sha256"] and zm["footprints_sha256"] == fm["sha256"]
    assert fm["geometry_sha256"] == sm["geometry_sha256"] == zm["geometry_sha256"]
    assert am["sha256"] in zm["provenance"].values()
    np.testing.assert_array_equal(a["drives"], z["drives"])
    fine, coarse = z["apex_edges"], np.array(bm["coarse_edges"])
    np.testing.assert_array_equal(fine[np.searchsorted(fine, coarse)], coarse)
    cells, count = len(coarse) - 1, bm["longitude_count"]
    u, du = panel_rule(fine, 8)
    radial = smooth_apex_profiles(u, fine)
    lobes = apex_patch_profiles(u, coarse)[0]
    edges = 2 * np.pi * np.arange(count + 1) / count
    v, dv = panel_rule(edges, 8)
    angular = apex_patch_longitudes(v, count)
    riesz = z["work_density"][:, :, -1]
    order = (riesz.shape[1] - 1) // 2
    moments = cell_fourier_moments(edges[:-1], edges[1], order, 0)[
        :, phase_indices(order, order)[0], 0
    ]
    unit = np.eye(cells * count).reshape(cells, count, -1)
    col = unit[bm["column_cell"]]
    pairs = np.vstack(((unit[:-1] - unit[1:]).reshape(-1, cells * count), col[:-1] - col[1:]))
    rows = len(s["old_indices"]) + np.arange(len(pairs))
    np.testing.assert_array_equal(a["applied"][rows], 0)
    data, projection = cell_work_complement(
        radial,
        du,
        lobes,
        angular.T @ (dv[:, None] * angular),
        moments,
        pairs,
        riesz,
        sm["voltage_unit"] * a["current_equation_residual"][-1, rows],
    )
    extra = [
        np.einsum(
            "ij,ijd->d",
            cell_footprint_overlap(e, fine, coarse, count, projection, moments),
            data["lobe_coefficients"],
        )
        for e in f["endpoints"][1:]
    ]
    write_packet(
        output,
        dict(
            **data,
            apex_longitude_rad=f["apex_longitude_rad"][1:],
            drives=z["drives"],
            smooth_work_gram=z["density_work_gram_by_order"][:, -1, :, -1].sum(0),
            smooth_V=z["compact_lobe_on_smooth_density_V"][:, -1],
            cell_extra_V=extra,
        ),
        dict(
            scope=cell_survey.__doc__,
            step_sha256=am["step_sha256"],
            geometry_sha256=sm["geometry_sha256"],
            footprints_sha256=fm["sha256"],
            norm="squared dual norm per unit L2(du dv) density, not magnetic energy",
            limits="Switch with zero normal rate; projected current work, not a free re-solve or an independent circuit.",
            provenance=pr,
        ),
        source=__file__,
    )


def periodic_survey(output, solution, footprints, cases):
    """Locate unbalanced smooth FAC work without selecting a circuit."""
    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["old_indices", "profile", "signed_order", "diagnostic_drives"]
    )
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
    _, bm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    co, cm = read_arrays(Path(bm["difference_work"]["coordinates"]), pr, keys=["replaced"])
    _, original, _, gh = physical_current_sources(solution.parent, pr)
    assert gh == sm["geometry_sha256"] == fm["geometry_sha256"] == cm["geometry_sha256"]
    assert sm["baseline_sha256"] == bm["sha256"] and fm["solution_sha256"] == sm["sha256"]
    fields, hashes = [], []
    for step, equations in cases:
        _, km = read_arrays(step, pr, keys=[])
        a, am = read_arrays(equations, pr, keys=["drives", "current_equation_residual", "applied"])
        assert km["solution_sha256"] == sm["sha256"] and am["step_sha256"] == km["sha256"]
        np.testing.assert_array_equal(a["drives"], s["diagnostic_drives"])
        n = am["original_current_count"]
        r = np.column_stack((a["current_equation_residual"][-1, :n], a["applied"][:n]))
        work = smooth_switch_test_work(
            r,
            s,
            np.asarray(bm["coarse_edges"]),
            bm["order"],
            sm["old_count"],
            original["regular"].shape[1],
            co["replaced"],
        )
        residual, applied = np.split(work, 2, axis=-1)
        np.testing.assert_array_equal(applied, 0)
        fields.append(sm["voltage_unit"] * residual)
        hashes.append(km["sha256"])

    # The dual norm measures all admissible densities in du dv,
    # independently of the spacing or width of any observing ribbon.
    edges = np.asarray(sm["apex_edges"])
    u, du = panel_rule(edges, 8)
    radial = smooth_apex_profiles(u, edges)
    W = np.concatenate(fields, axis=-1)
    gram, riesz = current_family_spectrum(radial, du, W, radial.shape[1])

    # Width is set in physical km on the lower sphere. It varies in
    # apex coordinates around the ring; this is not a rigid rotation.
    high = (W.shape[1] - 1) // 2
    terms, tails, compact = [], [], []
    for ends in f["endpoints"][1:]:  # skip the separately represented control
        c, phase, _, _ = longitude_pair_projection(ends, edges, high, 16)
        v = np.einsum("i,imf,m->mf", np.r_[1.0, c], W, phase, optimize=True)
        terms.append(np.concatenate((v[:1], v[1::2] + v[2::2])))
        replay, tail, physical_lobe = footprint_apex_work(ends, edges, c, phase, riesz)
        np.testing.assert_allclose(replay, v.sum(axis=0), atol=2e-10, rtol=2e-11)
        tails.append(tail)
        compact.append(physical_lobe)
    count, nd = len(cases), s["diagnostic_drives"].shape[1]
    write_packet(
        output,
        dict(
            apex_longitude_rad=f["apex_longitude_rad"][1:],
            drives=s["diagnostic_drives"],
            apex_edges=edges,
            work_density=riesz.reshape(radial.shape[1], W.shape[1], count, nd),
            density_work_gram_by_order=gram[0].reshape(high + 1, count, nd, count, nd),
            footprint_by_order_V=np.asarray(terms).reshape(-1, high + 1, count, nd),
            outside_apex_support_V=np.asarray(tails).reshape(-1, count, nd),
            compact_lobe_on_smooth_density_V=np.asarray(compact).reshape(-1, count, nd),
        ),
        dict(
            scope=periodic_survey.__doc__,
            steps_sha256=hashes,
            footprints_sha256=fm["sha256"],
            footprint_fwhm_km=fm["fwhm_km_at_leg_zero"],
            geometry_sha256=gh,
            voltage_axes="site, source Fourier order, free solve, drive",
            interpretation="Projected current equations, not a measurement of the unprojected field. Dual norm uses L2(du dv), not magnetic energy.",
            provenance=pr,
        ),
        source=__file__,
    )


def coarse_ring_work(output, survey, footprints, family):
    """Split measured smooth-current work on a ring before re-solving.

    Project the work density in du dv, not in magnetic energy. The
    residual on the other currents can change when the fields move.
    """
    pr = {}
    s, sm = read_arrays(
        survey,
        pr,
        keys=[
            "apex_edges",
            "work_density",
            "footprint_by_order_V",
            "apex_longitude_rad",
            "drives",
        ],
    )
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
    a, am = read_arrays(
        family, pr, keys=["apex_edges", "signed_order", "profiles", "density_gram"]
    )
    assert (
        sm["footprints_sha256"] == fm["sha256"] and sm["geometry_sha256"] == am["geometry_sha256"]
    )
    np.testing.assert_array_equal(f["apex_longitude_rad"][1:], s["apex_longitude_rad"])
    fine, coarse = s["apex_edges"], a["apex_edges"]
    np.testing.assert_array_equal(fine[np.searchsorted(fine, coarse)], coarse)
    u, du = panel_rule(fine, 8)
    w = longitude_transport(u, 0, 1)[1][:, :1]
    F, C = [
        np.column_stack((w, spline_meridional_transport(u, 0, edges, 0)[1]))
        for edges in (fine, coarse)
    ]
    cross, G = C.T @ (du[:, None] * F), C.T @ (du[:, None] * C)
    order, profile = a["signed_order"], a["profiles"]
    m = int(max(abs(order)))
    measure = np.pi * (1 + (order == 0).astype(int))
    phase_index = 2 * abs(order) - (order > 0)  # mean, cos(v), sin(v), ...
    expected = G[np.ix_(profile, profile)] * (order[:, None] == order) * measure
    np.testing.assert_allclose(expected, a["density_gram"], rtol=2e-12, atol=2e-12)
    rho = s["work_density"]
    nc, nd = rho.shape[-2:]
    rho = rho.reshape(F.shape[1], -1, nc * nd)
    # Use exactly the admitted currents; in particular there is
    # no net-injecting longitude return in the uniform phase.
    rhs = measure[:, None] * np.einsum("bi,ibk->bk", cross[profile], rho[:, phase_index])
    fit = np.linalg.solve(a["density_gram"], rhs)
    restricted_gram = rhs.T @ fit
    represented = []
    for ends in f["endpoints"][1:]:
        coeff, phase, _, _ = longitude_pair_projection(ends, fine, m, 16)
        # Each footprint's two lobes carry opposite unit currents.
        assert phase[0] == 0
        radial = cross @ np.r_[1.0, coeff]
        represented.append((radial[profile] * measure * phase[phase_index]) @ fit)
    coarse_V = np.asarray(represented).reshape(-1, nc, nd)
    terms = s["footprint_by_order_V"]
    write_packet(
        output,
        dict(
            apex_longitude_rad=s["apex_longitude_rad"],
            drives=s["drives"],
            coarse_V=coarse_V,
            other_meridional_V=terms[:, : m + 1].sum(axis=1) - coarse_V,
            higher_orders_V=terms[:, m + 1 :].sum(axis=1),
            coarse_density_work_gram=restricted_gram.reshape(nc, nd, nc, nd),
        ),
        dict(
            scope=coarse_ring_work.__doc__,
            survey_sha256=sm["sha256"],
            family_sha256=am["sha256"],
            steps_sha256=sm["steps_sha256"],
            max_order=m,
            provenance=pr,
        ),
        source=__file__,
    )


def integrated_poloidal_bands(output, step, parts):
    """Sum finite-footprint work over all Green source nodes."""
    pr = {}
    _, sm = read_arrays(step, pr, keys=[])
    seen, fields = [], set()
    direct = bands = None
    invariant = ("cutoffs", "support_orders", "longitude_samples", "fixed_drive", "perimeter_V")
    for part in sorted(parts):
        p, m = read_arrays(part, pr)
        assert m["step_sha256"] == sm["sha256"] and m["geometry_sha256"] == sm["geometry_sha256"]
        fields.add((m["field_sha256"], m["path"], tuple(m["states"]), m["nodes"]))
        if direct is None:
            reference = {key: p[key] for key in invariant}
            direct = p["exact_source_V"].sum(axis=1)
            bands = p["longitude_bands_V"].sum(axis=1)
        else:
            for key in invariant:
                np.testing.assert_array_equal(p[key], reference[key])
            direct += p["exact_source_V"].sum(axis=1)
            bands += p["longitude_bands_V"].sum(axis=1)
        seen.extend(p["node_indices"])
    if len(fields) != 1 or sorted(seen) != list(range(next(iter(fields))[-1])):
        raise ValueError("Use every Green source node exactly once on one field and footprint.")
    field, path, states, nodes = fields.pop()
    write_packet(
        output,
        dict(exact_source_V=direct, longitude_bands_V=bands, **reference),
        dict(
            scope=integrated_poloidal_bands.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            step_sha256=sm["sha256"],
            parent_sha256=sm["step_sha256"],
            field_sha256=field,
            path=path,
            states=list(states),
            nodes=nodes,
            provenance=pr,
        ),
        source=__file__,
    )


def physical_footprint_budget(output, footprint, poloidal, toroidal):
    """Restore apex shape and longitude bands on one fixed field."""
    pr = {}
    f, fm = read_arrays(
        footprint,
        pr,
        keys=[
            "cases",
            "fixed_drive",
            "projected_V",
            "native_V",
            "geographic_V",
            "coarse_by_order_V",
        ],
    )
    p, pm = read_arrays(poloidal, pr)
    assert (
        pm["step_sha256"] == fm["step_sha256"] and pm["geometry_sha256"] == fm["geometry_sha256"]
    )
    np.testing.assert_array_equal(p["node_indices"], np.arange(pm["nodes"]))
    np.testing.assert_array_equal(f["fixed_drive"], p["fixed_drive"])
    path = pm["path"]
    i = f["cases"][:, 0].tolist().index(path)
    cutoff = f["coarse_by_order_V"].shape[2]
    u = f["fixed_drive"]
    bands = []
    seen = []
    radial = []
    for part in toroidal:
        t, tm = read_arrays(part, pr, keys=["indices", "footprint_band_V"])
        assert (
            tm["step_sha256"] == fm["step_sha256"]
            and tm["geometry_sha256"] == fm["geometry_sha256"]
        )
        assert tm["footprint_path"] == path and tm["rule"] == fm["solved_toroidal_rule"]
        bands.append(t["footprint_band_V"] @ u)
        seen.extend(t["indices"])
        radial.append((tm["radial_sha256"], tm["count"], tuple(tm["test_quadrature"])))
    if len(set(radial)) != 1 or sorted(seen) != list(range(radial[0][1])):
        raise ValueError("Use every radial shell exactly once on a single field and quadrature.")
    T = np.sum(bands, axis=0)
    j = p["cutoffs"].tolist().index(cutoff)
    projected = f["projected_V"][i, -1, -1] @ u
    same_band = np.array([p["longitude_bands_V"][-1, :, -1, j].sum(), T[: cutoff + 1].sum()])
    direct = np.array([p["exact_source_V"][-1].sum(), T.sum()])
    native = f["native_V"][i, -1] @ u
    geographic = f["geographic_V"][i, -1] @ u
    np.testing.assert_allclose(projected[0], p["projected_V"], rtol=1e-12)
    np.testing.assert_allclose(native[0], p["perimeter_V"], rtol=1e-12)
    stages = np.stack((projected, same_band, direct, native, geographic))
    write_packet(
        output,
        dict(
            stages_V=stages, change_V=np.diff(stages, axis=0), toroidal_by_order_V=T, fixed_drive=u
        ),
        dict(
            scope=physical_footprint_budget.__doc__,
            path=path,
            cutoff=cutoff,
            components=["poloidal", "toroidal"],
            stages=[
                "projected smooth footprint",
                "physical apex at cutoff",
                "full physical source",
                "native perimeter",
                "geographic perimeter",
            ],
            geometry_sha256=fm["geometry_sha256"],
            step_sha256=fm["step_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def paired_footprint_work(
    output, previous, current, spectrum, apertures, survey, poloidal, solution
):
    """Follow a closed current from its projection to its perimeter."""
    pr = {}
    p, pm = read_arrays(spectrum, pr)
    g, gm = read_arrays(apertures, pr, keys=["source_path", "width_ratio"])
    b, bm = read_arrays(survey, pr)
    f, fm = read_arrays(poloidal, pr, keys=["source_interval_V"])
    s, sm = read_arrays(solution, pr, keys=["signed_order"])
    assert bm["step_sha256"] == pm["step_sha256"] == fm["step_sha256"]
    assert bm["footprints_sha256"] == fm["footprints_sha256"] == gm["sha256"]
    assert gm["solution_sha256"] == sm["sha256"]
    assert pm["geometry_sha256"] == gm["geometry_sha256"] and pm["states"] == ["previous", "new"]
    path, u = pm["path"], p["fixed_drive"]
    np.testing.assert_array_equal(b["fixed_drive"], u)
    (site,) = np.flatnonzero((g["source_path"] == path) & (g["width_ratio"] == 1))
    projected, native, geographic = [], [], []
    for record, step in ((previous, pm["parent_sha256"]), (current, pm["step_sha256"])):
        a, am = read_arrays(record, pr)
        assert am["step_sha256"] == step and am["tests_sha256"] in gm["provenance"].values()
        np.testing.assert_array_equal(a["fixed_drive"], u)
        i = a["paths"].tolist().index(path)
        np.testing.assert_array_equal(a["applied_V"][:, i], 0.0)
        projected.append(
            np.stack(
                (a["projected_poloidal_V"][:, i] @ u, a["projected_toroidal_V"][:, i] @ u), axis=-1
            )
        )
        native.append(a["native_components_V"][i] @ u)
        rows = np.flatnonzero(a["geographic_cases"][:, 0] == path)
        j = rows[np.argmax(a["geographic_cases"][rows, 2])]
        geographic.append((a["geographic_cases"][j], a["geographic_components_V"][j] @ u))
    np.testing.assert_array_equal(geographic[0][0], geographic[1][0])
    np.testing.assert_allclose(p["perimeter_V"], np.asarray(native)[:, 0], rtol=1e-12)
    # The same compact apex lobe is held fixed while cutting only
    # its longitude spectrum. The geographic SH degree is a different
    # index: keep it on the magnetic sources, not on the test.
    T = b["toroidal_by_order_V"][:, site] @ u
    order = int(max(abs(s["signed_order"])))
    i = p["cutoffs"].tolist().index(order)
    if order >= len(T):
        raise ValueError("The toroidal field must include the retained test orders.")
    at_cutoff = np.column_stack((p["longitude_bands_V"][-1, -1, i], T[: order + 1].sum(0)))
    full = np.column_stack((p["exact_source_V"][-1], T.sum(0)))
    stages = np.stack(
        (
            *np.swapaxes(projected, 0, 1),
            at_cutoff,
            full,
            native,
            [entry[1] for entry in geographic],
        )
    )
    by_source = (f["source_interval_V"] @ u).sum(axis=0)
    np.testing.assert_allclose(by_source.sum((0, 2)), b["poloidal_V"] @ u, atol=1e-12)
    write_packet(
        output,
        dict(
            stages_V=stages,
            stage_changes_V=np.diff(stages, axis=0),
            rate_changes_V=stages[:, 1] - stages[:, 0],
            fixed_drive=u,
            geographic_case=geographic[0][0],
            source_path=g["source_path"],
            width_ratio=g["width_ratio"],
            aperture_components_V=np.stack((b["poloidal_V"] @ u, b["toroidal_V"] @ u), axis=-1),
            poloidal_by_degree_and_source_V=by_source,
            toroidal_by_test_order_V=T,
        ),
        dict(
            scope=paired_footprint_work.__doc__,
            step_sha256=pm["step_sha256"],
            geometry_sha256=pm["geometry_sha256"],
            path=path,
            cutoff=order,
            stages=[
                "smooth projected test",
                "extended projected test",
                "exact apex at cutoff",
                "full compact source",
                "native perimeter",
                "geographic perimeter",
            ],
            states=pm["states"],
            components=["poloidal", "toroidal"],
            poloidal_axes="geographic degree, aperture, original currents and sheets / added FACs, state",
            provenance=pr,
        ),
        source=__file__,
    )


def fine_work_span(edges, A, h, counts):
    """Measure how much fine work the supplied current patterns span.

    The Riesz density is a coarse function plus D h. Remove the
    complete coarse space from both D h and the trial directions
    in the source density norm, not the magnetic energy norm.
    """
    nd = h.shape[-1]
    u, du = panel_rule(edges, 8)
    coarse = edges[::2]
    B = np.sqrt(du[:, None]) * spline_meridional_transport(u, 0, coarse, 0)[1]
    w = np.sqrt(du[:, None]) * longitude_transport(u, 0, 1)[1][:, :1]
    D = np.sqrt(du[:, None]) * height_profiles(coarse)[-1](u)
    fields = []
    for phases, old, angular_norm in (
        (slice(0, 1), B, 2 * np.pi),
        (slice(1, None), np.column_stack((w, B)), np.pi),
    ):
        Q = np.linalg.qr(old, mode="reduced")[0]
        independent = D - Q @ (Q.T @ D)
        coefficients = np.concatenate((A[:, phases], h[:, phases]), axis=-1)
        values = np.einsum("ui,imk->umk", independent, coefficients, optimize=True)
        fields.append(np.sqrt(angular_norm) * values.reshape(-1, values.shape[-1]))
    fields = np.concatenate(fields)
    target = fields[:, -nd:]
    complete = target.T @ target
    represented = []
    for n in counts:
        basis = fields[:, :n]
        measured = basis @ np.linalg.lstsq(basis, target, rcond=None)[0]
        represented.append(measured.T @ measured)
    return complete, np.asarray(represented)


def selected_current_work(output, spectrum, sources):
    """Measure which fine work the selected FACs span."""
    pr = {}
    s, sm = read_arrays(
        spectrum, pr, keys=["riesz", "gram_by_order", "apex_edges", "fixed_drive", "drives"]
    )
    y, ym = read_arrays(sources, pr, keys=["contrast_currents", "apex_edges", "drives"])
    assert (
        ym["step_sha256"] == sm["step_sha256"] and ym["geometry_sha256"] == sm["geometry_sha256"]
    )
    for key in ("apex_edges", "drives"):
        np.testing.assert_array_equal(s[key], y[key])
    A = y["contrast_currents"]
    nd = s["drives"].shape[1]
    counts = [ym["retained_FAC_count"], A.shape[-1]]
    complete, represented = fine_work_span(
        y["apex_edges"], A, s["riesz"][-len(A) :, :, -nd:], counts
    )
    np.testing.assert_allclose(complete, s["gram_by_order"][1, :, -nd:, -nd:].sum(0), rtol=2e-12)
    write_packet(
        output,
        dict(
            counts=counts,
            full_fine_gram=complete,
            represented_fine_gram=represented,
            fixed_drive=s["fixed_drive"],
            drives=s["drives"],
        ),
        dict(
            scope=selected_current_work.__doc__,
            step_sha256=sm["step_sha256"],
            sources_sha256=ym["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def integrated_field_tests(directory, component, step, geometry, provenance):
    """Sum physical FAC tests once over the gap on one field mesh."""
    prefix = "p" if component == "poloidal" else "s"
    coarse, contrasts, energy = 0, 0, 0
    seen, rule = [], None
    for path in sorted(directory.glob(prefix + "*.npz")):
        part, meta = read_arrays(path, provenance)
        assert meta["component"] == component and meta["step_sha256"] == step
        assert meta["geometry_sha256"] == geometry
        field = (
            meta["field_sha256"]
            if component == "poloidal"
            else (meta["radial_sha256"], meta["rule"])
        )
        identity = (
            field,
            meta["count"],
            meta["test_quadrature"],
            part["coarse_work"].shape,
            part["work"].shape,
        )
        if rule is not None and identity != rule:
            raise ValueError("A current test cannot mix field meshes or integration rules.")
        rule = identity
        seen.extend(part["indices"])
        coarse += part["coarse_work"]
        contrasts += part["work"]
        if component == "toroidal":
            energy += part["energy"]
    if rule is None or sorted(seen) != list(range(rule[1])):
        raise ValueError(f"The {component} tests must cover the whole gap once.")
    return coarse, contrasts, rule[0], energy


def closed_field_equations(output, solution, step, parts):
    """Measure periodic FAC equations, without any circuit input."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    k, km = read_arrays(step, pr, keys=["drives", "toroidal_work", "span_coefficients"])
    assert sm["sha256"] == km["solution_sha256"] and sm["geometry_sha256"] == km["geometry_sha256"]
    edges = np.asarray(sm["apex_edges"])
    fine, _, _, contrasts = height_profiles(edges)
    u, du = panel_rule(fine, 8)
    coarse = smooth_apex_profiles(u, edges)
    extra = contrasts(u)
    currents = np.column_stack((coarse, extra))
    fields, identities = [], []
    n = 2 * k["drives"].shape[1]  # all drives on the previous and new rates
    for component in ("poloidal", "toroidal"):
        original, added, identity, energy = integrated_field_tests(
            parts, component, km["sha256"], km["geometry_sha256"], pr
        )
        # Only the mean of the first longitude-return density is
        # absent. Reinstate that zero before laying out cosine/sine.
        rows = np.pad(original.T, ((1, 0), (0, 0))).reshape(coarse.shape[1], -1, n)
        fields.append(np.vstack((rows, added.T.reshape(extra.shape[1], rows.shape[1], n))))
        identities.append(identity)
    assert identities[1][0] == km["radial_sha256"]
    np.testing.assert_array_equal(identities[1][1], km["rule"])
    P, T = np.asarray(fields) * sm["voltage_unit"]
    gram, density = current_family_spectrum(currents, du, P + T, coarse.shape[1])
    x = np.column_stack(k["span_coefficients"][[0, -1]])
    write_packet(
        output,
        dict(
            apex_edges=edges,
            drives=k["drives"],
            poloidal_work_V=P,
            toroidal_work_V=T,
            gram_by_order=gram,
            work_density=density,
            measured_toroidal_work=energy,
            solved_toroidal_work=x.T @ k["toroidal_work"] @ x,
        ),
        dict(
            scope=closed_field_equations.__doc__,
            geometry_sha256=km["geometry_sha256"],
            solution_sha256=sm["sha256"],
            step_sha256=km["sha256"],
            measured_field_ids=identities,
            work_axes="coarse return and redistributions, then fine contrasts; Fourier phase; previous/new drive columns",
            gram_axes="coarse / fine orthogonal complement; longitude order; drive columns squared",
            norm="dual work per unit current density in du dv; not magnetic energy",
            provenance=pr,
        ),
        source=__file__,
    )


def projected_circuit_work(endpoints, measured_edges, source_grids, W, quadrature):
    """Measure current work by order on each full apex grid.

    W carries component, measured radial test, phase and rate axes.
    Its last radial tests are fine-minus-coarse contrasts. Change
    coordinates exactly; only the physical FAC density is projected.
    """
    order = (W.shape[2] - 1) // 2
    fine, added, nearby, _ = height_profiles(measured_edges)
    P = apex_prolongation(measured_edges, fine)
    nested = np.column_stack((P, np.eye(len(P))[:, added] - P[:, nearby]))
    lifts = [apex_prolongation(edges, fine) for edges in source_grids]
    result = []
    for ends in endpoints:
        radial = []
        for edges, lift in zip(source_grids, lifts, strict=True):
            coeff, phase, area, _, _ = axis_pair_projection(ends, edges, order, quadrature)
            if np.array_equal(edges, measured_edges):
                radial.append(np.r_[area, coeff, np.zeros(len(added))])
            else:
                radial.append(np.r_[area, np.linalg.solve(nested, lift @ coeff)])
        v = np.einsum("li,cims,m->lmsc", radial, W, phase, optimize=True)
        result.append(np.concatenate((v[:, :1], v[:, 1::2] + v[:, 2::2]), axis=1))
    return np.stack(result)


def crossed_footprint_work(output, equations, apertures, survey):
    """Cross apex resolution with measured longitude orders."""
    pr = {}
    a, am = read_arrays(equations, pr, keys=["apex_edges", "poloidal_work_V", "toroidal_work_V"])
    f, fm = read_arrays(apertures, pr, keys=["endpoints", "source_path", "width_ratio"])
    b, bm = read_arrays(survey, pr, keys=["poloidal_V", "toroidal_V", "fixed_drive"])
    assert (
        bm["step_sha256"] == am["step_sha256"] and fm["solution_sha256"] == am["solution_sha256"]
    )
    assert (
        bm["footprints_sha256"] == fm["sha256"] and fm["geometry_sha256"] == am["geometry_sha256"]
    )
    u = b["fixed_drive"]
    W = np.stack((a["poloidal_work_V"], a["toroidal_work_V"]))
    W = W.reshape(*W.shape[:3], 2, len(u)) @ u
    edges = a["apex_edges"]
    fine = height_profiles(edges)[0]
    work = projected_circuit_work(f["endpoints"], edges, [edges, fine], W, 16)
    write_packet(
        output,
        dict(
            by_order_V=work,
            native_V=np.stack((b["poloidal_V"] @ u, b["toroidal_V"] @ u), axis=-1),
            source_path=f["source_path"],
            width_ratio=f["width_ratio"],
            fixed_drive=u,
            apex_cells=[len(edges) - 1, len(fine) - 1],
        ),
        dict(
            scope=crossed_footprint_work.__doc__,
            step_sha256=am["step_sha256"],
            geometry_sha256=fm["geometry_sha256"],
            footprints_sha256=fm["sha256"],
            axes="circuit, apex resolution, traced longitude order, previous/new, poloidal/toroidal",
            provenance=pr,
        ),
        source=__file__,
    )


def compare(
    folder,
    output,
    step,
    equations,
    coverage,
    sources,
    observation,
    *,
    all_currents=False,
    field_poloidal=None,
    field_toroidal=None,
    narrow_toroidal_degree=384,
):
    """Compare the projected sources' signed work with the circuits."""
    pr = {}
    _, native, _, gh = physical_current_sources(folder, pr)
    s, sm = read_arrays(
        folder / "bisected-apex-compact-incremental-switch-20261126.npz",
        pr,
        keys=["old_indices", "profile", "signed_order"],
    )
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    f, fm = read_arrays(
        folder / "bisected-apex-compact-current-system-factor-20261126.npz", pr, keys=["replaced"]
    )
    ends, em = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "paths",
            "span_coefficients",
            "drives",
            "old_toroidal_action" if field_toroidal is None else "toroidal_work",
            "native_poloidal_V",
            "native_toroidal_V",
        ],
    )
    keys = ["drives", "applied"]
    if field_poloidal is None:
        keys.append("poloidal_current_action")
    r, rm = read_arrays(equations, pr, keys=keys)
    b, bm = read_arrays(
        coverage, pr, keys=["apex_edges", "poloidal", "toroidal", "drives", "fixed_drive"]
    )
    y, ym = read_arrays(sources, pr, keys=["contrast_currents", "apex_edges"])
    o, om = read_arrays(observation, pr, keys=["cases", "components_V", "fixed_drive", "drives"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert bm["step_sha256"] == om["step_sha256"] == km["sha256"]
    # The upper load is unchanged. The parent file may supply that
    # load, but never a parent magnetic field for the new rates.
    allowed = [km["sha256"]] if field_poloidal is None else [km["sha256"], km["step_sha256"]]
    assert rm["step_sha256"] in allowed
    assert km["sources_sha256"] == ym["sha256"] and km["solution_sha256"] == sm["sha256"]
    assert fm["solution_sha256"] == sm["sha256"] and pm["sha256"] == sm["baseline_sha256"]
    assert all(m["geometry_sha256"] == gh for m in (em, sm, fm, km, ym, bm, om, gm))
    for a in (b, r, o):
        np.testing.assert_array_equal(a["drives"], k["drives"])
    np.testing.assert_array_equal(o["fixed_drive"], b["fixed_drive"])

    # Test identical rates on coarse redistributions B_i=U_i-w and on
    # added neutral contrasts D_j. Keep the two field components apart.
    X = np.concatenate(k["span_coefficients"][[0, -1]], axis=1)
    n = rm["original_current_count"]
    loads = []
    if field_poloidal is None:
        loads.append(r["poloidal_current_action"][:n] @ X)
    if field_toroidal is None:
        loads.append(k["old_toroidal_action"] @ X)
    loads.append(r["applied"][:n])
    loads = np.column_stack(loads)
    compact = native["regular"].shape[1]
    natural = smooth_switch_test_work(
        loads,
        s,
        np.asarray(pm["coarse_edges"]),
        pm["order"],
        sm["old_count"],
        compact,
        f["replaced"],
    )
    nf = X.shape[1]
    nd = k["drives"].shape[1]
    np.testing.assert_array_equal(natural[..., -nd:], 0)  # no upper work on a closed FAC
    patterns = y["contrast_currents"]
    control = {}
    offset = 0
    coarse_parts, extra_parts, field_ids = [], [], {}
    for name, directory in (("poloidal", field_poloidal), ("toroidal", field_toroidal)):
        if directory is None:
            coarse = natural[..., offset : offset + nf]
            offset += nf
            extra = b[name]
        else:
            rows, extra, field_ids[name], energy = integrated_field_tests(
                directory, name, km["sha256"], gh, pr
            )
            coarse = np.pad(rows.T, ((1, 0), (0, 0))).reshape(*natural.shape[:2], nf)
            if name == "toroidal":
                control["observed_toroidal_work"] = energy
                control["solved_toroidal_work"] = X.T @ k["toroidal_work"] @ X
        coarse_parts.append(coarse)
        extra_parts.append(extra.T.reshape(*patterns.shape[:2], nf))
    smooth = np.concatenate(coarse_parts, axis=-1)
    extra = np.concatenate(extra_parts, axis=-1)
    if field_poloidal is None and field_toroidal is None:
        # The original 250 km current and its smooth projection are
        # independent tests. The field-only route does not use that row.
        row = s["old_indices"].tolist().index(compact)
        control["represented_control_V"] = (
            loads[row, : 2 * nf].reshape(2, 2, nd).transpose(1, 0, 2) * sm["voltage_unit"]
        )
    edges = np.asarray(sm["apex_edges"])
    fine, added, nearby, density = height_profiles(edges)
    np.testing.assert_array_equal(fine, b["apex_edges"])
    np.testing.assert_array_equal(fine, y["apex_edges"])
    P = apex_prolongation(edges, fine)
    nested = np.column_stack((P, np.eye(len(P))[:, added] - P[:, nearby]))
    u, du = panel_rule(fine, 8)
    B = spline_meridional_transport(u, 0, edges, 0)[1]
    D = density(u)
    unit = sm["voltage_unit"]
    R = np.linalg.qr(np.linalg.cholesky(g["physical_drive_gram"]).T @ k["drives"], mode="r")
    if all_currents:
        radial = np.column_stack((longitude_transport(u, 0, 1)[1][:, 0], B, D))
        p, t = np.split(np.concatenate((smooth, extra)), 2, axis=-1)
        gram, riesz = current_family_spectrum(radial, du, unit * (p + t), smooth.shape[0])
        write_packet(
            output,
            dict(
                gram_by_order=gram,
                riesz=riesz,
                apex_edges=fine,
                fixed_drive=b["fixed_drive"],
                drives=k["drives"],
                physical_drive_factor=R.T,
                **control,
            ),
            dict(
                scope=current_family_spectrum.__doc__,
                geometry_sha256=gh,
                step_sha256=km["sha256"],
                measured_field_ids=field_ids,
                solved_toroidal_rule=km["rule"],
                poloidal_tests="physical field"
                if field_poloidal is not None
                else "individual coarse equations and physical contrasts",
                provenance=pr,
                gram_axes="coarse or fine-orthogonal-complement, longitude order, field, field; fields are previous drives then new drives",
                riesz_axes="radial density (w, coarse redistributions, bisected contrasts), real longitude phase, field",
                norm="V per unit FAC density in physical apex measure du dv; not magnetic energy",
            ),
            source=__file__,
        )
        return
    w = np.sqrt(du[:, None])
    beta = np.linalg.lstsq(w * B, w * D, rcond=None)[0]
    perp = w * (D - B @ beta)
    radial_metric = perp.T @ perp
    # Removing coarse content also removes its signed work.
    perp_work = extra - np.einsum("ij,imd->jmd", beta, smooth[1:], optimize=True)
    order = (patterns.shape[1] - 1) // 2
    phase_norm = np.r_[2 * np.pi, np.full(2 * order, np.pi)]
    cases = [[3, 208, narrow_toroidal_degree], [7, 208, 208], [0, 208, 208]]
    work, errors, native_V, geographic_V, spectra = [], [], [], [], []
    for case in cases:
        path = case[0]
        e = ends["endpoints"][ends["paths"].tolist().index(path)]
        coarse, phase, er, angular = longitude_pair_projection(e, edges, order, 12)
        refined, fine_phase, ef, _ = longitude_pair_projection(e, fine, order, 12)
        np.testing.assert_array_equal(phase, fine_phase)
        cs, ds = np.split(np.linalg.solve(nested, refined), [P.shape[1]])
        np.testing.assert_allclose(cs + beta @ ds, coarse, rtol=2e-11, atol=2e-13)
        # Resolve the longitude return and meridional redistribution.
        terms = np.stack((smooth[0], np.einsum("i,imd->md", coarse, smooth[1:]))) * phase[:, None]
        base = terms.sum(axis=(0, 1))
        spectra.append(terms[:, 1:].reshape(2, order, 2, 2 * nf).sum(axis=2))
        target = ds[:, None] * phase
        a, _, hu, _ = e[0]
        u, du = panel_rule(np.unique(np.r_[fine, a - hu, a + hu]), 12)
        norm2 = (du @ (_density((u - a) / hu) / hu) ** 2) * (phase_norm @ phase**2) / angular[-1]
        coarse_error2 = 1 - angular[-1] + angular[-1] * er**2
        selected_work, source_error2 = [base], [coarse_error2]
        for count in (ym["retained_FAC_count"], patterns.shape[-1]):
            selected, captured = selected_projection(
                target, patterns[..., :count], radial_metric, phase_norm
            )
            selected_work.append(base + np.einsum("im,imd->d", selected, perp_work))
            source_error2.append(coarse_error2 - captured / norm2)
        selected_work.append(base + np.einsum("im,imd->d", target, perp_work))
        source_error2.append(1 - angular[-1] + angular[-1] * ef**2)
        gained = (
            np.einsum("im,ij,jm,m->", target, radial_metric, target, phase_norm, optimize=True)
            / norm2
        )
        np.testing.assert_allclose(coarse_error2 - gained, source_error2[-1], atol=3e-13)
        i = k["paths"].tolist().index(path)
        native_V.append(
            np.stack(
                [k[key][[0, -1], i] for key in ("native_poloidal_V", "native_toroidal_V")], axis=1
            )
        )
        j = o["cases"].tolist().index(case)
        geographic_V.append(o["components_V"][[0, -1], j])
        work.append(selected_work)
        errors.append(np.sqrt(source_error2))

    projected = np.asarray(work).reshape(len(cases), 4, 2, 2, nd).transpose(0, 1, 3, 2, 4) * unit
    spectra = np.asarray(spectra).reshape(len(cases), 2, order, 2, 2, nd).swapaxes(3, 4) * unit
    np.testing.assert_allclose(spectra.sum(axis=(1, 2)), projected[:, 0], atol=1e-10)
    diff = (np.asarray(geographic_V)[:, None] - projected).sum(axis=3)
    write_packet(
        output,
        dict(
            cases=cases,
            fixed_drive=b["fixed_drive"],
            drives=k["drives"],
            relative_source_error=errors,
            native_V=native_V,
            geographic_V=geographic_V,
            **control,
            projected_V=projected,
            coarse_by_order_V=spectra,
            geographic_minus_projection_max_V=np.linalg.norm(
                unit_drive_operator(diff, R.T), axis=-1
            ),
            physical_drive_factor=R.T,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            step_sha256=km["sha256"],
            measured_field_ids=field_ids,
            solved_toroidal_rule=km["rule"],
            poloidal_tests="physical field"
            if field_poloidal is not None
            else "individual coarse equations and physical contrasts",
            levels=[
                "smooth coarse",
                "coarse plus first FACs",
                "coarse plus all selected FACs",
                "smooth fine",
            ],
            selected_counts=[ym["retained_FAC_count"], patterns.shape[-1]],
            projected_axes="circuit, source family, previous/new rate, poloidal/toroidal, drive",
            order_axes="circuit, longitude return/meridional redistribution, order from 1, previous/new rate, poloidal/toroidal, drive",
            source_norm="charge-balanced FAC density in traced du dv; independent of rate and voltage",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["crossed-footprint-work"]:
        parser = argparse.ArgumentParser(description=crossed_footprint_work.__doc__)
        for name in ("output", "equations", "apertures", "survey"):
            parser.add_argument(name, type=Path)
        crossed_footprint_work(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["closed-field-equations"]:
        parser = argparse.ArgumentParser(description=closed_field_equations.__doc__)
        for name in ("output", "solution", "step", "parts"):
            parser.add_argument(name, type=Path)
        closed_field_equations(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["cell-survey"]:
        parser = argparse.ArgumentParser(description=cell_survey.__doc__)
        for name in ("output", "solution", "survey", "equations", "footprints"):
            parser.add_argument(name, type=Path)
        cell_survey(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["coarse-ring-work"]:
        parser = argparse.ArgumentParser(description=coarse_ring_work.__doc__)
        for name in ("output", "survey", "footprints", "family"):
            parser.add_argument(name, type=Path)
        coarse_ring_work(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["periodic-survey"]:
        parser = argparse.ArgumentParser(description=periodic_survey.__doc__)
        for name in ("output", "solution", "footprints"):
            parser.add_argument(name, type=Path)
        parser.add_argument(
            "--case",
            dest="cases",
            type=Path,
            nargs=2,
            action="append",
            required=True,
            metavar=("STEP", "EQUATIONS"),
        )
        periodic_survey(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["poloidal-bands"]:
        parser = argparse.ArgumentParser(description=integrated_poloidal_bands.__doc__)
        for name in ("output", "step"):
            parser.add_argument(name, type=Path)
        parser.add_argument("parts", type=Path, nargs="+")
        integrated_poloidal_bands(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["physical-footprint"]:
        parser = argparse.ArgumentParser(description=physical_footprint_budget.__doc__)
        for name in ("output", "footprint", "poloidal"):
            parser.add_argument(name, type=Path)
        parser.add_argument("toroidal", nargs="+", type=Path)
        physical_footprint_budget(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["paired-footprint"]:
        parser = argparse.ArgumentParser(description=paired_footprint_work.__doc__)
        for name in (
            "output",
            "previous",
            "current",
            "spectrum",
            "apertures",
            "survey",
            "poloidal",
            "solution",
        ):
            parser.add_argument(name, type=Path)
        paired_footprint_work(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["selected-currents"]:
        parser = argparse.ArgumentParser(description=selected_current_work.__doc__)
        for name in ("output", "spectrum", "sources"):
            parser.add_argument(name, type=Path)
        selected_current_work(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output", "step", "equations", "coverage", "sources", "observation"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--all-currents",
        action="store_true",
        help="Test the complete smooth space without choosing a footprint.",
    )
    parser.add_argument(
        "--field-poloidal",
        type=Path,
        help="Integrate both coarse and fine tests on the summed Green field.",
    )
    parser.add_argument(
        "--field-toroidal", type=Path, help="Use direct shell-field tests on the same rates."
    )
    parser.add_argument(
        "--narrow-toroidal-degree",
        type=int,
        default=384,
        help="Measured geographic cutoff for the 100 km circuit.",
    )
    compare(**vars(parser.parse_args()))
