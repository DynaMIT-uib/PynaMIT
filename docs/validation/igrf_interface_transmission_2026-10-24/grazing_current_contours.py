"""Ampère on finite enclosures of the complete switch current.

Integrate the actual volume and line currents through the patches.
Independently integrate their reconstructed magnetic field around the
edges. Reciprocity lets each contour test all currents in one shell
solve. The gradient part of the magnetic field has zero circulation.
"""

import argparse
from pathlib import Path

import numpy as np
from cap_toroidal_observer import physical_current_pairings
from coupled_current_checks import stable_current_flux
from experiments.igrf.closed_tube_currents import (
    local_return_patch_current,
    longitude_patch_current,
    meridional_patch_current,
)
from extend_longitude_potentials import write_packet
from global_current_refinement import extension_modes
from grazing_current_trials import full_trial
from localized_cap_currents import cell_polynomials, meridional_flux
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources, regular_cap_modes
from regular_cap_magnetic_work import closed_shell_loads
from scipy.special import roots_legendre
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_faraday import surface_coordinates
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_interior_current_loops import shell_contour
from scripts.tools.observe_native_toroidal_electric import shell_meridian
from shell_current import shell_current_source
from surface_form import fourier


def cap_patch_current(cap, leg, apex, longitude):
    """Integrate compact polynomial flux over the clipped rectangle."""
    z, w = roots_legendre(12)
    amin, amax = np.arctan(np.sqrt((np.maximum(apex, OUTER) - OUTER) / OUTER))
    vmin, vmax = longitude
    blocks = []
    for count, (lo, hi), half, modes, grazing in cap.bands:
        i, j, scale = np.asarray(modes).T
        i, j = i.astype(int), j.astype(int)
        az = np.clip(2 * (np.array([amin, amax]) - lo) / (hi - lo) - 1, -1, 1)
        x = az.mean() + (az[1] - az[0]) * z / 2
        A = meridional_flux(x, (az[1] - az[0]) * w / 2, i, grazing=grazing).sum(0)
        for centre in np.arange(count) * 2 * np.pi / count:
            V = np.zeros(len(modes))
            # Integrate each periodic image with nonempty intersection.
            first = int(np.ceil((vmin - centre - half) / (2 * np.pi)))
            last = int(np.floor((vmax - centre + half) / (2 * np.pi)))
            for k in range(first, last + 1):
                vz = np.clip((np.array(longitude) - centre - 2 * np.pi * k) / half, -1, 1)
                y = vz.mean() + (vz[1] - vz[0]) * z / 2
                V += ((vz[1] - vz[0]) * w * _density(y) / 2) @ cell_polynomials(y, j.max())[:, j]
            value = A * V * scale
            for side in (0, 1):
                blocks.append(value if side == leg else np.zeros_like(value))
    return cap.balanced(np.concatenate(blocks))


def contour_load(form, radius, labels, weights):
    """Pair b_T=-n×grad ψ around a contour, as a row acting on ψ."""
    load = np.zeros(form.shape)
    for patch, chart in enumerate(form.charts):
        ix = [i for i, label in enumerate(labels) if label[:2] == chart]
        if not ix:
            continue
        apex, v = np.asarray([labels[i][2:] for i in ix]).T
        q, da = shell_meridian(chart[0], radius, apex)
        V, Vv = fourier(v, (form.width - 1) // 2)
        side = np.full(len(q), patch)
        load += form.meridional_values(side, q, 1).T @ ((weights[ix, 0] * da)[:, None] * V)
        load += form.meridional_values(side, q).T @ (weights[ix, 1, None] * Vv)
    return load


def radial_orientation(geometry, leg, apex, longitude):
    """Sign of chart area relative to the outward normal."""
    tab, xu, xv = surface_coordinates(geometry, leg, apex, longitude)
    return np.sign(tab["points"][0] @ np.cross(xu[0], xv[0]))


def measure(folder, output):
    """Check crossing and one-sided patches on three actual spheres."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    old, meta = read_arrays(
        folder / "cap-trace-closed-current-and-sheet-enclosures-20261125.npz", pr
    )
    assert gh == meta["geometry_sha256"]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    basis, modes, _ = regular_cap_modes(folder, geo, pr)
    cap, settings = full_trial(folder, 24)
    end = full["count"] + 90 + settings["train"]
    paths = meta["paths"]
    volume = np.empty((len(paths), end))
    shell = np.zeros_like(volume)
    shell[:, :83] = old["sheet_current"]
    extra, _ = extension_modes()
    areas = {}
    for k, p in enumerate(paths):
        leg, ub, vb = p["leg"], p["apex"], p["longitude"]
        key = (leg, *ub, *vb)
        if key not in areas:
            # The perimeter is positively oriented in the chart. Its
            # signed area can differ from radially outward orientation.
            closed = np.zeros(90)
            if ub[0] < OUTER:
                md = meridional_patch_current(ub, vb, leg, 3, 3)
                phase = longitude_patch_current(ub, vb, leg, 16)
                local = local_return_patch_current(ub, vb, leg, 8, 32)
                compact = [b.lower_radial_current(ub, vb, leg=leg) for b in bundles[:5]]
                closed = (
                    radial_orientation(geo, leg, (ub[0] + min(ub[1], OUTER)) / 2, np.mean(vb))
                    * np.r_[compact, md[~extra], phase[:16], local, md[extra], phase[16:]]
                )
            smooth = stable_current_flux(basis, modes, geo, leg, ub, vb, radius=INNER, order=32)[
                :, 0
            ]
            cells = cap_patch_current(cap, leg, ub, vb)
            if ub[1] > OUTER:
                cells *= radial_orientation(geo, leg, (max(ub[0], OUTER) + ub[1]) / 2, np.mean(vb))
            areas[key] = np.r_[closed, smooth, cells]
        volume[k] = np.r_[old["volume_current"][k], areas[key]]
    archived, am = read_arrays(
        folder / "complete-volume-ampere-enclosures-k48-m48-20261119.npz",
        pr,
        keys=["transported_FAC"],
    )
    assert am["path_settings"] == paths
    np.testing.assert_allclose(
        volume[:, :103], archived["transported_FAC"], rtol=4e-13, atol=2e-14
    )
    rules = meta["rules"] + [[64, 64, 288, 12]]
    measured = np.empty((len(rules), len(paths), end))
    for j, rule in enumerate(rules):
        for r in meta["radii"]:
            src = shell_current_source(geo, full, r, rule)
            form = src.form
            form.factor()
            knots = np.unique(form.bases[form.charts.index(("closed", 0))].t)
            ids = [k for k, p in enumerate(paths) if p["radius"] == r]
            tests = []
            for k in ids:
                p = paths[k]
                _, _, uv, w = shell_contour(
                    geo, r, p["leg"], p["apex"], p["longitude"], knots, p["edge_order"]
                )
                tests.append(contour_load(form, r, uv, w))
            psi = form.solve(np.stack(tests, axis=-1))
            measured[j, ids] = physical_current_pairings(
                src, psi, closed_shell_loads(form, r, rule[-1], bundles), cap.shell_load(form, r)
            )[:, :end]
            if rule in meta["rules"]:
                np.testing.assert_allclose(
                    measured[j, ids, :83], old["full_circulation"][j, ids], rtol=3e-9, atol=2e-12
                )
            print("All FACs and sheets on finite contours:", rule[:2], r, flush=True)
    write_packet(
        output,
        dict(circulation=measured, volume_current=volume, sheet_current=shell),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            paths=paths,
            radii=meta["radii"],
            rules=rules,
            current_labels=settings["current_labels"],
            provenance=pr,
        ),
        source=__file__,
    )


def enclosed_smooth_currents(apex, longitude, leg, edges, order):
    """Exact charge in the periodic FACs through one traced patch."""
    from experiments.igrf.closed_tube_currents import spline_meridional_transport

    ub = np.clip(apex, INNER, OUTER)
    lo, hi = longitude
    centre, width = (lo + hi) / 2, hi - lo
    primitive, _ = spline_meridional_transport(ub, centre, edges, order)
    m = np.r_[0, np.repeat(np.arange(1, order + 1), 2)]
    arc = width * np.sinc(m * width / (2 * np.pi))
    signed = 1 - 2 * leg
    spline = signed * (primitive[1] - primitive[0]).reshape(-1, len(m)) * arc
    return np.r_[longitude_patch_current(ub, longitude, leg, order), spline.ravel()]


def enclosed_apex_currents(apex, longitude, leg, fine, order, coarse, count, cell):
    """Outward charge in periodic FACs and compact polynomial lobes."""
    from experiments.igrf.closed_tube_currents import apex_patch_longitudes
    from scipy.special import betainc

    periodic = enclosed_smooth_currents(apex, longitude, leg, fine, order)
    ub = np.clip(apex, INNER, OUTER)
    lo, hi = longitude
    signed = 1 - 2 * leg

    spacing = 2 * np.pi / count
    cuts = np.r_[lo, spacing * np.arange(np.floor(lo / spacing) + 1, np.ceil(hi / spacing)), hi]
    z, w = roots_legendre(4)
    v = cuts[:-1, None] + np.diff(cuts)[:, None] * (z + 1) / 2
    angular = np.einsum("i,j,ijk->k", np.diff(cuts) / 2, w, apex_patch_longitudes(v, count))
    fraction = betainc(4, 4, np.clip((ub[:, None] - coarse[:-1]) / np.diff(coarse), 0, 1))
    charge = fraction[1] - fraction[0]
    compact = (
        signed
        * np.r_[
            np.outer(charge[:-1] - charge[1:], angular).ravel(),
            charge[cell] * (angular[:-1] - angular[1:]),
        ]
    )
    return periodic, compact


def enclosed_refined_facs(geo, paths, edges, A):
    """Integrate traced FAC transport, without a magnetic field."""
    order = (A.shape[1] - 1) // 2
    enclosed = np.zeros((len(paths), A.shape[-1]))
    for i, p in enumerate(paths):
        lo, hi = p["apex"]
        if lo < OUTER:
            orientation = radial_orientation(
                geo, p["leg"], (lo + min(hi, OUTER)) / 2, np.mean(p["longitude"])
            )
            row = enclosed_smooth_currents(p["apex"], p["longitude"], p["leg"], edges, order)
            enclosed[i] = orientation * row[2 * order :] @ A.reshape(-1, A.shape[-1])
    return enclosed


def matched_contours(
    folder, output, trial, field_rules=None, *, compact_order=None, directions=None
):
    """Independently enclose all matched currents, including sheets."""
    from apex_height_observation import nested_flux_rows
    from apex_height_work import current_work_rows, height_profiles
    from closed_current_completion import trial_modes
    from compact_field_work import compact_residual_fields
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from periodic_current_work import periodic_labels
    from regular_cap_magnetic_work import bundle_loads

    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    parent, sm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    band, bm = read_arrays(trial, pr, keys=["signed_order", "profile"])
    archive, am = read_arrays(
        folder / "cap-trace-complete-refined-current-enclosures-20261125.npz",
        pr,
        keys=["volume_current", "sheet_current"],
    )
    assert sm["geometry_sha256"] == bm["geometry_sha256"] == am["geometry_sha256"] == gh
    assert bm["solution_sha256"] == sm["sha256"]
    idx, coarse = parent["old_indices"], np.asarray(sm["coarse_edges"])
    fine, added, nearby, density = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    knot = apex_prolongation(coarse, fine)
    first, last = bm["first_order"], bm["order"]
    assert first == sm["order"] + 1
    labels = periodic_labels(last, fine)
    m = (labels[:, 1] + 1) // 2
    low = m < first
    np.testing.assert_array_equal(labels[low], periodic_labels(first - 1, fine))
    np.testing.assert_array_equal(labels[~low, 0], band["profile"])
    np.testing.assert_array_equal(np.where(labels[:, 1] % 2, m, -m)[~low], band["signed_order"])
    modes, _, controls = trial_modes()
    count, cell = sm["longitude_count"], sm["column_cell"]
    paths, volume, sheet = am["paths"], [], []
    for i, path in enumerate(paths):
        leg, u, v = (path[k] for k in ("leg", "apex", "longitude"))
        via, patch = enclosed_apex_currents(u, v, leg, fine, last, coarse, count, cell)
        periodic, height = nested_flux_rows(via[None, low], knot, added, nearby, first - 1)
        meridian = meridional_patch_current(u, v, leg, 5, 5)[modes[len(controls) :]]
        # The stored original flux already uses chart orientation.
        orient = (
            radial_orientation(geo, leg, (u[0] + min(u[1], OUTER)) / 2, np.mean(v))
            if u[0] < OUTER
            else 1
        )
        raw = np.r_[archive["volume_current"][i], orient * meridian, orient * periodic[0]]
        assert len(raw) == max(idx) + 1
        extra = orient * np.r_[patch, height[0], via[~low]]
        volume.append(np.r_[raw[idx], extra])
        retained_sheet = np.zeros(len(raw))
        retained_sheet[: archive["sheet_current"].shape[1]] = archive["sheet_current"][i]
        sheet.append(np.r_[retained_sheet[idx], np.zeros_like(extra)])
    volume, sheet = np.asarray(volume), np.asarray(sheet)
    additions = {}
    source_meta = {}
    if directions is not None:
        from apex_height_work import height_shell_load
        from experiments.igrf.closed_tube_currents import spline_meridional_transport
        from surface_form import poisson_inverse

        if compact_order is not None:
            raise ValueError("Use one common field for the retained and added FACs.")
        y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges"])
        assert ym["geometry_sha256"] == gh
        Y, extra_edges = y["fine_currents"], y["apex_edges"]
        assert (Y.shape[1] - 1) // 2 == last
        additions["fine_volume_current"] = enclosed_refined_facs(geo, paths, extra_edges, Y)
        source_meta = dict(sources_sha256=ym["sha256"], solution_sha256=ym["solution_sha256"])
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, sm["order"])
    assert archive["volume_current"].shape[1] == full["count"] + 90 + cfg["train"]
    assert am["current_labels"] == cfg["current_labels"]
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    rules = [(48, last, 288, 10), (64, last + 16, 384, 12)] if field_rules is None else field_rules
    if any(m < last or nv <= 2 * m for _, m, nv, _ in rules):
        raise ValueError("The shell field and its quadrature must resolve every current phase.")
    if compact_order is not None and (
        len(rules) != 1 or not rules[0][1] < compact_order < rules[0][2] / 2
    ):
        raise ValueError("Choose one base shell rule and a resolved higher compact-field order.")
    line = np.empty((len(rules) + int(compact_order is not None), *volume.shape))
    if directions is not None:
        additions["fine_circulation"] = np.empty((len(rules), len(paths), Y.shape[-1]))
    for j, rule in enumerate(rules):
        dv = 2 * np.pi / count
        angular = cell_fourier_moments(dv * np.arange(count), dv, rule[1], 0)[..., 0]
        for r in am["radii"]:
            src = shell_current_source(geo, full, r, rule)
            form = src.form
            knots = np.unique(form.bases[form.charts.index(("closed", 0))].t)
            indices = [k for k, p in enumerate(paths) if p["radius"] == r]
            tests, boundaries = [], []
            for i in indices:
                p = paths[i]
                _, _, uv, weights = shell_contour(
                    geo, r, p["leg"], p["apex"], p["longitude"], knots, p["edge_order"]
                )
                tests.append(contour_load(form, r, uv, weights))
                boundaries.append((uv, weights))
            rhs = np.stack(tests, axis=-1)
            if directions is None:
                form.factor()
                psi = form.solve(rhs)
            else:
                # By Poisson reciprocity <loop,G j> = <j,G loop>.
                # One solve per contour tests every old and new FAC;
                # none of the enclosed-current integrals enter it.
                psi = poisson_inverse(form, rtol=1e-11)[0](rhs)
                load = height_shell_load(
                    form,
                    r,
                    extra_edges,
                    lambda u: spline_meridional_transport(u, 0, extra_edges, 0)[1],
                    last,
                    rule[-1],
                    Y,
                )
                additions["fine_circulation"][j, indices] = psi.reshape(
                    -1, len(indices)
                ).T @ load.reshape(-1, Y.shape[-1])
            line[j, indices] = current_work_rows(
                src,
                psi,
                r,
                rule[-1],
                training,
                cap,
                coarse,
                fine,
                density,
                angular,
                cell,
                idx,
                added_orders=(first, last),
            ).T
            if compact_order is not None:
                # L(psi_enriched) = L(psi_old) + sum L(phi_i)<j,phi_i>.
                # L is the magnetic line integral, not the enclosed FAC.
                high_rule = [rule[0], compact_order, *rule[2:]]
                high = shell_current_source(geo, full, r, high_rule)
                active = [b for b in training[:5] if r < b.apex + b.du]
                line[-1, indices] = line[j, indices]
                if active:
                    phi, overlap = compact_residual_fields(
                        high.form, rule[1], bundle_loads(high.form, r, active)
                    )
                    if max(overlap) > 1e-7:
                        raise ArithmeticError("The compact fields overlap the original trial.")
                    high_angular = cell_fourier_moments(
                        dv * np.arange(count), dv, compact_order, 0
                    )[..., 0]
                    work = current_work_rows(
                        high,
                        phi,
                        r,
                        rule[-1],
                        training,
                        cap,
                        coarse,
                        fine,
                        density,
                        high_angular,
                        cell,
                        idx,
                        added_orders=(first, last),
                    )
                    line_on_fields = np.stack(
                        [
                            contour_load(high.form, r, uv, w).ravel()
                            @ phi.reshape(-1, len(active))
                            for uv, w in boundaries
                        ]
                    )
                    line[-1, indices] += line_on_fields @ work.T
                del high
            print("Finite current enclosures:", rule[:2], r, flush=True)
    write_packet(
        output,
        dict(
            circulation=line,
            volume_current=volume,
            sheet_current=sheet,
            profile=band["profile"],
            signed_order=band["signed_order"],
            **additions,
        ),
        dict(
            scope=matched_contours.__doc__,
            geometry_sha256=gh,
            baseline_sha256=sm["sha256"],
            rules=rules if compact_order is None else [*rules, high_rule],
            field_models=["full trial"] * len(rules)
            + ([] if compact_order is None else ["base trial plus compact FAC fields"]),
            paths=paths,
            radii=am["radii"],
            **source_meta,
            provenance=pr,
        ),
        source=__file__,
    )


def finer_current_contours(folder, output, solution, directions, original, refined):
    """Measure transported FAC and magnetic circulation independently.

    Apply both shell fields to exactly the same fine currents. Their
    ionospheric returns do not add a singular sheet *in the gap*.
    Original separating sheets stay in the original current block.
    """
    from apex_height_work import height_shell_load
    from experiments.igrf.closed_tube_currents import spline_meridional_transport
    from regular_cap_magnetic_work import bundle_loads
    from surface_form import poisson_inverse

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges", "drives"])
    a, am = read_arrays(original, pr, keys=["volume_current", "sheet_current", "circulation"])
    b, bm = read_arrays(refined, pr, keys=["volume_current", "sheet_current"])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, ym, am, bm))
    assert ym["solution_sha256"] == sm["sha256"]
    assert am["baseline_sha256"] == bm["baseline_sha256"] == sm["baseline_sha256"]
    assert am["paths"] == bm["paths"] and am["radii"] == bm["radii"]
    for key in ("volume_current", "sheet_current"):
        np.testing.assert_array_equal(a[key], b[key])
    paths, edges, A = am["paths"], y["apex_edges"], y["fine_currents"]
    order = (A.shape[1] - 1) // 2
    base, high = am["rules"]
    (fine,) = bm["rules"]
    assert base[1] == order and base[:1] + base[2:] == high[:1] + high[2:]
    charge = enclosed_refined_facs(geo, paths, edges, A)
    line = np.zeros((3, *charge.shape))
    replay = []
    ix = [s["old_indices"].tolist().index(k) for k in native["regular"].shape[1] + np.arange(5)]
    for r in am["radii"]:
        ids = [i for i, p in enumerate(paths) if p["radius"] == r]
        for k, rule in ((0, base), (2, fine)):
            form = shell_current_source(geo, native, r, rule).form
            knots = np.unique(form.bases[form.charts.index(("closed", 0))].t)
            faces = []
            for i in ids:
                p = paths[i]
                _, _, uv, w = shell_contour(
                    geo, r, p["leg"], p["apex"], p["longitude"], knots, p["edge_order"]
                )
                faces.append((uv, w))
            Y = height_shell_load(
                form,
                r,
                edges,
                lambda u: spline_meridional_transport(u, 0, edges, 0)[1],
                order,
                rule[-1],
                A,
            )
            solve = poisson_inverse(form, rtol=1e-11)[0]
            psi = solve(Y)
            line[k, ids] = np.stack(
                [
                    contour_load(form, r, uv, w).ravel() @ psi.reshape(-1, A.shape[-1])
                    for uv, w in faces
                ]
            )
            if k == 0:
                active = [i for i, bundle in enumerate(tubes[:5]) if r < bundle.apex + bundle.du]
                line[1, ids] = line[0, ids]
                if active:
                    # Residual field D=(G1-G0)B of the compact sources.
                    # Project Y into their span in magnetic energy,
                    # and integrate that same field along the contour.
                    joined = shell_current_source(geo, native, r, high).form
                    phases = np.r_[: order + 1, high[1] + 1 : high[1] + order + 1]
                    B = bundle_loads(joined, r, [tubes[i] for i in active])
                    D = poisson_inverse(joined, rtol=1e-11)[0](B)
                    D[:, phases] -= solve(B[:, phases])
                    grad = joined.gradient(D) * np.sqrt(joined.weights)[..., None, None]
                    grad = grad.reshape(-1, len(active))
                    scale = np.linalg.norm(grad, axis=0)
                    gram = (grad / scale).T @ (grad / scale)
                    paired = D[:, phases].reshape(-1, len(active)).T @ Y.reshape(-1, A.shape[-1])
                    alpha = np.linalg.solve(gram, paired / scale[:, None]) / scale[:, None]
                    dl = np.stack(
                        [
                            contour_load(joined, r, uv, w).ravel() @ D.reshape(-1, len(active))
                            for uv, w in faces
                        ]
                    )
                    line[1, ids] += dl @ alpha
                    # Separately archived contour-by-source integrals.
                    kept = np.asarray(ix)[active]
                    archive = (a["circulation"][1] - a["circulation"][0])[np.ix_(ids, kept)]
                    replay.append(np.max(abs(dl - archive)))
            print("Fine FAC enclosures:", r, rule[:2], flush=True)
    write_packet(
        output,
        dict(volume_current=charge, circulation=line, drives=y["drives"], compact_replay=replay),
        dict(
            scope=finer_current_contours.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            directions_sha256=ym["sha256"],
            paths=paths,
            rules=[base, high, fine],
            field_models=["base", "base plus compact fields", "independent refined field"],
            provenance=pr,
        ),
        source=__file__,
    )


def physical_source_families(idx, old_count, patch_count, total):
    """Group physical currents independently of field modes."""
    group = np.zeros(total, dtype=int)
    group[: len(idx)] = (idx >= 83) & (idx < 88)  # five localized parent tube pairs
    group[len(idx) : len(idx) + patch_count] = 2
    group[len(idx) + patch_count : old_count] = 3
    group[old_count:] = 4
    return group


def shared_enclosures(output, step, circuit, fields):
    """Compare magnetic circulation with the enclosed current."""
    pr = {}
    k, km = read_arrays(step, pr, keys=["old_physical_currents", "fine_coefficients", "drives"])
    c, cm = read_arrays(circuit, pr, keys=["fixed_drive", "drives"])
    assert cm["step_sha256"] == km["sha256"]
    np.testing.assert_array_equal(k["drives"], c["drives"])
    old, new = k["old_physical_currents"], k["fine_coefficients"]
    errors = []
    rules = []
    paths = None
    transported = None
    for part in fields:
        a, am = read_arrays(part, pr)
        assert (
            am["sources_sha256"] == km["sources_sha256"]
            and am["solution_sha256"] == km["solution_sha256"]
        )
        if paths is not None and paths != am["paths"]:
            raise ValueError("Use identical physical patch boundaries in every field test.")
        paths = am["paths"]
        volume = a["volume_current"] @ old + a["fine_volume_current"] @ new
        sheet = a["sheet_current"] @ old
        if transported is not None:
            np.testing.assert_array_equal(transported[0], volume)
            np.testing.assert_array_equal(transported[1], sheet)
        transported = (volume, sheet)
        for L, F, rule in zip(a["circulation"], a["fine_circulation"], am["rules"], strict=True):
            # The difference is taken before applying signed currents.
            errors.append(
                (L - (a["volume_current"] + a["sheet_current"])) @ old
                + (F - a["fine_volume_current"]) @ new
            )
            rules.append(rule)
    if km["rule"] not in rules:
        raise ValueError("Include the field actually used by the new solve.")
    write_packet(
        output,
        dict(
            drives=k["drives"],
            fixed_drive=c["fixed_drive"],
            volume_current=volume,
            sheet_current=sheet,
            circulation_defect=errors,
        ),
        dict(
            scope=shared_enclosures.__doc__,
            paths=paths,
            rules=rules,
            solved_field=rules.index(km["rule"]),
            geometry_sha256=km["geometry_sha256"],
            step_sha256=km["sha256"],
            trial_order=km["trial_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def readjusted_enclosures(output, step, baseline, refined, fine, circuit, *, separate_loads=()):
    """Check finite Ampère patches on exactly the re-solved rates."""
    pr = {}
    keys = ["old_physical_currents", "fine_coefficients", "drives"]
    x, xm = read_arrays(
        step,
        pr,
        keys=keys + (["poloidal_work", "toroidal_work", "upper_work"] if separate_loads else []),
    )
    c, cm = read_arrays(circuit, pr, keys=["fixed_drive", "drives"])
    a, am = read_arrays(baseline, pr, keys=["volume_current", "sheet_current", "circulation"])
    b, bm = read_arrays(refined, pr, keys=["volume_current", "sheet_current", "circulation"])
    y, ym = read_arrays(fine, pr)
    assert cm["step_sha256"] == xm["sha256"] and ym["directions_sha256"] == xm["directions_sha256"]
    assert all(m["geometry_sha256"] == xm["geometry_sha256"] for m in (cm, am, bm, ym))
    assert ym["solution_sha256"] == xm["solution_sha256"]
    assert am["paths"] == bm["paths"] == ym["paths"] and am["rules"] + bm["rules"] == ym["rules"]
    for k in ("volume_current", "sheet_current"):
        np.testing.assert_array_equal(a[k], b[k])
    for k in (c, y):
        np.testing.assert_array_equal(k["drives"], x["drives"])
    old, new = x["old_physical_currents"], x["fine_coefficients"]
    closed = y["volume_current"]
    source = a["volume_current"] + a["sheet_current"]
    volume = a["volume_current"] @ old + closed @ new
    sheet = a["sheet_current"] @ old
    line = np.concatenate((a["circulation"], b["circulation"]))
    # Difference the operators before combining signed currents.
    error = np.einsum("fpi,tij->ftpj", line - source, old, optimize=True)
    error += np.einsum("fpi,tij->ftpj", y["circulation"] - closed, new, optimize=True)
    sampled = np.einsum("fpi,tij->ftpj", line, old, optimize=True)
    sampled += np.einsum("fpi,tij->ftpj", y["circulation"], new, optimize=True)
    fixed = c["fixed_drive"]
    paths = am["paths"]
    q = max(p["edge_order"] for p in paths)
    region = np.array(
        [
            "closed" if p["apex"][1] <= OUTER else "cap" if p["apex"][0] >= OUTER else "crossing"
            for p in paths
        ]
    )
    used = np.array([p["edge_order"] == q for p in paths])
    regions = ["closed", "crossing", "cap"]
    numerator, denominator = [], []
    for name in regions:
        take = used & (region == name)
        numerator.append(abs((error @ fixed)[..., take]).max(axis=-1))
        denominator.append(abs(((volume + sheet) @ fixed)[:, take]).max(axis=-1))
    split, detail = {}, {}
    if separate_loads:
        from current_krylov import read_search_history, retained_sources
        from green_switch_iteration import magnetic_span_step

        solution, rates, response, *history = separate_loads
        s, sm = read_arrays(solution, pr, keys=["old_indices"])
        _, parent = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
        x0, m0 = read_arrays(rates, pr, keys=["physical_candidate"])
        vb, mb = read_arrays(response, pr, keys=["physical_direction"])
        extra, _ = read_search_history(history, xm, ["physical_direction"], pr)
        assert sm["sha256"] == xm["solution_sha256"] and parent["sha256"] == sm["baseline_sha256"]
        assert (m0["sha256"], mb["sha256"]) == (xm["candidate_sha256"], xm["response_sha256"])
        old_basis = retained_sources(
            x0["physical_candidate"],
            vb["physical_direction"],
            [w["physical_direction"] for w in extra],
        )
        # Z=V+Y: subtract the work of V to isolate the fine FAC Y.
        H = x["poloidal_work"] + x["toroidal_work"]
        n = new.shape[1]
        z = np.arange(3 * n, 4 * n)
        o = np.setdiff1d(np.arange(len(H)), z)
        coupled = H[np.ix_(o, z)] - H[np.ix_(o, z - n)]
        coeff = magnetic_span_step(H[np.ix_(o, o)], np.column_stack((x["upper_work"][o], coupled)))
        driven = old_basis[:, o] @ coeff[:, :n]
        induced = old_basis[:, o] @ coeff[:, n:] @ new[-1]
        old_loads = np.stack((driven, induced))
        np.testing.assert_allclose(
            np.linalg.norm(driven + induced - old[-1]), 0, atol=1e-10 * np.linalg.norm(old[-1])
        )
        idx = s["old_indices"]
        count = (len(parent["coarse_edges"]) - 1) * parent["longitude_count"] - 1
        group = physical_source_families(idx, sm["old_count"], count, len(driven))
        # Apply the signed Ampère operator before any normalization.
        by_family = np.stack(
            [
                (line - source)[..., group == j] @ old_loads[:, None, group == j, :]
                for j in range(5)
            ]
        )
        fine_defect = (y["circulation"] - closed) @ new[-1]
        split = dict(
            old_rates_by_load=old_loads,
            fine_rates=new[-1],
            source_family=group,
            old_defect_by_family_and_load=by_family,
            fine_defect=fine_defect,
            enclosed_by_load=np.concatenate((source @ old_loads, (closed @ new[-1])[None])),
        )
        np.testing.assert_allclose(
            np.linalg.norm(by_family.sum(axis=(0, 1)) + fine_defect - error[:, -1]),
            0,
            atol=1e-9 * np.linalg.norm(error[:, -1]),
        )
        detail = dict(
            directions_sha256=xm["directions_sha256"],
            old_loads=["upper drive", "response to finer FACs"],
            source_families=[
                "other retained parent currents",
                "five original compact pairs",
                "local closed patches",
                "bisected apex profiles",
                "added longitude currents",
            ],
        )
    write_packet(
        output,
        dict(
            drives=x["drives"],
            fixed_drive=fixed,
            volume_current=volume,
            sheet_current=sheet,
            circulation=sampled,
            defect=error,
            linearity_replay=sampled - volume - sheet - error,
            fixed_defect_max=np.stack(numerator, axis=-1),
            fixed_enclosed_max=np.stack(denominator, axis=-1),
            **split,
        ),
        dict(
            scope=readjusted_enclosures.__doc__,
            geometry_sha256=xm["geometry_sha256"],
            solution_sha256=xm["solution_sha256"],
            step_sha256=xm["sha256"],
            trial_order=xm["trial_order"],
            paths=paths,
            field_models=ym["field_models"],
            regions=regions,
            **detail,
            provenance=pr,
        ),
        source=__file__,
    )


def check_enclosed_rates(folder, output, solution, measurement):
    """Compare enclosed charge and magnetic circulation on each rate."""
    from closed_switch_work import unit_drive_operator
    from scipy.linalg import cholesky

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate"])
    a, m = read_arrays(measurement, pr)
    if m["baseline_sha256"] == sm["sha256"]:
        rate, orders = s["rate"][-1], sm["orders"]
        state_axis = "Added height-current order; -1 is the original apex grid"
        assert rate.shape[1] + len(a["profile"]) == a["volume_current"].shape[1]
    else:
        assert m["baseline_sha256"] == sm["baseline_sha256"]
        band, _ = read_arrays(solution, pr, keys=["current_orders", "profile", "signed_order"])
        for key in ("profile", "signed_order"):
            np.testing.assert_array_equal(a[key], band[key])
        rate, orders = s["rate"], band["current_orders"]
        state_axis = "Maximum current longitude order in the common toroidal field"
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert m["geometry_sha256"] == sm["geometry_sha256"] == gm["geometry_sha256"]
    L = cholesky(g["physical_drive_gram"], lower=True)
    n = rate.shape[1]
    fac, sheets = a["volume_current"][:, :n], a["sheet_current"][:, :n]
    circulation = a["circulation"][:, :, :n]
    volume, sheet = fac @ rate, sheets @ rate
    line = np.einsum("rpc,mcd->rmpd", circulation, rate, optimize=True)
    # Difference the *current rows* before multiplying by the rates
    # as well: cancellations in raw source coordinates can be large.
    delta = np.einsum("rpc,mcd->rmpd", circulation - fac - sheets, rate, optimize=True)

    def norm(x):
        return np.linalg.norm(unit_drive_operator(x, L), axis=-1)

    source = norm(volume + sheet)
    settings = m["paths"]
    fine_order = max(k["edge_order"] for k in settings)
    ids = [i for i, p in enumerate(settings) if p["edge_order"] == fine_order]
    scale = source[:, ids].max(axis=-1)
    defect = norm(delta)
    regions = np.array(
        [
            "closed"
            if settings[i]["apex"][1] <= OUTER
            else "cap"
            if settings[i]["apex"][0] >= OUTER
            else "crossing"
            for i in ids
        ]
    )
    names = np.unique(regions)
    group_defect, group_source = [], []
    for name in names:
        selected = np.asarray(ids)[regions == name]
        group_defect.append(defect[:, :, selected].max(axis=-1))
        group_source.append(source[:, selected].max(axis=-1))
    numerator, denominator = np.stack(group_defect, axis=-1), np.stack(group_source, axis=-1)
    write_packet(
        output,
        dict(
            current_orders=orders,
            volume_current=volume,
            sheet_current=sheet,
            circulation=line,
            defect=delta,
            defect_max=defect,
            transported_max=source,
            relative_to_largest_enclosed=defect[:, :, ids].max(axis=-1) / scale,
            region_defect_max=numerator,
            region_transported_max=denominator,
            relative_to_region_enclosed=np.divide(
                numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator != 0
            ),
            contraction_replay_max=norm(line - volume - sheet - delta),
        ),
        dict(
            scope=check_enclosed_rates.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            rules=m["rules"],
            field_models=m.get("field_models", ["full trial"] * len(m["rules"])),
            paths=settings,
            finest_paths=ids,
            state_axis=state_axis,
            regions=names.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def closed_patch_budget(folder, output, solution, measurements):
    """Locate the closed-patch circulation error on one unchanged drive.

    The last field in the first measurement is the one used in the
    solve. Select its worst wholly closed patch, then keep the patch,
    upper drive, current rates and denominator fixed for every field.
    This diagnoses existing fields; it does not fit a source or a test.
    """
    from closed_switch_work import unit_drive_operator
    from scipy.linalg import cholesky

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "profile", "signed_order"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert sm["baseline_sha256"] == pm["sha256"] and gm["geometry_sha256"] == sm["geometry_sha256"]
    L = cholesky(g["physical_drive_gram"], lower=True)
    rate, idx = s["rate"][-1], s["old_indices"]
    # The first five closed compact sources have physical IDs 83..87.
    # Appended patches, bisected height profiles and periodic currents
    # are disjoint ranges in the documented physical source ordering.
    count = (len(pm["coarse_edges"]) - 1) * pm["longitude_count"] - 1
    group = physical_source_families(idx, sm["old_count"], count, len(rate))
    parts, rules, models = [], [], []
    for j, filename in enumerate(measurements):
        a, m = read_arrays(filename, pr)
        assert (
            m["baseline_sha256"] == sm["baseline_sha256"]
            and m["geometry_sha256"] == sm["geometry_sha256"]
        )
        for key in ("profile", "signed_order"):
            np.testing.assert_array_equal(a[key], s[key])
        source = a["volume_current"] + a["sheet_current"]
        if j == 0:
            paths = m["paths"]
            q = max(p["edge_order"] for p in paths)
            ids = np.array(
                [i for i, p in enumerate(paths) if p["edge_order"] == q and p["apex"][1] <= OUTER]
            )
            defects = unit_drive_operator((a["circulation"][-1, ids] - source[ids]) @ rate, L)
            worst = np.argmax(np.linalg.norm(defects, axis=-1))
            path = ids[worst]
            drive = defects[worst] / np.linalg.norm(defects[worst])
            current = unit_drive_operator(rate, L) @ drive
            scale = np.linalg.norm(unit_drive_operator(source[ids] @ rate, L), axis=-1).max()
            enclosed = source[path]
        else:
            assert m["paths"] == paths
            np.testing.assert_array_equal(source[path], enclosed)
        for line in a["circulation"][:, path]:
            parts.append(
                np.bincount(group, weights=(line - enclosed) * current, minlength=5) / scale
            )
        rules.extend(m["rules"])
        models.extend(m.get("field_models", ["full trial"] * len(m["rules"])))
    write_packet(
        output,
        dict(unit_drive=drive, signed_relative_defect=parts, transported_scale=scale),
        dict(
            scope=closed_patch_budget.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            path=paths[path],
            rules=rules,
            field_models=models,
            groups=[
                "other retained parent currents",
                "five original compact pairs",
                "local closed patches",
                "bisected apex profiles",
                "added longitude currents",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--trial", type=Path, help="Include the matched periodic/height currents.")
    mode.add_argument(
        "--fine-facs",
        type=Path,
        nargs=4,
        metavar=("SOLUTION", "DIRECTIONS", "ORIGINAL", "REFINED"),
        help=finer_current_contours.__doc__,
    )
    mode.add_argument("--matched-check", type=Path, nargs=2, metavar=("SOLUTION", "MEASUREMENT"))
    mode.add_argument(
        "--shared-rates",
        type=Path,
        nargs="+",
        help="Re-solved step, circuit measurements, then common-field Ampère packets.",
    )
    mode.add_argument(
        "--readjusted",
        nargs=5,
        type=Path,
        metavar=("STEP", "BASE_FIELD", "REFINED_FIELD", "FINE_FACS", "CIRCUIT"),
    )
    mode.add_argument(
        "--closed-budget",
        type=Path,
        nargs="+",
        help="Solution, actual field measurement, then independent fields.",
    )
    p.add_argument(
        "--separate-loads",
        type=Path,
        nargs="+",
        help="For --readjusted: solution, rates, response, then retained search packets in order.",
    )
    p.add_argument(
        "--compact-order",
        type=int,
        help="Also integrate circulation in the compact-enriched field.",
    )
    p.add_argument(
        "--include-facs",
        type=Path,
        help="Measure these additional FACs with the same shell field.",
    )
    p.add_argument(
        "--field-rule",
        type=int,
        nargs=4,
        action="append",
        metavar=("PANELS", "ORDER", "NV", "Q"),
        help="Change the shell field independently of the transported current.",
    )
    args = p.parse_args()
    if args.separate_loads and (not args.readjusted or len(args.separate_loads) < 3):
        p.error(
            "--separate-loads requires --readjusted and at least solution, rates and response."
        )
    if (args.compact_order is not None or args.include_facs is not None) and not args.trial:
        p.error("--compact-order and --include-facs apply to --trial.")
    if args.shared_rates:
        if len(args.shared_rates) < 3:
            p.error(
                "--shared-rates needs a step, its circuit measurement and at least the solved field."
            )
        shared_enclosures(args.output, *args.shared_rates[:2], args.shared_rates[2:])
    elif args.readjusted:
        readjusted_enclosures(args.output, *args.readjusted, separate_loads=args.separate_loads)
    elif args.fine_facs:
        finer_current_contours(args.folder, args.output, *args.fine_facs)
    elif args.closed_budget:
        if len(args.closed_budget) < 2:
            p.error("--closed-budget needs a solution and at least the actual field.")
        closed_patch_budget(
            args.folder, args.output, args.closed_budget[0], args.closed_budget[1:]
        )
    elif args.trial:
        matched_contours(
            args.folder,
            args.output,
            args.trial,
            args.field_rule,
            compact_order=args.compact_order,
            directions=args.include_facs,
        )
    elif args.matched_check:
        check_enclosed_rates(args.folder, args.output, *args.matched_check)
    else:
        measure(args.folder, args.output)
