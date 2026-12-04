"""Independent geographic flux of the closed IGRF patch pairs."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from closed_exchange_currents import closed_test_density
from closed_exchange_observation import ribbon_weights
from closed_footprint_voltage import footprint_weights
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import (
    apex_column_transport,
    apex_patch_longitudes,
    apex_patch_profiles,
    apex_patch_transport,
    longitude_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from periodic_current_solve import return_current_integrals
from periodic_current_work import periodic_apex_edges
from regular_cap_weak_faraday import closed_meridian_rule
from scipy.linalg import cholesky, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.observe_coupled_fields import read_arrays


def upper_group_norm(voltage, drive_factor):
    """Largest voltage gain on each eight-circuit upper group."""
    rows = unit_drive_operator(voltage, drive_factor)
    return np.linalg.svd(rows.reshape(*rows.shape[:-2], 5, 8, -1), compute_uv=False)[..., 0]


def compare(folder, output, solution):
    """Apply independent signed circuit rows to the new switch rates."""
    pr = {}
    s, sm = read_arrays(solution, pr)
    gh, unit = sm["geometry_sha256"], sm["voltage_unit"]

    def packet(stem, keys=(), day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    g, _ = packet("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(g["physical_drive_gram"], lower=True)
    ref, _ = packet("crossed-apex-precise-observations", ["paths", "geographic_V", "upper_V"])
    paths = ref["paths"]
    idx = s["old_indices"]
    labels, _ = packet("crossed-apex-switch", ["labels"])
    _, base = packet("crossed-apex-poloidal-work")
    n = base["old_count"]
    nraw = n + len(labels["labels"])
    nnew = s["selected"].shape[1]
    old_rows = np.zeros((3, max(paths) + 1, nraw))
    new_rows = np.zeros((3, max(paths) + 1, nnew))
    first, _ = packet("closed-exchange-closed-check", ["observer_flux"])
    old_rows[0, :7, :n] = first["observer_flux"][:, :n]
    for c in ("poloidal", "toroidal"):
        at, _ = packet("closed-footprint-voltage-" + c, ["flux"])
        added, _ = packet("crossed-apex-observer-" + c, ["flux", "labels"])
        remote, _ = packet("crossed-apex-observer-footprint-" + c, ["flux", "labels"])
        for a in (added, remote):
            np.testing.assert_array_equal(a["labels"], labels["labels"])
        old_rows[0, 7:10, :n] += at["flux"][-1, :, :n]
        old_rows[0, :7, n:] += added["flux"][-1, -1]
        old_rows[0, 7:10, n:] += remote["flux"][-1, -1]
        for group in ("0_1_2", "3_4_5", "7_8_9", "10_11", "12_13"):
            a, m = packet(f"crossed-apex-geographic-{c}-{group}", ["paths", "flux"])
            for (lo, _), values in zip(m["bands"], a["flux"], strict=True):
                old_rows[{1: 0, 145: 1, 177: 2}[lo], a["paths"]] += values
        found = []
        for group in ("2_3", "12_13", "0_1_4_5", "7_8_9", "10_11"):
            a, m = packet(f"adjacent-apex-geographic-{c}-{group}", ["flux"])
            assert (m["apex_edges"], m["longitude_count"]) == (
                sm["apex_edges"],
                sm["longitude_count"],
            )
            np.testing.assert_array_equal(m["bands"], [[1, 144], [145, 176], [177, 208]])
            new_rows[:, m["paths"]] += a["flux"]
            found.extend(m["paths"])
        np.testing.assert_array_equal(sorted(found), paths)
    rows = unit * np.concatenate(
        (old_rows[:, paths][:, :, idx], new_rows[:, paths]), axis=-1
    ).cumsum(axis=0)
    lower = np.einsum("cpi,bsid->bscpd", rows, s["rate"], optimize=True)
    np.testing.assert_allclose(lower[-1, 0, -1], ref["geographic_V"][1], rtol=2e-8, atol=2e-7)
    cap, _ = packet("closed-exchange-cap-check", ["observer_flux", "applied_V"])
    periodic, patch = [], []
    for group in ("original", "new", "fresh"):
        a, m = packet("crossed-apex-observer-" + group, ["flux", "labels"])
        b, bm = packet("adjacent-apex-geographic-upper-" + group, ["flux"])
        np.testing.assert_array_equal(a["labels"], labels["labels"])
        assert m["paths"] == bm["paths"] and bm["bands"] == [[1, 144], [145, 176]]
        assert (bm["apex_edges"], bm["longitude_count"]) == (
            sm["apex_edges"],
            sm["longitude_count"],
        )
        periodic.append(a["flux"][-1, -1])
        patch.append(b["flux"].sum(axis=0))
    parent = np.column_stack((cap["observer_flux"][:, :n], np.vstack(periodic)))
    upper_rows = unit * np.column_stack((parent[:, idx], np.vstack(patch)))
    upper = cap["applied_V"] + upper_rows @ s["rate"]
    np.testing.assert_allclose(upper[-1, 0], ref["upper_V"][1], rtol=2e-8, atol=2e-6)

    def maximum(a):
        return np.linalg.norm(unit_drive_operator(a, L), axis=-1)

    upper_scale = upper_group_norm(cap["applied_V"], L)
    upper_defect = upper_group_norm(upper, L) / upper_scale
    a, am = packet(
        "adjacent-apex-angular-placement",
        ["parent_response_per_patch", "new_rate", "native_endpoint_step_V"],
    )
    # Each added physical source also induces a response of the
    # previously retained currents. Keep that signed cancellation.
    inherited = a["parent_response_per_patch"]
    effective = rows[-1, :, len(idx) :] - rows[-1, :, : len(idx)] @ inherited
    direction_volt = lower[-1, 0, -1] + effective @ a["new_rate"]
    direction_upper = (
        upper[-1, 0]
        + (upper_rows[:, len(idx) :] - upper_rows[:, : len(idx)] @ inherited) @ a["new_rate"]
    )
    delta = unit_drive_operator(lower[-1, -1, -1] - lower[-1, 0, -1], L)
    drives = solve_triangular(
        L.T, (delta / np.linalg.norm(delta, axis=-1)[:, None]).T, lower=False
    )
    signed_source = effective * (a["new_rate"][-1] @ drives).T
    coarse, _ = packet(
        "adjacent-apex-pair-source-control", ["old_indices", "selected", "bands", "rate"]
    )
    for key in ("old_indices", "selected", "bands"):
        np.testing.assert_array_equal(coarse[key], s[key])
    source_quadrature = rows[-1] @ (s["rate"][-1, -1] - coarse["rate"][-1, -1])
    coordinate_step = (
        rows[-1] @ s["order_change_rate"] if s["order_change_rate"].size else np.empty((0, len(L)))
    )
    # Reassemble the physical currents, including the 32 retained
    # transfers that predate the periodic source block.
    geo, _, _, geometry_hash = physical_current_sources(folder, pr)
    assert geometry_hash == gh
    a, prior_balance = packet("crossed-apex-current-balance", ["radial_fac_rate"])
    patches = prior_balance["patches_u0_u1_v0_v1"]
    edges, count = np.array(sm["apex_edges"]), sm["longitude_count"]
    sources = [
        (partial(longitude_transport, order=64), "longitude"),
        (partial(spline_meridional_transport, radial_cells=edges, order=64), "apex"),
        (partial(apex_patch_transport, edges=edges, count=count), "apex"),
    ]
    meridians = (2 * np.pi / count) * np.arange(-count, 2 * count + 1)
    area, perimeter = return_current_integrals(geo, edges, patches, sources, meridians)
    periodic = np.zeros((*s["rate"].shape[:2], len(labels["labels"]), len(L)))
    periodic[..., idx[idx >= n] - n, :] = s["rate"][..., np.flatnonzero(idx >= n), :]
    lookup = {raw: k for k, raw in enumerate(idx)}
    shared = [lookup[int(k)] for k in np.r_[103:119, 157:173]]
    periodic[..., :32, :] += s["rate"][..., shared, :]
    family = np.concatenate((periodic, s["rate"][..., len(idx) :, :]), axis=-2)
    fac, sheet = area @ family, perimeter @ family
    # The archived comparison uses ordinary instead of refined rates;
    # reproduce its unchanged, degree-48 current before using new ones.
    np.testing.assert_allclose(fac[0, 0], a["radial_fac_rate"][0, -1], rtol=2e-4, atol=3e-9)
    continuity = maximum(fac + sheet) / maximum(fac)
    write_packet(
        output,
        dict(
            paths=paths,
            bands=s["bands"],
            selected=s["selected"],
            cutoffs=[144, 176, 208],
            closed_V=lower,
            closed_V_per_current=rows,
            upper_V_per_current=upper_rows,
            closed_max_V=maximum(lower),
            upper_V=upper,
            upper_applied_V=cap["applied_V"],
            upper_relative=upper_defect,
            closed_family_fac_rate=fac,
            closed_family_sheet_outflow=sheet,
            closed_family_current_defect=continuity,
            coordinate_step_V=coordinate_step,
            angular_trial_V=direction_volt,
            angular_trial_max_V=maximum(direction_volt),
            angular_trial_upper_relative=upper_group_norm(direction_upper, L) / upper_scale,
            angular_full_solve_difference_V=maximum(direction_volt[-1] - lower[-1, -1, -1]),
            angular_half_solve_difference_V=maximum(direction_volt[0] - lower[-1, 2, -1]),
            signed_patch_change_V=signed_source.reshape(len(paths), -1, count),
            poloidal_source_quadrature_step_V=source_quadrature,
            source_step_max_V=maximum(lower[-1, 1:, -1] - lower[-1, 0, -1]),
            solved_field_step_max_V=maximum(lower[-1, :, -1] - lower[-2, :, -1]),
            observer_step_max_V=maximum(lower[-1, :, -1] - lower[-1, :, -2]),
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=gh,
            paths=paths.tolist(),
            geographic_degrees=[144, 176, 208],
            finest_closed_max_V=maximum(lower[-1, -1, -1]).tolist(),
            finest_upper_percent=(100 * upper_defect[-1, -1]).tolist(),
            closed_current_family="Periodic and adjacent patch FACs with their own lower sheets; not the total current.",
            current_patches=patches,
            angular_trials=am["source_trials"],
            source_quadrature_change_max_V=maximum(source_quadrature).tolist(),
            finest_closed_current_defect=continuity[-1, -1].tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def compare_complete(folder, output, solution):
    """Observe the completed FAC grid on fixed physical loops."""
    pr = {}
    s, sm = read_arrays(solution, pr)
    cell, count = sm["column_cell"], sm["longitude_count"]
    edges = np.asarray(sm["apex_edges"])
    unit, gh = sm["voltage_unit"], sm["geometry_sha256"]

    def packet(stem, keys=(), day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    base, _ = packet(
        "adjacent-apex-independent-switch",
        [
            "paths",
            "cutoffs",
            "closed_V_per_current",
            "upper_V_per_current",
            "closed_V",
            "upper_V",
            "upper_applied_V",
        ],
    )
    ids = base["paths"].tolist()
    n = count - 1
    assert base["closed_V_per_current"].shape[-1] + n == s["rate"].shape[-2]
    trials = s["selected"].sum(axis=1)
    nu = len(edges) - 1
    np.testing.assert_array_equal(
        trials, [0, (nu - 1) * count, (nu - 1) * count + (count // 2), nu * count - 1]
    )
    np.testing.assert_array_equal(base["cutoffs"], [144, 176, 208])

    def flux(group, bands):
        a, m = packet("complete-apex-geographic-" + group, ["flux"])
        assert (m["column_cell"], m["longitude_count"], m["apex_edges"]) == (
            cell,
            count,
            edges.tolist(),
        )
        np.testing.assert_array_equal(m["bands"], bands)
        return a["flux"], m["paths"]

    lower_add = np.zeros((3, len(ids), n))
    for part in ("toroidal", "poloidal"):
        found = []
        for group in ("2_3", "12_13", "0_1_4_5", "7_8_9", "10_11"):
            f, paths = flux(part + "-" + group, [[1, 144], [145, 176], [177, 208]])
            take = [ids.index(path) for path in paths]
            lower_add[:, take] += f
            found.extend(take)
        np.testing.assert_array_equal(sorted(found), np.arange(len(ids)))
    rows = np.concatenate((base["closed_V_per_current"], unit * lower_add.cumsum(axis=0)), axis=-1)
    lower = np.einsum("cpi,bsid->bscpd", rows, s["rate"], optimize=True)
    upper_add = []
    for group in ("original", "new", "fresh"):
        f, paths = flux("upper-" + group, [[1, 144], [145, 176]])
        _, parent = packet("adjacent-apex-geographic-upper-" + group, [])
        assert paths == parent["paths"]
        upper_add.append(f.sum(axis=0))
    upper_rows = np.column_stack((base["upper_V_per_current"], unit * np.vstack(upper_add)))
    upper = base["upper_applied_V"] + upper_rows @ s["rate"]
    for old, new in ((0, 0), (-1, 1)):
        np.testing.assert_allclose(lower[-1, new], base["closed_V"][-1, old], rtol=2e-8, atol=2e-7)
        np.testing.assert_allclose(upper[-1, new], base["upper_V"][-1, old], rtol=2e-8, atol=2e-7)
    gram, _ = packet("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(gram["physical_drive_gram"], lower=True)

    def maximum(v):
        return np.linalg.norm(unit_drive_operator(v, L), axis=-1)

    upper_rel = upper_group_norm(upper, L) / upper_group_norm(base["upper_applied_V"], L)

    # Compare physical charge transport with the independent Cartesian
    # line integral of its sheet return, on both legs of a cut through
    # the populated row and across the periodic seam.
    geo, _, _, geometry_hash = physical_current_sources(folder, pr)
    assert geometry_hash == gh
    u0, u1 = edges[cell : cell + 2]
    patches = [(u0 + 0.15 * (u1 - u0), u1 - 0.23 * (u1 - u0), -0.14, 0.09)]
    source = partial(apex_column_transport, edges=edges, count=count, cell=cell)
    area, perimeter = return_current_integrals(
        geo,
        edges,
        patches,
        [(source, "longitude")],
        2 * np.pi / count * np.arange(-count, 2 * count + 1),
    )
    incoming, outflow = area @ s["rate"][-1, -1, -n:], perimeter @ s["rate"][-1, -1, -n:]
    assert np.all(maximum(incoming) > 0)
    target_order = [list(s["paths"]).index(i) for i in ids]
    unresolved = (s["unresolved_gram"].diagonal(axis1=-2, axis2=-1) / s["test_gram"].diagonal())[
        :, target_order
    ]
    write_packet(
        output,
        dict(
            paths=ids,
            bands=s["bands"],
            selected=s["selected"],
            closed_V=lower,
            closed_V_per_current=rows,
            upper_V=upper,
            upper_V_per_current=upper_rows,
            upper_applied_V=base["upper_applied_V"],
            closed_max_V=maximum(lower),
            upper_relative=upper_rel,
            source_step_max_V=maximum(lower[-1, 1:, -1] - lower[-1, :-1, -1]),
            observer_step_max_V=maximum(lower[-1, :, -1] - lower[-1, :, -2]),
            solved_field_step_max_V=maximum(lower[-1, :, -1] - lower[-2, :, -1]),
            ordering_step_max_V=maximum(rows[-1] @ s["order_change_rate"]),
            native_closed_V=s["native_V"][:, target_order],
            missing_test_energy_fraction=unresolved,
            bridge_fac=incoming,
            bridge_sheet_outflow=outflow,
        ),
        dict(
            scope=compare_complete.__doc__,
            geometry_sha256=gh,
            number_added=trials.tolist(),
            paths=ids,
            cell=cell,
            apex_interval=[u0, u1],
            finest_closed_max_V=maximum(lower[-1, -1, -1]).tolist(),
            finest_upper_percent=(100 * upper_rel[-1, -1]).tolist(),
            bridge_patch=patches,
            bridge_current_relative=(maximum(incoming + outflow) / maximum(incoming)).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def magnetic_current(folder, output, solution):
    """Compare curl of the solved magnetic rate with all physical FACs.

    On a sphere the poloidal tangential field is a gradient. Only the
    toroidal field contributes radial curl. Test it with independent
    geographic harmonics: ∫Y curl b dA = ℓ(ℓ+1) ∫Y ψ dA / r².
    """
    from apex_patch_work import combined_parent_load, local_shell_loads
    from closed_current_completion import trial_modes
    from grazing_current_observation import grouped_flux
    from grazing_current_trials import full_trial
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from periodic_current_observation import periodic_flux_work, physical_flux
    from regular_cap_enrichment import parent_cap_sources, regular_cap_modes
    from scripts.tools.check_igrf_spectral_energy import source_synthesis
    from shell_current import shell_current_source

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "rate"])
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert sm["geometry_sha256"] == gh
    full, _ = parent_cap_sources(folder, geo, native, pr)
    regular, coords, _ = regular_cap_modes(folder, geo, pr)
    modes, _, ctrl = trial_modes()
    angular = "toroidal_order" in sm
    base = sm
    if angular:
        parent, base = read_arrays(
            folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
        )
        assert base["sha256"] == sm["baseline_sha256"]
        np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
        for key in ("apex_edges", "coarse_edges"):
            np.testing.assert_array_equal(base[key], sm[key])
    nested = "coarse_edges" in base
    edges = np.array(base["coarse_edges"] if nested else base["apex_edges"])
    count = base["longitude_count"]
    h = SHBasis(8, 8, legendre_method="scipy")
    ell = np.asarray(h.n)
    identity = np.eye(len(ell))
    idx = s["old_indices"]
    if angular:
        band, _ = read_arrays(solution, pr, keys=["current_orders", "profile", "signed_order"])
        states = [f"currents through order {order}" for order in band["current_orders"]]
        rate = np.column_stack(s["rate"])
    else:
        states = ["parent", "enriched currents"]
        rate = np.column_stack((s["rate"][-1, 0], s["rate"][-1, -1]))
    raw = np.zeros((int(max(idx)) + 1, rate.shape[-1]))
    raw[idx] = rate[: len(idx)]
    stop = base["parent_currents"] if nested else len(rate)
    patch_rate = rate[len(idx) : stop]
    if nested:
        from apex_height_observation import nested_flux_rows
        from apex_height_work import angular_band_factors, height_profiles, height_shell_load
        from experiments.igrf.closed_tube_currents import apex_prolongation
        from periodic_current_work import periodic_labels

        fine, added, nearby, density = height_profiles(edges)
        np.testing.assert_array_equal(fine, base["apex_edges"])
        knot = apex_prolongation(edges, fine)
        order = base["order"]
        height_stop = stop + len(added) * (2 * order + 1)
        extra = rate[stop:height_stop]
        highest = sm["toroidal_order"] if angular else order
        labels = periodic_labels(highest, fine)
        m = (labels[:, 1] + 1) // 2
        low = m <= order
        np.testing.assert_array_equal(labels[low], periodic_labels(order, fine))
        if angular:
            assert height_stop == sm["old_count"]
            np.testing.assert_array_equal(labels[~low, 0], band["profile"])
            np.testing.assert_array_equal(
                np.where(labels[:, 1] % 2, m, -m)[~low], band["signed_order"]
            )
        else:
            assert height_stop == len(rate)
    nmerid = (len(edges) - 2) * count
    cell = base.get("column_cell")

    def cap_at(q):
        cap, cfg = full_trial(folder, q)
        return CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )

    cap = cap_at(64)
    source_rules = [(128, 64, 288, 16), (192, 96, 384, 22)]
    field_order = sm["toroidal_order"] if angular else 64
    field_rules = [(48, field_order, 288, 10), (64, field_order + 16, 384, 12)]
    radii = [1.08, 1.30, 1.49]
    transported, magnetic = [], []
    for r in radii:
        area = r * r * 4 * np.pi / (2 * ell + 1)
        direct = []
        for q, local, nv, turn in source_rules:
            periodic = None
            if nested:
                integrated = periodic_flux_work(
                    geo, h, r, identity, None, highest, turn, nv, 2, apex_edges=fine
                )
                periodic, new_flux = nested_flux_rows(
                    integrated[:, low], knot, added, nearby, order
                )
            row = physical_flux(
                geo,
                h,
                r,
                identity,
                None,
                ((native, q), (regular.coordinates(coords), local)),
                training,
                grouped_flux(cap_at(local)),
                modes[len(ctrl) :],
                local,
                nv,
                turn,
                order=64,
                apex_edges=edges,
                periodic=periodic,
            )
            physical = patch_flux(geo, h, r, identity, None, edges, count, turn, local // 4)
            assert row.shape[-1] == len(raw)
            total = row @ raw + physical @ patch_rate[:nmerid]
            if cell is not None:
                bridge = patch_flux(
                    geo, h, r, identity, None, edges, count, turn, local // 4, column_cell=cell
                )
                total += bridge @ patch_rate[nmerid:]
            if nested:
                total += new_flux @ extra
                if angular:
                    total += integrated[:, ~low] @ rate[height_stop:]
            direct.append(total)
        transported.append(direct)
        field = []
        for rule in field_rules:
            src = shell_current_source(geo, full, r, rule)
            form = src.form
            form.factor()
            width = 2 * np.pi / count
            moments = cell_fourier_moments(width * np.arange(count), width, rule[1], 0)[..., 0]
            load = sum(
                local @ patch_rate[active]
                for active, local in local_shell_loads(form, r, edges, moments, rule[-1], cell)
            )
            load += combined_parent_load(src, r, rule[-1], training, cap, edges, 64, raw)
            if nested:
                load += height_shell_load(form, r, fine, density, order, rule[-1], extra)
                if angular:
                    radial, phase = angular_band_factors(
                        form, r, fine, order + 1, highest, rule[-1]
                    )
                    x = rate[height_stop:].reshape(radial.shape[1], len(phase), -1)
                    load[:, phase] += np.pi * np.einsum("qi,imf->qmf", radial, x, optimize=True)
            psi = form.solve(load).reshape(-1, rate.shape[-1])
            # Observe the magnetic scalar itself, not its assembled
            # Poisson residual or its fitted radial current.
            coefficients = []
            for j in range(0, len(ell), 8):
                sl = slice(j, min(j + 8, len(ell)))
                Y = source_synthesis(form.normal.reshape(-1, 3), h, identity[:, sl], method="ducc")
                test = form.flux_work(Y.reshape(*form.weights.shape, -1) * form.weights[..., None])
                coefficients.append(
                    (ell[sl] * (ell[sl] + 1) / (r * r * area[sl]))[:, None]
                    * (test.reshape(len(psi), -1).T @ psi)
                )
            field.append(np.vstack(coefficients))
        magnetic.append(field)
        print("Independent total-current Ampere test on sphere", r, flush=True)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == gh
    L = cholesky(g["physical_drive_gram"], lower=True)

    def on_states(a):
        return np.stack(np.split(np.asarray(a), len(states), axis=-1), axis=2)

    transported, magnetic = on_states(transported), on_states(magnetic)

    def operator(a):
        return np.linalg.svd(
            unit_drive_operator(a, L) * np.sqrt(4 * np.pi / (2 * ell + 1))[:, None],
            compute_uv=False,
        )[..., 0]

    scale = operator(transported[:, -1])
    error = operator(magnetic - transported[:, -1:]) / scale[:, None]
    source_step = operator(transported[:, -1] - transported[:, 0]) / scale
    write_packet(
        output,
        dict(
            degrees=ell,
            orders=h.m,
            transported_jr=transported,
            curl_magnetic_jr=magnetic,
            relative_defect=error,
            relative_source_step=source_step,
        ),
        dict(
            scope=magnetic_current.__doc__,
            geometry_sha256=gh,
            radii=radii,
            states=states,
            solution_sha256=sm["sha256"],
            source_rules=source_rules,
            field_rules=field_rules,
            relative_defect=error.tolist(),
            relative_source_step=source_step.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def patch_flux(geo, h, r, T, P, edges, count, q, qv, *, column_cell=None):
    """Pair the two-leg FAC with a geographic test field."""
    beta, bw = closed_meridian_rule(r, q, turn_panels=2, apex_edges=edges)
    u = r + (OUTER - r) * np.sin(beta) ** 2
    if column_cell is not None:
        support = (edges[column_cell] < u) & (u < edges[column_cell + 1])
        if not np.any(support):
            return np.zeros(((T if P is None else P).shape[-1], count - 1))
        beta, bw, u = beta[support], bw[support], u[support]
    z, w = roots_legendre(qv)
    dv = 2 * np.pi / count
    v = dv * (np.arange(count)[:, None] + (z + 1) / 2)
    field = closed_test_density(
        geo, h, r, np.repeat(beta, v.size), np.tile(v.ravel(), len(beta)), T, P
    )
    # Both factors are physical charge densities per du dv. The
    # synthesis already includes du/dbeta or the traced line tangent.
    lobes = apex_patch_profiles(u, edges)[0]
    radial = (lobes[:, :-1] - lobes[:, 1:]) * bw[:, None]
    angular = apex_patch_longitudes(v, count) * (dv * w / 2)[None, :, None]
    if column_cell is not None:
        charges = angular[..., :-1] - angular[..., 1:]
        return np.einsum(
            "b,vj,bvk->kj",
            lobes[:, column_cell] * bw,
            charges.reshape(-1, count - 1),
            field.reshape(len(beta), v.size, -1),
            optimize=True,
        )
    return np.einsum(
        "bi,vj,bvk->kij",
        radial,
        angular.reshape(-1, count),
        field.reshape(len(beta), v.size, -1),
        optimize=True,
    ).reshape(field.shape[-1], -1)


def geographic_ribbon_fields(
    geo, training, group, paths, packet, *, endpoints=None, source_panels=None
):
    """Yield independent geographic test fields, split by SH degree."""
    if group in ("poloidal", "toroidal"):
        if endpoints is None:
            data, meta = packet("crossed-apex-circuit-native-toroidal", ["paths"])
            endpoints = np.array(meta["endpoints"])[[list(data["paths"]).index(i) for i in paths]]
        bands = ((1, 144), (145, 176), (177, 208))
        h = SHBasis(208, 208, legendre_method="scipy")
        rr, rows = footprint_weights(
            geo, training, h, endpoints, group, 96, 48, source_panels=source_panels
        )

        def component(rows):
            for r, X in rows:
                W = X[:, ::2] - X[:, 1::2]
                yield (r, None, W) if group == "poloidal" else (r, W, None)

        weights = component(rows)
        observed = paths
    else:
        labels, degrees, h, rr, weights = ribbon_weights(geo, training, group, packet)
        bands = tuple(zip([1, *[k + 1 for k in degrees[:-1]]], degrees, strict=True))
        observed = labels
    ell = np.asarray(h.n)

    def split(X):
        if X is None:
            return None
        return np.column_stack([X * ((lo <= ell) & (ell <= hi))[:, None] for lo, hi in bands])

    return observed, bands, h, rr, ((r, split(T), split(P)) for r, T, P in weights)


def observe(folder, output, group, paths, source_rule, count, column_cell=None):
    """Measure circuit flux without using the solved work matrix."""
    pr = {}
    geo, _, training, gh = physical_current_sources(folder, pr)

    def packet(stem, keys=()):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    observed, bands, h, rr, weights = geographic_ribbon_fields(geo, training, group, paths, packet)
    edges = periodic_apex_edges(True)
    size = (len(edges) - 2) * count if column_cell is None else count - 1
    rows = np.zeros((len(bands) * len(observed), size))
    for k, (r, T, P) in enumerate(weights):
        rows += patch_flux(geo, h, r, T, P, edges, count, *source_rule, column_cell=column_cell)
        if k % 24 == 0:
            print(f"Independent patch flux: {group} shell {k + 1}/{len(rr)}", flush=True)
    write_packet(
        output,
        dict(flux=rows.reshape(len(bands), len(observed), -1)),
        dict(
            scope=observe.__doc__,
            column_cell=column_cell,
            geometry_sha256=gh,
            group=group,
            paths=observed,
            bands=bands,
            source_rule=source_rule,
            longitude_count=count,
            apex_edges=edges.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal_bands(
    folder, output, solution, reference, paths, cutoffs, shells=None, *, refine=False
):
    """Measure extra geographic degrees on existing radii and currents.

    On each sphere -Delta A_r = r² j_r. Pair the inverse in disjoint
    degrees with the two signed finite footprints on their traced legs.
    The first cutoff is excluded: an overlapping band tests the existing
    observer without reintegrating all its low degrees. No joined-shell
    solution or fitted circuit voltage enters this measurement.
    """
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles
    from cap_ring_work import cap_trial, ring_work
    from closed_current_completion import trial_modes
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from periodic_current_observation import periodic_flux_work, physical_flux
    from periodic_current_work import periodic_labels
    from regular_cap_enrichment import regular_cap_modes
    from ribbon_field_projection import footprint_moments

    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["rate", "old_indices", "profile", "signed_order", "current_orders"]
    )
    ref, rm = read_arrays(reference, pr, keys=["radii", "weights", "shells", "paths"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    # A pure field enrichment retains the reference's source layout and
    # physical circuits. It is legitimate to reuse their radii, never
    # their contracted voltages.
    if sm["sha256"] != rm["solution_sha256"]:
        assert sm["compact_field_enrichment"]["reference_sha256"] == rm["solution_sha256"]
    assert pm["sha256"] == sm["baseline_sha256"]
    assert gh == sm["geometry_sha256"] == rm["geometry_sha256"]
    ends = np.asarray(rm["endpoints"])[[ref["paths"].tolist().index(i) for i in paths]]
    radii, weights = (ref[k][ref["shells"]] for k in ("radii", "weights"))
    if shells is None:
        shells = 0, len(radii)
    if (
        not 0 <= shells[0] < shells[1] <= len(radii)
        or len(cutoffs) < 2
        or min(np.diff(cutoffs)) <= 0
        or cutoffs[0] < 0
    ):
        raise ValueError("Use a nonempty radial range and increasing nonnegative cutoffs.")
    coarse, low = np.asarray(pm["coarse_edges"]), pm["order"]
    fine, added, nearby, _ = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    knot = apex_prolongation(coarse, fine)
    last = int(max(s["current_orders"]))
    labels = periodic_labels(last, fine)
    m = (labels[:, 1] + 1) // 2
    low_orders = m <= low
    np.testing.assert_array_equal(labels[low_orders], periodic_labels(low, fine))
    np.testing.assert_array_equal(labels[~low_orders, 0], s["profile"])
    np.testing.assert_array_equal(
        np.where(labels[:, 1] % 2, m, -m)[~low_orders], s["signed_order"]
    )
    # Independently increase source quadrature, not source DOFs.
    periodic = (32, 768) if refine else (24, 512)
    nmap, nreg, nv, turn = (320, 160, 1024, 36) if refine else (256, 128, 768, 28)
    patch = (36, 36) if refine else (28, 28)
    ring = (160, 1281) if refine else (128, 1025)
    test_order = 72 if refine else 56
    cap = cap_trial(folder, geo, 16)
    local = partial(ring_work, cap, order=ring[0], longitudes=ring[1])
    reg, coord, _ = regular_cap_modes(folder, geo, pr)
    sources = ((native, nmap), (reg.coordinates(coord), nreg))
    modes, _, held = trial_modes()
    h = SHBasis(cutoffs[-1], cutoffs[-1], legendre_method="scipy")
    ell = np.asarray(h.n)
    bands = [(ell > lo) & (ell <= hi) for lo, hi in zip(cutoffs[:-1], cutoffs[1:], strict=True)]
    voltage = []
    work = np.zeros((len(bands), len(paths), s["rate"].shape[1]))
    for i in range(*shells):
        r = radii[i]
        g = np.column_stack([footprint_moments(geo, r, pair, h, test_order)[0] for pair in ends])
        weight = (weights[i] * r**2 / (ell * (ell + 1)))[:, None] * g
        T = np.column_stack([weight * keep[:, None] for keep in bands])
        closed = periodic_flux_work(geo, h, r, T, None, last, *periodic, 2, apex_edges=fine)
        parent, height = nested_flux_rows(closed[:, low_orders], knot, added, nearby, low)
        inherited = physical_flux(
            geo,
            h,
            r,
            T,
            None,
            sources,
            tubes,
            local,
            modes[len(held) :],
            nreg,
            nv,
            turn,
            order=low,
            apex_edges=coarse,
            periodic=parent,
        )
        args = geo, h, r, T, None, coarse, pm["longitude_count"], *patch
        rows = np.column_stack(
            (
                inherited[:, s["old_indices"]],
                patch_flux(*args),
                patch_flux(*args, column_cell=pm["column_cell"]),
                height,
                closed[:, ~low_orders],
            )
        )
        work += rows.reshape(work.shape)
        volts = sm["voltage_unit"] * (rows @ s["rate"])
        voltage.append(volts.reshape(len(s["current_orders"]), len(bands), len(paths), -1))
        if (i - shells[0]) % 8 == 0:
            print("Physical toroidal spectrum: shell", i + 1, "of", len(radii), flush=True)
    write_packet(
        output,
        dict(
            paths=paths,
            current_orders=s["current_orders"],
            cutoffs=cutoffs,
            radii=radii,
            weights=weights,
            shells=np.arange(*shells),
            voltage_per_band_V=voltage,
            work_per_current=work,
            old_indices=s["old_indices"],
            profile=s["profile"],
            signed_order=s["signed_order"],
        ),
        dict(
            scope=toroidal_bands.__doc__,
            geometry_sha256=gh,
            baseline_sha256=pm["sha256"],
            solution_sha256=sm["sha256"],
            radial_order=rm["radial_order"],
            endpoints=ends.tolist(),
            source_rules=dict(
                periodic=periodic,
                mapped=[nmap, nreg, nv, turn],
                patch=patch,
                cap_ring=ring,
                footprint=test_order,
            ),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument(
        "group",
        choices=[
            "poloidal",
            "toroidal",
            "original",
            "new",
            "fresh",
            "compare",
            "complete",
            "ampere",
            "toroidal-bands",
        ],
    )
    ap.add_argument("--solution", type=Path)
    ap.add_argument("--paths", type=int, nargs="+")
    ap.add_argument("--source-rule", type=int, nargs=2, default=[20, 18])
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--column-cell", type=int)
    ap.add_argument(
        "--reference", type=Path, help="Common radii and physical circuit definitions."
    )
    ap.add_argument(
        "--cutoffs", type=int, nargs="+", help="Ends of disjoint bands; first is excluded."
    )
    ap.add_argument("--shells", type=int, nargs=2, metavar=("FIRST", "STOP"))
    ap.add_argument("--refine-source", action="store_true")
    a = ap.parse_args()
    if a.group == "toroidal-bands":
        if not (a.solution and a.reference and a.paths and a.cutoffs):
            ap.error("Specify a solution, reference radial grid, paths and angular cutoffs.")
        toroidal_bands(
            a.folder,
            a.output,
            a.solution,
            a.reference,
            a.paths,
            a.cutoffs,
            a.shells,
            refine=a.refine_source,
        )
    elif a.group == "ampere":
        magnetic_current(a.folder, a.output, a.solution)
    elif a.group == "complete":
        compare_complete(a.folder, a.output, a.solution)
    elif a.group == "compare":
        compare(a.folder, a.output, a.solution)
    else:
        observe(a.folder, a.output, a.group, a.paths, a.source_rule, a.count, a.column_cell)
