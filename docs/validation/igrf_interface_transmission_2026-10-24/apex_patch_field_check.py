"""Distinguish a missing closed test from magnetic-field reconstruction.

Circuit 0 is already a solved current; its upper gradient work is
exactly zero. Use it alongside two withheld circuits. Integrate the
geographic poloidal field at the *same* harmonic cutoff as the native
radial solve before adding higher degrees. All observations use one
full, unaltered rate and its unextended reference.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_patch_observation import patch_flux
from closed_current_completion import trial_modes
from closed_exchange_observation import inherited_closed_flux
from closed_footprint_voltage import footprint_weights
from closed_switch_work import unit_drive_operator
from extend_longitude_potentials import write_packet
from grazing_current_observation import grouped_flux
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from periodic_current_observation import physical_flux
from regular_cap_enrichment import regular_cap_modes
from scipy.linalg import cholesky
from scripts.tools.observe_coupled_fields import read_arrays


def measure(folder, output):
    """Reconstruct separate field components on three physical loops."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)

    def packet(stem, keys=()):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    s, sm = packet("adjacent-apex-pair-switch", ["old_indices", "rate", "paths", "native_V"])
    ids = np.array([0, 2, 3])
    take = [list(s["paths"]).index(i) for i in ids]
    ix = s["old_indices"]
    rates = np.stack((s["rate"][-1, 0], s["rate"][-1, -1]))
    nbase = len(ix)
    nraw = max(ix) + 1
    edges, n = np.array(sm["apex_edges"]), sm["longitude_count"]
    unit = sm["voltage_unit"]

    def evaluate(old, new):
        return unit * (old[:, ix] @ rates[:, :nbase] + new @ rates[:, nbase:])

    d, meta = packet("crossed-apex-circuit-native-toroidal", ["paths"])
    np.testing.assert_array_equal(d["paths"], s["paths"])
    pairs = np.asarray(meta["endpoints"])[take]
    native_fields, physical, low144 = [], [], []
    modes, labels, ctrl = trial_modes()
    for part in ("poloidal", "toroidal"):
        old, _ = packet("crossed-apex-circuit-native-" + part, ["mutual", "paths"])
        stem = (
            "adjacent-apex-pair-refined-poloidal-work"
            if part == "poloidal"
            else "adjacent-apex-pair-toroidal-work"
        )
        new, _ = packet(stem, ["test_cross", "paths"])
        np.testing.assert_array_equal(new["paths"], s["paths"])
        np.testing.assert_array_equal(old["paths"], s["paths"])
        rows = new["test_cross"][-1] if part == "poloidal" else new["test_cross"]
        native_fields.append(evaluate(old["mutual"][take], rows[take]))
        extra, m = packet("crossed-apex-observer-" + part, ["flux"])
        base = inherited_closed_flux(
            packet, part, m["degree"], m["paths"], labels[len(ctrl) :], gh
        )
        original, _ = packet("closed-exchange-old-observer-" + part, ["flux", "labels"])
        base[..., original["labels"]] = original["flux"][-1]
        parent = np.column_stack((base[-1, ids], extra["flux"][-1, -1, ids]))
        old_bands = np.zeros((3, len(ids), nraw))
        old_bands[0] = parent
        new_bands = np.zeros((3, len(ids), len(rates[0]) - len(ix)))
        for group in ("0_1_2", "3_4_5"):
            a, _ = packet(f"crossed-apex-geographic-{part}-{group}", ["paths", "flux"])
            for j, i in enumerate(a["paths"]):
                if i in ids:
                    old_bands[1:, list(ids).index(i)] = a["flux"][:, j]
        for group in ("0_1_4_5", "2_3"):
            a, m = packet(f"adjacent-apex-geographic-{part}-{group}", ["flux"])
            for j, i in enumerate(m["paths"]):
                if i in ids:
                    new_bands[:, list(ids).index(i)] = a["flux"][:, j]
        low144.append(evaluate(old_bands[0], new_bands[0]))
        physical.append(evaluate(old_bands.sum(axis=0), new_bands.sum(axis=0)))
    native_fields, physical, low144 = map(np.stack, (native_fields, physical, low144))
    total, tm = packet("adjacent-apex-independent-switch", ["paths", "closed_V"])
    seen = [list(total["paths"]).index(i) for i in ids]
    np.testing.assert_allclose(
        physical.sum(axis=0), total["closed_V"][-1, [0, -1], -1][:, seen], atol=2e-7, rtol=2e-8
    )
    np.testing.assert_allclose(
        native_fields.sum(axis=0), s["native_V"][[0, -1]][:, take], atol=2e-7, rtol=2e-8
    )
    # The radial Green field uses different quadrature and no field
    # splines. At L=96 both representations span the same angles.
    h = SHBasis(144, 144, legendre_method="scipy")
    ell = np.asarray(h.n)
    rr, obs = footprint_weights(geo, training, h, pairs, "poloidal", 96, 48)
    regular, coords, _ = regular_cap_modes(folder, geo, pr)
    sources = ((native, 192), (regular.coordinates(coords), 96))
    cap, cfg = full_trial(folder, 96)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    local = grouped_flux(cap)
    weak = np.zeros((2 * len(ids), nraw))
    patches = np.zeros((2 * len(ids), rates.shape[1] - len(ix)))
    for j, (r, X) in enumerate(obs):
        X = X[:, ::2] - X[:, 1::2]
        P = np.column_stack((X * (ell <= 96)[:, None], X * (ell > 96)[:, None]))
        weak += physical_flux(
            geo,
            h,
            r,
            None,
            P,
            sources,
            training,
            local,
            modes[len(ctrl) :],
            96,
            512,
            20,
            order=64,
            apex_edges=edges,
        )
        patches += patch_flux(geo, h, r, None, P, edges, n, 22, 20)
        if j % 20 == 0:
            print(
                "Matched angular cutoff: geographic poloidal shell",
                j + 1,
                "of",
                len(rr),
                flush=True,
            )
    band_values = evaluate(weak, patches).reshape(2, 2, len(ids), -1)
    fine = physical[:, 1]
    geo = fine.sum(axis=0)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == gh
    L = cholesky(g["physical_drive_gram"], lower=True)

    def norm(a):
        return np.linalg.norm(unit_drive_operator(a, L), axis=-1)

    worst = unit_drive_operator(geo, L) / norm(geo)[:, None]
    # This signed decomposition telescopes on every drive, not just
    # on the physical worst one. The radial term includes quadrature.
    parts = np.stack(
        (
            native_fields[:, 1].sum(axis=0),
            band_values[1, 0] - native_fields[0, 1],
            fine[0] - band_values[1, 0],
            fine[1] - native_fields[1, 1],
        )
    )
    np.testing.assert_allclose(parts.sum(axis=0), geo, atol=1e-12)
    signed = np.einsum("cpd,pd->cp", unit_drive_operator(parts, L), worst)
    write_packet(
        output,
        dict(
            paths=ids,
            geographic_P_T_V=physical,
            native_P_T_V=native_fields,
            independent_P_bands_V=band_values,
            geographic_through144_V=low144,
            budget_V=parts,
            signed_on_worst_V=signed,
            budget_max_V=norm(parts),
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            paths=ids.tolist(),
            states=["parent", "added 352 FACs"],
            geographic_degree=208,
            native_poloidal_degree=96,
            direct_poloidal_bands=[[1, 96], [97, 144]],
            budget=[
                "native total",
                "geographic P96 minus native P96",
                "geographic P208 minus geographic P96",
                "geographic T208 minus joined T",
            ],
            signed_on_worst_V=signed.tolist(),
            independent_P144_replay_max_V=norm(band_values.sum(axis=1) - low144[0]).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def component_check(folder, output, solution, observation):
    """Separate geographic and native poloidal/toroidal ribbon work."""
    from apex_height_solve import read_difference_work

    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["rate", "difference_rate", "old_indices", "paths", "native_V"]
    )
    geo, gm = read_arrays(observation, pr, keys=["paths", "closed_V", "closed_V_per_current"])
    gh, unit = sm["geometry_sha256"], sm["voltage_unit"]
    assert gh == gm["geometry_sha256"] and sm["sha256"] in gm["provenance"].values()

    def packet(stem, keys=()):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    ids = geo["paths"].tolist()
    idx = s["old_indices"]
    cfg = sm["difference_work"]
    c, dp, dt = read_difference_work(
        Path(cfg["coordinates"]), Path(cfg["poloidal"]), list(map(Path, cfg["toroidal"])), pr
    )
    R, changed = c["change"], c["replaced"]
    rate = s["rate"][-1, -1].copy()
    z = s["difference_rate"][-1, -1]
    rate[: len(R)] -= R @ z
    rate[changed] = z
    _, lab, ctrl = trial_modes()
    original = s["paths"].tolist()
    take = [original.index(i) for i in ids]
    base, meta = packet("crossed-apex-poloidal-work", ["labels"])
    n = meta["old_count"]
    fields, native, direct = [], [], []
    for part in ("poloidal", "toroidal"):

        def band(a, part=part):
            return a[-1] if part == "poloidal" else a

        wa, _ = packet("crossed-apex-circuit-native-" + part, ["mutual", "paths"])
        wb, _ = packet("complete-apex-" + part + "-work", ["test_cross"])
        wc, _ = packet("bisected-apex-" + part + "-work", ["test_cross"])
        np.testing.assert_array_equal(wa["paths"], original)
        W = unit * np.column_stack(
            (wa["mutual"][:, idx], band(wb["test_cross"]), band(wc["test_cross"]))
        )
        W[:, changed] = unit * (dp["test_cross"][-1] if part == "poloidal" else dt["test_cross"])
        native.append(W[take] @ rate)
        # Read each component independently. In particular, the P and
        # T works individually need not vanish on a closed ribbon.
        raw = np.zeros((14, n + len(base["labels"])))
        extra, m = packet("crossed-apex-observer-" + part, ["flux"])
        parent = inherited_closed_flux(packet, part, m["degree"], m["paths"], lab[len(ctrl) :], gh)
        old, _ = packet("closed-exchange-old-observer-" + part, ["flux", "labels"])
        parent[..., old["labels"]] = old["flux"][-1]
        raw[:7] = np.column_stack((parent[-1], extra["flux"][-1, -1]))
        wide, _ = packet("closed-footprint-voltage-" + part, ["flux"])
        added, _ = packet("crossed-apex-observer-footprint-" + part, ["flux"])
        raw[7:10] = np.column_stack((wide["flux"][-1, :, :n], added["flux"][-1, -1]))
        for group in ("0_1_2", "3_4_5", "7_8_9", "10_11", "12_13"):
            a, _ = packet(f"crossed-apex-geographic-{part}-{group}", ["flux", "paths"])
            raw[a["paths"]] += a["flux"].sum(0)
        blocks = [raw[ids][:, idx]]
        for prefix, groups in (
            ("adjacent-apex", ("2_3", "12_13", "0_1_4_5", "7_8_9", "10_11")),
            ("complete-apex", ("2_3", "12_13", "0_1_4_5", "7_8_9", "10_11")),
            ("bisected-apex", ("2_3", "12_13", "0_1_4_5", "7_8_9_10_11")),
        ):
            group_rows = {}
            for group in groups:
                a, m = packet(f"{prefix}-geographic-{part}-{group}", ["flux"])
                group_rows.update(zip(m["paths"], a["flux"].sum(0), strict=True))
            blocks.append(np.stack([group_rows[i] for i in ids]))
        rows = unit * np.column_stack(blocks)
        fields.append(rows)
        rows = rows.copy()
        rows[:, changed] = rows[:, : len(R)] @ R
        direct.append(rows @ rate)
    np.testing.assert_allclose(sum(fields), geo["closed_V_per_current"][-1], rtol=1e-12, atol=1e-9)
    g, _ = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(g["physical_drive_gram"], lower=True)
    target = geo["closed_V"][-1, -1, -1]
    np.testing.assert_allclose(sum(native), s["native_V"][-1, -1, take], rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(sum(direct), target, rtol=2e-7, atol=2e-7)
    unit_rows = unit_drive_operator(target, L)
    worst = unit_rows / np.linalg.norm(unit_rows, axis=-1)[:, None]
    budget = np.stack((sum(native), direct[0] - native[0], direct[1] - native[1]))
    signed = np.einsum("cpd,pd->cp", unit_drive_operator(budget, L), worst)
    write_packet(
        output,
        dict(
            paths=ids,
            native_P_T_V=native,
            geographic_P_T_V=direct,
            budget_V=budget,
            signed_on_worst_V=signed,
            operator_norm_V=np.linalg.norm(unit_drive_operator(budget, L), axis=-1),
        ),
        dict(
            scope=component_check.__doc__,
            geometry_sha256=gh,
            order=[
                "native total",
                "geographic P208 minus native P96",
                "geographic T208 minus joined T",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def same_degree(
    folder,
    output,
    solution,
    observation,
    budget,
    ids,
    source_radii,
    radial_panels,
    support_order,
    selected_intervals=(),
):
    """Measure poloidal ribbon flux at the actual solve degree.

    A spline-in-radius field and a direct radial Green integral must
    first be compared at the same geographic angular cutoff. The
    remaining difference to the degree-208 measurement is a separate
    effect. Neither measurement is a test-current equation.
    """
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles
    from closed_footprint_voltage import poloidal_perimeters
    from common_poloidal_field import radial_trial
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from grazing_closed_flux import panel_poloidal_weights, poloidal_weights
    from periodic_current_observation import periodic_flux_work
    from periodic_radial_reconstruction import (
        panel_radial_source_load,
        perimeter_test_load,
        radial_source_load,
        radial_test_field,
    )

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "bands", "old_indices", "paths"])
    obs, om = read_arrays(observation, pr, keys=["paths", "closed_V"])
    audit, am = read_arrays(budget, pr, keys=["paths", "native_P_T_V", "geographic_P_T_V"])
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == om["geometry_sha256"] == am["geometry_sha256"]
    assert all(sm["sha256"] in m["provenance"].values() for m in (om, am))
    take = [list(obs["paths"]).index(i) for i in ids]
    np.testing.assert_array_equal(obs["paths"], audit["paths"])
    p, m = read_arrays(
        folder / "crossed-apex-circuit-native-poloidal-20261125.npz", pr, keys=["paths"]
    )
    assert m["geometry_sha256"] == gh
    ends = np.asarray(m["endpoints"])[[list(p["paths"]).index(i) for i in ids]]
    coarse = np.asarray(sm["coarse_edges"])
    fine, extra, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    degree = int(s["bands"][-1])
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    # Every field sees the same perimeter. Changing the radial source
    # nodes never changes the quadrature of the observing circuit.
    levels, rings = poloidal_perimeters(geo, h, ends.reshape(-1, 4), 96, 48)
    source_edges = []
    if support_order is None:
        rr, green = poloidal_weights(ell, levels, rings, source_radii)
    else:
        ends = [u for tube in training[:5] for u in (tube.apex - tube.du, tube.apex + tube.du)]
        source_edges = np.unique(np.r_[fine, ends]).tolist()
        rr, green = panel_poloidal_weights(ell, levels, rings, source_edges, support_order)
    weights = [green[:, :, ::2] - green[:, :, 1::2]]
    del green
    for panels in radial_panels:
        basis, r, dr = radial_trial(panels, [], 8)
        V, D = basis(r), basis(r, nu=1)
        K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
        nodes, M = (
            radial_source_load(basis, source_radii)
            if support_order is None
            else panel_radial_source_load(basis, source_edges, support_order)
        )
        np.testing.assert_allclose(nodes, rr, rtol=0, atol=3e-16)
        field = radial_test_field(ell, K0, K1, perimeter_test_load(basis, ell, levels, rings))
        angular_norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        weights.append(np.einsum("aj,alk,l->jlk", M, field, angular_norm, optimize=True))
    fields = np.concatenate(weights, axis=-1)
    del weights
    regular, coords, _ = regular_cap_modes(folder, geo, pr)
    sources = ((native, 192), (regular.coordinates(coords), 96))
    cap, cfg = full_trial(folder, 96)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    local = grouped_flux(cap)
    modes, _, control = trial_modes()
    order = sm["order"]
    measurement = np.zeros((fields.shape[-1], s["rate"].shape[-2]))
    rate = sm["voltage_unit"] * s["rate"][-1, -1]
    intervals = (
        np.zeros((len(source_edges) - 1, fields.shape[-1], rate.shape[1]))
        if support_order is not None
        else None
    )
    if selected_intervals:
        if not support_order or radial_panels:
            raise ValueError(
                "Selected intervals measure the radial Green field of a local source."
            )
        selected = np.asarray(selected_intervals)
        if len(set(selected)) != len(selected) or np.any(
            (selected < 0) | (selected >= len(intervals))
        ):
            raise ValueError("Use distinct physical source interval indices.")
        # These are integration families, not separately observable
        # currents. Keep their signs on the same set of physical rates.
        group_names = [
            "native modes and sheets",
            "five finite footprints",
            "other inherited nonperiodic",
            "inherited periodic FACs",
            "compact patch currents",
            "bisected height currents",
        ]
        families = np.zeros((len(selected), len(group_names), len(ids), rate.shape[-1]))
    for j, (r, P) in enumerate(zip(rr, fields, strict=True)):
        if selected_intervals and j // support_order not in selected:
            continue
        closed = periodic_flux_work(geo, h, r, None, P, order, 16, 384, 2, apex_edges=fine)
        periodic, new = nested_flux_rows(closed, knot, extra, nearby, order)
        parent = physical_flux(
            geo,
            h,
            r,
            None,
            P,
            sources,
            training,
            local,
            modes[len(control) :],
            96,
            512,
            20,
            order=order,
            apex_edges=coarse,
            periodic=periodic,
        )
        args = (geo, h, r, None, P, coarse, sm["longitude_count"], 20, 18)
        shell = np.column_stack(
            (
                parent[:, s["old_indices"]],
                patch_flux(*args),
                patch_flux(*args, column_cell=sm["column_cell"]),
                new,
            )
        )
        if selected_intervals:
            old = s["old_indices"]
            periodic_start = parent.shape[1] - periodic.shape[1]
            patch_end = shell.shape[1] - new.shape[1]
            groups = (
                np.flatnonzero(old < 83),
                np.flatnonzero((old >= 83) & (old < 88)),
                np.flatnonzero((old >= 88) & (old < periodic_start)),
                np.flatnonzero(old >= periodic_start),
                np.arange(len(old), patch_end),
                np.arange(patch_end, len(rate)),
            )
            k = selected_intervals.index(j // support_order)
            for target, cols in zip(families[k], groups, strict=True):
                target += shell[:, cols] @ rate[cols]
        measurement += shell
        if intervals is not None:
            # Each local Green/spline weight belongs to one physical
            # source interval. Keep its signed work on all 81 drives.
            intervals[j // support_order] += shell @ rate
        if j % 30 == 0:
            print(
                "Matched geographic poloidal degree",
                degree,
                ": shell",
                j + 1,
                "of",
                len(rr),
                flush=True,
            )
    if selected_intervals:
        # Partial sums are not Faraday defects. Require the families to
        # reproduce a separate contraction of the complete current.
        whole = intervals[selected]
        np.testing.assert_allclose(families.sum(axis=1), whole, atol=3e-8, rtol=3e-11)
        write_packet(
            output,
            dict(
                paths=ids,
                selected_intervals=selected,
                radial_edges=source_edges,
                poloidal_V_per_interval_and_family=families,
                poloidal_V_per_interval=whole,
            ),
            dict(
                scope="Selected source interval integrals, not full circuit voltages.",
                geometry_sha256=gh,
                solution_sha256=sm["sha256"],
                source_families=group_names,
                source_order=support_order,
                solve_degree=degree,
                perimeter_rule=[96, 48],
                provenance=pr,
            ),
            source=__file__,
        )
        return
    measured = (sm["voltage_unit"] * (measurement @ s["rate"][-1, -1])).reshape(
        1 + len(radial_panels), len(ids), -1
    )
    matched = measured[0]
    native_pt = audit["native_P_T_V"][:, take]
    geo_pt = audit["geographic_P_T_V"][:, take]
    target = obs["closed_V"][-1, -1, -1, take]
    parts = np.stack(
        (native_pt.sum(0), matched - native_pt[0], geo_pt[0] - matched, geo_pt[1] - native_pt[1])
    )
    np.testing.assert_allclose(parts.sum(0), target, atol=2e-7, rtol=2e-7)
    g, _ = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(g["physical_drive_gram"], lower=True)
    y = unit_drive_operator(target, L)
    worst = y / np.linalg.norm(y, axis=-1)[:, None]
    signed = np.einsum("cpd,pd->cp", unit_drive_operator(parts, L), worst)
    radial_differences = unit_drive_operator(measured - native_pt[0], L)
    interval_work = {}
    if intervals is not None:
        intervals = intervals.reshape(len(intervals), *measured.shape)
        replay = np.linalg.norm(unit_drive_operator(intervals.sum(axis=0) - measured, L), axis=-1)
        np.testing.assert_allclose(replay, 0, atol=1e-6)
        interval_work["poloidal_V_per_source_interval"] = intervals
        interval_work["interval_replay_max_V"] = replay
    write_packet(
        output,
        dict(
            paths=ids,
            geographic_P_at_solve_degree_V=matched,
            radial_poloidal_V=measured,
            radial_minus_native_on_worst_V=np.einsum("cpd,pd->cp", radial_differences, worst),
            radial_minus_native_norm_V=np.linalg.norm(radial_differences, axis=-1),
            split_V=parts,
            signed_on_worst_V=signed,
            operator_norm_V=np.linalg.norm(unit_drive_operator(parts, L), axis=-1),
            **interval_work,
        ),
        dict(
            scope=same_degree.__doc__,
            geometry_sha256=gh,
            solve_degree=degree,
            source_radii=len(rr),
            support_order=support_order,
            source_edges=source_edges,
            perimeter_rule=[96, 48],
            radial_methods=["Dirichlet Green"]
            + [f"{p} radial spline panels" for p in radial_panels],
            order=[
                "native total",
                "geographic P96 minus native P96",
                "geographic P208 minus geographic P96",
                "geographic T208 minus joined T",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--solution", type=Path)
    ap.add_argument("--observation", type=Path)
    ap.add_argument("--budget", type=Path)
    ap.add_argument("--paths", type=int, nargs="+", default=[0, 3, 7])
    radial = ap.add_mutually_exclusive_group()
    radial.add_argument("--source-radii", type=int, default=96)
    radial.add_argument(
        "--support-order", type=int, help="Integrate on each physical FAC support interval."
    )
    ap.add_argument("--radial-panels", type=int, nargs="+", default=[])
    ap.add_argument(
        "--intervals",
        type=int,
        nargs="+",
        default=[],
        help="Measure only these Green-source intervals and report signed current families.",
    )
    a = ap.parse_args()
    if a.budget:
        same_degree(
            a.folder,
            a.output,
            a.solution,
            a.observation,
            a.budget,
            a.paths,
            a.source_radii,
            a.radial_panels,
            a.support_order,
            a.intervals,
        )
    elif a.solution:
        component_check(a.folder, a.output, a.solution, a.observation)
    else:
        measure(a.folder, a.output)
