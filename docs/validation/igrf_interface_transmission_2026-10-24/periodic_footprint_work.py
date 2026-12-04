"""Locate the Faraday defect on held-out closed circuits.

On each held-out footprint compare the independent geographic flux with
the mutual magnetic work W of its physical current against the *solved*
field. A defect already present in W xdot is not due to the geographic
observer. The projected test current independently gives its acquired
upper electric work. Never put the test into the solve.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_footprint_voltage import observation_endpoints
from closed_footprint_work import poloidal_test_loads
from closed_switch_work import unit_drive_operator
from common_poloidal_field import radial_trial
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from periodic_current_solve import closed_trial
from periodic_current_work import periodic_apex_edges, toroidal_circuit_work
from periodic_radial_reconstruction import radial_test_field
from regular_cap_enrichment import parent_cap_sources
from scipy.linalg import cholesky, solve_triangular
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import read_arrays


def measure(folder, output, component, parts, split_test_edges=False, refine_ends=False):
    """Measure new virtual currents and replay four known controls."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    _, paths = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert paths["geometry_sha256"] == units["geometry_sha256"] == gh
    # The fifth additional path is the 500 km companion of the remote
    # control. Paths 6 and 7 are the same observation.
    ids = np.array([0, 7, 8, 9, 1, 2, 3, 4, 5])
    if refine_ends:
        ids = np.r_[ids, 10:14]
    bundles = [ClosedRibbonBundle(**p) for p in paths["paths"]]
    pairs = observation_endpoints(geo, bundles, units["units"]["reference_radius_m"] / 1e3)[ids]
    controls, extra = pairs[:4], pairs[4:]
    apex = periodic_apex_edges(refine_ends)
    edges = [v for b in training[:5] for v in (b.apex - b.du, b.apex + b.du)]
    edges.extend(apex[1:-1])
    _, first = read_arrays(parts[0], pr, keys=[])
    assert first["geometry_sha256"] == gh and first["component"] == component
    np.testing.assert_array_equal(apex, first.get("apex_edges", periodic_apex_edges(False)))
    key = "P-source160" if component == "poloidal" else "T-source96"
    work = f"crossed-apex-{component}-work" if refine_ends else f"periodic-current-{key}"
    old, om = read_arrays(folder / f"{work}-20261125.npz", pr, keys=["test_cross", "test_self"])
    assert om["geometry_sha256"] == gh and first["rule"] == om["rule"]
    if component == "poloidal":
        degree, panels, q, _, _ = first["rule"]
        h = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(h.n)
        norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        b, r, w = radial_trial(panels, edges, q)
        D, V = b(r, nu=1), b(r)
        # Preserve the original integration of the controls. The new
        # virtual tests get their own support-adapted integration.
        load = np.concatenate(
            [poloidal_test_loads(geo, h, b, test, panels, edges, q) for test in (controls, extra)],
            axis=-1,
        )
        field = (
            radial_test_field(ell, D.T @ (w[:, None] * D), V.T @ ((w / r**2)[:, None] * V), load)
            * norm[None, :, None]
        )
        K = field.reshape(-1, len(pairs)).T @ load.reshape(-1, len(pairs))
        W = np.zeros((len(pairs), old["test_cross"].shape[-1]))
        seen = []
        for f in parts:
            a, m = read_arrays(f, pr, keys=["active", "loads", "shells", "radii", "degrees"])
            assert m["geometry_sha256"] == gh and m["rule"] == first["rule"]
            np.testing.assert_array_equal(a["radii"], r)
            np.testing.assert_array_equal(a["degrees"], ell)
            seen.extend(a["shells"])
            W += field[a["active"]].reshape(-1, len(pairs)).T @ a["loads"].reshape(-1, W.shape[1])
        np.testing.assert_array_equal(sorted(seen), np.arange(len(r)))
        source = (
            "crossed-apex-global-source-r160-L96" if refine_ends else "periodic-global-source-r160"
        )
        a, m = read_arrays(folder / (source + "-20261125.npz"), pr)
        assert m["geometry_sha256"] == gh
        np.testing.assert_array_equal(a["degrees"], ell)
        np.testing.assert_array_equal(a["field_values"], V)
        ix = a["columns"]
        np.testing.assert_array_equal(ix, np.arange(83))
        W[:, ix] = field.reshape(-1, len(pairs)).T @ a["loads"].reshape(-1, len(ix))
        old = {k: v[-1] for k, v in old.items()}
    else:
        a, _ = read_arrays(parts[0], pr, keys=["radii", "weights"])
        r, w = a["radii"], a["weights"]
        assert len(parts) == 1 and first["radial_rule"] == om["radial_rule"]
        if split_test_edges:
            order, panel = first["radial_rule"]
            nodes, weight = gap_shell_quadrature(order, apex_edges=edges, min_panel_order=panel)
            np.testing.assert_array_equal(nodes, r)
            np.testing.assert_array_equal(weight, w)
            ends = pairs.reshape(-1, 4)
            cuts = np.r_[edges, ends[:, 0] - ends[:, 2], ends[:, 0] + ends[:, 2]]
            r, w = gap_shell_quadrature(order, apex_edges=cuts, min_panel_order=panel)
        full, _ = parent_cap_sources(folder, geo, native, pr)
        cap, cfg = full_trial(folder, 64)
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        W, K = toroidal_circuit_work(
            geo,
            full,
            training,
            cap,
            pairs,
            r,
            w,
            first["rule"],
            order=first["order"],
            radial_cells=apex,
        )
    if not split_test_edges:
        np.testing.assert_allclose(W[:4], old["test_cross"], rtol=2e-7, atol=2e-12)
        np.testing.assert_allclose(K[:4, :4], old["test_self"], rtol=2e-8, atol=2e-13)
    payload = dict(mutual=W, self_work=K, paths=ids)
    if refine_ends and component == "poloidal":
        # This field pairs with any physical source load on the same
        # radial splines. Reuse it for the independent radial check.
        payload["poloidal_test_field"] = field
    write_packet(
        output,
        payload,
        dict(
            scope=measure.__doc__,
            geometry_sha256=gh,
            component=component,
            endpoints=pairs.tolist(),
            split_test_edges=split_test_edges,
            apex_edges=apex.tolist(),
            shell_count=len(r),
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output, parts, refinement=None, refine_ends=False):
    """Separate trial projection and physical flux on the 81 drives."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    s, sm = packet(
        "crossed-apex-switch" if refine_ends else "periodic-switch-source160-toroidal96",
        ["rate", "old_indices", "labels", "missing_test_energy"],
    )
    p, pm = packet(
        "crossed-apex-poloidal-work" if refine_ends else "periodic-current-P-source160",
        ["work", "bands"],
    )
    t, tm = packet(
        "crossed-apex-toroidal-work" if refine_ends else "periodic-current-T-source96", ["work"]
    )
    e, em = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram", "seed_degree", "seed_order"],
    )
    obs, bm = packet(
        "crossed-apex-independent-circuits"
        if refine_ends
        else "periodic-independent-source160-toroidal96",
        ["closed_V", "poloidal_V", "toroidal_V"],
    )
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (pm, tm, em, gm, bm))
    poloidal, toroidal = parts
    wp, a = read_arrays(poloidal, pr)
    wt, b = read_arrays(toroidal, pr)
    assert (
        a["component"] == "poloidal" and b["component"] == "toroidal" and not b["split_test_edges"]
    )
    assert a["geometry_sha256"] == b["geometry_sha256"] == sm["geometry_sha256"]
    np.testing.assert_array_equal(wp["paths"], wt["paths"])
    ids = wp["paths"]
    apex = periodic_apex_edges(refine_ends)
    for meta in (a, b, sm):
        np.testing.assert_array_equal(apex, meta.get("apex_edges", periodic_apex_edges(False)))
    D = closed_trial(s["labels"], apex, s["labels"][:, 1].max() // 2, integrated_apex=apex)
    add = np.flatnonzero(D.any(axis=1))
    np.testing.assert_array_equal(D[add], np.eye(len(add)))
    ix = np.r_[s["old_indices"], pm["old_count"] + add]
    H = (p["work"][-1] + t["work"])[np.ix_(ix, ix)]
    mutual = [part["mutual"][:, ix] for part in (wp, wt)]
    W = mutual[0] + mutual[1]
    K = wp["self_work"] + wt["self_work"]
    d = np.sqrt(H.diagonal())
    C = cholesky(H / np.outer(d, d), lower=True)
    z = solve_triangular(C, W.T / d[:, None], lower=True)
    missing = 1 - np.sum(z * z, axis=0) / K.diagonal()
    np.testing.assert_allclose(missing[:4], s["missing_test_energy"][-1, -1], atol=2e-8)
    projection = solve_triangular(C.T, z, lower=False) / d[:, None]
    upper = ix < len(e["work"])
    unit = sm["voltage_unit"]
    # Measure each field once, then add its signed voltage. The
    # component-resolved budget and total must refer to that same work.
    rates = np.take(s["rate"][-1], ix, axis=-2)
    work = np.stack([unit * (w @ rates) for w in mutual])
    native = work[:, -1].sum(axis=0)
    electric = -unit * (projection[upper].T @ e["work"][ix[upper]])
    L = cholesky(g["physical_drive_gram"], lower=True)
    original = ids < 10
    direct = np.take(obs["closed_V"][-1, -1, -1, -1], ids[original], axis=0)
    degree = 144
    shell_step = None
    detail = {}
    if refine_ends and refinement is None:
        raise ValueError("The four shifted circuits require their full geographic observation.")
    if refine_ends:
        loads = []
        for radial in (160, 240):
            sample, ma = packet(
                f"crossed-apex-global-source-r{radial}-L96",
                ["loads", "columns", "degrees", "field_values"],
            )
            assert ma["geometry_sha256"] == sm["geometry_sha256"] and ma["radial_order"] == radial
            np.testing.assert_array_equal(sample["columns"], np.arange(83))
            loads.append(sample)
        for k in ("degrees", "field_values"):
            np.testing.assert_array_equal(loads[0][k], loads[1][k])
        test_field = wp["poloidal_test_field"].reshape(-1, len(ids)).T
        coarse, fine_load = [sample["loads"].reshape(-1, 83) for sample in loads]
        np.testing.assert_allclose(test_field @ coarse, wp["mutual"][:, :83], atol=3e-12)
        detail["mapped_source_quadrature_change_V"] = unit * (
            test_field @ (fine_load - coarse) @ s["rate"][-1, -1, :83]
        )
    if refinement is not None:
        geographic, split_shells = refinement
        keys = ["paths", "observed_V", "component_band_increment_V"]
        measured, m = read_arrays(
            geographic, pr, keys=keys + (["component_through_144_V"] if refine_ends else [])
        )
        fine, fm = read_arrays(split_shells, pr, keys=["paths", "mutual"])
        assert m["geometry_sha256"] == fm["geometry_sha256"] == sm["geometry_sha256"]
        assert fm["component"] == "toroidal" and fm["split_test_edges"]
        assert fm["endpoints"] == b["endpoints"]
        np.testing.assert_array_equal(fine["paths"], ids)
        np.testing.assert_array_equal(sorted(measured["paths"]), sorted(ids))
        take = [list(measured["paths"]).index(i) for i in ids]
        case = m["cases"].index("crossed-apex" if refine_ends else "source160-toroidal96")
        cutoffs = np.take(measured["observed_V"][case, -1, -1], take, axis=-2)
        assert m["geographic_degrees"][0] == degree
        np.testing.assert_allclose(cutoffs[0, original], direct, atol=2e-8)
        degree, direct = m["geographic_degrees"][-1], cutoffs[-1]
        # The poloidal and toroidal reconstructions have different
        # trial fields. Compare them with their own native work on
        # the same drive, preserving the signs before addition.
        base = (
            np.take(measured["component_through_144_V"][case, :, -1, -1], take, axis=-2)
            if refine_ends
            else np.stack(
                [
                    np.take(obs[k][-1, -1, -1, -1], ids, axis=0)
                    for k in ("poloidal_V", "toroidal_V")
                ]
            )
        )
        bands = np.take(measured["component_band_increment_V"][case, :, -1, -1], take, axis=-2)
        field = base + bands.sum(axis=1)
        np.testing.assert_allclose(field.sum(axis=0), direct, atol=2e-10)
        detail["geographic_poloidal_toroidal_V"] = field
        detail["native_poloidal_toroidal_V"] = work[:, -1]
        detail["native_at_finest_field_all_trials_V"] = work.sum(axis=0)
        detail["native_solved_degree"] = p["bands"][-1]
        # Same solved rate and same angular shell field. Only radial
        # integration of the virtual test changes at its support edges.
        shell_step = unit * ((fine["mutual"] - wt["mutual"]) @ s["rate"][-1, -1])
    direct_u, native_u, reciprocity = (
        unit_drive_operator(v, L) for v in (direct, native, native - electric)
    )
    worst = direct_u / np.linalg.norm(direct_u, axis=-1, keepdims=True)
    narrower = np.array([list(ids).index(i) for i in (1, 2, 3, 4)])
    names = [f"geographic degree {degree}", "native projected current", "geographic minus native"]
    metrics = [direct_u, native_u, direct_u - native_u]
    if shell_step is not None:
        shell = unit_drive_operator(shell_step, L)
        names.extend(
            ["toroidal test quadrature change", "remaining geographic minus refined work"]
        )
        metrics.extend([shell, direct_u - native_u - shell])
        detail["toroidal_test_quadrature_change_V"] = shell_step
        detail["geographic_cutoffs"] = np.array(m["geographic_degrees"])
        detail["geographic_cutoff_V"] = cutoffs
    metrics = np.stack(metrics)
    write_packet(
        output,
        dict(
            paths=ids,
            native_V=native,
            projected_upper_V=electric,
            geographic_V=direct,
            missing_test_energy=missing,
            physical_drive_gram=g["physical_drive_gram"],
            upper_seed_degree=g["seed_degree"],
            upper_seed_order=g["seed_order"],
            **detail,
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            paths=ids.tolist(),
            endpoints_apex_longitude_du_dv=a["endpoints"],
            upper_electric_RMS_mV_per_m=gm["RMS_step_mV_per_m"],
            measures=names,
            maximum_V=np.linalg.norm(metrics, axis=-1).tolist(),
            signed_on_physical_worst_V=np.einsum("kpd,pd->kp", metrics, worst).tolist(),
            narrow_group_max_RMS_V=(
                np.linalg.svd(metrics[:, narrower], compute_uv=False)[:, 0] / 2
            ).tolist(),
            missing_test_energy_fraction=missing.tolist(),
            projection_reciprocity_max_V=np.linalg.norm(reciprocity, axis=-1).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def native_cap_control(folder, output, solution, paths):
    """Re-integrate the local cap part of the solved poloidal work.

    Use the actual radial trial, source radii and geographic degree.
    Only the angular integration of the physical FAC is changed.
    Compare with the stored mutuals, not a new extrapolated field.
    """
    from cap_ring_work import cap_trial, current_columns, ring_work

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "current_orders"])
    wp, wm = read_arrays(
        folder / "crossed-apex-circuit-native-poloidal-20261125.npz",
        pr,
        keys=["paths", "mutual", "poloidal_test_field"],
    )
    _, pm = read_arrays(folder / "crossed-apex-poloidal-work-20261125.npz", pr, keys=[])
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == wm["geometry_sha256"] == pm["geometry_sha256"]
    np.testing.assert_array_equal(pm["apex_edges"], wm["apex_edges"])
    degree, panels, q, _, _ = pm["rule"]
    assert degree == sm["magnetic_degree"]
    h = SHBasis(degree, degree, legendre_method="scipy")
    edges = [u for tube in training[:5] for u in (tube.apex - tube.du, tube.apex + tube.du)]
    b, rr, dw = radial_trial(panels, np.r_[edges, wm["apex_edges"][1:-1]], q)
    assert len(rr) == wm["shell_count"]
    cap = cap_trial(folder, geo, 16)
    idx = s["old_indices"]
    selected, inside = current_columns(folder, geo, native, cap, idx, pr)
    tests = [wp["paths"].tolist().index(p) for p in paths]
    field = wp["poloidal_test_field"][:, :, tests]
    reference = wp["mutual"][np.ix_(tests, idx[selected])]
    # Reuse the native test fields. The source load for a radial
    # spline B_k is -r dr B_k j_DF; the angular inverse and harmonic
    # normalization are already carried by the corresponding factors.
    new = np.zeros_like(reference)
    for j, (r, dr, B) in enumerate(zip(rr, dw, b(rr), strict=True)):
        P = (-r * dr) * np.einsum("a,ahp->hp", B, field)
        new += ring_work(cap, h, r, None, P, 64, 385)[:, inside]
        if j % 24 == 0:
            print("Native degree-96 cap work:", j + 1, "of", len(rr), flush=True)
    delta = sm["voltage_unit"] * ((new - reference) @ s["rate"][:, selected])
    write_packet(
        output,
        dict(
            paths=paths,
            selected=selected,
            current_orders=s["current_orders"],
            original_cap_work=reference,
            cap_work=new,
            delta_V=delta,
            radii=rr,
            weights=dw,
        ),
        dict(
            scope=native_cap_control.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            field_degree=degree,
            radial_panels=panels,
            radial_order=q,
            original_rule=[64, 64],
            periodic_rule=[64, 385],
            provenance=pr,
        ),
        source=__file__,
    )


def angular_budget(folder, output, solution, geographic, joined, projections):
    """Separate radial sampling, angular cutoff and common-band error.

    Use the same physical drives throughout. The full joined field is
    measured twice: forward on the solved currents and by reciprocity
    from each footprint. Accumulate signed shell work, not absolute
    errors. A partial or overlapping radial integral is not a result.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["paths", "native_components_V", "current_orders"])
    g, gm = read_arrays(
        geographic, pr, keys=["paths", "cutoffs", "components_V", "current_orders"]
    )
    j, jm = read_arrays(
        joined,
        pr,
        keys=["paths", "radii", "weights", "shells", "toroidal_V_per_shell", "current_orders"],
    )
    gram, um = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert sm["sha256"] == gm["solution_sha256"] == jm["solution_sha256"]
    assert (
        sm["geometry_sha256"]
        == gm["geometry_sha256"]
        == jm["geometry_sha256"]
        == um["geometry_sha256"]
    )
    assert gm["radial_order"] == jm["radial_order"]
    np.testing.assert_array_equal(g["paths"], j["paths"])
    for a in (j, g):
        np.testing.assert_array_equal(a["current_orders"], s["current_orders"])
    radius, weights = (j[k][j["shells"]] for k in ("radii", "weights"))
    rows, full, projected = [], [], []
    for path in projections:
        p, pm = read_arrays(path, pr)
        assert (
            pm["solution_sha256"] == sm["sha256"]
            and pm["geometry_sha256"] == sm["geometry_sha256"]
        )
        assert pm["radial_order"] == gm["radial_order"] and pm["field_rule"] == jm["field_rule"]
        np.testing.assert_array_equal(pm["endpoints"], jm["endpoints"])
        for key, expected in (
            ("radii", radius),
            ("weights", weights),
            ("cutoffs", g["cutoffs"]),
            ("paths", g["paths"]),
        ):
            np.testing.assert_array_equal(p[key], expected)
        if not rows:
            drive, drive_paths, observation = p["drive"], p["drive_paths"], pm["observations"][-1]
            np.testing.assert_allclose(
                np.diag(drive.T @ gram["physical_drive_gram"] @ drive), 1, rtol=2e-12
            )
        else:
            np.testing.assert_array_equal(drive, p["drive"])
            np.testing.assert_array_equal(drive_paths, p["drive_paths"])
            np.testing.assert_array_equal(observation, pm["observations"][-1])
        rows.extend(p["shells"])
        full.extend(p["full_V"])
        projected.extend(p["projected_V"][:, -1])
    order = np.argsort(rows)
    if not np.array_equal(np.asarray(rows)[order], np.arange(len(radius))):
        raise ValueError(
            "The projection must cover every contributing radial sample exactly once."
        )
    full, projected = np.asarray(full)[order], np.asarray(projected)[order]
    dual = j["toroidal_V_per_shell"][:, -1] @ drive
    ids = [s["paths"].tolist().index(i) for i in g["paths"]]
    native = s["native_components_V"][-1][:, ids] @ drive
    physical = g["components_V"][-1, :, -1] @ drive
    sampling = dual.sum(axis=0) - native[1]
    replay = (full - dual).sum(axis=0)
    cutoff = (projected - full[:, None]).sum(axis=0)
    shared = physical[1] - projected.sum(axis=0)
    np.testing.assert_allclose(
        sampling + replay + cutoff + shared, physical[1] - native[1], atol=2e-10, rtol=0
    )
    write_packet(
        output,
        dict(
            paths=g["paths"],
            cutoffs=g["cutoffs"],
            drive_paths=drive_paths,
            drive=drive,
            radii=radius,
            weights=weights,
            native_V=native,
            geographic_V=physical,
            radial_sampling_V=sampling,
            forward_minus_dual_V_per_shell=full - dual,
            cutoff_V_per_shell=projected - full[:, None],
            cutoff_V=cutoff,
            common_band_V=shared,
        ),
        dict(
            scope=angular_budget.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            field_rule=jm["field_rule"],
            observation_rule=observation,
            radial_order=gm["radial_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def higher_toroidal_budget(folder, output, budget, reference, parts):
    """Extend T beyond the previous observer; keep P at its cutoff.

    Remeasure the last old degree band as a control. Do not add it
    twice. Preserve the signed operators before maximizing over drives.
    """
    pr = {}
    g, gm = read_arrays(budget, pr, keys=["paths", "cutoffs", "current_orders", "components_V"])
    j, jm = read_arrays(reference, pr, keys=["radii", "weights", "shells", "paths"])
    gram, um = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == jm["geometry_sha256"] == um["geometry_sha256"]
    assert (
        gm["solution_sha256"] == jm["solution_sha256"] and gm["radial_order"] == jm["radial_order"]
    )
    radii, weights = (j[k][j["shells"]] for k in ("radii", "weights"))
    ids, voltages = [], []
    for part in parts:
        a, m = read_arrays(part, pr)
        assert (
            m["solution_sha256"] == gm["solution_sha256"]
            and m["geometry_sha256"] == gm["geometry_sha256"]
        )
        assert m["radial_order"] == gm["radial_order"] and jm["sha256"] in m["provenance"].values()
        for key, value in (
            ("radii", radii),
            ("weights", weights),
            ("current_orders", g["current_orders"]),
        ):
            np.testing.assert_array_equal(a[key], value)
        if not ids:
            paths, cuts, rules = a["paths"], a["cutoffs"], m["source_rules"]
            np.testing.assert_array_equal(cuts[:2], g["cutoffs"][-2:])
            take = [g["paths"].tolist().index(i) for i in paths]
            obs = [j["paths"].tolist().index(i) for i in paths]
        np.testing.assert_array_equal(a["paths"], paths)
        np.testing.assert_array_equal(a["cutoffs"], cuts)
        np.testing.assert_array_equal(m["endpoints"], np.asarray(jm["endpoints"])[obs])
        assert m["source_rules"] == rules
        ids.extend(a["shells"])
        voltages.extend(a["voltage_per_band_V"])
    ix = np.argsort(ids)
    if not np.array_equal(np.asarray(ids)[ix], np.arange(len(radii))):
        raise ValueError(
            "The band integral needs every contributing physical radius exactly once."
        )
    bands = np.asarray(voltages)[ix].sum(axis=0)
    P, T = np.take(g["components_V"][-1], take, axis=-2)
    overlap = bands[:, 0] - (T[:, -1] - T[:, -2])
    # First output is the archived T_208; all following bands are new.
    field = T[:, -1, None] + np.concatenate(
        (np.zeros_like(bands[:, :1]), bands[:, 1:]), axis=1
    ).cumsum(axis=1)
    total = P[:, -1, None] + field
    L = cholesky(gram["physical_drive_gram"], lower=True)
    white = unit_drive_operator(total, L)
    maximum = np.linalg.norm(white, axis=-1)
    fixed = white[-1, 0] / maximum[-1, 0, :, None]
    write_packet(
        output,
        dict(
            paths=paths,
            cutoffs=cuts[1:],
            current_orders=g["current_orders"],
            measured_band_V=bands,
            overlap_difference_V=overlap,
            overlap_operator_norm_V=np.linalg.norm(unit_drive_operator(overlap, L), axis=-1),
            toroidal_V=field,
            poloidal_at_anchor_V=P[:, -1],
            combined_V=total,
            maximum_V=maximum,
            signed_on_anchor_drive_V=np.einsum("kbpd,pd->kbp", white, fixed),
        ),
        dict(
            scope=higher_toroidal_budget.__doc__,
            geometry_sha256=gm["geometry_sha256"],
            solution_sha256=gm["solution_sha256"],
            radial_order=gm["radial_order"],
            poloidal_degree=int(cuts[1]),
            source_rules=rules,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "component",
        choices=[
            "poloidal",
            "toroidal",
            "compare",
            "native-cap",
            "angular-budget",
            "higher-toroidal",
        ],
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.add_argument("--paths", nargs="+", type=int)
    p.add_argument(
        "--refine-ends",
        action="store_true",
        help="Use the crossed trial and four shifted footprints.",
    )
    p.add_argument(
        "--refinement",
        nargs=2,
        type=Path,
        metavar=("GEOGRAPHIC", "SPLIT_TOROIDAL"),
        help="Compare the finest geographic flux and support-split toroidal test work.",
    )
    p.add_argument(
        "--split-test-edges",
        action="store_true",
        help="Refine only toroidal observation quadrature.",
    )
    a = p.parse_args()
    if a.split_test_edges and a.component != "toroidal":
        p.error("Splitting shell quadrature applies only to a toroidal measurement.")
    if a.component == "higher-toroidal":
        if len(a.parts) < 3:
            p.error(
                "Supply the geographic budget, reference radial grid and complete band blocks."
            )
        higher_toroidal_budget(a.folder, a.output, *a.parts[:2], a.parts[2:])
    elif a.component == "angular-budget":
        if len(a.parts) < 4:
            p.error(
                "Supply the solved switch, geographic budget, joined field and complete projection blocks."
            )
        angular_budget(a.folder, a.output, *a.parts[:3], a.parts[3:])
    elif a.component == "native-cap":
        if not a.paths or len(a.parts) != 1:
            p.error("Specify the matched solution and the native circuit paths.")
        native_cap_control(a.folder, a.output, a.parts[0], a.paths)
    elif a.component == "compare":
        if len(a.parts) != 2:
            p.error("Supply poloidal and toroidal native test work, in that order.")
        compare(a.folder, a.output, a.parts, a.refinement, a.refine_ends)
    else:
        if a.refinement:
            p.error("--refinement belongs to the voltage comparison.")
        measure(a.folder, a.output, a.component, a.parts, a.split_test_edges, a.refine_ends)
