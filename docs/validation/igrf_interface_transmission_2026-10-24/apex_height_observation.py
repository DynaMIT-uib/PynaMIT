"""Finite-footprint Faraday checks for the nested height-current solve.

The geographic field is reconstructed from currents on the traced
legs. Its Green/perimeter integrals use neither the magnetic energy
matrix nor the switch equations. Keep solved field degree, observer
degree and current resolution as separate axes.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import height_profiles, height_shell_load
from apex_patch_observation import geographic_ribbon_fields, patch_flux, upper_group_norm
from closed_current_completion import trial_modes
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import apex_prolongation
from extend_longitude_potentials import write_packet
from grazing_current_observation import grouped_flux
from grazing_current_trials import full_trial
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from periodic_current_observation import periodic_flux_work, physical_flux
from periodic_current_work import periodic_labels
from regular_cap_enrichment import regular_cap_modes
from scipy.linalg import cholesky
from scripts.tools.closed_ribbon_bundle import INNER, OUTER, ClosedRibbonBundle
from scripts.tools.observe_coupled_faraday import surface_coordinates
from scripts.tools.observe_coupled_fields import read_arrays


def reserved_endpoints(geo, earth_radius_km):
    """Six predeclared widths and orientations; IDs 14 through 19."""
    u, v = INNER + (OUTER - INNER) * 9 / 16, 11 * np.pi / 8
    _, xu, xv = surface_coordinates(geo, 0, u, v)
    su, sv = 600 / (earth_radius_km * np.array([np.linalg.norm(xu), np.linalg.norm(xv)]))
    ends = []
    for width in (100, 250, 500):
        b = ClosedRibbonBundle.at_footprint(
            geo, u, v, sv, fwhm_km=width, earth_radius_km=earth_radius_km
        )
        for dx, dy in ((su, 0), (0, sv)):
            ends.append([[u + s * dx, v + s * dy, b.du, b.dv] for s in (-0.5, 0.5)])
    return np.array(ends)


def smooth_switch_test_work(loads, state, coarse, order, stop, native_count, replaced):
    """Unpack archived equation work onto each smooth closed FAC.

    The result has axes (fine apex profile, real longitude phase,
    field). No physical test or drive is selected by this conversion.
    """
    from experiments.igrf.closed_tube_currents import longitude_transport
    from global_current_refinement import extension_modes
    from regular_cap_weak_faraday import distributed_closed_fac
    from scripts.tools.observe_coupled_fields import INNER, OUTER

    # Recover work against each fine smooth source. The archived low
    # orders are stored as coarse lobes and fine-minus-coarse contrasts.
    # If B maps these to fine amplitudes, B.T maps fine *work* back.
    phases = 2 * order + 1
    fine, added, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    change = np.column_stack((knot, np.eye(len(knot))[:, added] - knot[:, nearby]))
    idx = state["old_indices"]
    first = idx[-1] + 2 - (1 + knot.shape[1]) * phases
    parent = np.full((idx[-1] + 1, loads.shape[1]), np.nan)
    parent[idx] = loads[: len(idx)]
    # The first sixteen Fourier pairs already belong to the original
    # distributed longitude returns. Do not count them twice.
    md = extension_modes()[0]
    start = native_count + 5
    inherited = np.r_[start + (~md).sum() : start + (~md).sum() + 16, start + 85 - 16 : start + 85]
    u = np.linspace(INNER, OUTER, 41)[1:-1]
    v = np.linspace(0.03, 5.9, len(u))
    np.testing.assert_allclose(
        distributed_closed_fac(u, v)[:, inherited - start],
        longitude_transport(u, v, 16)[1],
        atol=2e-14,
    )
    assert np.isnan(parent[first : first + 32]).all()
    parent[first : first + 32] = parent[inherited]
    assert np.isfinite(parent[first:]).all()
    # None of the closed sources below is a replaced, signed equation.
    used = np.r_[
        np.flatnonzero(np.isin(idx, inherited) | (idx >= first)),
        np.arange(stop - len(added) * phases, len(loads)),
    ]
    assert not np.intersect1d(used, replaced).size
    low = np.concatenate((parent[first + phases - 1 :], loads[stop - len(added) * phases : stop]))
    fine_work = np.linalg.solve(change.T, low.reshape(len(knot), -1)).reshape(
        len(knot), phases, -1
    )
    last = int(max(abs(state["signed_order"])))
    work = np.zeros((1 + len(knot), 2 * last + 1, loads.shape[1]))
    work[0, 1:phases] = parent[first : first + phases - 1]
    work[1:, :phases] = fine_work
    m = state["signed_order"]
    work[state["profile"], 2 * abs(m) - (m > 0)] = loads[stop:]
    return work


def nested_flux_rows(work, knot, added, nearby, order):
    """Transform fine geographic fluxes to coarse and added currents."""
    fields = len(work)
    spline = work[:, 2 * order :].reshape(fields, len(knot), 2 * order + 1)
    coarse = np.einsum("fjm,ji->fim", spline, knot, optimize=True)
    extra = (spline[:, added] - coarse[:, nearby]).reshape(fields, -1)
    return np.column_stack((work[:, : 2 * order], coarse.reshape(fields, -1))), extra


def check_shells(folder, output, p_probe, t_probe):
    """Compare actual work packets with independent physical fields."""
    from apex_patch_work import combined_parent_load, local_shell_loads
    from common_poloidal_field import radial_trial
    from kompe import SHBasis
    from localized_cap_currents import cell_fourier_moments
    from regular_cap_enrichment import parent_cap_sources
    from shell_current import shell_current_source

    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    p, pm = read_arrays(p_probe, pr)
    t, tm = read_arrays(t_probe, pr)
    assert gh == pm["geometry_sha256"] == tm["geometry_sha256"]
    assert pm["order"] == tm["order"]
    assert pm["coarse_edges"] == tm["coarse_edges"]
    coarse = np.array(pm["coarse_edges"])
    fine, added, nearby, density = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    order = pm["order"]
    for a in (p, t):
        np.testing.assert_array_equal(a["fine_profiles"], added)
        np.testing.assert_array_equal(a["coarse_profiles"], nearby)
        assert len(a["shells"]) == 1
    rng = np.random.default_rng(4256)
    i = p["shells"].item()
    r, dr = p["radii"][i], p["dr"][i]
    h = SHBasis(int(max(p["degrees"])), int(max(p["degrees"])), legendre_method="scipy")
    ell = np.asarray(h.n)
    bands = [(1, 16), (17, 48), (49, 72), (73, 96)]
    field = np.column_stack(
        [rng.normal(size=len(ell)) * ((lo <= ell) & (ell <= hi)) for lo, hi in bands]
    )
    cuts = [s for path in training[:5] for s in (path.apex - path.du, path.apex + path.du)]
    b, rr, _ = radial_trial(
        pm["rule"][1], np.r_[cuts, (fine if pm["fine_radii"] else coarse)[1:-1]], pm["rule"][2]
    )
    np.testing.assert_array_equal(rr, p["radii"])
    k = np.argmax(b(r)[p["active"]])
    # The weak radial load is -r dr b_k j_DF. Synthesize the geographic
    # test field directly on the two legs to measure the same current.
    native_p = -(field.T @ p["loads"][k]) / (r * dr * b(r)[p["active"][k]])
    work = periodic_flux_work(geo, h, r, None, field, order, 22, 384, 2, apex_edges=fine)
    projected, extra = nested_flux_rows(work, knot, added, nearby, order)
    original = periodic_flux_work(geo, h, r, None, field, order, 14, 288, 2, apex_edges=coarse)

    def relative(A, B):
        return np.linalg.norm(A - B, axis=-1) / np.linalg.norm(B, axis=-1)

    source_error = relative(native_p, extra)
    parent_error = relative(projected, original)

    i = t["shells"].item()
    rt, wt = t["radii"][i], t["weights"][i]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    src = shell_current_source(geo, full, rt, tm["rule"])
    form = src.form
    form.factor()
    cap, cfg = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    old, sm = read_arrays(
        folder / "complete-apex-switch-20261125.npz", pr, keys=["old_indices", "selected"]
    )
    assert sm["geometry_sha256"] == gh
    nraw = int(max(old["old_indices"])) + 1
    parent = t["parent_columns"]
    z = rng.normal(size=(len(t["self_work"]), 4))
    a = np.zeros((len(parent), 4))
    for j, select in enumerate(
        (
            parent < 83,
            (parent >= 83) & (parent < nraw),
            (parent >= nraw) & (parent < nraw + 352),
            parent >= nraw + 352,
        )
    ):
        a[select, j] = rng.normal(size=select.sum())
    raw = np.zeros((nraw + old["selected"].shape[1], 4))
    raw[parent] = a
    v = 2 * np.pi / sm["longitude_count"]
    angles = cell_fourier_moments(v * np.arange(sm["longitude_count"]), v, tm["rule"][1], 0)[
        ..., 0
    ]
    F = combined_parent_load(src, rt, tm["rule"][-1], training, cap, coarse, 64, raw[:nraw])
    for col, part in local_shell_loads(
        form, rt, coarse, angles, tm["rule"][-1], sm["column_cell"]
    ):
        F += part @ raw[nraw + col]
    G = height_shell_load(form, rt, fine, density, order, 2 * tm["rule"][-1], z)
    W = form.poisson_work_factor(F)
    B = form.poisson_work_factor(G)
    independent = wt * (B.T @ B)
    mixed = wt * (B.T @ W)
    scale = wt * np.outer(np.linalg.norm(B, axis=0), np.linalg.norm(W, axis=0))
    self_error = np.linalg.norm(z.T @ t["self_work"] @ z - independent) / np.linalg.norm(
        independent
    )
    cross_error = abs((z.T @ t["mutual"] @ a - mixed) / scale).max(axis=0)
    write_packet(
        output,
        dict(
            degree_bands=bands,
            poloidal_forward=native_p,
            poloidal_independent=extra,
            toroidal_self=independent,
            toroidal_mutual=mixed,
            source_relative=source_error,
            coarse_source_relative=parent_error,
            self_relative=self_error,
            mutual_relative=cross_error,
        ),
        dict(
            scope=check_shells.__doc__,
            geometry_sha256=gh,
            poloidal_radius=float(r),
            toroidal_radius=float(rt),
            poloidal_relative=source_error.tolist(),
            coarse_source_relative=parent_error.tolist(),
            toroidal_self_relative=float(self_error),
            toroidal_mutual_relative=cross_error.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def observe(
    folder,
    output,
    group,
    paths,
    rule,
    *,
    all_currents=False,
    support_order=None,
    longitude_band=None,
    band_output=None,
):
    """Integrate signed circuit flux before using any solved rate."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)

    def packet(stem, keys=()):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    old, sm = packet("complete-apex-switch", ["old_indices", "selected"])
    coarse = np.asarray(sm["apex_edges"])
    fine, added, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    order = 64
    highest = order
    reserved = paths is not None and min(paths) >= 14
    if support_order is not None:
        # A radial convergence comparison must remeasure every
        # current; mixing the new rows with old ones is not a control.
        all_currents = True
    if all_currents and group not in ("poloidal", "toroidal"):
        raise ValueError("The common perimeter control needs a closed circuit.")
    endpoints = None
    if reserved or all_currents:
        raw, ref = packet("crossed-apex-circuit-native-toroidal", ["paths"])
        pairs = dict(zip(raw["paths"], ref["endpoints"], strict=True))
        if any(i >= 14 for i in paths):
            _, units = packet("cap-band1-tensor5-original-higher-q80")
            extra = reserved_endpoints(geo, units["units"]["reference_radius_m"] / 1e3)
            pairs.update(zip(range(14, 20), extra, strict=True))
        endpoints = np.asarray([pairs[i] for i in paths])
    measure_parent = reserved or all_currents
    if measure_parent:
        reg, coords, _ = regular_cap_modes(folder, geo, pr)
        sources = ((native, 192), (reg.coordinates(coords), 96))
        cap, cfg = full_trial(folder, 96)
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        local = grouped_flux(cap)
        modes, _, controls = trial_modes()
        modes = modes[len(controls) :]
    observed, bands, h, rr, fields = geographic_ribbon_fields(
        geo,
        training,
        group,
        paths,
        packet,
        endpoints=endpoints,
        source_panels=None if support_order is None else (fine, support_order),
    )
    nf = len(observed) * len(bands)
    if longitude_band is not None:
        if support_order is None or band_output is None:
            raise ValueError("The added currents need a common source rule and an output.")
        trial, tm = read_arrays(longitude_band, pr, keys=["profile", "signed_order"])
        assert tm["geometry_sha256"] == gh and tm["first_order"] == order + 1
        highest = tm["order"]
        labels = periodic_labels(highest, fine)
        ms = (labels[:, 1] + 1) // 2
        low = ms <= order
        np.testing.assert_array_equal(labels[~low, 0], trial["profile"])
        np.testing.assert_array_equal(
            np.where(labels[:, 1] % 2, ms, -ms)[~low], trial["signed_order"]
        )
        np.testing.assert_array_equal(labels[low], periodic_labels(order, fine))
        band_rows = np.zeros((nf, len(trial["profile"])))
    nparent = len(old["old_indices"]) + old["selected"].shape[1]
    # Unit-integral w through nonzero order precedes the meridional
    # redistributions. Knot insertion preserves their sheet returns.
    height_rows = np.zeros((nf, len(added) * (2 * order + 1)))
    parent_rows = np.zeros((nf, nparent if measure_parent else 0))
    for j, (r, T, P) in enumerate(fields):
        work = periodic_flux_work(geo, h, r, T, P, highest, *rule, 2, apex_edges=fine)
        if longitude_band is not None:
            # One traced field and one longitude FFT for all currents.
            band_rows += work[:, ~low]
            work = work[:, low]
        periodic, extra = nested_flux_rows(work, knot, added, nearby, order)
        height_rows += extra
        if measure_parent:
            raw = physical_flux(
                geo,
                h,
                r,
                T,
                P,
                sources,
                training,
                local,
                modes,
                96,
                512,
                20,
                order=order,
                apex_edges=coarse,
                periodic=periodic,
            )
            parent_rows += np.column_stack(
                (
                    raw[:, old["old_indices"]],
                    patch_flux(geo, h, r, T, P, coarse, sm["longitude_count"], 20, 18),
                    patch_flux(
                        geo,
                        h,
                        r,
                        T,
                        P,
                        coarse,
                        sm["longitude_count"],
                        20,
                        18,
                        column_cell=sm["column_cell"],
                    ),
                )
            )
        if j % 24 == 0:
            print(f"Independent {group} flux: shell {j + 1}/{len(rr)}", flush=True)
    meta = dict(
        component=group,
        paths=observed,
        bands=bands,
        geometry_sha256=gh,
        apex_edges=fine.tolist(),
        source_rule=rule,
        support_order=support_order,
        source_shell_count=len(rr),
        perimeter_rule=[96, 48] if group in ("poloidal", "toroidal") else None,
        endpoints=None if endpoints is None else endpoints.tolist(),
        provenance=pr,
    )
    write_packet(
        output,
        dict(
            flux=height_rows.reshape(len(bands), len(observed), -1),
            parent_flux=parent_rows.reshape(len(bands), len(observed), parent_rows.shape[-1]),
            fine_profiles=added,
            coarse_profiles=nearby,
        ),
        dict(scope=__doc__, measured_parent_currents=measure_parent, **meta),
        source=__file__,
    )
    if longitude_band is not None:
        write_packet(
            band_output,
            dict(flux=band_rows.reshape(len(bands), len(observed), -1), **trial),
            dict(
                scope="Independent geographic measurement of added longitude currents.",
                baseline_sha256=tm["solution_sha256"],
                **meta,
            ),
            source=__file__,
        )


def compare(folder, output, solution, packets):
    """Apply independent physical voltages to identical switch rates."""
    pr = {}
    s, sm = read_arrays(solution, pr)
    gh, unit = sm["geometry_sha256"], sm["voltage_unit"]

    def archived(stem, keys, day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    base, _ = archived(
        "complete-apex-independent-switch",
        ["paths", "closed_V", "closed_V_per_current", "upper_V_per_current", "upper_applied_V"],
    )
    g, _ = archived("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(g["physical_drive_gram"], lower=True)
    n = sm["parent_currents"]
    rows = {}
    endpoints = {}
    upper = {}
    for name in packets:
        a, m = read_arrays(name, pr)
        assert m["geometry_sha256"] == gh and m["apex_edges"] == sm["apex_edges"]
        for key in ("fine_profiles", "coarse_profiles"):
            np.testing.assert_array_equal(a[key], s[key])
        part = m["component"]
        if part in ("poloidal", "toroidal"):
            np.testing.assert_array_equal(m["bands"], [(1, 144), (145, 176), (177, 208)])
            for j, idx in enumerate(m["paths"]):
                pair = None if m.get("endpoints") is None else m["endpoints"][j]
                if pair != endpoints.setdefault(idx, pair):
                    raise ValueError(
                        f"The two field components use different ends of circuit {idx}."
                    )
                assert part not in rows.setdefault(idx, {})
                rows[idx][part] = (unit * a["flux"][:, j], unit * a["parent_flux"][:, j])
        else:
            _, ref = archived("complete-apex-geographic-upper-" + part, [])
            assert m["paths"] == ref["paths"] and part not in upper
            np.testing.assert_array_equal(m["bands"], [(1, 144), (145, 176)])
            upper[part] = unit * a["flux"].sum(axis=0)
    ids = sorted(rows)
    blocks = []
    for i in ids:
        p, t = rows[i]["poloidal"], rows[i]["toroidal"]
        new = (p[0] + t[0]).cumsum(axis=0)
        # If all currents were remeasured, never silently substitute
        # the archived parent observer that this control is testing.
        assert p[1].shape == t[1].shape
        if p[1].shape[-1]:
            old = (p[1] + t[1]).cumsum(axis=0)
        else:
            old = base["closed_V_per_current"][:, list(base["paths"]).index(i)]
        assert old.shape[-1] == n
        blocks.append(np.column_stack((old, new)))
    W = np.stack(blocks, axis=1)
    closed = np.einsum("cpi,bmid->bmcpd", W, s["rate"], optimize=True)
    prior_rate, _ = archived("complete-apex-switch", ["rate", "bands"])
    np.testing.assert_array_equal(prior_rate["bands"], s["bands"])
    former = np.einsum("cpi,bid->bcpd", W[..., :n], prior_rate["rate"][:, -1], optimize=True)
    upper_V = upper_percent = np.empty(0)
    upper_fields = {}
    if upper:
        U = np.column_stack(
            (
                base["upper_V_per_current"],
                np.vstack([upper[g] for g in ("original", "new", "fresh")]),
            )
        )
        upper_V = base["upper_applied_V"] + U @ s["rate"]
        upper_fields = dict(upper_V_per_current=U, upper_applied_V=base["upper_applied_V"])
        upper_percent = (
            100 * upper_group_norm(upper_V, L) / upper_group_norm(base["upper_applied_V"], L)
        )

    def drive_norm(rows):
        return np.linalg.norm(unit_drive_operator(rows, L), axis=-1)

    maximum = drive_norm(closed)
    # Compare *signed operators*, not differences of their maxima.
    # A new current trial can change the drive that maximizes a loop.
    retained = [i for i in ids if i in base["paths"]]
    common = [ids.index(i) for i in retained]
    prior = [list(base["paths"]).index(i) for i in retained]
    replay = np.take(closed[:, 0], common, axis=2) - np.take(
        base["closed_V"][:, -1], prior, axis=2
    )
    native_ids = [list(s["paths"]).index(i) for i in retained]
    physical = unit_drive_operator(closed[-1, :, -1, :, :][:, common], L)
    native = unit_drive_operator(s["native_V"][-1][:, native_ids], L)
    magnitude = np.linalg.norm(physical, axis=-1)
    direction = physical / magnitude[..., None]
    signed_native = np.sum(native * direction, axis=-1)
    write_packet(
        output,
        dict(
            paths=ids,
            bands=s["bands"],
            orders=s["orders"],
            cutoffs=[144, 176, 208],
            closed_V=closed,
            closed_V_per_current=W,
            closed_max_V=maximum,
            prior_parent_V=former,
            prior_parent_max_V=drive_norm(former),
            parent_reassembly_step_V=drive_norm(closed[:, 0] - former),
            source_step_V=drive_norm(np.diff(closed[-1, :, -1], axis=0)),
            solved_field_step_V=drive_norm(np.diff(closed[:, -1, -1], axis=0)),
            observer_step_V=drive_norm(np.diff(closed[-1, -1], axis=0)),
            parent_replay_V=drive_norm(replay),
            native_paths=retained,
            native_on_geographic_worst_V=signed_native,
            reconstruction_on_geographic_worst_V=magnitude - signed_native,
            upper_V=upper_V,
            upper_percent=upper_percent,
            **upper_fields,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            paths=ids,
            orders=s["orders"].tolist(),
            finest_closed_max_V=maximum[-1, :, -1].tolist(),
            finest_upper_percent=upper_percent[-1].tolist() if upper else None,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "component",
        choices=["poloidal", "toroidal", "original", "new", "fresh", "compare", "check-shells"],
    )
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--paths", type=int, nargs="+")
    ap.add_argument("--all-currents", action="store_true")
    ap.add_argument(
        "--support-order", type=int, help="Measure all currents on their apex intervals."
    )
    ap.add_argument("--rule", type=int, nargs=2, default=[16, 384])
    ap.add_argument("--solution", type=Path)
    ap.add_argument("--packets", type=Path, nargs="+")
    ap.add_argument("--longitude-band", type=Path)
    ap.add_argument("--band-output", type=Path)
    a = ap.parse_args()
    if a.component == "compare":
        compare(a.folder, a.output, a.solution, a.packets)
    elif a.component == "check-shells":
        check_shells(a.folder, a.output, *a.packets)
    else:
        observe(
            a.folder,
            a.output,
            a.component,
            a.paths,
            a.rule,
            all_currents=a.all_currents,
            support_order=a.support_order,
            longitude_band=a.longitude_band,
            band_output=a.band_output,
        )
