"""Measure work on the part of a closed FAC carrying its apex integral.

For a finite closed circuit with longitude transport rho(u) G(v), the
transport w(u) G(v) carries the same FAC integrated over apex radius u.
Here w is the model's normalized periodic return profile. Keep the two
original circuits as independent calibrations of this work measurement.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_current_coverage import panels
from experiments.igrf.closed_tube_currents import closed_return_trace, closed_shell_source_moments
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_switch import checkpoint_sum
from longitude_trajectory_fields import (
    free_boundary_scalars,
    observed_history,
    step_response_columns,
)
from native_ribbon_flux_check import integrated_flux
from scipy.fft import dct
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def source_fields(folder, directory, radial, beta_panels, beta_order, arc_order):
    """Measure sheet and volume sources on the same field lines."""
    provenance = {}

    def record(path):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()

    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    weights = folder / "five-closed-circuits-field-weights-r36-q40-20261119.json"
    cm, wm = (json.loads(p.read_bytes()) for p in (cfg, weights))
    path = Path(cm["geometry"])
    for p in (
        cfg,
        weights,
        path,
        Path(__file__),
        Path(closed_return_trace.__code__.co_filename),
        Path(ClosedRibbonBundle.longitude_rule.__code__.co_filename),
    ):
        record(p)
    assert provenance[str(path)] == cm["geometry_sha256"] == wm["geometry_sha256"]
    geo = load_tube_geometry(path)
    basis = SHBasis(192, 192, legendre_method="scipy")
    bundles = [ClosedRibbonBundle(**b) for b in wm["bundles"][-2:]]
    rule = [radial, beta_panels, beta_order, arc_order]
    directory.mkdir(exist_ok=False)
    span = OUTER - INNER
    z = np.sqrt(span) * (1 + np.cos(np.pi * (np.arange(radial) + 0.5) / radial)) / 2
    trace = np.empty((2, len(basis.n), 4))
    data = np.empty((radial, len(basis.n), 4))
    edges = np.linspace(0, np.pi / 2, beta_panels + 1)

    def integrate_bundle(j, bundle):
        (v, weighted_arc, wv), (_, weighted_fac, _) = bundle.longitude_rule(arc_order)
        arc, ends = weighted_arc / wv, weighted_fac / wv

        def transport(apex, longitude):
            # Both densities have unit integral du. The volume carries
            # the v derivative of the very same return on each leg.
            u = apex.reshape(-1, len(v))
            t = (u - INNER) / span
            w = 30 * (t * (1 - t)) ** 2 / span
            rho = (
                35
                / (32 * bundle.du)
                * np.maximum(1 - ((u - bundle.apex) / bundle.du) ** 2, 0) ** 3
            )
            profiles = np.stack((w, rho), axis=-1)
            return (profiles * arc[None, :, None]).reshape(-1, 2), (
                profiles * ends[None, :, None]
            ).reshape(-1, 2)

        def rule_at(r):
            bounds = np.array([bundle.apex - bundle.du, bundle.apex + bundle.du])
            on_shell = bounds[(bounds > r) & (bounds < OUTER)]
            knots = np.arcsin(np.sqrt((on_shell - r) / (OUTER - r)))
            beta, wb = panels(np.union1d(edges, knots), beta_order)
            return np.repeat(beta, len(v)), np.tile(v, len(beta)), np.outer(wb, wv).ravel()

        trace[:, :, j::2] = closed_return_trace(
            geo, basis, transport, "longitude", *rule_at(INNER)
        )
        for i, gap in enumerate(z):
            _, df = closed_shell_source_moments(
                geo, basis, transport, gap, *rule_at(OUTER - gap**2), components=("df",)
            )
            data[i, :, j::2] = df
            if (i + 1) % 32 == 0:
                print(f"Footprint {j + 1}/2, source shell {i + 1}/{radial}", flush=True)

    for j, bundle in enumerate(bundles):
        integrate_bundle(j, bundle)
    for i in range(0, len(basis.n), 384):
        block = data[:, i : i + 384]
        block[:] = dct(block, type=2, axis=0) / radial
    data[0] /= 2
    source, boundary = directory / "df.npy", directory / "df-traces.npz"
    with source.open("xb") as stream:
        np.save(stream, data)
    with boundary.open("xb") as stream:
        np.savez(stream, chi_U=trace, degrees=basis.n, orders=basis.m)
    for p in (source, boundary):
        record(p)
    with (directory / "df.json").open("x") as stream:
        json.dump(
            dict(
                scope=__doc__,
                geometry_sha256=cm["geometry_sha256"],
                rule=rule,
                bundles=wm["bundles"][-2:],
                columns=["w100", "w250", "rho100", "rho250"],
                degree=192,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            stream,
            indent=2,
            allow_nan=False,
        )
    print(directory / "df.json", flush=True)


def compare(folder, history, caches, periodic_cache, output):
    """Separate work by conserved currents on one physical history."""
    pr = {}
    s, m = observed_history(folder, history, pr)
    gh = m["geometry_sha256"]

    def read(stem, keys=None, *, same_history=False):
        a, meta = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert meta["geometry_sha256"] == gh
        if same_history:
            assert meta["trajectory_sha256"] == m["sha256"]
        return a, meta

    _, V, _, dt = step_response_columns(s, m)
    J = V[np.r_[s["old_current_ids"], s["global_current_ids"]]]
    unit = 1e3 * m["units"]["magnetic_scale_T"] * m["units"]["reference_radius_m"] ** 2
    z, _ = read(
        "global-meridional-3x3-all-boundary-rates-k64-m80-fine",
        ["q9_required_normal", "q9_missing_normal", "degrees", "orders"],
        same_history=True,
    )
    normal = (z["q9_required_normal"] - z["q9_missing_normal"]).reshape(-1, len(dt))
    fw, fm = read("five-closed-circuits-field-weights-r36-q40", ["normal_flux", "orders"])
    paths = fm["bundles"][-2:]
    direct = s["all_paired_finite"][-2:]
    orig, _ = read("native-toroidal-twelve-thin-five-finite-on-saved-histories", ["k48-m48_flux"])
    sh, shmeta = read(
        "global-meridional-3x3-independent-SH-radial-current-flux-fine",
        ["toroidal_flux_by_degree"],
    )
    assert shmeta["bundles"][-2:] == paths
    fixed_tor = np.column_stack(
        (orig["k48-m48_flux"][-2:], sh["toroidal_flux_by_degree"][-2:].sum(1))
    )
    # Two separate period-one volume currents calibrate the toroidal
    # source/gradient pairing across all 157 physical field columns.
    pc, ref, _, ph = checkpoint_sum(periodic_cache)
    assert pc["geometry_sha256"] == gh
    pr.update(ph)
    modes = [ref["mutual"][:2], ref["self_work"][:2]]
    for name in ("local-8x32", "global-meridional-3x3"):
        tor, _ = read(name + "-native-shell-work-k48-m48", ["mutual"])
        modes.append(tor["mutual"][:, 103:105].T)
    control = np.column_stack(modes)
    rows, data = [], {"physical_remote_circuit": direct}
    surface = {}
    for q in ("q6", "q10"):
        arc, _ = read("two-closed-FAC-native-surface-" + q, same_history=True)
        wind, wm = read("closed-FAC-periodic-winding-sheet-" + q, same_history=True)
        assert wm["span"] == paths[0]["span"] == paths[1]["span"]
        electric = np.array(
            [arc[f"circuit{i}_electric_components"][j] for j in (1, 0) for i in (3, 4)]
        )
        bare = np.array(
            [arc[f"circuit{i}_lower_arc_native_correction"][j] for j in (1, 0) for i in (3, 4)]
        )
        sheet = np.stack([arc[f"circuit{i}_stream_native"] for i in (3, 4)])
        surface[q] = electric, bare, sheet, wind["winding"]
        data[q + "_bare_bound"] = np.array(
            [arc[f"circuit{i}_lower_arc_tail_bound"][j] for j in (1, 0) for i in (3, 4)]
        )
        data[q + "_stream_bound"] = np.stack(
            [arc[f"circuit{i}_native_tail_bound"] for i in (3, 4)]
        )
        data[q + "_winding_bound"] = wind["tail_bound"]
        data[q + "_winding"] = wind["winding"]
    for cache in caches:
        cfg, tor, gradient, net = integrated_flux(cache, pr)
        assert (
            cfg["geometry_sha256"] == gh and cfg["apex_average"] and cfg["bundles"][-2:] == paths
        )
        assert tor.shape == (4, len(J)) and control.shape == tor[2:].shape
        tag = "k" + str(cfg["rule"][0])
        control_error = tor[2:] - control
        t = unit * (np.vstack((tor[:2], fixed_tor)) @ J) * dt
        data[tag + "_periodic_control_difference"] = unit * (control_error @ J) * dt
        for rule in ("coarse", "fine"):
            p, pm = read(
                "two-closed-FAC-apex-marginal-poloidal-work-" + rule,
                [
                    "degrees",
                    "orders",
                    "source_normal",
                    "source_mutual",
                    "normal",
                    "zero_normal_mutual",
                ],
            )
            np.testing.assert_array_equal(p["degrees"], z["degrees"])
            np.testing.assert_array_equal(p["orders"], fw["orders"])
            _, C = split_normal_mass(p["degrees"], np.zeros((4, 4)), p["source_normal"])
            _, Cfield = split_normal_mass(p["degrees"], np.zeros((4, 4)), p["normal"])
            Fzero = unit * (p["source_mutual"].sum(0) @ J) * dt
            Fnormal = unit * (C @ normal) * dt
            fcheck = (
                unit
                * (
                    (p["zero_normal_mutual"] - p["source_mutual"]).sum(0) @ J
                    + (Cfield - C) @ normal
                )
                * dt
            )
            ncheck = unit * ((C[2:] - fw["normal_flux"][-2:].reshape(2, -1)) @ normal) * dt
            stem = tag + "_" + rule + "_"
            for key, val in dict(
                toroidal=t,
                zero_normal=Fzero,
                normal=Fnormal,
                field_minus_source=fcheck,
                original_normal_minus_direct=ncheck,
            ).items():
                data[stem + key] = val
            for q, (E, bare, sheet, winding) in surface.items():
                total = E + t + Fzero + Fnormal + bare
                marginal = total[:2]
                redistribution = direct - sheet - marginal
                calibration = total[2:] - direct
                key = stem + q + "_"
                for name, val in dict(
                    electric=E,
                    bare=bare,
                    original_recovered=total[2:],
                    original_discrepancy=calibration,
                    sheet=sheet,
                    apex_marginal=marginal,
                    zero_mean_longitude=marginal - winding,
                    apex_redistribution=redistribution,
                ).items():
                    data[key + name] = val
                rows.append(
                    dict(
                        toroidal_rule=cfg["rule"],
                        poloidal_rule=rule,
                        surface_rule=q,
                        half_second_mV=dict(
                            original=direct[:, 2].tolist(),
                            recovered_minus_original=calibration[:, 2].tolist(),
                            pure_sheet=sheet[:, 2].tolist(),
                            apex_marginal=marginal[:, 2].tolist(),
                            winding=float(winding[2]),
                            longitude_varying=(marginal[:, 2] - winding[2]).tolist(),
                            apex_redistribution=redistribution[:, 2].tolist(),
                            normal_calibration=ncheck[:, 2].tolist(),
                            field_minus_source=fcheck[:, 2].tolist(),
                        ),
                        toroidal_control_relative=(
                            np.linalg.norm(control_error, axis=1) / np.linalg.norm(control, axis=1)
                        ).tolist(),
                        shell_gradient_residual=gradient,
                        net_shell_current=net,
                    )
                )
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            trajectory_sha256=m["sha256"],
            bundles=paths,
            work_rows=["w100", "w250", "rho100 (control)", "rho250 (control)"],
            columns="Total steady; induced 0+, 0.5, 5, 20 s (mV); three induced intervals (mWb).",
            qualification="Redistribution is inferred by subtraction. Only the two original calibration circuits have independent direct flux here.",
            rows=rows,
            provenance=pr,
        ),
        source=__file__,
    )
    print(rows[-1]["half_second_mV"], flush=True)


def retained_phase_work(folder, history, cache, output, angular, longitudes):
    """Test the first eight Fourier pairs in each marginal current."""
    pr = {}
    s, m = observed_history(folder, history, pr)
    gh = m["geometry_sha256"]

    def read(stem, keys):
        a, meta = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert meta["geometry_sha256"] == gh
        return a, meta

    X, V, _, dt = step_response_columns(s, m)
    ids = np.r_[s["old_current_ids"], s["global_current_ids"]]
    unit = 1e3 * m["units"]["magnetic_scale_T"] * m["units"]["reference_radius_m"] ** 2
    z, zm = read(
        "global-meridional-3x3-all-boundary-rates-k64-m80-fine",
        ["q9_required_normal", "q9_missing_normal", "degrees", "orders"],
    )
    assert zm["trajectory_sha256"] == m["sha256"]
    normal = (z["q9_required_normal"] - z["q9_missing_normal"]).reshape(-1, len(dt))
    p, _ = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["degrees", "orders", "source_normal", "source_self", "source_mutual"],
    )
    np.testing.assert_array_equal(p["orders"], z["orders"])
    ell, az = p["degrees"], p["orders"]
    _, C = split_normal_mass(ell, np.zeros((16, 16)), p["source_normal"])
    cfg, base, _, ph = checkpoint_sum(cache)
    assert cfg["geometry_sha256"] == gh
    pr.update(ph)
    K, M = cfg["rule"][:2]
    tag = f"k{K}-m{M}"
    mag = [
        base["mutual"] + p["source_mutual"].sum(0),
        base["gradient_self"] + p["source_self"].sum(0),
    ]
    for prefix, stem in (
        ("local-8x32", "poloidal-energy-and-ribbon-flux-L192"),
        ("global-meridional-3x3", "poloidal-work"),
    ):
        t, _ = read(prefix + "-native-shell-work-" + tag, ["mutual"])
        pp, _ = read(prefix + "-" + stem + "-fine", ["zero_normal_mutual"])
        mag.append((t["mutual"] + pp["zero_normal_mutual"].sum(0))[:, 103:119].T)
    flux = unit * (np.column_stack(mag) @ V[ids] + C @ normal) * dt
    _, fw = read("five-closed-circuits-field-weights-r36-q40", [])
    modes = np.arange(1, 9)
    weights = []
    for g in fw["bundles"][-2:]:
        (vv, G, _), (_, ends, _) = ClosedRibbonBundle(**g).longitude_rule(48)
        phase = vv[:, None] * modes
        cs = np.stack((np.cos(phase), np.sin(phase)), axis=-1)
        alpha = ends @ cs.reshape(len(vv), -1) / np.pi
        by_parts = (
            G @ ((cs[:, :, ::-1] * np.array([1, -1])) * modes[None, :, None]).reshape(len(vv), -1)
        ) / np.pi
        np.testing.assert_allclose(alpha, by_parts, rtol=1e-12, atol=1e-14)
        weights.append(alpha)
    weights = np.array(weights)
    bpar, _ = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    phi = free_boundary_scalars(s, m, ell, az, X, bpar)[0]
    data = dict(fourier_weights=weights, flux=flux)
    for q, rule in ((5, "coarse"), (9, "fine")):
        old, _ = read(
            "longitude-closed-boundary-electric-work-" + rule, ["new_test_old", "new_test_new"]
        )
        hp, _ = read(f"longitude-L192-lower-physical-work-q{q}", ["current_test_harmonic_T"])
        electric = [old["new_test_old"], old["new_test_new"]]
        for file in (
            f"local-8x32-lower-electric-work-L192-q{q}",
            f"global-meridional-3x3-lower-electric-work-q{q}",
        ):
            b, _ = read(file, ["old_test_new"])
            electric.append(b["old_test_new"][103:119])
        E = (
            unit
            * (
                np.column_stack(electric) @ X[ids]
                + hp["current_test_harmonic_T"][:, 103:119].T @ phi
            )
            * dt
        )
        data[f"q{q}_resolved_phase_work"] = E + flux
        data[f"q{q}_resolved_weighted_work"] = weights @ (E + flux)
    # The bare native correction, including its unresolved bound, is
    # measured on the two weighted arcs, not assumed to vanish on
    # low Fourier orders of the field-line (not geographic) longitude.
    scalar, bm = read(
        "global-meridional-3x3-native-lower-scalar-for-stream-work-L640",
        ["native_minus_represented_scalar", "scalar_unresolved_L2"],
    )
    assert bm["rows"][0]["trajectory"] == m["sha256"]
    ref = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = ref.read_bytes()
    pr[str(ref)] = hashlib.sha256(raw).hexdigest()
    geom = Path(json.loads(raw)["geometry"])
    with geom.open("rb") as f:
        pr[str(geom)] = hashlib.file_digest(f, "sha256").hexdigest()
    assert pr[str(geom)] == gh
    geo = load_tube_geometry(geom)
    basis = SHBasis(bm["degree"], bm["degree"], legendre_method="scipy")
    ll = np.asarray(basis.n)
    lon = np.arange(longitudes) * 2 * np.pi / longitudes
    phase = lon[:, None] * modes
    arcs = (
        np.stack((np.sin(phase) / modes, -np.cos(phase) / modes), axis=-1).reshape(len(lon), -1)
        @ weights.T
    )
    aa, wa = panels(np.linspace(0, np.pi / 2, 17), angular)
    pts, lines = [], []
    power = np.zeros(2)
    for indices in np.array_split(np.arange(len(aa)), (len(aa) + 5) // 6):
        a, v = np.broadcast_arrays(aa[indices, None], lon)
        labels = np.column_stack((a.ravel(), v.ravel(), np.ones(a.size)))
        x, jac = tube_jacobian(geo["closed"], labels)
        t = np.sin(a[:, 0]) ** 2
        w = 30 * (t * (1 - t)) ** 2 * np.sin(2 * a[:, 0])
        dv = (wa[indices, None] * np.full((1, len(lon)), 2 * np.pi / longitudes)).ravel()
        value = (w[:, None, None] * arcs[None, :, :]).reshape(-1, 2) * dv[:, None]
        for leg, sign in ((0, -1), (1, 1)):
            pt = x[:, leg]
            n = pt / np.linalg.norm(pt, axis=1)[:, None]
            xv = jac[:, 1, leg]
            tang = xv - np.einsum("pc,pc->p", xv, n)[:, None] * n
            dl = sign * tang[:, :, None] * value[:, None, :]
            area = np.linalg.norm(np.cross(jac[:, 0, leg], xv), axis=1)
            pts.append(pt)
            lines.append(dl)
            power += INNER**2 * np.einsum("pcj,pcj,p->j", dl, dl, 1 / (dv * area))
    dual = source_pairings(
        np.concatenate(pts), basis, np.concatenate(lines), vector=True, method="ducc"
    )
    native = (dual[1].T / (2 * ll + 1)) @ scalar["native_minus_represented_scalar"]
    within = ll <= 192
    remaining = power - np.einsum(
        "chj,h,chj->j",
        dual[:, within],
        (2 * ll[within] + 1) / (4 * np.pi * ll[within] * (ll[within] + 1)),
        dual[:, within],
    )
    if np.any(remaining < 0):
        raise ArithmeticError("Negative unresolved periodic-arc power.")
    bound = 0.5 * np.sqrt(remaining[:, None]) * scalar["scalar_unresolved_L2"]
    measured = data["q9_resolved_weighted_work"] + native
    data.update(low_order_work=measured, bare_correction=native, bare_bound=bound)
    write_packet(
        output,
        data,
        dict(
            geometry_sha256=gh,
            trajectory_sha256=m["sha256"],
            scope="Independent physical work of retained m=1..8 Fourier tests on the actual history.",
            native_shell_rule=cfg["rule"],
            native_arc_rule=[angular, longitudes],
            half_second_mV=measured[:, 2].tolist(),
            lower_tail_bound_mV=bound[:, 2].tolist(),
            provenance=pr,
        ),
        source=__file__,
    )
    print("m=1..8 physical work at 0.5 s:", measured[:, 2], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sources")
    s.add_argument("folder", type=Path)
    s.add_argument("directory", type=Path)
    s.add_argument(
        "--rule",
        type=int,
        nargs=4,
        required=True,
        metavar=("RADII", "BETA_PANELS", "BETA_ORDER", "ARC_ORDER"),
    )
    c = sub.add_parser("compare")
    for k in ("folder", "history", "periodic_cache", "output"):
        c.add_argument(k, type=Path)
    c.add_argument("--shell-caches", nargs="+", type=Path, required=True)
    retained = sub.add_parser("retained")
    for k in ("folder", "history", "cache", "output"):
        retained.add_argument(k, type=Path)
    retained.add_argument(
        "--rule", nargs=2, type=int, required=True, metavar=("APEX", "LONGITUDES")
    )
    args = p.parse_args()
    if args.command == "sources":
        source_fields(args.folder, args.directory, *args.rule)
    elif args.command == "compare":
        compare(args.folder, args.history, args.shell_caches, args.periodic_cache, args.output)
    else:
        retained_phase_work(args.folder, args.history, args.cache, args.output, *args.rule)
