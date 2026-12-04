"""Independently test the full-circle FAC solves on finite IGRF ribbons.

Use geographic shell Poisson and radial Dirichlet Green fields, not the
magnetic work matrix. Closed circuits have zero applied voltage at the
gradient switch; on upper-connected ones add the actual signed electric
voltage. Keep all drive columns, not only a previously selected example.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from closed_current_completion import trial_modes
from closed_exchange_currents import ClosedExchangeCurrents, closed_test_density
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import meridional_transport
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_closed_flux import poloidal_weights, toroidal_weights
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from open_cap_observer import footprints, harmonic_flux_weights
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scipy.linalg import cholesky
from scripts.tools.closed_circuit_work import finite_perimeter_moments
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def source_accuracy(folder, output, *, crossed=False):
    """Compare the same 64 physical FACs on four tilted IGRF shells."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    path = Path(__file__).with_name("closed_exchange_currents.py")
    pr[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    c = ClosedExchangeCurrents()
    h = SHBasis(144, 144, legendre_method="scipy")
    ell = np.asarray(h.n)
    radii = INNER + (OUTER - INNER) * np.array([0.12, 0.43, 0.74, 0.94])
    rules = ((8, 24, 1), (14, 40, 1), (18, 48, 1))
    if crossed:
        # Change only one quadrature direction or split the turn.
        # All panels cover exactly the same closed field lines.
        rules = (
            (8, 24, 1),
            (8, 40, 1),
            (14, 24, 1),
            (8, 24, 2),
            (8, 24, 4),
            (14, 40, 1),
            (18, 48, 2),
        )
    degrees = [72, 144]
    shape = (len(radii), len(degrees), 2, len(c.labels), len(c.labels))
    field, delta = np.empty(shape), np.empty((len(rules) - 1, *shape))
    for i, r in enumerate(radii):
        moments = [
            c.shell_moments(geo, h, r, q, v, ("radial", "df"), turn_panels=n) for q, v, n in rules
        ]
        for j, degree in enumerate(degrees):
            keep = ell <= degree
            for k in (0, 1):
                # Parseval norm of the radial field, or of its DF
                # tangential part. The saved DF moments include d.
                weight = 4 * np.pi / (2 * ell[keep] + 1)
                if k:
                    weight *= ell[keep] * (ell[keep] + 1) / (OUTER - r)
                X = [np.sqrt(weight[:, None]) * m[k][keep] for m in moments]
                field[i, j, k] = X[-1].T @ X[-1]
                for z, coarse in enumerate(X[:-1]):
                    diff = coarse - X[-1]
                    delta[z, i, j, k] = diff.T @ diff
    relative = np.sqrt(
        np.diagonal(delta, axis1=-2, axis2=-1) / np.diagonal(field, axis1=-2, axis2=-1)
    )
    write_packet(
        output,
        dict(source_gram=field, error_gram=delta, labels=c.labels),
        dict(
            scope=source_accuracy.__doc__,
            geometry_sha256=gh,
            components=["radial", "tangential DF"],
            radii=radii.tolist(),
            degrees=degrees,
            source_rules=rules,
            rule_axes=[
                "order in turning angle",
                "order per longitude sector",
                "panels in turning angle",
            ],
            maximum_relative_per_source=relative.max(axis=-1).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def ribbon_weights(geo, training, part, packet):
    """Construct geographic flux functionals on the fixed circuits."""
    if part in ("poloidal", "toroidal"):
        # One represented control, four held-out circuits and two
        # independent 500 km circuits. None defines a new source site.
        _, old = packet("closed-global-5x5-nested-switch")
        _, widths = packet("closed-switch-footprints-250-500-poloidal")
        paths = old["closed_bundles"] + widths["bundles"][-2:]
        probes = [ClosedRibbonBundle(**p) for p in paths]
        degrees = [72, 144]
        h = SHBasis(degrees[-1], degrees[-1], legendre_method="scipy")
        ell = np.asarray(h.n)
        if part == "poloidal":
            radii, functional = [], []
            for b in probes:
                r, moments = finite_perimeter_moments(geo, b, h, 36, 40)
                radii.append(r)
                functional.append(-r[:, None] * moments[:, 1] / (ell * (ell + 1)))
            rr, rows = poloidal_weights(ell, radii, functional, 80)
            weights = ((r, None, P) for r, P in zip(rr, rows, strict=True))
        else:
            edges = [u for b in (*training[:5], *probes) for u in (b.apex - b.du, b.apex + b.du)]
            rr, dr = gap_shell_quadrature(80, apex_edges=edges, min_panel_order=8)
            weights = (
                (r, toroidal_weights(geo, h, r, w, probes, 40), None)
                for r, w in zip(rr, dr, strict=True)
                if r < max(b.apex + b.du for b in probes)
            )
    else:
        _, m = packet(f"cap-band1-tensor5-{part}-higher-q80")
        paths = m["paths"]
        _, radial, _, _, panel, path_order = m["rule"]
        degrees = [144, 176]
        h = SHBasis(degrees[-1], degrees[-1], legendre_method="scipy")
        ell = np.asarray(h.n)
        nodes, _ = footprints(
            geo, paths, m["width_km"], m["units"]["reference_radius_m"], path_order
        )
        edges = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
        rr, dr = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
        weights = harmonic_flux_weights(geo, nodes[len(paths) :], h, radial, rr, dr)
    return paths, degrees, h, rr, weights


def observe(folder, output, part, *, inherited=False):
    """Measure the new fields without using their work equations."""
    pr = {}
    geo, _, training, gh = physical_current_sources(folder, pr)

    def packet(stem, keys=()):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    for path in (
        Path(__file__).with_name("closed_exchange_currents.py"),
        Path("scripts/tools/closed_circuit_work.py"),
        Path(__file__).with_name("regular_cap_weak_faraday.py"),
    ):
        pr[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    paths, degrees, h, rr, weights = ribbon_weights(geo, training, part, packet)
    ell = np.asarray(h.n)
    cur = ClosedExchangeCurrents()
    source_rules = ((8, 24), (14, 40))
    labels = cur.labels
    if inherited:
        ext, _, controls = trial_modes()
        ext = ext[len(controls) :]
        a, _ = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["rate"])
        start = len(a["rate"][-1])
        labels = np.r_[88:173, start : start + len(ext)]
        source_rules = ((12, 352, 1), (16, 352, 2))
    F = np.zeros((len(source_rules), len(degrees) * len(paths), len(labels)))
    for i, (r, T, P) in enumerate(weights):
        T, P = (
            None
            if a is None
            else np.column_stack([a * (ell <= degree)[:, None] for degree in degrees])
            for a in (T, P)
        )
        for f, rule in zip(F, source_rules, strict=True):
            if inherited:
                q, nv, panels = rule
                beta, bw = closed_meridian_rule(r, q, turn_panels=panels)
                b = np.repeat(beta, nv)
                v = np.tile(2 * np.pi * np.arange(nv) / nv, len(beta))
                u = r + (OUTER - r) * np.sin(b) ** 2
                fac = np.column_stack(
                    (distributed_closed_fac(u, v), meridional_transport(u, v, 5, 5)[1][:, ext])
                )
                test = closed_test_density(geo, h, r, b, v, T, P)
                f += test.T @ ((np.repeat(bw, nv) * (2 * np.pi / nv))[:, None] * fac)
            else:
                f += cur.flux_work(geo, h, r, T, P, *rule)
        if i % 24 == 0:
            print("Exchange current observer", part, i + 1, "/", len(rr), flush=True)
    write_packet(
        output,
        dict(flux=F.reshape(len(source_rules), len(degrees), len(paths), -1), labels=labels),
        dict(
            scope=__doc__,
            component=part,
            geometry_sha256=gh,
            paths=paths,
            degrees=degrees,
            source_rules=source_rules,
            sources="earlier 85 + 38 closed FACs" if inherited else "64 full-circle closed FACs",
            provenance=pr,
        ),
        source=__file__,
    )


def inherited_closed_flux(packet, part, degrees, paths, labels, gh):
    """Rebuild the inherited seven circuit rows at each field degree."""
    wide, wm = packet("closed-500km-flux-" + part, ["flux"])
    assert (
        gh == wm["geometry_sha256"] and paths[5:] == wm["bundles"][2:] and degrees == wm["degrees"]
    )
    rows = []
    for j, degree in enumerate(degrees):
        p, pm = packet(f"cap-trace-closed-{part}-L{degree}-r80", ["flux"])
        ext, em = packet(f"closed-global-5x5-closed-L{degree}", [part, "controls", "labels"])
        assert gh == pm["geometry_sha256"] == em["geometry_sha256"]
        assert paths[:5] == pm["bundles"] == em["bundles"]
        nc = len(ext["controls"])
        np.testing.assert_array_equal(ext["labels"][nc:], labels)
        rows.append(
            np.vstack((np.column_stack((p["flux"], ext[part][:, nc:])), wide["flux"][j, 2:]))
        )
    return np.array(rows)


def inherited_upper_flux(packet, group, degrees, paths, inherited, labels, gh):
    """Rebuild the two geographic cutoffs and the applied voltage."""
    parent, bm = packet(
        "closed-global-5x5-observer-" + group, ["parent_flux", "added_flux", "electric", "labels"]
    )
    low, lm = packet("cap-trace-observer-" + group + "-higher", ["flux"])
    old83, om = packet("cap-trace-native-flux-" + group, ["flux"])
    assert all(m["geometry_sha256"] == gh and m["paths"] == paths for m in (bm, lm, om))
    assert (
        lm["surface_and_radial_rule"][0] == om["rule"][0] == degrees[0]
        and degrees[-1] == bm["degree"]
    )
    np.testing.assert_array_equal(labels, parent["labels"])
    lower = low["flux"][-1].copy()
    lower[:, :83] = old83["flux"][-1]
    lower = np.column_stack((lower, inherited["flux"][0, 0, :, 85:]))
    return np.stack(
        (lower, np.column_stack((parent["parent_flux"], parent["added_flux"])))
    ), parent["electric"]


def compare(folder, output, *, closed):
    """Measure the signed Faraday defect on each genuine re-solve."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    sol, sm = packet("closed-exchange-switch", ["rate", "labels", "closed_flux_rate_V"])
    unit = sm["voltage_unit"]
    gh = sm["geometry_sha256"]
    gram, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    fix, fm = packet("closed-global-5x5-fixed-drives", ["drive"])
    assert gh == gm["geometry_sha256"] == fm["geometry_sha256"]
    L = cholesky(gram["physical_drive_gram"], lower=True)
    rates = sol["rate"]
    data, report = {}, {}
    if closed:
        components = []
        observers = []
        old_replay, old_refinement = [], []
        for part in ("poloidal", "toroidal"):
            new, m = packet("closed-exchange-observer-" + part, ["flux", "labels"])
            assert gh == m["geometry_sha256"]
            labels = sol["labels"][sol["labels"][:, 0] == 1, 1:]
            np.testing.assert_array_equal(labels, new["labels"])
            base = inherited_closed_flux(
                packet,
                part,
                m["degrees"],
                m["paths"],
                sol["labels"][sol["labels"][:, 0] == 0, 1:],
                gh,
            )
            earlier, qm = packet("closed-exchange-old-observer-" + part, ["flux", "labels"])
            assert (
                qm["geometry_sha256"] == gh
                and qm["paths"] == m["paths"]
                and qm["degrees"] == m["degrees"]
            )
            raw = earlier["labels"]
            # Keep a replay on the older rule before replacing its
            # source columns. This distinguishes refinements from a
            # different perimeter, orientation or coefficient order.
            for bank, change in (
                (old_replay, earlier["flux"][0] - base[..., raw]),
                (old_refinement, earlier["flux"][1] - earlier["flux"][0]),
            ):
                bank.append(
                    unit * np.einsum("lpc,scd->slpd", change, rates[:, raw], optimize=True)
                )
            base[..., raw] = earlier["flux"][1]
            F = np.concatenate(
                (np.broadcast_to(base, new["flux"].shape[:-1] + (base.shape[-1],)), new["flux"]),
                axis=-1,
            )
            components.append(unit * np.einsum("qlpc,scd->sqlpd", F, rates, optimize=True))
            observers.append(F[-1, -1])
        V = sum(components)
        Z = unit_drive_operator(V, L)
        _, old = packet("closed-switch-footprints-250-500", [])
        assert old["geometry_sha256"] == gh
        # Reproduce both earlier solves on the broad, unfitted paths.
        ref = np.array(old["per_loop_max_V"])[[0, -1], :, 2:]
        replay, refinement = sum(old_replay), sum(old_refinement)
        original = unit_drive_operator(V[:, -1] - replay - refinement, L)
        np.testing.assert_allclose(
            np.linalg.norm(original[:2, :, 5:], axis=-1), ref, rtol=4e-6, atol=2e-5
        )
        native = unit_drive_operator(sol["closed_flux_rate_V"], L)
        data.update(
            poloidal_V=components[0],
            toroidal_V=components[1],
            residual_V=V,
            observer_flux=sum(observers),
            inherited_source_change_V=refinement,
            inherited_replay_change_V=replay,
        )
        report.update(
            paths=m["paths"],
            degrees=m["degrees"],
            source_rules=m["source_rules"],
            inherited_source_rules=qm["source_rules"],
            signed_inherited_source_change_max_V=np.linalg.norm(
                unit_drive_operator(refinement[:, -1], L), axis=-1
            ).tolist(),
            signed_inherited_replay_change_max_V=np.linalg.norm(
                unit_drive_operator(replay[:, -1], L), axis=-1
            ).tolist(),
            per_loop_max_V=np.linalg.norm(Z[:, -1, -1], axis=-1).tolist(),
            held_four_max_rms_V=(
                np.linalg.svd(Z[:, -1, -1, 1:5], compute_uv=False)[..., 0] / 2
            ).tolist(),
            broad_pair_max_rms_V=(
                np.linalg.svd(Z[:, -1, -1, 5:], compute_uv=False)[..., 0] / np.sqrt(2)
            ).tolist(),
            signed_observer_change_max_V=np.linalg.norm(
                Z[:, -1, 1] - Z[:, -1, 0], axis=-1
            ).tolist(),
            signed_new_source_change_max_V=np.linalg.norm(
                Z[:, 1, -1] - Z[:, 0, -1], axis=-1
            ).tolist(),
            native_vs_independent_max_V=np.linalg.norm(
                Z[:, -1, -1, :5] - native, axis=-1
            ).tolist(),
            fixed_drive_V=(V[:, -1, -1] @ fix["drive"]).tolist(),
        )
    else:
        electric, source, paths, observers = [], [], [], []
        inherited_change, replay = [], []
        for group in ("original", "new", "fresh"):
            x, m = packet("closed-exchange-observer-" + group, ["flux", "labels"])
            assert gh == m["geometry_sha256"]
            np.testing.assert_array_equal(sol["labels"][sol["labels"][:, 0] == 1, 1:], x["labels"])
            inherited, im = packet("closed-exchange-old-observer-" + group, ["flux", "labels"])
            assert im["geometry_sha256"] == gh and im["paths"] == m["paths"]
            raw = inherited["labels"]
            base, E_group = inherited_upper_flux(
                packet,
                group,
                m["degrees"],
                m["paths"],
                inherited,
                sol["labels"][sol["labels"][:, 0] == 0, 1:],
                gh,
            )
            for bank, change in (
                (inherited_change, inherited["flux"][1, -1] - inherited["flux"][0, -1]),
                (replay, inherited["flux"][0, -1] - base[-1, :, :][:, raw]),
            ):
                bank.append(unit * (change @ rates[:, raw]))
            base[..., raw] = inherited["flux"][1]
            observers.append(np.column_stack((base[-1], x["flux"][-1, -1])))
            v = unit * np.einsum(
                "qlpc,scd->sqlpd",
                np.concatenate(
                    (np.broadcast_to(base, (len(x["flux"]), *base.shape)), x["flux"]), axis=-1
                ),
                rates,
                optimize=True,
            )
            source.append(v)
            electric.append(unit * E_group)
            paths.extend(m["paths"])
        E = np.vstack(electric)
        all_r = E + np.concatenate(source, axis=3)
        R = all_r[:, :, -1]
        delta = np.concatenate(inherited_change, axis=1)
        old_replay = np.concatenate(replay, axis=1)
        Z = unit_drive_operator(R, L)
        E0 = unit_drive_operator(E, L)

        def maximum(x):
            return np.linalg.svd(x.reshape(*x.shape[:-2], 5, 8, x.shape[-1]), compute_uv=False)[
                ..., 0
            ]

        ratio = maximum(Z) / maximum(E0)
        prev, pm = packet("closed-global-5x5-forty-cap-check", ["residual_V"])
        assert pm["geometry_sha256"] == gh
        np.testing.assert_allclose(
            (R[:, -1] - delta - old_replay)[:2], prev["residual_V"][[0, -1]], rtol=2e-7, atol=2e-7
        )
        data.update(
            residual_V=R,
            residual_by_degree_V=all_r[:, -1],
            inherited_source_change_V=delta,
            inherited_replay_change_V=old_replay,
            applied_V=E,
            observer_flux=np.vstack(observers),
        )
        report.update(
            paths=paths,
            groups=pm["groups"],
            degree=m["degrees"][-1],
            source_rules=m["source_rules"],
            inherited_source_rules=im["source_rules"],
            maximum_defect_over_maximum_applied=ratio[:, -1].tolist(),
            defect_over_applied_by_degree=(
                maximum(unit_drive_operator(all_r[:, -1], L)) / maximum(E0)
            ).tolist(),
            source_change_over_applied=(maximum(Z[:, 1] - Z[:, 0]) / maximum(E0)).tolist(),
            inherited_change_over_applied=(
                maximum(unit_drive_operator(delta, L)) / maximum(E0)
            ).tolist(),
            signed_observer_change_over_applied=(
                maximum(unit_drive_operator(all_r[:, -1, 1] - all_r[:, -1, 0], L)) / maximum(E0)
            ).tolist(),
        )
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            spaces=[r["space"] for r in sm["results"]],
            fixed_drives=fm["drives"],
            provenance=pr,
            **report,
        ),
        source=__file__,
    )


def field_convergence(folder, output, *, cross_shell=False):
    """Vary the magnetic discretization with identical observations."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    gram, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(gram["physical_drive_gram"], lower=True)
    closed, cm = packet("closed-exchange-closed-check", ["observer_flux", "residual_V"])
    opened, om = packet("closed-exchange-cap-check", ["observer_flux", "residual_V", "applied_V"])
    gh = gm["geometry_sha256"]
    assert gh == om["geometry_sha256"] == cm["geometry_sha256"]
    C, U = [], []
    degrees = (48, 60, 72)
    for degree in degrees:
        stem = "closed-exchange-switch-Tfine" if cross_shell else "closed-exchange-switch"
        a, m = packet(stem + (f"-L{degree}" if degree != 72 else ""), ["rate"])
        assert m["geometry_sha256"] == gh and m["poloidal_degree"] == degree
        assert [r["space"] for r in m["results"]] == cm["spaces"] == om["spaces"]
        C.append(m["voltage_unit"] * (closed["observer_flux"] @ a["rate"]))
        U.append(opened["applied_V"] + m["voltage_unit"] * (opened["observer_flux"] @ a["rate"]))
    if not cross_shell:
        np.testing.assert_allclose(C[-1], closed["residual_V"][:, -1, -1], rtol=2e-8, atol=3e-8)
        np.testing.assert_allclose(U[-1], opened["residual_V"][:, -1], rtol=2e-8, atol=3e-8)
    Z = unit_drive_operator(np.array(C), L)
    A = unit_drive_operator(opened["applied_V"], L).reshape(5, 8, -1)
    R = unit_drive_operator(np.array(U), L)
    groups = (
        np.linalg.svd(R.reshape(*R.shape[:2], 5, 8, -1), compute_uv=False)[..., 0]
        / np.linalg.svd(A, compute_uv=False)[:, 0]
    )
    crossed = {}
    if cross_shell:
        other, meta = packet(
            "closed-exchange-field-convergence", ["closed_V", "upper_connected_V"]
        )
        assert meta["geometry_sha256"] == gh and meta["spaces"] == cm["spaces"]
        assert list(degrees) == meta["solve_degrees"]
        fine = unit_drive_operator(other["closed_V"], L)
        delta = fine - Z
        open_delta = unit_drive_operator(other["upper_connected_V"], L) - R
        crossed = dict(
            toroidal_rule_in_this_packet=m["toroidal_rule"],
            shell_change_per_loop_V=np.linalg.norm(delta, axis=-1).tolist(),
            simultaneous_coarse_to_fine_per_loop_V=np.linalg.norm(
                fine[-1] - Z[0], axis=-1
            ).tolist(),
            field_shell_interaction_per_loop_V=np.linalg.norm(
                delta[-1] - delta[0], axis=-1
            ).tolist(),
            shell_change_upper_group_over_applied=(
                np.linalg.svd(open_delta.reshape(*R.shape[:2], 5, 8, -1), compute_uv=False)[..., 0]
                / np.linalg.svd(A, compute_uv=False)[:, 0]
            ).tolist(),
        )
    write_packet(
        output,
        dict(closed_V=np.array(C), upper_connected_V=np.array(U)),
        dict(
            scope=field_convergence.__doc__,
            geometry_sha256=gh,
            solve_degrees=degrees,
            independent_observation_degrees={
                "closed": cm["degrees"][-1],
                "upper_connected": om["degree"],
            },
            spaces=cm["spaces"],
            closed_paths=cm["paths"],
            upper_groups=om["groups"],
            closed_per_loop_max_V=np.linalg.norm(Z, axis=-1).tolist(),
            held_four_max_rms_V=(
                np.linalg.svd(Z[:, :, 1:5], compute_uv=False)[..., 0] / 2
            ).tolist(),
            signed_step_change_per_loop_max_V=np.linalg.norm(np.diff(Z, axis=0), axis=-1).tolist(),
            upper_defect_over_applied=groups.tolist(),
            **crossed,
            provenance=pr,
        ),
        source=__file__,
    )


def figure(folder, output):
    """Show measured Faraday volts separately from source coverage."""
    import matplotlib.pyplot as plt

    pr = {}
    _, cir = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, cov = read_arrays(folder / "closed-exchange-directional-coverage-20261125.npz", pr, keys=[])
    assert cir["geometry_sha256"] == cov["geometry_sha256"] and cir["paths"] == cov["paths"]
    names = [
        "tensor",
        "transfer",
        "redistribute-2",
        "redistribute-4",
        "redistribute-6",
        "redistribute-all",
        "combined",
    ]
    rows = [cir["spaces"].index(s) for s in names]
    vals = np.array(cir["per_loop_max_V"])[rows]
    y = np.arange(len(rows))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    ax.plot(vals[:, 5], y, "o", color="#176858", label="0.7 rad")
    ax.plot(vals[:, 6], y, "D", color="#a54c25", label="4.6 rad")
    ax.set_yticks(
        y,
        [
            "Previous (1,978)",
            "Transfer (+16)",
            "Low apex (+16)",
            "Middle apex (+16)",
            "High apex (+16)",
            "All apex (+48)",
            "Transfer + all apex (+64)",
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_title("A  Unforced 500 km circuits", loc="left")
    ax.set_xlabel("Maximum Faraday defect (V)")
    ax.legend(
        title="Apex longitude",
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.40, 1.0),
        frameon=False,
    )
    orders = np.array(cov["fourier_orders"])
    fraction = 100 * np.array(cov["longitude_fourier_fraction"])
    for ix, marker, color, label in ((6, "D", "#a54c25", "500 km"), (4, "s", "#48536f", "250 km")):
        bx.plot(orders, fraction[:, ix], marker=marker, color=color, label=label)
    bx.set(
        title="B  Remote circuit's prescribed FAC",
        xlabel="Longitude Fourier order",
        ylabel="Angular profile captured (squared norm, %)",
        ylim=(0, 104),
    )
    bx.set_xticks([8, 16, 32, 48, 64, 80])
    bx.legend(title="Footprint width", loc="lower right", fontsize=8)
    for a in (ax, bx):
        a.grid(axis="x" if a is ax else "y", alpha=0.22)
        a.set_axisbelow(True)
    path = output.with_suffix(".png")
    with path.open("wb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "task",
        choices=(
            "poloidal",
            "toroidal",
            "original",
            "new",
            "fresh",
            "check-closed",
            "check-cap",
            "source-accuracy",
            "source-splits",
            "field-convergence",
            "field-shell-convergence",
            "figure",
        ),
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--inherited",
        action="store_true",
        help="refine the earlier 123 distributed closed FACs instead",
    )
    a = p.parse_args()
    if a.task == "figure":
        figure(a.folder, a.output)
    elif a.task in ("field-convergence", "field-shell-convergence"):
        field_convergence(a.folder, a.output, cross_shell=a.task == "field-shell-convergence")
    elif a.task.startswith("check-"):
        compare(a.folder, a.output, closed=a.task == "check-closed")
    elif a.task.startswith("source-"):
        source_accuracy(a.folder, a.output, crossed=a.task == "source-splits")
    else:
        observe(a.folder, a.output, a.task, inherited=a.inherited)
