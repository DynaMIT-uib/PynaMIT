"""Independent geographic Faraday observers for periodic closed FACs.

Integrate the physical source on the traced legs. Its periodic phases
give Fourier moments of the test field in *apex* longitude, not a new
spherical-harmonic cutoff. No native shell potentials, magnetic mass
matrix or numerical switch rates are needed to construct these rows.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_current_completion import trial_modes
from closed_exchange_currents import closed_test_density
from closed_exchange_observation import inherited_closed_flux, inherited_upper_flux, ribbon_weights
from closed_footprint_voltage import (
    distributed_footprint_work,
    footprint_weights,
    observation_endpoints,
)
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import longitude_transport, spline_meridional_transport
from extend_longitude_potentials import write_packet
from grazing_current_observation import grouped_flux, mapped_flux_rows
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from periodic_current_work import control_endpoints, periodic_apex_edges, periodic_labels
from regular_cap_enrichment import regular_cap_modes
from regular_cap_weak_faraday import closed_meridian_rule
from scipy.linalg import cholesky
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, perimeter_harmonics
from scripts.tools.observe_coupled_fields import OUTER, read_arrays


def periodic_flux_work(geo, h, r, T, P, order, q, nv, panels, *, apex_edges=None):
    """Pair the geographic test field with every closed source."""
    if 2 * order >= nv:
        raise ValueError("The longitude quadrature must distinguish both phases of every source.")
    beta, bw = closed_meridian_rule(r, q, turn_panels=panels, apex_edges=apex_edges)
    v = np.tile(2 * np.pi * np.arange(nv) / nv, len(beta))
    field = closed_test_density(geo, h, r, np.repeat(beta, nv), v, T, P)
    coeff = np.fft.rfft(field.reshape(len(beta), nv, -1), axis=1)[:, : order + 1]
    phase = np.empty((len(beta), 2 * order + 1, field.shape[-1]))
    phase[:, 0], phase[:, 1::2], phase[:, 2::2] = (
        coeff[:, 0].real,
        coeff[:, 1:].real,
        -coeff[:, 1:].imag,
    )
    u = r + (OUTER - r) * np.sin(beta) ** 2
    w = longitude_transport(u, 0, 1)[1][:, :1]
    apex = spline_meridional_transport(u, 0, 8 if apex_edges is None else apex_edges, 0)[1]
    radial = (bw * (2 * np.pi / nv))[:, None] * np.column_stack((w, apex))
    work = np.einsum("bp,bmf->fpm", radial, phase, optimize=True)
    # No m=0 longitude transfer; keep the mean of each redistribution.
    return work.reshape(len(work), -1)[:, 1:]


def physical_flux(
    geo,
    h,
    r,
    T,
    P,
    mapped,
    training,
    local,
    modes,
    angular,
    nv,
    turn,
    *,
    order=48,
    apex_edges=None,
    periodic=None,
):
    """Pair a magnetic test field with every physical current."""
    main, regular = mapped_flux_rows(geo, h, r, T, P, mapped, nv)
    ell = np.asarray(h.n)
    area = r * r * 4 * np.pi / (2 * ell + 1)
    compact = np.zeros((2, len(ell), 5))
    for k, path in enumerate(training[:5]):
        for x, dl, _ in path.shell_crossings(geo, r, angular):
            compact[:, :, k] += perimeter_harmonics(x, dl, None, h)[0][[0, 2]]
    test = np.zeros((main.shape[0], 5))
    if T is not None:
        test += T.T @ (compact[0] / area[:, None])
    if P is not None:
        test += P.T @ (compact[1] / (area * ell * (ell + 1))[:, None])
    smooth = distributed_footprint_work(geo, h, r, T, P, modes, order=turn, nv=nv)
    if periodic is None:
        periodic = periodic_flux_work(geo, h, r, T, P, order, turn, nv, 2, apex_edges=apex_edges)
    return np.column_stack(
        (main, test, smooth[:, :85], regular, local(h, r, T, P), smooth[:, 85:], periodic)
    )


def observe_tail(folder, output, component, paths, *, refine_ends=False):
    """Observe disjoint geographic bands, retaining signed flux rows."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    _, m = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert m["geometry_sha256"] == units["geometry_sha256"] == gh
    bundles = [ClosedRibbonBundle(**p) for p in m["paths"]]
    pairs = observation_endpoints(geo, bundles, units["units"]["reference_radius_m"] / 1e3)[paths]
    fresh = min(paths) >= 10
    if not fresh and max(paths) >= 10:
        raise ValueError(
            "Measure new full-spectrum footprints separately from existing tail bands."
        )
    bands = ([[1, 144]] if fresh else []) + [[145, 176], [177, 208]]
    h = SHBasis(208, 208, min_degree=bands[0][0], legendre_method="scipy")
    ell = np.asarray(h.n)
    radial, path_order = 96, 48
    rr, weights = footprint_weights(geo, training, h, pairs, component, radial, path_order)
    apex, order = periodic_apex_edges(refine_ends), 64 if refine_ends else 48
    labels = periodic_labels(order, apex)
    # On an unchanged geographic observation, retain the exact measured
    # parent rows. The four new footprints have no inherited rows.
    parent = None
    if refine_ends and not fresh:
        group = "".join(str(i) for i in paths)
        old, om = read_arrays(
            folder / f"periodic-geographic-tail-{component}-{group}-20261125.npz",
            pr,
            keys=["flux", "paths"],
        )
        assert (
            om["geometry_sha256"] == gh
            and om["endpoints"] == pairs.tolist()
            and om["bands"] == bands
        )
        np.testing.assert_array_equal(old["paths"], paths)
        parent = old["flux"][..., : -len(periodic_labels(48))]
        count = len(labels)
    else:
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
        modes, _, control = trial_modes()
        modes = modes[len(control) :]
        count = (
            native["count"] + 90 + sources[1][0]["count"] + cap.count + len(modes) + len(labels)
        )
    F = np.zeros((len(bands) * len(paths), count))
    for j, (r, X) in enumerate(weights):
        W = X[:, ::2] - X[:, 1::2]
        split = np.column_stack([W * ((lo <= ell) & (ell <= hi))[:, None] for lo, hi in bands])
        T, P = (None, split) if component == "poloidal" else (split, None)
        if parent is None:
            F += physical_flux(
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
                apex_edges=apex,
            )
        else:
            F += periodic_flux_work(geo, h, r, T, P, order, 20, 512, 2, apex_edges=apex)
        if j % 24 == 0:
            print("Geographic observation tail", component, j + 1, "/", len(rr), flush=True)
    F = F.reshape(len(bands), len(paths), count)
    if parent is not None:
        F = np.concatenate((parent, F), axis=-1)
    np.testing.assert_allclose(
        F[..., -len(labels) :][..., :32], F[..., np.r_[103:119, 157:173]], rtol=3e-7, atol=2e-13
    )
    write_packet(
        output,
        dict(flux=F, paths=np.array(paths), labels=labels),
        dict(
            scope=observe_tail.__doc__,
            geometry_sha256=gh,
            endpoints=pairs.tolist(),
            bands=bands,
            apex_edges=apex.tolist(),
            current_order=order,
            component=component,
            source_rule=dict(
                mapped=192, regular=96, cell=96, longitude=512, closed=20, turn_panels=2
            ),
            radial_order=radial,
            perimeter_order=path_order,
            provenance=pr,
        ),
        source=__file__,
    )


def observe(folder, output, group, order, refine_ends=False):
    """Measure the new currents and replay all 32 shared transfers."""
    pr = {}
    geo, _, training, gh = physical_current_sources(folder, pr)

    def packet(stem, keys=()):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    raw = np.r_[103:119, 157:173]
    if group.startswith("footprint-"):
        part = group.removeprefix("footprint-")
        paths = control_endpoints(geo, training, folder, pr)[1:]
        degrees = [72, 144]
        h = SHBasis(144, 144, legendre_method="scipy")
        rr, rows = footprint_weights(geo, training, h, paths, part, 80, 40)
        rows = ((r, fields[:, ::2] - fields[:, 1::2]) for r, fields in rows)
        weights = ((r, None, f) if part == "poloidal" else (r, f, None) for r, f in rows)
        prior, meta = packet("closed-footprint-voltage-" + part, ["flux"])
        assert paths.tolist() == meta["endpoints"]
        paths = paths.tolist()
        control = prior["flux"][..., raw]
    else:
        paths, degrees, h, rr, weights = ribbon_weights(geo, training, group, packet)
        prior, meta = packet("closed-exchange-old-observer-" + group, ["flux", "labels"])
        assert meta["paths"] == paths and meta["degrees"] == degrees
        j = np.searchsorted(prior["labels"], raw)
        np.testing.assert_array_equal(prior["labels"][j], raw)
        control = prior["flux"][-1][..., j]
    ell = np.asarray(h.n)
    apex = periodic_apex_edges(refine_ends)
    labels = periodic_labels(order, apex)
    rules = ((12, 256, 1), (16, 352, 2))
    F = np.zeros((len(rules), len(degrees) * len(paths), len(labels)))
    for i, (r, T, P) in enumerate(weights):
        T, P = (
            None
            if a is None
            else np.column_stack([a * (ell <= degree)[:, None] for degree in degrees])
            for a in (T, P)
        )
        for f, rule in zip(F, rules, strict=True):
            f += periodic_flux_work(geo, h, r, T, P, order, *rule, apex_edges=apex)
        if i % 24 == 0:
            print("Independent", group, "shell", i + 1, "of", len(rr), flush=True)
    F = F.reshape(len(rules), len(degrees), len(paths), -1)
    nctrl = 2 * min(order, 16)
    diff = F[-1, ..., :nctrl] - control[..., :nctrl]
    checks = {}
    if refine_ends:
        from periodic_current_solve import closed_trial

        old, om = packet("periodic-observer-" + group, ["flux", "labels"])
        assert om["degree"] == degrees and om["paths"] == paths
        np.testing.assert_array_equal(old["labels"], periodic_labels(48))
        # Same coarse physical currents; only the observer's turning
        # quadrature acquired knots. Save this difference, not just
        # the response after the finer source and solve both changed.
        inject = np.column_stack(
            (np.eye(len(labels), 32), closed_trial(labels, 8, 48, integrated_apex=apex))
        )
        checks["coarse_quadrature_step"] = F[-1] @ inject - old["flux"][-1]
    else:
        np.testing.assert_allclose(F[-1, ..., :nctrl], control[..., :nctrl], rtol=2e-9, atol=2e-13)
    write_packet(
        output,
        dict(flux=F, labels=labels, **checks),
        dict(
            scope=__doc__,
            group=group,
            degree=degrees,
            order=order,
            apex_edges=apex.tolist(),
            paths=paths,
            source_rules=rules,
            control_max_abs=float(np.max(abs(diff))),
            geometry_sha256=gh,
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output, switch=None):
    """Measure the same re-solves with independent physical circuits."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    s, sm = read_arrays(
        switch or folder / "periodic-current-switch-20261125.npz",
        pr,
        keys=["rate", "trials", "bands", "native_V", "missing_test_energy", "labels"],
    )
    G, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    gh, unit = sm["geometry_sha256"], sm["voltage_unit"]
    assert gh == gm["geometry_sha256"]
    L = cholesky(G["physical_drive_gram"], lower=True)
    rates = s["rate"]
    nold = rates.shape[-2] - len(s["labels"])
    apex = np.array(sm.get("apex_edges", periodic_apex_edges(False)))
    prefix = "crossed-apex" if np.array_equal(apex, periodic_apex_edges(True)) else "periodic"
    _, old_labels, ctrl = trial_modes()
    labels = old_labels[len(ctrl) :]
    volts, source_step, rows = {}, {}, {}
    paths = {}
    applied = []
    for group in (
        "poloidal",
        "toroidal",
        "footprint-poloidal",
        "footprint-toroidal",
        "original",
        "new",
        "fresh",
    ):
        a, m = packet(prefix + "-observer-" + group, ["flux", "labels"])
        np.testing.assert_array_equal(a["labels"], s["labels"])
        np.testing.assert_array_equal(apex, m.get("apex_edges", periodic_apex_edges(False)))
        assert m["geometry_sha256"] == gh
        paths[group] = m["paths"]
        if group.startswith("footprint-"):
            b, bm = packet(
                "closed-footprint-voltage-" + group.removeprefix("footprint-"), ["flux"]
            )
            assert (
                bm["geometry_sha256"] == gh
                and bm["endpoints"] == m["paths"]
                and bm["degrees"] == m["degree"]
            )
            base = b["flux"][..., :nold]
        else:
            old, om = packet("closed-exchange-old-observer-" + group, ["labels", "flux"])
            assert (
                om["geometry_sha256"] == gh
                and om["paths"] == m["paths"]
                and om["degrees"] == m["degree"]
            )
            if group in ("poloidal", "toroidal"):
                base = inherited_closed_flux(packet, group, m["degree"], m["paths"], labels, gh)
            else:
                base, E = inherited_upper_flux(
                    packet, group, m["degree"], m["paths"], old, labels, gh
                )
                applied.append(unit * E)
            raw = old["labels"]
            base[..., raw] = old["flux"][-1]
            source_step[group] = unit * (
                (old["flux"][1, -1] - old["flux"][0, -1]) @ rates[..., raw, :]
            )
        assert base.shape[-1] == nold
        # Axes: solve degree, current trial, source rule, observer
        # degree, circuit, physical drive. Vary old AND new observer
        # degrees, while preserving separate source quadrature steps.
        parent = unit * (base @ rates[:, :, None, :nold, :])
        child = unit * (a["flux"] @ rates[:, :, None, None, nold:, :])
        volts[group] = parent[:, :, None] + child
        rows[group] = base[-1]
    closed = np.concatenate(
        (
            volts["poloidal"] + volts["toroidal"],
            volts["footprint-poloidal"] + volts["footprint-toroidal"],
        ),
        axis=-2,
    )
    upper_groups = ("original", "new", "fresh")
    E = np.vstack(applied)
    upper = E + np.concatenate([volts[g] for g in upper_groups], axis=-2)
    prior, cm = packet("closed-exchange-closed-check", ["observer_flux"])
    upper_prior, um = packet("closed-exchange-cap-check", ["observer_flux", "applied_V"])
    assert gh == cm["geometry_sha256"] == um["geometry_sha256"]
    np.testing.assert_allclose(
        rows["poloidal"] + rows["toroidal"], prior["observer_flux"][:, :nold], atol=1e-15
    )
    np.testing.assert_allclose(
        np.vstack([rows[g] for g in upper_groups]),
        upper_prior["observer_flux"][:, :nold],
        atol=1e-15,
    )
    np.testing.assert_array_equal(E, upper_prior["applied_V"])
    Z = unit_drive_operator(closed, L)
    U = unit_drive_operator(upper, L)
    finest = Z[:, :, -1, -1]
    loops = np.linalg.norm(finest, axis=-1)
    held = np.linalg.svd(finest[:, :, 1:5], compute_uv=False)[..., 0] / 2

    def group_max(x):
        return np.linalg.svd(x.reshape(*x.shape[:-2], 5, 8, x.shape[-1]), compute_uv=False)[..., 0]

    scale = group_max(unit_drive_operator(E, L))
    upper_ratio = group_max(U) / scale
    # Keep the same maximizing physical drive across direct/native
    # terms. Subtracting two independently chosen maxima is invalid.
    probe = finest[:, :, [0, 7, 8, 9]]
    direct = np.linalg.norm(probe, axis=-1)
    max_drive = probe / direct[..., None]
    native = unit_drive_operator(s["native_V"], L)
    signed = np.sum(native * max_drive, axis=-1)
    component_volts = {}
    reconstruction = {}
    for part, abbrev in (("poloidal", "P"), ("toroidal", "T")):
        v = np.concatenate((volts[part], volts["footprint-" + part]), axis=-2)
        component_volts[part] = v
        work_file = sm.get("magnetic_work", {}).get(
            part, folder / f"periodic-current-{abbrev}-20261125.npz"
        )
        a, m = read_arrays(Path(work_file), pr, keys=["test_cross"])
        assert m["geometry_sha256"] == gh
        W = a["test_cross"][:, None] if part == "poloidal" else a["test_cross"]
        weak = unit_drive_operator(unit * (W @ rates), L)
        lower, higher = np.moveaxis(
            unit_drive_operator(np.take(v[:, :, -1], [0, 7, 8, 9], axis=-2), L), 2, 0
        )
        # At solve degree 72 the poloidal low observer uses exactly
        # the same angular band, but an independent radial Green
        # field. The second difference adds only geographic 73--144.
        reconstruction[part] = np.stack(
            [np.sum(z * max_drive, axis=-1) for z in (weak, lower - weak, higher - lower)], axis=-1
        )
    np.testing.assert_allclose(
        sum(reconstruction.values()).sum(axis=-1), direct, rtol=2e-8, atol=3e-8
    )
    cells, orders = (np.unique(col) for col in s["trials"][1:].T)
    np.testing.assert_array_equal(s["trials"][1:], [(k, m) for k in cells for m in orders])
    nested = finest[:, 1:].reshape(len(finest), len(cells), len(orders), *finest.shape[-2:])
    delta = source_step["poloidal"] + source_step["toroidal"]
    upper_delta = np.concatenate([source_step[g] for g in upper_groups], axis=-2)
    # Common physical model, independently assembled: compare
    # observables, not raw amplitudes of nearly dependent coordinates.
    prev, mm = packet("closed-compact-replacement-controls", ["rate"])
    assert gh == mm["geometry_sha256"]
    baseline = unit_drive_operator(unit * (prior["observer_flux"] @ prev["rate"][0]), L)
    replay = np.linalg.norm(finest[-1, 0, :7] - baseline, axis=-1)
    write_packet(
        output,
        dict(
            closed_V=closed,
            upper_V=upper,
            upper_applied_V=E,
            poloidal_V=component_volts["poloidal"],
            toroidal_V=component_volts["toroidal"],
            native_V=s["native_V"],
            inherited_closed_source_step_V=delta,
            inherited_upper_source_step_V=upper_delta,
            probe_maximizing_physical_drives=np.linalg.solve(
                L.T, max_drive.reshape(-1, len(L)).T
            ).T.reshape(max_drive.shape),
            bands=s["bands"],
            trials=s["trials"],
            missing_test_energy=s["missing_test_energy"],
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=gh,
            voltage_unit=unit,
            axis_order=[
                "poloidal field degree",
                "current trial",
                "periodic source rule",
                "geographic observer cutoff",
                "path",
                "drive",
            ],
            bands=s["bands"].tolist(),
            trials=s["trials"].tolist(),
            dimensions=sm["dimensions"],
            closed_paths=paths["poloidal"] + paths["footprint-poloidal"],
            upper_groups=um["groups"],
            upper_paths=sum((paths[g] for g in upper_groups), []),
            per_loop_max_V=loops.tolist(),
            held_four_max_rms_V=held.tolist(),
            maximum_upper_defect_over_applied=upper_ratio[:, :, -1, -1].tolist(),
            upper_observer_step_over_applied=(
                group_max(U[:, :, -1, 1] - U[:, :, -1, 0]) / scale
            ).tolist(),
            upper_periodic_source_step_over_applied=(
                group_max(U[:, :, 1, -1] - U[:, :, 0, -1]) / scale
            ).tolist(),
            upper_inherited_source_step_over_applied=(
                group_max(unit_drive_operator(upper_delta, L)) / scale
            ).tolist(),
            closed_observer_step_V=np.linalg.norm(
                Z[:, :, -1, 1] - Z[:, :, -1, 0], axis=-1
            ).tolist(),
            closed_periodic_source_step_V=np.linalg.norm(
                Z[:, :, 1, -1] - Z[:, :, 0, -1], axis=-1
            ).tolist(),
            inherited_source_step_first_seven_V=np.linalg.norm(
                unit_drive_operator(delta, L), axis=-1
            ).tolist(),
            represented_and_three_500km_native_on_physical_worst_drive_V=signed.tolist(),
            component_split_columns=[
                "native work",
                "geographic through 72 minus native",
                "geographic 73--144",
            ],
            signed_component_split_V={k: v.tolist() for k, v in reconstruction.items()},
            signed_field_degree_step_max_V=np.linalg.norm(
                np.diff(finest, axis=0), axis=-1
            ).tolist(),
            signed_apex_cell_step_max_V=np.linalg.norm(
                nested[:, 1] - nested[:, 0], axis=-1
            ).tolist(),
            signed_longitude_order_step_max_V=np.linalg.norm(
                np.diff(nested, axis=2), axis=-1
            ).tolist(),
            direct_minus_native_on_same_drive_V=(direct - signed).tolist(),
            direct_minus_native_operator_max_V=np.linalg.norm(probe - native, axis=-1).tolist(),
            missing_test_energy_fraction=s["missing_test_energy"].tolist(),
            duplicate_500km_observation_difference_V=np.linalg.norm(
                finest[:, :, 6] - finest[:, :, 7], axis=-1
            ).tolist(),
            parent_signed_replay_difference_V=replay.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def error_budget(folder, output):
    """Telescope signed current and field errors on identical drives."""
    pr = {}
    measured, m = read_arrays(
        folder / "periodic-current-independent-circuits-20261125.npz",
        pr,
        keys=[
            "closed_V",
            "poloidal_V",
            "toroidal_V",
            "native_V",
            "probe_maximizing_physical_drives",
        ],
    )
    gh = m["geometry_sha256"]

    def packet(stem, keys):
        a, info = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert info["geometry_sha256"] == gh
        return a

    r80, r160, r240 = [
        packet(f"periodic-radial-field-r{n}", ["voltage_V", "native_V"]) for n in (80, 160, 240)
    ]
    native, q6, q12 = [
        packet(stem, ["voltage_V"])["voltage_V"][0]
        for stem in (
            "periodic-source-native-q6",
            "periodic-source-composite-q6",
            "periodic-source-composite-q12",
        )
    ]
    support, radial, field = [
        packet("periodic-toroidal-" + key, ["voltage_V", "native_V"])
        for key in ("support", "radial", "field")
    ]
    probes = [0, 7, 8, 9]
    p72 = np.take(measured["poloidal_V"][-1, -1, -1, 0], probes, axis=0)
    p144 = np.take(measured["poloidal_V"][-1, -1, -1, 1], probes, axis=0)
    t144 = np.take(measured["toroidal_V"][-1, -1, -1, 1], probes, axis=0)
    true_obs = np.take(measured["closed_V"][-1, -1, -1, -1], probes, axis=0)
    pn, tn = r80["native_V"], support["native_V"]
    weak = measured["native_V"][-1, -1]
    np.testing.assert_allclose(weak, pn + tn, rtol=3e-8, atol=3e-8)
    # Every adjacent difference is a stored numerical experiment;
    # no term is inferred by fitting a residual. Recover the
    # original reported geographic P(144)+T(144) at the end.
    stages = [
        ("Native magnetic work", weak),
        ("P: native composite replay", native - pn),
        ("P: angular source rule at fixed composite q6", q6 - native),
        ("P: direct radial source quadrature q6 to q12", q12 - q6),
        ("P: 240-node interpolant minus direct q12", r240["voltage_V"][1] - q12),
        ("P: source interpolant 240 to 160", r160["voltage_V"][1] - r240["voltage_V"][1]),
        ("P: source interpolant 160 to 80", r80["voltage_V"][1] - r160["voltage_V"][1]),
        (
            "P: analytic field minus original spline at 80 nodes",
            r80["voltage_V"][0] - r80["voltage_V"][1],
        ),
        ("P: original degree-72 observation replay", p72 - r80["voltage_V"][0]),
        ("P: geographic 73 through 144 at 80 nodes", p144 - p72),
        ("T: insert footprint support edges", support["voltage_V"] - tn),
        (
            "T: refine radial integration on those edges",
            radial["voltage_V"] - support["voltage_V"],
        ),
        (
            "T: refine joined-shell field at fixed radial rule",
            field["voltage_V"] - radial["voltage_V"],
        ),
        ("T: geographic degree 144 minus refined joined shells", t144 - field["voltage_V"]),
    ]
    terms = np.stack([v for _, v in stages])
    np.testing.assert_allclose(terms.sum(axis=0), true_obs, rtol=1e-8, atol=3e-8)
    drives = measured["probe_maximizing_physical_drives"][-1, -1]
    signed = np.einsum("kpd,pd->kp", terms, drives)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == gh
    bounds = np.linalg.norm(
        unit_drive_operator(terms, cholesky(g["physical_drive_gram"], lower=True)), axis=-1
    )
    # Which currents actually account for the source discrepancy?
    # Linear flux permits an exact split; no energy terms are dropped.
    rate = packet("periodic-current-switch", ["rate"])["rate"][-1, -1]
    fine = packet("periodic-radial-field-r160", ["flux"])["flux"][1]
    original = packet("periodic-source-native-q6", ["flux"])["flux"][0]
    groups = (slice(None, 83), slice(83, None))
    grouped = np.stack(
        [m["voltage_unit"] * ((fine[:, cols] - original[:, cols]) @ rate[cols]) for cols in groups]
    )
    np.testing.assert_allclose(grouped.sum(axis=0), r160["voltage_V"][1] - native, atol=3e-8)
    write_packet(
        output,
        dict(terms_V=terms, total_V=true_obs, drives=drives, poloidal_source_groups_V=grouped),
        dict(
            scope=error_budget.__doc__,
            geometry_sha256=gh,
            terms=[k for k, _ in stages],
            signed_terms_V=signed.tolist(),
            term_operator_norm_V=bounds.tolist(),
            poloidal_source_groups=[
                "83 inherited global FAC/sheet currents",
                "all other currents",
            ],
            poloidal_source_group_signed_V=np.einsum("kpd,pd->kp", grouped, drives).tolist(),
            poloidal_source_group_norm_V=np.linalg.norm(
                unit_drive_operator(grouped, cholesky(g["physical_drive_gram"], lower=True)),
                axis=-1,
            ).tolist(),
            independently_measured_total_V=np.sum(true_obs * drives, axis=-1).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def replay_nested_observation(folder, output):
    """Reobserve the old rates after exact current knot insertion."""
    from periodic_current_solve import closed_trial

    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    s, sm = packet("periodic-switch-source160-toroidal96", ["rate", "labels"])
    saved, bm = packet(
        "periodic-circuit-resolved-budget", ["paths", "physical_drive_gram", "geographic_cutoff_V"]
    )
    gh = sm["geometry_sha256"]
    assert bm["geometry_sha256"] == gh
    old = periodic_labels(48)
    np.testing.assert_array_equal(s["labels"], old)
    apex = periodic_apex_edges(True)
    fine = periodic_labels(64, apex)
    D = np.column_stack((np.eye(len(fine), 32), closed_trial(fine, 8, 48, integrated_apex=apex)))
    rate = sm["voltage_unit"] * s["rate"][-1, -1, -len(old) :]
    ids = list(saved["paths"])
    step = []
    for component in ("poloidal", "toroidal"):
        low = []
        for prefix in ("", "footprint-"):
            a, m = packet(
                "crossed-apex-observer-" + prefix + component, ["coarse_quadrature_step"]
            )
            assert m["geometry_sha256"] == gh
            low.extend(a["coarse_quadrature_step"][-1])
        change = np.zeros((3, len(ids), rate.shape[-1]))
        change[0] = np.array(low)[ids] @ rate
        for group in ((0, 1, 2), (3, 4, 5), (7, 8, 9)):
            new, nm = packet(
                "crossed-apex-geographic-" + component + "-" + "_".join(map(str, group)),
                ["paths", "flux"],
            )
            ref, rm = packet(
                "periodic-geographic-tail-" + component + "-" + "".join(map(str, group)),
                ["paths", "flux"],
            )
            assert nm["geometry_sha256"] == rm["geometry_sha256"] == gh
            np.testing.assert_array_equal(new["paths"], ref["paths"])
            np.testing.assert_array_equal(
                new["flux"][..., : -len(fine)], ref["flux"][..., : -len(old)]
            )
            rows = new["flux"][..., -len(fine) :] @ D - ref["flux"][..., -len(old) :]
            change[1:, [ids.index(i) for i in group], :] = rows @ rate
        step.append(np.cumsum(change, axis=0))
    delta = np.array(step)
    norm = unit_drive_operator(
        delta.sum(axis=0), cholesky(saved["physical_drive_gram"], lower=True)
    )
    write_packet(
        output,
        dict(
            paths=np.array(ids),
            component_quadrature_change_V=delta,
            replayed_geographic_cutoff_V=saved["geographic_cutoff_V"] + delta.sum(axis=0),
        ),
        dict(
            scope=replay_nested_observation.__doc__,
            geometry_sha256=gh,
            cutoffs=[144, 176, 208],
            max_signed_operator_change_per_path_V=np.linalg.norm(norm, axis=-1).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def compare_tail(folder, output, parts, *, switch=None):
    """Measure the same switch rates at three geographic cutoffs."""
    pr = {}
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(g["physical_drive_gram"], lower=True)
    gh = gm["geometry_sha256"]
    groups = {"poloidal": {}, "toroidal": {}}
    endpoints = {}
    grid = periodic_apex_edges(switch is not None)
    for file in parts:
        a, m = read_arrays(file, pr)
        assert m["geometry_sha256"] == gh and m["bands"][-2:] == [[145, 176], [177, 208]]
        np.testing.assert_array_equal(grid, m.get("apex_edges", periodic_apex_edges(False)))
        if switch is not None:
            np.testing.assert_array_equal(a["labels"], periodic_labels(64, grid))
        rows = groups[m["component"]]
        for i, flux, pair in zip(
            a["paths"], np.moveaxis(a["flux"], 1, 0), m["endpoints"], strict=True
        ):
            if i in rows:
                raise ValueError(f"Duplicate {m['component']} measurement on circuit {i}.")
            assert m["bands"] == ([[1, 144]] if i >= 10 else []) + [[145, 176], [177, 208]]
            if i in endpoints:
                np.testing.assert_array_equal(endpoints[i], pair)
            endpoints[int(i)] = pair
            rows[int(i)] = flux
    paths = sorted(groups["poloidal"])
    assert paths and paths == sorted(groups["toroidal"])
    F = np.stack([np.stack([rows[i][-2:] for i in paths], axis=1) for rows in groups.values()])
    old = [i for i in paths if i < 10]
    fresh = [i for i in paths if i >= 10]
    cases = (
        [
            (
                "current",
                folder / "periodic-current-switch-20261125.npz",
                "periodic-current-independent-circuits",
            ),
            (
                "source160-toroidal96",
                folder / "periodic-switch-source160-toroidal96-20261125.npz",
                "periodic-independent-source160-toroidal96",
            ),
        ]
        if switch is None
        else [("crossed-apex", switch, "crossed-apex-independent-circuits")]
    )
    values, increments, low_components = [], [], []
    for _, rate_file, low_stem in cases:
        s, sm = read_arrays(rate_file, pr, keys=["rate", "bands", "trials", "native_V"])
        c, cm = read_arrays(
            folder / (low_stem + "-20261125.npz"),
            pr,
            keys=["closed_V", "poloidal_V", "toroidal_V", "native_V"],
        )
        assert sm["geometry_sha256"] == cm["geometry_sha256"] == gh
        np.testing.assert_array_equal(c["native_V"], s["native_V"])
        rate = s["rate"]
        low = []
        for component, rows in groups.items():
            v = np.take(c[component + "_V"][:, :, -1, -1], old, axis=-2)
            if fresh:
                low_rows = np.stack([rows[i][0] for i in fresh])
                v = np.concatenate((v, sm["voltage_unit"] * (low_rows @ rate)), axis=-2)
            low.append(v)
        base = low[0] + low[1]
        np.testing.assert_allclose(
            base[..., : len(old), :],
            np.take(c["closed_V"][:, :, -1, -1], old, axis=-2),
            atol=2e-10,
        )
        low_components.append(low)
        # Keep both signed components. The maximum of a sum is not
        # the sum of two independently maximized residuals.
        tail = np.stack([sm["voltage_unit"] * (f @ s["rate"][:, :, None]) for f in F])
        volts = np.concatenate(
            (base[:, :, None], base[:, :, None] + np.cumsum(tail.sum(axis=0), axis=2)), axis=2
        )
        values.append(volts)
        increments.append(tail)
    values, increments = map(np.stack, (values, increments))
    measured = unit_drive_operator(values, L)
    max_voltage = np.linalg.norm(measured, axis=-1)
    step = np.linalg.norm(np.diff(measured, axis=3), axis=-1)
    report = dict(
        scope=compare_tail.__doc__,
        geometry_sha256=gh,
        paths=paths,
        cases=[name for name, _, _ in cases],
        endpoints=[endpoints[i] for i in paths],
        geographic_degrees=[144, 176, 208],
        solve_poloidal_degrees=s["bands"].tolist(),
        current_trials=s["trials"].tolist(),
        finest_voltage_max_V=max_voltage[:, -1, -1].tolist(),
        finest_observer_step_max_V=step[:, -1, -1].tolist(),
        provenance=pr,
    )
    for name, ids in (("narrow", (1, 2, 3, 4)), ("shifted", (10, 11, 12, 13))):
        if set(ids) <= set(paths):
            group = np.take(measured, [paths.index(i) for i in ids], axis=-2)
            report[name + "_group_max_RMS_V"] = (
                np.linalg.svd(group[:, -1, -1], compute_uv=False)[..., 0] / 2
            ).tolist()
    write_packet(
        output,
        dict(
            observed_V=values,
            component_band_increment_V=increments,
            component_through_144_V=np.array(low_components),
            paths=np.array(paths),
            voltage_max_V=max_voltage,
            observer_step_max_V=step,
        ),
        report,
        source=__file__,
    )


def reassembly_check(folder, output):
    """Compare physical circuits on single and joint re-solves."""
    pr = {}
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(g["physical_drive_gram"], lower=True)
    gh = gm["geometry_sha256"]

    def packet(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    p0, _ = packet("periodic-current-P", ["work", "test_cross", "test_self"])
    p1, _ = packet("periodic-current-P-source160", ["work", "test_cross", "test_self"])
    # The poloidal correction touches only the first 83 physical
    # sources. All other self and mutual energies and virtual sources
    # must be unchanged in every retained field band.
    np.testing.assert_allclose(
        p1["work"][:, 83:, 83:], p0["work"][:, 83:, 83:], rtol=2e-13, atol=2e-16
    )
    np.testing.assert_allclose(
        p1["test_cross"][:, :, 83:], p0["test_cross"][:, :, 83:], rtol=2e-13, atol=2e-16
    )
    np.testing.assert_array_equal(p1["test_self"], p0["test_self"])
    t0, _ = packet("periodic-current-T", ["test_cross"])
    t1, _ = packet("periodic-current-T-source96", ["test_cross"])
    pp, _ = packet("periodic-radial-field-r240", ["flux"])
    pt, _ = packet("periodic-toroidal-field", ["test_cross"])
    probes = [0, 7, 8, 9]
    labels = ("original", "poloidal160", "toroidal96", "source160-toroidal96")
    terms, physical, drives, narrow, upper = [], [], [], [], []
    for name, p, t in zip(labels, (p0, p1, p0, p1), (t0, t0, t1, t1), strict=True):
        before = name == "original"
        s, sm = packet(
            "periodic-current-switch" if before else "periodic-switch-" + name,
            ["rate", "native_V"],
        )
        o, om = packet(
            "periodic-current-independent-circuits" if before else "periodic-independent-" + name,
            ["closed_V", "poloidal_V", "toroidal_V", "probe_maximizing_physical_drives"],
        )
        rate, unit = s["rate"][-1, -1], sm["voltage_unit"]
        P = unit * (p["test_cross"][-1] @ rate)
        T = unit * (t["test_cross"] @ rate)
        Pc = unit * (pp["flux"][:2] @ rate)
        Tc = unit * (pt["test_cross"] @ rate)
        Pobs = o["poloidal_V"][-1, -1, -1, -1, probes]
        Tobs = o["toroidal_V"][-1, -1, -1, -1, probes]
        step = np.stack((P + T, Pc[1] - P, Pc[0] - Pc[1], Pobs - Pc[0], Tc - T, Tobs - Tc))
        exact = o["closed_V"][-1, -1, -1, -1, probes]
        np.testing.assert_allclose(step[0], s["native_V"][-1, -1], atol=3e-8)
        np.testing.assert_allclose(step.sum(axis=0), exact, atol=3e-8)
        terms.append(step)
        physical.append(exact)
        drives.append(o["probe_maximizing_physical_drives"][-1, -1])
        narrow.append(om["held_four_max_rms_V"][-1][-1])
        upper.append(om["maximum_upper_defect_over_applied"][-1][-1])
    terms, physical, drives = map(np.stack, (terms, physical, drives))
    interaction = physical[3] - physical[2] - physical[1] + physical[0]
    write_packet(
        output,
        dict(
            terms_V=terms,
            observed_V=physical,
            maximizing_drives=drives,
            two_refinement_interaction_V=interaction,
        ),
        dict(
            scope=reassembly_check.__doc__,
            geometry_sha256=gh,
            solves=labels,
            paths=[
                "represented 250 km",
                "remote 500 km longitude",
                "500 km apex",
                "500 km longitude",
            ],
            terms=[
                "native projected work",
                "P: changed source integral at fixed spline and test",
                "P: analytic radial field and perimeter minus spline",
                "P: geographic degree 144 minus analytic degree 72",
                "T: refined shell measurement minus native work",
                "T: geographic degree 144 minus refined shells",
            ],
            voltage_operator_max_V=np.linalg.norm(
                unit_drive_operator(physical, L), axis=-1
            ).tolist(),
            signed_on_original_worst_drives_V=np.einsum(
                "ipd,pd->ip", physical, drives[0]
            ).tolist(),
            signed_terms_on_each_solutions_worst_V=np.einsum(
                "ikpd,ipd->ikp", terms, drives
            ).tolist(),
            term_operator_max_V=np.linalg.norm(unit_drive_operator(terms, L), axis=-1).tolist(),
            narrow_RMS_V=narrow,
            upper_group_defect_over_applied=upper,
            interaction_operator_max_V=np.linalg.norm(
                unit_drive_operator(interaction, L), axis=-1
            ).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def angular_observation(folder, output, component, trial, paths, q):
    """Measure added FACs on closed or upper-connected ribbons."""
    from apex_patch_observation import geographic_ribbon_fields

    pr = {}
    p, pm = read_arrays(trial, pr, keys=["profile", "signed_order"])
    geo, _, training, gh = physical_current_sources(folder, pr)
    _, sm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    assert gh == pm["geometry_sha256"] and sm["sha256"] == pm["solution_sha256"]
    fine = np.asarray(sm["apex_edges"])

    def packet(stem, keys=()):
        a, m = read_arrays(folder / f"{stem}-20261125.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    closed = component in ("poloidal", "toroidal")
    geometry = {}
    if closed:
        tests, om = read_arrays(
            folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
        )
        assert pm["solution_sha256"] == om["solution_sha256"]
        indices = [tests["paths"].tolist().index(i) for i in paths]
        endpoints = tests["endpoints"][indices]
        geometry = dict(endpoints=endpoints, source_panels=(fine, q))
    observed, bands, h, rr, fields = geographic_ribbon_fields(
        geo, training, component, paths, packet, **geometry
    )
    labels = periodic_labels(pm["order"], fine)
    order = (labels[:, 1] + 1) // 2
    keep = order >= pm["first_order"]
    np.testing.assert_array_equal(labels[keep, 0], p["profile"])
    np.testing.assert_array_equal(
        np.where(labels[:, 1] % 2, order, -order)[keep], p["signed_order"]
    )
    flux = np.zeros((len(bands) * len(observed), sum(keep)))
    rule = [16, 384]
    for j, (r, T, P) in enumerate(fields):
        flux += periodic_flux_work(geo, h, r, T, P, pm["order"], *rule, 2, apex_edges=fine)[
            :, keep
        ]
        if j % 24 == 0:
            print(f"Independent angular {component}: shell {j + 1} of {len(rr)}", flush=True)
    write_packet(
        output,
        dict(
            flux=flux.reshape(len(bands), len(observed), -1),
            profile=p["profile"],
            signed_order=p["signed_order"],
        ),
        dict(
            scope=angular_observation.__doc__,
            component=component,
            paths=observed,
            bands=bands,
            geometry_sha256=gh,
            baseline_sha256=sm["sha256"],
            apex_edges=fine.tolist(),
            source_rule=rule,
            support_order=q,
            source_shell_count=len(rr),
            **(dict(perimeter_rule=[96, 48], endpoints=endpoints.tolist()) if closed else {}),
            provenance=pr,
        ),
        source=__file__,
    )


def angular_upper_voltage(folder, output, solution, measurements):
    """Test upper Faraday: applied voltage plus magnetic flux rate."""
    from apex_patch_observation import upper_group_norm

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "current_orders", "signed_order", "profile"])
    base, bm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=["rate"])
    assert sm["baseline_sha256"] == bm["sha256"]
    geo_hash = sm["geometry_sha256"]

    def packet(stem, keys=()):
        a, m = read_arrays(folder / f"{stem}-20261125.npz", pr, keys=keys)
        assert m["geometry_sha256"] == geo_hash
        return a, m

    old, om = packet(
        "bisected-apex-complete-independent-switch",
        ["upper_applied_V", "upper_V_per_current", "upper_V"],
    )
    added = {}
    for name in measurements:
        a, m = read_arrays(name, pr)
        assert m["geometry_sha256"] == geo_hash and m["baseline_sha256"] == sm["baseline_sha256"]
        group = m["component"]
        _, ref = packet(f"bisected-apex-geographic-{group}")
        assert m["paths"] == ref["paths"] and m["bands"] == ref["bands"]
        assert m["source_rule"] == ref["source_rule"] and group not in added
        for key in ("profile", "signed_order"):
            np.testing.assert_array_equal(a[key], s[key])
        added[group] = a["flux"].sum(axis=0)
    if set(added) != {"original", "new", "fresh"}:
        raise ValueError("All three upper circuit groups must be observed once.")
    applied, U = old["upper_applied_V"], old["upper_V_per_current"]
    assert U.shape[1] == sm["old_count"]
    replay = applied + U @ base["rate"][-1, -1] - old["upper_V"][-1, -1]
    np.testing.assert_allclose(replay, 0, atol=2e-7)
    new = np.vstack([added[g] for g in ("original", "new", "fresh")])
    W = np.column_stack((U, sm["voltage_unit"] * new))
    voltage = applied + W @ s["rate"]
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == geo_hash
    L = cholesky(g["physical_drive_gram"], lower=True)
    percent = 100 * upper_group_norm(voltage, L) / upper_group_norm(applied, L)
    write_packet(
        output,
        dict(
            current_orders=s["current_orders"],
            applied_V=applied,
            upper_V=voltage,
            upper_percent=percent,
            parent_replay_V=replay,
        ),
        dict(
            scope=angular_upper_voltage.__doc__,
            geometry_sha256=geo_hash,
            solution_sha256=sm["sha256"],
            parent_observation_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def angular_voltage(folder, output, solution, measurements, *, source_work=None):
    """Evaluate all old and new currents on the same Faraday circuits.

    Each P/T component uses its own physical radial kernel. Require
    identical quadrature for the original and added currents *within*
    that component. The normalization and the signed sum are applied
    once, after combining currents, not to each term separately.
    """
    pr = {}
    s, sm = read_arrays(solution, pr)
    base, bm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=["rate"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert sm["baseline_sha256"] == bm["sha256"] and sm["geometry_sha256"] == gm["geometry_sha256"]
    rows = {}
    for name in measurements:
        a, m = read_arrays(name, pr)
        assert (
            m["geometry_sha256"] == sm["geometry_sha256"] and m["apex_edges"] == sm["apex_edges"]
        )
        if "signed_order" in a:
            role = "added"
            assert m["baseline_sha256"] == bm["sha256"]
            np.testing.assert_array_equal(a["signed_order"], s["signed_order"])
            np.testing.assert_array_equal(a["profile"], s["profile"])
            flux = a["flux"]
        else:
            role = "old"
            if not m["measured_parent_currents"]:
                raise ValueError("The independent observer must measure every original current.")
            flux = np.concatenate((a["parent_flux"], a["flux"]), axis=-1)
            assert flux.shape[-1] == sm["old_count"]
        key = (m["component"], role)
        if key in rows:
            raise ValueError(f"Duplicate independent field work: {key}.")
        rows[key] = (flux, m)
    fields = []
    reference = rows["poloidal", "old"][1]
    for j, component in enumerate(("poloidal", "toroidal")):
        (old, om), (added, am) = (rows[component, k] for k in ("old", "added"))
        for key in ("paths", "endpoints", "perimeter_rule", "bands", "support_order"):
            np.testing.assert_array_equal(om[key], reference[key])
            np.testing.assert_array_equal(am[key], reference[key])
        for key in ("source_rule", "source_shell_count"):
            np.testing.assert_array_equal(am[key], om[key])
        if source_work is not None:
            # Substitute absolute cap work in the original physical
            # current columns, not a voltage from another trajectory.
            cap, cm = read_arrays(
                source_work[j], pr, keys=["selected", "cap_work", "paths", "shells", "radii"]
            )
            assert cm["previous_sha256"] == om["sha256"] and cm["component"] == component
            assert cm["geometry_sha256"] == sm["geometry_sha256"]
            np.testing.assert_array_equal(cap["shells"], np.arange(len(cap["radii"])))
            np.testing.assert_array_equal(cm["bands"], om["bands"])
            np.testing.assert_array_equal(cap["paths"], om["paths"])
            old[..., cap["selected"]] = cap["cap_work"]
            if component == "poloidal":
                inner, im = read_arrays(
                    source_work[2],
                    pr,
                    keys=[
                        "rules",
                        "paths",
                        "endpoints",
                        "mapped_ids",
                        "cutoffs",
                        "work_per_band_and_family",
                    ],
                )
                assert (
                    im["geometry_sha256"] == sm["geometry_sha256"]
                    and im["solutions"][0] == bm["sha256"]
                )
                ids = [inner["paths"].tolist().index(i) for i in om["paths"]]
                np.testing.assert_array_equal(inner["endpoints"][ids], om["endpoints"])
                native = inner["mapped_ids"]
                np.testing.assert_array_equal(native, np.arange(len(native)))
                keep = np.flatnonzero(s["old_indices"] < len(native))
                rules = inner["rules"].tolist()
                before, after = (
                    rules.index(k) for k in ([om["support_order"], 0, 192], [8, 3, 192])
                )
                # Each observer keeps its own radial baseline. A refined
                # inner panel replaces that panel, not the full FAC.
                W = inner["work_per_band_and_family"]
                delta = (W[after] - W[before]).sum(axis=2).cumsum(axis=0)
                cuts = [inner["cutoffs"].tolist().index(hi) for _, hi in om["bands"]]
                cumulative = delta[cuts][:, ids][:, :, s["old_indices"][keep]]
                old[..., keep] += np.diff(
                    cumulative, axis=0, prepend=np.zeros_like(cumulative[:1])
                )
        fields.append(np.concatenate((old, added), axis=-1).cumsum(axis=0))
    paths = reference["paths"]
    W = sm["voltage_unit"] * np.stack(fields)
    components = np.einsum("hbpi,mij->hmbpj", W, s["rate"], optimize=True)
    V = components.sum(axis=0)
    prior = W[..., : sm["old_count"]].sum(axis=0) @ base["rate"][-1, -1]
    L = cholesky(g["physical_drive_gram"], lower=True)
    white = unit_drive_operator(V, L)
    scale = np.linalg.norm(white, axis=-1)
    take = [s["paths"].tolist().index(i) for i in paths]
    native = unit_drive_operator(s["native_V"][:, take], L)
    # An exactly zero response has no distinguished worst drive.
    size = scale[:, -1]
    projection = np.divide(
        np.einsum("mpd,mpd->mp", native, white[:, -1]),
        size,
        out=np.full_like(size, np.nan),
        where=size != 0,
    )
    write_packet(
        output,
        dict(
            paths=paths,
            cutoffs=np.asarray(reference["bands"])[:, 1],
            current_orders=s["current_orders"],
            geographic_work=np.stack(fields),
            geographic_components_V=components,
            geographic_V=V,
            geographic_max_V=scale,
            original_geographic_V=prior,
            original_geographic_max_V=np.linalg.norm(unit_drive_operator(prior, L), axis=-1),
            native_on_geographic_worst_V=projection,
            geographic_minus_native_on_worst_V=scale[:, -1] - projection,
        ),
        dict(
            scope=angular_voltage.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            support_order=reference["support_order"],
            refined_source_work=[str(f) for f in source_work] if source_work else [],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "group",
        choices=(
            "compare",
            "budget",
            "reassembly",
            "poloidal-tail",
            "toroidal-tail",
            "tail-check",
            "nested-replay",
            "angular-poloidal",
            "angular-toroidal",
            "angular-compare",
            "angular-upper-compare",
            "angular-original",
            "angular-new",
            "angular-fresh",
            "poloidal",
            "toroidal",
            "footprint-poloidal",
            "footprint-toroidal",
            "original",
            "new",
            "fresh",
        ),
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--order", type=int, default=48)
    p.add_argument(
        "--refine-ends", action="store_true", help="Use the end-refined periodic FAC trial."
    )
    p.add_argument(
        "--measurements", type=Path, nargs="+", help="Completed magnetic observation bands."
    )
    p.add_argument("--switch", type=Path, help="Switch rate packet to observe independently.")
    p.add_argument(
        "--source-work",
        type=Path,
        nargs=3,
        metavar=("CAP_P", "CAP_T", "INNER_P"),
        help="Refined physical work, before application to any switch rate.",
    )
    p.add_argument("--trial", type=Path, help="Poloidal work of the added longitude currents.")
    p.add_argument(
        "--support-order", type=int, help="Radial samples per physical source interval."
    )
    p.add_argument(
        "--paths", type=int, nargs="+", help="Physical circuit indices for the observation tail."
    )
    a = p.parse_args()
    if a.source_work and a.group != "angular-compare":
        p.error("--source-work applies to angular-compare.")
    if a.group == "angular-upper-compare":
        angular_upper_voltage(a.folder, a.output, a.switch, a.measurements)
    elif a.group == "angular-compare":
        angular_voltage(a.folder, a.output, a.switch, a.measurements, source_work=a.source_work)
    elif a.group.startswith("angular-"):
        if not a.trial:
            p.error("Supply the added-current trial with --trial.")
        if a.group in ("angular-poloidal", "angular-toroidal"):
            if not a.paths or not a.support_order:
                p.error("Closed ribbons need --paths and --support-order.")
        elif a.paths or a.support_order:
            p.error("Upper ribbons use the source and footprint rules of their named group.")
        angular_observation(
            a.folder, a.output, a.group.removeprefix("angular-"), a.trial, a.paths, a.support_order
        )
    elif a.group == "nested-replay":
        replay_nested_observation(a.folder, a.output)
    elif a.group == "tail-check":
        if not a.measurements:
            p.error("Supply both observed magnetic components with --measurements.")
        compare_tail(a.folder, a.output, a.measurements, switch=a.switch)
    elif a.group.endswith("-tail"):
        if not a.paths:
            p.error("Specify the physical circuit indices with --paths.")
        observe_tail(
            a.folder, a.output, a.group.removesuffix("-tail"), a.paths, refine_ends=a.refine_ends
        )
    elif a.group == "compare":
        compare(a.folder, a.output, a.switch)
    elif a.group == "budget":
        error_budget(a.folder, a.output)
    elif a.group == "reassembly":
        reassembly_check(a.folder, a.output)
    else:
        observe(a.folder, a.output, a.group, a.order, a.refine_ends)
