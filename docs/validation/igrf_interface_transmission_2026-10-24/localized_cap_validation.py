"""Switch-on test with localized IGRF currents and held-out circuits."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from common_poloidal_field import assemble
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_modes
from longitude_current_shell_work import physical_current_sources
from open_cap_observer import footprints, harmonic_flux_weights, independent_cap_paths
from regular_cap_enrichment import parent_cap_sources
from regular_cap_magnetic_work import closed_shell_loads, observed_shell_loads
from regular_cap_weak_faraday import closed_rate_moments
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scipy.special import roots_legendre
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import OUTER, read_arrays
from scripts.tools.observe_native_ribbon_flux import ribbon_edges
from shell_current import shell_current_source


def footprint_trial(folder, levels, order, quadratic, whole=False, refinement=None):
    """Specify the trial without using voltages or residuals."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    _, obs = read_arrays(folder / "open-cap-500km-flux-fine-20261125.npz", pr, keys=[])
    assert obs["geometry_sha256"] == gh
    measured, _ = footprints(
        geo, obs["paths"], obs["width_km"], obs["units"]["reference_radius_m"], order
    )
    held = measured[len(obs["paths"]) :]
    cap, labels = CapFootprints.ring(
        geo, levels, order, quadratic=quadratic, held=held, whole=whole, refinement=refinement
    )
    np.testing.assert_allclose(cap.charge, 0, atol=2e-14)
    settings = dict(
        longitudes=levels,
        source_order=order,
        train=len(labels),
        current_labels=labels.tolist(),
        quadratic=quadratic,
        whole=whole,
        refinement=refinement,
        held_out_paths=obs["paths"],
        width_km=obs["width_km"],
        geometry_sha256=gh,
        observer_sha256=obs["sha256"],
    )
    for path in (
        __file__,
        CapFootprints.shell_harmonics.__code__.co_filename,
        footprints.__code__.co_filename,
    ):
        with open(path, "rb") as f:
            settings.setdefault("source_sha256", {})[Path(path).name] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    return cap, settings


def poloidal(folder, output, rule, levels, order, quadratic, whole=False, refinement=None):
    """Reconstruct all parent and local poloidal fields together."""
    cap, settings = footprint_trial(folder, levels, order, quadratic, whole, refinement)
    _, ref = read_arrays(
        folder / f"poloidal-all-physical-currents-{rule}-20261125.npz", {}, keys=[]
    )
    assemble(folder, output, *ref["rule"], footprints=cap, footprint_settings=settings)


def toroidal(
    folder, output, rule, levels, order, quadratic, whole=False, panel_order=14, refinement=None
):
    """One shell Poisson work factor for old and localized currents."""
    cap, settings = footprint_trial(folder, levels, order, quadratic, whole, refinement)
    assemble_toroidal_work(folder, output, rule, cap, settings, panel_order=panel_order)


def assemble_toroidal_work(
    folder, output, rule, cap, settings, *, panel_order=14, surface_rule=None
):
    """Use one magnetic field for every toroidal self and mutual."""
    pr = {}
    geo, native, compact, gh = physical_current_sources(folder, pr)
    full, fm = parent_cap_sources(folder, geo, native, pr)
    old, om = read_arrays(
        folder / f"regular-open-cap-p3m5-toroidal-{rule}-20261125.npz",
        pr,
        keys=["radii", "weights", "all_current_gram", "all_circuit_flux"],
    )
    assert fm["geometry_sha256"] == om["geometry_sha256"] == gh == settings["geometry_sha256"]
    qr = om["rule"] if surface_rule is None else surface_rule
    edges, incidence = ribbon_edges(
        [
            dict(region=reg, leg=leg, apex_bounds=u, longitude_bounds=v)
            for reg, leg, _, _, u, v in om["paths"]
        ]
    )
    finite = [ClosedRibbonBundle(**b) for b in om["bundles"]]
    base = len(old["all_current_gram"])
    H = np.zeros((base + cap.count, base + cap.count))
    F = np.zeros((len(om["paths"]) + len(finite), len(H)))
    for i, (r, dr) in enumerate(zip(old["radii"], old["weights"], strict=True)):
        src = shell_current_source(geo, full, r, qr)
        form = src.form
        form.factor()
        eye = np.eye(src.count)
        loads = np.empty((*form.shape, src.count))
        for j in range(0, src.count, 16):
            cols = slice(j, min(j + 16, src.count))
            loads[..., cols] = src.source_load(eye[:, cols])[..., 0, :]
        closed = closed_shell_loads(form, r, qr[-1], compact)
        rhs = np.concatenate(
            (
                loads[..., :83],
                *closed,
                loads[..., 83:],
                cap.shell_load(form, r, panel_order=panel_order),
            ),
            axis=-1,
        )
        W = form.poisson_work_factor(rhs)
        tests = np.concatenate(observed_shell_loads(form, r, edges, incidence, finite), axis=-1)
        H += dr * (W.T @ W)
        F += dr * (form.poisson_work_factor(tests).T @ W)
        if i % 16 == 0:
            print("Localized toroidal shell", i + 1, "/", len(old["radii"]), flush=True)
    # Same fields and integration weights must reproduce the old model.
    if qr == om["rule"]:
        np.testing.assert_allclose(
            H[:base, :base], old["all_current_gram"], rtol=4e-11, atol=2e-14
        )
        np.testing.assert_allclose(F[:, :base], old["all_circuit_flux"], rtol=4e-11, atol=2e-14)
    write_packet(
        output,
        dict(energy=H, flux=F),
        dict(
            geometry_sha256=gh,
            footprint_settings=settings,
            cell_panel_order=panel_order,
            rule=qr,
            parent_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def observe(
    folder,
    output,
    rule,
    levels,
    order,
    quadratic,
    new_paths=False,
    whole=False,
    refinement=None,
    prospective=False,
    parent_observer=None,
):
    """Measure ribbon flux independently from the localized FAC."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    new = rule in ("high", "higher")
    previous = "fine" if new else rule
    base, om = read_arrays(
        folder / f"open-cap-500km-flux-{previous}-20261125.npz",
        pr,
        keys=["flux", "endpoint_potential"],
    )
    assert om["geometry_sha256"] == gh
    options = {"high": (112, 48, 60, 288, 8, 24), "higher": (144, 64, 72, 352, 10, 30)}.get(
        rule, om["rule"]
    )
    degree, radial, angular, nv, panel, path_order = options
    radius = om["units"]["reference_radius_m"]
    paths = (
        independent_cap_paths(geo, radius, prospective=prospective)
        if new_paths or prospective
        else om["paths"]
    )
    nodes, spans = footprints(geo, paths, om["width_km"], radius, path_order)
    rebuild = new or new_paths or prospective
    if rebuild:
        nodes = nodes[len(paths) :]  # Only the finite circuits.
    caps, labels = CapFootprints.ring(
        geo, levels, order, quadratic=quadratic, whole=whole, refinement=refinement
    )
    h = SHBasis(degree, degree, legendre_method="scipy")
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    radii, weights = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    # The archived observer includes two voltage-selected currents that
    # are absent from the p3,m5 parent. The other columns are identical.
    from_sources = rebuild and (not whole or prospective)
    if parent_observer is not None:
        # At the same Green/Poisson resolution the old global-source
        # columns do not depend on the integration of the local cells.
        archive, am = read_arrays(parent_observer, pr, keys=["flux", "electric"])
        assert (
            am["paths"] == paths
            and am["geometry_sha256"] == gh
            and tuple(am["rule"]) == tuple(options)
        )
        assert am["width_km"] == om["width_km"]
        np.testing.assert_array_equal(labels, am["current_labels"])
        parent, direct = archive["flux"][:, : -len(labels)], archive["electric"]
        from_sources = False
    elif whole and refinement is not None and not prospective:
        # The old 676-current field was measured at this exact rule on
        # these same circuits. Only the appended sources require work.
        prefix = "new-paths" if new_paths else "independent"
        archive, am = read_arrays(
            folder
            / f"localized-cap-{prefix}-whole-quadratic-ring{levels}-{rule}-q{order}-20261125.npz",
            pr,
            keys=["flux", "electric"],
        )
        assert (
            am["paths"] == paths
            and am["geometry_sha256"] == gh
            and tuple(am["rule"]) == tuple(options)
        )
        nbase = len(am["current_labels"])
        np.testing.assert_array_equal(labels[:nbase], am["current_labels"])
        caps = CapFootprints(geo, caps.patches[-2 * caps.bands[-1][0] :])
        assert len(labels) - nbase == caps.count
        parent, direct = archive["flux"], archive["electric"]
    elif whole and not prospective:
        prefix = "new-paths" if new_paths else "independent"
        archived_order = {"coarse": 18, "fine": 26, "high": 32, "higher": 38}[rule]
        archive, am = read_arrays(
            folder
            / f"localized-cap-{prefix}-quadratic-ring{levels}-{rule}-q{archived_order}-20261125.npz",
            pr,
            keys=["flux", "electric"],
        )
        assert am["geometry_sha256"] == gh and am["paths"] == paths
        nlocal = len(am["current_labels"])
        np.testing.assert_array_equal(labels[:nlocal, :3], am["current_labels"])
        parent = archive["flux"][:, :-nlocal]
        direct = archive["electric"]
    elif from_sources:
        current, _ = parent_cap_sources(folder, geo, native, pr)
        parent = np.zeros((len(nodes), current["count"] + 90))
        direct = CapFootprints(geo, nodes).voltage_work(
            SHBasis(8, 8, min_degree=0, legendre_method="scipy")
        )
        if not (new_paths or prospective):
            np.testing.assert_allclose(
                direct, base["endpoint_potential"][8:], rtol=1e-11, atol=4e-12
            )
    else:
        parent = np.column_stack((base["flux"][:, :214], base["flux"][:, 216:]))
        direct = base["endpoint_potential"]
    local = np.zeros((len(nodes), caps.count))
    for i, (r, T, P) in enumerate(harmonic_flux_weights(geo, nodes, h, radial, radii, weights)):
        local += caps.harmonic_work(h, r, T, P)
        if from_sources:
            source, _ = shell_current_operator(
                geo, h, r, current, order=angular, longitudes=nv, method="ducc"
            )
            native_work = source.adjoint()(np.stack((T, np.zeros_like(T), P))).T
            jr, df = closed_rate_moments(geo, h, r, np.eye(90), bundles, panel + 2, nv, angular)
            closed = T.T @ jr + P.T @ df / np.sqrt(OUTER - r)
            parent += np.column_stack((native_work[:, :83], closed, native_work[:, 83:]))
        if i % 16 == 0:
            print("Independent local flux shell", i + 1, "/", len(radii), flush=True)
    if (
        parent_observer is None
        and whole
        and not prospective
        and refinement is None
        and order == archived_order
    ):
        # Same first band, same source quadrature, identical flux.
        # At other orders we deliberately remeasure this integral too.
        np.testing.assert_allclose(
            local[:, :nlocal], archive["flux"][:, -nlocal:], rtol=3e-8, atol=5e-11
        )
    write_packet(
        output,
        dict(flux=np.column_stack((parent, local)), electric=direct, endpoint_separation_km=spans),
        dict(
            scope=observe.__doc__,
            geometry_sha256=gh,
            paths=paths,
            width_km=om["width_km"],
            units=om["units"],
            longitudes=levels,
            current_labels=labels.tolist(),
            quadratic=quadratic,
            whole=whole,
            refinement=refinement,
            prospective=prospective,
            source_order=order,
            rule=options,
            finite_only=rebuild,
            provenance=pr,
        ),
        source=__file__,
    )


def solve_ring(
    folder,
    output,
    rule,
    levels,
    order,
    quadratic,
    whole=False,
    toroidal_field=None,
    poloidal_field=None,
    refinement=None,
):
    """Re-solve the nested trials; no measurement current is fitted."""
    pr = {}

    def packet(name, keys):
        return read_arrays(folder / (name + "-20261125.npz"), pr, keys=keys)

    cap, settings = footprint_trial(folder, levels, order, quadratic, whole, refinement)
    H0, hm = packet(
        "common-field-switch-p3m5-" + rule,
        ["mass", "kept", "source_work", "selected_seed", "arc_V", "flux", "current_rate"],
    )
    tag = f"quadratic-ring{levels}-{rule}-q{order}" if quadratic else f"ring{levels}-{rule}"
    if whole:
        tag = "whole-" + tag
    p, pm = read_arrays(
        poloidal_field or folder / f"localized-cap-P-{tag}-20261125.npz",
        pr,
        keys=["energy", "flux"],
    )
    if poloidal_field is not None:
        _, parent = packet(f"poloidal-all-physical-currents-{rule}", [])
        assert pm["rule"] == parent["rule"]
    t, tm = read_arrays(
        toroidal_field or folder / f"localized-cap-T-{tag}-20261125.npz",
        pr,
        keys=["energy", "flux"],
    )
    if toroidal_field is not None:
        _, parent = packet(f"regular-open-cap-p3m5-toroidal-{rule}", [])
        assert tm["parent_sha256"] == parent["sha256"]
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["selected_seed"],
    )
    base, om = packet("open-cap-500km-flux-fine", ["endpoint_potential"])
    gh = settings["geometry_sha256"]
    assert all(m["geometry_sha256"] == gh for m in (hm, pm, tm, om, dm))
    for m in (pm, tm):
        for key in ("current_labels", "longitudes", "held_out_paths", "width_km"):
            assert m["footprint_settings"][key] == settings[key]
    np.testing.assert_array_equal(drive["selected_seed"], H0["selected_seed"])
    n = len(H0["mass"])
    end = n + settings["train"]
    H = p["energy"] + t["energy"]
    flux = p["flux"] + t["flux"]
    np.testing.assert_allclose(H[:n, :n], H0["mass"], rtol=8e-11, atol=3e-14)
    np.testing.assert_allclose(flux[:, :n], H0["flux"], rtol=8e-11, atol=3e-14)
    electric = cap.voltage_work(SHBasis(8, 8, min_degree=0, legendre_method="scipy"))
    np.testing.assert_allclose(
        electric[settings["train"] :], base["endpoint_potential"][8:], rtol=1e-10, atol=3e-12
    )
    load = np.vstack((H0["source_work"], electric))
    unit = dm["RMS_step_mV_per_m"] * 1e-3 * om["units"]["reference_radius_m"]
    b_unit = om["units"]["magnetic_scale_T"] * om["units"]["reference_radius_m"] ** 2
    seeds = drive["selected_seed"]
    rates, rows, residuals, physical, missing = [], [], [], [], []
    labels = np.asarray(settings["current_labels"])
    trials = []
    nested_check = {}
    if refinement is None:
        rings = [0] + [s for s in (4, 8, 16, 32, 64) if s <= levels and levels % s == 0]
        families = [("pairs", 2)]
        if quadratic:
            families.extend([("transfers", 3), ("quadratic", 6)])
        for ring in rings:
            for family, count in families:
                use = (
                    (labels[:, 0] % (levels // ring) == 0) & (labels[:, 2] < count)
                    if ring
                    else np.zeros(len(labels), dtype=bool)
                )
                trials.append((ring, family, None, use))
    else:
        _, degree = refinement
        old = labels[:, 2] < 6
        power = np.array(cell_modes(degree))[labels[:, 2], :2]
        trials.append((levels, "old cover", None, old))
        for ia in range(2, degree + 1):
            for iv in range(2, degree + 1):
                trials.append(
                    (levels, "tensor", (ia, iv), old | ((power[:, 0] <= ia) & (power[:, 1] <= iv)))
                )
        # All old sources retain their order. The eight virtual tests
        # follow the enlarged trial and never enter a solve.
        old_end = n + old.sum()
        ix = np.r_[0:old_end, end : len(H)]
        for which, field, meta, stem in (
            ("P", p, pm, f"localized-cap-P-whole-quadratic-ring{levels}-{rule}-q48"),
            ("T", t, tm, f"localized-cap-T-cell-integrated-ring{levels}-{rule}-q22"),
        ):
            before, bm = packet(stem, ["energy"])
            assert bm["geometry_sha256"] == gh
            np.testing.assert_array_equal(labels[old], bm["footprint_settings"]["current_labels"])
            block = field["energy"][np.ix_(ix, ix)]
            if (
                meta["footprint_settings"]["source_order"]
                == bm["footprint_settings"]["source_order"]
            ):
                np.testing.assert_allclose(block, before["energy"], rtol=8e-10, atol=4e-14)
            nested_check[which] = float(
                np.linalg.norm(block - before["energy"]) / np.linalg.norm(before["energy"])
            )
    previous = {}
    for ring, family, orders, use in trials:
        keep = np.r_[H0["kept"], n + np.flatnonzero(use)]
        A = H[np.ix_(keep, keep)]
        scale = np.sqrt(A.diagonal())
        a = A / np.outer(scale, scale)
        L = cho_factor(a, lower=True)
        rhs = -load[keep] / scale[:, None]
        rate = np.zeros((end, load.shape[1]))
        rate[keep] = cho_solve(L, rhs) / scale[:, None]
        eq = np.linalg.norm(A @ rate[keep] + load[keep]) / np.linalg.norm(load[keep])
        local_residual = unit * (load[end:] + H[end:, :end] @ rate) @ seeds
        all_paths = (H0["arc_V"] + unit * flux[:, :end] @ rate) @ seeds
        # Distance of each withheld *test field* to the evolving space
        # in its magnetic energy, independent of both input drives.
        cross = H[end:, keep] / scale
        missing_gram = H[end:, end:] - cross @ cho_solve(L, cross.T)
        relative = missing_gram.diagonal() / H.diagonal()[end:]
        if np.min(eigvalsh(missing_gram)) < 0:
            raise ArithmeticError("Negative energy in the held-out field complement.")
        step = rate @ seeds
        energy = np.sum(step * (H[:end, :end] @ step), axis=0)
        gain = None
        prior = previous.get("old cover" if refinement is not None else family)
        if prior is not None:
            diff = step - prior
            gain = np.sum(diff * (H[:end, :end] @ diff), axis=0) / energy
            if refinement is not None:
                old_norm = np.sum(prior * (H[:end, :end] @ prior), axis=0)
                np.testing.assert_allclose(old_norm / energy + gain, 1, atol=3e-8, rtol=0)
        elif not np.any(use):
            np.testing.assert_allclose(
                unit * flux[:, :end] @ step,
                b_unit * H0["flux"] @ H0["current_rate"] @ seeds,
                rtol=1e-6,
                atol=1e-4,
            )
        previous[family] = step
        rows.append(
            dict(
                ring=ring,
                family=family,
                tensor_degrees=orders,
                current_count=len(keep),
                relative_equation=float(eq),
                finite_upper_RMS_V=np.sqrt(np.mean(local_residual**2, axis=0)).tolist(),
                finite_closed_RMS_V=np.sqrt(np.mean(all_paths[12:] ** 2, axis=0)).tolist(),
                minimum_scaled_energy=float(eigvalsh(a, subset_by_index=[0, 0])[0]),
                unresolved_fraction_of_test_energy=relative.tolist(),
                added_fraction_of_rate_energy=None if gain is None else gain.tolist(),
            )
        )
        rates.append(rate)
        residuals.append(local_residual)
        physical.append(all_paths)
        missing.append(missing_gram)
    write_packet(
        output,
        dict(
            rate=rates,
            selected_seed=seeds,
            work=load,
            finite_upper_V=residuals,
            original_circuits_V=physical,
            missing_test_gram=missing,
        ),
        dict(
            scope=solve_ring.__doc__,
            rows=rows,
            geometry_sha256=gh,
            units=om["units"],
            voltage_unit=unit,
            toroidal_cell_panel_order=tm.get("cell_panel_order"),
            poloidal_source_order=pm["footprint_settings"]["source_order"],
            old_energy_block_relative_difference=nested_check,
            footprint_settings=settings,
            rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )
    for r in rows:
        print(r["ring"], r["current_count"], r["finite_upper_RMS_V"])


def geometry_check(folder, output, whole=False):
    """Check FAC transport against IGRF on the actual source region."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    field = igrf_snapshot()
    rows = []
    points = (0, 0.25, 0.5, 0.75, 1)
    for na, nv in ((18, 64), (34, 128)):
        z, w = roots_legendre(na)
        halfwidth = np.pi / 4 if whole else np.pi / 16
        aa, vv = np.meshgrid((1 + z) * halfwidth, 2 * np.pi * np.arange(nv) / nv, indexing="ij")
        a, v = aa.ravel(), vv.ravel()
        weight = np.repeat(w, nv)[:, None]
        flux = []
        tilt = []
        for f in points:
            X, J = tube_jacobian(geo["cap"], np.c_[a, v, np.full(len(a), f)])
            B = field(X)[0]
            tangent = J[:, 2]
            tilt.append(
                np.linalg.norm(np.cross(B, tangent), axis=-1)
                / (np.linalg.norm(B, axis=-1) * np.linalg.norm(tangent, axis=-1))
            )
            flux.append(np.einsum("plc,plc->pl", B, np.cross(J[:, 0], J[:, 1])))
        flux = np.array(flux)
        tilt = np.array(tilt)
        frac = np.sqrt(
            np.sum(weight * (flux - flux[0]) ** 2, axis=(1, 2)) / np.sum(weight * flux[0] ** 2)
        )
        rows.append(
            dict(
                angles=na,
                longitudes=nv,
                line_fraction=points,
                maximum_sine_current_field_angle=tilt.max(axis=(1, 2)).tolist(),
                transported_magnetic_flux_relative_RMS=frac.tolist(),
            )
        )
    # At the outer grazing circle B·dS vanishes. Compare its actual
    # order with the first band's cubic edge before enriching alpha.
    angles = 0.005 * 2.0 ** np.arange(6)
    aa, vv = np.meshgrid(angles, 2 * np.pi * np.arange(48) / 48, indexing="ij")
    X, J = tube_jacobian(geo["cap"], np.c_[aa.ravel(), vv.ravel(), np.zeros(aa.size)])
    B = field(X)[0]
    area_flux = np.sum(B * np.cross(J[:, 0], J[:, 1]), axis=-1).reshape(len(angles), 48, 2)
    envelope = (1 - (2 * angles / (np.pi / 8) - 1) ** 2) ** 3
    bounded_current = envelope[:, None, None] / np.abs(area_flux)
    slopes = [
        np.quantile(np.diff(np.log2(np.abs(u)), axis=0), [0, 0.5, 1], axis=(1, 2)).tolist()
        for u in (area_flux, bounded_current)
    ]
    write_packet(
        output,
        dict(
            apex_angle=a,
            apex_longitude=v,
            flux_per_label_area=flux,
            sine_alignment=tilt,
            grazing_angles=angles,
            grazing_upper_flux_per_label_area=area_flux,
            first_band_envelope=envelope,
        ),
        dict(
            scope=geometry_check.__doc__,
            geometry_sha256=gh,
            whole=whole,
            rules=rows,
            grazing_log2_slopes_min_median_max=slopes,
            grazing_quantities=[
                "abs(B0 · (X_a × X_v))",
                "first-band current envelope divided by that flux",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("geometry", help=geometry_check.__doc__)
    command.set_defaults(action=geometry_check)
    command.add_argument(
        "--whole", action="store_true", help="Check the entire upper-connected cap."
    )
    for arg in ("folder", "output"):
        command.add_argument(arg, type=Path)
    for action in (poloidal, toroidal, observe, solve_ring):
        cmd = commands.add_parser(action.__name__, help=action.__doc__)
        cmd.set_defaults(action=action)
        for arg in ("folder", "output"):
            cmd.add_argument(arg, type=Path)
        cmd.add_argument(
            "--rule",
            choices=["coarse", "fine", "high", "higher"]
            if action is observe
            else ["coarse", "fine"],
            required=True,
        )
        cmd.add_argument("--levels", type=int, required=True)
        cmd.add_argument(
            "--whole", action="store_true", help="Extend local currents over both complete caps."
        )
        if action is observe:
            cmd.add_argument(
                "--parent-observer",
                type=Path,
                help="Remeasure all local currents but reuse the common global source flux on identical paths and field rule.",
            )
            paths = cmd.add_mutually_exclusive_group()
            paths.add_argument(
                "--new-paths", action="store_true", help="Measure sixteen new upper circuits."
            )
            paths.add_argument(
                "--prospective",
                action="store_true",
                help="Measure sixteen untouched circuits in and beyond the target band.",
            )
        if action in (poloidal, toroidal, observe, solve_ring):
            cmd.add_argument(
                "--refine",
                dest="refinement",
                nargs=2,
                type=int,
                metavar=("BAND", "DEGREE"),
                help="Add neutral tensor-product current profiles inside this band.",
            )
        if action is toroidal:
            shell = cmd.add_mutually_exclusive_group()
            shell.add_argument(
                "--panel-order",
                type=int,
                default=14,
                help="Integrate each meridional spline span; use exact Fourier moments.",
            )
            shell.add_argument(
                "--sampled-shell",
                dest="panel_order",
                action="store_const",
                const=None,
                help="Reproduce the historical point-sampled shell control.",
            )
        if action is solve_ring:
            cmd.add_argument(
                "--poloidal-field",
                type=Path,
                help="Use this specified poloidal work field in the re-solve.",
            )
            cmd.add_argument(
                "--toroidal-field",
                type=Path,
                help="Use this specified toroidal work field in the re-solve.",
            )
        cmd.add_argument("--order", type=int, required=True)
        cmd.add_argument(
            "--quadratic",
            action="store_true",
            help="Permit patch flux transfer and quadratic profiles.",
        )
    args = vars(parser.parse_args())
    args.pop("action")(**args)
