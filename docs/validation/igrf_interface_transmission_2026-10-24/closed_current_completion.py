"""Extend the closed FACs in apex and longitude independently.

Keep the 1,940-current switch, both boundary laws and the original
observers. The added trial is the ordinary next two orders of the
existing global closed return I(u,v), not the four withheld ribbons.
Its FAC is ±∂I/∂u on the two legs; I vanishes at both apex limits.
Compute only the new self and mutual magnetic work.
"""

import argparse
from pathlib import Path

import numpy as np
from cap_toroidal_observer import physical_current_pairings
from common_poloidal_field import field_work, radial_trial
from experiments.igrf.closed_tube_currents import (
    closed_shell_source_moments,
    meridional_shell_load,
    meridional_transport,
)
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from global_current_refinement import extension_modes
from grazing_closed_flux import poloidal_weights, toroidal_weights
from grazing_current_observation import grouped_flux, physical_flux_rows
from grazing_current_solve import field_columns, poloidal_bands, resolved_current_energy
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from open_cap_observer import footprints, harmonic_flux_weights
from regular_cap_enrichment import parent_cap_sources, regular_cap_modes
from regular_cap_magnetic_work import bundle_loads, closed_shell_loads
from regular_cap_weak_faraday import closed_shell_nodes
from scipy.linalg import cho_solve, cholesky, solve_triangular, svdvals
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from shell_current import shell_current_source


def trial_modes():
    """Three parent controls followed by all additions up to (5,5)."""
    p, phase = np.indices((6, 11)).reshape(2, -1)
    az = (phase + 1) // 2
    controls = [(0, 0), (2, 1), (3, 6)]
    selected = np.r_[[u * 11 + v for u, v in controls], np.flatnonzero((p > 3) | (az > 3))]
    # Original closed coordinates: five compact, original meridional,
    # longitude and local returns, then the extended meridional modes.
    extra, _ = extension_modes()
    raw = np.r_[np.flatnonzero(~extra), np.flatnonzero(extra)]
    parent = np.r_[88:103, 144:157][np.argsort(raw)]
    return selected, np.c_[p[selected], phase[selected]], parent[[7 * u + v for u, v in controls]]


def assemble(folder, output, component, *, exchange=None, field_degree=72, shell_rule="refined"):
    """One physical field for the cross work, new energy and flux."""
    pr = {}

    def packet(name, keys):
        return read_arrays(folder / (name + ".npz"), pr, keys=keys)

    geo, native, training, gh = physical_current_sources(folder, pr)
    _, wm = packet("five-closed-circuits-field-weights-r36-q40-20261119", [])
    assert wm["geometry_sha256"] == gh
    probes = [ClosedRibbonBundle(**u) for u in wm["bundles"]]
    idx, labels, controls = trial_modes()
    cap, cm = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cm["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    new = len(idx)
    work_columns = np.arange(new)
    prior_exists = field_degree == 72 if component == "poloidal" else shell_rule == "refined"
    if exchange is not None:
        labels = np.vstack(
            (
                np.column_stack((np.zeros(new, int), labels)),
                np.column_stack((np.ones(len(exchange.labels), int), exchange.labels)),
            )
        )
        new = len(labels)
        # The previous 38 fields have already been paired with all 1,955
        # old currents. Recompute three controls and every new pair.
        work_columns = np.r_[: len(controls), len(idx) : new] if prior_exists else np.arange(new)
    self_work = np.zeros((new, new))
    flux = np.zeros((len(probes), new))
    if component == "toroidal":
        full, _ = parent_cap_sources(folder, geo, native, pr)
        radial, rm = packet("regular-open-cap-p3m5-toroidal-fine-20261125", ["radii", "weights"])
        ref, tm = packet(f"cap-trace-T-{shell_rule}-20261125", ["energy", "flux"])
        assert rm["geometry_sha256"] == tm["geometry_sha256"] == gh
        end = len(ref["energy"]) - len(cm["held_out_paths"])
        cross = np.zeros((end, new))
        for i, (r, dr) in enumerate(zip(radial["radii"], radial["weights"], strict=True)):
            src = shell_current_source(geo, full, r, tm["rule"])
            form = src.form
            form.factor()
            weak = meridional_shell_load(form, r, 5, 5, quadrature_order=tm["rule"][-1])[..., idx]
            if exchange is not None:
                weak = np.concatenate(
                    (weak, exchange.shell_load(form, r, tm["rule"][-1])), axis=-1
                )
            psi = form.solve(weak)
            flat = psi.reshape(-1, new)
            self_work += dr * (weak.reshape(flat.shape).T @ flat)
            old = closed_shell_loads(form, r, tm["rule"][-1], training)
            cross[:, work_columns] += (
                dr
                * physical_current_pairings(
                    src, psi[..., work_columns], old, cap.shell_load(form, r)
                ).T
            )
            flux += dr * bundle_loads(form, r, probes).reshape(len(flat), -1).T @ flat
            if i % 24 == 0:
                print("Closed toroidal work", i + 1, "/", len(radial["radii"]), flush=True)
        reference = ref["energy"][:end, controls]
        perimeter = ref["flux"][12:, controls]
    else:
        _, pm = packet("cap-trace-P-fine-q64-L49-72-20261125", [])
        _, panels, panel, angular, nv = pm["rule"]
        degree = field_degree
        h = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(h.n)
        N, omega = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
        edges = [u for c in training[:5] for u in (c.apex - c.du, c.apex + c.du)]
        edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
        b, rr, w = radial_trial(panels, edges, panel)
        V, D = b(rr), b(rr, nu=1)
        K0, K1 = D.T @ (w[:, None] * D), V.T @ ((w / rr**2)[:, None] * V)
        loads = np.zeros((V.shape[1], len(ell), new))

        def transport(u, v):
            return None, meridional_transport(u, v, 5, 5)[1][:, idx]

        for i, (r, dr) in enumerate(zip(rr, w, strict=True)):
            t = np.sqrt(OUTER - r)
            _, df = closed_shell_source_moments(
                geo, h, transport, t, *closed_shell_nodes(r, panel + 2, nv), components=("df",)
            )
            if exchange is not None:
                _, local_df = exchange.shell_moments(geo, h, r, panel + 2, 24, ("df",))
                df = np.column_stack((df, local_df))
            for j in np.flatnonzero(V[i]):
                loads[j] -= (V[i, j] * r * dr / t) * df
        field = np.empty_like(loads)
        for lev in np.unique(ell):
            use = ell == lev
            n = lev * (lev + 1)
            s, W = field_work(K0 + n * K1, loads[:, use].reshape(len(K0), -1))
            field[:, use] = s.reshape(len(K0), -1, new)
            W = W.reshape(-1, new)
            self_work += (4 * np.pi * n / (2 * lev + 1)) * (W.T @ W)
        a, _ = packet(
            "five-closed-circuits-field-weights-r36-q40-20261119",
            ["radii", "radial_flux", "degrees", "orders"],
        )
        keep = a["degrees"] <= degree
        np.testing.assert_array_equal(a["orders"][keep], h.m)
        for j, (r, mom) in enumerate(zip(a["radii"], a["radial_flux"][:, :, keep], strict=True)):
            row = b(r).T @ (mom * N / r[:, None] ** 2)
            flux[j] = row.ravel() @ field.reshape(-1, new)
        basis, modes, _ = regular_cap_modes(folder, geo, pr)
        global_sources = ((native, 128), (basis.coordinates(modes), angular))
        end = native["count"] + 90 + global_sources[1][0]["count"] + cap.count
        cross = np.zeros((end, new))
        local = grouped_flux(cap)
        for i, (r, dr) in enumerate(zip(rr, w, strict=True)):
            # Against every old source integrate -r j_DF times the
            # new s, with Ω_l l(l+1) from the magnetic energy.
            s = (V[i] @ field.reshape(len(K0), -1)).reshape(len(ell), new)
            P = (-r * dr * omega * N)[:, None] * s
            P = P[:, work_columns]
            cross[:, work_columns] += physical_flux_rows(
                geo,
                h,
                r,
                np.zeros_like(P),
                P,
                global_sources,
                training,
                local,
                shell_rule=(angular, nv, panel + 2),
            ).T
            if i % 24 == 0:
                print("Closed poloidal mutual work", i + 1, "/", len(rr), flush=True)
        reference, perimeter = (
            np.zeros((end, len(controls))),
            np.zeros((len(probes), len(controls))),
        )
        nf = end + len(cm["held_out_paths"])
        for stem, prefix in poloidal_bands(degree):
            ref, meta = packet(stem + "-20261125", [prefix + "energy", prefix + "flux"])
            cols = field_columns(nf, meta["inherited_orders"], 128)
            reference += ref[prefix + "energy"][np.ix_(cols[:end], cols[controls])]
            perimeter += ref[prefix + "flux"][12:, cols[controls]]
    previous = {}
    if exchange is not None and prior_exists:
        stem = "closed-global-5x5-" + ("T" if component == "toroidal" else "P") + "-20261125"
        prior, prior_meta = packet(stem, ["labels", "self_work", "closed_flux", "cross"])
        assert prior_meta["geometry_sha256"] == gh
        np.testing.assert_array_equal(labels[: len(idx), 1:], prior["labels"])
        np.testing.assert_allclose(
            self_work[: len(idx), : len(idx)], prior["self_work"], rtol=2e-8, atol=2e-12
        )
        np.testing.assert_allclose(
            flux[:, : len(idx)], prior["closed_flux"], rtol=2e-8, atol=2e-12
        )
        cross[:, len(controls) : len(idx)] = prior["cross"][:, len(controls) :]
    if exchange is not None:
        previous = dict(
            sectors=len(exchange.centres),
            apex_knot_indices=exchange.apex_centres.tolist(),
            previous_fields=len(idx),
            sources="A(u)G'(v), A=w or U_i-w",
            poloidal_degree=field_degree if component == "poloidal" else None,
            toroidal_rule=tm["rule"] if component == "toroidal" else None,
            exchange_source_rule="exact longitude moments"
            if component == "toroidal"
            else [panel + 2, 24],
        )
    # Controls are ordinary parent fields; checking all 1,955 mutual
    # entries catches a sign, quadrature or source-order mismatch.
    error = np.linalg.norm(cross[:, : len(controls)] - reference) / np.linalg.norm(reference)
    np.testing.assert_allclose(cross[:, : len(controls)], reference, rtol=2e-8, atol=2e-12)
    np.testing.assert_allclose(flux[:, : len(controls)], perimeter, rtol=2e-8, atol=2e-12)
    np.testing.assert_allclose(self_work[: len(controls)], cross[controls], rtol=2e-8, atol=2e-12)
    write_packet(
        output,
        dict(labels=labels, controls=controls, cross=cross, self_work=self_work, closed_flux=flux),
        dict(
            scope=__doc__
            if exchange is None
            else "Full-circle matched closed FAC transfer and apex redistribution, with unchanged boundary work.",
            component=component,
            geometry_sha256=gh,
            closed_bundles=wm["bundles"],
            parent_controls_relative=error,
            provenance=pr,
            **previous,
        ),
        source=__file__,
    )


def solve(folder, output, *, exchange=None, field_degree=72, shell_rule="refined"):
    """Re-solve the old and new currents together without fitting E."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    suffix = "" if field_degree == 48 else f"-L{field_degree}"
    a, seed = packet("cap-trace-switch-fine-refined-q64-i128" + suffix, ["rate", "work"])
    old = a["rate"][-1]
    unit = seed["voltage_unit"]
    ix, H = resolved_current_energy(folder, pr, degree=field_degree, shell_rule=shell_rule)
    take = ["cross", "self_work", "closed_flux", "labels", "controls"]
    stem = "closed-global-5x5" if exchange is None else "closed-exchange"
    p, pm = packet(stem + "-P" + (f"-L{field_degree}" if field_degree != 72 else ""), take)
    t, tm = packet(stem + ("-T" if shell_rule == "refined" else "-T-" + shell_rule), take)
    assert seed["geometry_sha256"] == pm["geometry_sha256"] == tm["geometry_sha256"]
    assert pm["closed_bundles"] == tm["closed_bundles"]
    _, modes, controls = trial_modes()
    if exchange is not None:
        modes = np.vstack(
            (
                np.column_stack((np.zeros(len(modes), int), modes)),
                np.column_stack((np.ones(len(exchange.labels), int), exchange.labels)),
            )
        )
    for field in (p, t):
        np.testing.assert_array_equal(modes, field["labels"])
        np.testing.assert_array_equal(controls, field["controls"])
    nc = len(controls)
    labels = modes[nc:]
    B = (p["cross"] + t["cross"])[ix, nc:]
    K = (p["self_work"] + t["self_work"])[nc:, nc:]
    # Eliminate the old block by its positive magnetic factor. The
    # Schur complement is physical work of the orthogonal remainder;
    # no inverse, singular-value truncation or fitted voltage.
    d, dn = np.sqrt(H.diagonal()), np.sqrt(K.diagonal())
    C = cholesky(H / np.outer(d, d), lower=True)
    if shell_rule != "refined":
        # There is no saved parent rate for the crossed field rules.
        # Start each current enlargement from the solution of *its*
        # physical work equation, not from the finer toroidal rate.
        old = np.zeros_like(old)
        old[ix] = cho_solve((C, True), -a["work"][ix] / d[:, None]) / d[:, None]
    U = solve_triangular(C, B / np.outer(d, dn), lower=True)
    S = K / np.outer(dn, dn) - U.T @ U
    response = solve_triangular(C, U, lower=True, trans="T") * dn / d[:, None]
    load = -(B.T @ old[ix]) / dn[:, None]
    tf, shell = packet("cap-trace-T-" + shell_rule, ["flux"])
    nf = tf["flux"].shape[1]
    F = tf["flux"][12:, : len(old)].copy()
    for stem, prefix in poloidal_bands(field_degree):
        f, meta = packet(stem, [prefix + "flux"])
        cols = field_columns(nf, meta["inherited_orders"], 128)[: len(old)]
        F += f[prefix + "flux"][12:, cols]
    added_flux = (p["closed_flux"] + t["closed_flux"])[:, nc:]
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert dm["geometry_sha256"] == pm["geometry_sha256"]
    L = cholesky(drive["physical_drive_gram"], lower=True)
    if exchange is None:
        az = (labels[:, 1] + 1) // 2
        radial, angular = labels[:, 0] > 3, az > 3
        masks = {
            "parent": np.zeros(len(labels), bool),
            "apex": radial & ~angular,
            "longitude": ~radial & angular,
            "apex+longitude": radial ^ angular,
            "tensor": radial | angular,
        }
    else:
        family, radial, sector = labels.T
        baseline = family == 0
        masks = {"original": np.zeros(len(labels), bool), "tensor": baseline}
        for mode in (0, *exchange.apex_centres):
            name = "transfer" if mode == 0 else f"redistribute-{mode}"
            masks[name] = baseline | (radial == mode)
        masks["redistribute-all"] = baseline | (radial != 0)
        # Equal-size interleaved coverage, chosen without a probe.
        for parity, name in enumerate(("even sectors", "odd sectors")):
            masks[name] = baseline | ((radial != 0) & (sector % 2 == parity))
        masks["combined"] = np.ones(len(labels), bool)
    rates, volts, results, energy_changes = [], [], [], []
    for name, selected in masks.items():
        extra = np.zeros_like(load)
        if np.any(selected):
            chol = cholesky(S[np.ix_(selected, selected)], lower=True)
            extra[selected] = cho_solve((chol, True), load[selected]) / dn[selected, None]
        resolved = old.copy()
        resolved[ix] -= response @ extra
        residual = H @ resolved[ix] + B @ extra + a["work"][ix]
        new_eq = (B.T @ resolved[ix] + K @ extra)[selected]
        relative = np.linalg.norm(np.vstack((residual, new_eq))) / np.linalg.norm(a["work"][ix])
        # The field adjustment is H-orthogonal to the complete parent
        # space. Its energy must equal the change in applied work,
        # including every old/new mutual. This is a rate, not a
        # magnetic energy balance over time.
        scaled = dn[:, None] * extra
        gain = scaled.T @ (S @ scaled)
        applied_change = (old[ix] - resolved[ix]).T @ a["work"][ix]
        energy_error = np.linalg.norm(gain - applied_change) / np.linalg.norm(
            old[ix].T @ a["work"][ix]
        )
        if max(relative, energy_error) > 1e-8:
            raise ArithmeticError(
                "Nested magnetic solve does not reproduce its equations and work."
            )
        energy_changes.append(gain)
        perimeters = unit * (F @ resolved + added_flux @ extra)
        Z = solve_triangular(L, perimeters.T, lower=True).T
        rates.append(np.vstack((resolved, extra)))
        volts.append(perimeters)
        results.append(
            dict(
                space=name,
                added=int(selected.sum()),
                retained_current_count=len(ix) + int(selected.sum()),
                equation_relative=relative,
                orthogonal_energy_vs_applied_relative=energy_error,
                held_four_rms_V=float(svdvals(Z[1:])[0] / 2),
                individual_maximum_V=np.linalg.norm(Z, axis=1).tolist(),
            )
        )
    if exchange is not None and field_degree == 72 and shell_rule == "refined":
        previous, m = packet("closed-global-5x5-nested-switch", ["rate"])
        assert m["geometry_sha256"] == pm["geometry_sha256"]
        nold = previous["rate"].shape[1]
        np.testing.assert_allclose(rates[1][:nold], previous["rate"][-1], rtol=3e-8, atol=3e-10)
        np.testing.assert_array_equal(rates[1][nold:], 0)
    write_packet(
        output,
        dict(
            rate=np.array(rates),
            active_additions=np.array(list(masks.values())),
            closed_flux_rate_V=np.array(volts),
            labels=labels,
            scaled_schur=S,
            orthogonal_rate_energy=np.array(energy_changes),
        ),
        dict(
            scope=__doc__,
            geometry_sha256=pm["geometry_sha256"],
            closed_bundles=pm["closed_bundles"],
            results=results,
            current_trial="global meridional" if exchange is None else "full-circle exchange",
            poloidal_degree=field_degree,
            toroidal_rule=shell["rule"],
            voltage_unit=unit,
            provenance=pr,
        ),
        source=__file__,
    )


def observe_cap(folder, output, group):
    """Check that closed-current refinements preserve the open gate."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    geo, _, training, gh = physical_current_sources(folder, pr)
    f, base = packet(f"cap-trace-observer-{group}-higher", ["flux", "electric"])
    old, om = packet(f"cap-trace-native-flux-{group}", ["flux"])
    band, bm = packet(f"cap-trace-observer-{group}-increment", ["increment"])
    _, pm = packet(f"cap-band1-tensor5-{group}-higher-q80", [])
    assert all(m["geometry_sha256"] == gh and m["paths"] == pm["paths"] for m in (base, om, bm))
    old_flux = f["flux"][-1].copy()
    old_flux[:, :83] = old["flux"][-1]
    old_flux += band["increment"]
    cut, radial, angular, nv, panel, path_order = pm["rule"]
    assert cut + 1 == bm["degrees"][0]
    h = SHBasis(bm["degrees"][1], bm["degrees"][1], legendre_method="scipy")
    paths = pm["paths"]
    nodes, _ = footprints(
        geo, paths, pm["width_km"], pm["units"]["reference_radius_m"], path_order
    )
    edges = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
    rr, w = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    idx, labels, controls = trial_modes()

    def transport(u, v):
        return None, meridional_transport(u, v, 5, 5)[1][:, idx]

    extra = np.zeros((len(paths), len(idx)))
    for i, (r, T, P) in enumerate(
        harmonic_flux_weights(geo, nodes[len(paths) :], h, radial, rr, w)
    ):
        t = np.sqrt(OUTER - r)
        jr, df = closed_shell_source_moments(
            geo, h, transport, t, *closed_shell_nodes(r, panel + 2, nv)
        )
        extra += T.T @ jr + P.T @ df / t
        if i % 32 == 0:
            print("Held-out cap", group, i + 1, "/", len(rr), flush=True)
    np.testing.assert_allclose(
        extra[:, : len(controls)], old_flux[:, controls], rtol=2e-8, atol=3e-13
    )
    write_packet(
        output,
        dict(
            added_flux=extra[:, len(controls) :],
            parent_flux=old_flux,
            electric=f["electric"],
            labels=labels[len(controls) :],
        ),
        dict(
            scope=observe_cap.__doc__,
            paths=paths,
            geometry_sha256=gh,
            degree=int(h.max_degree),
            provenance=pr,
        ),
        source=__file__,
    )


def check_cap(folder, output):
    """Measure all forty original paths again after each re-solve."""
    pr = {}
    a, m = read_arrays(
        folder / "closed-global-5x5-nested-switch-20261125.npz", pr, keys=["rate", "labels"]
    )
    d, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    orig, ref = read_arrays(
        folder / "cap-trace-faraday-and-current-20261125.npz", pr, keys=["residual_V"]
    )
    assert m["geometry_sha256"] == dm["geometry_sha256"] == ref["geometry_sha256"]
    L = cholesky(d["physical_drive_gram"], lower=True)
    flux = []
    electric = []
    paths = []
    for group in ("original", "new", "fresh"):
        o, meta = read_arrays(
            folder / f"closed-global-5x5-observer-{group}-20261125.npz",
            pr,
            keys=["parent_flux", "added_flux", "electric", "labels"],
        )
        assert meta["geometry_sha256"] == m["geometry_sha256"]
        np.testing.assert_array_equal(a["labels"], o["labels"])
        paths += meta["paths"]
        flux.append(np.column_stack((o["parent_flux"], o["added_flux"])))
        electric.append(o["electric"])
    E = m["voltage_unit"] * np.vstack(electric)
    R = E + m["voltage_unit"] * (np.vstack(flux) @ a["rate"])
    np.testing.assert_allclose(R[0], orig["residual_V"][-1, -1, -1], rtol=2e-7, atol=2e-7)

    def maximum(matrix):
        return svdvals(solve_triangular(L, matrix.T, lower=True).T)[0] / np.sqrt(len(matrix))

    ratio = [
        [maximum(y) / maximum(e) for y, e in zip(np.split(r, 5), np.split(E, 5), strict=True)]
        for r in R
    ]
    write_packet(
        output,
        dict(residual_V=R, applied_V=E),
        dict(
            scope=check_cap.__doc__,
            geometry_sha256=m["geometry_sha256"],
            paths=paths,
            spaces=[z["space"] for z in m["results"]],
            groups=ref["groups"],
            maximum_defect_over_maximum_applied=ratio,
            provenance=pr,
        ),
        source=__file__,
    )


def observe_closed(folder, output, degree):
    """Measure both flux components of the added FACs independently."""
    pr = {}
    geo, _, training, gh = physical_current_sources(folder, pr)
    obs, meta = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz",
        pr,
        keys=["radii", "radial_flux", "degrees", "orders"],
    )
    assert meta["geometry_sha256"] == gh
    probes = [ClosedRibbonBundle(**u) for u in meta["bundles"]]
    h = SHBasis(degree, degree, legendre_method="scipy")
    keep = obs["degrees"] <= degree
    np.testing.assert_array_equal(obs["degrees"][keep], h.n)
    np.testing.assert_array_equal(obs["orders"][keep], h.m)
    idx, labels, controls = trial_modes()

    def transport(u, v):
        return None, meridional_transport(u, v, 5, 5)[1][:, idx]

    result = {}
    edges = [u for b in (*training[:5], *probes) for u in (b.apex - b.du, b.apex + b.du)]
    for kind in ("poloidal", "toroidal"):
        pol = kind == "poloidal"
        if pol:
            rr, weights = poloidal_weights(h.n, obs["radii"], obs["radial_flux"][:, :, keep], 80)
        else:
            rr, weights = gap_shell_quadrature(80, apex_edges=edges, min_panel_order=8)
        F = np.zeros((len(probes), len(idx)))
        for r, w in zip(rr, weights, strict=True):
            if not pol and r >= max(b.apex + b.du for b in probes):
                continue
            t = np.sqrt(OUTER - r)
            jr, df = closed_shell_source_moments(
                geo,
                h,
                transport,
                t,
                *closed_shell_nodes(r, 12, 352),
                components=("df",) if pol else ("radial",),
            )
            if pol:
                F += w.T @ df / t
            else:
                F += toroidal_weights(geo, h, r, w, probes, meta["arc_order"]).T @ jr
        result[kind] = F
    write_packet(
        output,
        dict(**result, labels=labels, controls=controls),
        dict(
            scope=observe_closed.__doc__,
            degree=degree,
            geometry_sha256=gh,
            bundles=meta["bundles"],
            provenance=pr,
        ),
        source=__file__,
    )


def check_closed(folder, output, degree):
    """Measure the updated rates; never reuse the old rates' errors."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    a, am = packet("closed-global-5x5-nested-switch", ["rate", "labels"])
    added, m = packet(
        f"closed-global-5x5-closed-L{degree}", ["poloidal", "toroidal", "labels", "controls"]
    )
    d, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(d["physical_drive_gram"], lower=True)
    cc = added["controls"]
    np.testing.assert_array_equal(a["labels"], added["labels"][len(cc) :])
    volts = {}
    for kind in ("poloidal", "toroidal"):
        parent, pm = packet(f"cap-trace-closed-{kind}-L{degree}-r80", ["flux"])
        assert (
            dm["geometry_sha256"]
            == am["geometry_sha256"]
            == m["geometry_sha256"]
            == pm["geometry_sha256"]
        )
        assert m["bundles"] == pm["bundles"] == am["closed_bundles"]
        np.testing.assert_allclose(
            added[kind][:, : len(cc)], parent["flux"][:, cc], rtol=2e-8, atol=3e-13
        )
        F = np.column_stack((parent["flux"], added[kind][:, len(cc) :]))
        volts[kind] = am["voltage_unit"] * (F @ a["rate"])
    total = volts["total"] = volts["poloidal"] + volts["toroidal"]
    Z = [solve_triangular(L, z.T, lower=True).T for z in total]
    write_packet(
        output,
        volts,
        dict(
            scope=check_closed.__doc__,
            degree=degree,
            spaces=[item["space"] for item in am["results"]],
            geometry_sha256=m["geometry_sha256"],
            bundles=m["bundles"],
            held_four_rms_V=[float(svdvals(z[1:])[0] / 2) for z in Z],
            individual_maximum_V=[np.linalg.norm(z, axis=1).tolist() for z in Z],
            provenance=pr,
        ),
        source=__file__,
    )


def fixed_drives(folder, output):
    """Compare two fixed drives and two independent flux observers."""
    pr = {}
    vols = {}
    for degree in (72, 144):
        volts, meta = read_arrays(
            folder / f"closed-global-5x5-independent-closed-L{degree}-20261125.npz",
            pr,
            keys=["poloidal", "toroidal", "total"],
        )
        vols[degree] = volts
        if degree == 72:
            coarse = meta
        else:
            assert all(meta[k] == coarse[k] for k in ("geometry_sha256", "bundles", "spaces"))
    d, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert dm["geometry_sha256"] == meta["geometry_sha256"]
    G = d["physical_drive_gram"]
    L = cholesky(G, lower=True)
    # Z maps a unit drive to volts on the four unfitted loops.
    Z = {
        degree: np.array([solve_triangular(L, v[1:].T, lower=True).T for v in obs["total"]])
        for degree, obs in vols.items()
    }
    directions = np.array([np.linalg.svd(z, full_matrices=False)[2][0] for z in Z[144][[0, -1]]])
    directions *= np.sign(directions[np.arange(2), np.abs(directions).argmax(axis=1)])[:, None]
    drives = solve_triangular(L, directions.T, lower=True, trans="T")
    np.testing.assert_allclose(np.diag(drives.T @ G @ drives), 1)
    signed = {kind: v @ drives for kind, v in vols[144].items()}
    rms = np.linalg.norm(signed["total"][:, 1:], axis=1) / 2
    np.testing.assert_allclose(rms[[0, -1], [0, 1]], np.asarray(meta["held_four_rms_V"])[[0, -1]])
    obs_delta = Z[144] - Z[72]
    switch_delta = np.array([z[-1] - z[0] for z in (Z[72], Z[144])])

    # Integrate the apex coordinate out of each actual closed test FAC.
    # Its apex density integrates to one, leaving two signed ends in
    # longitude. The added meridional FACs have zero such marginal;
    # the retained FACs need not.
    missed = []
    for description in meta["bundles"][1:]:
        bundle = ClosedRibbonBundle(**description)
        _, (v, fac, w) = bundle.longitude_rule(40)
        modes = np.exp(-1j * np.outer(np.arange(17), v)) @ fac
        np.testing.assert_allclose(modes[0], 0, atol=2e-13)
        total_power = np.sum(fac**2 / w)
        represented = 2 * np.sum(abs(modes[1:]) ** 2) / (2 * np.pi)
        missed.append(float(1 - represented / total_power))
    write_packet(
        output,
        dict(drive=drives, **{f"{k}_V": v for k, v in signed.items()}),
        dict(
            scope=fixed_drives.__doc__,
            geometry_sha256=meta["geometry_sha256"],
            spaces=meta["spaces"],
            drives=["parent worst at 144", "tensor worst at 144"],
            drive_inner_product=float(directions[0] @ directions[1]),
            held_four_rms_V=rms.tolist(),
            signed_observer_change_max_rms_V=[float(svdvals(z)[0] / 2) for z in obs_delta],
            signed_parent_to_tensor_max_rms_V=[float(svdvals(z)[0] / 2) for z in switch_delta],
            observer_change_of_parent_to_tensor_max_rms_V=float(
                svdvals(switch_delta[1] - switch_delta[0])[0] / 2
            ),
            test_FAC_marginal_squared_L2_fraction_above_order16=missed,
            provenance=pr,
        ),
        source=__file__,
    )


def report(folder, output):
    """Compare closed and upper-connected circuits on common rates."""
    import matplotlib.pyplot as plt

    pr = {}

    def metadata(stem):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=[])[1]

    m = metadata("closed-global-5x5-nested-switch")
    cap = metadata("closed-global-5x5-forty-cap-check")
    n = [v["added"] for v in m["results"]]
    names = [v["space"] for v in m["results"]]
    fractions = np.asarray(cap["maximum_defect_over_maximum_applied"])
    closed = [[v["held_four_rms_V"] for v in m["results"]]]
    assert names == cap["spaces"] and m["geometry_sha256"] == cap["geometry_sha256"]
    for lev in (72, 144):
        check = metadata(f"closed-global-5x5-independent-closed-L{lev}")
        assert names == check["spaces"] and check["geometry_sha256"] == m["geometry_sha256"]
        closed.append(check["held_four_rms_V"])
    methods = ["Native work space", "Independent 72", "Independent 144"]
    write_packet(
        output,
        dict(closed_V=np.array(closed), upper_fraction=fractions),
        dict(
            scope=report.__doc__,
            geometry_sha256=m["geometry_sha256"],
            added=n,
            spaces=names,
            closed_methods=methods,
            closed_four_rms_V=closed,
            upper_groups=cap["groups"],
            upper_five_defect_over_applied=fractions.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.1, 3.8), sharey=True, layout="constrained")
    y = np.arange(len(n))
    for i, (row, method, color, mark) in enumerate(
        zip(closed, methods, ("#59646b", "#c27624", "#177b74"), ("o", "^", "D"), strict=True)
    ):
        a.scatter(row, y + (i - 1) * 0.13, s=34, color=color, marker=mark, label=method, zorder=3)
    a.set_yticks(
        y,
        [
            f"{s} (+{k})" if k else s
            for s, k in zip(("Parent", "Apex", "Longitude", "Both", "Full tensor"), n, strict=True)
        ],
    )
    a.invert_yaxis()
    a.set_xlabel("Faraday defect (V RMS)")
    a.set_title("A   Four unforced closed loops", loc="left")
    a.legend(fontsize=8, loc="best")
    for j, row in enumerate(100 * fractions):
        b.scatter(row, np.full(len(row), j), s=25, color="#88959c")
        b.scatter(np.max(row), j, s=40, color="#173f56", marker="D", zorder=3)
    b.axvline(1, color="0.45", ls=":", label="1% gate")
    b.set_title("B   Five upper-connected groups", loc="left")
    b.set_xlabel("Maximum defect / maximum applied (%)")
    b.legend(fontsize=8, loc="best")
    for ax in (a, b):
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "component",
        choices=(
            "toroidal",
            "poloidal",
            "solve",
            "observe-cap",
            "check-cap",
            "observe-closed",
            "check-closed",
            "fixed-drives",
            "report",
        ),
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--group", choices=("original", "new", "fresh"))
    p.add_argument("--degree", type=int, choices=(72, 144))
    p.add_argument(
        "--field-degree",
        type=int,
        choices=(48, 60, 72),
        default=72,
        help="poloidal degree in the magnetic solve, not the observation degree",
    )
    p.add_argument(
        "--exchange",
        action="store_true",
        help="include full-circle local closed FAC pairs in the field assembly or switch solve",
    )
    p.add_argument(
        "--shell-rule",
        choices=("fine", "refined"),
        default="refined",
        help="toroidal shell discretization in the magnetic solve",
    )
    args = p.parse_args()
    if args.shell_rule != "refined" and (
        not args.exchange or args.component not in ("toroidal", "solve")
    ):
        p.error("Use --shell-rule for the full-circle toroidal assembly or solve")
    if args.field_degree != 72 and (
        not args.exchange or args.component not in ("poloidal", "solve")
    ):
        p.error("Use --field-degree for the full-circle poloidal assembly or solve")
    exchange = None
    if args.exchange:
        if args.component not in ("poloidal", "toroidal", "solve"):
            p.error("--exchange requires a component assembly or a switch solve")
        from closed_exchange_currents import ClosedExchangeCurrents

        exchange = ClosedExchangeCurrents()
    if args.component == "solve":
        solve(
            args.folder,
            args.output,
            exchange=exchange,
            field_degree=args.field_degree,
            shell_rule=args.shell_rule,
        )
    elif args.component == "observe-cap":
        if args.group is None:
            p.error("observe-cap requires --group")
        observe_cap(args.folder, args.output, args.group)
    elif args.component == "report":
        report(args.folder, args.output)
    elif args.component == "fixed-drives":
        fixed_drives(args.folder, args.output)
    elif args.component == "check-cap":
        check_cap(args.folder, args.output)
    elif args.component in ("observe-closed", "check-closed"):
        if args.degree is None:
            p.error("a closed-circuit comparison needs --degree")
        if args.component == "observe-closed":
            observe_closed(args.folder, args.output, args.degree)
        else:
            check_closed(args.folder, args.output, args.degree)
    else:
        assemble(
            args.folder,
            args.output,
            args.component,
            exchange=exchange,
            field_degree=args.field_degree,
            shell_rule=args.shell_rule,
        )
