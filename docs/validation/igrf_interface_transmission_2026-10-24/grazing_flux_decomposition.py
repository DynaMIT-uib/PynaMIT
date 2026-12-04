"""Locate the difference between held-out work and geographic flux.

On the eight original footprint circuits, measure the poloidal field
separately with the radial Green function. Subtract it from the
independent total flux only to identify the toroidal contribution.
Compare it with direct joined-shell Poisson flux on the very same
rate. No correction is added to a measured Faraday residual.
"""

import argparse
from pathlib import Path

import numpy as np
from common_poloidal_field import radial_trial
from extend_longitude_potentials import write_packet
from grazing_current_solve import field_columns
from kompe import SHBasis
from localized_cap_results import voltage_spectrum
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cholesky, eigvalsh, solve_triangular, svd, svdvals
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, perimeter_harmonics
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def measure(folder, output):
    """Compare both components in volts and preserve their signs."""
    pr = {}

    def packet(name, keys):
        return read_arrays(folder / (name + "-20261125.npz"), pr, keys=keys)

    t, tm = packet("cap-trace-T-refined", ["energy"])
    n = len(t["energy"])
    f, fm = packet("cap-trace-observer-original-higher", ["flux", "electric"])
    native, nm = packet("cap-trace-native-flux-original", ["flux"])
    obs, om = packet("cap-trace-complete-native-toroidal-flux", ["flux"])
    assert (
        tm["geometry_sha256"]
        == fm["geometry_sha256"]
        == om["geometry_sha256"]
        == nm["geometry_sha256"]
    )
    assert fm["source_orders"][-1] == 80 and nm["inherited_orders"][-1] == 128
    assert fm["paths"] == om["paths"][:8] == nm["paths"]
    assert fm["parent_labels"] + fm["added_labels"] == om["source_labels"]
    flux = f["flux"][-1].copy()
    flux[:, :83] = native["flux"][-1]
    end = flux.shape[1]
    tt = obs["flux"][:8]
    np.testing.assert_allclose(tt, t["energy"][end:, :end], rtol=2e-9, atol=3e-13)
    P = []
    for lo, hi in ((1, 48), (49, 72), (73, 144)):
        g, gm = packet(f"cap-trace-original-P{lo}-{hi}", ["increment"])
        assert gm["components"] == "poloidal only" and gm["degrees"] == [lo, hi]
        assert gm["geometry_sha256"] == om["geometry_sha256"] and gm["paths"] == fm["paths"]
        P.append(g["increment"])
    Pg = np.cumsum(P, axis=0)
    Tg = flux - Pg[-1]
    drive, _ = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    L = cholesky(drive["physical_drive_gram"], lower=True)
    out, summary = {}, []
    grid = []
    for stem in ("cap-trace-P-fine-q64-inherited", "cap-trace-P-fine-q64-L49-72"):
        h, m = packet(stem, ["energy"])
        assert m["geometry_sha256"] == om["geometry_sha256"]
        ix = field_columns(n, m["inherited_orders"], 128)
        grid.append(h["energy"][np.ix_(ix[end:], ix[:end])])
    for lev, pp, pi in ((48, grid[0], 0), (72, grid[0] + grid[1], 1)):
        suffix = "" if lev == 48 else "-L72"
        a, am = packet(
            "cap-trace-switch-fine-refined-q64-i128" + suffix, ["rate", "virtual_equation_V"]
        )
        assert am["geometry_sha256"] == om["geometry_sha256"]
        unit = am["voltage_unit"]
        rate_V = unit * a["rate"][-1]

        # Compare components at matching poloidal degree BEFORE
        # adding further geographic field degrees. Keep true signed
        # differences; magnitudes of separate terms do not add.
        v = a["virtual_equation_V"][-1]
        arc = unit * f["electric"]
        native_res = arc + (pp + tt) @ rate_V
        hybrid = arc + (Pg[-1] + tt) @ rate_V
        independent = arc + flux @ rate_V
        parts = dict(
            electric_convention=native_res - v,
            poloidal_common_degree=(Pg[pi] - pp) @ rate_V,
            additional_poloidal_degrees=(Pg[-1] - Pg[pi]) @ rate_V,
            toroidal_measurement=(Tg - tt) @ rate_V,
        )
        np.testing.assert_allclose(v + sum(parts.values()), independent, rtol=1e-8, atol=1e-7)
        rows = dict(
            virtual=v, native_res=native_res, hybrid=hybrid, independent=independent, **parts
        )
        out.update({f"L{lev}_{k}": x for k, x in rows.items()})
        summary.append(
            dict(
                degree=lev,
                maximum_V={k: float(voltage_spectrum(x, L)[0]) for k, x in rows.items()},
            )
        )
    write_packet(
        output,
        out,
        dict(
            scope=__doc__,
            summary=summary,
            geometry_sha256=om["geometry_sha256"],
            paths=fm["paths"],
            units="V RMS over eight original held-out circuits, maximized over the same 81 drives",
            provenance=pr,
        ),
        source=__file__,
    )


def closed_path_quadrature(folder, output, *, source_work=False):
    """Bound the effect of measuring the same spline field twice.

    The physical perimeter is a linear functional of the radial
    field s(r). Its dual norm uses the *same* Dirichlet energy as
    the solved magnetic field. Cauchy-Schwarz bounds the change in
    volts on the actual rate without needing every radial spline
    coefficient. This bounds the change of rules, not continuum error.
    """
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + ".npz"), pr, keys=keys)

    a, m = packet("cap-trace-switch-fine-refined-q64-i128-L72-20261125", ["rate", "work"])
    d, dm = packet(
        "smooth-upper-gradient-current-coverage-k64-m80-20261119", ["physical_drive_gram"]
    )
    _, cm = packet("closed-circuit-physical-trial-sources-L64-k96-q16-20261119", [])
    _, fm = packet("cap-trace-P-fine-q64-L49-72-20261125", [])
    assert (
        m["geometry_sha256"]
        == cm["geometry_sha256"]
        == dm["geometry_sha256"]
        == fm["geometry_sha256"]
    )
    top, panels, order, angular, _ = fm["rule"]
    edges = [s for u in cm["bundles"][:5] for s in (u["apex"] - u["du"], u["apex"] + u["du"])]
    edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
    b, r, w = radial_trial(panels, edges, order)
    V, D = b(r), b(r, nu=1)
    K0 = D.T @ (w[:, None] * D)
    K1 = V.T @ ((w / r**2)[:, None] * V)
    functional = []
    rules = ["r36-q40"] if source_work else ["r20-q24", "r36-q40"]
    for rule in rules:
        raw, obs = packet(
            "five-closed-circuits-field-weights-" + rule + "-20261119",
            ["radii", "radial_flux", "degrees", "orders"],
        )
        assert m["geometry_sha256"] == obs["geometry_sha256"] and fm["bundles"] == obs["bundles"]
        keep = raw["degrees"] <= top
        ell = raw["degrees"][keep]
        N = ell * (ell + 1)
        functional.append(
            np.stack(
                [
                    b(rr).T @ (moment * N / rr[:, None] ** 2)
                    for rr, moment in zip(
                        raw["radii"], raw["radial_flux"][:, :, keep], strict=True
                    )
                ]
            )
        )
    if source_work:
        # On the same radial energy space the test field does work
        # ∑ ω N ∫[-r j_DF,test] s dr. The signed transported line
        # measure gives r² ω N j_DF,test = ∫rot ΩY · (dx/dr) dI.
        # This is independent of the five sampled A.dl functionals.
        geo, _, _, gh = physical_current_sources(folder, pr)
        assert gh == fm["geometry_sha256"]
        h = SHBasis(top, top, legendre_method="scipy")
        np.testing.assert_array_equal(h.n, ell)
        np.testing.assert_array_equal(h.m, raw["orders"][keep])
        probes = [ClosedRibbonBundle(**u) for u in obs["bundles"]]
        load = np.zeros_like(functional[0])
        for i, (rr, dr) in enumerate(zip(r, w, strict=True)):
            for j, probe in enumerate(probes):
                for x, line, _ in probe.shell_crossings(geo, rr, angular):
                    moments, _ = perimeter_harmonics(x, line, None, h)
                    load[j] -= (dr / rr) * V[i, :, None] * moments[2]
            if i % 40 == 0:
                print("Closed test-current work", i + 1, "/", len(r), flush=True)
        functional.append(load)
        rules.append("transported test FAC at the model's energy nodes")
    delta = functional[1] - functional[0]
    _, low_meta = packet("cap-trace-P-fine-q64-inherited-20261125", [])
    limits = [low_meta["rule"][0], fm["intermediate_degree"], top]
    band_gram = np.zeros((len(limits), len(delta), len(delta)))
    represented_self = 0.0
    for lev in np.unique(ell):
        n = lev * (lev + 1)
        mass = (K0 + n * K1) * (4 * np.pi * n / (2 * lev + 1))
        loads = np.moveaxis(delta[:, :, ell == lev], 1, 0)
        C = cholesky(mass, lower=True)
        Z = solve_triangular(C, loads.reshape(len(K0), -1), lower=True)
        Z = np.moveaxis(Z.reshape(loads.shape), 1, 0).reshape(len(delta), -1)
        band_gram[np.searchsorted(limits, lev)] += Z @ Z.T
        if source_work:
            test0 = solve_triangular(C, functional[-1][0][:, ell == lev], lower=True)
            represented_self += np.sum(test0**2)
    gram = band_gram.sum(axis=0)
    # Hr=-e for the full, positive magnetic metric. Pointwise in
    # driving amplitude, total field energy bounds its poloidal part.
    L = cholesky(d["physical_drive_gram"], lower=True)
    rate = solve_triangular(L, a["rate"][-1].T, lower=True).T
    work = solve_triangular(L, a["work"].T, lower=True).T
    drive_energy = -rate.T @ work
    np.testing.assert_allclose(
        drive_energy, drive_energy.T, atol=1e-11 * abs(drive_energy).max(), rtol=1e-7
    )
    scale = m["voltage_unit"] * np.sqrt(eigvalsh((drive_energy + drive_energy.T) / 2)[-1])
    # An observer of poloidal Br cannot see toroidal magnetic energy.
    # Bound each orthogonal degree band with the energy it actually
    # carries on these drives, without assuming any cancellation.
    band_energy = []
    reference_self = 0.0
    for name, keys in (
        ("cap-trace-P-fine-q64-inherited", ["energy"]),
        ("cap-trace-P-fine-q64-L49-72", ["intermediate_energy", "energy"]),
    ):
        fields, meta = packet(name + "-20261125", keys)
        nf = len(rate) + len(meta["footprint_settings"]["held_out_paths"])
        cells = field_columns(nf, meta["inherited_orders"], 128)[: len(rate)]
        reference_self += fields["energy"][cells[83], cells[83]]
        for key in keys:
            band_energy.append(rate.T @ (fields[key][np.ix_(cells, cells)] @ rate))
    band_energy[2] -= band_energy[1]
    band_scale = m["voltage_unit"] * np.sqrt([eigvalsh((g + g.T) / 2)[-1] for g in band_energy])
    held_bounds = band_scale * np.sqrt([eigvalsh(g[1:, 1:])[-1] for g in band_gram]) / 2
    individual_bounds = band_scale @ np.sqrt(band_gram.diagonal(axis1=1, axis2=2))
    if source_work:
        # The first finite closed current is physical column 83. The
        # independently constructed load must reproduce its self work.
        np.testing.assert_allclose(represented_self, reference_self, rtol=2e-10, atol=1e-16)
    write_packet(
        output,
        dict(
            perimeter_difference_dual_gram=gram,
            rate_energy=drive_energy,
            poloidal_band_dual_gram=band_gram,
            poloidal_band_rate_energy=np.array(band_energy),
        ),
        dict(
            scope=closed_path_quadrature.__doc__,
            geometry_sha256=m["geometry_sha256"],
            bundles=fm["bundles"],
            compared_rules=rules,
            represented_source_self_relative=(
                float(represented_self / reference_self - 1) if source_work else None
            ),
            field_degree=int(top),
            maximum_individual_change_bound_V=individual_bounds.tolist(),
            held_four_maximum_rms_change_bound_V=float(held_bounds.sum()),
            poloidal_band_max_degrees=limits,
            held_four_each_band_bound_V=held_bounds.tolist(),
            unsplit_bound_using_total_magnetic_energy_V=float(
                scale * np.sqrt(eigvalsh(gram[1:, 1:])[-1]) / 2
            ),
            provenance=pr,
        ),
        source=__file__,
    )


def closed_comparison(folder, output, poloidal, toroidal):
    """Resolve closed-loop flux by component on the same 81 drives."""
    pr = {}

    def packet(name, keys):
        return read_arrays(folder / (name + "-20261125.npz"), pr, keys=keys)

    state, sm = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["rate"])
    t, tm = packet("cap-trace-T-refined", ["flux"])
    n = t["flux"].shape[1]
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    saved, cm = packet("cap-trace-faraday-and-current", ["closed_finite_perimeters_V"])
    assert (
        sm["geometry_sha256"]
        == tm["geometry_sha256"]
        == cm["geometry_sha256"]
        == dm["geometry_sha256"]
    )
    L = cholesky(drive["physical_drive_gram"], lower=True)
    rate = sm["voltage_unit"] * solve_triangular(L, state["rate"][-1].T, lower=True).T
    parts = {"native_T": t["flux"][12:, : len(rate)] @ rate}
    native_p = np.zeros_like(parts["native_T"])
    for name in ("cap-trace-P-fine-q64-inherited", "cap-trace-P-fine-q64-L49-72"):
        f, pm = packet(name, ["flux"])
        assert pm["geometry_sha256"] == sm["geometry_sha256"]
        ix = field_columns(n, pm["inherited_orders"], 128)[: len(rate)]
        native_p += f["flux"][12:, ix] @ rate
    parts["native_P"] = native_p
    native = parts["native_total"] = native_p + parts["native_T"]
    reference = solve_triangular(L, saved["closed_finite_perimeters_V"][-1, -1].T, lower=True).T
    np.testing.assert_allclose(native, reference, rtol=5e-7, atol=2e-8)
    # Keep the full signed vectors and one common unit drive; a
    # maximum for P need not be attained on the same drive as for T.
    fixed = svd(native[1:], full_matrices=False)[2][0]
    notes = {}
    for label, kind, files in (("P", "poloidal", poloidal), ("T", "toroidal", toroidal)):
        for f in files:
            a, m = read_arrays(f, pr, keys=["flux"])
            assert m["geometry_sha256"] == sm["geometry_sha256"] and m["component"] == kind
            assert (
                m["bundles"] == pm["bundles"]
                and m["current_labels"] == sm["parent_labels"] + sm["added_labels"]
            )
            key = f"{label}_L{m['degree']}_r{m['radial']}_{m['path_rule']}"
            parts[key] = a["flux"] @ rate
            parts[key + "_minus_native"] = parts[key] - parts["native_" + label]
            notes[key] = str(f)
    for p in [k for k in notes if k.startswith("P_")]:
        for t in [k for k in notes if k.startswith("T_")]:
            parts[p + "_plus_" + t] = parts[p] + parts[t]
    write_packet(
        output,
        dict(**parts, fixed_whitened_drive=fixed),
        dict(
            scope="Same final gradient-switch rate; five zero-drive circuits. Row zero is a represented control. No observed voltage or flux enters the solve.",
            observations=notes,
            bundles=pm["bundles"],
            geometry_sha256=sm["geometry_sha256"],
            volts={
                k: dict(
                    held_four_maximum_rms=float(svdvals(x[1:])[0] / 2),
                    individual_maximum=np.linalg.norm(x, axis=1).tolist(),
                    on_native_worst=(x @ fixed).tolist(),
                )
                for k, x in parts.items()
            },
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--closed", action="store_true")
    mode.add_argument("--closed-quadrature", action="store_true")
    mode.add_argument("--closed-test-work", action="store_true")
    p.add_argument("--poloidal", nargs="+", type=Path, default=())
    p.add_argument("--toroidal", nargs="+", type=Path, default=())
    args = p.parse_args()
    if args.closed_quadrature or args.closed_test_work:
        closed_path_quadrature(args.folder, args.output, source_work=args.closed_test_work)
    elif args.closed:
        closed_comparison(args.folder, args.output, args.poloidal, args.toroidal)
    else:
        measure(args.folder, args.output)
