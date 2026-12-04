"""Test bounded grazing traces against ordinary spatial resolution."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from extend_longitude_potentials import write_packet
from grazing_current_solve import field_columns, resolved_current_energy
from localized_cap_results import voltage_spectrum
from scipy.linalg import cholesky, eigvalsh, lu_factor, lu_solve, solve_triangular, svdvals
from scripts.tools.observe_coupled_fields import OUTER, read_arrays


def compare(folder, output, verify_against=None):
    """Check each re-solved switch against held-out flux and current."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    old, om = packet("cap-band1-tensor5-physical-comparison", ["residual_V", "worst_drive"])
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    amps, am = packet(
        "cap-trace-resolved-ampere", ["source_jr", "magnetic_jr", "omega", "test_surface_mean"]
    )
    native, nm = packet("cap-trace-native-radial-current-control", ["source_jr"])
    mapped, mm = packet(
        "cap-trace-boundary-and-volume-igrf-current", ["transported", "difference", "degree"]
    )
    contours, cm = packet(
        "cap-trace-complete-refined-current-enclosures",
        ["volume_current", "sheet_current", "circulation"],
    )
    sheet, sm = packet(
        "cap-trace-closed-current-and-sheet-enclosures",
        ["sheet_circulation", "signed_area_fraction", "net_sheet_current", "net_native_current"],
    )
    gh = dm["geometry_sha256"]
    assert (
        gh
        == om["geometry_sha256"]
        == am["geometry_sha256"]
        == nm["geometry_sha256"]
        == mm["geometry_sha256"]
        == cm["geometry_sha256"]
        == sm["geometry_sha256"]
    )
    _, tested = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz", pr, keys=[]
    )
    _, source = read_arrays(
        folder / "closed-circuit-physical-trial-sources-L64-k96-q16-20261119.npz", pr, keys=[]
    )
    represented = [v in source["bundles"][:5] for v in tested["bundles"]]
    assert represented == [True, False, False, False, False]
    base_arc, _ = packet("common-field-switch-p3m5-fine", ["arc_V"])
    assert nm["radii"] == am["radii"]
    raw = amps["source_jr"]
    direct = raw[:, -1].copy()
    np.testing.assert_allclose(direct[:, :, :83], native["source_jr"][:, 1], rtol=2e-8, atol=5e-14)
    direct[:, :, :83] = native["source_jr"][:, -1]
    L = cholesky(drive["physical_drive_gram"], lower=True)
    groups = om["groups"]
    F, E = [], []
    for kind, q in (("high", 64), ("higher", 64), ("higher", 80)):
        ff, ee = [], []
        for name in ("original", "new", "fresh"):
            o, m = packet(f"cap-trace-observer-{name}-{kind}", ["flux", "electric"])
            assert m["geometry_sha256"] == gh and m["width_km"] == 500
            labels = m["parent_labels"] + m["added_labels"]
            assert labels == am["current_labels"]
            start = sum(len(x) for x in ee)
            assert m["paths"] == om["paths"][start : start + len(m["paths"])]
            ff.append(o["flux"][m["source_orders"].index(q)])
            ee.append(o["electric"])
        F.append(np.vstack(ff))
        E.append(np.vstack(ee))
    inherited = []
    for name in ("original", "new", "fresh"):
        o, m = packet(f"cap-trace-native-flux-{name}", ["flux"])
        assert m["geometry_sha256"] == gh and m["inherited_orders"] == [72, 96, 128]
        inherited.append(o["flux"])
    inh = np.concatenate(inherited, axis=1)
    np.testing.assert_array_equal(F[-1][:, :83], inh[0])
    base_flux = F[-1]
    for columns in inh[1:]:
        F.append(np.column_stack((columns, base_flux[:, 83:])))
        E.append(E[-1])
    increments = []
    for name in ("original", "new", "fresh"):
        o, m = packet(f"cap-trace-observer-{name}-increment", ["increment"])
        assert m["geometry_sha256"] == gh and m["current_labels"] == labels
        assert m["degrees"] == [145, 176] and m["global_source_orders"] == [128, 72]
        start = sum(len(x) for x in increments)
        assert m["paths"] == om["paths"][start : start + len(o["increment"])]
        increments.append(o["increment"])
    F.append(F[-1] + np.vstack(increments))
    E.append(E[-1])
    F, E = np.array(F), np.array(E)
    np.testing.assert_allclose(E[1:], np.broadcast_to(E[0], E[1:].shape), atol=3e-14, rtol=2e-11)
    cases = (
        ("coarse", "fine", 48, None, None),
        ("fine", "fine", 48, None, None),
        ("fine", "fine", 64, None, None),
        ("fine", "refined", 64, None, None),
        ("fine", "refined", 64, 96, None),
        ("fine", "refined", 64, 128, None),
        ("fine", "refined", 64, 128, 60),
        ("fine", "refined", 64, 128, 72),
    )
    residual, virtual, closed, current = [], [], [], []
    control, full_rates = [], []

    def current_norm(A):
        # Sphere RMS in Schmidt harmonics, per unit upper drive.
        return svdvals(
            solve_triangular(
                L, (np.sqrt(amps["omega"] / (4 * np.pi))[:, None] * A).T, lower=True
            ).T
        )[0]

    def norm(B):
        return float(voltage_spectrum(B, L)[0])

    for p, t, q, inherited_order, field_degree in cases:
        suffix = "" if inherited_order is None else f"-i{inherited_order}"
        if field_degree is not None:
            suffix += f"-L{field_degree}"
        a, m = packet(
            f"cap-trace-switch-{p}-{t}-q{q}{suffix}",
            [
                "rate",
                "work",
                "virtual_equation_V",
                "virtual_complement",
                "fixed_drives",
                "original_perimeters_V",
                "parent_mutual_added_rate_energy_PT",
            ],
        )
        assert m["geometry_sha256"] == gh and m["parent_labels"] + m["added_labels"] == labels
        names = [r["name"] for r in m["trials"]]
        counts = [r["count"] for r in m["trials"]]
        unit = m["voltage_unit"]
        r = a["rate"]
        full_rates.append(r[-1].copy())
        residual.append(unit * (E[:, None] + F[:, None] @ r))
        virtual.append(a["virtual_equation_V"])
        pp, fm = packet(f"cap-trace-P-{p}-q{q}" + ("-inherited" if suffix else ""), ["flux"])
        tt, _ = packet("cap-trace-T-" + t, ["flux"])
        n = tt["flux"].shape[1]
        ix = field_columns(n, fm.get("inherited_orders", ()), inherited_order)
        traces = pp["flux"][12:, ix] + tt["flux"][12:]
        if field_degree is not None:
            key = "intermediate_flux" if field_degree == 60 else "flux"
            band, bm = packet(f"cap-trace-P-{p}-q{q}-L49-72", [key])
            traces += band[key][12:, field_columns(n, bm["inherited_orders"], inherited_order)]
        perimeters = base_arc["arc_V"][12:] + unit * traces[:, : r.shape[1]] @ r
        np.testing.assert_allclose(
            perimeters @ a["fixed_drives"],
            a["original_perimeters_V"][:, 12:],
            rtol=2e-7,
            atol=1e-7,
        )
        closed.append(perimeters)
        vals = []
        jrule = am["magnetic_rules"].index(m["toroidal_rule"])
        for rate in r:
            row = []
            for i, field in enumerate(amps["magnetic_jr"]):
                source = direct[i] @ rate
                scale = current_norm(source)
                c = native["source_jr"][i]
                row.append(
                    [
                        current_norm((field[jrule] - direct[i]) @ rate) / scale,
                        current_norm((raw[i, -1] - raw[i, 0]) @ rate) / scale,
                        current_norm((field[1] - field[0]) @ rate) / scale,
                        current_norm((raw[i, -1] - direct[i]) @ rate) / scale,
                        current_norm((c[3] - c[2]) @ rate[:83]) / scale,
                        current_norm((c[4] - c[3]) @ rate[:83]) / scale,
                        current_norm((raw[i, -1, :, 83:] - raw[i, 0, :, 83:]) @ rate[83:]) / scale,
                    ]
                )
            vals.append(row)
        current.append(vals)
        work = -np.sum((r[-1] @ a["fixed_drives"]) * (a["work"] @ a["fixed_drives"]), 0)
        err = np.max(abs(a["parent_mutual_added_rate_energy_PT"][-1].sum((0, 1)) / work - 1))
        control.append(
            dict(
                worst_equation_residual=max(z["equation_residual"] for z in m["trials"]),
                work_vs_rate_norm_relative=float(err),
            )
        )
    R = np.array(residual)
    virtual, current = np.array(virtual), np.array(current)
    # This parent used the very same fine field and quadratures before
    # and after appending the new physical source coordinates.
    reproduction = R[2, :3, 0] - old["residual_V"][-1, :, -1]
    amplitudes = unit * E[-1]
    worst = np.empty((*R.shape[:3], len(groups)))
    fixed = np.empty_like(worst)
    volts = {}
    native_error = []
    # These are moments ∫Y j dS, not Schmidt coefficients: divide
    # by the square root of ∫Y² dΩ when forming the physical norm.
    moment_weight = np.sqrt(2 * mapped["degree"] + 1)[:, None]
    mapped_checks = []

    def mapped_norm(values):
        physical = (moment_weight * values).reshape(-1, len(L))
        return svdvals(solve_triangular(L, physical.T, lower=True).T)[0]

    assert labels == mm["current_labels"]
    assert labels == cm["current_labels"] and cm["paths"] == sm["paths"]
    field_trials = [names.index("parent"), names.index("trace+poleward"), len(names) - 1]
    contour_results = []
    sheet_results = []
    paths = cm["paths"]
    crossings = np.array([p["apex"][0] < OUTER < p["apex"][1] for p in paths])
    for i in field_trials:
        rate = r[i]
        line = contours["sheet_current"] @ rate
        enclosed = line + contours["volume_current"] @ rate
        field = contours["circulation"] @ rate
        sheet_field = sheet["sheet_circulation"] @ rate[:83]
        for j, radius in enumerate(cm["radii"]):
            take = np.array([p["radius"] == radius and p["edge_order"] == 8 for p in paths])
            net = sheet["net_sheet_current"][:, j] @ rate[:83]
            # Poisson removes the global mean of an isolated,
            # unbalanced sheet. Its volume return restores exact
            # neutrality in the physical current; no correction
            # is applied to the complete current comparison.
            sheet_diff = (sheet_field - line) + sheet["signed_area_fraction"][:, :, None] * net[
                :, None, :
            ]
            scale = norm(line[take & crossings])
            sheet_results.append(
                dict(
                    trial=names[i],
                    radius=radius,
                    net_volume_plus_sheet_over_net_sheet=norm(
                        (sheet["net_native_current"][-1, j] @ rate[:83])[None]
                    )
                    / norm(net[-1, None]),
                    bare_crossing=norm((sheet_field[-1] - line)[take & crossings]) / scale,
                    corrected_crossing=[norm(row[take & crossings]) / scale for row in sheet_diff],
                    corrected_one_side=[
                        norm(row[take & ~crossings]) / scale for row in sheet_diff
                    ],
                )
            )
            for crossing in (True, False):
                ix = np.flatnonzero(take & (crossings == crossing))
                coarse_edge = ix - 1
                assert all(
                    dict(paths[k], edge_order=4, length_m=paths[k - 1]["length_m"]) == paths[k - 1]
                    for k in ix
                )
                scale = norm(enclosed[ix])
                contour_results.append(
                    dict(
                        trial=names[i],
                        radius=radius,
                        crossing=crossing,
                        magnetic_minus_enclosed=[norm((z - enclosed)[ix]) / scale for z in field],
                        magnetic_refinements=[norm(z[ix]) / scale for z in np.diff(field, axis=0)],
                        edge_refinement=norm(field[-1, ix] - field[-1, coarse_edge]) / scale,
                    )
                )
        cap_rate = r[i, -len(labels) :]
        checks = []
        for j in range(len(mm["radii"])):
            ref = mapped["transported"][-1, j] @ cap_rate
            delta = mapped["difference"][:, j] @ cap_rate
            row = []
            for sel in (slice(0, 1), slice(1, 4)):
                scale = mapped_norm(ref[sel])
                row.append(
                    [
                        mapped_norm(delta[-1, sel]) / scale,
                        mapped_norm((delta[-1] - delta[0])[sel]) / scale,
                    ]
                )
            checks.append(row)
        mapped_checks.append(checks)
    ix, H = resolved_current_energy(folder, pr)
    # A small footprint voltage need not mean that the magnetic state
    # itself has converged. On each *same* drive compare the field
    # rates in the final, positive magnetic energy norm. This is a
    # spatial refinement test, not an energy balance in time.
    ref_rate = solve_triangular(L, r[-1, ix].T, lower=True).T
    G = ref_rate.T @ (H @ ref_rate)

    def field_rate_difference(rate):
        delta = solve_triangular(L, (rate[ix] - r[-1, ix]).T, lower=True).T
        gram = delta.T @ (H @ delta)
        return float(np.sqrt(eigvalsh((gram + gram.T) / 2, (G + G.T) / 2)[-1]))

    rate_checks = dict(
        current_spaces={
            name: field_rate_difference(rate) for name, rate in zip(names, r, strict=True)
        },
        magnetic_work_cases=[field_rate_difference(rate) for rate in full_rates],
        scope="Worst over the same drive of the magnetic rate difference divided by the full rate norm. All rates measured with the final poloidal plus toroidal energy. A comparison with the finite final space, not a bound on omitted physics.",
    )
    dr = lu_solve(lu_factor(H), -a["work"][ix]) - r[-1, ix]
    independent_solver = unit * F[-1][:, ix] @ dr
    for g, name in enumerate(groups):
        sl = slice(8 * g, 8 * g + 8)
        V = R[:, :, :, sl]
        for k in np.ndindex(V.shape[:3]):
            worst[(*k, g)] = voltage_spectrum(V[k], L)[0]
        fixed[..., g] = np.linalg.norm(V @ old["worst_drive"][g], axis=-1) / np.sqrt(8)
        final = V[-1, -1, -1]
        applied = norm(amplitudes[sl])
        max_drive = voltage_spectrum(final, L)[1]
        reproduction_V = max(norm(z[sl]) for z in reproduction)
        if reproduction_V > 0.01:
            raise ArithmeticError(f"Old trial changed by {reproduction_V:g} V on {name}.")
        diff = [
            V[1, -1, -1] - V[0, -1, -1],
            V[2, -1, -1] - V[1, -1, -1],
            V[3, -1, -1] - V[2, -1, -1],
            V[-1, 1, -1] - V[-1, 0, -1],
            V[-1, 2, -1] - V[-1, 1, -1],
            V[4, -1, -1] - V[3, -1, -1],
            V[5, -1, -1] - V[4, -1, -1],
            V[-1, 3, -1] - V[-1, 2, -1],
            V[-1, 4, -1] - V[-1, 3, -1],
            V[-1, 5, -1] - V[-1, 4, -1],
            V[6, -1, -1] - V[5, -1, -1],
            V[7, -1, -1] - V[6, -1, -1],
        ]
        volts[name] = dict(
            maximum_applied_V=applied,
            final_operator_fraction=norm(final) / applied,
            maximum_final_V=norm(final),
            individual_circuits=[
                dict(
                    path=om["paths"][8 * g + j],
                    maximum_defect_V=norm(row[None]),
                    maximum_applied_V=norm(amplitudes[8 * g + j][None]),
                )
                for j, row in enumerate(final)
            ],
            applied_on_final_worst_V=float(
                np.linalg.norm(amplitudes[sl] @ max_drive) / np.sqrt(8)
            ),
            independent_solver_change_V=norm(independent_solver[sl]),
            parent_reproduction_V=reproduction_V,
            maximum_refinement_changes_V=[norm(u) for u in diff],
            with_families={
                k: dict(worst_V=float(w), fixed_previous_V=float(z))
                for k, w, z in zip(names, worst[-1, -1, :, g], fixed[-1, -1, :, g], strict=True)
            },
        )
        if g == 0:
            for n in range(len(names)):
                obs = V[-1, -1, n]
                c = voltage_spectrum(obs, L)[1]
                internal = virtual[-1, n] @ c
                z = solve_triangular(
                    cholesky(a["virtual_complement"][n], lower=True), internal / unit, lower=True
                )
                scale = np.sqrt(-(r[n] @ c) @ (a["work"] @ c))
                native_error.append(
                    dict(
                        trial=names[n],
                        independent_V=float(np.linalg.norm(obs @ c) / np.sqrt(8)),
                        virtual_V=float(np.linalg.norm(internal) / np.sqrt(8)),
                        difference_V=float(np.linalg.norm(obs @ c - internal) / np.sqrt(8)),
                        minimum_missing_rate_relative=float(np.linalg.norm(z) / scale),
                    )
                )
    observations = dict(
        residual_V=R,
        virtual_equation_V=virtual,
        worst_V=worst,
        previous_worst_V=fixed,
        resolved_radial_current_relative=current,
        local_igrf_transport_relative=mapped_checks,
        closed_finite_perimeters_V=closed,
    )
    if verify_against is not None:
        old, replay = read_arrays(verify_against, pr, keys=list(observations))
        assert replay["geometry_sha256"] == gh and replay["names"] == names
        for name, values in observations.items():
            np.testing.assert_allclose(values, old[name], atol=2e-10, rtol=3e-13)
        write_packet(
            output,
            dict(
                relative_field_rate_difference=list(rate_checks["current_spaces"].values()),
                relative_field_rate_work_refinement=rate_checks["magnetic_work_cases"],
            ),
            dict(
                scope="Verified replay of signed switch observations, with same-drive field-rate convergence.",
                magnetic_rate_refinement=rate_checks,
                verified_arrays=list(observations),
                geometry_sha256=gh,
                cases=cases,
                names=names,
                provenance=pr,
            ),
            source=__file__,
        )
        return
    write_packet(
        output,
        observations,
        dict(
            scope=__doc__,
            cases=cases,
            observers=[
                "L112 q64",
                "L144 q64",
                "L144 q80",
                "L144 q80 i96",
                "L144 q80 i128",
                "L176 q80 i128",
            ],
            names=names,
            counts=counts,
            groups=groups,
            geometry_sha256=gh,
            volts=volts,
            changes=[
                "poloidal work",
                "source integration",
                "toroidal work",
                "observer field",
                "observer source integration",
                "inherited-source work 48->96",
                "inherited-source work 96->128",
                "inherited-source observer 72->96",
                "inherited-source observer 96->128",
                "geographic flux bandwidth 144->176, fixed integration",
                "poloidal energy degrees 48->60, fixed integration",
                "poloidal energy degrees 60->72, fixed integration",
            ],
            original_same_drive_work_and_flux=native_error,
            closed_finite_perimeters="Five native poloidal/toroidal flux diagnostics, all 81 drives. The first of the five is in the source trial, the other four are not. Their imposed electric increment is zero.",
            closed_held_four_rms_operator_V=norm(closed[-1][-1, 1:]),
            closed_held_max_single_circuit_V=max(norm(row[None]) for row in closed[-1][-1, 1:]),
            closed_held_four_by_case_V=[norm(z[-1, 1:]) for z in closed],
            work_checks=control,
            magnetic_rate_refinement=rate_checks,
            radial_current_axes="work case, current trial, radius, check; current is normalized by the independently refined direct current",
            radial_current_checks=[
                "magnetic minus direct",
                "old direct 32->64",
                "fixed-rate magnetic refinement",
                "inherited direct 64->128",
                "inherited meridian 96->128 fixed longitude",
                "inherited longitudes 256->384 fixed meridian",
                "other sources 32->64",
            ],
            radial_current_radii=am["radii"],
            local_igrf_transport=dict(
                trials=["parent", "trace+poleward", names[-1]],
                radii=mm["radii"],
                components=["radial flux", "Cartesian current vector"],
                checks=["direct alpha B0 minus transported", "measurement change 32->64"],
                scope="Localized volume FACs only, geographic degrees 0--4. Both endpoints and three gap spheres, on the corresponding final switch rates. Not a test of singular sheets.",
            ),
            finite_current_enclosures=dict(
                rules=cm["rules"],
                full=contour_results,
                sheet=sheet_results,
                scope="Same final rates, 96 finite contours, three gap spheres, both legs. The full field is compared with independently enclosed volume plus sheet current, with no mean adjustment. For isolated sheets only, restore the uniform current removed by spherical Poisson.",
            ),
            physical_unit_drive="0.15 mV/m upper tangential RMS",
            gate="Every eight-circuit group's maximum defect <1% of maximum applied, necessary not sufficient.",
            provenance=pr,
        ),
        source=__file__,
    )
    plot(output, names, groups, worst[-1, -1], fixed[-1, -1], volts)


def plot(output, names, groups, worst, fixed, volts):
    """Compare the matched edge and interior controls."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained", sharey=True)
    scale = np.array([v["maximum_applied_V"] for v in volts.values()])
    for row, (key, label, color, mark) in enumerate(
        (
            ("parent", "Parent", "#51565a", "o"),
            ("trace", "Trace only", "#167579", "^"),
            ("interior", "Interior only", "#bc7425", "s"),
            (names[-1], "All additions", "#584c91", "D"),
        )
    ):
        i = names.index(key)
        y = np.arange(len(groups)) + (row - 1.5) * 0.15
        for ax, x in zip(axes, (100 * worst[i] / scale, fixed[i]), strict=True):
            ax.scatter(x, y, s=29, color=color, marker=mark, label=label)
    axes[0].set_yticks(
        range(len(groups)),
        ["Original", "First band", "Target band", "New in target", "New beyond"],
    )
    axes[0].invert_yaxis()
    for ax in axes:
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].axvline(1, color="0.45", ls=":", lw=1)
    axes[0].set_xlabel("Maximum defect / maximum applied (%)")
    axes[1].set_xlabel("Faraday imbalance (V RMS)")
    axes[0].set_title("A   All 81 drives", loc="left")
    axes[1].set_title("B   Same prior worst drive per group", loc="left")
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=4, loc="outside lower center", frameon=False
    )
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--verify-against",
        type=Path,
        help="Verify saved observations and write only the field-rate comparison.",
    )
    compare(**vars(p.parse_args()))
