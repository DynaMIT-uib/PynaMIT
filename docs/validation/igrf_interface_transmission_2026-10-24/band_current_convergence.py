"""Separate local FAC completeness from current and field integration.

All comparisons use the same five physical groups of eight circuits.
The first three groups predate this experiment; the last two were
specified before the enriched solves. They are not evolution tests.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from extend_longitude_potentials import write_packet
from localized_cap_results import voltage_spectrum
from localized_cap_work_budget import observed_work_changes
from scipy.linalg import cholesky, lu_factor, lu_solve, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def electric_arcs(folder, output):
    """Integrate upper E from end 1 to 0 along each finite circuit."""
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from open_cap_observer import footprints, independent_cap_paths
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_mapping import igrf_coefficients
    from scripts.tools.check_igrf_source_solve import spherical_arrays
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from scripts.tools.observe_coupled_fields import OUTER

    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    _, obs = read_arrays(folder / "open-cap-500km-flux-fine-20261125.npz", pr, keys=[])
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert obs["geometry_sha256"] == gh == dm["geometry_sha256"]
    radius = obs["units"]["reference_radius_m"]
    unit = radius * dm["RMS_step_mV_per_m"] * 1e-3
    paths = (
        obs["paths"]
        + independent_cap_paths(geo, radius)
        + independent_cap_paths(geo, radius, prospective=True)
    )
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    main, c = igrf_coefficients()
    br = (main.n + 1) * OUTER ** (-main.n - 2) * c
    chol = cholesky(drive["physical_drive_gram"], lower=True)
    rules = [(8, 6), (12, 10), (18, 14)]
    arcs, endpoints = [], []
    for footprint_order, arc_order in rules:
        nodes, _ = footprints(geo, paths, obs["width_km"], radius, footprint_order)
        z, weights = roots_legendre(arc_order)
        arc, ends = [], []
        for leg, a, v, charge in nodes[len(paths) :]:
            end0, end1 = np.split(np.column_stack((a, v)), 2)
            delta = end0 - end1
            xyz = tube_jacobian(geo["cap"], np.c_[a, v, np.zeros_like(a)])[0][:, leg]
            B = spherical_arrays(xyz, main, include_gradient=False)[2] @ br
            Y = spherical_arrays(xyz, seed, include_gradient=False)[2]
            ends.append((-charge * B**2) @ Y)
            circulation = np.zeros(len(seed.n))
            for u, w in zip((1 + z) / 2, weights / 2, strict=True):
                q = end1 + u * delta
                X, J = tube_jacobian(geo["cap"], np.c_[q, np.zeros(len(q))])
                # Dimensionless arc on the unit sphere, including the
                # distortion of both traced geographic tangents.
                dl = np.einsum("pk,pkc->pc", delta, J[:, :2, leg]) / OUTER
                _, _, U, gradU = spherical_arrays(X[:, leg], main)
                _, _, Y, gradY = spherical_arrays(X[:, leg], seed)
                B, dB = U @ br, np.einsum("pc,pch,h->p", dl, gradU, br)
                dY = np.einsum("pc,pch->ph", dl, gradY)
                # The prescribed E is +grad_S(Br^2 Y), not -grad_S.
                circulation += (
                    w * charge[len(q) :] @ (2 * (B * dB)[:, None] * Y + B[:, None] ** 2 * dY)
                )
            arc.append(circulation)
        arcs.append(unit * np.array(arc))
        endpoints.append(unit * np.array(ends))
    arcs, endpoints = np.array(arcs), np.array(endpoints)
    errors = [
        [float(voltage_spectrum(row[i : i + 8], chol)[0]) for i in range(0, len(paths), 8)]
        for row in arcs - endpoints
    ]
    write_packet(
        output,
        dict(arcs_V=arcs, endpoints_V=endpoints),
        dict(
            scope=electric_arcs.__doc__,
            geometry_sha256=gh,
            paths=paths,
            footprint_and_arc_orders=rules,
            maximum_arc_minus_endpoint_RMS_V_by_group=errors,
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output):
    """Measure the signed Faraday defect on every re-solved trial."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    previous, _ = packet("localized-cap-same-worst-drive", ["unit_drive_2"])
    original, om = packet("localized-cap-repaired-Faraday-and-work", ["residual_V"])
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram", "seed_degree", "selected_seed"],
    )
    G = drive["physical_drive_gram"]
    chol = cholesky(G, lower=True)
    gh = dm["geometry_sha256"]
    assert om["geometry_sha256"] == gh
    examples = np.column_stack((drive["selected_seed"], previous["unit_drive_2"]))
    np.testing.assert_allclose(np.diag(examples.T @ G @ examples), 1, atol=1e-9)
    fields = (("coarse", 48), ("fine", 48), ("fine", 64))
    observers = (("high", 64), ("higher", 64), ("higher", 80))
    groups = ("original", "first band", "target band", "fresh in target", "fresh beyond target")
    paths, flux, electric = [], [], []
    for j, (obs, q) in enumerate(observers):
        f, e = [], []
        for name in ("original", "new", "fresh"):
            o, m = packet(
                f"cap-band1-tensor5-{name}-{obs}-q{q}",
                ["flux", "electric", "endpoint_separation_km"],
            )
            assert (
                m["geometry_sha256"] == gh and m["refinement"] == [1, 5] and m["width_km"] == 500
            )
            if not f and not j:
                labels = m["current_labels"]
            assert labels == m["current_labels"]
            if j == 0:
                paths.extend(m["paths"])
            start = sum(len(a) for a in f)
            assert paths[start : start + len(m["paths"])] == m["paths"]
            f.append(o["flux"])
            e.append(o["electric"])
        flux.append(np.vstack(f))
        electric.append(np.vstack(e))
    F, E = np.array(flux), np.array(electric)
    assert E.shape == (3, 40, 81)
    np.testing.assert_allclose(E[1:], np.repeat(E[:1], 2, axis=0), rtol=2e-10, atol=3e-11)
    arc, am = packet("cap-band1-forty-physical-upper-arcs", ["arcs_V"])
    assert am["geometry_sha256"] == gh and am["paths"] == paths
    toroidal_flux = []
    for name in ("same", "refined"):
        tor, tm = packet(f"cap-band1-forty-toroidal-{name}", ["flux"])
        assert (
            tm["geometry_sha256"] == gh and tm["paths"] == paths and tm["source_labels"] == labels
        )
        toroidal_flux.append(tor["flux"])
    dF_toroidal = toroidal_flux[1] - toroidal_flux[0]
    parent, _ = packet("common-field-switch-p3m5-fine", ["mass", "kept"])
    keep = np.r_[parent["kept"], np.arange(len(parent["mass"]), F.shape[-1])]
    residual, native_circuits, closed, energy = [], [], [], []
    stage_controls, equations, missing_rate = [], [], []
    for rule, q in fields:
        a, m = packet(
            f"cap-band1-tensor5-switch-{rule}-q{q}",
            ["rate", "selected_seed", "original_circuits_V", "work", "missing_test_gram"],
        )
        assert gh == m["geometry_sha256"] and labels == m["footprint_settings"]["current_labels"]
        np.testing.assert_array_equal(a["selected_seed"], examples[:, :2])
        orders = [r["tensor_degrees"] for r in m["rows"]]
        assert orders == [None] + [[i, j] for i in range(2, 6) for j in range(2, 6)]
        unit = m["voltage_unit"]
        # Each F is an independent source-to-flux map, not the
        # magnetic work matrix used to produce the saved rates.
        R = unit * (E[:, None] + F[:, None] @ a["rate"])
        residual.append(R)
        closed.append(a["original_circuits_V"][:, 12:])
        # Neither boundary normal rate changes at this switch. Both
        # sources of the zero-normal magnetic field and their old/new
        # mutuals are still essential to its squared rate norm.
        t, tm = packet(f"cap-band1-tensor5-T-{rule}", ["energy"])
        p, pm = packet(f"cap-band1-tensor5-P-{rule}" + ("-q64" if q == 64 else ""), ["energy"])
        assert all(v["sha256"] in m["provenance"].values() for v in (tm, pm))
        end = a["rate"].shape[1]
        nold = end - sum(label[2] >= 6 for label in labels)
        r = a["rate"][-1] @ examples
        norms = []
        # Only the original eight were appended as virtual test fields
        # in H. Their rows are never enforced. On these exact circuits
        # distinguish omitted trial equations from reconstructing the
        # flux with a different magnetic field.
        native_flux = (p["energy"] + t["energy"])[end:, :end]
        native_circuits.append(unit * (a["work"][end:] + native_flux @ a["rate"]))
        # Dual norm of the eight virtual residuals. Any magnetic
        # correction retaining the solved equations must have at
        # least this norm, in this field approximation. No test is fit.
        missing_rate.append(
            solve_triangular(
                cholesky(a["missing_test_gram"][-1], lower=True),
                native_circuits[-1][-1] / unit,
                lower=True,
            )
        )
        for field in (p, t):
            H = field["energy"][:end, :end]
            x, y = r[:nold], r[nold:]
            norms.append(
                [
                    np.sum(x * (H[:nold, :nold] @ x), 0),
                    2 * np.sum(x * (H[:nold, nold:] @ y), 0),
                    np.sum(y * (H[nold:, nold:] @ y), 0),
                ]
            )
        work = -np.sum(r * (a["work"][:end] @ examples), 0)
        np.testing.assert_allclose(np.sum(norms, axis=(0, 1)), work, rtol=1e-7)
        equations.append(
            (
                p["energy"][np.ix_(keep, keep)],
                t["energy"][np.ix_(keep, keep)],
                a["work"][keep],
                a["rate"][-1, keep],
            )
        )
        energy.append(norms)
        stage_controls.append(
            dict(
                physical_counts=[r["current_count"] for r in m["rows"]],
                maximum_equation_residual=max(r["relative_equation"] for r in m["rows"]),
                minimum_scaled_energy=min(r["minimum_scaled_energy"] for r in m["rows"]),
                common_field_blocks_relative=m["old_energy_block_relative_difference"],
            )
        )
    R = np.array(residual)
    native_circuits = np.array(native_circuits)
    # This changes observation of a fixed rate, not the magnetic solve.
    toroidal_change = np.array([unit * dF_toroidal[:, keep] @ r for _, _, _, r in equations])
    # Coordinate sensitivities need not be observable. Compare to
    # pivoted LU in the original, unscaled physical coordinates.
    solver_change = np.array(
        [
            (unit * F[-1][:, keep]) @ (lu_solve(lu_factor(p + t), -b) - r)
            for p, t, b, r in equations
        ]
    )
    attribution = np.array(
        [
            observed_work_changes(eq1, eq2, unit * F[-1][:, keep])
            for eq1, eq2 in zip(equations[:-1], equations[1:], strict=True)
        ]
    )
    remainder = attribution.sum(axis=1) - np.diff(R[:, -1, -1], axis=0)

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=-2))

    budget = {}
    worst = np.empty((*R.shape[:3], len(groups)))
    fixed = []
    witness = []
    for i, name in enumerate(groups):
        sl = slice(8 * i, 8 * i + 8)
        D = R[:, :, :, sl]
        for case in np.ndindex(D.shape[:3]):
            worst[(*case, i)] = voltage_spectrum(D[case], chol)[0]
        final = D[-1, -1, -1]
        maximizer = voltage_spectrum(final, chol)[1]
        bad = final @ maximizer
        maximizer *= np.sign(bad[np.argmax(abs(bad))])
        fixed.append(maximizer)
        direct = unit * E[-1, sl]
        applied = voltage_spectrum(direct, chol)[0]
        defects = (
            D[2, 2, -1] - D[1, 2, -1],
            D[1, 2, -1] - D[0, 2, -1],
            D[2, 1, -1] - D[2, 0, -1],
            D[2, 2, -1] - D[2, 1, -1],
            D[2, 2, -1] - D[2, 2, orders.index([4, 4])],
        )
        A = np.column_stack((examples, maximizer))
        same = rms(D @ A)
        g = dict(
            applied_example_RMS_V=rms(direct @ examples).tolist(),
            previous_trial_RMS_V=same[-1, -1, 0].tolist(),
            final_RMS_V=same[-1, -1, -1].tolist(),
            maximum_residual_before_V=float(worst[-1, -1, 0, i]),
            maximum_residual_after_V=float(worst[-1, -1, -1, i]),
            maximum_applied_V=float(applied),
            direct_arc_minus_applied_RMS_V=float(
                voltage_spectrum(arc["arcs_V"][-1, sl] - direct, chol)[0]
            ),
            relative_operator_defect=float(worst[-1, -1, -1, i] / applied),
            applied_on_worst_RMS_V=float(np.linalg.norm(direct @ maximizer) / np.sqrt(8)),
            changes_on_fixed_drives_V=[rms(b @ A).tolist() for b in defects],
            maximum_changes_V=[float(voltage_spectrum(b, chol)[0]) for b in defects],
            refined_toroidal_flux_change_on_final_rate_V=rms(toroidal_change[-1, sl] @ A).tolist(),
            refined_toroidal_flux_change_max_RMS_V=float(
                voltage_spectrum(toroidal_change[-1, sl], chol)[0]
            ),
            work_change_attribution_RMS_V=rms(attribution[:, :, sl] @ A).tolist(),
            work_change_closure_max_RMS_V=[
                float(voltage_spectrum(b[sl], chol)[0]) for b in remainder
            ],
            unscaled_LU_minus_equilibrated_Cholesky_max_RMS_V=[
                float(voltage_spectrum(b[sl], chol)[0]) for b in solver_change
            ],
            seed_degree_max_RMS_V=[],
        )
        work_components = []
        for step, change in zip(attribution, np.diff(D[:, -1, -1], axis=0), strict=True):
            voltage, c = voltage_spectrum(change, chol)
            work_components.append([float(voltage), *rms(step[:, sl] @ c[:, None])[:, 0].tolist()])
        g["maximum_work_change_and_its_drive_poloidal_toroidal_contributions_V"] = work_components
        for degree in range(9):
            ix = drive["seed_degree"] <= degree
            g["seed_degree_max_RMS_V"].append(
                float(voltage_spectrum(final[:, ix], cholesky(G[np.ix_(ix, ix)], lower=True))[0])
            )
        if i < 3:
            # Same 676 currents, same observer, same fine field,
            # same source integration as the saved prior experiment.
            change = voltage_spectrum(D[1, 2, 0] - original["residual_V"][-1, -1, sl], chol)[0]
            g["prior_result_reproduction_V"] = float(change)
            if change > 0.01:
                raise ArithmeticError(f"The common physical trial differs by {change:g} V.")
        if i == 0:
            same_worst, lower_bound = [], []
            for b, native, z, (_, _, load, rate) in zip(
                D[:, -1, -1], native_circuits[:, -1], missing_rate, equations, strict=True
            ):
                c = voltage_spectrum(b, chol)[1]
                lower_bound.append(
                    float(np.linalg.norm(z @ c) / np.sqrt(-(rate @ c) @ (load @ c)))
                )
                same_worst.append(
                    [
                        float(np.linalg.norm(M @ c) / np.sqrt(len(b)))
                        for M in (b, native, b - native)
                    ]
                )
            g["independent_virtual_difference_on_each_independent_worst_V"] = same_worst
            g["minimum_missing_magnetic_rate_norm_relative_on_same_drive"] = lower_bound
            g["original_virtual_equation_max_RMS_V"] = [
                float(voltage_spectrum(b[-1], chol)[0]) for b in native_circuits
            ]
            g["independent_minus_virtual_max_RMS_V"] = [
                float(voltage_spectrum(b, chol)[0]) for b in D[:, -1, -1] - native_circuits[:, -1]
            ]
        budget[name] = g
        witness.append(final @ maximizer)
    write_packet(
        output,
        dict(
            residual_V=R,
            electric_V=unit * E,
            original_virtual_equation_V=native_circuits,
            refined_toroidal_flux_change_V=toroidal_change,
            examples_and_prior_drive=examples,
            worst_V=worst,
            worst_drive=fixed,
            worst_signed_V=witness,
            closed_ribbons_V=closed,
            change_drive_poloidal_toroidal_V=attribution,
            unscaled_LU_minus_equilibrated_Cholesky_V=solver_change,
            parent_mutual_new_squared_rate_PT=energy,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            groups=groups,
            paths=paths,
            fields=fields,
            observers=observers,
            orders=orders,
            current_and_work_checks=stage_controls,
            work_change_axes="coarse48→fine48 or fine48→fine64; drive, poloidal or toroidal work; path; drive coordinate",
            error_changes=[
                "source integration 48 to 64",
                "magnetic resolution coarse to fine at source order 48",
                "Green/Poisson observer rule L112 to L144, including its shell and footprint quadratures, at local source order 64",
                "observation source order 64 to 80 at degree 144",
                "current space (4,4) to (5,5) at fixed field and observation",
            ],
            drive_columns=[
                "example 7",
                "example 8",
                "previous worst target-band drive",
                "group's final worst drive",
            ],
            gate="Maximum residual / maximum applied voltage < 1% in every fixed eight-circuit group (necessary not sufficient).",
            volts=budget,
            provenance=pr,
        ),
        source=__file__,
    )

    trial = [0] + [orders.index([p, p]) for p in range(2, 6)]
    # Fixed previous drive, not a different maximizer in each cell.
    Z = rms(R[-1, -1, 1:, 16:24] @ examples[:, 2:3])[:, 0].reshape(4, 4)
    plot_convergence(output, worst[-1, -1, trial], Z)


def plot_convergence(output, worst, Z):
    """Compare local tensor refinement on the same physical circuits."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    for i, (color, marker, label) in enumerate(
        zip(
            ("#465459", "#5e8694", "#ad4b30", "#146973", "#b89542"),
            "o^sDv",
            ("Original", "First band", "Target", "Fresh · target", "Fresh · beyond"),
            strict=True,
        )
    ):
        axes[0].plot(np.arange(1, 6), worst[:, i], color=color, marker=marker, label=label)
    axes[0].set_xticks(range(1, 6), ["Base", "2", "3", "4", "5"])
    axes[0].set_xlabel("Local tensor degree, both directions")
    axes[0].set_ylabel("Worst Faraday imbalance (V RMS)")
    axes[0].set_yscale("log")
    axes[0].set_yticks([3, 5, 10, 20, 50], ["3", "5", "10", "20", "50"])
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[0].set_title("A   Five sets of held-out circuits", loc="left")
    im = axes[1].imshow(Z, origin="lower", aspect="auto", cmap="cividis")
    axes[1].set_xticks(range(4), range(2, 6))
    axes[1].set_yticks(range(4), range(2, 6))
    axes[1].set_xlabel("Longitude degree")
    axes[1].set_ylabel("Apex-angle degree")
    axes[1].set_title("B   Same previously failing drive", loc="left")
    for i, j in np.ndindex(Z.shape):
        axes[1].text(
            j,
            i,
            f"{Z[i, j]:.1f}",
            ha="center",
            va="center",
            color="white" if im.norm(Z[i, j]) < 0.55 else "black",
        )
    fig.colorbar(im, ax=axes[1], label="Target-circuit imbalance (V RMS)")
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--electric-arcs", action="store_true")
    args = parser.parse_args()
    (electric_arcs if args.electric_arcs else compare)(args.folder, args.output)
