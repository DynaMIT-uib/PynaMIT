"""Attribute the difference between two physical switch-on solutions.

For H r = -e, the finite difference is exactly
H₂(r₂-r₁) = -Δe - ΔH_poloidal r₁ - ΔH_toroidal r₁.
Measure the three resulting rates on the same independent circuits.
No derivative, truncated inverse or fit to those circuits is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from localized_cap_results import voltage_spectrum
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cho_factor, cho_solve, cholesky
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def check_sources(folder, output):
    """Observe one fixed local current on three physical spheres."""
    pr = {}
    geo, native, _, gh = physical_current_sources(folder, pr)
    sol, sm = read_arrays(
        folder / "localized-cap-switch-whole-quadratic-ring16-fine-q22-20261125.npz",
        pr,
        keys=["rate", "selected_seed"],
    )
    assert sm["geometry_sha256"] == gh
    count = sm["footprint_settings"]["train"]
    step = sol["rate"][-1, -count:] @ sol["selected_seed"]
    h = SHBasis(48, 48, legendre_method="scipy")
    ell = np.asarray(h.n)
    w = np.sqrt(4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
    orders = (14, 22, 34, 48, 64)
    caps = [CapFootprints.ring(geo, 16, q, quadratic=True, whole=True)[0] for q in orders]
    radii = (1.08, 1.3, 1.49)
    poloidal, toroidal, panel_change = [], [], []
    for r in radii:
        form = shell_current_source(geo, native, r, (36, 40, 192, 8)).form
        form.factor()
        reference, finer = [
            form.poisson_work_factor(caps[0].shell_load(form, r, panel_order=q) @ step)
            for q in (14, 22)
        ]
        panel_change.append(
            np.linalg.norm(finer - reference, axis=0) / np.linalg.norm(finer, axis=0)
        )
        df, tor = [], []
        for cap in caps:
            df.append(w * (cap.shell_harmonics(h, r, radial=False)[1] @ step))
            source = form.poisson_work_factor(cap.shell_load(form, r, panel_order=None) @ step)
            tor.append(np.linalg.norm(source - finer, axis=0) / np.linalg.norm(finer, axis=0))
        poloidal.append(
            np.linalg.norm(np.array(df) - df[-1], axis=1) / np.linalg.norm(df[-1], axis=0)
        )
        toroidal.append(tor)
    write_packet(
        output,
        dict(
            radii=radii,
            source_orders=orders,
            poloidal_df_relative=poloidal,
            native_toroidal_relative=toroidal,
            native_panel_change=panel_change,
        ),
        dict(
            geometry_sha256=gh,
            source_orders=orders,
            radii=radii,
            poloidal_df_relative=np.asarray(poloidal).tolist(),
            native_toroidal_relative=np.asarray(toroidal).tolist(),
            native_panel_change=np.asarray(panel_change).tolist(),
            scope="Two fixed local rate combinations only. Horizontal solenoidal current uses its spherical L2 norm relative to order 64. Each native toroidal field uses its shell magnetic-energy norm relative to the knot-integrated load. Neither compares a trajectory.",
            provenance=pr,
        ),
        source=__file__,
    )


def observed_work_changes(first, second, flux):
    """Attribute voltage changes to drive and both field components."""
    p1, t1, e1, r1 = first
    p2, t2, e2, _ = second
    H = p2 + t2
    scale = np.sqrt(H.diagonal())
    L = cho_factor(H / np.outer(scale, scale), lower=True)
    # H₂ Δr = −Δe − ΔH_P r₁ − ΔH_T r₁; every term uses the same field.
    return np.array(
        [
            flux @ (cho_solve(L, -b / scale[:, None]) / scale[:, None])
            for b in (e2 - e1, (p2 - p1) @ r1, (t2 - t1) @ r1)
        ]
    )


def measure(folder, output):
    """Separate actual re-solves, field quadrature and observation."""
    provenance = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), provenance, keys=keys)

    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        provenance,
        keys=["physical_drive_gram", "selected_seed", "seed_degree"],
    )
    seed, G = drive["selected_seed"], drive["physical_drive_gram"]
    chol = cholesky(G, lower=True)
    gh = dm["geometry_sha256"]
    parent, _ = packet("common-field-switch-p3m5-fine", ["mass", "kept"])
    n = len(parent["mass"])
    groups = (slice(0, 8), slice(8, 16), slice(16, 24))
    F, E = [], []
    tag = "whole-quadratic-ring16"
    for observer, q in (("high", 64), ("higher", 64), ("higher", 80)):
        flux, direct = [], []
        for group in ("independent", "new-paths"):
            obs, meta = packet(
                f"localized-cap-{group}-{tag}-{observer}-q{q}", ["electric", "flux"]
            )
            assert meta["geometry_sha256"] == gh and meta["width_km"] == 500
            flux.append(obs["flux"])
            direct.append(obs["electric"])
        F.append(np.vstack(flux))
        E.append(np.vstack(direct))
    E, F = np.asarray(E), np.asarray(F)
    keep = np.r_[parent["kept"], np.arange(n, F.shape[-1])]
    F = F[:, :, keep]

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=-2))

    cases = [
        ("coarse", 14, False),
        ("coarse", 22, False),
        ("fine", 22, False),
        ("coarse", 22, True),
        ("fine", 22, True),
        ("coarse", 48, True),
        ("fine", 48, True),
    ]
    fields, error, stages, data = [], [], [], {}
    for rule, order, panel in cases:
        ttag = "cell-integrated-ring16" if panel else tag
        torder = 22 if panel else order
        P, pm = packet(f"localized-cap-P-{tag}-{rule}-q{order}", ["energy"])
        T, tm = packet(f"localized-cap-T-{ttag}-{rule}-q{torder}", ["energy"])
        trial = ttag if order != 48 else "repaired-ring16"
        sol, sm = packet(
            f"localized-cap-switch-{trial}-{rule}-q{order}",
            ["rate", "work", "original_circuits_V", "selected_seed"],
        )
        assert gh == pm["geometry_sha256"] == tm["geometry_sha256"] == sm["geometry_sha256"]
        for report in (sm, pm, tm):
            np.testing.assert_array_equal(
                report["footprint_settings"]["current_labels"], meta["current_labels"]
            )
        np.testing.assert_array_equal(sol["selected_seed"], seed)
        ref = sm["provenance"]
        for report in (pm, tm):
            assert report["sha256"] in ref.values()
        unit = sm["voltage_unit"]
        p, t = (v["energy"][np.ix_(keep, keep)] for v in (P, T))
        e, r = sol["work"][keep], sol["rate"][-1, keep]
        fields.append((p, t, e, r))
        D = unit * (E + F @ r)
        error.append(D)
        step = r @ seed
        old = keep < n
        pieces = []
        for h in (p, t):
            x, y = step[old], step[~old]
            pieces.append(
                np.array(
                    [
                        np.sum(x * (h[np.ix_(old, old)] @ x), axis=0),
                        2 * np.sum(x * (h[np.ix_(old, ~old)] @ y), axis=0),
                        np.sum(y * (h[np.ix_(~old, ~old)] @ y), axis=0),
                    ]
                )
            )
        work = -np.sum(step * (e @ seed), axis=0)
        np.testing.assert_allclose(np.sum(pieces, axis=(0, 1)), work, rtol=1e-8)
        k = len(stages)
        data[f"stage{k}_rate_norm_parent_mutual_local_PT"] = pieces
        stages.append(
            dict(
                rule=rule,
                source_order=order,
                cell_panel_order=tm.get("cell_panel_order"),
                current_count=len(keep),
                residual_RMS_V=[rms(D[-1, s] @ seed).tolist() for s in groups],
                worst_RMS_V=[float(voltage_spectrum(D[-1, s], chol)[0]) for s in groups],
                closed_five_RMS_V=rms(sol["original_circuits_V"][-1, 12:]).tolist(),
                observed_degree_change_V=[
                    rms((D[1, s] - D[0, s]) @ seed).tolist() for s in groups
                ],
                observed_source_change_V=[
                    rms((D[2, s] - D[1, s]) @ seed).tolist() for s in groups
                ],
                scaled_equation_residual=sm["rows"][-1]["relative_equation"],
            )
        )

    comparisons = []
    for first, second in ((0, 1), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6)):
        parts = observed_work_changes(fields[first], fields[second], unit * F[-1])
        total = error[second][-1] - error[first][-1]
        closure = parts.sum(0) - total
        # This checks attribution algebra against the two saved solves,
        # not physics. The comparison is absolute, in physical volts.
        closure_max = float(np.max(np.abs(closure @ seed)))
        if closure_max > 1e-3:
            raise ArithmeticError(f"Work attribution missed {closure_max:g} V on the two drives.")
        data[f"delta{first}_{second}_electric_poloidal_toroidal_V"] = parts
        comparisons.append(
            dict(
                first=first,
                second=second,
                signed_change_RMS_V=[rms(total[s] @ seed).tolist() for s in groups],
                contributions_RMS_V=[rms(parts[:, s] @ seed).tolist() for s in groups],
                attribution_max_abs_V=closure_max,
                attribution_operator_RMS_V=[
                    float(voltage_spectrum(closure[s], chol)[0]) for s in groups
                ],
            )
        )

    final = error[-1][-1]
    coverage = []
    for s in groups:
        maximum, worst = voltage_spectrum(final[s], chol)
        by_degree = []
        for degree in range(9):
            ix = drive["seed_degree"] <= degree
            by_degree.append(
                float(
                    voltage_spectrum(final[s][:, ix], cholesky(G[np.ix_(ix, ix)], lower=True))[0]
                )
            )
        coverage.append(
            dict(
                worst_RMS_V=float(maximum),
                applied_on_worst_RMS_V=float(rms((unit * E[-1, s] @ worst)[:, None])[0]),
                worst_by_maximum_seed_degree_RMS_V=by_degree,
            )
        )
    names = ("benchmark", "inside", "outside")
    old, oldm = packet("localized-cap-whole-results", ["worst_" + k for k in names])
    assert oldm["geometry_sha256"] == gh
    progression = np.array(
        [
            [
                old["worst_" + name][-1, -1, 0],
                oldm["summary"][name]["annulus_worst_V"],
                stages[-2]["worst_RMS_V"][i],
                coverage[i]["worst_RMS_V"],
            ]
            for i, name in enumerate(names)
        ]
    )
    write_packet(
        output,
        dict(
            **data,
            electric_V=unit * E,
            residual_V=error,
            selected_seed=seed,
            worst_by_trial_V=progression,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            groups=["original", "new inside", "new outside first band"],
            observer_rules=[[112, 64], [144, 64], [144, 80]],
            stages=stages,
            comparisons=comparisons,
            final_coverage=coverage,
            provenance=provenance,
            note="A switch-rate norm includes all mutuals but is not an energy balance along a time history.",
        ),
        source=__file__,
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    for row, color, marker, label in zip(
        progression,
        ("#444444", "#226679", "#ac6827"),
        "o^s",
        ("Original eight", "New eight · inside", "New eight · outside"),
        strict=True,
    ):
        axes[0].plot(row, color=color, marker=marker, label=label)
    axes[0].set_xticks(range(4), ["Smooth\n245", "One band\n436", "Coarse\n676", "Fine\n676"])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Worst of 81 drive directions (V RMS)")
    axes[0].set_title("A   Same physical circuits", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    for k, (color, marker) in enumerate(zip(("#166b7e", "#984825"), "os", strict=True)):
        for j, s in enumerate(groups):
            x = 9 * j + np.arange(1, 9) + (k - 0.5) * 0.3
            axes[1].scatter(
                x,
                final[s] @ seed[:, k],
                c=color,
                marker=marker,
                s=20,
                label=f"Drive {k + 7}" if j == 0 else None,
            )
    axes[1].axhline(0, color="0.45", lw=0.8)
    axes[1].set_xticks([4.5, 13.5, 22.5], ["Original", "New, inside", "New, outside"])
    axes[1].set_ylabel("Signed Faraday imbalance (V)")
    axes[1].set_title("B   Each circuit on the repaired fine solve", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("IGRF switch-on: 500 km footprints, unchanged boundary laws")
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


def hold_drive_fixed(folder, output):
    """Compare signed errors on *one and the same* worst drive."""
    pr = {}
    a, m = read_arrays(
        folder / "localized-cap-repaired-Faraday-and-work-20261125.npz",
        pr,
        keys=["residual_V", "electric_V"],
    )
    d, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    G = d["physical_drive_gram"]
    L = cholesky(G, lower=True)
    solve, sm = read_arrays(
        folder / "localized-cap-switch-repaired-ring16-fine-q48-20261125.npz", pr, keys=["rate"]
    )
    gh = m["geometry_sha256"]
    assert gh == dm["geometry_sha256"] == sm["geometry_sha256"]
    assert sm["sha256"] in m["provenance"].values()
    _, om = read_arrays(
        folder / "localized-cap-independent-whole-quadratic-ring16-higher-q80-20261125.npz",
        pr,
        keys=[],
    )
    obs, nm = read_arrays(
        folder / "localized-cap-new-paths-whole-quadratic-ring16-higher-q80-20261125.npz",
        pr,
        keys=["flux", "electric"],
    )
    assert om["geometry_sha256"] == gh == nm["geometry_sha256"]
    paths = om["paths"] + nm["paths"]
    R = a["residual_V"]
    rows, arrays = [], {}
    for i, name in enumerate(m["groups"]):
        sl = slice(8 * i, 8 * i + 8)
        fine = R[-1, -1, sl]
        _, drive = voltage_spectrum(fine, L)
        # Only fix the arbitrary SVD sign for a reproducible listing.
        v = fine @ drive
        drive *= np.sign(v[np.argmax(abs(v))])
        np.testing.assert_allclose(drive @ G @ drive, 1, atol=1e-9)
        voltages = R[:, :, sl] @ drive
        rms = np.sqrt(np.mean(voltages**2, axis=-1))
        parts = [
            R[-1, -1, sl] - R[-2, -1, sl],
            R[-1, 1, sl] - R[-1, 0, sl],
            R[-1, 2, sl] - R[-1, 1, sl],
        ]
        along = np.array([p[2] == "apex" for p in paths[sl]])
        share = np.sum(voltages[-1, -1, along] ** 2) / np.sum(voltages[-1, -1] ** 2)
        arrays[f"unit_drive_{i}"] = drive
        arrays[f"signed_stage_observer_circuit_V_{i}"] = voltages
        rows.append(
            dict(
                group=name,
                paths=paths[sl],
                electric_V=(a["electric_V"][-1, sl] @ drive).tolist(),
                signed_fine_V=voltages[-1, -1].tolist(),
                coarse_fine_RMS_V=rms[-2:, -1].tolist(),
                changes_RMS_V=[float(np.sqrt(np.mean((b @ drive) ** 2))) for b in parts],
                maximum_changes_RMS_V=[float(voltage_spectrum(b, L)[0]) for b in parts],
                meridional_share_of_squared_error=float(share),
            )
        )
    labels = np.array(sm["footprint_settings"]["current_labels"])
    nested = []
    for k, row in enumerate(sm["rows"]):
        if row["family"] != "quadratic":
            continue
        ring = row["ring"]
        use = labels[:, 0] % (16 // ring) == 0 if ring else np.zeros(len(labels), dtype=bool)
        D = sm["voltage_unit"] * (obs["electric"][8:] + obs["flux"][8:] @ solve["rate"][k])
        nested.append(
            dict(
                current_count=row["current_count"],
                currents_per_band=np.bincount(labels[use, 3], minlength=4).tolist(),
                worst_outer_RMS_V=float(voltage_spectrum(D, L)[0]),
            )
        )
    write_packet(
        output,
        arrays,
        dict(
            geometry_sha256=gh,
            rows=rows,
            nested_trial=nested,
            changes_in_order=[
                "magnetic field: coarse to fine",
                "observer: degree 112 to 144 at source order 64",
                "observer: source order 64 to 80 at degree 144",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "output"):
        parser.add_argument(name, type=Path)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--source-check",
        action="store_const",
        dest="action",
        const=check_sources,
        help="Isolate integration of a fixed current on three shells.",
    )
    controls.add_argument(
        "--fixed-drive",
        action="store_const",
        dest="action",
        const=hold_drive_fixed,
        help="Compare coarse and fine on the exact same worst applied voltage.",
    )
    parser.set_defaults(action=measure)
    args = vars(parser.parse_args())
    action = args.pop("action")
    action(**args)
