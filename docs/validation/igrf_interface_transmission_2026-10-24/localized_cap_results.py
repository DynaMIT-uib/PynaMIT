"""Compare independently observed localized-current switch solutions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from extend_longitude_potentials import write_packet
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def voltage_spectrum(A, L):
    """Worst eight-circuit RMS per unit RMS applied electric field."""
    whitened = solve_triangular(L, A.T, lower=True).T
    _, s, V = np.linalg.svd(whitened, full_matrices=False)
    return s[0] / np.sqrt(len(A)), solve_triangular(L.T, V[0])


def compare(folder, output, whole=False):
    """Separate source, magnetic-field and observer refinements."""
    pr = {}

    def packet(name, keys):
        return read_arrays(folder / (name + "-20261125.npz"), pr, keys=keys)

    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram", "selected_seed", "seed_degree"],
    )
    L = cholesky(drive["physical_drive_gram"], lower=True)
    seed = drive["selected_seed"]
    gh = dm["geometry_sha256"]
    solvers = (("coarse", 14), ("coarse", 22), ("fine", 22))
    tag = ("whole-" if whole else "") + "quadratic-ring16"
    observers = (("high", 32), ("higher", 38))
    if whole:
        # At fixed physics, cross source integration with the field
        # observation and repeat the higher degree at a third order.
        observers += (("high", 64), ("higher", 64), ("higher", 80))
    else:
        observers = (("coarse", 18), ("fine", 26), *observers)
    signed, full, worst, applied, amps, projected, closed = {}, {}, {}, {}, {}, {}, []
    no_transfer, nested, old_on_new, band_flux = {}, {}, {}, {}
    for i, (field, sq) in enumerate(solvers):
        a, m = packet(
            f"localized-cap-switch-{tag}-{field}-q{sq}",
            [
                "rate",
                "finite_upper_V",
                "original_circuits_V",
                "missing_test_gram",
                "selected_seed",
                "work",
            ],
        )
        assert m["geometry_sha256"] == gh
        np.testing.assert_array_equal(a["selected_seed"], seed)
        unit = m["voltage_unit"]
        rows = m["rows"]
        closed.append(a["original_circuits_V"][:, 12:])
        projected[field + str(sq)] = [r["unresolved_fraction_of_test_energy"] for r in rows]
        if field == "fine":
            # Keep the curvature but suppress interpatch transfers.
            # This extra factorial control uses the unchanged load.
            par, _ = packet("common-field-switch-p3m5-fine", ["kept", "mass"])
            n = len(par["mass"])
            labels = np.asarray(m["footprint_settings"]["current_labels"])
            active = np.r_[par["kept"], n + np.flatnonzero(labels[:, 2] != 2)]
            parts = {}
            partial = {}
            step = a["rate"][-1] @ seed
            for key in ("P", "T"):
                p, pm = packet(f"localized-cap-{key}-{tag}-fine-q22", ["energy"])
                assert pm["geometry_sha256"] == gh
                if whole:
                    # The new rings are inserted before the eight
                    # withheld tests, not between any old coordinates.
                    old, oldm = packet(
                        f"localized-cap-{key}-quadratic-ring16-fine-q22", ["energy"]
                    )
                    assert oldm["geometry_sha256"] == gh
                    inner_count = oldm["footprint_settings"]["train"]
                    inner_end = n + inner_count
                    np.testing.assert_array_equal(
                        labels[:inner_count, :3], oldm["footprint_settings"]["current_labels"]
                    )
                    ix = np.r_[0:inner_end, len(step) : len(p["energy"])]
                    old_block = p["energy"][np.ix_(ix, ix)]
                    np.testing.assert_allclose(old_block, old["energy"], rtol=5e-10, atol=3e-14)
                    nested[key + "_energy_block_relative"] = float(
                        np.linalg.norm(old_block - old["energy"]) / np.linalg.norm(old["energy"])
                    )
                parts[key] = p["energy"][: len(step), : len(step)]
                h = parts[key]
                x, y = step[:n], step[n:]
                partial[key] = np.stack(
                    (
                        np.sum(x * (h[:n, :n] @ x), axis=0),
                        2 * np.sum(x * (h[:n, n:] @ y), axis=0),
                        np.sum(y * (h[n:, n:] @ y), axis=0),
                    )
                )
            H = parts["P"] + parts["T"]
            norm = np.sqrt(H.diagonal()[active])
            restricted = np.zeros_like(a["rate"][-1])
            restricted[active] = (
                solve(
                    H[np.ix_(active, active)] / np.outer(norm, norm),
                    -a["work"][active] / norm[:, None],
                    assume_a="pos",
                )
                / norm[:, None]
            )
            rate_norm = np.sum(step * (H @ step), axis=0)
            work = -np.sum(step * (a["work"][: len(step)] @ seed), axis=0)
            np.testing.assert_allclose((partial["P"] + partial["T"]).sum(0), rate_norm, rtol=1e-8)
            np.testing.assert_allclose(work, rate_norm, rtol=1e-8)
            if whole:
                inner, _ = packet("localized-cap-switch-quadratic-ring16-fine-q22", ["rate"])
                inner_step = np.zeros_like(step)
                inner_step[:inner_end] = inner["rate"][-1] @ seed
                diff = step - inner_step
                gain = np.sum(diff * (H @ diff), axis=0)
                inner_norm = np.sum(inner_step * (H @ inner_step), axis=0)
                np.testing.assert_allclose(inner_norm + gain, rate_norm, rtol=1e-8)
                nested["additional_fraction_of_rate_norm_squared"] = (gain / rate_norm).tolist()
        for group, prefix in (("benchmark", "independent"), ("new", "new-paths")):
            checks = observers if group == "benchmark" or whole else observers[1:]
            npath = 8 if group == "benchmark" else 16
            for j, (rule, q) in enumerate(checks):
                o, om = packet(f"localized-cap-{prefix}-{tag}-{rule}-q{q}", ["flux", "electric"])
                assert om["geometry_sha256"] == gh
                np.testing.assert_array_equal(
                    om["current_labels"], m["footprint_settings"]["current_labels"]
                )
                if group == "benchmark":
                    assert om["paths"] == m["footprint_settings"]["held_out_paths"]
                # Older independent packets include the corresponding
                # sharp circuits first. The last rows are always finite.
                F = o["flux"][-npath:]
                E = unit * o["electric"][-npath:]
                defect = E + unit * F @ a["rate"]
                names = ("benchmark",) if group == "benchmark" else ("inside", "outside")
                for idx, name in enumerate(names):
                    sl = slice(8 * idx, 8 * (idx + 1))
                    if name not in signed:
                        shape = (len(solvers), len(checks), len(rows))
                        signed[name] = np.empty((*shape, 8, 2))
                        full[name] = np.empty((*shape, 8, len(seed)))
                        worst[name] = np.empty(shape)
                        amps[name] = np.empty((*shape, len(seed)))
                        applied[name] = E[sl]
                    np.testing.assert_allclose(E[sl], applied[name], atol=1e-6, rtol=1e-10)
                    full[name][i, j] = defect[:, sl]
                    signed[name][i, j] = defect[:, sl] @ seed
                    if field == "fine" and j == len(checks) - 1:
                        no_transfer[name] = (E[sl] + unit * F[sl] @ restricted) @ seed
                        if whole:
                            old_on_new[name] = E[sl] + unit * F[sl, :inner_end] @ inner["rate"][-1]
                    if whole and field == "fine":
                        band = np.r_[np.full(n, -1), labels[:, 3]]
                        pieces = np.array(
                            [unit * F[sl][:, band == k] @ step[band == k] for k in np.unique(band)]
                        )
                        np.testing.assert_allclose(
                            pieces.sum(0) + E[sl] @ seed, signed[name][i, j, -1], atol=1e-7
                        )
                        band_flux.setdefault(name, []).append(pieces)
                    for k, V in enumerate(defect[:, sl]):
                        worst[name][i, j, k], amps[name][i, j, k] = voltage_spectrum(V, L)
    summary = {}
    relative = 1 / np.sqrt(8)

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=-2))

    if whole:
        old_keys = ["all_drives_" + g for g in signed]
        annulus, am = packet("localized-cap-annular-results", old_keys)
        assert am["geometry_sha256"] == gh
    for name, v in signed.items():
        A = applied[name]
        maximum, _ = voltage_spectrum(A, L)
        # The crossed whole-cap control uses the same q=64 source
        # at observer degrees 112 and 144 (indices 2 and 3).
        low_obs, high_obs = (2, 3) if whole else (-2, -1)
        # These are signed differences at the very same physical paths.
        # The response can rotate; differences between scalar RMSs do
        # not give an uncertainty for the circuit voltages.
        summary[name] = dict(
            applied_RMS_V=rms(A @ seed).tolist(),
            applied_operator_RMS_V=float(maximum),
            initial_V=rms(v[-1, -1, 0]).tolist(),
            final_V=rms(v[-1, -1, -1]).tolist(),
            curvature_without_transfer_V=rms(no_transfer[name]).tolist(),
            worst_final_V=float(worst[name][-1, -1, -1]),
            applied_on_worst_drive_V=float(relative * np.linalg.norm(A @ amps[name][-1, -1, -1])),
            source_change_V=rms(v[1, -1, -1] - v[0, -1, -1]).tolist(),
            field_change_V=rms(v[2, -1, -1] - v[1, -1, -1]).tolist(),
            observer_change_V=rms(v[-1, high_obs, -1] - v[-1, low_obs, -1]).tolist(),
            observer_operator_change_V=float(
                voltage_spectrum(full[name][-1, high_obs, -1] - full[name][-1, low_obs, -1], L)[0]
            ),
            field_operator_change_V=float(
                voltage_spectrum(full[name][2, -1, -1] - full[name][1, -1, -1], L)[0]
            ),
            source_operator_change_V=float(
                voltage_spectrum(full[name][1, -1, -1] - full[name][0, -1, -1], L)[0]
            ),
        )
        if whole:
            earlier = annulus["all_drives_" + name][-1, -1]
            np.testing.assert_allclose(full[name][-1, -1, 0], earlier[0], atol=1e-6, rtol=1e-8)
            first_band = old_on_new[name]
            fine = full[name][-1, :, -1]
            bands = np.asarray(band_flux[name])
            summary[name].update(
                annulus_V=rms(first_band @ seed).tolist(),
                annulus_worst_V=float(voltage_spectrum(first_band, L)[0]),
                annulus_observer_source_change_V=rms((first_band - earlier[-1]) @ seed).tolist(),
                observer_q32_to_q64_L112_V=rms((fine[2] - fine[0]) @ seed).tolist(),
                observer_q38_to_q64_L144_V=rms((fine[3] - fine[1]) @ seed).tolist(),
                observer_q64_to_q80_L144_V=rms((fine[4] - fine[3]) @ seed).tolist(),
                observer_q64_to_q80_operator_L144_V=float(
                    voltage_spectrum(fine[4] - fine[3], L)[0]
                ),
                old_observer_change_by_band_V=rms(bands[1] - bands[0]).tolist(),
            )
            # B_r² times seeds of increasing degree, all normalized in
            # the actual upper E norm, not in coefficient space.
            by_degree = []
            for degree in range(9):
                ix = drive["seed_degree"] <= degree
                chol = cholesky(drive["physical_drive_gram"][np.ix_(ix, ix)], lower=True)
                by_degree.append(float(voltage_spectrum(fine[-1][:, ix], chol)[0]))
            np.testing.assert_allclose(by_degree[-1], summary[name]["worst_final_V"])
            summary[name]["whole_worst_by_max_seed_degree_V"] = by_degree
    data = dict(
        closed_finite_V=closed,
        selected_seed=seed,
        squared_rate_field=rate_norm,
        parent_mutual_local_poloidal=partial["P"],
        parent_mutual_local_toroidal=partial["T"],
    )
    for key, arrays in (
        ("signed", signed),
        ("all_drives", full),
        ("worst", worst),
        ("worst_drive", amps),
        ("electric", applied),
        ("curvature_only", no_transfer),
        ("annulus_on_final_observer", old_on_new),
        ("flux_by_band_parent_then_outward", band_flux),
    ):
        data.update({key + "_" + name: v for name, v in arrays.items()})
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            summary=summary,
            rules=solvers,
            observers=observers,
            cases=[(r["ring"], r["family"], r["current_count"]) for r in rows],
            unresolved_test_energy_fraction=projected,
            whole=whole,
            nested_assembly=nested,
            note="The annular new circuits omit the coarsest observer. All signed voltages use the same re-solve as their rates; no full time history is claimed.",
            provenance=pr,
        ),
        source=__file__,
    )

    if whole:
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 4), sharey=False, layout="constrained")
        for ax, (name, row), label in zip(
            axes,
            summary.items(),
            ("Original eight", "New eight · inside first band", "New eight · outside first band"),
            strict=True,
        ):
            for k, (marker, color) in enumerate(zip("os", ("#166b7e", "#984825"), strict=True)):
                y = [row[v][k] for v in ("initial_V", "annulus_V", "final_V")]
                ax.plot(y, color=color, marker=marker, label=f"Drive {k + 7}")
            maximum = [worst[name][-1, -1, 0], row["annulus_worst_V"], row["worst_final_V"]]
            ax.plot(maximum, color="#333333", ls="--", marker="^", label="Worst of 81 directions")
            ax.set_xticks([0, 1, 2], ["Base", "First band", "Whole cap"])
            ax.set_yscale("log")
            ax.set_title(label, fontsize=11)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", which="both", alpha=0.18)
        axes[0].set_ylabel("Faraday imbalance (V RMS, log scale)")
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle("Where the model allows FAC changes matters · 500 km held-out footprints")
        fig.savefig(output.with_suffix(".png"), dpi=150)
        plt.close(fig)
        return

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.6), layout="constrained")
    colors = ("#166b7e", "#984825")
    case = {(r["ring"], r["family"]): i for i, r in enumerate(rows)}
    stages = [case[(n, "pairs")] for n in (0, 4, 8, 16)] + [
        case[(16, f)] for f in ("transfers", "quadratic")
    ]
    x = np.arange(len(stages))
    ax = axes[0]
    for k, (color, marker) in enumerate(zip(colors, "os", strict=True)):
        y = rms(signed["benchmark"][-1, -1, stages])[:, k]
        ax.plot(x, y, marker=marker, color=color, label=f"Voltage seed {k + 7}")
    ax.set_xticks(x, ["Base", "4P", "8P", "16P", "16T", "16Q"])
    ax.set_ylabel("Faraday imbalance (V RMS)")
    ax.set_title("A   Original eight circuits", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    for k, name in enumerate(("benchmark", "inside", "outside")):
        ax.plot(
            x,
            worst[name][-1, -1, stages],
            marker=("o", "^", "s")[k],
            color=("#333333", "#226679", "#ac6827")[k],
            label=("Original", "New · inside", "New · outside")[k],
        )
    ax.set_xticks(x, ["Base", "4P", "8P", "16P", "16T", "16Q"])
    ax.set_ylabel("Worst Faraday imbalance (V RMS)")
    ax.set_title("B   All 81 driving directions", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[2]
    for k, (color, marker) in enumerate(zip(colors, "os", strict=True)):
        for idx, name in enumerate(("benchmark", "inside", "outside")):
            group_x = idx * 9 + np.arange(1, 9) + (k - 0.5) * 0.26
            ax.scatter(group_x, signed[name][-1, -1, -1, :, k], color=color, marker=marker, s=23)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks([4.5, 13.5, 22.5], ["Original", "New, inside", "New, outside"])
    ax.set_ylabel("Signed imbalance (V)")
    ax.set_title("C   Each of 24 finite circuits", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    for ax in axes[:2]:
        ax.set_ylim(bottom=0)
    fig.suptitle(
        "IGRF switch-on · held-out 500 km footprints | P: local pairs · T: add transfers · Q: add curvature"
    )
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--whole", action="store_true", help="Compare the nested cover over both caps.")
    compare(**vars(p.parse_args()))
