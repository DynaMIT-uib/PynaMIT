"""Compare switch-on induction on the same physical IGRF circuits."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from extend_longitude_potentials import write_packet
from scripts.tools.observe_coupled_fields import read_arrays


def balanced_observations(folder, provenance):
    """Cross both field assemblies and both independent observers."""

    def packet(name, keys):
        return read_arrays(folder / (name + "-20261125.npz"), provenance, keys=keys)

    rules = ("coarse", "fine")
    observers = [
        packet(
            "open-cap-500km-flux-" + rule, ["flux", "endpoint_potential", "endpoint_separation_km"]
        )
        for rule in rules
    ]
    labels = ("p2m3", "p2m4", "p2m5", "p3m5")
    perimeters = np.empty((2, 2, 4, 2, 8, 2))
    direct = np.empty((2, 2, 8, 2))
    enclosed = np.empty((2, 4, 2))
    weak = np.empty((2, 4, 2))
    rows = []
    for i, rule in enumerate(rules):
        previous = None
        for j, label in enumerate(labels):
            a, m = packet(
                "common-field-switch-" + label + "-" + rule,
                [
                    "current_rate",
                    "selected_seed",
                    "mass",
                    "kept",
                    "arc_V",
                    "electric_plus_magnetic_V",
                    "electric_work",
                    "independent_magnetic_after",
                ],
            )
            c = a["selected_seed"]
            rate = a["current_rate"] @ c
            n = len(rate)
            at = np.array([p[0] == "cap" for p in m["paths"]] + [False] * len(m["bundles"]))
            native = a["electric_plus_magnetic_V"] @ c
            enclosed[i, j] = np.sqrt(np.mean(native[12:] ** 2, axis=0))
            E = a["electric_work"]
            M = a["independent_magnetic_after"]
            # The 46 fixed modes precede the two independent voltage
            # complements measured before constructing this trial.
            defects = np.linalg.norm(E + M, axis=1) / np.linalg.norm(E, axis=1)
            weak[i, j] = defects[46:48]
            history = []
            for k, (obs, om) in enumerate(observers):
                assert om["geometry_sha256"] == m["geometry_sha256"] and om["paths"] == [
                    p for p in m["paths"] if p[0] == "cap"
                ]
                u = om["units"]
                rs = u["reference_radius_m"]
                flux_unit = rs**2 * u["magnetic_scale_T"]
                electric = 0.15e-3 * rs * obs["endpoint_potential"] @ c
                np.testing.assert_allclose(electric[:8], a["arc_V"][at] @ c, atol=3e-7)
                F = np.column_stack((obs["flux"][:, :214], obs["flux"][:, 216 : 216 + n - 214]))
                obsV = electric + flux_unit * F @ rate
                perimeters[i, k, j] = obsV.reshape(2, 8, 2)
                direct[k] = electric.reshape(2, 8, 2)
                history.append(
                    dict(
                        observer=rules[k],
                        independent_500km_RMS_V=np.sqrt(np.mean(obsV[8:] ** 2, axis=0)).tolist(),
                        thin_vs_native_RMS_V=np.sqrt(
                            np.mean((obsV[:8] - native[at]) ** 2, axis=0)
                        ).tolist(),
                    )
                )
            identity = None
            if previous is not None:
                old = np.zeros_like(rate)
                old[: len(previous)] = previous
                delta = rate - old
                samples = np.stack((rate, old, delta))
                full, base, extra = np.einsum(
                    "rni,nm,rmi->ri", samples, a["mass"], samples, optimize=True
                )
                identity = (abs(full - base - extra) / full).tolist()
            previous = rate
            rows.append(
                dict(
                    rule=rule,
                    trial=label,
                    physical_current_count=len(a["kept"]),
                    source_replay_relative=m["result"].get(
                        "duplicate_source_replay_relative", 0.0
                    ),
                    zero_current_replay=m["result"].get("zero_current_replay"),
                    smooth_weak_defects=defects[46:].tolist(),
                    closed_finite_RMS_V=enclosed[i, j].tolist(),
                    native_thin_RMS_V=np.sqrt(np.mean(native[at] ** 2, axis=0)).tolist(),
                    nested_rate_energy_identity_relative=identity,
                    observations=history,
                )
            )
    return dict(
        open_ribbon_balance_V=perimeters,
        open_ribbon_electric_V=direct,
        balanced_closed_V=enclosed,
        balanced_weak_defect=weak,
        endpoint_separation_km=obs["endpoint_separation_km"],
    ), rows


def compare(folder, output):
    """Separate current-space changes from field-integration changes."""
    pr, details = {}, []
    rules = ("coarse", "fine")
    cap, finite = np.empty((2, 5, 2)), np.empty((2, 5, 2))
    weak = np.empty((2, 4))
    for i, (rule, tag) in enumerate(zip(rules, ("k48-m48", "k64-m80"), strict=True)):

        def packet(name, keys):
            return read_arrays(folder / (name + "-20261125.npz"), pr, keys=keys)

        parent, pm = packet(
            "regular-open-cap-common-switch-" + tag + "-" + rule,
            ["arc_V", "selected_seed", "p2m3_current_rate"],
        )
        ref, rm = packet(
            "regular-open-cap-independent-work-" + rule,
            ["electric", "poloidal_by_degree", "toroidal_by_degree"],
        )
        assert pm["geometry_sha256"] == rm["geometry_sha256"]
        if rule == "fine":
            assert rm["switch_sha256"] == pm["sha256"]
        E = ref["electric"]
        weak[i] = np.linalg.norm(
            E + (ref["poloidal_by_degree"] + ref["toroidal_by_degree"]).sum(0), axis=1
        ) / np.linalg.norm(E, axis=1)
        for j, k in enumerate((0, -1)):
            cap[i, j] = pm["rows"][k]["cap_manufactured_RMS_V"]
            finite[i, j] = pm["rows"][k]["finite_manufactured_RMS_V"]
        for j, name in enumerate(("enriched", "m4", "m5"), start=2):
            a, m = packet(
                "regular-open-cap-" + name + "-switch-" + rule,
                [
                    "mass",
                    "current_rate",
                    "arc_V",
                    "electric_plus_magnetic_V",
                    "source_work",
                    "electric_work",
                    "independent_magnetic_after",
                    "kept",
                ],
            )
            assert (
                m["parent_sha256"] == pm["sha256"]
                and m["paths"] == pm["paths"]
                and m["bundles"] == pm["bundles"]
            )
            np.testing.assert_array_equal(a["arc_V"], parent["arc_V"])
            c = parent["selected_seed"]
            at = np.array([p[0] == "cap" for p in m["paths"]] + [False] * len(m["bundles"]))
            balance = a["electric_plus_magnetic_V"] @ c
            cap[i, j] = np.sqrt(np.mean(balance[at] ** 2, axis=0))
            finite[i, j] = np.sqrt(np.mean(balance[12:] ** 2, axis=0))
            old = np.zeros((len(a["mass"]), 2))
            old[: len(parent["p2m3_current_rate"])] = parent["p2m3_current_rate"] @ c
            rate = a["current_rate"] @ c
            delta = rate - old
            H = a["mass"]
            full = np.sum(rate * (H @ rate), axis=0)
            correction = np.sum(delta * (H @ delta), axis=0)
            previous = np.sum(old * (H @ old), axis=0)
            details.append(
                dict(
                    rule=rule,
                    trial=name,
                    added=m["added"]
                    if "added" in m
                    else len(H) - len(parent["p2m3_current_rate"]),
                    correction_fraction_of_rate_norm=np.sqrt(correction / full).tolist(),
                    nested_rate_norm_identity_relative=(
                        abs(full - previous - correction) / full
                    ).tolist(),
                    signed_cap_V=balance[at].tolist(),
                    result=m["result"],
                )
            )
    data = dict(cap_ribbon_RMS_V=cap, closed_finite_RMS_V=finite, independent_work_relative=weak)
    balanced, convergence = balanced_observations(folder, pr)
    data.update(balanced)
    crossed = {}
    for rule in ("Pcoarse-Tfine", "Pfine-Tcoarse"):
        _, m = packet("common-field-switch-p3m5-" + rule, [])
        assert m["geometry_sha256"] == pm["geometry_sha256"]
        crossed[rule] = {
            k: m["result"][k]
            for k in ("cap_ribbon_RMS_V", "closed_finite_RMS_V", "minimum_scaled_energy")
        }
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            rules=rules,
            geometry_sha256=pm["geometry_sha256"],
            trial_names=[
                "original",
                "regular m<=3",
                "regular plus two selected",
                "regular m<=4",
                "regular m<=5",
            ],
            details=details,
            balanced_trials=convergence,
            crossed_field_rules_on_p3m5=crossed,
            full_model_accepted=False,
            open_ribbon_axes="solve rule, observer rule, trial (p2m3,p2m4,p2m5,p3m5), sharp/500km, circuit, drive",
            provenance=pr,
        ),
        source=__file__,
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.8, 4.65),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.45, 1.45]},
    )
    colors = ["#186b84", "#ab4c23"]
    ax = axes[0]
    y = np.arange(4)
    for k in range(4):
        ax.plot(100 * weak[:, k], [k, k], color="0.65")
        ax.scatter(100 * weak[0, k], k, facecolors="white", edgecolors="0.4", zorder=3)
        ax.scatter(100 * weak[1, k], k, color=colors[k // 2], zorder=4)
    ax.set_yticks(y, ["Retained · 7", "Retained · 8", "Withheld · 7", "Withheld · 8"])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.02, 160)
    ax.set_xlabel("Work imbalance (%)")
    ax.set_title("A   Smooth current tests", loc="left")
    labels = ["p2, m3", "p2, m4", "p2, m5", "p3, m5"]
    open_rms = np.sqrt(np.mean(balanced["open_ribbon_balance_V"][:, :, :, 1] ** 2, axis=-2))
    common_open = np.stack((open_rms[0, 0], open_rms[1, 1]))
    for ax, values, title in zip(
        axes[1:],
        (common_open, balanced["balanced_closed_V"]),
        ("B   Upper ribbons · 500 km footprints", "C   Five finite closed ribbons"),
        strict=True,
    ):
        for k, (marker, c) in enumerate(zip(("o", "s"), colors, strict=True)):
            x = np.arange(len(labels)) + (k - 0.5) * 0.23
            ax.vlines(x, values[0, :, k], values[1, :, k], color=c, lw=2)
            ax.scatter(
                x, values[0, :, k], facecolors="none", edgecolors=c, marker=marker, s=66, zorder=2
            )
            ax.scatter(
                x,
                values[1, :, k],
                color=c,
                marker=marker,
                s=23,
                label=f"Seed degree {k + 7}",
                zorder=3,
            )
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.set_xlim(-0.45, len(labels) - 0.55)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Electric + magnetic imbalance (V RMS)")
        ax.set_title(title, loc="left")
    axes[1].legend(loc="best", frameon=False, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is axes[0] else "y", alpha=0.18)
        ax.tick_params(labelsize=9)
    fig.suptitle(
        "IGRF switch-on  |  filled: finer integration   ·   open: coarser integration", fontsize=14
    )
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    compare(**vars(p.parse_args()))
