"""Compare three rotation drives on the same initial IGRF equilibrium.

The same-trajectory checks refer to the three actual evolutions.
The exact-normal substitution and the virtual upper-trace observation
instead refer to the common magnetic representation at the switch.
Report the latter as controls, never as improved trajectories.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays


def summarize(folder, output):
    """Bind each measurement to its own fields before plotting."""
    provenance = {}
    prefix = "periodic-FAC-m9-16-"

    def packet(stem, keys):
        return read_arrays(folder / (prefix + stem + "-20261119.npz"), provenance, keys=keys)

    def report(stem):
        f = folder / (prefix + stem + "-20261119.json")
        raw = f.read_bytes()
        provenance[str(f)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    corners = []
    for rule in ("k48-m48", "k64-m80"):
        terms = [f"order16_{a}_{key}" for a in "xyz" for key in ("electric", "magnetic")]
        s, m = packet("three-rotations-" + rule + "-fine", terms)
        _, fm = packet("three-rotations-exact-normal-" + rule, [])
        assert fm["trajectory_sha256"] == m["original_z_history"] and fm["axes"] == m["axes"]
        E, B = (
            np.stack([s[f"order16_{a}_{key}"] for a in "xyz"], axis=-1)
            for key in ("electric", "magnetic")
        )
        row = m["rows"][-1]
        np.testing.assert_allclose((E + B)[-2:, 2], row["remote_half_second_axes_mV"])
        cap = np.array([p[0] == "cap" for p in m["paths"][:12]])
        er, br, defect = (np.sqrt(np.mean(t[:12, 2][cap] ** 2, axis=0)) for t in (E, B, E + B))
        corners.append(
            dict(
                rule=rule,
                rotation_history=m["sha256"],
                parent_assembly=m["original_z_history"],
                geometry=m["geometry_sha256"],
                max_closed_order=[r["closed_order"] for r in m["rows"]],
                worst_orientation_switch_mV=[r["switch_worst_mV"][-2:] for r in m["rows"]],
                worst_orientation_half_second_mV=[
                    r["half_second_worst_mV"][-2:] for r in m["rows"]
                ],
                remote_half_second_electric_mV=E[-2:, 2].tolist(),
                remote_half_second_flux_rate_mV=B[-2:, 2].tolist(),
                remote_half_second_residual_mV=(E + B)[-2:, 2].tolist(),
                remote_switch_mV=row["remote_switch_axes_mV"],
                upper_connected_half_second_rms_mV=defect.tolist(),
                upper_connected_relative_to_two_term_mean=(2 * defect / (er + br)).tolist(),
                independent_half_second_time_error_mV=row["independent_time"][-1][
                    "max_abs_by_time_and_axis"
                ][1],
                exact_normal_switch_mV=fm["restored_remote_mV"],
            )
        )
    fine = corners[-1]
    regions = [packet("upper-regions-" + q, [])[1] for q in ("q4-v256", "q7-v416")]
    for r in regions:
        assert (
            r["trajectory_sha256"] == fine["parent_assembly"]
            and r["geometry_sha256"] == fine["geometry"]
        )
    energy = report("three-rotations-field-energy-k64-m80-fine")
    _, boundary = packet("three-rotations-boundary-current-k64-m80-fine", [])
    current = [
        packet("three-rotations-upper-ampere-" + q, [])[1] for q in ("q56-v224", "q96-v320")
    ]
    for r in [energy, boundary, *current]:
        assert (
            r["trajectory_sha256"] == fine["rotation_history"]
            and r["geometry_sha256"] == fine["geometry"]
        )
    physical = {}
    for a, b in zip(energy["cases"], boundary["rows"], strict=True):
        assert a["case"] == b["case"]
        physical[a["case"]] = dict(
            net_work_J=a["signed_net_outward_work_J"],
            energy_rules=[
                {k: m[k] for k in ("rule", "imbalance_J", "relative_interval_imbalance")}
                for m in a["field_measurements"]
            ],
            volume_current=b["volume"][-1]["all"],
            interface=b["interface"],
            patch_half_second_rms_nT_per_s={
                side: b["surface"][side]["induced_RMS_nT_per_s_then_nT"][1]
                for side in ("lower", "upper")
            },
        )
    summary = dict(
        scope=__doc__,
        axes=["x", "y", "z"],
        times_s=energy["times_s"],
        assemblies=corners,
        same_trajectory=physical,
        virtual_upper_test=dict(
            edges_degrees=regions[-1]["angle_edges_degrees"],
            fraction_of_test_work_norm=[r["fraction_power_by_strip"][-2:] for r in regions],
        ),
        independent_upper_FAC=[
            dict(
                rule=c["rule"],
                probe_degree=c["probe_degree"],
                native_load_relative=c["native_current_work_relative"],
                max_projected_current_error=np.max(
                    c["current_relative_by_field"], axis=1
                ).tolist(),
                remote_switch_CF_change_mV=c["remote_switch_change_mV"],
            )
            for c in current
        ],
        provenance=provenance,
        full_model_accepted=False,
    )
    with output.with_suffix(".json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.15), layout="constrained")
    a, b, c, d = axes.flat
    x = np.arange(3)
    electric = np.array(fine["remote_half_second_electric_mV"])[1] / 1000
    magnetic = np.array(fine["remote_half_second_flux_rate_mV"])[1] / 1000
    a.axhline(0, color="0.35", lw=0.8)
    a.bar(x - 0.15, electric, 0.28, label="Electric circulation", color="#28678e")
    a.bar(x + 0.15, magnetic, 0.28, label="Magnetic flux rate", color="#d48c39")
    a.plot(x, electric + magnetic, "kD", ms=5, label="Sum (target: zero)")
    a.set(
        xticks=x,
        xticklabels=list("xyz"),
        xlabel="Axis of rotation",
        ylabel="Signed step response (V)",
    )
    a.set_title("A   250 km ribbon at 0.5 s", loc="left")
    a.legend(frameon=False, fontsize=8, ncols=1)
    for width, color, idx in (("100 km", "#16697a", 0), ("250 km", "#963e58", 1)):
        for key, style, marker, time in (
            ("worst_orientation_switch_mV", "--", "s", "0+"),
            ("worst_orientation_half_second_mV", "-", "o", "0.5 s"),
        ):
            values = np.stack([np.array(r[key])[:, idx] for r in corners]) / 1000
            b.fill_between(
                fine["max_closed_order"], values.min(0), values.max(0), color=color, alpha=0.13
            )
            b.plot(
                fine["max_closed_order"],
                values[-1],
                style,
                marker=marker,
                color=color,
                label=f"{width}, {time}",
                ms=4,
            )
    b.set(
        xticks=[8, 12, 16],
        xlabel="Largest closed-current longitude order",
        ylabel="Worst rotation-axis imbalance (V)",
    )
    b.set_title("B   Refining closed currents", loc="left")
    b.legend(frameon=False, fontsize=8, ncols=2)
    for i, (label, color, marker) in enumerate(
        (("Coarser field integral", "#28678e", "o"), ("Finer field integral", "#d48c39", "D"))
    ):
        val = [physical[z]["energy_rules"][i]["relative_interval_imbalance"] for z in "xyz"]
        c.semilogy(x + (i - 0.5) * 0.065, val, marker, ls="none", color=color, label=label, ms=6)
    c.set(
        xticks=x,
        xticklabels=list("xyz"),
        xlim=(-0.45, 2.45),
        xlabel="Axis of rotation",
        ylabel="Net energy imbalance / work (norms)",
    )
    c.set_title("C   Same histories, independent energy", loc="left")
    c.legend(frameon=False, fontsize=8)
    fractions = np.asarray(regions[-1]["fraction_power_by_strip"][-2:]) * 100
    x = np.arange(4)
    for j, (name, color) in enumerate((("100 km", "#16697a"), ("250 km", "#963e58"))):
        d.bar(x + (j - 0.5) * 0.31, fractions[j], 0.30, label=name, color=color)
    d.set(
        xticks=x,
        xticklabels=["0–3.4", "3.4–13.2", "13.2–45", "45–90"],
        xlabel="Upper cap coordinate from grazing (degrees)",
        ylabel="Fraction of upper test norm (%)",
    )
    d.set_title("D   Where the closed-ribbon test reaches", loc="left")
    d.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
        ax.set_axisbelow(True)
    fig.savefig(output.with_suffix(".png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summarize(args.folder, args.output)
