"""Summarize IGRF current and boundary-potential controls."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def scorecard(folder, destination):
    """Verify each history before comparing the physical tests."""
    hashes = {}

    def read(stem):
        path = folder / (stem + "-20261119.json")
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    variants = [
        (
            "P128",
            "equilibrated-longitude-current-step",
            "longitude-step-resolved-boundary-fields-and-currents",
            "longitude-step-independent-fifteen-physical-ribbons",
            "longitude-step-total-and-induced-energy",
        )
    ]
    variants.extend(
        (
            f"P{p}",
            f"equilibrated-longitude-current-step-P{p}",
            f"P{p}-same-history-boundaries",
            f"P{p}-same-history-ribbons",
            f"P{p}-same-history-energy",
        )
        for p in (176, 192)
    )
    variants.extend(
        (
            f"P192+{n}",
            f"P192-evolving-surface-response-{n}",
            f"P192-response-{n}-boundaries",
            f"P192-response-{n}-ribbons",
            f"P192-response-{n}-energy",
        )
        for n in (4, 7)
    )
    rows = []
    for label, history, b, r, e in variants:
        for tag in ("k48-m48", "k64-m80"):
            hist = read(history + "-" + tag)
            boundary = (
                "longitude-step-independent-boundaries-currents-interfaces"
                if label == "P128" and tag == "k48-m48"
                else b
            )
            bd = read(boundary + "-" + tag)
            ribbon = read(r + "-" + tag)
            energy = read(e + "-" + tag)
            for rec in (bd, ribbon, energy):
                assert (
                    rec["trajectory_sha256"] == hist["sha256"]
                    and rec["geometry_sha256"] == hist["geometry_sha256"]
                )
            native = next(x for x in hist["rows"] if x["case"] == "both")
            patch = next(x for x in bd["rows"] if x["case"] == "both")
            rr = next(x for x in ribbon["rows"] if x["case"] == "both" and x["rule"] == 64)
            er = next(x for x in energy["cases"] if x["case"] == "both")
            g = next(x for x in er["field_measurements"] if x["rule"] == hist["rule"])
            rows.append(
                dict(
                    label=label,
                    field_rule=tag,
                    history_sha256=hist["sha256"],
                    times_s=hist["times_s"],
                    solved_wide=native["withheld_rms_mV_then_mWb"],
                    included=native["retained_rms_mV_then_mWb"],
                    independent_wide=rr["induced_RMS_mV_then_mWb"]["wide"],
                    thin=rr["induced_RMS_mV_then_mWb"]["twelve"],
                    volume=patch["volume"][-1]["all"],
                    lower_current_error_A=patch["surface"]["lower"]["max_current_error_A"],
                    interface=patch["interface"],
                    lower_boundary_faraday=patch["surface"]["lower"]["total_RMS_nT_per_s_then_nT"],
                    upper_boundary_faraday=patch["surface"]["upper"]["total_RMS_nT_per_s_then_nT"],
                    total_imbalance_J=g["imbalance_J"],
                    induced_imbalance_J=g["induced_imbalance_J"],
                    outward_work_J=er["signed_net_outward_work_J"],
                )
            )
    loo = {}
    rate = {}
    for tag in ("k48-m48", "k64-m80"):
        rec = read("real-P192-withheld-current-resolves-" + tag)
        val = read("P192-unrestricted-rate-at-fixed-states-" + tag)
        h = next(z for z in rows if z["label"] == "P192" and z["field_rule"] == tag)[
            "history_sha256"
        ]
        assert rec["trajectory_sha256"] == val["trajectory_sha256"] == h
        loo[tag] = rec["rows"]
        rate[tag] = val["rows"][-1]["wide_withheld_RMS_mV_then_mWb"]
    geo = read("closed-FAC-representation-independent-of-loop-voltage")
    assert (
        geo["trajectory_sha256"]
        == next(z for z in rows if z["label"] == "P192" and z["field_rule"] == "k64-m80")[
            "history_sha256"
        ]
    )
    equiv = read("four-unmixed-physical-potential-coordinates-on-P176-and-P192")
    tests = read("independent-surface-response-from-coarse-P192")
    return dict(
        scope=__doc__,
        cases=rows,
        unrestricted_rates=rate,
        leave_one_out=loo,
        source_coverage=geo["rows"],
        closed_circuit_ids=geo["columns"],
        geometry_sha256=geo["geometry_sha256"],
        physical_potential_equivalence=equiv["rows"],
        response_training_columns=tests["training_columns"],
        sources=hashes,
        limits="Currents use the transported density per du dv, not the energy norm. Trajectories with extra boundary fields are independent re-solves, not instantaneous surface lifts. No full Faraday or MAGE acceptance.",
        output=str(destination),
        full_model_accepted=False,
    )


def figure(data, path):
    """Compare physical loop voltages and current-space coverage."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), constrained_layout=True)
    ax, bx, cx = axes
    colors = ["#007166", "#b24c18", "#3e64a3", "#79568c"]
    labels = ["P128", "P176", "P192", "P192+7"]

    def run(label, tag):
        return np.array(
            next(
                x["solved_wide"]
                for x in data["cases"]
                if x["label"] == label and x["field_rule"] == tag
            )
        )

    x = np.arange(len(labels))
    for k, time in enumerate(("0+", "0.5", "5", "20")):
        fine = [run(label, "k64-m80")[k] for label in labels]
        coarse = [run(label, "k48-m48")[k] for label in labels]
        ax.plot(x, fine, marker=("o", "s", "^", "D")[k], color=colors[k], label=time + " s")
        ax.scatter(x, coarse, marker="_", s=90, color=colors[k], zorder=3)
    ax.set_xticks(x, ["128", "176", "192", "192 + 7\nfields"])
    ax.set_yscale("log")
    ax.set_ylabel("Faraday imbalance, RMS (mV)")
    ax.set_xlabel("Free potential degree / enrichment")
    ax.set_title("A   Three withheld 250 km circuits", loc="left", fontsize=11)
    ax.legend(ncol=2, fontsize=9, frameon=False)
    names = ["centre", "lower apex", "higher apex", "earlier longitude", "later longitude"]
    loo = data["leave_one_out"]["k64-m80"]
    original = np.abs(np.array(loo[0]["eight_sum_mV_then_mWb"])[:5, 1])
    withheld = [
        abs(next(z for z in loo if z["case"] == f"omit_{i}")["eight_sum_mV_then_mWb"][i][1])
        for i in range(5)
    ]
    y = np.arange(5)
    bx.hlines(y, original, withheld, color="#bac3c6", lw=1.3)
    bx.plot(original, y, "o", color=colors[0], label="included")
    bx.plot(withheld, y, "s", color=colors[1], label="left out")
    bx.set_yticks(y, names)
    bx.invert_yaxis()
    bx.set_xscale("log")
    bx.set_xlim(8e-6, 29)
    bx.set_xlabel("Absolute imbalance at 0.5 s (mV)")
    bx.set_title("B   Same circuit, new solve", loc="left", fontsize=11)
    bx.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=9)
    source = data["source_coverage"][-1]
    values = 100 * np.array(source["physical_current_basis"][0]["relative_unrepresented_L2"][-3:])
    cx.bar(np.arange(3), values, width=0.55, color="#426b86")
    for i, v in enumerate(values):
        cx.text(i, v - 5, f"{v:.1f}%", ha="center", va="top", color="white", fontweight="bold")
    cx.set(
        ylim=(0, 103),
        xticks=range(3),
        xticklabels=["5", "6", "9"],
        xlabel="Withheld circuit ID",
        ylabel="Unrepresented FAC norm (%)",
    )
    cx.set_title("C   Independent source test", loc="left", fontsize=11)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    bx.grid(axis="x", alpha=0.2)
    cx.grid(axis="y", alpha=0.2)
    fig.suptitle("Which spatial degrees of freedom control the local Faraday test?", fontsize=15)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    report = scorecard(a.folder, a.destination)
    figure(report, a.destination.with_suffix(".png"))
    report["executed_source"] = Path(__file__).read_text()
    with a.destination.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
