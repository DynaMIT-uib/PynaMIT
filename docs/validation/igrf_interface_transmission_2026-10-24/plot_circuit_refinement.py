"""Plot IGRF switch-on comparisons from the saved scorecard."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(score):
    """Compare field and current spaces on fixed physical circuits."""
    bands = [128, 160, 192]
    primary = {
        row["evolution_field_degree"]: row
        for row in score["rows"]
        if row["potential_degree"] == 24 and row["extra_currents"] == 0
    }
    resolved = [
        row
        for row in score["rows"]
        if row["potential_degree"] == 24 and row["evolution_field_degree"] == 192
    ]
    image = np.array(
        [primary[b]["native_sheet_sharp_switch_rms_mV_by_observer_128_160_192"] for b in bands]
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.3, 3.4), layout="constrained")
    fig.suptitle("Faraday imbalance immediately after the upper-boundary step", fontsize=13)

    left.imshow(image, cmap="Blues", vmin=0, vmax=10)
    left.set(
        xticks=range(3),
        xticklabels=bands,
        yticks=range(3),
        yticklabels=bands,
        xlabel="Degree used to measure flux",
        ylabel="Degree used in evolution",
        title="12 sharp circuits · RMS (mV)",
    )
    for (i, j), value in np.ndenumerate(image):
        left.text(j, i, f"{value:.2f}", ha="center", va="center", color="white")
    left.tick_params(length=0)

    positions = np.arange(len(score["width_labels"]))
    right.axvline(0, color="0.43", linewidth=0.9)
    by_count = {r["extra_currents"]: np.array(r["wide_switch_signed_mV"]) for r in resolved}
    right.hlines(positions, by_count[0], by_count[15], colors="0.74", linewidth=1.2)
    for n, symbol, color in [(0, "o", "#28678b"), (15, "D", "#aa4e20")]:
        right.scatter(
            by_count[n],
            positions,
            c=color,
            marker=symbol,
            s=43,
            label=f"{n} extra patterns",
            zorder=3,
        )
    labels = [
        v.removesuffix(" held out").replace("distant longitude", "Far longitude").capitalize()
        for v in score["width_labels"]
    ]
    right.set(
        yticks=positions,
        yticklabels=labels,
        ylim=(2.6, -0.55),
        xlim=(-6, 5),
        xlabel="Signed flux-rate imbalance (mV)",
        title="3 held-out circuits · 250 km FWHM",
    )
    right.legend(
        loc="lower right", frameon=False, fontsize=8, ncol=2, handletextpad=0.25, columnspacing=0.8
    )
    right.spines[["top", "right", "left"]].set_visible(False)
    right.tick_params(axis="y", length=0)
    for axis in (left, right):
        axis.title.set_fontsize(10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as output:
        plot_comparison(json.loads(args.scorecard.read_text())).savefig(
            output, format="png", dpi=180
        )
