"""Plot the four IGRF re-solves, their physical loops and energy."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(data):
    """Separate the initial spatial error from the energy check."""
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.9), layout="constrained")
    ax, bx, cx, dx = axs.ravel()
    runs = data["corners"]
    names = ["48 / 48", "64 / 80"]
    values = np.array([r["induced_withheld_mV_then_mWb"][0] for r in runs]).reshape(2, 2)
    for row, style in enumerate(("o-", "s--")):
        ax.plot([0, 1], values[row], style, label=names[row])
        for i, v in enumerate(values[row]):
            ax.annotate(
                f"{v:.2f}",
                (i, v),
                xytext=(0, 8 if row else -15),
                textcoords="offset points",
                ha="center",
            )
    ax.set(
        title="A  ·  Switch-on, three withheld circuits",
        xticks=[0, 1],
        xticklabels=["80 / 6", "112 / 8"],
        xlabel="Radial rule: global / minimum per panel",
        ylabel="Faraday RMS (mV)",
        ylim=(0.85, 1.75),
        xlim=(-0.18, 1.18),
    )
    ax.legend(
        title="Meridional intervals / Fourier order",
        frameon=False,
        fontsize=8,
        title_fontsize=8,
        loc="center right",
    )
    b = data["refinement_work"]["angle"]
    x = np.arange(3)
    w = 0.34
    for offset, key, label in [
        (-w / 2, "resolved_response_change_mV", "Changed magnetic response"),
        (w / 2, "fixed_history_flux_change_mV", "Changed flux measurement"),
    ]:
        bx.bar(x + offset, np.array(b[key])[5:], w, label=label)
    bx.axhline(0, lw=0.8, color="#545b61")
    bx.set(
        title="B  ·  Why angular refinement changes a loop",
        xticks=x,
        xticklabels=["Inner–east", "Outer–west", "Distant"],
        ylabel="Signed switch-on change (mV)",
        ylim=(-0.13, 0.53),
    )
    bx.legend(frameon=False, fontsize=8, loc="upper right")
    t = np.array(data["times_s"])
    for r, label, style in [(runs[-1], "3 withheld", "s-"), (runs[-1], "5 retained", "o--")]:
        key = (
            "induced_withheld_mV_then_mWb"
            if label.startswith("3")
            else "induced_retained_mV_then_mWb"
        )
        cx.plot(t, np.array(r[key])[:4], style, label=label)
    cx.set(
        title="C  ·  Jointly refined trajectory",
        xlabel="Time after step (s)",
        ylabel="Faraday RMS (mV)",
        yscale="log",
        xticks=[0, 5, 10, 15, 20],
    )
    cx.legend(frameon=False, fontsize=8)
    r = runs[-1]
    supplied = -np.array(r["outward_work_J"]) / 1e6
    defect = np.array(r["net_energy_defect_J"])
    x = np.arange(3)
    bars = dx.bar(x, defect, color="#45847c")
    dx.bar_label(bars, labels=[f"{val:.2f} J" for val in defect], padding=3, fontsize=9)
    dx.set(
        title="D  ·  Global magnetic energy balance",
        xticks=x,
        xticklabels=[
            f"{interval} s\n{p:.1f} MJ in"
            for interval, p in zip(("0–0.5", "0.5–5", "5–20"), supplied, strict=True)
        ],
        ylabel="Field energy change − net input (J)",
        ylim=(0, 2.12),
    )
    for ax in axs.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".9", zorder=0)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Upper-boundary step in IGRF: local Faraday and global energy are different tests"
    )
    return fig


if __name__ == "__main__":
    folder = Path(__file__).parent
    data = json.loads(
        (folder / "joint-four-trajectory-physical-validation-20261119.json").read_text()
    )
    fig = plot(data)
    with (folder / "joint-four-trajectory-physical-validation-20261119.png").open("xb") as f:
        fig.savefig(f, dpi=150, format="png")
