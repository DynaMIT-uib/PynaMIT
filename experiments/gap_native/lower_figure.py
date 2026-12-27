"""Replot the lower plasma experiment from its saved results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-lower-inertia-2026-12-27"
INK = "#162943"
TEAL = "#007367"
RUST = "#B54719"
BLUE = "#2861A0"


def figure():
    """Plot pulses, regional mass controls and modal convergence."""
    pulse = np.genfromtxt(ROOT / "pulse-fine.csv", delimiter=",", names=True)
    fine = json.loads((ROOT / "pulse-fine.json").read_text())
    cases = json.loads((ROOT / "wind-fine.json").read_text())["dong"]["periods"]
    comparison = json.loads((ROOT / "comparison.json").read_text())
    with plt.rc_context(
        {
            "font.size": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.edgecolor": "#9BA9BC",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
        fig.subplots_adjust(
            left=0.086, right=0.97, bottom=0.121, top=0.846, wspace=0.36, hspace=0.51
        )
        fig.text(0.035, 0.944, "Plasma inertia below the exchange sphere", size=19, weight="bold")
        fig.text(
            0.035,
            0.904,
            "IGRF 2020   /   Prescribed wind   /   Frozen lower density from TIE-GCM   /   Physical light speed",
            color="#485872",
            size=11,
        )
        for ax in axes.flat:
            ax.grid(axis="y", color="#E0E8F0", lw=0.8)
            ax.set_axisbelow(True)
        a, b, c, d = axes.flat
        a.set_title("Heat from a 60 s wind pulse", loc="left")
        for key, color, label in (
            ("full", TEAL, "Full mass"),
            ("omit", RUST, "Omit below 1.5 $R_E$"),
        ):
            a.plot(
                pulse["time_s"],
                pulse[key + "_MW"],
                color=color,
                lw=2.5,
                label=f"{label}   {fine[key]['energy_GJ']:.2f} GJ",
            )
        a.set(
            xlim=(0, 180.5),
            ylim=(0, 800),
            xticks=np.arange(0, 181, 30),
            xlabel="Time (s)",
            ylabel="Joule power (MW)",
        )
        a.legend(loc="upper right", fontsize=9, handlelength=1.6)
        b.set_title("Omitting one region at a time", loc="left")
        names = ["inside", "crossing", "open", "omit"]
        labels = ["Inner loops", "Crossing loops", "Open legs", "All legs"]
        delta = [fine[k]["energy_GJ"] - fine["full"]["energy_GJ"] for k in names]
        b.grid(False)
        b.axvline(0, color=INK, lw=0.9)
        b.barh(range(4), delta, height=0.53, color=[BLUE, BLUE, BLUE, RUST])
        for i, x in enumerate(delta):
            b.text(
                x - 0.06 if x < 0 else x + 0.06,
                i,
                f"{x:+.2f}",
                va="center",
                ha="right" if x < 0 else "left",
            )
        b.set(
            yticks=range(4),
            yticklabels=labels,
            ylim=(3.6, -0.6),
            xlim=(min(delta) - 0.8, max(0, max(delta)) + 0.72),
            xlabel="Change in heat over 180.5 s (GJ)",
        )
        b.tick_params(axis="y", length=0, pad=6)
        b.spines["left"].set_visible(False)
        c.set_title("Error from omitting mass below the cut", loc="left")
        for T, color in (("10", RUST), ("60", BLUE), ("120", "#806099"), ("600", "#566676")):
            cuts = cases[T]["cuts"]
            r = np.array(list(cuts), float)
            c.plot(
                r,
                [100 * x["vacuum"]["sheet"] for x in cuts.values()],
                ".-",
                lw=2,
                ms=8,
                color=color,
            )
            c.text(
                3.04,
                100 * cuts["2.98"]["vacuum"]["sheet"],
                T + " s",
                va="center",
                fontsize=9,
                color=color,
            )
        c.axhline(0, lw=2, color=TEAL)
        c.text(1.62, 11, "Full mass at every cut", color=TEAL, fontsize=9)
        c.set(
            xlim=(1, 3.37),
            ylim=(-3, 104),
            xticks=[1.05, 1.5, 2, 2.5, 2.98],
            xlabel="Exchange radius ($R_E$)",
            ylabel="Sheet current error (%)",
        )
        d.set_title("Reducing the distributed line model", loc="left")
        order = np.arange(1, 6)
        sheet = [100 * max(x[str(k)]["sheet"] for x in comparison.values()) for k in order]
        d.semilogy(4 * order, sheet, "o-", lw=2.4, color=TEAL)
        d.set(
            xticks=4 * order,
            xlabel="Internal modes per leg",
            ylabel="Worst sheet current error (%)",
            ylim=(3e-7, 40),
        )
        d.annotate(
            f"{sheet[2]:.3f}% at 12 modes",
            xy=(12, sheet[2]),
            xytext=(12.9, 0.23),
            color=TEAL,
            fontsize=10,
        )
        fig.text(
            0.035,
            0.025,
            "Regional tests remove mass below 1.5 $R_E$ in one group at a time. The reduction test uses the base mesh. Other panels use the fine mesh.",
            fontsize=9,
            color="#485872",
        )
        fig.savefig(ROOT / "Lower.png", dpi=190)
        plt.close(fig)


if __name__ == "__main__":
    figure()
