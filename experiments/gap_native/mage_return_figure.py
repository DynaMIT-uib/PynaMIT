"""Summarize the transit, forecast and coupled wind-pulse checks."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.gap_native.mage_return_study import ROOT

BLUE = "#194D77"
TEAL = "#007F73"
ORANGE = "#BB541B"
GRAY = "#667783"
INK = "#172F43"


def main():
    """Draw a figure using only the saved numerical results."""
    curves = json.loads((ROOT / "response.json").read_text())
    observed = json.loads((ROOT / "observed.json").read_text())
    pulse = json.loads((ROOT / "pulse.json").read_text())
    with np.load(ROOT / "pulse.npz") as f:
        time = f["time_s"]
        power = {k: f["power_W_1458_" + k] / 1e6 for k in ("fine", "32", "delay", "escape")}
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#B4C1C7",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.1))
    fig.subplots_adjust(left=0.085, right=0.975, bottom=0.10, top=0.855, wspace=0.255, hspace=0.49)
    fig.text(0.043, 0.944, "How much of the return can a shear wave explain?", size=19, weight=700)
    fig.text(
        0.043,
        0.904,
        "24 October 2011     /     Dong MAGE archive     /     A and B use run data. "
        "C and D test a controlled gap calculation.",
        size=11,
        color=GRAY,
    )
    for ax in axes.flat:
        ax.grid(axis="y", color="#DFE6E9", lw=0.75)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    ax.set_title("A    The speed limit changes travel times")
    ax.axvspan(2.5, 17.5, color="#EDF0F2")
    for key, label, color in (
        ("dong_boris", "MAGE speed limit", BLUE),
        ("dong_physical", "Physical c, same density", ORANGE),
    ):
        values = np.array(curves[key]["slices"]["1099"])
        ax.plot(values[:, 0], values[:, 2], ".-", lw=2, label=label, color=color)
    ax.set(xlim=(2.5, 70), yscale="log", xlabel="North latitude at 1.5 $R_E$  (°)")
    ax.set_ylabel("Median one-way transit  (s)")
    ax.legend(loc="upper left")
    ax.text(10, 0.48, "Forced\ncell", color=GRAY, ha="center", size=9)
    ax = axes[0, 1]
    ax.set_title("B    Forecast skill depends on where we sample")
    groups = [("0", "3-6"), ("2", "3-6"), ("7", "3-6"), ("7", "3-4")]
    ticks = np.arange(len(groups))
    ax.axhline(1, color=INK, lw=1, ls="--")
    ax.text(3.42, 1.006, "Persistence", ha="right", size=9)
    for pos, color, key, label, marker in (
        (-0.17, TEAL, "past_32", "32 sections", "o"),
        (0, ORANGE, "pure_delay", "Pure delay", "D"),
        (0.17, GRAY, "same_end_32", "Same end", "^"),
    ):
        score = [observed[g]["bands"][b]["held_out"][key]["relative"] for g, b in groups]
        ax.plot(ticks + pos, score, marker, color=color, ms=7, label=label)
    ax.set_xticks(ticks, ["1.58\n3–6", "1.91\n3–6", "2.86\n3–6", "2.86\n3–4"])
    ax.set(xlim=(-0.45, 3.48), ylim=(0.872, 1.087), ylabel="Error relative to persistence")
    ax.set_xlabel("Probe radius ($R_E$) and dipole L range")
    ax.legend(loc="upper left", ncols=3, handletextpad=0.2, columnspacing=1.2)
    ax = axes[1, 0]
    ax.set_title("C    Joule heating after a 60 s wind pulse")
    ax.axvspan(0, 60, color="#EDF0F2")
    ax.plot(time, power["fine"], color=BLUE, lw=2.6, label="256 sections")
    ax.plot(time[::8], power["32"][::8], "o", color=TEAL, ms=4, mfc="white", label="32 sections")
    ax.plot(time, power["delay"], color=ORANGE, ls="--", label="Pure delay")
    ax.plot(time, power["escape"], color=GRAY, ls=":", lw=2.2, label="Escape")
    ax.set(xlim=(0, 240), ylim=(0, 270), xlabel="Time  (s)", ylabel="Joule power  (MW)")
    ax.legend(loc="upper right")
    ax = axes[1, 1]
    ax.set_title("D    Current errors across three frozen snapshots")
    keys = ("32", "16", "8", "delay", "escape")
    ticks = np.arange(len(keys))
    for step, offset, color, marker in zip(
        pulse, [-0.1, 0, 0.1], [TEAL, BLUE, ORANGE], "os^", strict=True
    ):
        values = [100 * pulse[step][m]["rel_current"] for m in keys]
        ax.plot(ticks + offset, values, marker, ms=6, color=color, label="Step " + step)
    ax.set_xticks(ticks, ["32", "16", "8", "Pure delay", "Escape"])
    ax.set(yscale="log", ylim=(0.01, 210), xlim=(-0.4, 4.44))
    ax.set_ylabel("Band current error vs 256 sections  (%)")
    ax.set_xlabel("Sections per path or boundary condition")
    ax.legend(loc="upper left")
    fig.savefig(ROOT / "Return.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
