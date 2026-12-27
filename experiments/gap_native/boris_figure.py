"""Plot independent force, resonance and coupled wind diagnostics."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2] / "output/gap-boris-igrf-2026-12-26"
INK = "#142b43"
BLUE = "#02796f"
RUST = "#bc5029"
GRID = "#d9e0e5"


def main():
    """Render the comparison from saved summaries, without MAGE."""
    forces = json.loads((ROOT / "budget-forces.json").read_text())
    modes = json.loads((ROOT / "resonance.json").read_text())
    t, physical, limited, _, power, boris_power = np.loadtxt(
        ROOT / "pulse-higher.csv", delimiter=",", skiprows=1, unpack=True
    )
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": GRID,
            "axes.titlepad": 12,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    ):
        fig, axs = plt.subplots(2, 2, figsize=(11.7, 7.4))
        fig.subplots_adjust(
            left=0.085, right=0.97, top=0.84, bottom=0.106, hspace=0.63, wspace=0.25
        )
        fig.text(
            0.042,
            0.943,
            "How the numerical speed limit changes the current",
            weight="bold",
            fontsize=18,
        )
        fig.text(
            0.042,
            0.899,
            "The archive measures forces at fixed motion. The IGRF experiment lets the ionosphere respond to the return.",
            fontsize=11,
        )
        for ax in axs.ravel():
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=0.7)
            ax.tick_params(length=0, pad=6)
        a, b, d, e = axs.ravel()
        a.set_title("A   Boris projection in the MAGE archive", loc="left")
        j = np.arange(3)
        f = [forces[f"points{k}"] for k in (3, 5, 7)]
        for offset, series, label, color in [
            (-0.17, [v["10s"]["boris"] for v in f], "10 s increments", RUST),
            (0.17, [v["spectra"]["60"]["boris"] for v in f], "60–120 s periods", INK),
        ]:
            bars = a.bar(j + offset, series, 0.31, label=label, color=color)
            a.bar_label(bars, labels=[f"{100 * v:.1f}%" for v in series], padding=3, fontsize=9)
        a.set_xticks(j, ["3-point", "5-point", "7-point"])
        a.set_xlabel("Stencil for the velocity derivative")
        a.set_ylim(0, 0.77)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.legend(loc="upper center", ncols=2, fontsize=9)
        b.set_title("B   Field-line resonances at three L shells", loc="left")
        for offset, key, color, label in [
            (-0.11, "physical", BLUE, "Physical c"),
            (0.11, "limited", RUST, "1,000 km/s"),
        ]:
            x = np.array([v["rc1.5_cells192"][key]["igrf_min_med_max"] for v in modes.values()]).T
            b.errorbar(
                j + offset,
                x[1],
                yerr=[x[1] - x[0], x[2] - x[1]],
                fmt="o",
                color=color,
                capsize=4,
                lw=2,
                label=label,
            )
        b.scatter(
            j,
            [v["observed_mHz"] for v in modes.values()],
            color=INK,
            marker="D",
            s=35,
            label="PLASMON",
        )
        b.set_ylabel("Frequency (mHz)")
        b.set_ylim(0, 38)
        b.set_xticks(j, list(modes))
        b.set_xlabel("L     •     Bars span 48 IGRF longitudes")
        b.legend(loc="upper center", ncols=3, fontsize=9, handlelength=1)
        d.set_title("C   Current on the returning tubes", loc="left")
        e.set_title("D   Total ionospheric Joule power", loc="left")
        for ax, x, y, unit in [
            (d, physical / 1000, limited / 1000, "Current norm (10³ √W)"),
            (e, power, boris_power, "Power (MW)"),
        ]:
            ax.axvspan(0, 60, color="#e8eef2")
            ax.plot(t, x, color=BLUE, lw=2.3, label="Physical c")
            ax.plot(t, y, color=RUST, ls="--", lw=1.8, label="1,000 km/s")
            ax.set_xlim(0, 240)
            ax.set_xticks(np.arange(0, 241, 60))
            ax.set_ylim(bottom=0)
            ax.set_ylabel(unit)
            ax.set_xlabel("Time from wind onset (s)")
            ax.legend(loc="upper right", fontsize=9)
        fig.text(
            0.042,
            0.022,
            "C–D   The shaded interval marks the imposed wind. Both calculations use the same light-ion profile and 0.5 nPa pressure.",
            fontsize=9.5,
        )
        fig.savefig(ROOT / "Boris.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
