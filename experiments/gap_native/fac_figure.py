"""Plot the signed FAC and its sensitivity to resolution."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2] / "output/gap-fac-2026-12-27"
INK, TEAL, RED = "#152f47", "#017969", "#aa4825"
CMAP = LinearSegmentedColormap.from_list(
    "outward", ["#20395e", "#2777a9", "#96c3da", "#f9f9f7", "#f6bea1", "#cc5538", "#812842"]
)


def figure():
    """Use a common color scale and area measure for both solutions."""
    reference = dict(np.load(ROOT / "pulse-large.npz"))
    small = dict(np.load(ROOT / "pulse-compact-fast.npz"))
    time = reference["time"]
    lat = reference["latitude"]
    lon = reference["longitude"]
    area = reference["area"]
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#93a4af",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.3))
    fig.subplots_adjust(left=0.083, right=0.968, bottom=0.104, top=0.854, hspace=0.79, wspace=0.24)
    fig.text(0.026, 0.947, "The first arrival is more stable than the echoes", size=18, weight=700)
    fig.text(
        0.026,
        0.906,
        "IGRF  •  5 s incoming pulse  •  4.86° × 15° footprints in field-line labels  •  positive outward",
        size=11,
    )
    x = small["fac5"] * 1e9
    y = reference["fac5"] * 1e9
    t0 = np.argmax(np.max(abs(y), axis=(1, 2)))
    t1 = np.argmax(np.max(abs(x - y), axis=(1, 2)))
    for ax, values, title in [
        (axes[0, 0], y[t0], f"A   Large grid at peak   ·   {time[t0]:g} s"),
        (axes[0, 1], x[t1] - y[t1], f"B   Compact minus large   ·   {time[t1]:g} s"),
    ]:
        m = ax.pcolormesh(lon, lat, values, vmin=-1.8, vmax=1.8, cmap=CMAP, rasterized=True)
        ax.set_xticks(np.arange(0, 361, 60))
        ax.set_yticks([-90, -45, 0, 45, 90])
        ax.set_title(title, loc="left", pad=9)
        ax.set_xlabel("Apex longitude (°)")
    axes[0, 0].set_ylabel("Signed label latitude (°)")
    cax = fig.add_axes([0.285, 0.489, 0.48, 0.012])
    fig.colorbar(m, cax=cax, orientation="horizontal", ticks=np.arange(-1.5, 1.6, 0.5))
    fig.text(0.78, 0.488, "nA m⁻²", fontsize=10)
    for ax, duration, label in zip(axes[1], [5, 10], "CD", strict=True):
        x = small[f"fac{duration}"]
        y = reference[f"fac{duration}"]
        ax.set_title(f"{label}   Difference through time   ·   {duration} s drive", loc="left")
        ax.axvspan(0, duration, color="#e7edf0", zorder=-1)
        for mask, color, name in [
            (lat[:-1] > -91, RED, "Global"),
            ((lat[:-1] < -54.19) | (lat[1:] > 54.19), TEAL, "Polar + rim"),
        ]:

            def norm(v, mask=mask):
                return np.sqrt(np.cumsum(np.sum(v[:, mask] ** 2 * area[mask], axis=(1, 2))))

            discrepancy = norm(x - y) / norm(y)
            show = time >= duration / 2
            ax.plot(time[show], discrepancy[show], lw=2.3, color=color, label=name)
        ax.set(xlim=(0, 30), ylim=(0, 0.4), xlabel="Seconds since onset")
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", color="#e4e9ed")
        ax.legend(frameon=False, loc="upper left")
    axes[1, 0].set_ylabel("Cumulative relative L²")
    fig.savefig(ROOT / "FAC.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    figure()
