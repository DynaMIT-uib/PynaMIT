"""Replot the measured currents and differences from the saved runs."""

import json

import matplotlib
import numpy as np

from experiments.gap_native.angular_results import LAT, ROOT, norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def plot():
    """Use the same scale for the two error maps."""
    result = json.loads((ROOT / "Results.json").read_text())
    with np.load(ROOT / "pulse-tail.npz") as data:
        time = data["time"]
        area = data["area"]
        ref = data["fac48"]
    error = []
    for name in ("split", "budget"):
        with np.load(ROOT / f"pulse-{name}.npz") as data:
            error.append(data["fac48"] - ref)
    peak = np.argmax(norm(ref, area))
    red = "#b14a2d"
    teal = "#006e78"
    navy = "#16364b"
    cmap = LinearSegmentedColormap.from_list(
        "fac", ["#154477", "#52a5c8", "#f7f7f3", "#e59655", "#972c28"]
    )
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#becad1",
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(figsize=(12, 7.7))
    fig.text(0.054, 0.947, "Incoming waves in the traced IGRF model", fontsize=19, weight="bold")
    fig.text(
        0.054,
        0.899,
        f"10 s pulse    /    Outward FAC in nA/m² at {time[peak]:g} s    /    37 × 24 bins in apex coordinates",
        fontsize=11,
    )
    axes = []
    for i, title in enumerate(
        ("Finer calculation", "Global harmonics  −  finer", "Flux basis  −  finer")
    ):
        x0 = 0.074 + 0.318 * i
        ax = fig.add_axes([x0, 0.576, 0.264, 0.244])
        axes.append(ax)
        a = ([ref] + error)[i][peak]
        lim = 1.6 if i == 0 else max(np.max(abs(y[peak])) for y in error)
        lim = np.ceil(lim * 100) / 100
        image = ax.imshow(
            a,
            origin="lower",
            aspect="auto",
            extent=(0, 360, -90, 90),
            interpolation="none",
            cmap=cmap,
            vmin=-lim,
            vmax=lim,
        )
        ax.set_xticks([0, 90, 180, 270, 360], ["0°", "90°", "180°", "270°", "360°"])
        ax.set_yticks(
            [-90, -45, 0, 45, 90], ["−90°", "−45°", "0°", "45°", "90°"] if i == 0 else []
        )
        ax.set_title(title, fontsize=12, weight="bold", loc="left", pad=10)
        ax.tick_params(length=0, pad=5)
        bar = fig.add_axes([x0 + 0.036, 0.505, 0.191, 0.012])
        fig.colorbar(image, cax=bar, orientation="horizontal", ticks=[-lim, 0, lim])
        bar.tick_params(length=0, labelsize=9, pad=3)
    left = fig.add_axes([0.074, 0.105, 0.395, 0.247])
    right = fig.add_axes([0.565, 0.105, 0.402, 0.247])
    left.set_title(
        "Global RMS difference during the pulse", loc="left", fontsize=12, weight="bold", pad=12
    )
    right.set_title(
        "RMS difference by latitude at peak", loc="left", fontsize=12, weight="bold", pad=12
    )
    for a, color, key, label in zip(
        error, [red, teal], ["split", "budget"], ["Global harmonics", "Flux basis"], strict=True
    ):
        pct = result["pulse"][key]["globe"]["relative"] * 100
        left.plot(time, norm(a, area), lw=2.3, color=color, label=f"{label}   {pct:.1f}%")
        right.plot(
            LAT,
            np.sqrt(np.sum(area * abs(a[peak]) ** 2, axis=1) / np.sum(area, axis=1)),
            lw=1.9,
            marker="o",
            markersize=3,
            color=color,
        )
    left.set_xlim(0, 20)
    left.set_xticks(np.arange(0, 21, 4))
    left.set_xlabel("Seconds from onset")
    left.legend(fontsize=9, loc="upper left")
    right.set_xlim(-90, 90)
    right.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    right.set_xlabel("Signed label latitude (degrees)")
    for a in (left, right):
        a.set_ylim(bottom=0)
        a.grid(axis="y", color="#dfe8ed")
        a.set_axisbelow(True)
        a.set_ylabel("nA/m²")
        a.tick_params(length=0, pad=5)
    fig.text(
        0.074,
        0.018,
        "Percentages use all bins and times from 0 to 20 s, weighted by field-normal area. The two difference maps share a color scale.",
        fontsize=9,
    )
    fig.savefig(ROOT / "Angular.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
