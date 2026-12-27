"""Render dipole induction and angular error."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / "output/gap-weak-2026-12-27"
INK = "#172e44"
TEAL = "#007967"
RED = "#b04a28"
BLUE = "#3464ac"


def render():
    """Draw the asymptotic and finite-frequency comparisons."""
    summary = json.loads((ROOT / "Results.json").read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#aebcc7",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.1))
    fig.subplots_adjust(left=0.091, right=0.97, top=0.835, bottom=0.098, hspace=0.57, wspace=0.27)
    fig.text(0.045, 0.94, "Induced currents on undriven field lines", fontsize=21, weight="bold")
    fig.text(
        0.045,
        0.895,
        "The dipole gives an independent test at slow forcing. At shorter periods the result depends on location and resolution.",
        fontsize=11.4,
    )
    ax, bx, cx, dx = axes.ravel()
    for panel in axes.ravel():
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#dfe6eb", lw=0.8)
    for name, key, other, label, color, style in [
        ("old", "slope", "second", "Shared basis", RED, "--"),
        ("fine", "analytic", "fac", "Independent integral", INK, "-"),
        ("compact", "slope", "second", "Local stream", TEAL, ":"),
    ]:
        with np.load(ROOT / f"axis-{name}.npz") as x:
            lat = np.degrees(x["latitude"])
            i = np.argsort(lat[lat > 0])
            xlat = lat[lat > 0][i]
            y = x[key][lat > 0][i] * 1000
            sel = np.arange(len(i)) % 3 == 0
            if color == TEAL:
                ax.plot(
                    xlat[sel], y[sel], "o", ms=4.7, mec=color, mfc="white", mew=1.4, label=label
                )
            else:
                ax.plot(xlat, y, style, lw=2.1, color=color, label=label)
            bins = np.degrees(0.5 * (x["edges"][:-1] + x["edges"][1:]))
            bx.plot(
                bins,
                x[other],
                "o" if color == TEAL else style,
                lw=2.1,
                ms=4.6,
                mew=1.4,
                mfc="white",
                color=color,
            )
    ax.set_title("A    Dipole sheet current at low frequency", loc="left", pad=11)
    ax.set(
        xlim=(0, 55), ylabel="Kφ linear term  (mA s/m)", xlabel="Northern footprint latitude (°)"
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    bx.set_title("B    Dipole field-aligned current", loc="left", pad=11)
    bx.set(
        ylabel="FAC quadratic term  (nA s²/m²)", xlabel="Footprint latitude (°)", xlim=(-51, 51)
    )
    cx.set_title("C    Dipole convergence at 60 s", loc="left", pad=11)
    for k, label, color in [("fac", "21 latitude cells", RED), ("weak", "5 broad averages", TEAL)]:
        n = summary["degrees"]["n"][:-1]
        val = np.array(summary["degrees"][k]["to32"])[0, :-1]
        cx.semilogy(n, val * 100, "o-", lw=2, ms=4, color=color, label=label)
    cx.set(
        xlabel="Magnetic degree",
        ylabel="Difference from degree 32 (%)",
        xticks=[4, 8, 12, 16, 20, 24, 28, 30],
    )
    cx.legend(frameon=False, fontsize=9)
    dx.set_title("D    IGRF degree 10 to 12", loc="left", pad=11)
    p = np.arange(3)
    for j, (k, label, color) in enumerate(
        [("closed", "Closed band", RED), ("rim", "Join", BLUE), ("cap", "Driven caps", TEAL)]
    ):
        v = np.array(summary["igrf"]["rich10 vs rich12"][k]["relative"]) * 100
        bars = dx.bar(p + (j - 1) * 0.235, v, width=0.205, color=color, label=label)
        dx.bar_label(
            bars, labels=[f"{t:.2f}" if t < 2 else f"{t:.1f}" for t in v], padding=3, fontsize=8.7
        )
    dx.set(
        xticks=p,
        xticklabels=["60 s", "10 s", "5 s"],
        xlabel="Damped harmonic period",
        ylabel="Relative RMS change (%)",
        ylim=(0, 88),
    )
    dx.legend(frameon=False, loc="upper center", ncols=3, fontsize=9, handlelength=1.3)
    fig.savefig(ROOT / "Weak.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
