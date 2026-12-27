"""Plot the two sides of the returning field lines after 300 s."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-continuity-2026-12-27"
INK, GREEN, RED, BLUE = "#183453", "#00796b", "#b44924", "#456bb0"


def figure():
    """Show the flux limit separately from the FAC density limit."""
    data = json.loads((ROOT / "summary.json").read_text())
    d = np.array(data["offset"])
    centers = (d[::2] + d[1::2]) / 2
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#91a1b4",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.subplots_adjust(left=0.094, right=0.967, bottom=0.19, top=0.74, wspace=0.30)
    fig.text(0.037, 0.904, "Can the ionosphere tell which lines will return?", size=18, weight=700)
    fig.text(
        0.037,
        0.832,
        "Wind held after a 60 s rise   •   IGRF interior   •   Synthetic shear return   •   300 s after onset",
        size=11,
    )
    a, b = axes
    a.set_title("A    Poleward sheet flux mismatch", loc="left", pad=10)
    b.set_title("B    Distributed FAC difference", loc="left", pad=10)
    for name, label, color, mark in [
        ("abrupt", "Fixed 80 s return", RED, "s"),
        ("null", "Null geometry", GREEN, "o"),
        ("fine", "Null, refined grid", BLUE, "x"),
    ]:
        a.loglog(
            d,
            data[name]["flux"],
            color=color,
            marker=mark,
            lw=1.8,
            ls="--" if name == "fine" else "-",
            ms=5,
            label=label,
        )
        b.loglog(
            centers,
            data[name]["fac_jump"],
            color=color,
            marker=mark,
            lw=1.8,
            ls="--" if name == "fine" else "-",
            ms=5,
        )
    for ax in axes:
        ax.set(xlabel="Distance from the separatrix in label latitude (°)", xlim=(0.15, 3.0e-5))
        ax.grid(axis="both", color="#e3e9ee")
    a.set(ylabel="RMS difference (A per radian)", ylim=(0.06, 4000))
    b.set(ylabel="RMS difference (nA m⁻²)", ylim=(1.0e-5, 300))
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.04))
    b.text(0.94, 0.88, "Closer to the boundary →", transform=b.transAxes, ha="right", fontsize=10)
    fig.savefig(ROOT / "Continuity.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    figure()
