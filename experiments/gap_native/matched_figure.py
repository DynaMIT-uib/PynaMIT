"""Plot the retained work and both FAC traces from saved arrays."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / "output/gap-matched-2026-12-27"


def main():
    """Difference both traces before taking their RMS."""
    work = json.loads((ROOT / "work.json").read_text())
    offsets = np.asarray(work["offset"])
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#bfcbd2",
            "text.color": "#132f45",
            "axes.labelcolor": "#132f45",
            "xtick.color": "#294458",
            "ytick.color": "#294458",
            "legend.frameon": False,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.85))
    fig.subplots_adjust(top=0.75, bottom=0.19, left=0.075, right=0.976, wspace=0.27)
    fig.text(
        0.026,
        0.938,
        "A short return must carry magnetic and inertial work",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.026,
        0.869,
        "Traced IGRF    /    Coupling radius 2.98 Earth radii    /    Filled plasma    /    Wind reaches full strength in 60 s",
        color="#405a69",
        fontsize=10.5,
    )
    colors = ["#a14324", "#006d76", "#4659ac"]
    for (key, label, mark), color in zip(
        [
            ("self", "Magnetic self", "o"),
            ("mutual", "Magnetic cross term", "s"),
            ("inertia", "Polarization", "^"),
        ],
        colors,
        strict=True,
    ):
        err = np.array(work["igrf"]["blocks"]["32"][key])
        left.loglog(offsets, 100 * err, label=label, marker=mark, color=color, lw=1.9, ms=6)
    left.set_title(
        "A    Error against intact arcs  (%)", loc="left", weight="bold", fontsize=12, pad=12
    )
    left.set_xlabel("Poleward offset in label latitude (degrees)", labelpad=8)
    left.set_ylim(0.001, 3.0)
    left.legend(loc="upper left", ncol=2, handlelength=1.8, columnspacing=1.3, fontsize=9)
    for key, label, mark, ls, color in [
        ("open", "Delay alone", "s", "-", colors[0]),
        ("partial", "Arc + full delay", "^", "--", "#99497c"),
        ("filled", "Matched arc", "o", "-", colors[1]),
        ("fine", "Matched, finer grid", "x", "--", colors[2]),
    ]:
        with np.load(ROOT / f"history-{key}.npz") as data:
            j = data["fac"][-1, 0]
        y = np.sqrt(np.mean(abs(j[:, 0] - j[:, 1]) ** 2, axis=(0, 2)))
        right.loglog(
            0.75 * offsets[::-1],
            y,
            label=label,
            marker=mark,
            color=color,
            lw=1.8,
            ms=7,
            ls=ls,
            mfc="white",
            mew=1.5,
        )
    right.set_title(
        "B    FAC difference at 300 s  (nA/m²)", loc="left", weight="bold", fontsize=12, pad=12
    )
    right.set_xlabel("Midpoint offset on either side (degrees)", labelpad=8)
    right.legend(loc="upper center", ncol=2, handlelength=1.8, columnspacing=1.35, fontsize=9)
    right.set_ylim(4e-4, 8e4)
    for ax, x, labels in [
        (left, offsets, ["0.0001", "0.001", "0.01", "0.1"]),
        (right, 0.75 * offsets, ["0.000075", "0.00075", "0.0075", "0.075"]),
    ]:
        ax.set_xticks(x, labels)
        ax.set_xlim(0.7 * x[0], 1.45 * x[-1])
        ax.minorticks_off()
        ax.grid(which="major", color="#dde6eb", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    fig.savefig(ROOT / "Matched.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
