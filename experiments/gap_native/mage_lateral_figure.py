"""Draw the current-budget, forecasting and coupled response checks."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-exchange-2026-12-26"
INK = "#142F42"
BLUE = "#21558C"
TEAL = "#008070"
ORANGE = "#B64D14"
GRAY = "#586F7E"


def main():
    """Separate archive evidence from controlled model predictions."""
    budget = np.load(ROOT / "budget.npy")
    forces = json.loads((ROOT / "budget.json").read_text())
    runs = json.loads((ROOT / "coupled.json").read_text())
    forecast = np.load(ROOT / "forecast.npz")
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#BBC8CC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(12.4, 8.3))
    fig.subplots_adjust(left=0.084, right=0.976, bottom=0.084, top=0.846, wspace=0.24, hspace=0.53)
    fig.text(0.043, 0.943, "Where does the changing current go?", weight=700, size=20)
    fig.text(
        0.043,
        0.902,
        "Dong archive, 24 October 2011    /    A–C use measured fields in the simulation. "
        "D shows an imposed wind experiment.",
        color=GRAY,
        size=11,
    )
    for a in ax.flat:
        a.set_axisbelow(True)
        a.grid(axis="y", lw=0.7, color="#DCE4E8")
    a = ax[0, 0]
    a.set_title("A    The ten-second changes follow inertia")
    # Six-component vector of compact test moments. Display the
    # first cosine moment for the entire second half of the run.
    v = np.diff(budget[:, 0, 0], axis=0)[178:] * 1e-3
    t = np.arange(len(v)) / 6
    a.plot(t, v[:, 2] - v[:, 3], lw=1.65, color=BLUE, label="Archived current")
    a.plot(t, v[:, 4:].sum(axis=1), lw=1.3, color=TEAL, label="All force terms")
    a.plot(t, v[:, 4], lw=1.3, color=ORANGE, label="Pressure")
    a.set(
        xlim=(0, 30),
        xlabel="Minutes into the held-out half hour",
        ylabel="Change in cosine moment, m = 1  (kA)",
    )
    a.margins(y=0.23)
    a.legend(ncols=3, loc="upper left", columnspacing=1.0, handlelength=1.6)
    a = ax[0, 1]
    a.set_title("B    Reconstructing exchange from volume data")
    delays = [10, 60, 120, 300, 600]
    for k, label, color, marker in (
        ("pressure_error", "Pressure", ORANGE, "^"),
        ("fluid_error", "Add plasma inertia", BLUE, "s"),
        ("full_error", "Include Boris term", TEAL, "o"),
    ):
        a.plot(
            delays,
            [forces["forces"]["0"]["all"][f"{d}s"][k] for d in delays],
            color=color,
            lw=2,
            marker=marker,
            label=label,
        )
    a.set(xscale="log", ylim=(0, 1.36), xlabel="Time difference  (s)", ylabel="Relative RMS error")
    a.set_xticks(delays, [str(v) for v in delays])
    a.legend(loc="upper left", ncols=2, columnspacing=1.1, handlelength=1.5)
    a = ax[1, 0]
    a.set_title("C    Forecasting with earlier launches only")
    target = forecast["band0_target"][178:]
    a.axhline(1, ls="--", lw=1.1, color=INK)
    a.text(3.42, 1.013, "Persistence", ha="right", fontsize=9)
    for offset, key, label, color, marker in (
        (-0.105, "shear", "Shear", BLUE, "o"),
        (0.105, "sound", "Shear and pressure", TEAL, "D"),
    ):
        delta = forecast["band0_32_" + key][178:] - target
        scores = [
            np.linalg.norm(delta[:, j::3]) / np.linalg.norm(target[:, j::3]) for j in range(3)
        ]
        scores.append(np.linalg.norm(delta) / np.linalg.norm(target))
        a.plot(np.arange(4) + offset, scores, marker, ms=7, color=color, label=label)
    a.set_xticks(range(4), ["m = 1", "m = 2", "m = 3", "All three"])
    a.set(
        xlim=(-0.45, 3.45),
        ylim=(0.59, 1.24),
        ylabel="Error relative to persistence",
        xlabel="Longitude harmonics, L = 2.25–4.5",
    )
    a.legend(loc="upper left", ncols=2, handletextpad=0.2, columnspacing=1.2)
    a = ax[1, 1]
    a.set_title("D    Sensitivity of the coupled current to pressure")
    for name, label, color, marker in (
        ("shear", "Omit pressure", ORANGE, "o"),
        ("static", "Assume uniform pressure along each line", BLUE, "s"),
        ("eight", "Retain eight sound modes", TEAL, "^"),
    ):
        for j, step in enumerate(("1099", "1320", "1458")):
            rows = [r for r in runs[step]["results"] if r["model"] == name]
            periods = np.array([r["period"] for r in rows])
            change = np.array([100 * r["current_relative"] for r in rows])
            a.plot(
                periods * np.exp(0.052 * (j - 1)),
                change,
                marker,
                ms=5,
                color=color,
                label=label if j == 0 else None,
            )
    a.set(
        xlabel="Wind period  (s)",
        ylabel="Change vs full acoustic model  (%)",
        xscale="log",
        yscale="log",
        ylim=(1e-7, 1e3),
        xlim=(40, 5100),
    )
    a.set_xticks(periods, [str(p) for p in periods])
    a.set_yticks([1e-6, 1e-4, 0.01, 1, 100])
    a.legend(loc="lower left", handletextpad=0.2, bbox_to_anchor=(0, 0.01))
    fig.savefig(ROOT / "Exchange.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
