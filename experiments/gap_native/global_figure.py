"""Reproduce the magnetic consistency checks from the saved tables."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-global-energy-2026-12-27"
INK = "#152D45"
TEAL = "#00766C"
ORANGE = "#B54A20"
BLUE = "#285AA1"


def figure():
    """Compare recutting, feedback and spatial convergence."""
    r = json.loads((ROOT / "ribbon.json").read_text())["48"]
    waves = json.loads((ROOT / "study-fine-24.json").read_text())
    d = json.loads((ROOT / "resolution.json").read_text())
    p = np.genfromtxt(ROOT / "pulse-fine-24.csv", delimiter=",", names=True)
    heat = json.loads((ROOT / "pulse-fine-24.json").read_text())
    with plt.rc_context(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#ABB7C1",
            "legend.frameon": False,
            "font.size": 10,
        }
    ):
        fig, ax = plt.subplots(2, 2, figsize=(11.3, 7.6))
        fig.subplots_adjust(
            left=0.087, right=0.967, bottom=0.116, top=0.834, wspace=0.285, hspace=0.55
        )
        fig.text(
            0.04,
            0.941,
            "One magnetic field across the exchange sphere",
            fontsize=19,
            weight="bold",
        )
        fig.text(
            0.04,
            0.902,
            "A prescribed dipole current tests the energy identity. The driven calculations use IGRF 2020.",
            fontsize=11,
        )
        a, b, c, e = ax.flat
        for panel in ax.flat:
            panel.grid(axis="y", color="#E3E8EE", lw=0.85)
            panel.set_axisbelow(True)
        a.set_title("Splitting the dipole ribbon", loc="left")
        for mode, color in [("4", ORANGE), ("2", BLUE), ("1", "#755596")]:
            cuts = r[mode]["cuts"]
            x = np.array(list(cuts), float)
            y = [100 * v["profile1_without_mutual"] for v in cuts.values()]
            a.plot(x, y, "o-", color=color, ms=5, lw=2, label=f"m = {mode}")
        a.axhline(0, color=TEAL, lw=2.5)
        a.text(0.27, 1.4, "With mutual energy", color=TEAL, fontsize=9)
        a.set(
            xlabel="Fraction of the radial span below the cut",
            ylabel="Inductance error (%)",
            xlim=(0, 1),
            ylim=(-1.2, 37),
            xticks=[0, 0.25, 0.5, 0.75, 1],
        )
        a.legend(
            title="If mutual energy is omitted", fontsize=9, title_fontsize=9, loc="upper right"
        )
        b.set_title("Effect of omitting sheet–line coupling", loc="left")
        times = list(waves["reference"])
        delta = waves["independent"]
        x = np.arange(len(times))
        b.bar(
            x - 0.17,
            [100 * delta["difference"][t]["sheet"] for t in times],
            width=0.34,
            color=ORANGE,
            label="Sheet current",
        )
        b.bar(
            x + 0.17,
            [
                100 * abs(delta["values"][t]["joule"] / waves["reference"][t]["joule"] - 1)
                for t in times
            ],
            width=0.34,
            color=BLUE,
            label="Joule power",
        )
        b.set(
            xlabel="Period (s)",
            ylabel="Relative difference (%)",
            xticks=x,
            xticklabels=times,
            ylim=(0, 36),
        )
        b.legend(loc="upper left", fontsize=9)
        c.set_title("Heating from a 60 s wind pulse", loc="left")
        for name, label, key, color in (
            ("full", "Full mass", "joule_W", TEAL),
            ("omit", "Omit below 1.5 $R_E$", "omit_joule_W", ORANGE),
        ):
            c.plot(
                p["time_s"],
                p[key] / 1e6,
                lw=2.3,
                color=color,
                label=f"{label}   {heat[name]['joule_GJ']:.2f} GJ",
            )
        c.set(
            xlim=(0, 180),
            ylim=(0, 750),
            xticks=np.arange(0, 181, 30),
            xlabel="Time (s)",
            ylabel="Joule power (MW)",
        )
        c.legend(loc="upper right", fontsize=9, handlelength=1.6)
        e.set_title("Spatial resolution at a 60 s period", loc="left")
        x = [int(n) for n in d if n != "12"]
        ref = d["12"]["periods"]["60"]["joule"]
        vs = [d[str(n)]["periods"]["60"] for n in x]
        for y, color, label in [
            ([v["sheet_error"] for v in vs], ORANGE, "Sheet current"),
            ([v["interior_error"] for v in vs], "#755596", "Interior magnetic field"),
            ([abs(v["joule"] / ref - 1) for v in vs], BLUE, "Joule power"),
        ]:
            e.plot(x, 100 * np.array(y), "o-", lw=2, color=color, ms=5, label=label)
        e.set(
            xticks=x,
            xlim=(3.8, 10.3),
            ylim=(0, 41),
            xlabel="Maximum spherical harmonic degree",
            ylabel="Difference from degree 12 (%)",
        )
        e.legend(loc="upper right", fontsize=9)
        fig.text(
            0.04,
            0.023,
            "The radius test keeps the plasma and outer termination fixed. Degree 12 is a numerical reference. The pulse uses degree 4.",
            fontsize=9,
            color="#41556C",
        )
        fig.savefig(ROOT / "GlobalEnergy.png", dpi=190)
        plt.close(fig)


if __name__ == "__main__":
    figure()
