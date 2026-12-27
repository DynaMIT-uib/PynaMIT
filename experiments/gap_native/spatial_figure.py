"""Replot the spatial diagnostics using the saved study tables."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-spatial-2026-12-27"
INK = "#162F45"
GREEN = "#007467"
RUST = "#B74724"
BLUE = "#255D99"


def figure():
    """Show both sides of the rim and refinement checks."""
    wave = json.loads((ROOT / "wave.json").read_text())
    profile = np.genfromtxt(ROOT / "profile.csv", delimiter=",", names=True)
    controls = json.loads((ROOT / "profile.json").read_text())
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#B6C3C9",
            "axes.titleweight": "bold",
            "axes.titlepad": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "legend.frameon": False,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.9))
        fig.subplots_adjust(
            left=0.09, right=0.97, top=0.838, bottom=0.115, hspace=0.54, wspace=0.25
        )
        fig.text(
            0.043, 0.94, "Incoming waves at the last closed field line", fontsize=19, weight="bold"
        )
        fig.text(
            0.043,
            0.9,
            "IGRF 2020   /   Two polar caps   /   Fixed load and mass profile   /   60 s response",
            fontsize=11,
        )
        a, b, c, d = axes.ravel()
        for ax in (a, b, c, d):
            ax.grid(axis="y", color="#E1E8EB", linewidth=0.8)
            ax.set_axisbelow(True)
        a.set_title("A   Current across the northern footprint", loc="left")
        edge = np.degrees(np.arccos(np.sqrt(6500 / (2.98 * 6371.2))))
        a.axvline(edge, color="#8F9FA6", lw=1.2, ls=":")
        a.text(edge - 1, 3.0, "Rim", ha="right", fontsize=9)
        lat = profile["latitude_deg"]
        for key, color, label, ls in [
            ("plain", RUST, "Degree 4", "-"),
            ("both", GREEN, "4 + caps", "-"),
            ("reference", INK, "10 + caps", "--"),
        ]:
            for pos, mask in enumerate(((lat > 0) & (lat < edge), lat > edge)):
                a.plot(
                    lat[mask],
                    profile[key + "_A_m"][mask] * 1e3,
                    color=color,
                    lw=2,
                    ls=ls,
                    label=label if pos == 0 else None,
                )
        a.set(
            xlim=(0, 90),
            ylim=(0, 3.3),
            xlabel="Apex label latitude (degrees)",
            ylabel="RMS sheet current (mA/m)",
        )
        a.legend(loc="upper left", fontsize=9)
        b.set_title("B   Where the extra functions matter", loc="left")
        labels = ["Neither", "Volume only", "Sheet only", "Both"]
        powers = [controls[x]["joule_MW"] for x in ("plain", "volume", "sheet", "both")]
        b.bar(range(4), powers, color=[RUST, "#8FA3AF", BLUE, GREEN], width=0.65)
        for i, v in enumerate(powers):
            b.text(i, v - 2.25, f"{v:.2f}", ha="center", weight="bold", color="white")
        b.axhline(controls["reference"]["joule_MW"], color=INK, lw=1, ls="--")
        b.text(-0.42, 23.3, "Degree 10 + caps", fontsize=9)
        b.set(
            xticks=range(4),
            xticklabels=labels,
            ylabel="Joule diagnostic (MW)",
            ylim=(0, 26),
            xlabel="Enriched component at degree 4",
        )
        c.set_title("C   Global angular refinement", loc="left")
        for p, col, label in [(0, RUST, "Harmonics only"), (2, GREEN, "Harmonics + caps")]:
            degrees = [4, 6, 8, 10, 12]
            rows = [wave.get(f"n{n}p{p}", wave["reference"])["periods"]["60"] for n in degrees]
            c.plot(
                degrees, [x["joule"] / 1e6 for x in rows], "o-", label=label, color=col, lw=2, ms=5
            )
        c.set(
            xticks=degrees,
            ylim=(12, 24),
            ylabel="Joule diagnostic (MW)",
            xlabel="Spherical harmonic degree",
        )
        c.legend(loc="lower right", fontsize=9)
        d.set_title("D   Heating during a 60 s pulse", loc="left")
        for name, col, style, label in [
            ("second", GREEN, "-", "4 + caps"),
            ("twelve", INK, "--", "12 + caps"),
        ]:
            data = np.genfromtxt(ROOT / f"pulse-{name}.csv", names=True, delimiter=",")
            heat = json.loads((ROOT / f"pulse-{name}.json").read_text())["joule_GJ"]
            d.plot(
                data["time_s"],
                data["joule_W"] / 1e6,
                ls=style,
                color=col,
                label=f"{label}     {heat:.4f} GJ",
                lw=2,
            )
        d.set(xlim=(0, 100), ylim=(0, 35), ylabel="Joule power (MW)", xlabel="Time (s)")
        d.legend(loc="upper right", fontsize=9)
        fig.text(
            0.043,
            0.024,
            "Panels A–C use s = (1 + 2πi) / 60 s. Panel D shows instantaneous dissipation. Heat totals use the full 180 s record.",
            fontsize=9,
        )
        fig.savefig(ROOT / "Spatial.png", dpi=175, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    figure()
