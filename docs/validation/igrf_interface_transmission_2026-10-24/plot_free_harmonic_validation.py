"""Plot independent checks of the IGRF induction benchmark."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def report(directory, name):
    """Read a dated validation record."""
    return json.loads((directory / f"{name}-20261119.json").read_text())


def convergence(score, radial):
    """Separate angular convergence from toroidal shell integration."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    use = [r for r in score["balanced_switch"] if r["added"] == 15 and r["B"] == r["P"]]
    degree = [r["B"] for r in use]
    for col, label, style in [(0, "12 narrow", "o-"), (1, "3 withheld · 250 km", "s--")]:
        ax.plot(degree, [r["raw_rms_mV"][col] for r in use], style, label=label)
    ax.set(
        title="Refine both angular degrees",
        xlabel="Poloidal and free-potential degree",
        ylabel="Switch-on Faraday RMS (mV)",
        xticks=degree,
        ylim=(0, 6.7),
    )
    ax.legend(frameon=False)
    rules = ["k48-m48-r5", "k48-m48-global48-local4", "k48-m48-global80-local6", "k64-m80-r8"]
    for key, label, style in [
        ("heldout_RMS_mV", "3 withheld", "s--"),
        ("retained_RMS_mV", "5 retained", "D-"),
    ]:
        z = [
            next(
                r for r in radial["rows"] if r["energy"] == r["observer"] == k and r["added"] == 15
            )
            for k in rules
        ]
        color = "C1" if key == "heldout_RMS_mV" else "C2"
        bx.plot(range(4), [r[key] for r in z], style, color=color, label=label)
    bx.axvline(2.5, lw=0.8, color=".55", linestyle=":")
    bx.set(
        title="Change toroidal solve and observation",
        ylabel="250 km circuit RMS (mV)",
        xticks=range(4),
        xticklabels=[
            "5 per\npanel",
            "global 48\nlocal 4",
            "global 80\nlocal 6",
            "8 per panel\nfiner angular",
        ],
        yscale="log",
    )
    bx.legend(frameon=False)
    fig.suptitle("The answer depends on which physical current is tested")
    for axis in (ax, bx):
        axis.grid(axis="y", color=".88")
        axis.spines[["top", "right"]].set_visible(False)
    return fig


def trajectory(directory, score):
    """Compare spatial error, current, time response and energy."""
    stem = "dynamic-free-harmonic-partner-P128"
    record = next(r for r in score["rows"] if r["history"] == stem and r["added_currents"] == 15)
    sha = record["trajectory_sha256"]
    endpoints = "freely-evolving-harmonic-steady-endpoint-covectors-a96-v256"
    end = report(directory, endpoints)
    label = "partner-P128-m15"
    assert end["steady_state_source_hashes"][label] == sha
    index = end["cases"].index(label)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
    ax, bx, cx, dx = axes.ravel()
    # Use measured distances and leave empty bins out.
    regions = [r["region"] for r in end["rows"]]
    with np.load(directory / f"{endpoints}-20261119.npz") as z:
        distance = np.concatenate([z[r + "_footprint_distance_km"] for r in regions])
        area = np.concatenate([z[r + "_lower_area"] for r in regions])
        bins = np.array([0, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 21000])
        denominator = np.histogram(distance, bins, weights=area)[0]
        use = denominator > 0
        pos = np.histogram(distance, bins, weights=area * distance)[0][use] / denominator[use]
        for name, desc, style in [
            ("lower_tangential_E", "Lower field", "o-"),
            ("error", "Mapped endpoint difference", "d--"),
        ]:
            field = np.concatenate([z[r + "_" + name + "_mV_per_m"][:, index] for r in regions])
            rms = np.sqrt(
                np.histogram(distance, bins, weights=area * field**2)[0][use] / denominator[use]
            )
            ax.plot(pos, rms, style, label=desc)
    ax.set(
        xlabel="Lower-footpoint distance from separator (km)",
        ylabel="Steady RMS (mV/m)",
        xscale="log",
        yscale="log",
        title="Steady electric field",
    )
    current = report(directory, stem + "-current")
    assert current["trajectory_sha256"] == sha
    with np.load(directory / f"{stem}-current-20261119.npz") as z:
        t = np.array(score["times_s"])
        line = z["m15_line"][:, : len(t)]
        transported = (z["m15_volume"] + z["m15_sheet"])[:, : len(t)]
        candidates = np.array(
            [i for i, c in enumerate(current["settings"]) if c["edge_order"] == 8]
        )
        i = candidates[np.argmax(abs(line[candidates, 2] - line[candidates, 0]))]
        bx.plot(t, transported[i] - transported[i, 0], "-", label="Transported FAC + sheet")
        bx.plot(t, line[i] - line[i, 0], "o", mfc="none", ms=7, label="Magnetic circulation")
    bx.set(
        xlabel="Time after step (s)",
        ylabel="Change in enclosed current (A)",
        title=f"Ampère contour at r = {current['settings'][i]['radius']:.2f} reference radii",
    )
    for v, name, style in [
        (record["sharp_and_wide_rms_mV_then_mWb"]["sharp"], "12 narrow", "o-"),
        (record["sharp_and_wide_rms_mV_then_mWb"]["wide"], "3 withheld · 250 km", "s--"),
        (record["retained_250km_rms_mV_then_mWb"], "5 retained · 250 km", "D:"),
    ]:
        cx.plot(t, v[: len(t)], style, label=name)
    cx.set(
        xlabel="Time after step (s)",
        ylabel="Induced Faraday RMS (mV)",
        yscale="log",
        title="Local induction",
    )
    supplied = -np.array(record["net_outward_work_J"])
    defect = np.array(record["energy_residual_J"])
    dx.plot(t, np.r_[0, np.cumsum(supplied)] / 1e6, label="Net supplied work")
    dx.plot(
        t,
        np.r_[0, np.cumsum(supplied + defect)] / 1e6,
        "o",
        ms=7,
        mfc="none",
        label="Magnetic energy gain",
    )
    dx.set(xlabel="Time after step (s)", ylabel="Cumulative change (MJ)", title="Global energy")
    for panel in axes.ravel():
        panel.grid(axis="y", color=".9")
        panel.legend(frameon=False, fontsize=8)
        panel.spines[["top", "right"]].set_visible(False)
    fig.suptitle("One IGRF trajectory · 20% upper-load step · 15 extra currents")
    return fig


if __name__ == "__main__":
    directory = Path(__file__).parent
    score = report(directory, "same-trajectory-harmonic-partners-physical-validation")
    radial = report(directory, "crossed-toroidal-energy-and-physical-flux-on-eight-closed-tests")
    for kind, fig in [
        ("convergence", convergence(score, radial)),
        ("trajectory", trajectory(directory, score)),
    ]:
        with (directory / f"physical-harmonic-validation-{kind}-20261119.png").open(
            "xb"
        ) as output:
            fig.savefig(output, format="png", dpi=150)
        plt.close(fig)
