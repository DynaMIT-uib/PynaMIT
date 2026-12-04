"""Compare flux measurements on the two matched circuit directions."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(measurement, output):
    """Compare absolute and differential cutoff errors."""
    with np.load(measurement) as f:
        degree = f["degree"]
        voltage = 1000 * (f["total_V"] @ f["fixed_drive"])
    cut = [int(np.flatnonzero(degree == ell)[0]) for ell in range(128, 209, 16)]

    def rms(v):
        return np.sqrt(np.mean(v**2, axis=0))

    colour = ["#9c4800", "#006b73"]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.6, 4.25), gridspec_kw={"width_ratios": [1.12, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.18, top=0.67, wspace=0.44)
    fig.text(
        0.075,
        0.94,
        "Faraday at the switch: same sites, two circuit directions",
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.075,
        0.865,
        "250 km footprints, 500 km between centres on the first leg · eight closed IGRF circuits per direction",
        fontsize=10,
    )
    for j, col in enumerate(colour):
        for k, ls in enumerate(("--", "-")):
            ax.plot(
                degree[cut],
                [rms(voltage[i, :, j, k]) for i in cut],
                ls,
                color=col,
                marker=("o", "s")[j] if k else None,
                ms=3.4,
                lw=1.6,
            )
        increment = voltage[cut[-1], :, j] - voltage[cut[-2], :, j]
        for row, value in enumerate(
            (rms(increment[:, 1]), rms(increment[:, 1] - increment[:, 0]))
        ):
            y = 1 - row + (0.10 if j == 0 else -0.10)
            bx.plot(value, y, marker="o" if j == 0 else "s", color=col, ms=6)
            bx.annotate(
                f"{value:.3g}",
                (value, y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    ax.set(
        xlabel="Toroidal harmonic degree",
        ylabel="Circuit residual (mV RMS)",
        xticks=degree[cut],
        ylim=(0, None),
    )
    ax.set_title("Independent flux on each free rate", loc="left", fontsize=11)
    bx.set(
        xscale="log",
        xlim=(0.006, 22),
        ylim=(-0.48, 1.45),
        yticks=[0, 1],
        yticklabels=["193 minus 184", "193 currents"],
        xlabel="Signed site change (mV RMS)",
    )
    bx.set_title("Changing only degree 192 to 208", loc="left", fontsize=11)
    ax.grid(axis="y", color="#dce1e6", lw=0.7)
    bx.grid(axis="x", which="major", color="#dce1e6", lw=0.7)
    for p in (ax, bx):
        p.spines[["top", "right"]].set_visible(False)
        p.tick_params(labelsize=9)
    leg = [
        Line2D([], [], color=c, marker=m, lw=0, label=name)
        for c, m, name in zip(colour, ("o", "s"), ("Apex height", "Apex longitude"), strict=True)
    ]
    leg += [
        Line2D([], [], color="#40454c", ls=ls, label=label)
        for ls, label in (("--", "184 currents"), ("-", "193 currents"))
    ]
    fig.legend(
        handles=leg,
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.067, 0.84),
        frameon=False,
        fontsize=9,
        handlelength=2.1,
        columnspacing=1.8,
    )
    fig.savefig(output, dpi=155, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def known_curl(traces, magnetic, output):
    """Separate tracing, known-field measurement and solved voltage."""
    from scripts.tools.observe_coupled_fields import read_arrays

    pr = {}
    t, tm = read_arrays(traces, pr)
    m, mm = read_arrays(magnetic, pr)
    assert (
        tm["step_sha256"] == mm["step_sha256"]
        and tm["footprints_sha256"] == mm["footprints_sha256"]
    )
    u = t["fixed_drive"]
    np.testing.assert_array_equal(m["fixed_drive"], u)
    obs = 1000 * (t["observed_V"][1:] @ u)
    length = t["rms_length_bound_m"][-1, 1:].sum((1, 2))
    required = abs(obs) / length
    peak = t["sampled_peak_E_V_per_m"][-1, 1:].max() * 1000
    leg = t["directed_leg_V"][-1, 1:, :, :, -1].sum(2)
    path = 1000 * ((leg[:, 0] - leg[:, 1]) @ u)
    flux = 1000 * (
        (m["native_poloidal_V"] + m["toroidal_radial_V"][1] - m["negative_electric_work_V"][-1])[
            1:
        ]
        @ u
    )
    values = np.sqrt(np.mean(np.stack((obs, flux, path)) ** 2, axis=1))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.18, top=0.77, wspace=0.68)
    fig.suptitle(
        "Where does the closed-circuit voltage come from?", x=0.08, ha="left", fontsize=16
    )
    colours = ["#086579", "#9c4800"]
    sites = np.arange(1, 9)
    for j, (direction, marker) in enumerate((("Apex height", "o"), ("Apex longitude", "s"))):
        ax.scatter(sites, required[j::2], color=colours[j], marker=marker, s=32, label=direction)
    ax.axhline(peak, color="#4e5964", lw=1.2, ls="--", label=f"Sampled trial maximum: {peak:.1f}")
    ax.set(
        yscale="log",
        ylim=(1.0, 700),
        xticks=sites,
        xlabel="Matched site",
        ylabel="Peak ideal E (mV/m)",
    )
    ax.set_title("Minimum E if tracing alone caused the error", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.095))
    labels = ["Solved magnetic rate", "Known curl:\nP + radial T", "Known E:\ntraced paths"]
    for j, (v, marker) in enumerate(zip(values, ("D", "o", "s"), strict=True)):
        y = 2 - j
        bx.plot(v, y, marker=marker, color=["#172e47", "#086579", "#9c4800"][j])
        bx.annotate(
            f"{v:.3g}", (v, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9
        )
    bx.set(
        xscale="log",
        xlim=(1.8e-4, 65),
        ylim=(-0.48, 2.52),
        yticks=[2, 1, 0],
        yticklabels=labels,
        xlabel="Voltage (mV RMS)",
    )
    bx.set_title("Same 16 held-out circuits", fontsize=10, loc="left")
    for axis, grid in ((ax, "y"), (bx, "x")):
        axis.grid(axis=grid, color="#dbdfe2", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=155, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def sector_convergence(measurement, output):
    """Compare the same 32 measurements across nested free solves."""
    with np.load(measurement) as f:
        sizes = f["sizes"]
        # Finer observation only; every row is an actual solved rate.
        voltage = 1000 * (f["observed_V"][-1] @ f["fixed_drive"])
    old = np.flatnonzero(sizes == 220).item()
    groups = [
        (slice(0, 16, 2), "Apex-height pairs (8)", "#14677e", "o"),
        (slice(1, 16, 2), "Longitude pairs (8)", "#b34c15", "^"),
        (slice(16, 32), "Two other rings (16)", "#58447e", "s"),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 3.9), layout="constrained")
    fig.suptitle("Held-out Faraday voltages: 250 km footprints", fontsize=14)
    extent = np.ceil(np.max(np.abs(voltage[[old, -1]])) / 5) * 5
    bx.plot([-extent, extent], [-extent, extent], color="0.6", lw=1)
    bx.axhline(0, color="0.85", lw=0.6)
    bx.axvline(0, color="0.85", lw=0.6)
    for at, label, colour, marker in groups:
        rms = np.sqrt(np.mean(voltage[:, at] ** 2, axis=1))
        ax.plot(sizes, rms, color=colour, marker=marker, ms=3.5, lw=1.5, label=label)
        bx.scatter(voltage[old, at], voltage[-1, at], color=colour, marker=marker, s=23)
    ax.set(xlabel="Free current patterns", ylabel="Residual (mV RMS)", ylim=(0, 10))
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.grid(axis="y", lw=0.5, color="0.86")
    ax.set_axisbelow(True)
    bx.set(
        xlabel="220-current voltage (mV)",
        ylabel="304-current voltage (mV)",
        xlim=(-extent, extent),
        ylim=(-extent, extent),
        aspect="equal",
    )
    bx.set_title("One point per circuit; diagonal = no change", fontsize=9)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=155, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurement", type=Path)
    p.add_argument("output", type=Path)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--sector", action="store_true", help="Compare all 32 held-out circuits.")
    kind.add_argument(
        "--known-curl",
        type=Path,
        metavar="MAGNETIC",
        help="Compare tracing and magnetic observations.",
    )
    args = p.parse_args()
    if args.sector:
        sector_convergence(args.measurement, args.output)
    elif args.known_curl:
        known_curl(args.measurement, args.known_curl, args.output)
    else:
        plot(args.measurement, args.output)
