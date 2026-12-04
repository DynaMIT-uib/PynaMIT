"""Plot independent Faraday and magnetic-field convergence checks."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays


def rms(v):
    """Combine sites only after any signed changes have been taken."""
    return np.sqrt(np.mean(v**2, axis=0))


def fixed_current_radial_work(output, work):
    """Distinguish radial energy convergence from the circuit test."""
    w, _ = read_arrays(work, {})
    X = w["original_only_mixtures"]
    loss = X.T @ (w["green_work_by_degree"] - w["spline_work_by_degree"][0]) @ X
    energy = loss.diagonal(axis1=-2, axis2=-1)
    fraction = 100 * energy.cumsum(axis=0) / energy.sum(axis=0)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.1, 3.8), layout="constrained")
    for i, (label, style, color) in enumerate(
        (("Smooth closed FAC", "-", "#176c75"), ("Other FACs / sheets", "--", "#963e2d"))
    ):
        ax.plot(w["degree"], fraction[:, i], style, color=color, lw=2, label=label)
    ax.set(
        title="Where the 14-panel field loses energy",
        xlabel="Spherical-harmonic degree",
        ylabel="Cumulative share of missing work (%)",
        xlim=(0, w["degree"][-1]),
        ylim=(0, 103),
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    n = len(w["spline_panels"])
    for name, key, marker, color in (
        ("Five work equations solved", "faraday_V", "o", "#176c75"),
        ("Best possible with two equations", "two_base_equation_invariant_V", "s", "#963e2d"),
    ):
        volts = 1e3 * rms(w[key])
        bx.plot(np.arange(n), volts[:-1], marker + "-", color=color, label=name)
        bx.plot(n + 0.4, volts[-1], marker, color=color)
        bx.annotate(
            f"{volts[-1]:.2f}",
            (n + 0.4, volts[-1]),
            xytext=(0, 7 if key == "faraday_V" else -14),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    bx.set(
        xticks=[*range(n), n + 0.4],
        xticklabels=[*w["spline_panels"], "Green"],
        ylim=(0, 12.5),
        xlim=(-0.3, n + 0.85),
        xlabel="Poloidal radial field in the solve",
        ylabel="Circuit voltage (mV RMS)",
        title="Same 32 held-out circuits at 250 km",
    )
    bx.axvline(n - 0.3, color="0.82", lw=0.8)
    bx.legend(frameon=False, fontsize=8.5, loc="lower left")
    for panel in (ax, bx):
        panel.title.set_fontsize(11)
        panel.grid(axis="y", alpha=0.22)
        panel.spines[["top", "right"]].set_visible(False)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=155)
    plt.close(fig)


def radial_orders(output, work, circuits):
    """Compare signed voltages with magnetic energy by degree."""
    pr = {}
    w, wm = read_arrays(work, pr, keys=["orders", "volume_work", "source_bounds"])
    v, paths = [], []
    for path in circuits:
        a, am = read_arrays(path, pr, keys=["poloidal_V", "footprint_offsets"])
        assert am["mixtures_sha256"] == wm["mixtures_sha256"]
        assert am["radial_sha256"] in wm["provenance"].values()
        paths.append(am["footprints_sha256"])
        np.testing.assert_array_equal(am["source_radius_bounds"], w["source_bounds"])
        mask = np.delete(np.arange(len(a["poloidal_V"])), a["footprint_offsets"][:-1])
        v.append(a["poloidal_V"][mask].sum(axis=1))
    if len(v) != 3 or len(w["orders"]) != 3:
        raise ValueError("Choose three increasing rules on the same source region.")
    assert paths[0] == paths[1] == paths[2]
    labels = ["+".join(map(str, row)) for row in w["orders"]]
    colors = ("#953f32", "#006f74")
    fig = plt.figure(figsize=(9.4, 4.8), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, 0])
    bx = fig.add_subplot(gs[1, 0], sharex=ax)
    cx = fig.add_subplot(gs[:, 1])
    site = np.arange(1, len(v[0]) + 1)
    for i, (axis, unit, scale, mark) in enumerate(((ax, "mV", 1e3, "o"), (bx, "µV", 1e6, "^"))):
        delta = scale * (v[i] - v[-1])
        axis.axhline(0, lw=0.8, color="0.55")
        axis.plot(site, delta, mark, ms=4, color=colors[i])
        axis.set(xlim=(0, len(site) + 1), ylabel=f"Difference ({unit})")
        axis.set_title(
            f"{labels[i]} minus {labels[-1]}    ·    {rms(delta):.2f} {unit} RMS",
            loc="left",
            fontsize=10,
        )
        for stop in np.cumsum(np.diff(a["footprint_offsets"]) - 1)[:-1]:
            axis.axvline(stop + 0.5, color="0.85", lw=0.8)
    ax.tick_params(labelbottom=False)
    bx.set(xlabel="Held-out 250 km circuit", xticks=[1, 8, 16, 24, 32])
    energy = np.diagonal(w["volume_work"], axis1=1, axis2=2)
    fraction = 100 * energy.cumsum(axis=0) / energy.sum(axis=0)
    degree = np.arange(1, len(energy) + 1)
    for i, (name, color, style) in enumerate(
        (
            (labels[-1] + " field", "0.28", ":"),
            (labels[0] + " difference", colors[0], "--"),
            (labels[1] + " difference", colors[1], "-"),
        )
    ):
        cx.plot(degree, fraction[:, i], style, lw=2, color=color, label=name)
    cx.set(
        xscale="log",
        xlim=(1, degree[-1]),
        ylim=(0, 102),
        xlabel="Spherical-harmonic degree",
        ylabel="Cumulative magnetic energy (%)",
        title="Energy by angular scale",
    )
    ticks = [1, 4, 8, 24, degree[-1]]
    cx.set_xticks(ticks, labels=ticks)
    cx.legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("Lowest 95.5 km of source support  ·  fixed 304-current switch", fontsize=12)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=155)
    plt.close(fig)


def frozen_circuit_tests(output, balance):
    """Compare signed physical and projected voltages on one rate."""
    a, _ = read_arrays(balance, {}, keys=["levels", "projected_V", "physical_V"])
    projected, physical = 1000 * a["projected_V"], 1000 * a["physical_V"]
    levels = [f"{cells}/{order}" for cells, order in a["levels"]]
    direct = physical.sum(axis=-1)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.1, 4), layout="constrained")
    for j, marker, color in ((0, "+", "#96502e"), (-1, "o", "#176c75")):
        ax.plot(direct, projected[j].sum(-1), marker, color=color, mfc="none", label=levels[j])
    limits = np.array(
        [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    )
    ax.plot(limits, limits, color="0.55", lw=1, zorder=0, label="Same voltage")
    ax.axvline(0, color="0.8", lw=0.7, zorder=0)
    ax.axhline(0, color="0.8", lw=0.7, zorder=0)
    ax.set(
        xlim=limits,
        ylim=limits,
        aspect="equal",
        xlabel="Traced circuit (mV)",
        ylabel="Projected current test (mV)",
        title="Signed net voltage at each site",
    )
    ax.legend(frameon=False, fontsize=9)
    delta = projected - physical
    for label, error, style, color in (
        ("Poloidal", delta[:, :, 0], "s--", "#515f86"),
        ("Toroidal", delta[:, :, 1], "^:", "#96502e"),
        ("Signed sum", delta.sum(-1), "o-", "#176c75"),
    ):
        bx.semilogy(levels, rms(error.T), style, color=color, label=label)
    bx.axhline(rms(direct), color="0.30", lw=1, ls="-.", label="Traced net voltage")
    bx.set(
        xlabel="Test cells in apex height / longitude order",
        ylabel="Voltage (mV RMS)",
        title="Difference between the two measurements",
    )
    bx.legend(frameon=False, fontsize=9)
    for panel in (ax, bx):
        panel.title.set_fontsize(11)
        panel.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "One IGRF switch rate  ·  16 held-out 250 km circuits  ·  zero voltage required",
        fontsize=12,
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=155)
    plt.close(fig)


def trial_field_cutoffs(output, balance):
    """Show the crossed field and current-space re-solves."""
    a, meta = read_arrays(balance, {}, keys=["cutoffs", "matched_by_trial_V"])
    volts = a["matched_by_trial_V"]  # field cutoff, physical circuit, current space
    labels = {
        (0, 1): ("Two base patterns", "s--", "#526476"),
        (0, 1, 2): ("Add retained-current correction", "^:", "#92432d"),
        (0, 1, 2, 3): ("Also release smooth closed currents", "v--", "#b17a30"),
        (0, 1, 2, 4): ("Instead release other original currents", "D-.", "#6a568c"),
        (0, 1, 2, 3, 4): ("Both releases", "o-", "#136b70"),
    }
    fig, ax = plt.subplots(figsize=(9.0, 3.8), layout="constrained")
    for sites, active in zip(volts.T, meta["active_field_indices"], strict=True):
        label, style, color = labels[tuple(active)]
        ax.plot(a["cutoffs"], 1000 * rms(sites), style, color=color, label=label, lw=1.8)
    ax.axhline(0, color="0.45", lw=1, label="Faraday target")
    ax.set(
        xlabel="Geographic poloidal field degree",
        ylabel="Circuit voltage (mV RMS)",
        title=f"IGRF switch: {volts.shape[1]} held-out 250 km circuits",
        xticks=a["cutoffs"],
        ylim=(-0.6, None),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    ax.legend(
        loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, title="Currents free to respond"
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


def circuit_components(output, balance):
    """Compare the two fields and their net voltage on each circuit."""
    a, _ = read_arrays(
        balance,
        {},
        keys=["ritz_poloidal_V", "ritz_toroidal_V", "ritz_remeasured_V", "held_out_bank_sizes"],
    )
    np.testing.assert_array_equal(a["held_out_bank_sizes"], [16, 8, 8])
    # The matched bank alternates apex height and longitude.
    sites = np.r_[0:16:2, 1:16:2, 16:32]
    p, t, net = (
        a[key][sites, -1] for key in ("ritz_poloidal_V", "ritz_toroidal_V", "ritz_remeasured_V")
    )
    np.testing.assert_allclose(p + t, net, rtol=0, atol=1e-13)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.7, 4.9), sharex=True, layout="constrained")
    site = np.arange(1, len(sites) + 1)
    ax.plot(site, p, "o", color="#176c77", ms=6, label="Poloidal")
    ax.plot(site, -t, "+", color="#292d32", ms=6, label="−Toroidal")
    ax.set(ylabel="Voltage (V)", title="The two field contributions, compared with opposite signs")
    ax.legend(loc="upper left", ncol=2, frameon=False)
    bx.plot(site, net * 1000, "o", color="#943f33", ms=4.7)
    bx.set(
        ylabel="Net voltage (mV)",
        title=f"Signed sum   ·   zero expected   ·   {1000 * rms(net):.2f} mV RMS",
    )
    bx.set_xticks(
        [4.5, 12.5, 20.5, 28.5],
        ["Matched\napex height", "Matched\napex longitude", "Original ring", "Offset ring"],
    )
    for axis in (ax, bx):
        axis.axhline(0, color="0.45", lw=0.7, zorder=0)
        for edge in (8.5, 16.5, 24.5):
            axis.axvline(edge, color="0.83", lw=0.7, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0.4, 32.6)
    fig.suptitle("IGRF switch: 32 held-out 250 km circuits, two current directions", fontsize=13)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__" and sys.argv[1:2] == ["fixed-current-radial-work"]:
    parser = argparse.ArgumentParser(description=fixed_current_radial_work.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("work", type=Path)
    fixed_current_radial_work(**vars(parser.parse_args(sys.argv[2:])))
elif __name__ == "__main__" and sys.argv[1:2] in (
    ["circuit-components"],
    ["frozen-circuit-tests"],
    ["trial-field-cutoffs"],
):
    plot = {
        "circuit-components": circuit_components,
        "frozen-circuit-tests": frozen_circuit_tests,
        "trial-field-cutoffs": trial_field_cutoffs,
    }[sys.argv[1]]
    parser = argparse.ArgumentParser(description=plot.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("balance", type=Path)
    plot(**vars(parser.parse_args(sys.argv[2:])))
elif __name__ == "__main__" and sys.argv[1:2] == ["radial-orders"]:
    parser = argparse.ArgumentParser(description=radial_orders.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("circuits", type=Path, nargs=3)
    radial_orders(**vars(parser.parse_args(sys.argv[2:])))
elif __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field_comparison", type=Path)
    path = parser.parse_args().field_comparison
    data, _ = read_arrays(path, {})
    degree, count = np.unique(data["cases"][:, 0]), np.unique(data["cases"][:, 1])
    np.testing.assert_array_equal(data["cases"], [(ell, n) for ell in degree for n in count])
    shape = (len(data["apex_longitude_rad"]), len(degree), len(count))
    drive = data["fixed_drive"]
    fixed = 1000 * ((data["perimeter_poloidal_V"] + data["toroidal_V"]) @ drive).reshape(shape)
    matched = 1000 * (data["matched_current_test_V"] @ drive).reshape(shape)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.45))
    fig.subplots_adjust(left=0.073, right=0.98, top=0.83, bottom=0.175, wspace=0.25)
    fig.suptitle(
        "IGRF switch  /  16 held-out circuits, 250 km footprints",
        x=0.07,
        ha="left",
        fontsize=14,
        weight="semibold",
    )
    ax.set_title("A   Residual at the solved field degree", loc="left", fontsize=11)
    palette = ["#68737e", "#b55717", "#603c96", "#006c68"]
    for j, (n, marker, color) in enumerate(zip(count, "^sDo", palette, strict=True)):
        ax.plot(
            degree,
            rms(matched)[:, j],
            color=color,
            marker=marker,
            lw=1.8,
            ms=4.5,
            label=f"{n} currents",
        )
    ax.set_xticks(degree)
    ax.set(
        xlabel="Poloidal solve degree",
        ylabel="Circuit voltage (mV RMS)",
        ylim=(0, 1.43 * rms(matched).max()),
    )
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9, columnspacing=1)
    bx.set_title(f"B   Changes with {count[-1]} currents", loc="left", fontsize=11)
    ticks = np.arange(len(degree) - 1)
    series = [
        (
            rms(np.diff(fixed[:, :, -1], axis=1)),
            "RMS of site changes, fixed observer",
            "#466a9c",
            "s--",
        ),
        (
            rms(np.diff(matched[:, :, -1], axis=1)),
            "RMS of site changes, matched observer",
            "#006c68",
            "o-",
        ),
        (
            abs(np.diff(rms(matched)[:, -1])),
            "Change in RMS magnitude, matched observer",
            "#934c17",
            "^:",
        ),
    ]
    for values, label, color, style in series:
        bx.plot(ticks, values, style, color=color, label=label, ms=5, lw=1.7)
    bx.set_xticks(
        ticks, [f"{a}–{b}" for a, b in zip(degree[:-1], degree[1:], strict=True)], fontsize=8.5
    )
    bx.set(
        xlabel="Successive poloidal solve degrees",
        ylabel="Voltage difference (mV)",
        ylim=(0, 1.60 * max(values.max() for values, *_ in series)),
    )
    bx.legend(frameon=False, loc="upper right", fontsize=8.5)
    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#d7dde4", lw=0.65)
        panel.tick_params(length=0, pad=6)
        panel.spines[["right", "top", "left"]].set_visible(False)
        panel.spines["bottom"].set_color("#596472")
    fig.savefig(path.with_suffix(".png"), dpi=154)
