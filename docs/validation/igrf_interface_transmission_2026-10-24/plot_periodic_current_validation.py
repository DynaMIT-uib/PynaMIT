"""Plot independent finite-circuit measurements for the IGRF gap."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import ScalarFormatter
from scripts.tools.observe_coupled_fields import OUTER, read_arrays

COLORS = ("#356a9c", "#ac541d", "#31816c")
CIRCUITS = ("Remote longitude", "New apex pair", "New longitude pair")
MARKERS = ("o", "s", "^")


def current_space(folder, output):
    """Show the two refinements and the remaining signed voltage."""
    _, m = read_arrays(folder / "periodic-current-independent-circuits-20261125.npz", {}, keys=[])
    v = np.array(m["per_loop_max_V"])[-1, :, 7:]
    native = np.array(m["represented_and_three_500km_native_on_physical_worst_drive_V"])[
        -1, -1, 1:
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    for j, (color, marker) in enumerate(zip(COLORS, MARKERS, strict=True)):
        for sel, style in (([0, 1, 2, 3], "--"), ([0, 4, 5, 6], "-")):
            ax.plot(range(4), v[sel, j], marker=marker, color=color, ls=style, lw=1.7, ms=5)
    ax.set(
        yscale="log",
        xticks=range(4),
        xticklabels=("Common", "16", "32", "48"),
        xlabel="Maximum periodic current order",
        ylabel="Largest absolute defect [V]",
        title="Independent 500 km circuits",
    )
    ax.legend(
        handles=[
            Line2D([], [], ls=ls, color="0.25", label=label)
            for ls, label in (("--", "4 apex cells"), ("-", "8 apex cells"))
        ],
        fontsize=9,
    )
    x = np.arange(3)
    for j, c in enumerate(COLORS):
        bx.bar(j - 0.17, native[j], 0.32, facecolor="white", edgecolor=c, lw=1.6, hatch="//")
        bx.bar(j + 0.17, v[-1, j], 0.32, color=c)
    bx.set(
        xticks=x,
        xticklabels=("Remote\nlongitude", "New apex\npair", "New longitude\npair"),
        ylabel="Signed voltage on the same drive [V]",
        title="What remains at 8 cells, order 48",
    )
    bx.legend(
        handles=[
            Patch(facecolor="white", edgecolor="0.35", hatch="//", label="Native magnetic work"),
            Patch(color="0.4", label="Geographic flux rate"),
        ],
        fontsize=9,
    )
    fig.legend(
        [Line2D([], [], color=c, lw=2.5) for c in COLORS],
        CIRCUITS,
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    for a in (ax, bx):
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=0.23)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def radial_work(folder, output):
    """Show where the source error arose and its effect on Faraday."""
    a, m = read_arrays(
        folder / "periodic-mapped-source-radial-panels-20261125.npz", {}, keys=["difference_V"]
    )
    _, s = read_arrays(folder / "periodic-joint-reassembly-check-20261125.npz", {}, keys=[])
    assert m["geometry_sha256"] == s["geometry_sha256"]
    assert s["solves"] == ["original", "poloidal160", "toroidal96", "source160-toroidal96"]
    km = np.array(m["heights_above_ionosphere_km"])
    cumul = np.vstack((np.zeros(3), np.cumsum(a["difference_V"][:, 1:], axis=0)))
    maxima = np.array(s["voltage_operator_max_V"])[:, 1:]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 4.15), layout="constrained")
    ax.axvspan(0, km[1], color="0.93", zorder=0)
    for j, (color, marker) in enumerate(zip(COLORS, MARKERS, strict=True)):
        ax.step(km, cumul[:, j], where="post", color=color, lw=1.8)
        ix = [1, 3, len(km) - 1]
        ax.plot(km[ix], cumul[ix, j], ls="none", marker=marker, color=color, ms=5)
        bx.plot(
            np.arange(4) + (j - 1) * 0.105,
            maxima[:, j],
            ls="none",
            marker=marker,
            color=color,
            ms=8,
        )
    ax.text(0.03, 0.94, "Shaded: first 382 km", transform=ax.transAxes, va="top", fontsize=9)
    ax.set(
        xlim=(0, km[-1] * 1.02),
        ylim=(-0.007, 0.21),
        xticks=(0, 760, 1500, 2250, 3000),
        xlabel="Height above ionosphere [km]",
        ylabel="Cumulative signed difference [V]",
        title="Where the old poloidal integral differed",
    )
    bx.set(
        xlim=(-0.4, 3.4),
        ylim=(0, 0.26),
        xticks=range(4),
        xticklabels=("Original", "Poloidal\nonly", "Toroidal\nonly", "Both"),
        xlabel="Source integrals changed in the solve",
        ylabel="Maximum absolute Faraday defect [V]",
        title="Independent 500 km circuits after re-solving",
    )
    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.grid(axis="y", alpha=0.24)
    fig.legend(
        [
            Line2D([], [], ls="none", color=c, marker=m, markersize=7)
            for c, m in zip(COLORS, MARKERS, strict=True)
        ],
        CIRCUITS,
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def footprint_scales(folder, output):
    """Show the actual FAC spectrum, not a nominal grid spacing."""
    a, _ = read_arrays(
        folder / "crossed-apex-footprint-scales-20261125.npz",
        {},
        keys=["degree_power", "total_power", "paths"],
    )
    share = 100 * a["degree_power"][-1].cumsum(axis=-1) / a["total_power"][-1, ..., None]
    degree = np.arange(share.shape[-1])
    # Nominal leg-0 widths that defined the circuits. Each shaded
    # range includes all locations of that width and both actual legs.
    families = [(100, [2, 3, 12, 13]), (250, [0, 1, 4, 10, 11]), (500, [5, 7, 8, 9])]
    np.testing.assert_array_equal(np.sort(np.concatenate([g for _, g in families])), a["paths"])
    fig, ax = plt.subplots(figsize=(7.5, 3.85), layout="constrained")
    for (width, ids), color, style in zip(families, COLORS, ("-", "--", "-."), strict=True):
        curves = share[np.isin(a["paths"], ids)].reshape(-1, len(degree))
        ax.fill_between(degree, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.15)
        ax.plot(
            degree, np.median(curves, axis=0), color=color, ls=style, lw=2.0, label=f"{width} km"
        )
    ax.axvline(96, color="0.45", lw=0.9)
    ax.set(
        xlim=(0, 208),
        ylim=(0, 102),
        xticks=(0, 48, 96, 144, 176, 208),
        xlabel="Geographic spherical-harmonic degree",
        ylabel="Captured FAC power [%]",
        title="What scales do the ionospheric footprints contain?",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(title="Nominal footprint width", loc="lower right", frameon=False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def crossed_space(measurement, output):
    """Compare both current refinements at fixed field degree."""
    a, m = read_arrays(measurement, {}, keys=["paths", "voltage_max_V"])
    assert m["cases"] == ["crossed-apex"]
    assert m["geographic_degrees"][-1] == 208 and m["solve_poloidal_degrees"][-1] == 96
    trials = np.array(m["current_trials"][1:])
    cells, orders = (np.unique(x) for x in trials.T)
    np.testing.assert_array_equal(trials, [(k, j) for k in cells for j in orders])
    paths = [2, 3, 11, 7]
    titles = [
        "100 km · first longitude",
        "100 km · second longitude",
        "250 km · shifted longitude",
        "500 km · remote longitude",
    ]
    grid = a["voltage_max_V"][0, -1, 1:, -1].reshape(len(cells), len(orders), -1)
    z = grid[..., [list(a["paths"]).index(i) for i in paths]]
    norm = LogNorm(vmin=z.min(), vmax=z.max())
    fig, axes = plt.subplots(
        2, 2, figsize=(7.7, 4.9), sharex=True, sharey=True, layout="constrained"
    )
    for ax, title, vals in zip(axes.flat, titles, z.transpose(2, 0, 1), strict=True):
        im = ax.imshow(vals, norm=norm, cmap="viridis", aspect="auto")
        ax.set(
            title=title,
            xticks=range(len(orders)),
            xticklabels=orders,
            yticks=range(len(cells)),
            yticklabels=cells,
        )
        ax.tick_params(length=0)
        for (i, j), val in np.ndenumerate(vals):
            ax.text(
                j,
                i,
                f"{val:.4g}",
                ha="center",
                va="center",
                color="white" if norm(val) < 0.52 else "black",
            )
    fig.supxlabel("Maximum order in apex longitude")
    fig.supylabel("Apex-height intervals")
    cbar = fig.colorbar(im, ax=axes, ticks=[0.01, 0.03, 0.1, 0.3, 1], format=ScalarFormatter())
    cbar.set_label("Maximum absolute Faraday defect [V]")
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def projected_circuits(folder, output):
    """Compare ribbon flux and projected work on the same drive."""
    v, vm = read_arrays(
        folder / "crossed-apex-precise-observations-20261125.npz",
        {},
        keys=["paths", "geographic_max_V"],
    )
    w, wm = read_arrays(
        folder / "crossed-apex-closed-test-projection-20261125.npz",
        {},
        keys=["paths", "projected_work_on_geographic_worst_V"],
    )
    assert vm["geometry_sha256"] == wm["geometry_sha256"]
    np.testing.assert_array_equal(v["paths"], w["paths"])
    wide = [(5, 500), (7, 500), (8, 500), (9, 500), (0, 250)]
    narrow = [(1, 250), (4, 250), (10, 250), (11, 250), (2, 100), (3, 100), (12, 100), (13, 100)]
    np.testing.assert_array_equal(sorted(i for i, _ in wide + narrow), v["paths"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained")
    for ax, series, title in zip(
        axes,
        (wide, narrow),
        ("Wide circuits and represented control", "Withheld narrower circuits"),
        strict=True,
    ):
        idx = [v["paths"].tolist().index(i) for i, _ in series]
        y = np.arange(len(idx))
        observed = v["geographic_max_V"][vm["rate_order"].index("accurate forward"), idx]
        projected = w["projected_work_on_geographic_worst_V"][idx]
        ax.hlines(y, projected, observed, color="0.55", lw=1.4)
        ax.scatter(
            observed,
            y,
            s=56,
            facecolors="none",
            edgecolors=COLORS[0],
            linewidths=1.6,
            label="Geographic ribbon flux rate",
            zorder=3,
        )
        ax.scatter(
            projected,
            y,
            s=23,
            color=COLORS[1],
            marker="D",
            label="− upper electric work on projected test",
            zorder=4,
        )
        labels = [f"{width} km · {i}" if i else "250 km · 0 (in trial)" for i, width in series]
        ax.set(yticks=y, yticklabels=labels, title=title, xlabel="Signed voltage [V]")
        ax.set_ylim(len(idx) - 0.55, -0.55)
        ax.axvline(0, color="0.4", lw=0.9)
        ax.grid(axis="x", alpha=0.2)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
    )
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def patch_placement(folder, output):
    """Distinguish FAC-grid placement from field convergence."""
    a, m = read_arrays(
        folder / "adjacent-apex-independent-switch-20261125.npz",
        {},
        keys=["paths", "closed_max_V", "angular_trial_max_V", "bands"],
    )
    assert m["geographic_degrees"][-1] == 208
    assert m["angular_trials"][:2] == ["half-grid offset 0", "half-grid offset 1"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.1, 3.9), layout="constrained")
    for ident, color, marker in zip((2, 3), COLORS[:2], MARKERS[:2], strict=True):
        i = list(a["paths"]).index(ident)
        placement = [
            a["closed_max_V"][-1, 0, -1, i],
            *a["angular_trial_max_V"][:2, i],
            a["closed_max_V"][-1, -1, -1, i],
        ]
        label = f"100 km · circuit {ident}"
        left.plot(np.arange(4), placement, color=color, marker=marker, ls="none", label=label)
        right.plot(a["bands"], a["closed_max_V"][:, -1, -1, i], color=color, marker=marker, lw=1.6)
    i = list(a["paths"]).index(0)
    right.plot(
        a["bands"],
        a["closed_max_V"][:, -1, -1, i],
        color=COLORS[2],
        marker="^",
        ls="--",
        label="250 km · represented control",
    )
    left.set(
        xticks=np.arange(4),
        xticklabels=["Parent", "Even half", "Odd half", "Full grid"],
        ylim=(0, 1.98),
        ylabel="Maximum closed-circuit defect [V]",
        xlabel="Added FAC meridians; fixed poloidal degree 96",
        title="Which FAC meridians are included?",
    )
    right.set(
        xticks=a["bands"],
        yscale="log",
        xlabel="Poloidal field degree; fixed 352 new currents",
        ylabel="Maximum closed-circuit defect [V]",
        title="Refining the field is a different test",
    )
    for ax in left, right:
        ax.grid(axis="y", alpha=0.22)
    handles, names = left.get_legend_handles_labels()
    h2, n2 = right.get_legend_handles_labels()
    fig.legend(handles + h2, names + n2, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def closed_voltage_scales(folder, output):
    """Compare signed Faraday work and projected footprint tests."""
    a, _ = read_arrays(folder / "complete-apex-voltage-diagnosis-20261125.npz", {})
    ids = a["paths"].tolist()
    np.testing.assert_array_equal(a["subdivisions"], [1, 2, 4])
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 4.0), layout="constrained")
    y = np.arange(len(ids))
    left.hlines(y, a["native_V"], a["geographic_V"], color="0.55", lw=1.5)
    left.scatter(
        a["geographic_V"],
        y,
        s=62,
        facecolors="none",
        edgecolors=COLORS[0],
        lw=1.6,
        label="Geographic ribbon",
    )
    left.scatter(
        a["native_V"], y, s=27, marker="D", color=COLORS[1], label="Native work", zorder=3
    )
    left.set(
        yticks=y,
        yticklabels=[f"{i} · {100 if i in (2, 3) else 250} km" for i in ids],
        ylim=(len(ids) - 0.5, -0.5),
        xlabel="Signed voltage [V]",
        ylabel="Circuit · footprint",
        title="Same magnetic rate, same physical drive",
    )
    left.axvline(0, color="0.45", lw=0.8)
    left.grid(axis="x", alpha=0.21)
    left.legend(loc="best", frameon=False, fontsize=9)
    for i, color, marker in zip((2, 3, 11), COLORS, MARKERS, strict=True):
        k = ids.index(i)
        v = np.r_[a["projected_within_order_V"][k], a["exact_within_order_V"][k]]
        right.plot(
            np.arange(4), v, ls="--", lw=1.4, marker=marker, color=color, label=f"Circuit {i}"
        )
    right.axhline(0, color="0.45", lw=0.8)
    right.set(
        xticks=range(4),
        xticklabels=["12 cells", "24 cells", "48 cells", "Actual\nlobe"],
        xlabel="Apex profile of the test current",
        ylabel="Signed voltage, orders 0–64 [V]",
        title="Change only the test footprint",
    )
    right.grid(axis="y", alpha=0.21)
    right.legend(loc="best", frameon=False, fontsize=9)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def bisected_apex(folder, output):
    """Compare closed-loop voltages before and after the re-solve."""
    a, _ = read_arrays(
        folder / "bisected-apex-complete-independent-switch-20261125.npz",
        {},
        keys=["paths", "bands", "orders", "cutoffs", "closed_max_V", "prior_parent_max_V"],
    )
    np.testing.assert_array_equal(a["orders"], [-1, 16, 32, 64])
    assert a["bands"][-1] == 96 and a["cutoffs"][-1] == 208
    paths = a["paths"].tolist()
    maximum = a["closed_max_V"][-1, :, -1]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.4), sharex=True, layout="constrained")
    old = [2, 3, 12, 13, 0, 1, 4, 10, 11, 5, 7, 8, 9]
    widths = [100] * 4 + [250] * 5 + [500] * 4
    old_labels = [
        f"{w} km · {i}" + (" (in trial)" if i == 0 else "")
        for w, i in zip(widths, old, strict=True)
    ]
    reserved = list(range(14, 20))
    labels = [
        f"{w} km · {direction}" for w in (100, 250, 500) for direction in ("height", "longitude")
    ]
    np.testing.assert_array_equal(sorted(old + reserved), paths)
    for ax, ids, ticks, title in (
        (axes[0], old, old_labels, "Previously measured circuits"),
        (axes[1], reserved, labels, "Reserved location · separation direction"),
    ):
        at = [paths.index(i) for i in ids]
        y = np.arange(len(at))
        before, after = maximum[0, at], maximum[-1, at]
        earlier = a["prior_parent_max_V"][-1, -1, at]
        ax.hlines(y, earlier, before, color="0.72", lw=1.2, ls="--")
        ax.hlines(y, before, after, color="0.68", lw=1.5)
        ax.scatter(
            earlier,
            y,
            s=56,
            facecolors="none",
            edgecolors="0.45",
            label="12 cells · earlier assembly",
        )
        ax.scatter(
            before, y, s=35, marker="^", color=COLORS[0], label="12 cells · field-first energy"
        )
        ax.scatter(
            after,
            y,
            s=29,
            marker="D",
            color=COLORS[1],
            label="24 cells · field-first energy",
            zorder=3,
        )
        ax.set(xscale="log", yticks=y, yticklabels=ticks, title=title, ylim=(len(ids) - 0.5, -0.5))
        ax.grid(axis="x", which="major", alpha=0.22)
    fig.supxlabel("Largest absolute closed-loop voltage over unit drives [V] · exact value zero")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False
    )
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def solved_field(folder, output):
    """Compare three magnetic observations of the same currents."""
    a, sm = read_arrays(folder / "bisected-apex-degree-matched-controls-20261125.npz", {})
    g, gm = read_arrays(
        folder / "bisected-apex-common-switch-0_3_7-20261125.npz",
        {},
        keys=["bands", "orders", "paths", "cutoffs", "closed_max_V"],
    )
    assert sm["solution_sha256"] in gm["provenance"].values()
    assert sm["fixed_observer_degree"] == 96 and g["cutoffs"][-1] == 208
    for key in ("bands", "orders"):
        np.testing.assert_array_equal(a[key], g[key])
    degree = a["bands"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, path, title in zip(
        axes, (0, 3), ("Represented · 250 km", "Withheld · 100 km"), strict=True
    ):
        j = a["paths"].tolist().index(path)
        k = g["paths"].tolist().index(path)
        series = (
            a["solved_max_V"][:, -1, j],
            a["fixed_observer_max_V"][:, -1, j],
            g["closed_max_V"][:, -1, -1, k],
        )
        for v, color, marker, style, label in zip(
            series,
            COLORS,
            MARKERS,
            ("-", "--", "-."),
            ("Work at solved degree", "Work at fixed degree 96", "Geographic flux at degree 208"),
            strict=True,
        ):
            ax.plot(degree, v, ls=style, marker=marker, color=color, ms=6, lw=1.7, label=label)
        ax.set(yscale="log", xticks=degree, title=title, xlabel="Solved poloidal harmonic degree")
        ax.grid(axis="y", which="major", alpha=0.23)
    axes[0].set(ylabel="Maximum closed-circuit defect [V]", yticks=10.0 ** np.arange(-9, 3, 2))
    axes[1].set(yticks=[0.03, 0.1, 0.3, 1.0], yticklabels=["0.03", "0.1", "0.3", "1"])
    axes[0].text(0.03, 0.12, "Matched work < 8 nV", transform=axes[0].transAxes, fontsize=9)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False
    )
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def current_and_poloidal_degree(solution, circuits, output, sizes):
    """Compare free current spaces at the same field degrees."""
    a, sm = read_arrays(solution, {}, keys=["cases"])
    v, vm = read_arrays(circuits, {}, keys=["fixed_drive_V", "cases"])
    assert vm["step_sha256"] == sm["sha256"]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.6), layout="constrained", sharey=True)
    for ax, case, title in zip(
        axes,
        ([3, 208, 384], [0, 208, 208], [7, 208, 208]),
        ("100 km · remote", "250 km · control", "500 km · remote"),
        strict=True,
    ):
        j = v["cases"].tolist().index(case)
        for size, style, color in zip(sizes, ("o--", "s-"), COLORS[:2], strict=True):
            choose = a["cases"][:, 1] == size
            degree = a["cases"][choose, 0]
            if not len(degree) or np.any(np.diff(degree) <= 0):
                raise ValueError("Use increasing field degrees for each requested current space.")
            ax.plot(
                degree,
                1000 * v["fixed_drive_V"][choose, j],
                style,
                color=color,
                label=f"{size} current patterns",
                lw=1.8,
                ms=4,
            )
        ax.axhline(0, lw=1, color="0.35")
        ax.set(title=title, xticks=degree)
        ax.grid(axis="y", alpha=0.2)
    fig.supxlabel("Poloidal harmonic degree in the solve", fontsize=10)
    axes[0].set_ylabel("Signed Faraday residual [mV]")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncols=2
    )
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def fac_source_split(attribution, original_circuits, raw_circuits, output):
    """Show the equal-size re-solves and the raw FAC field split."""
    a, am = read_arrays(attribution, {}, keys=["cases", "fixed_drive", "fixed_drive_V"])
    b, _ = read_arrays(original_circuits, {}, keys=["cases", "fixed_drive", "fixed_drive_V"])
    c, cm = read_arrays(raw_circuits, {}, keys=["cases", "fixed_drive", "fixed_drive_V"])
    assert am["step_sha256"] == cm["step_sha256"]
    for v in (b, c):
        np.testing.assert_array_equal(v["cases"], a["cases"])
        np.testing.assert_array_equal(v["fixed_drive"], a["fixed_drive"])
    ix = [a["cases"].tolist().index(v) for v in ([3, 208, 384], [0, 208, 208], [7, 208, 208])]
    total, broad, fine = a["fixed_drive_V"][:, ix] * 1000
    np.testing.assert_allclose(total, broad + fine)
    y = np.arange(len(ix))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.2, 4.0), sharex=True, sharey=True, layout="constrained"
    )
    for dy, row, name, color, marker in (
        (-0.18, b["fixed_drive_V"][0], "87: baseline", "0.38", "o"),
        (0, b["fixed_drive_V"][-1], "90: original-current responses", COLORS[0], "s"),
        (0.18, c["fixed_drive_V"][-1], "90: raw fine FACs", COLORS[1], "^"),
    ):
        left.scatter(1000 * row[ix], y + dy, color=color, marker=marker, label=name, s=34)
    right.barh(y - 0.14, broad, height=0.24, color=COLORS[0], label="Broad current")
    right.barh(y + 0.14, fine, height=0.24, color=COLORS[2], label="Fine remainder")
    right.scatter(total, y, marker="D", color=COLORS[1], s=27, zorder=3, label="Their sum")
    left.set(title="Complete re-solved field", ylabel="Circuit footprint")
    right.set(title="Direct field of the three raw FACs")
    for ax in (left, right):
        ax.axvline(0, color="0.3", lw=0.9, zorder=0)
        ax.set(yticks=y, yticklabels=["100 km", "250 km", "500 km"], ylim=(2.5, -0.5))
        ax.grid(axis="x", alpha=0.17)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=9)
        ax.set_xlabel("Signed voltage [mV]")
    fig.savefig(output, dpi=165)
    plt.close(fig)


def longitude_survey(survey, output, sizes, fac_survey=None):
    """Compare only the eight geometry-selected ribbons."""
    keys = ["apex_longitude_rad", "fixed_drive", "fixed_drive_V", "normalized_drive_span_max_V"]
    a, am = read_arrays(survey, {}, keys=keys)
    series = [
        (a, 0, f"{sizes[0]} currents", "0.42", "o"),
        (a, -1, f"{sizes[1]} currents", COLORS[0], "s"),
    ]
    if fac_survey is not None:
        b, bm = read_arrays(fac_survey, {}, keys=keys)
        assert am["footprints_sha256"] == bm["footprints_sha256"]
        for k in keys[:2]:
            np.testing.assert_array_equal(a[k], b[k])
        for k in keys[2:]:
            np.testing.assert_allclose(a[k][:, 0], b[k][:, 0], rtol=0, atol=2e-9)
        series[1] = (a, -1, f"{sizes[1]}: induced current responses", COLORS[0], "s")
        series.append((b, -1, f"{sizes[1]}: finer FACs", COLORS[1], "^"))
    # Row zero is the familiar control, not an independent longitude.
    angles = np.rad2deg(a["apex_longitude_rad"][1:])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 4.2), sharey=True, layout="constrained")
    for panel, key in ((ax, "fixed_drive_V"), (bx, "normalized_drive_span_max_V")):
        V = 1000 * np.stack([v[key][1:, i] for v, i, *_ in series])
        panel.hlines(angles, V.min(0), V.max(0), color="0.78", lw=1)
        for values, (_, _, label, color, marker) in zip(V, series, strict=True):
            panel.scatter(values, angles, color=color, marker=marker, s=32, label=label, zorder=3)
        panel.grid(axis="x", alpha=0.2)
    ax.axvline(0, color="0.35", lw=1)
    ax.set(
        yticks=angles,
        yticklabels=[f"{v:g}°" for v in angles],
        ylabel="Traced apex longitude",
        title="Fixed upper drive",
        xlabel="Signed residual [mV]",
    )
    ax.invert_yaxis()
    bx.set(
        xscale="log", title="Worst unit drive in the tested span", xlabel="Absolute residual [mV]"
    )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="outside upper center",
        ncols=len(series),
        frameon=False,
    )
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def crossed_fields(folder, output):
    """Show a field change separately from a new current rate."""
    from closed_switch_work import unit_drive_operator
    from scipy.linalg import cholesky

    a, m = read_arrays(
        folder / "bisected-apex-crossed-circuit-fields-20261126.npz",
        {},
        keys=["work_by_field_and_solved_degree_V", "paths", "bands"],
    )
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        {},
        keys=["physical_drive_gram"],
    )
    assert m["geometry_sha256"] == gm["geometry_sha256"]
    degree = a["bands"].tolist()
    i, j = degree.index(60), degree.index(72)
    circuit = a["paths"].tolist().index(10)
    V = unit_drive_operator(
        a["work_by_field_and_solved_degree_V"][:, :, -1, circuit],
        cholesky(g["physical_drive_gram"], lower=True),
    )
    drive = V[j, j] - V[i, i]
    signed = 1000 * (V @ (drive / np.linalg.norm(drive)))
    fig, ax = plt.subplots(figsize=(6.3, 4.7), layout="constrained")
    image = ax.imshow(signed, origin="lower", cmap="viridis", vmin=-20, vmax=200)
    for row, col in np.ndindex(signed.shape):
        v = signed[row, col]
        ax.text(
            col, row, f"{v:.1f}", ha="center", va="center", color="white" if v < 95 else "black"
        )
        if row == col:
            ax.add_patch(
                Rectangle((col - 0.47, row - 0.47), 0.94, 0.94, fill=False, ec="white", lw=1.8)
            )
    ax.set(
        xlabel="Degree used to solve the current rate",
        ylabel="Degree used to measure its poloidal field",
        xticks=range(len(degree)),
        xticklabels=degree,
        yticks=range(len(degree)),
        yticklabels=degree,
        title="250 km circuit 10 · one fixed upper drive\nOutlined cells use each solve’s own field",
    )
    fig.colorbar(image, ax=ax, label="Signed total circuit voltage [mV]", shrink=0.85)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def matched_longitude(folder, output, solution=None):
    """Separate a fixed-rate field change from an actual re-solve."""

    def packet(stem, keys):
        return read_arrays(folder / (stem + ".npz"), {}, keys=keys)

    old, om = packet("bisected-apex-solved-field-circuits-20261125", ["paths", "solved_work_V"])
    t64, tm = packet(
        "bisected-apex-solved-field-circuits-toroidal-20261125", ["paths", "voltage_V"]
    )
    t80, fm = packet(
        "bisected-apex-medium-shell-m80-action-20261126",
        ["paths", "drive_paths", "drive", "observed_V"],
    )
    missing, mm = packet(
        "bisected-apex-m80-undriven-equations-20261126",
        ["drive", "drive_paths", "profile", "signed_order", "total_V"],
    )
    assert (
        om["solution_sha256"]
        == tm["solution_sha256"]
        == fm["solution_sha256"]
        == mm["solution_sha256"]
    )
    np.testing.assert_array_equal(t80["drive"], missing["drive"])
    paths, drive = t80["drive_paths"], t80["drive"]
    np.testing.assert_array_equal(paths, missing["drive_paths"])

    def on_own_drive(v, circuits):
        # A different fixed physical drive belongs to each circuit.
        return v[[list(circuits).index(i) for i in paths], np.arange(len(paths))]

    baseline = on_own_drive(old["solved_work_V"][-1, -1] @ drive, old["paths"])
    low = on_own_drive(t64["voltage_V"][-1, -1] @ drive, t64["paths"])
    high = on_own_drive(t80["observed_V"], t80["paths"])
    stages = ["Field 64\nold rate", "Field 80\nold rate"]
    volts = [baseline, baseline + high - low]
    if solution is not None:
        s, sm = read_arrays(
            solution, {}, keys=["native_V", "paths", "current_orders", "diagnostic_drives"]
        )
        assert sm["baseline_sha256"] == fm["solution_sha256"]
        np.testing.assert_array_equal(s["diagnostic_drives"], drive)
        for order, rate_field in zip(s["current_orders"], s["native_V"], strict=True):
            stages.append(f"Field 80\nsolve {order}")
            volts.append(on_own_drive(rate_field @ drive, s["paths"]))
    # Combine sine and cosine as a phase amplitude; take the maximum
    # across apex profiles, never across unrelated physical drives.
    signed = missing["signed_order"]
    orders = np.unique(abs(signed))
    amplitude = []
    for m in orders:
        pos, neg = signed == m, signed == -m
        np.testing.assert_array_equal(missing["profile"][pos], missing["profile"][neg])
        amplitude.append(
            np.max(np.hypot(missing["total_V"][pos], missing["total_V"][neg]), axis=0)
        )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 4.0), layout="constrained")
    for k, (path, color, marker) in enumerate(zip(paths, COLORS, MARKERS, strict=True)):
        ax.plot(
            stages,
            1000 * np.asarray(volts)[:, k],
            marker=marker,
            color=color,
            label=f"Circuit {path}",
        )
        bx.plot(orders, 1000 * np.asarray(amplitude)[:, k], marker=marker, color=color, ms=4)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set(
        title="Total magnetic voltage · 250 km circuits",
        ylabel="Signed circuit voltage [mV]",
        xlabel="Toroidal field and current-rate choice",
    )
    bx.set(
        title="Missing current equations · old rates",
        xlabel="Longitude order of the physical FAC",
        ylabel="Largest phase amplitude [mV]",
        xticks=[65, 68, 72, 76, 80],
        ylim=(0, None),
    )
    for a in (ax, bx):
        a.grid(axis="y", alpha=0.22)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def inner_fac(measurement, output):
    """Show the radial error and the remaining narrow-ribbon defect."""
    a, m = read_arrays(measurement, {})
    rules = a["rules"].tolist()
    select = [
        rules.index(rule) for rule in ([8, 0, 192], [12, 0, 192], [16, 0, 192], m["final_rule"])
    ]
    np.testing.assert_array_equal(a["paths"], [0, 3, 7])
    values = 1000 * a["max_V"][select, -1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 3.8), layout="constrained")
    for j, (color, marker, label) in enumerate(
        zip(
            COLORS, MARKERS, ["Represented control", "100 km ribbon", "500 km ribbon"], strict=True
        )
    ):
        ax.plot(range(3), values[:3, j], color=color, marker=marker, label=label)
        ax.plot(3, values[3, j], color=color, marker=marker, markerfacecolor="none")
        ax.annotate(
            f"{values[3, j]:.2f}",
            (3, values[3, j]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set(
        title="Refine one lower radial interval",
        xlabel="Samples on the interval",
        ylabel="Largest loop defect over 81 drives [mV]",
        xticks=range(4),
        xticklabels=["8", "12", "16", "8, split"],
        xlim=(-0.2, 3.8),
        ylim=(0, 135),
    )
    ax.legend(loc="center", bbox_to_anchor=(0.48, 0.58), frameon=False)
    parts = 1000 * a["final_parts_V"][a["paths"].tolist().index(3)]
    bars = bx.barh(range(3), parts, color=["#788791", COLORS[0], COLORS[1]])
    bx.bar_label(bars, fmt="%.2f", padding=5)
    bx.set(
        title="100 km ribbon · one fixed drive",
        xlabel="Signed contribution [mV]",
        yticks=range(3),
        yticklabels=["Solved field", "Poloidal difference", "Toroidal difference"],
        xlim=(0, 120),
    )
    bx.invert_yaxis()
    for axis, grid in ((ax, "y"), (bx, "x")):
        axis.grid(axis=grid, alpha=0.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def cap_source_work(folder, output):
    """Separate source integration and angular cutoff on one drive."""

    def read(stem):
        return read_arrays(folder / f"bisected-apex-T-{stem}-20261126.npz", {})

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained")
    samples = []
    for name, control in (
        ("resolved-shells", "source-resolved-shells"),
        ("shell63", "families-shell63"),
    ):
        a, am = read(f"shared-band-{control}")
        b, bm = read(f"shared-band-source-finer-{name}")
        assert (
            am["solution_sha256"] == bm["solution_sha256"] and am["endpoints"] == bm["endpoints"]
        )
        np.testing.assert_array_equal(a["drive"], b["drive"])
        np.testing.assert_array_equal(a["radii"], b["radii"])
        j = a["paths"].tolist().index(3)
        k = a["drive_paths"].tolist().index(3)
        original = a["geographic_V"][..., j, k] - a["joined_band_V"][..., j, k]
        fine = b["geographic_V"][..., j, k] - b["joined_band_V"][..., j, k]
        samples.extend(
            zip(a["radii"], 1000 * abs(original[:, -1]), 1000 * abs(fine[:, -1]), strict=True)
        )
        if name == "shell63":
            shell, _ = read("shell63-reciprocity")
            i = shell["shells"].item()
            assert shell["radii"][i] == a["radii"].item()
            scale = 1000 * shell["weights"][i]
            cutoff = a["joined_band_V"][..., j, k] - a["full_V"][:, None, j, k]
            pos = np.arange(len(a["cutoffs"]))
            for offset, arr, color, label in zip(
                (-0.24, 0, 0.24),
                (cutoff, original, fine),
                (COLORS[0], COLORS[1], COLORS[2]),
                ("Footprint cutoff", "Shared band: original", "Shared band: refined"),
                strict=True,
            ):
                bx.bar(pos + offset, scale * arr[0], 0.22, color=color, label=label)
            bx.set(xticks=pos, xticklabels=a["cutoffs"])
    r, old, refined = np.array(sorted(samples)).T
    ax.vlines(r, refined, old, color="0.78", lw=1.1)
    ax.scatter(r, old, color=COLORS[1], marker="s", label="Original source integration", zorder=3)
    ax.scatter(
        r, refined, color=COLORS[2], marker="o", label="Refined source integration", zorder=3
    )
    ax.set(
        yscale="log",
        xticks=r,
        xticklabels=["1.08", "1.241", "1.35", "1.45"],
        xlabel="Shell radius / reference radius",
        ylabel="Absolute difference [mV per unit radius]",
        title="Same angular band · degree 208",
    )
    bx.axhline(0, lw=0.8, color="0.38")
    bx.set(
        xlabel="Geographic harmonic cutoff",
        ylabel="Signed shell contribution [mV]",
        title="Reference shell · 100 km circuit",
    )
    for axis in (ax, bx):
        axis.legend(frameon=False, fontsize=8.5)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def resolved_circuits(folder, output):
    """Distinguish current-space convergence from a field cutoff."""
    c, cm = read_arrays(
        folder / "bisected-apex-signed-spectral-budget-4_10_11_16_18-20261126.npz", {}
    )
    s, sm = read_arrays(
        folder / "bisected-apex-T-ring-source-through384-resolved-shells-20261126.npz", {}
    )
    assert sm["solution_sha256"] == cm["solution_sha256"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 4.25), layout="constrained")
    for path, color, marker in zip(
        (4, 10, 11, 16), (*COLORS, "0.33"), (*MARKERS, "D"), strict=True
    ):
        j = c["paths"].tolist().index(path)
        ax.plot(
            c["current_orders"],
            1e3 * c["max_V"][-1, :, -1, j],
            color=color,
            marker=marker,
            ls="--" if path == 16 else "-",
            label=f"Circuit {path}",
        )
    ax.set(
        xticks=c["current_orders"],
        ylim=(0, None),
        xlabel="Maximum FAC longitude order",
        ylabel="Worst Faraday residual [mV]",
        title="250 km circuits · independent flux",
    )
    ax.legend(frameon=False, fontsize=9, ncols=2)
    j, k = s["paths"].tolist().index(3), s["drive_paths"].tolist().index(3)
    difference = 1e3 * (s["geographic_V"][-1, :, :, j, k] - s["full_V"][:, None, j, k])
    for r, y, color, marker in zip(
        s["radii"],
        difference,
        ("#34215f", "#5756a5", "#24677e", "#627783"),
        ("o", "s", "^", "D"),
        strict=True,
    ):
        bx.plot(s["cutoffs"], abs(y), color=color, marker=marker, label=f"r/Rₑ = {r:.2f}")
    bx.set(
        xticks=s["cutoffs"],
        yscale="log",
        xlabel="Geographic degree in the observer",
        ylabel="|Toroidal difference| [mV per unit r/Rₑ]",
        title="100 km circuit · fixed current and drive",
    )
    bx.legend(frameon=False, fontsize=9, loc="upper right", ncols=2)
    for axis in (ax, bx):
        axis.grid(axis="y", alpha=0.20)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def compact_field_switch(folder, output):
    """Compare physical Faraday and Ampère after changing the field."""

    def packet(stem, keys):
        return read_arrays(folder / f"bisected-apex-{stem}-20261126.npz", {}, keys=keys)

    paths = (0, 3, 4, 10, 11, 16, 7, 18)
    fig, (ax, bx) = plt.subplots(
        1, 2, width_ratios=(1.45, 1), figsize=(10.6, 4.0), layout="constrained"
    )
    for prefix, actual, independent, step, marker, fill, label in (
        (
            "refined-observer-replay",
            "compact-field-old-rates-ampere",
            "matched-enclosures-128-m96",
            -0.10,
            "s",
            "none",
            "Original solve",
        ),
        (
            "compact-incremental-independent",
            "compact-incremental-actual-currents",
            "compact-incremental-independent-currents",
            0.10,
            "o",
            COLORS[0],
            "Enriched solve",
        ),
    ):
        rows = {}
        hashes = []
        for q, tag in ((12, "0_3_7"), (8, "4_10_11_16_18")):
            a, m = packet(
                f"{prefix}-q{q}-{tag}", ["paths", "geographic_max_V", "cutoffs", "current_orders"]
            )
            assert a["cutoffs"][-1] == 208 and a["current_orders"][-1] == 80
            hashes.append(m["solution_sha256"])
            rows.update(zip(a["paths"], 1000 * a["geographic_max_V"][-1, -1], strict=True))
        ax.plot(
            np.arange(len(paths)) + step,
            [rows[i] for i in paths],
            ls="none",
            marker=marker,
            color=COLORS[0],
            mfc=fill,
            ms=7,
            label=label,
        )

        current = []
        for name in (actual, independent):
            a, m = packet(name, ["relative_to_region_enclosed", "current_orders"])
            assert a["current_orders"][-1] == 80
            current.extend(
                100 * a["relative_to_region_enclosed"][:, -1, m["regions"].index("closed")]
            )
            hashes.append(m["solution_sha256"])
        assert len(current) == 3 and len(set(hashes)) == 1
        bx.plot(
            np.arange(3) + step, current, ls="none", marker=marker, color=COLORS[0], mfc=fill, ms=7
        )
    ax.set(
        title="Lower Faraday · geographic degree 208",
        ylabel="Maximum loop defect [mV, log scale]",
        xlabel="Circuit ID and footprint (km)",
        xticks=np.arange(len(paths)),
        xticklabels=[
            "0*\n250",
            "3\n100",
            "4\n250",
            "10\n250",
            "11\n250",
            "16\n250",
            "7\n500",
            "18\n500",
        ],
        yscale="log",
        xlim=(-0.55, len(paths) - 0.45),
    )
    bx.set(
        title="Ampère · wholly closed patches",
        ylabel="Relative current defect [%]",
        xlabel="Field used for the circulation",
        xticks=np.arange(3),
        xticklabels=[
            "48 panels\noriginal",
            "48 panels\n+ local fields",
            "128 panels\nindependent",
        ],
        ylim=(0, None),
        xlim=(-0.5, 2.5),
    )
    for axis in (ax, bx):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def radial_field_error(folder, output):
    """Locate the squared field error on three fixed drives."""
    p, pm = read_arrays(
        folder / "bisected-apex-direct-radial-Green-fields-20261126.npz",
        {},
        keys=[
            "field_error_by_degree_and_interval",
            "volume_work_by_degree_and_interval",
            "degrees",
            "radial_edges",
        ],
    )
    _, meta = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", {}, keys=[]
    )
    assert pm["geometry_sha256"] == meta["geometry_sha256"]
    height = (
        (p["radial_edges"] - p["radial_edges"][0]) * meta["units"]["reference_radius_m"] / 1000
    )
    gap = np.trace(p["field_error_by_degree_and_interval"], axis1=-2, axis2=-1)
    total = np.trace(p["volume_work_by_degree_and_interval"], axis1=-2, axis2=-1).sum()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 3.85), layout="constrained")
    for i, (panels, line) in enumerate(((14, "--"), (28, "-"))):
        by_height = gap[:, i].sum(0)
        share = 100 * np.r_[0, np.cumsum(by_height)] / by_height.sum()
        ax.plot(height, share, line, color=COLORS[i], label=f"{panels} radial panels")
        bx.semilogy(p["degrees"], 100 * gap[:, i].sum(1) / total, line, color=COLORS[i])
        if i == 1:
            ax.plot(height[1], share[1], "o", color=COLORS[i])
            ax.annotate(
                f"{share[1]:.1f}% below {height[1]:.0f} km",
                (height[1], share[1]),
                xytext=(16, -7),
                textcoords="offset points",
                fontsize=9,
            )
    ax.set(
        xlabel="Height above ionospheric sheet (km)",
        ylabel="Cumulative share of missing work (%)",
        title="Where the unresolved field lies",
        ylim=(0, 104),
        xlim=(0, height[-1]),
    )
    bx.set(
        xlabel="Geographic spherical-harmonic degree",
        ylabel="Missing work / total Green work (%)",
        title="Contribution from each degree",
        xlim=(1, p["degrees"][-1]),
    )
    ax.legend(loc="lower right", frameon=False)
    for axis in (ax, bx):
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)


def fixed_drive_fields(folder, output):
    """Compare finite-circuit voltages and local current errors."""
    hi, hm = read_arrays(folder / "bisected-apex-Green-corrected-C3-highbands-20261126.npz", {})
    amp, am = read_arrays(
        folder / "bisected-apex-Green-first-native-and-refined-currents-20261126.npz", {}
    )
    assert hm["candidate_sha256"] == am["candidate_sha256"]
    np.testing.assert_array_equal(hi["drives"], amp["drives"])
    np.testing.assert_array_equal(hi["paths"], [3])
    V = 1e3 * hi["fixed_drive_V"][:, :, 0]

    closed = [
        i for i, p in enumerate(am["contours"]) if p["edge_order"] == 8 and p["apex"][1] <= 1.5
    ]
    current = (amp["volume_current"] + amp["sheet_current"])[1, closed]
    defect = 100 * abs(amp["circulation"][:, 1][:, closed] - current).max(1) / abs(current).max(0)
    actual = am["enclosure_fields"].index("base trial plus compact FAC fields")
    rules = amp["rules"][:, :2].tolist()
    compare = [
        actual,
        *[rules.index([k, m]) for k, m in ((64, 96), (96, 88), (112, 88), (128, 88), (128, 96))],
    ]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.35), layout="constrained")
    for j, (color, marker) in enumerate(zip(COLORS, MARKERS, strict=True)):
        ax.plot(hi["toroidal_cutoffs"], V[0, :, j], color=color, ls="--", alpha=0.7, lw=1.3)
        ax.plot(hi["toroidal_cutoffs"], V[1, :, j], color=color, marker=marker, lw=1.8)
        bx.plot(range(len(compare)), defect[compare, j], color=color, marker=marker, lw=1.8)
    ax.axhline(0, color="0.35", lw=0.8, zorder=0)
    ax.set(
        title="100 km Faraday circuit",
        xlabel="Toroidal observer degree (poloidal fixed at 208)",
        ylabel="Signed loop voltage [mV]",
        xticks=hi["toroidal_cutoffs"],
    )
    ax.legend(
        handles=[
            Line2D([], [], color="0.35", ls="--", label="Original rates"),
            Line2D([], [], color="0.35", label="Corrected rates"),
        ],
        frameon=False,
        fontsize=9,
    )
    bx.set(
        title="Ampère test on the corrected currents",
        xlabel="Meridional panels / longitude order",
        ylabel="Closed-patch current defect [%]",
        yscale="log",
        xticks=range(len(compare)),
        xticklabels=["48\nactual¹", "64\n96", "96\n88", "112\n88", "128\n88", "128\n96"],
    )
    bx.set_yticks([0.5, 1, 2, 5, 10, 20], labels=["0.5", "1", "2", "5", "10", "20"])
    bx.text(
        0.98,
        0.96,
        "¹ Order 80 + five compact fields to 140",
        transform=bx.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="0.3",
    )
    for axis in (ax, bx):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    fig.legend(
        [Line2D([], [], color=c, marker=m) for c, m in zip(COLORS, MARKERS, strict=True)],
        ["Drive 1", "Drive 2", "Drive 3"],
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)


def held_out_voltage_budget(folder, output):
    """Show the refinement reversal and same-drive voltage terms."""
    first, fm = read_arrays(
        folder / "bisected-apex-Green-corrected-C3-drive-subspace-20261126.npz", {}
    )
    second, sm = read_arrays(
        folder / "bisected-apex-Green-second-C3-drive-subspace-20261126.npz", {}
    )
    budget, bm = read_arrays(
        folder / "bisected-apex-Green-second-held-out-test-work-20261126.npz", {}
    )
    assert (
        fm["solution_sha256"] == sm["solution_sha256"]
        and sm["candidate_sha256"] == bm["candidate_sha256"]
    )
    for z in (first, second):
        np.testing.assert_array_equal(z["paths"], [3])
        np.testing.assert_array_equal(z["toroidal_cutoffs"], budget["toroidal_cutoffs"])
        np.testing.assert_array_equal(z["drives"], budget["drives"])
    np.testing.assert_allclose(first["span_operator_norm_V"][0], second["span_operator_norm_V"][0])
    before, after_one = 1e3 * first["span_operator_norm_V"][:, :, 0]
    after_two = 1e3 * second["span_operator_norm_V"][1, :, 0]
    terms = 1e3 * budget["maximizing_terms_V"][:, 0]
    np.testing.assert_allclose(terms.sum(1), after_two)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    for j, (degree, color, marker) in enumerate(((208, COLORS[0], "o"), (384, COLORS[1], "s"))):
        i = budget["toroidal_cutoffs"].tolist().index(degree)
        v = [before[i], after_one[i], after_two[i]]
        ax.plot(range(3), v, color=color, marker=marker, lw=2, label=f"Degree {degree}")
        ax.annotate(
            f"{v[-1]:.2f}",
            (2, v[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
        vals = np.r_[terms[i], after_two[i]]
        bars = bx.bar(np.arange(4) + (j - 0.5) * 0.37, vals, width=0.34, color=color)
        bx.bar_label(bars, labels=[f"{v:+.1f}" for v in vals], padding=3, fontsize=8)
    ax.set(
        title="100 km loop: maximum over the drive span",
        xlabel="Magnetic-work corrections",
        ylabel="Maximum absolute voltage [mV]",
        xticks=range(3),
        xlim=(-0.15, 2.4),
        ylim=(0, 32),
    )
    ax.legend(title="Toroidal observer", loc="lower left", frameon=False, fontsize=9)
    bx.set(
        title="Second correction: where the voltage comes from",
        ylabel="Signed voltage [mV]",
        xticks=range(4),
        xticklabels=["Solved\nfield", "Poloidal\nchange", "Toroidal\nchange", "Total"],
        ylim=(-25, 38),
    )
    for axis in (ax, bx):
        axis.axhline(0, color="0.35", lw=0.9)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)


def source_shape_budget(packet, output):
    """Contrast source-density error with signed magnetic work."""
    s, _ = read_arrays(packet, {})
    terms = 1000 * s["signed_poloidal_toroidal_V"]
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1, 1.8]}, layout="constrained"
    )
    positions = np.arange(2)
    density = 100 * np.array([s["apex_source_error"], s["angular_source_error"]])
    bars = ax.bar(positions, density, width=0.52, color=COLORS[0])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(
        xticks=positions,
        xticklabels=["Apex radius", "Longitude"],
        ylabel="Relative density error (%)",
        ylim=(0, 72),
        title="Current density, 24 cells / order 80",
    )
    values = np.column_stack((terms[1:3], terms[1:3].sum(1)))
    for i, label in enumerate(("Poloidal", "Toroidal", "Total")):
        bars = bx.bar(
            positions + (i - 1) * 0.21, values[:, i], width=0.19, label=label, color=COLORS[i]
        )
        if i == 2:
            bx.bar_label(bars, labels=[f"{v:+.2f}" for v in values[:, i]], padding=3)
    bx.axhline(0, color="0.4", lw=0.8)
    bx.set(
        xticks=positions,
        xticklabels=["Restore apex profile", "Restore longitude tail"],
        ylabel="Change in loop voltage (mV)",
        ylim=(-38, 61),
        title="Magnetic work on the same switch rates",
    )
    bx.legend(ncol=3, frameon=False, loc="upper right", fontsize=8)
    fig.suptitle("100 km closed circuit · fixed drive and magnetic field", fontsize=13)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def compensated_switch(folder, output):
    """Show absolute loop voltages and the signed change separately."""
    earlier, em = read_arrays(
        folder
        / "bisected-apex-Green-fine-directions-C3-geographic-equilibrated-comparison-20261126.npz",
        {},
    )
    obs, om = read_arrays(
        folder / "bisected-apex-Green-compensated-independent-circuits-20261126.npz", {}
    )
    corrected, rm = read_arrays(
        folder / "bisected-apex-Green-global-residual-circuits-20261126.npz", {}
    )
    check, cm = read_arrays(
        folder / "bisected-apex-Green-compensated-all-current-equations-20261126.npz",
        {},
        keys=["signed_change_terms_V", "fixed_drive"],
    )
    latest, lm = read_arrays(
        folder / "bisected-apex-Green-global-residual-all-current-equations-20261126.npz",
        {},
        keys=["signed_change_terms_V", "fixed_drive"],
    )
    assert (
        om["step_sha256"] == cm["step_sha256"] and em["solution_sha256"] == om["solution_sha256"]
    )
    fixed = obs["fixed_drive"]
    np.testing.assert_array_equal(fixed, earlier["degree384_drive"])
    np.testing.assert_array_equal(fixed, check["fixed_drive"])
    np.testing.assert_array_equal(fixed, latest["fixed_drive"])
    assert lm["step_sha256"] == rm["step_sha256"]
    np.testing.assert_array_equal(fixed, corrected["fixed_drive"])
    np.testing.assert_array_equal(corrected["paths"], obs["paths"])
    np.testing.assert_array_equal(
        corrected["high_fixed_drive_V"][1], obs["high_fixed_drive_V"][-1]
    )
    assert rm["solution_sha256"] == om["solution_sha256"]
    j = obs["paths"].tolist().index(3)
    geographic = 1e3 * np.array(
        [
            obs["high_fixed_drive_V"][0, -1],
            earlier["fixed_drive_V"][-1, -1],
            obs["high_fixed_drive_V"][-1, -1],
            corrected["high_fixed_drive_V"][-1, -1],
        ]
    )
    native = 1e3 * np.array(
        [
            obs["native_fixed_drive_V"][0, j],
            earlier["native_fixed_drive_V"][-1],
            obs["native_fixed_drive_V"][-1, j],
            corrected["native_fixed_drive_V"][-1, j],
        ]
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained")
    ax.bar(
        range(len(geographic)),
        geographic,
        width=0.54,
        color=COLORS[0],
        label="Independent P208/T384",
    )
    ax.plot(
        range(len(native)),
        native,
        linestyle="none",
        marker="_",
        color="black",
        ms=17,
        mew=1.8,
        label="Field used in solve",
    )
    for i, v in enumerate(geographic):
        ax.annotate(f"{v:,.1f}", (i, v), xytext=(0, 6), textcoords="offset points", ha="center")
    ax.set(
        title="Held-out 100 km loop",
        ylabel="Signed voltage (mV)",
        xticks=range(len(native)),
        xticklabels=["Original", "Six\npatterns", "Twelve\npatterns", "Fifteen\npatterns"],
        ylim=(0, 1520),
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    for packet, index, offset, color, label in (
        (check, 2, -0.17, "0.65", "Twelve patterns"),
        (latest, 3, 0.17, COLORS[0], "Fifteen patterns"),
    ):
        terms = 1e3 * packet["signed_change_terms_V"][-1] @ fixed
        values = np.r_[terms, native[index] - native[0]]
        bars = bx.barh(np.arange(4) + offset, values, color=color, height=0.30, label=label)
        bx.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=4, fontsize=8)
    bx.axvline(0, color="0.45", lw=0.8)
    bx.set(
        title="Change from original, field used in solve",
        xlabel="Signed voltage change (mV)",
        yticks=range(4),
        yticklabels=[
            "Old equation\nimbalance",
            "Old adjoint\nremainder",
            "Finer FAC\nterm",
            "Observed\nchange",
        ],
        xlim=(-100, 500),
    )
    bx.invert_yaxis()
    bx.legend(loc="center right", frameon=False, fontsize=8)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Same imposed drive, unchanged boundary laws · Faraday target: 0 mV", fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def separated_switch(folder, output):
    """Distinguish error in the coupled rate from shell field error."""
    stems = ("compensated-independent", "global-residual", "separate-drive-and-FAC")
    packets = [
        read_arrays(folder / f"bisected-apex-Green-{s}-circuits-20261126.npz", {}) for s in stems
    ]
    fixed = packets[0][0]["fixed_drive"]
    voltages = []
    for a, _ in packets:
        np.testing.assert_array_equal(a["fixed_drive"], fixed)
        i = list(a["paths"]).index(7)
        voltages.append(
            [a["high_fixed_drive_V"][-1, -1], a["geographic_fixed_drive_V"][-1, -1, i]]
        )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    for j, label in enumerate(("100 km (P208/T384)", "500 km (P208/T208)")):
        y = 1000 * np.array(voltages)[:, j]
        ax.semilogy([12, 15, 21], abs(y), marker=MARKERS[j], color=COLORS[j], label=label)
        for x, v in zip((12, 15, 21), y, strict=True):
            ax.annotate(
                f"{v:.1f}",
                (x, abs(v)),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set(
        title="Held-out Faraday circuits",
        xlabel="Current patterns in the coupled solve",
        ylabel="Absolute voltage residual (mV)",
        xticks=[12, 15, 21],
        xlim=(11, 22.5),
        ylim=(1, 1100),
    )
    ax.legend(frameon=False, fontsize=9)
    for j, (part, label) in enumerate((("112", "1.12 Earth radii"), ("127", "1.27 Earth radii"))):
        tail = "-q10" if part == "127" else ""
        resolution, errors = [], []
        for n in (48, 96):
            a, m = read_arrays(
                folder
                / f"bisected-apex-Green-separate-drive-and-FAC-shell-{part}-K{n}-{2 * n}-m80{tail}-energy-and-current-knots-20261126.npz",
                {},
            )
            np.testing.assert_array_equal(a["fixed_drive"], fixed)
            assert m["step_sha256"] == packets[-1][1]["step_sha256"]
            q = np.array([p["edge_order"] for p in m["paths"]])
            use = q == q.max()
            charge = a["enclosed"][use].sum(axis=-1)
            err = (
                100
                * abs(a["circulation"][use].sum(axis=-1) - charge[:, None]).max(axis=0)
                / abs(charge).max()
            )
            ix = m["field_models"].index(f"coarse plus {n // 2} current-selected meridional knots")
            resolution.extend([n, 3 * n // 2])
            errors.extend(err[[0, ix]])
            if n == 96:
                resolution.append(2 * n)
                errors.append(err[2])
        bx.semilogy(resolution, errors, color=COLORS[j], lw=1.5, label=label)
        bx.scatter(
            np.array(resolution)[[0, 2, 4]],
            np.array(errors)[[0, 2, 4]],
            marker=MARKERS[j],
            color=COLORS[j],
        )
        bx.scatter(
            np.array(resolution)[[1, 3]],
            np.array(errors)[[1, 3]],
            marker=MARKERS[j],
            edgecolors=COLORS[j],
            facecolors="white",
        )
    bx.set(
        title="Ampère loops · same 21-pattern rates",
        xlabel="Meridional field panels (longitude order 80)",
        ylabel="Worst closed-patch discrepancy (%)",
        xticks=[48, 72, 96, 144, 192],
    )
    bx.legend(frameon=False, fontsize=9)
    bx.text(0.04, 0.06, "Open markers: local knot insertion", transform=bx.transAxes, fontsize=8)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.17)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def equilibrium_circuits(folder, output):
    """Compare the measured voltage with its equilibrium bounds."""
    stem = "bisected-apex-Green-second-separate-drive-and-FAC-"
    c, cm = read_arrays(folder / f"{stem}all-geographic-rows-20261126.npz", {})
    b, bm = read_arrays(folder / f"{stem}all-circuit-equilibrium-bounds-20261126.npz", {})
    assert cm["sha256"] in bm["provenance"].values() and cm["step_sha256"] == bm["step_sha256"]
    degree = c["toroidal_cutoffs"]
    values = (c["high_old_V"] + c["high_fine_V"])[-1]
    rows = [bm["geographic_interval_rows"].index(f"T{k}") for k in degree]
    centre = b["geographic_voltage_centres_V"][:, rows]
    R = b["geographic_voltage_error_factors_V"][:, rows]
    fig, axes = plt.subplots(
        1, 2, figsize=(8.3, 3.5), sharex=True, sharey=True, layout="constrained"
    )
    for ax, u, title in zip(
        axes,
        (b["fixed_drive"], [-1, -0.66, -0.56]),
        ("Original drive", "Drive frozen before this solve"),
        strict=True,
    ):
        midpoint = 1e3 * (centre @ u)
        radius = 1e3 * np.linalg.norm(R @ u, axis=-1)
        lo, hi = (midpoint - radius).min(0), (midpoint + radius).max(0)
        y = np.arange(len(rows))
        ax.axvline(0, color="0.45", linestyle="--", linewidth=1, label="Faraday target")
        ax.hlines(y, lo, hi, color=COLORS[0], linewidth=2.6, label="Exact-equilibrium bounds")
        ax.plot(lo, y, "|", color=COLORS[0])
        ax.plot(hi, y, "|", color=COLORS[0])
        ax.scatter(
            1e3 * (values @ u),
            y,
            color=COLORS[1],
            marker="D",
            s=26,
            zorder=3,
            label="Measured rate",
        )
        ax.set(
            title=title,
            yticks=y,
            yticklabels=degree,
            xlabel="Signed loop voltage (mV)",
            ylim=(y[-1] + 0.48, -0.48),
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Toroidal measurement degree")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="outside lower center", frameon=False, fontsize=9)
    fig.suptitle("100 km lower circuit · poloidal degree 208 · same 27-pattern rates", fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def common_field_switch(folder, output):
    """Keep source, solved field and magnetic observation distinct."""
    fig, (voltage, ampere) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    prefix = "bisected-apex-shared-six-FAC"
    for i, intervals in enumerate((48, 96)):
        stem = f"{prefix}-K{intervals}-m140-switch-20261126"
        c, cm = read_arrays(folder / f"{stem}-Faraday.npz", {})
        circuit, P, T = c["cases"].T
        ix = np.flatnonzero((circuit == 3) & (P == 208) & (T >= 208))
        ix = ix[np.argsort(T[ix])]
        for j, size in enumerate((27, 30)):
            voltage.plot(
                T[ix],
                1e3 * c["fixed_drive_V"][j + 1, ix],
                color=COLORS[j],
                ls=("--", "-")[i],
                marker=MARKERS[i],
                label=f"{size} patterns, {intervals} intervals",
            )
    voltage.axhline(0, color="0.45", lw=1)
    voltage.set(
        xticks=T[ix],
        xlabel="Toroidal observation degree  (poloidal: 208)",
        ylabel="Signed voltage (mV)",
        title="Faraday · held-out 100 km circuit",
    )
    voltage.legend(frameon=False, fontsize=8)

    # Observe one fixed set of currents with three different fields.
    a, am = read_arrays(folder / f"{stem}-Ampere.npz", {})
    assert am["step_sha256"] == cm["step_sha256"]
    np.testing.assert_array_equal(a["fixed_drive"], c["fixed_drive"])
    plot_enclosed_current(ampere, a, am)
    ampere.set_title("Ampère · same 30-pattern, 96-interval rates")
    for ax in (voltage, ampere):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_enclosed_current(ampere, a, am):
    """Compare circulation and transported current on fixed patches."""
    from scripts.tools.check_igrf_currents import OUTER

    u = a["fixed_drive"]
    transported = (a["volume_current"][-1] + a["sheet_current"][-1]) @ u
    error = a["circulation_defect"][:, -1] @ u
    paths = am["paths"]
    select = np.array([p["edge_order"] for p in paths])
    lo, hi = np.array([p["apex"] for p in paths]).T
    for i, (label, region) in enumerate(
        (
            ("Closed", hi <= OUTER),
            ("Crossing", (lo < OUTER) & (OUTER < hi)),
            ("Upper-connected", lo >= OUTER),
        )
    ):
        use = region & (select == select.max())
        percent = 100 * abs(error[:, use]).max(axis=1) / abs(transported[use]).max()
        ampere.semilogy(
            np.arange(len(percent)), percent, marker=MARKERS[i], color=COLORS[i], label=label
        )
    ampere.set(
        xticks=np.arange(len(am["rules"])),
        xticklabels=[f"{r[0]} / {r[1]}" for r in am["rules"]],
        xlabel="Observed field: meridional intervals / Fourier order",
        ylabel="Worst current discrepancy (%)",
    )
    ampere.legend(frameon=False, fontsize=8)


def released_fac_circuits(step, output):
    """Compare Faraday and Ampère on the same rates."""
    k, km = read_arrays(step, {}, keys=["paths", "native_poloidal_V", "native_toroidal_V"])
    c, cm = read_arrays(step.with_name(step.stem + "-Faraday.npz"), {})
    a, am = read_arrays(step.with_name(step.stem + "-matched-Ampere.npz"), {})
    assert am["step_sha256"] == cm["step_sha256"] == km["sha256"]
    np.testing.assert_array_equal(c["fixed_drive"], a["fixed_drive"])
    volt = (k["native_poloidal_V"] + k["native_toroidal_V"]) @ c["fixed_drive"]
    fig, (voltage, ampere) = plt.subplots(1, 2, figsize=(10.6, 3.9), layout="constrained")
    for y, case in enumerate(([3, 208, 384], [7, 208, 208], [0, 208, 208])):
        j = c["cases"].tolist().index(case)
        native = volt[:, k["paths"].tolist().index(case[0])]
        geo = c["fixed_drive_V"][:, j]
        for i, (v, color, marker, name) in enumerate(
            ((native, COLORS[0], "o", "Solve field"), (geo, COLORS[1], "s", "Geographic field"))
        ):
            row = y + (i - 0.5) * 0.16
            voltage.plot(v, [row, row], color=color, lw=1)
            voltage.plot(v[0], row, color=color, marker=marker, mfc="white", ms=6)
            voltage.plot(
                v[-1], row, color=color, marker=marker, ms=6, label=name if y == 0 else None
            )
    voltage.axvline(0, color="0.5", lw=0.9, zorder=0)
    voltage.set(
        yticks=[0, 1, 2],
        yticklabels=["100 km", "500 km", "250 km control"],
        ylim=(2.8, -0.5),
        xlabel="Signed voltage (V); target = 0",
        title="Faraday · open: previous; filled: released FACs",
    )
    voltage.legend(frameon=False, fontsize=8, loc="lower left")
    plot_enclosed_current(ampere, a, am)
    ampere.set_title("Ampère · fixed 51-pattern currents")
    for ax in (voltage, ampere):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def free_switch_drives(release, response, output):
    """Compare fully free Faraday circuits on three drive tests."""
    _, km = read_arrays(release, {}, keys=[])
    _, sm = read_arrays(response, {}, keys=[])
    assert sm["step_sha256"] == km["sha256"]
    a, am = read_arrays(release.with_name(release.stem + "-Faraday.npz"), {})
    b, bm = read_arrays(response.with_name(response.stem + "-Faraday.npz"), {})
    assert am["step_sha256"] == km["sha256"] and bm["step_sha256"] == sm["sha256"]
    for key in ("cases", "fixed_drive", "frozen_check_drive", "drives"):
        np.testing.assert_array_equal(a[key], b[key])
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), sharey=True, layout="constrained")
    for ax, case, size in zip(axes, ([3, 208, 384], [7, 208, 208]), (100, 500), strict=True):
        j = a["cases"].tolist().index(case)
        for key, label, color, marker, style in zip(
            ("fixed_drive_V", "frozen_check_drive_V", "normalized_drive_span_max_V"),
            ("Fixed drive", "Second preselected drive", "Maximum over unit drives"),
            COLORS,
            MARKERS,
            ("-", "--", ":"),
            strict=True,
        ):
            volts = np.array([a[key][0, j], a[key][-1, j], b[key][-1, j]])
            ax.semilogy(
                range(3),
                1000 * np.abs(volts),
                marker=marker,
                color=color,
                ls=style,
                lw=1.7,
                label=label,
            )
        ax.set(
            title=f"{size} km held-out circuit",
            xticks=range(3),
            xticklabels=(
                "Previous\nsolution",
                "Release\nclosed FACs",
                "Readjust original\ncurrents",
            ),
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Absolute circuit residual (mV); target is zero")
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def paired_current_refinements(
    induced, released, output, fixed=None, retargeted=None, joined=None
):
    """Compare two independent refinements of the same current space."""
    a, am = read_arrays(induced, {})
    b, bm = read_arrays(released, {})
    groups = [("75 · parent", a, 0), ("78 · induced currents", a, -1), ("78 · extra FACs", b, -1)]
    comparisons = [(a, 0, b, bm)]
    for label, parent, packet in (
        ("81 · same responses", a, fixed),
        ("81 · retargeted responses", b, retargeted),
    ):
        if packet is not None:
            c, cm = read_arrays(packet, {})
            groups.append((label, c, -1))
            comparisons.append((parent, -1, c, cm))
    if joined is not None:
        if fixed is None:
            raise ValueError("Show the fixed-response parent of the joined solve.")
        parent, _ = read_arrays(fixed, {})
        c, cm = read_arrays(joined, {})
        groups.append(("84 · both responses", c, -1))
        comparisons.append((parent, -1, c, cm))
    cases = [[3, 208, 208], [0, 208, 208], [7, 208, 208]]
    for parent, state, child, meta in comparisons:
        assert meta["geometry_sha256"] == am["geometry_sha256"]
        for key in ("drives", "fixed_drive"):
            np.testing.assert_array_equal(parent[key], child[key])
        p, q = ([data["cases"].tolist().index(case) for case in cases] for data in (parent, child))
        np.testing.assert_allclose(parent["total_V"][state, p], child["total_V"][0, q], atol=1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True, layout="constrained")
    labels = ("100 km · held out", "250 km · control", "500 km · held out")
    for ax, key, title in zip(
        axes,
        ("fixed_drive_V", "normalized_drive_span_max_V"),
        ("Signed voltage on the fixed drive", "Maximum over normalized drives"),
        strict=True,
    ):
        for i, (_, data, state) in enumerate(groups):
            lookup = data["cases"].tolist()
            for j, (case, label, color, marker) in enumerate(
                zip(cases, labels, COLORS, MARKERS, strict=True)
            ):
                row = i + (j - 1) * 0.18
                v = 1000 * data[key][state, lookup.index(case)]
                ax.plot(
                    v,
                    row,
                    marker=marker,
                    color=color,
                    ls="none",
                    ms=6,
                    label=label if i == 0 else None,
                )
                if j == 0 and [3, 208, 384] in lookup:
                    finer = 1000 * data[key][state, lookup.index([3, 208, 384])]
                    ax.plot([v, finer], [row, row], color=color, lw=0.8, zorder=0)
                    ax.plot(
                        finer,
                        row,
                        marker=marker,
                        color=color,
                        mfc="white",
                        ls="none",
                        ms=6,
                        label="100 km · finer observation" if i == 0 else None,
                    )
        ax.axvline(0, color="0.55", lw=0.8, zorder=0)
        ax.set(title=title, xlabel="Circuit voltage (mV); Faraday target = 0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
    axes[0].set(
        yticks=range(len(groups)),
        yticklabels=[g[0] for g in groups],
        ylim=(len(groups) - 0.6, -0.5),
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def smooth_current_equations(folder, output, sizes):
    """Compare one physical loop with work on the whole FAC family."""
    voltages, norms = [], []
    for i, size in enumerate(sizes):
        p = folder / f"bisected-apex-{size}-free-footprint-equation-split-20261127-by-order.npz"
        n = folder / f"bisected-apex-{size}-free-complete-closed-current-norm-20261127.npz"
        a, am = read_arrays(p, {})
        b, bm = read_arrays(n, {}, keys=["gram_by_order", "fixed_drive"])
        assert am["step_sha256"] == bm["step_sha256"]
        c = a["fixed_drive"]
        np.testing.assert_array_equal(c, b["fixed_drive"])
        j = a["cases"].tolist().index([3, 208, 384])
        rows = np.stack((a["geographic_V"][j], a["projected_V"][j, 0]))
        measured = 1000 * rows.sum(axis=2) @ c
        if i:
            np.testing.assert_allclose(measured[:, 0], voltages[-1], atol=0.002)
        for state in (0, 1) if i == 0 else (1,):
            take = slice(state * len(c), (state + 1) * len(c))
            parts = c @ b["gram_by_order"].sum(axis=1)[:, take, take] @ c
            voltages.append(measured[:, state])
            norms.append(np.sqrt(np.r_[parts, parts.sum()]))
    labels = [48, *sizes]
    x = np.arange(len(labels))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.5, 4.5), layout="constrained")
    for label, y, color, marker, style in zip(
        ("Full geographic circuit", "Original smooth current equations"),
        np.asarray(voltages).T,
        COLORS[:2],
        ("o", "x"),
        ("-", "--"),
        strict=True,
    ):
        ax.plot(x, y, marker=marker, mfc="none", color=color, ls=style, label=label)
    ax.axhline(0, color="0.45", lw=0.8)
    ax.set(title="Held-out 100 km circuit", ylabel="Signed voltage (mV); target is zero")
    for label, y, color, marker, style in zip(
        ("Original smooth family", "Orthogonal fine part", "Complete family"),
        np.asarray(norms).T,
        COLORS,
        MARKERS,
        ("-", "--", ":"),
        strict=True,
    ):
        bx.plot(x, y, color=color, marker=marker, ls=style, label=label)
    bx.set(
        title="All 7,405 smooth current tests",
        ylabel="Work norm (V per unit FAC density)",
        ylim=(0, None),
    )
    for panel in (ax, bx):
        panel.set(xticks=x, xticklabels=labels, xlabel="Freely solved current patterns")
        panel.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        panel.grid(axis="y", alpha=0.2)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def screened_current_response(folder, output, next_response=None):
    """Compare field refinement with original-current readjustment."""
    old, old_meta = read_arrays(
        folder / "bisected-apex-shared-six-FAC-joint-source-field-comparison-20261126.npz", {}
    )
    new, meta = read_arrays(folder / "bisected-apex-FAC-screening-field-control-20261126.npz", {})
    np.testing.assert_array_equal(old["cases"], new["cases"])
    np.testing.assert_array_equal(old["fixed_drive"], new["fixed_drive"])
    assert old_meta["field_rules"] == meta["field_rules"]
    u = new["fixed_drive"]
    fields = [old["total_V"][:, 0], new["total_V"][:, 0], new["total_V"][:, -1]]
    sizes = [27, 30, 39]
    if next_response is not None:
        later, lm = read_arrays(next_response, {})
        np.testing.assert_array_equal(later["cases"], new["cases"])
        np.testing.assert_array_equal(later["fixed_drive"], u)
        assert lm["field_rules"] == meta["field_rules"]
        np.testing.assert_allclose(later["total_V"][:, 0], fields[-1], atol=1e-12, rtol=0)
        fields.append(later["total_V"][:, -1])
        sizes.append(48)
        new = later
    voltage = 1e3 * np.stack(fields, axis=1) @ u
    changes = 1e3 * new["changes_V"][-1] @ u
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    for j, (case, label) in enumerate(
        (((3, 208, 384), "100 km"), ((7, 208, 208), "500 km"), ((0, 208, 208), "250 km control"))
    ):
        at = new["cases"].tolist().index(list(case))
        for i, (marker, style, face) in enumerate((("o", "--", "none"), ("s", "-", COLORS[j]))):
            ax.plot(
                np.arange(len(sizes)) + (i - 0.5) * 0.05,
                voltage[i, :, at],
                ls=style,
                marker=marker,
                color=COLORS[j],
                markerfacecolor=face,
                ms=5,
                lw=1.6,
            )
        bx.bar(np.arange(3) + 0.25 * (j - 1), changes[:, at], 0.23, color=COLORS[j], label=label)
    ax.set(
        title="Same circuits, two magnetic field meshes",
        ylabel="Signed Faraday voltage (mV)",
        xticks=range(len(sizes)),
        xticklabels=[f"{size} patterns\n{3 if size == 27 else 6} free FACs" for size in sizes],
    )
    ax.legend(
        handles=[
            Line2D([], [], ls="--", marker="o", mfc="none", color="0.3", label="48 intervals"),
            Line2D([], [], ls="-", marker="s", color="0.3", label="96 intervals"),
        ],
        frameon=False,
        fontsize=9,
        loc="upper left",
    )
    bx.set(
        title=f"Contributions to the {sizes[-2]} → {sizes[-1]} change",
        ylabel="Signed voltage change (mV)",
        xticks=range(3),
        xticklabels=("Old currents\nat fixed FAC", "Effective\ndrive", "Effective\nmagnetic work"),
    )
    bx.legend(frameon=False, fontsize=9, loc="lower right")
    for axis in (ax, bx):
        axis.axhline(0, color="0.45", lw=0.9, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def closed_fac_work_spectrum(packet, output):
    """Show where the fixed drive still does work on closed FACs."""
    a, _ = read_arrays(
        packet, {}, keys=["work_gram_by_cell_and_order", "apex_edges", "fixed_drive"]
    )
    v, edges = a["fixed_drive"], a["apex_edges"]
    power = np.einsum("i,tcqij,j->tcq", v, a["work_gram_by_cell_and_order"], v)
    # One reference for both states; preserve the absolute improvement.
    power /= power[0].sum()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 3.6), layout="constrained")
    for p, label, color, style in zip(
        power, ("39 free patterns", "48 free patterns"), COLORS[:2], ("--", "-"), strict=True
    ):
        ax.stairs(p.sum(1) / np.diff(edges), edges, color=color, ls=style, lw=1.6, label=label)
        bx.plot(100 * p.sum(0).cumsum(), color=color, ls=style, lw=2, label=label)
    ax.set(
        xlabel=r"Field-line apex radius [$R_E$]",
        ylabel=r"Squared work residual [% of initial / 0.01 $R_E$]",
        title="Distribution over closed field lines",
        xlim=(edges[0], edges[-1]),
        ylim=(0, None),
    )
    bx.set(
        xlabel="Maximum longitude order included",
        ylabel="Cumulative squared work residual [% of initial]",
        title="Most remaining work is at low orders",
        xlim=(0, power.shape[-1] - 1),
        ylim=(0, 105),
    )
    bx.legend(frameon=False, loc="lower right")
    for axis in (ax, bx):
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def current_pair_locations(observation, solution, equations, output):
    """Show five undriven equations at their actual apex locations."""
    from compact_current_complement import original_pairs

    pr = {}
    _, _, tubes, ids, sm = original_pairs(solution, pr)
    o, om = read_arrays(observation, pr, keys=["drives", "fixed_drive"])
    assert om["geometry_sha256"] == sm["geometry_sha256"]
    longitude = np.degrees([tube.longitude for tube in tubes])
    apex = [tube.apex for tube in tubes]
    data = []
    candidates, steps = set(), set()
    for path in equations:
        e, em = read_arrays(
            path,
            pr,
            keys=["drives", "current_coordinates", "current_equation_residual", "applied"],
        )
        np.testing.assert_array_equal(e["drives"], o["drives"])
        np.testing.assert_array_equal(e["applied"][ids], 0)
        size = e["current_coordinates"].shape[1]
        volts = sm["voltage_unit"] * e["current_equation_residual"][-1, ids] @ o["fixed_drive"]
        data.append((size, 1000 * volts))
        candidates.add(em["candidate_sha256"])
        steps.add(em["step_sha256"])
    assert len(candidates) == 1 and om["step_sha256"] in steps
    fig, axes = plt.subplots(
        1,
        len(data),
        squeeze=False,
        sharey=True,
        figsize=(3.0 * len(data) + 0.9, 3.45),
        layout="constrained",
    )
    limit = max(abs(v).max() for _, v in data)
    for ax, (size, values) in zip(axes.flat, data, strict=True):
        dots = ax.scatter(
            longitude,
            apex,
            c=values,
            s=150,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            edgecolors="0.32",
            linewidths=0.6,
            zorder=3,
        )
        for x, y, v in zip(longitude, apex, values, strict=True):
            ax.annotate(
                f"{v:+.0f}",
                (x, y),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.set(
            title=f"{size} patterns · RMS {np.sqrt(np.mean(values**2)):.0f} mV",
            xlim=(32.4, 47.9),
            ylim=(1.277, 1.432),
            xticks=[35, 40, 45],
            yticks=[1.295, 1.35, 1.405],
        )
        ax.grid(alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel(r"Field-line apex radius [$R_E$]")
    fig.supxlabel("Traced apex longitude [degrees]")
    fig.suptitle("Unbalanced work on five bounded current pairs")
    fig.colorbar(dots, ax=list(axes.flat), label="Signed residual [mV]", shrink=0.84)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def local_current_and_shell_checks(faraday, enclosures, output):
    """Distinguish fitting a local current from refining its field."""
    f, fm = read_arrays(faraday, {}, keys=["cases", "fixed_drive", "fixed_drive_V"])
    a, am = read_arrays(enclosures, {})
    assert fm["step_sha256"] == am["step_sha256"] and fm["trial_order"] == am["trial_order"]
    np.testing.assert_array_equal(f["fixed_drive"], a["fixed_drive"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 3.9), layout="constrained")
    x = np.arange(3)
    for path, label, marker, color in [
        (0, "250 km · central", "o", "C0"),
        (3, "100 km · remote", "s", "C1"),
        (7, "500 km · remote", "^", "C2"),
    ]:
        # Use the finer toroidal observer when a circuit has two.
        rows = np.flatnonzero(f["cases"][:, 0] == path)
        j = rows[np.argmax(f["cases"][rows, 2])]
        y = 1000 * f["fixed_drive_V"][:, j]
        left.plot(x, y, color=color, marker=marker, label=label)
        if path == 0:
            left.plot(x[-1], y[-1], marker=marker, markerfacecolor="white", markeredgecolor=color)
            left.annotate(
                "now in trial",
                (x[-1], y[-1]),
                xytext=(-3, 8),
                textcoords="offset points",
                ha="right",
                fontsize=8,
            )
    left.axhline(0, color="0.4", lw=0.8, zorder=0)
    left.set(
        title="Re-solve with neighbouring currents",
        ylabel="Geographic Faraday voltage [mV]",
        xticks=x,
        xticklabels=["Parent", "+ four\nneighbours", "+ centre\nalso"],
        ylim=(-160, 27),
    )
    left.legend(loc="center left", frameon=False, fontsize=8)

    paths = am["paths"]
    edge = max(p["edge_order"] for p in paths)
    closed = [i for i, p in enumerate(paths) if p["edge_order"] == edge and p["apex"][1] <= OUTER]
    u = a["fixed_drive"]
    scale = np.max(abs(((a["volume_current"] + a["sheet_current"]) @ u)[:, closed]), axis=-1)
    peak = 100 * np.max(abs((a["circulation_defect"] @ u)[:, :, closed]), axis=-1) / scale
    solved = am["rules"][am["solved_field"]]
    ix = sorted(
        (i for i, rule in enumerate(am["rules"]) if rule[1:] == solved[1:]),
        key=lambda i: am["rules"][i][0],
    )
    k = np.array([am["rules"][i][0] for i in ix])
    right.fill_between(k, peak[ix].min(axis=1), peak[ix].max(axis=1), color="C0", alpha=0.3)
    right.semilogy(k, peak[ix, 0], ".-", color="C0")
    right.axvline(solved[0], color="0.45", ls=":", lw=1)
    right.text(
        solved[0] + 3, 0.28, "solve mesh", rotation=90, va="bottom", color="0.35", fontsize=8
    )
    right.set(
        title="Reconstruct the same rates on finer shells",
        xlabel="Meridional field intervals",
        ylabel="Peak closed-patch Ampère error [%]",
        xticks=[48, 96, 128, 160, 192, 224],
        ylim=(0.13, 70),
    )
    right.annotate(
        f"{peak[ix[-1], 0]:.2f}%",
        (k[-1], peak[ix[-1], 0]),
        xytext=(-5, 9),
        textcoords="offset points",
        ha="right",
    )
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def joint_fac_circuits(step, geographic, output):
    """Show the signed response on each held-out footprint."""
    a, am = read_arrays(
        step, {}, keys=["fixed_drive", "apex_longitude_rad", "ring_poloidal_V", "ring_toroidal_V"]
    )
    v, vm = read_arrays(geographic, {}, keys=["cases", "fixed_drive", "fixed_drive_V"])
    assert vm["step_sha256"] == am["sha256"]
    np.testing.assert_array_equal(a["fixed_drive"], v["fixed_drive"])
    before, after = (1000 * (a["ring_poloidal_V"] + a["ring_toroidal_V"]) @ a["fixed_drive"])[
        [0, -1]
    ]
    lon = np.rad2deg(a["apex_longitude_rad"])
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.5, 4.4), layout="constrained", width_ratios=(1.3, 1)
    )
    for panel in (ax, bx):
        panel.axhline(0, color="0.35", lw=1)
        panel.spines[["right", "top"]].set_visible(False)
        panel.set_ylabel("Signed Faraday voltage [mV]")
    ax.vlines(lon, before, after, color="0.78", lw=1)
    ax.scatter(lon, before, color=COLORS[0], marker="o", s=25, label="202 parent", zorder=3)
    ax.scatter(lon, after, color=COLORS[1], marker="D", s=29, label="208 joint", zorder=3)
    ax.set(
        title="16 held-out 250 km circuits",
        xlabel="Traced apex longitude [deg]",
        xticks=np.arange(0, 361, 60),
        xlim=(-9, 360),
        ylim=(-410, 410),
    )
    ax.legend(loc="lower center", ncol=2, frameon=False)
    ix = [v["cases"].tolist().index([3, 208, t]) for t in (208, 384)]
    V = 1000 * v["fixed_drive_V"][:, ix]
    at = np.arange(len(V))
    bx.vlines(at, V[:, 0], V[:, 1], color="0.77", lw=1.3)
    bx.scatter(
        at,
        V[:, 0],
        marker="s",
        s=33,
        facecolors="none",
        edgecolors=COLORS[0],
        label="T = 208",
        zorder=3,
    )
    bx.scatter(at, V[:, 1], marker="D", s=29, color=COLORS[1], label="T = 384", zorder=3)
    bx.set(
        title="Remote 100 km circuit",
        xlabel="Freely solved current space",
        xticks=at,
        xticklabels=["Parent", "Height", "Longitude", "Both"],
        xlim=(-0.35, 3.35),
        ylim=(-225, 105),
    )
    bx.legend(
        title="Geographic observer, P = 208",
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=9,
        title_fontsize=9,
    )
    fig.suptitle("The current release changes resolved loops; Faraday requires zero", fontsize=14)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def source_and_field_orders(sources, energy, drive, output):
    """Separate missing current directions from missing field energy."""
    from scipy.linalg import eigvalsh

    a, am = read_arrays(sources, {}, keys=["density_work_gram_by_order"])
    p, pm = read_arrays(energy, {}, keys=["source_work"])
    b, bm = read_arrays(drive, {}, keys=["fixed_drive"])
    assert am["step_sha256"] == pm["step_sha256"] == bm["step_sha256"]
    u = b["fixed_drive"]
    by_order = np.einsum("i,cmij,j->cm", u, a["density_work_gram_by_order"], u)
    bins = [(0, 16), (17, 32), (33, 48), (49, 80), (81, by_order.shape[1] - 1)]
    share = 100 * np.array([by_order[:, lo : hi + 1].sum(1) for lo, hi in bins]) / by_order.sum()
    G = np.cumsum(p["source_work"], axis=0)
    L = np.arange(64, len(G) + 1)
    bounds = 100 * np.array([eigvalsh(G[degree - 1], G[-1])[[0, -1]] for degree in L])
    native = pm["native_degree"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.75), layout="constrained")
    x = np.arange(len(bins))
    ax.bar(x, share[:, 1], color=COLORS[0], label="Fine apex-height component")
    ax.bar(
        x, share[:, 0], bottom=share[:, 1], color=COLORS[1], label="Coarse apex-height component"
    )
    ax.set(
        xticks=x,
        xticklabels=[f"{lo}–{hi}" for lo, hi in bins],
        xlabel="Traced longitude order, m",
        ylabel="Share of squared current-test work (%)",
        title="Current equations · 202-pattern rate",
    )
    ax.legend(frameon=False, fontsize=9)
    bx.fill_between(L, *bounds.T, color=COLORS[2], alpha=0.25, label="All three-current mixtures")
    bx.plot(L, bounds, color=COLORS[2], lw=1.25)
    bx.axvline(native, color=".35", lw=1, ls="--")
    lo, hi = bounds[L == native][0]
    bx.annotate(
        f"Solve degree {native}\n{lo:.0f}–{hi:.0f}% retained",
        xy=(native, lo),
        xytext=(native + 13, 47),
        arrowprops=dict(arrowstyle="-", color=".35"),
        fontsize=9,
    )
    bx.set(
        xlim=(64, len(G)),
        ylim=(0, 104),
        xticks=np.arange(64, len(G) + 1, 16),
        xlabel="Geographic magnetic-field degree, ℓ",
        ylabel=f"Energy through ℓ / energy through {len(G)} (%)",
        title="Poloidal energy · three new FACs",
    )
    bx.legend(loc="lower right", frameon=False, fontsize=9)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def sector_energy_floor(bounds, measured, output):
    """Distinguish measured ring voltages from energy lower bounds."""
    b, bm = read_arrays(bounds, {})
    a, am = read_arrays(measured, {})

    def linked(meta, key, arrays):
        path = next(Path(name) for name, sha in meta["provenance"].items() if sha == meta[key])
        data, report = read_arrays(path, {}, keys=arrays)
        assert report["sha256"] == meta[key]
        return data, report

    solved, sm = linked(am, "step_sha256", ["sizes"])
    if sm["parent_sha256"] != bm["parent_sha256"]:
        raise ValueError("The ring rates must use the same driven parent.")
    keys = ["equation_direction", "signed_order"]
    measured_sources, _ = linked(sm, "sources_sha256", keys)
    full_sources, _ = linked(bm, "directions_sha256", keys)
    used = abs(full_sources["signed_order"]) <= max(abs(measured_sources["signed_order"]))
    np.testing.assert_array_equal(
        full_sources["equation_direction"][:, used], measured_sources["equation_direction"]
    )
    np.testing.assert_array_equal(a["fixed_drive"], b["fixed_drive"])
    np.testing.assert_array_equal(a["physical_ring_V"][-1, :, 0], b["parent_ring_V"][-1])
    # Only the actually observed rates receive a marker.
    v = 1000 * a["physical_ring_V"][-1] @ a["fixed_drive"]
    count = solved["sizes"]
    rms = np.sqrt(np.mean(v**2, axis=0))
    np.testing.assert_array_equal(count[1:], b["sizes"][: len(rms) - 1])
    floor = 1000 * b["ring_rms_floor_V"][-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.7), layout="constrained")
    ax.fill_between(b["sizes"], 0, floor, color=COLORS[1], alpha=0.12, linewidth=0)
    ax.plot(
        b["sizes"], floor, ls="--", color=COLORS[1], lw=1.6, label="Lower bound from magnetic work"
    )
    ax.plot(
        count, rms, "o-", color=COLORS[0], markersize=5, lw=1.4, label="Measured on held-out rings"
    )
    ax.annotate(
        f"{floor[-1]:.2f} mV floor",
        (b["sizes"][-1], floor[-1]),
        xytext=(-4, -15),
        textcoords="offset points",
        ha="right",
        color=COLORS[1],
    )
    ax.axhline(0, lw=0.7, color="0.35")
    ax.set(
        title="Closed IGRF ribbons at the switch",
        xlabel="Number of free current patterns",
        ylabel="16-ring RMS voltage [mV]",
        ylim=(0, None),
    )
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def sector_circuits(packet, output):
    """Show signed switch voltages on the same 32 unfitted circuits."""
    a, _ = read_arrays(packet, {})
    # The finer toroidal observer, on the unchanged magnetic rates.
    v = 1000 * a["observed_V"][-1] @ a["fixed_drive"]
    nm = len(a["physical_gram"])
    sites = np.arange(1, nm // 2 + 1)
    groups = (v[:, :nm:2], v[:, 1:nm:2], *np.split(v[:, nm:], 2, axis=1))
    titles = ("Matched · apex height", "Matched · apex longitude", "Original ring", "Offset ring")
    fig, axes = plt.subplots(
        2, 2, figsize=(8, 5.2), sharex=True, sharey=True, layout="constrained"
    )
    for ax, group, title in zip(axes.flat, groups, titles, strict=True):
        ax.axhline(0, color="0.3", linewidth=0.85)
        for i, (row, count) in enumerate(zip(group, a["sizes"], strict=True)):
            ax.plot(
                sites + 0.12 * (i - 1),
                row,
                linestyle="none",
                marker=MARKERS[i],
                color=COLORS[i],
                markersize=5,
                label=str(count),
            )
        ax.set(title=title, xticks=sites)
    axes[0, 0].legend(title="Free currents", ncol=3, fontsize=8, loc="best")
    fig.supylabel("Signed voltage [mV]")
    fig.supxlabel("Held-out site within each group")
    fig.suptitle("Closed IGRF circuits at the drive switch · Faraday target = 0 mV")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def projected_switch_work(packet, output):
    """Compare smooth current work with the same physical circuit."""
    a, _ = read_arrays(packet, {})
    orders = np.array([64, 80, 96, 112])
    physical = a["physical_V"].sum(-1) @ a["fixed_drive"]
    smooth = a["work_by_order_V"].sum(-1).cumsum(2) @ a["fixed_drive"]
    delta = physical[:, None, None] - smooth[:, :, orders]
    rms = 1000 * np.sqrt(np.mean(delta.reshape(-1, 2, *delta.shape[1:]) ** 2, axis=0))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.15), sharey=True, layout="constrained")
    for z, ax, title in zip(rms, axes, ("Apex height", "Apex longitude"), strict=True):
        ax.imshow(z, cmap="Blues", vmin=0, vmax=rms.max(), aspect="auto")
        for (i, j), value in np.ndenumerate(z):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.62 * rms.max() else "black",
            )
        ax.set(
            xticks=range(len(orders)),
            xticklabels=orders,
            yticks=range(len(z)),
            yticklabels=a["apex_cells"],
            xlabel="Maximum longitude order",
            title=title,
        )
    axes[0].set_ylabel("Apex cells in test current")
    fig.suptitle("Test-current projection error [mV RMS] · fixed 202-current solution")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def narrow_footprint_work(parent, current, spectrum, output, counts):
    """Show what cancels on the two physical switch rates."""
    b, bm = read_arrays(spectrum, {})
    assert bm["states"] == ["previous", "new"]
    u = b["fixed_drive"]
    projected, physical, tests = [], [], []
    for i, (file, key) in enumerate(((parent, "parent_sha256"), (current, "step_sha256"))):
        a, am = read_arrays(file, {})
        assert am["step_sha256"] == bm[key]
        tests.append(am["tests_sha256"])
        np.testing.assert_array_equal(a["fixed_drive"], u)
        j = a["paths"].tolist().index(bm["path"])
        components = a["native_components_V"][j] @ u
        np.testing.assert_allclose(b["perimeter_V"][i], components[0])
        projected.append(1000 * a["projected_V"][1, j] @ u)
        physical.append(1000 * components.sum())
    assert tests[0] == tests[1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.1, 4.05), layout="constrained")
    for y, color, marker, label in zip(
        (projected, np.subtract(physical, projected), physical),
        COLORS,
        MARKERS,
        ("Projected current", "Missed by projection", "Physical circuit"),
        strict=True,
    ):
        ax.plot([0, 1], y, color=color, marker=marker, ms=6)
        ax.annotate(
            label, (1, y[1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8
        )
    ax.set(
        xticks=[0, 1],
        xticklabels=counts,
        xlim=(-0.12, 1.75),
        xlabel="Free current patterns",
        title="100 km circuit = projected + missed",
        ylabel="Signed work on the same drive [mV]",
    )
    tail = 1000 * (b["longitude_bands_V"][-1, -1] - b["exact_source_V"][-1])
    for state, (n, marker, color) in enumerate(zip(counts, MARKERS[:2], COLORS[:2], strict=True)):
        bx.plot(
            b["cutoffs"],
            tail[:, state],
            color=color,
            marker=marker,
            mfc="none" if state == 0 else color,
            ms=8 if state == 0 else 4,
            ls="-" if state == 0 else "--",
            label=f"{n} currents",
        )
    bx.set(
        xticks=b["cutoffs"],
        xlabel="Largest traced-longitude order in test current",
        ylabel="Poloidal work: truncated − full [mV]",
        title="100 km footprint · exact apex profile",
    )
    bx.legend(frameon=False, fontsize=9)
    for axis in (ax, bx):
        axis.axhline(0, color="0.45", lw=0.8, zorder=0)
        axis.grid(axis="y", alpha=0.20)
        axis.set_axisbelow(True)
    fig.savefig(output.with_suffix(".png"), dpi=165)
    plt.close(fig)


def ring_response_limit(packet, output, geographic=None):
    """Compare signed voltages under a solve or projection."""
    a, am = read_arrays(packet, {})
    lon = np.rad2deg(a["apex_longitude_rad"])
    if geographic is None:
        fig, ax = plt.subplots(figsize=(max(7.6, 0.62 * len(lon)), 4.3), layout="constrained")
    else:
        fig, (ax, small) = plt.subplots(
            1, 2, figsize=(12.3, 4.0), width_ratios=[2.0, 1], layout="constrained"
        )
    measured = "observed_V" in a
    parent = 1000 * a["parent_V"] @ a["fixed_drive"]
    other = 1000 * a["observed_V" if measured else "unreachable_V"] @ a["fixed_drive"]
    if measured:
        title = "Faraday voltage before and after the current re-solve"
        label = "Re-solved"
    else:
        title = "Voltage outside the added current responses"
        label = "Invariant component"
    ax.vlines(lon, parent, other, color="0.68", lw=1.6)
    for v, color, mark, name in (
        (parent, COLORS[0], "o", "Parent"),
        (other, COLORS[1], "D", label),
    ):
        rms = np.sqrt(np.mean(v**2))
        ax.scatter(lon, v, color=color, marker=mark, label=f"{name} · {rms:.2f} mV RMS", zorder=3)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set(
        xlabel="Traced apex longitude (degrees)",
        ylabel="Signed loop voltage (mV)",
        xticks=lon,
        xticklabels=[f"{x:g}°" for x in lon],
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)
    if geographic is not None:
        g, gm = read_arrays(geographic, {}, keys=["fixed_drive", "fixed_drive_V", "cases"])
        assert gm["step_sha256"] == am["step_sha256"]
        np.testing.assert_array_equal(g["fixed_drive"], a["fixed_drive"])
        cases = g["cases"].tolist()
        ix = [cases.index(case) for case in ([3, 208, 208], [3, 208, 384], [7, 208, 208])]
        old, new = 1000 * g["fixed_drive_V"][[0, -1]][:, ix]
        x = np.arange(len(ix))
        small.axhline(0, color="0.4", lw=0.8)
        small.vlines(x, old, new, color="0.68", lw=1.6)
        small.scatter(x, old, color=COLORS[0], marker="o", zorder=3)
        small.scatter(x, new, color=COLORS[1], marker="D", zorder=3)
        small.set(
            xticks=x,
            xticklabels=["100 km\n208", "100 km\n384", "500 km\n208"],
            xlabel="Footprint width / toroidal degree",
            ylabel="Signed loop voltage (mV)",
            title="B. Remote circuits, poloidal degree 208",
            xlim=(-0.4, 2.4),
        )
        small.spines[["top", "right"]].set_visible(False)
        small.grid(axis="y", alpha=0.18)
        title = "A. Two longitude rings, 250 km footprints"
        ax.set_xticks(np.arange(0, 360, 45))
        ax.set_xticklabels([f"{x}°" for x in range(0, 360, 45)])
    ax.set_title(title, pad=29)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def fac_mode_voltages(packet, output):
    """Show which magnetic modes change each independent ribbon."""
    a, _ = read_arrays(packet, {})
    lon = np.rad2deg(a["apex_longitude_rad"][1:])  # Exclude the represented control.
    drive = a["fixed_drive"]
    held, free = (1000 * a[key][1:] @ drive for key in ("held_V", "free_V"))
    delta = 1000 * a["mode_change_V"][1:] @ drive
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 5.8), sharex=True, layout="constrained")
    for v, mark, color, label in (
        (held, "o", "0.45", "FAC amplitudes held"),
        (free, "D", COLORS[0], "All FACs free"),
    ):
        top.scatter(
            lon, v, marker=mark, color=color, label=f"{label}: {np.sqrt(np.mean(v**2)):.1f} mV RMS"
        )
    fig.suptitle("Same boundary drive, eight held-out 250 km ribbons")
    top.set_ylabel("Loop voltage (mV)")
    for i, col in enumerate(delta.T):
        bottom.bar(
            lon + (i - (delta.shape[1] - 1) / 2) * 8,
            col,
            width=7.5,
            color=COLORS[i % len(COLORS)],
            hatch=(None, "//", "..")[i % 3],
            label=f"Mode {i + 1}",
        )
    bottom.scatter(
        lon,
        free - held,
        marker="D",
        facecolors="none",
        edgecolors="black",
        linewidths=1.5,
        s=37,
        zorder=3,
        label="Observed total change",
    )
    bottom.set(
        xlabel="Traced apex longitude (degrees)",
        ylabel="Held → free change (mV)",
        xticks=lon,
        xticklabels=[f"{x:.0f}°" for x in lon],
    )
    for ax in (top, bottom):
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4)
    fig.savefig(output, dpi=155)
    plt.close(fig)


def periodic_work_landscape(survey, circuits, output):
    """Compare the smooth work around a ring to independent flux."""
    a, am = read_arrays(
        survey,
        {},
        keys=[
            "footprint_by_order_V",
            "density_work_gram_by_order",
            "drives",
            "apex_longitude_rad",
        ],
    )
    c, cm = read_arrays(circuits, {}, keys=["fixed_drive", "fixed_drive_V", "apex_longitude_rad"])
    assert cm["step_sha256"] == am["steps_sha256"][-1]
    d = c["fixed_drive"]
    longitude = np.rad2deg(a["apex_longitude_rad"])
    projected = 1e3 * a["footprint_by_order_V"][:, :, -1].sum(axis=1) @ d
    observed = 1e3 * c["fixed_drive_V"][1:, -1]
    G = a["density_work_gram_by_order"][:, -1, :, -1, :]
    power = np.einsum("i,mij,j->m", d, G, d)
    cumulative = 100 * np.cumsum(power) / power.sum()

    fig, (ring, orders) = plt.subplots(
        2, 1, figsize=(9.4, 6.3), layout="constrained", gridspec_kw={"height_ratios": [1.4, 1]}
    )
    ring.axhline(0, color="0.6", lw=0.8)
    ring.plot(
        np.r_[longitude, 360 + longitude[0]],
        np.r_[projected, projected[0]],
        color=COLORS[0],
        lw=1.5,
        label="Projected current work",
    )
    ring.scatter(
        np.rad2deg(c["apex_longitude_rad"][1:]),
        observed,
        s=44,
        facecolors="white",
        edgecolors="0.12",
        lw=1.5,
        zorder=3,
        label="Independently integrated flux",
    )
    ring.set(
        xlim=(-2, 362),
        xticks=np.arange(0, 361, 45),
        xlabel="Traced apex longitude [degrees]",
        ylabel="Signed voltage [mV]",
        title=f"{am['footprint_fwhm_km']:g} km footprints on the same fixed drive",
    )
    ring.legend(loc="upper center", ncols=2, frameon=False, fontsize=9)
    orders.plot(np.arange(len(power)), cumulative, color=COLORS[2], lw=2.4)
    for m, offset in ((8, (7, -4)), (32, (8, -13))):
        orders.plot(m, cumulative[m], "o", color=COLORS[2], ms=4)
        orders.annotate(
            f"m ≤ {m}: {cumulative[m]:.1f}%",
            (m, cumulative[m]),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
        )
    orders.set(
        xlim=(0, len(power) - 1),
        ylim=(0, 105),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Maximum apex-longitude Fourier order |m|",
        ylabel="Cumulative squared norm [%]",
        title="Unbalanced work on all smooth closed currents, not just the ring",
    )
    for ax in (ring, orders):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def coarse_ring_contributions(split, circuit, output, next_circuit=None):
    """Show which current work survives a free re-solve."""
    a, am = read_arrays(
        split, {}, keys=["apex_longitude_rad", "coarse_V", "other_meridional_V", "higher_orders_V"]
    )
    lon = np.rad2deg(a["apex_longitude_rad"])
    x = np.r_[lon, 360 + lon[0]]
    cases = [(circuit, "Current work on closed circuits")]
    if next_circuit is not None:
        cases = [
            (circuit, "Before adding the broad currents"),
            (next_circuit, "After re-solving with the broad currents"),
        ]
    fig, axes = plt.subplots(
        len(cases),
        1,
        figsize=(8.6, 2.6 * len(cases) + 1.2),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (path, title) in zip(axes[:, 0], cases, strict=True):
        b, bm = read_arrays(path, {}, keys=["apex_longitude_rad", "fixed_drive", "fixed_drive_V"])
        i = am["steps_sha256"].index(bm["step_sha256"])
        drive = 1000 * b["fixed_drive"]
        if path == circuit:
            observer, ref_drive = bm["observer_sha256"], drive
        else:
            assert bm["observer_sha256"] == observer
            np.testing.assert_array_equal(drive, ref_drive)
        broad = a["coarse_V"][:, i] @ drive
        other = (a["other_meridional_V"][:, i] + a["higher_orders_V"][:, i]) @ drive
        for data, label, color, style in (
            (other, "Complementary currents", COLORS[2], "--"),
            (broad, "Broad currents", COLORS[1], ":"),
            (broad + other, "All smooth currents", COLORS[0], "-"),
        ):
            ax.plot(x, np.r_[data, data[0]], color=color, ls=style, lw=1.6, label=label)
        ax.scatter(
            np.rad2deg(b["apex_longitude_rad"][1:]),
            1000 * b["fixed_drive_V"][1:, -1],
            facecolor="white",
            edgecolor="0.1",
            linewidth=1.4,
            s=32,
            zorder=3,
            label="Held-out magnetic flux rate",
        )
        ax.set(
            title=title, ylabel="Signed voltage [mV]", xlim=(-3, 363), xticks=np.arange(0, 361, 45)
        )
        ax.axhline(0, lw=0.75, color="0.55", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Traced apex longitude [degrees]")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


def broad_current_refinement(first, targeted, output):
    """Compare nested re-solves on eight withheld 250 km circuits."""
    a, am = read_arrays(first, {})
    b, bm = read_arrays(targeted, {})
    for key in ("drives", "fixed_drive", "apex_longitude_rad", "max_order"):
        np.testing.assert_array_equal(a[key], b[key])
    assert am["observer_sha256"] == bm["observer_sha256"]
    assert am["response_sha256"] == bm["response_sha256"]
    order = a["max_order"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 4.1), layout="constrained")
    for packet, color, marker, label in (
        (a, COLORS[0], "o", "Starting with 96 patterns"),
        (b, COLORS[1], "s", "Starting with 102 patterns"),
    ):
        volts = 1000 * packet["field_V"].sum(axis=1) @ packet["fixed_drive"]
        # At order zero there is no longitude return. That trial is
        # the actual parent, not the order-zero meridional extension.
        signed = np.column_stack((volts[:, 0, 0], volts[:, 1]))
        rms = np.sqrt(np.mean(signed**2, axis=0))
        ax.plot(np.r_[-1, order], rms, marker=marker, color=color, label=label)
    longitude = np.rad2deg(b["apex_longitude_rad"])
    before, after = signed[:, [0, -1]].T
    bx.vlines(longitude, before, after, color="0.68", lw=1.6)
    bx.plot(longitude, before, "o", mfc="none", mec=COLORS[1], ms=7, label="102 patterns")
    bx.plot(longitude, after, "s", color=COLORS[1], ms=5, label="169 patterns")
    ax.axhline(0, color="0.4", lw=0.9)
    bx.axhline(0, color="0.4", lw=0.9)
    ax.set(
        title="Free all broad currents through order m",
        ylabel="Eight-site RMS [mV]",
        xlabel="Maximum added longitude order m",
        xticks=np.r_[-1, order],
        xticklabels=["Base", *map(str, order)],
        ylim=(-6, None),
    )
    bx.set(
        title="Similar RMS, different signed voltages",
        ylabel="Faraday residual [mV]",
        xlabel="Traced apex longitude [degrees]",
        xticks=longitude,
    )
    for panel in (ax, bx):
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", alpha=0.2)
        panel.legend(frameon=False, fontsize=9)
    fig.suptitle("Closed IGRF circuits · same 250 km footprints and upper-gradient switch")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def source_work_convergence(packet, output):
    """Separate the cutoff change from the zero-voltage test."""
    a, _ = read_arrays(packet, {}, keys=["degree", "ring_offsets", "circuit_V", "fixed_drive"])
    lo, hi = a["ring_offsets"][:2]
    v = 1000 * a["circuit_V"][:, :, lo + 1 : hi] @ a["fixed_drive"]
    residual = np.sqrt(np.mean(v**2, axis=-1))
    movement = np.sqrt(np.mean(np.diff(v, axis=0) ** 2, axis=-1))
    ell = a["degree"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
    for j, (color, style, label) in enumerate(
        (
            (COLORS[1], "s--", "Original source integration"),
            (COLORS[0], "o-", "Refined source integration"),
        )
    ):
        ax.plot(ell, residual[:, j], style, color=color, label=label)
        bx.plot(np.arange(len(ell) - 1), movement[:, j], style, color=color)
        bx.annotate(
            f"{movement[-1, j]:.2f}",
            (len(ell) - 2, movement[-1, j]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
        )
    ax.axhline(0, lw=0.9, color="0.4")
    ax.set(
        title="Distance from the Faraday target",
        xticks=ell,
        xlabel="Toroidal work degree",
        ylabel="Residual [mV RMS]",
        ylim=(-8, None),
    )
    bx.set(
        title="Change in the signed voltages",
        yscale="log",
        ylabel="Change [mV RMS]",
        xlabel="Consecutive work degrees",
        xticks=range(len(ell) - 1),
        xticklabels=[f"{i}–{j}" for i, j in zip(ell[:-1], ell[1:], strict=True)],
    )
    bx.set_xlim(-0.2, len(ell) - 1.4)
    for panel in (ax, bx):
        panel.spines[["top", "right"]].set_visible(False)
        panel.grid(axis="y", alpha=0.2)
    fig.suptitle("Eight 250 km circuits · same six physical rate directions")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def closed_current_response(unit, periodic, joint, forecast_check, output):
    """Show the two current refinements and the blind field test."""
    keys = ["fixed_drive", "fixed_drive_V", "apex_longitude_rad"]
    a, am = read_arrays(unit, {}, keys=keys)
    p, pm = read_arrays(periodic, {}, keys=keys)
    j, jm = read_arrays(joint, {}, keys=keys)
    v, vm = read_arrays(forecast_check, {}, keys=["fixed_drive", "physical_V", "projected_V"])
    assert am["footprints_sha256"] == pm["footprints_sha256"] == jm["footprints_sha256"]
    assert vm["footprints_sha256"] != am["footprints_sha256"]
    assert vm["measured_step_sha256"] == am["step_sha256"]
    for other in (p, j, v):
        np.testing.assert_array_equal(a["fixed_drive"], other["fixed_drive"])
    longitude = np.rad2deg(a["apex_longitude_rad"][1:])
    # The unit and periodic responses start from the identical field.
    np.testing.assert_allclose(p["fixed_drive_V"][:, 0], a["fixed_drive_V"][:, 0], atol=1e-9)
    np.testing.assert_allclose(j["fixed_drive_V"][:, 0], a["fixed_drive_V"][:, -1], atol=1e-9)
    fig, (ring, blind) = plt.subplots(
        1, 2, figsize=(10.7, 4.6), layout="constrained", gridspec_kw={"width_ratios": [1.65, 1]}
    )
    ring.axhline(0, lw=0.9, color="0.6")
    for data, state, label, color, marker in (
        (a, 0, "96: parent", "0.35", "o"),
        (a, -1, "99: individual loads", COLORS[1], "s"),
        (p, -1, "99: distributed loads", COLORS[0], "^"),
        (j, -1, "102: both", COLORS[2], "D"),
    ):
        ring.plot(
            longitude,
            1000 * data["fixed_drive_V"][1:, state],
            marker=marker,
            color=color,
            ms=5,
            lw=1.3,
            label=label,
        )
    ring.set(
        xlabel="Traced apex longitude [degrees]",
        ylabel="Signed Faraday residual [mV]",
        xticks=np.arange(0, 316, 45),
        title="Eight original 250 km footprints",
    )
    ring.legend(
        frameon=False, ncols=2, loc="lower center", bbox_to_anchor=(0.5, -0.34), fontsize=9
    )
    d = v["fixed_drive"]
    predicted = 1000 * v["projected_V"][0] @ d
    measured = 1000 * v["physical_V"] @ d
    lo, hi = np.min([predicted, measured]) - 20, np.max([predicted, measured]) + 20
    blind.plot([lo, hi], [lo, hi], color="0.55", lw=1, ls="--")
    blind.scatter(predicted, measured, facecolor="none", edgecolor=COLORS[0], lw=1.7, s=45)
    blind.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        aspect="equal",
        xlabel="Predicted work [mV]",
        ylabel="Measured ribbon flux rate [mV]",
        title="Eight staggered footprints, 96 currents",
    )
    blind.text(
        0.04,
        0.95,
        f"Signed errors: {np.sqrt(np.mean((measured - predicted) ** 2)):.1f} mV RMS",
        va="top",
        transform=blind.transAxes,
        fontsize=9,
    )
    for ax in (ring, blind):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "comparison",
        choices=[
            "closed-current-response",
            "periodic-work-landscape",
            "coarse-ring-contributions",
            "source-work-convergence",
            "broad-current-refinement",
            "current-space",
            "radial-work",
            "footprint-scales",
            "crossed-space",
            "projected-circuits",
            "patch-placement",
            "closed-voltage-scales",
            "bisected-apex",
            "solved-field",
            "crossed-fields",
            "matched-longitude",
            "inner-fac",
            "cap-source",
            "resolved-circuits",
            "compact-field-switch",
            "radial-field-error",
            "fixed-drive-fields",
            "held-out-voltage-budget",
            "source-shape-budget",
            "compensated-switch",
            "separated-switch",
            "equilibrium-circuits",
            "common-field-switch",
            "screened-current-response",
            "closed-fac-work",
            "released-fac-circuits",
            "free-switch-drives",
            "smooth-current-equations",
            "paired-current-refinements",
            "current-pair-locations",
            "local-current-and-shell-checks",
            "current-and-poloidal-degree",
            "longitude-survey",
            "ring-response-limit",
            "narrow-footprint-work",
            "projected-switch-work",
            "sector-circuits",
            "sector-energy-floor",
            "source-and-field-orders",
            "joint-fac-circuits",
            "fac-mode-voltages",
            "fac-source-split",
        ],
    )
    p.add_argument(
        "source",
        type=Path,
        help="Evidence folder, or the measured voltage packet for crossed-space.",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--solution", type=Path, help="Include the re-solved matched current rates.")
    p.add_argument(
        "--next-response", type=Path, help="Include the second matched current-response solve."
    )
    p.add_argument(
        "--joined-responses", type=Path, help="Show both measured response spaces together."
    )
    p.add_argument("--switch-sizes", type=int, nargs="+", default=[51, 63])
    p.add_argument(
        "--current-equations",
        nargs="+",
        type=Path,
        help="Individual equations for each current trial.",
    )
    p.add_argument(
        "--fac-circuits", type=Path, help="Geographic circuits after releasing the FACs."
    )
    p.add_argument("--enclosures", type=Path, help="Ampère checks on the same current states.")
    p.add_argument("--response-checks", nargs=3, type=Path, metavar=("PERIODIC", "BOTH", "BLIND"))
    a = p.parse_args()
    if a.comparison == "closed-current-response":
        if not a.response_checks:
            p.error("Supply --response-checks PERIODIC BOTH BLIND.")
        closed_current_response(a.source, *a.response_checks, a.output)
    elif a.comparison == "coarse-ring-contributions":
        if a.fac_circuits is None:
            p.error("Supply --fac-circuits measured on the same free rate.")
        coarse_ring_contributions(a.source, a.fac_circuits, a.output, a.next_response)
    elif a.comparison == "broad-current-refinement":
        if a.next_response is None:
            p.error("Supply --next-response for the nested trial with the targeted currents.")
        broad_current_refinement(a.source, a.next_response, a.output)
    elif a.comparison == "source-work-convergence":
        source_work_convergence(a.source, a.output)
    elif a.comparison == "periodic-work-landscape":
        if a.fac_circuits is None:
            p.error("Supply the independently measured --fac-circuits on the same trial.")
        periodic_work_landscape(a.source, a.fac_circuits, a.output)
    elif a.comparison == "current-space":
        current_space(a.source, a.output)
    elif a.comparison == "radial-work":
        radial_work(a.source, a.output)
    elif a.comparison == "footprint-scales":
        footprint_scales(a.source, a.output)
    elif a.comparison == "projected-circuits":
        projected_circuits(a.source, a.output)
    elif a.comparison == "patch-placement":
        patch_placement(a.source, a.output)
    elif a.comparison == "closed-voltage-scales":
        closed_voltage_scales(a.source, a.output)
    elif a.comparison == "bisected-apex":
        bisected_apex(a.source, a.output)
    elif a.comparison == "solved-field":
        solved_field(a.source, a.output)
    elif a.comparison == "crossed-fields":
        crossed_fields(a.source, a.output)
    elif a.comparison == "matched-longitude":
        matched_longitude(a.source, a.output, a.solution)
    elif a.comparison == "inner-fac":
        inner_fac(a.source, a.output)
    elif a.comparison == "cap-source":
        cap_source_work(a.source, a.output)
    elif a.comparison == "resolved-circuits":
        resolved_circuits(a.source, a.output)
    elif a.comparison == "compact-field-switch":
        compact_field_switch(a.source, a.output)
    elif a.comparison == "radial-field-error":
        radial_field_error(a.source, a.output)
    elif a.comparison == "fixed-drive-fields":
        fixed_drive_fields(a.source, a.output)
    elif a.comparison == "held-out-voltage-budget":
        held_out_voltage_budget(a.source, a.output)
    elif a.comparison == "source-shape-budget":
        source_shape_budget(a.source, a.output)
    elif a.comparison == "compensated-switch":
        compensated_switch(a.source, a.output)
    elif a.comparison == "separated-switch":
        separated_switch(a.source, a.output)
    elif a.comparison == "equilibrium-circuits":
        equilibrium_circuits(a.source, a.output)
    elif a.comparison == "common-field-switch":
        common_field_switch(a.source, a.output)
    elif a.comparison == "screened-current-response":
        screened_current_response(a.source, a.output, a.next_response)
    elif a.comparison == "closed-fac-work":
        closed_fac_work_spectrum(a.source, a.output)
    elif a.comparison == "released-fac-circuits":
        released_fac_circuits(a.source, a.output)
    elif a.comparison == "free-switch-drives":
        free_switch_drives(a.source, a.next_response, a.output)
    elif a.comparison == "smooth-current-equations":
        smooth_current_equations(a.source, a.output, a.switch_sizes)
    elif a.comparison == "current-and-poloidal-degree":
        if a.solution is None:
            p.error("Supply --solution from the crossed current and degree re-solves.")
        current_and_poloidal_degree(a.solution, a.source, a.output, a.switch_sizes)
    elif a.comparison == "longitude-survey":
        longitude_survey(a.source, a.output, a.switch_sizes, a.fac_circuits)
    elif a.comparison == "ring-response-limit":
        ring_response_limit(a.source, a.output, a.fac_circuits)
    elif a.comparison == "joint-fac-circuits":
        if a.solution is None:
            p.error("Supply the geographic measurement on the same rates.")
        joint_fac_circuits(a.source, a.solution, a.output)
    elif a.comparison == "source-and-field-orders":
        if a.next_response is None or a.solution is None:
            p.error("Supply the FAC energy and fixed-drive packets for this current space.")
        source_and_field_orders(a.source, a.next_response, a.solution, a.output)
    elif a.comparison == "projected-switch-work":
        projected_switch_work(a.source, a.output)
    elif a.comparison == "sector-circuits":
        sector_circuits(a.source, a.output)
    elif a.comparison == "sector-energy-floor":
        if a.fac_circuits is None:
            p.error("Supply the independently measured rings with --fac-circuits.")
        sector_energy_floor(a.source, a.fac_circuits, a.output)
    elif a.comparison == "narrow-footprint-work":
        if a.solution is None or a.next_response is None or len(a.switch_sizes) != 2:
            p.error("Supply both named current checks, paired band work and both current counts.")
        narrow_footprint_work(a.source, a.next_response, a.solution, a.output, a.switch_sizes)
    elif a.comparison == "fac-mode-voltages":
        fac_mode_voltages(a.source, a.output)
    elif a.comparison == "fac-source-split":
        if a.next_response is None or a.fac_circuits is None:
            p.error("Supply both the original-current and the raw-FAC circuit measurements.")
        fac_source_split(a.source, a.next_response, a.fac_circuits, a.output)
    elif a.comparison == "local-current-and-shell-checks":
        if a.enclosures is None:
            p.error("Supply --enclosures from the same free re-solves.")
        local_current_and_shell_checks(a.source, a.enclosures, a.output)
    elif a.comparison == "current-pair-locations":
        if a.solution is None or not a.current_equations:
            p.error("Supply --solution and --current-equations for the same physical switch.")
        current_pair_locations(a.source, a.solution, a.current_equations, a.output)
    elif a.comparison == "paired-current-refinements":
        if a.fac_circuits is None:
            p.error("Supply the independently measured --fac-circuits for the other refinement.")
        paired_current_refinements(
            a.source, a.fac_circuits, a.output, a.solution, a.next_response, a.joined_responses
        )
    else:
        crossed_space(a.source, a.output)
