"""Archive the matched winds and the separate refinement checks.

All powers are time means in MW. Static IGRF ranges are extrema
over frozen orientation. The trace numbers are RMS over apex
longitude of complex amplitudes, without time averaging.
"""

import json
import sys
from pathlib import Path

import numpy as np

REGIONS = ("closed", "caps", "global", "interior")
DIPOLE = (
    "dip24",
    "dip48",
    "dip80",
    "dip96",
    "dipclosed",
    "dipload",
    "dip21l24",
    "dipcap",
    "dip24l26",
    "dip24l28",
    "dipfine",
    "dip24l40",
    "dip30l40",
)
IGRF = (
    "deg24",
    "fine24",
    "rule48",
    "deg48",
    "check48",
    "again48",
    "wide48",
    "deg80",
    "wide80",
    "w4-18-24",
    "w6-18-24",
    "w8-12-10",
    "w8-15-10",
    "w8-18-10",
    "w8-18-16",
    "w8-12-24",
)
RESULT = Path(__file__).parent / "results" / "common_surface_2026-12-14.json"


def wind_table(folder, replay):
    """Summarize both models on identical footprints."""
    rows = {}
    for label in ("dip24", "dip48", "dip80", "dip96"):
        data = json.loads((folder / f"{label}.json").read_text())
        for variant in ("reference", "common"):
            d = data[variant]
            rows[label + "_" + variant] = {
                name: [d[w][name + "_MW"] for w in ("frozen", "east", "west")]
                for name in (*REGIONS, "load")
            }
    for label, tag in (("deg24", "degree-24"), ("deg48", "degree-48"), ("deg80", "upper-2")):
        for variant, path in (
            ("reference", replay / f"{tag}-directions.json"),
            ("common", folder / label / "report.json"),
        ):
            d = json.loads(path.read_text())
            rows[label + "_" + variant] = {
                name: [d[name][w + "_MW"] for w in ("frozen", "travelling", "westward")]
                for name in REGIONS
            }
            rows[label + "_" + variant].update(
                load=d["load_MW"],
                wind=d["wind_MW"],
                closed_static_range=d["closed"]["range_MW"],
                hall_difference=d["hall_contrast_MW"],
            )
        for name in REGIONS:
            np.testing.assert_allclose(
                rows[label + "_common"][name][0], rows[label + "_reference"][name][0], rtol=1e-8
            )
    for row in rows.values():
        np.testing.assert_allclose(np.add(row["closed"], row["caps"]), row["global"], rtol=1e-12)
    return rows


def refinement(folder):
    """Keep local amplitudes apart from integrated work."""
    results = {}
    fields = (
        "magnetic_degree",
        "current_order",
        "cap_degree",
        "closed_count",
        "load_order",
        "load_degree",
        "frozen_closed_MW",
        "east_closed_MW",
        "west_closed_MW",
        "east_total_MW",
        "west_total_MW",
        "max_balance_error",
        "max_voltage_error",
        "scaled_K_error",
    )
    trace_fields = (
        "south_mVm",
        "north_mVm",
        "difference_mVm",
        "max_fit_change_mVm",
        "relative_flux_error",
        "load_MW",
        "unused_circulation_MW",
        "ideal_error",
        "load_work_error",
        "faraday_work_error",
        "relative_monopole",
    )
    trace = {}
    for tag in DIPOLE:
        d = json.loads((folder / f"{tag}.json").read_text())
        runs = [d["common"][w] for w in ("frozen", "east", "west")]
        results[tag] = [
            d["degree"],
            1,
            d["cap"],
            d["closed"],
            1,
            d["load_degree"],
            *(w["closed_MW"] for w in runs),
            *(w["global_MW"] for w in runs[1:]),
            max(w["work_error"] for w in runs),
            max(w["residual"] for w in runs),
            d["work_error"],
        ]
    for tag in IGRF:
        d = json.loads((folder / tag / "report.json").read_text())
        results[tag] = [
            d["magnetic_degree"],
            *d["space"],
            *d["load_order_degree"],
            *(d["closed"][w + "_MW"] for w in ("frozen", "travelling", "westward")),
            *(d["global"][w + "_MW"] for w in ("travelling", "westward")),
            max(d["work_error"]),
            max(d["residual"]),
            d["stiffness_max_scaled"],
        ]
    for tag in (*DIPOLE, *IGRF):
        if tag in ("fine24", "again48", "rule48"):
            continue
        samples = [96] if tag == "wide80" else [80]
        if tag in ("dipfine", "deg80"):
            samples.append(112)
        for count in samples:
            key = f"{tag}.trace-{count}"
            data = json.loads((folder / f"{key}.json").read_text())
            trace[key] = {}
            for w, d in data.items():
                trace[key][w] = [
                    *d["limit_mVm"],
                    d["difference_mVm"],
                    max(d["fit_change_mVm"]),
                    d["relative_jump_error"],
                    d["load_MW"],
                    d["discarded_MW"],
                    d["ideal_relative"],
                    d["load_work_error"],
                    d["faraday_work_error"],
                    d["monopole_relative"],
                ]
                if max(d["load_work_error"], d["faraday_work_error"], d["ideal_relative"]) > 1e-7:
                    raise ValueError(f"Unresolved total field work for {key}.")
    return dict(columns=fields, runs=results, trace_columns=trace_fields, trace=trace)


def compact(data):
    """Round the diagnostic rows, preserving small errors."""
    if isinstance(data, dict):
        return {key: compact(value) for key, value in data.items()}
    if isinstance(data, (tuple, list)):
        return [compact(value) for value in data]
    return float(f"{data:.10g}") if isinstance(data, float) else data


def figure(rows, output):
    """Show absolute regional heating with common scales throughout."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ["#006b73", "#c3d7e6"]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 5.7), sharex=True, sharey=True)
    for i, (tag, field) in enumerate((("dip80", "Dipole"), ("deg80", "IGRF 2020"))):
        for j, (model, name) in enumerate(
            (("reference", "Curl-free sheet"), ("common", "Common current"))
        ):
            ax = axes[i, j]
            row = rows[tag + "_" + model]
            offsets = np.zeros(3)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e1e6ea", lw=0.7)
            for region, color, ink in zip(
                ("closed", "caps"), colors, ("white", "#163147"), strict=True
            ):
                power = np.asarray(row[region]) * 1e-3
                ax.barh([2, 1, 0], power, left=offsets, color=color, height=0.68)
                for k, value in enumerate(power):
                    ax.text(
                        offsets[k] + value / 2,
                        2 - k,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontsize=8 if value < 2 else 9,
                        color=ink,
                    )
                offsets += power
            for k, value in enumerate(offsets):
                ax.text(
                    value + 0.35,
                    2 - k,
                    f"{value:.1f}",
                    ha="left",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color="#193449",
                )
            ax.set_yticks([2, 1, 0], ["Frozen", "Eastward", "Westward"])
            ax.tick_params(length=0, pad=5, labelsize=10, colors="#193449")
            ax.spines[:].set_visible(False)
            ax.set_title(field + "   /   " + name, loc="left", fontsize=12, color="#193449")
            ax.set_xlim(0, 26)
            ax.set_xticks(range(0, 26, 5))
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.13, top=0.83, hspace=0.38, wspace=0.1)
    fig.text(
        0.11,
        0.93,
        "Joule heating for the 180 s winds",
        fontsize=16,
        weight="bold",
        color="#193449",
    )
    fig.legend(
        handles=[
            Patch(color=c, label=n) for c, n in zip(colors, ("Closed lines", "Caps"), strict=True)
        ],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.985),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.11,
        0.02,
        "Mean power (GW)     •     Totals at right     •     Frozen values averaged over wind orientation",
        fontsize=10,
        color="#385165",
    )
    save_figure(fig, output)


def edges(output):
    """Compare the physical radial jump and lower voltage mismatch."""
    import matplotlib.pyplot as plt

    rim = json.loads(RESULT.with_name("rim_igrf_2026-12-14.json").read_text())
    test = json.loads(RESULT.with_name("common_verification_2026-12-14.json").read_text())
    # Sum both complex terms before taking the amplitude.
    field = np.asarray(rim["profile_mVm"]).sum(axis=1)
    jump = np.linalg.norm(field[:, 1] - field[:, 0], axis=-1)
    paired = [row for row in test["footprint_128"] if row["magnetic"] == row["lower"]]
    degrees = [row["lower"] for row in paired]
    voltage = np.array([row["voltage_V"] for row in paired]) * 1e-3
    fig, (top, bottom) = plt.subplots(1, 2, figsize=(10.8, 3.85))
    fig.subplots_adjust(left=0.05, right=0.97, bottom=0.18, top=0.76, wspace=0.18)
    ink, quiet = "#172c41", "#506377"
    for ax, title, unit, step in (
        (top, "Upper tangency in IGRF", "Radial field jump (mV/m)", 1),
        (bottom, "Lower cap edge in a dipole", "Quarter-turn voltage mismatch (kV)", 2),
    ):
        ax.spines[:].set_visible(False)
        ax.set_yticks(np.arange(5) * step)
        ax.set_ylim(0, 4 * step)
        ax.tick_params(length=0, labelsize=10, pad=6, colors=quiet)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.75, color="#d5dfe4")
        ax.set_title(title, loc="left", fontsize=14, weight="bold", color=ink, pad=33)
        ax.text(0, 1.065, unit, transform=ax.transAxes, fontsize=10, color=quiet)
    angle = np.linspace(0, 360, jump.shape[-1] + 1)
    for i, (name, color, marker) in enumerate(
        (("Eastward", "#006d73", "o"), ("Westward", "#ab4520", "s"))
    ):
        top.plot(angle, np.r_[jump[i], jump[i, 0]], lw=2.3, color=color)
        bottom.plot(degrees, voltage[:, i], color=color, lw=2, marker=marker, ms=5)
        top.text(26, (3.08, 1.51)[i], name, color=color, weight="bold")
        bottom.text(26, (5.35, 1.35)[i], name, color=color, weight="bold")
    top.set_xticks(np.arange(0, 361, 90))
    top.set_xlim(0, 360)
    top.set_xlabel("Apex longitude (degrees)", color=ink, labelpad=8)
    bottom.set_xticks([16, 48, 80, 112, 128])
    bottom.set_xlim(13, 131)
    bottom.set_xlabel("Magnetic and ionospheric degree", color=ink, labelpad=8)
    save_figure(fig, output)


def ribbons(output):
    """Compare the largest wind residuals for two arc widths."""
    import matplotlib.pyplot as plt

    study = json.loads(RESULT.with_name("lower_reference_2026-12-14.json").read_text())
    dipole = study["dipole"][:4]
    igrf = [case for case in study["igrf"] if case["p"] == 12]

    def peak(case):
        return 100 * max(max(case[key]["rms"]) for key in ("closed", "south", "north"))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.3, 4.2))
    fig.subplots_adjust(left=0.078, right=0.98, bottom=0.20, top=0.74, wspace=0.22)
    ink, quiet = "#172c41", "#506377"
    for ax, title in ((left, "Dipole loop error (%)"), (right, "IGRF loop error (%)")):
        ax.set_title(title, loc="left", fontsize=14, weight="bold", color=ink, pad=39)
        ax.set_yscale("log")
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, labelsize=10, pad=6, colors=quiet)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.75, color="#d5dfe4")
        ax.axhline(0.1, color=quiet, ls="--", lw=1.3)
    degrees = [case["n"] for case in dipole]
    for i, label, color, marker in (
        (0, "Smooth", "#ab4520", "s"),
        (1, "Hall jump", "#516694", "^"),
        (-1, "Free slopes", "#006d73", "o"),
    ):
        y = [peak(case["runs"][i]) for case in dipole]
        left.plot(degrees, y, lw=2.2, marker=marker, ms=6, color=color, label=label)
    left.set_xticks(degrees)
    left.set_ylim(1e-7, 120)
    left.set_yticks(
        [1e-6, 1e-4, 0.01, 0.1, 1, 100], ["0.000001", "0.0001", "0.01", "0.1", "1", "100"]
    )
    left.set_xlabel("Magnetic degree", color=ink, labelpad=9)
    order = [case["m"] for case in igrf]
    for key, label, color, marker in (
        ("eighths", "45°", "#ab4520", "s"),
        ("runs", "90°", "#006d73", "o"),
    ):
        y = [peak(case[key] if key == "eighths" else case[key][-1]) for case in igrf]
        right.plot(order, y, lw=2.2, marker=marker, ms=6, color=color, label=label)
    joined = study["joined"]
    right.plot(
        joined["m"],
        peak(joined["runs"][0]),
        marker="D",
        color="#516694",
        ms=7,
        ls="none",
        label="90° with revised map",
    )
    right.set_xticks(order)
    right.set_ylim(0.075, 12)
    right.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    right.set_xlabel("Maximum field-aligned current order", color=ink, labelpad=9)
    for ax in (left, right):
        ax.legend(
            frameon=False,
            ncol=3,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.005),
            labelcolor=ink,
            handlelength=1.7,
            columnspacing=1.4,
        )
    save_figure(fig, output)


def save_figure(fig, output):
    """Keep the SVG labels editable and the output reproducible."""
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.hashsalt": "gap", "svg.fonttype": "none"}):
        fig.savefig(output, dpi=165, metadata={"Date": None})
    plt.close(fig)
    if output.suffix == ".svg":
        lines = output.read_text().splitlines()
        output.write_text("".join(line.rstrip() + "\n" for line in lines))


if __name__ == "__main__":
    if sys.argv[1] == "ribbons":
        ribbons(Path(sys.argv[2]))
        sys.exit(0)
    if sys.argv[1] == "edges":
        edges(Path(sys.argv[2]))
        sys.exit(0)
    folder, replay = map(Path, sys.argv[1:3])
    matched = wind_table(folder, replay)
    report = dict(
        period_s=180,
        wind_m_s=100,
        alfven_speed_m_s=1e6,
        power_MW_order=["frozen", "east", "west"],
        matched=matched,
        load_resolution=json.loads((folder / "resolution.json").read_text()),
        **refinement(folder),
    )
    RESULT.write_text(json.dumps(compact(report), allow_nan=False, indent=2) + "\n")
    figure(matched, Path(sys.argv[3]))
