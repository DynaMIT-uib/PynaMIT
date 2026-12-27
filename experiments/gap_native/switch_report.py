"""Collect independent drive, current and magnetic resolution tests."""

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).parent / "results"


def read(path):
    """Read one completed native measurement."""
    return json.loads(path.read_text())


def poles(root):
    """Retain both parts of complex amplitudes and each control."""
    return dict(
        period_s=180,
        wind_m_s=100,
        signs=["east", "west"],
        legs=["south", "north"],
        complex_pair=["real", "imaginary"],
        dipole_rules=["finer", "finer", "finer", "fine"],
        dipole_level=[
            "magnetic",
            "cap",
            "closed",
            "load_degree",
            "upper_rows",
            "lower_rows",
            "stream",
        ],
        dipole=read(root / "dipole.json"),
        igrf_terms=["moving endpoint", "resistance gradient", "tilt gradient"],
        igrf=read(root / "igrf.json"),
        cap_refinement=read(root / "cap" / "r24" / "cap.json"),
    )


def repeated_loops(root, edge):
    """Compare m=u=12 on the same physical meridians and paths."""
    from experiments.gap_native import order_voltages as V
    from experiments.gap_native import switch_voltages as W

    old = edge / "batch" / "igrf"
    last = (60, 64, 44)
    upper = (84, 96, 64)
    surface = (84, 96)
    left = V.leg_integral(old, 2, *last)[:, -4:]
    right = V.leg_integral(root / "frozen" / "igrf", 2, *upper)[:, -4:]
    result = {}
    for width in V.WIDTHS:
        original = V.loops(old, surface, last, width, 16)[:, -4:]
        for factor, legs in ((-1, left), (1, right)):
            count = legs.shape[-1]
            diff = legs - np.roll(legs, -int(width * count / 360), axis=-1)
            delta = factor * diff[..., :: count // 16]
            original[:2, :, 3:] += delta
            original[:2, :, 2] += delta[:, :, 0] - delta[:, :, 3]
        new, _ = W.residuals(root / "igrf", surface, (last, upper), width)
        change = V.measures(new[:, :4], original)
        result[str(width)] = {family: change[family]["observer"] for family in V.FAMILIES}
    return result


def increment_correction(change, work):
    """Reoptimize the three measured increments at fixed drive.

    The first column is the full response, the remaining ones
    its H-orthogonal increments. The applied load is unchanged.
    The new work matrix in the increment space is the original
    diagonal plus the restriction of the toroidal work change.
    """
    norm = np.sqrt(work)
    matrix = np.eye(len(work)) + change[1:, 1:] / np.outer(norm, norm)
    return np.linalg.solve(matrix, -change[1:, 0] / norm) / norm


def longitude_sensitivity(root):
    """Measure the effect of longitude quadrature on saved modes."""
    from experiments.gap_native import order_voltages as V
    from experiments.gap_native import switch_voltages as W
    from experiments.gap_native.wind_history import response_work

    source = root / "igrf"
    names = read(source / "cases.json")
    folder = root / "history" / "combined"
    work = response_work(root)
    rules = (40, 52, 64)
    forms = [sum(np.load(folder / f"work-{lon}-{j}.npy") for j in range(20)) for lon in rules]
    with np.load(folder / "magnetic.npz") as data:
        toroidal = np.load(root / "r24" / "toroidal.npy")
        x = data["rate"][: len(toroidal), -len(work) :].real
    radial = (forms[0].diagonal() - np.sum(x * (toroidal @ x), axis=0)) / work
    report = {}
    for lon, matrix in zip(rules[1:], forms[1:], strict=True):
        change = matrix - forms[0]
        coeff = []
        for k in range(4):
            ids = np.r_[k, 12 + k : 24 : 4]
            coeff.append(increment_correction(change[np.ix_(ids, ids)], work[ids[1:]]))
        report[lon] = dict(
            work_relative=(change.diagonal() / work).reshape(-1, 4).tolist(),
            coefficient=np.array(coeff).T.tolist(),
            voltage_relative={},
        )
    for width in V.WIDTHS:
        measured, _ = W.residuals(source, (84, 96), ((60, 64, 44), (84, 96, 64)), width)
        levels = []
        for m in (12, 14, 16, 18):
            i = 4 * names.index(f"n16u18m{m}")
            levels.append(measured[:, i : i + 4])
        increments = np.diff(levels, axis=0)
        for result in report.values():
            delta = np.einsum("ik,ivkjs->vkjs", result["coefficient"], increments)
            metrics = V.measures(levels[-1], levels[-1] + delta)
            result["voltage_relative"][width] = {
                family: metrics[family]["observer"] for family in V.FAMILIES
            }
    return dict(
        longitudes=rules,
        rule=[44, 32, 20],
        reference=40,
        radial_80_to_20_relative=radial.reshape(-1, 4).tolist(),
        restricted_to="n16 u18, three consecutive two-order increments per drive",
        cases=report,
    )


def fitted_decay(levels):
    """Fit an exponential to each sequence of energy increments."""
    result = {}
    for first in (12, 13, 14):
        data = [row for row in levels if row["m"] >= first]
        orders = np.asarray([row["m"] for row in data])
        increment = np.asarray([row["jump_J"] + row["rate_J_s2"] for row in data]) * np.asarray(
            [row["fraction"] for row in data]
        )
        slope, offset = np.polyfit(orders, np.log(increment), 1)
        ratio = increment[1:] / increment[:-1]
        result[first] = dict(
            factor=np.exp(slope).tolist(),
            largest_ratio=ratio.max(axis=0).tolist(),
            rms_log_error=np.sqrt(
                ((np.log(increment) - orders[:, None] * slope - offset) ** 2).mean(axis=0)
            ).tolist(),
        )
    return result


def measurements(root, edge):
    """Compare residuals, work, fitted levels and observer effects."""
    switches = {}
    for n, u in ((16, 12), (16, 14), (16, 16), (16, 18), (20, 18), (24, 18)):
        key = f"n{n}u{u}"
        switches[key] = read(root / f"{key}.json")
        if u == 18:
            switches[key]["fit"] = fitted_decay(switches[key]["levels"])
    earlier = read(edge / "batch" / "driven" / "igrf" / "solution.json")["energy_J"]
    first = switches["n16u12"]["levels"][-1]
    repeat = np.array(first["jump_J"] + first["rate_J_s2"]) / earlier - 1
    state = read(root / "current.json")
    history = root / "history"
    loss = np.array(state["load_MW"])
    for rows, cols in ((72, 64), (84, 96)):
        with np.load(history / "igrf" / f"sixteenths-{rows}-{cols}.npz") as arcs:
            measured = 0.5e-6 * arcs["work"]
            state[f"surface_{rows}"] = dict(
                ideal_V_m=arcs["ideal"].tolist(),
                difference_MW=(measured - loss).tolist(),
                positive_time_relative=(measured[2:] / loss[2:] - 1).tolist(),
            )
    for rows, cols in ((72, 48), (84, 64)):
        state[f"boundaries_{rows}_{cols}"] = read(
            history / "igrf" / f"boundaries-{rows}-{cols}.json"
        )
    state["energy"] = read(history / "energy.json")
    lower = root / "lower"
    return dict(
        epoch=2020.0,
        drives=["10 nT jump 1", "10 nT jump 2", "1 kV switch 1", "1 kV switch 2"],
        levels="n magnetic degree, u upper longitude order, m aligned longitude order",
        history_columns="east, west repeated at each time",
        magnetic_components=["gap", "lower", "upper"],
        response_energy_rows=["n16", "n20", "n24", "m14-m12", "m16-m14", "m18-m16"],
        toroidal_longitudes=[28, 40],
        repeat_work_relative=repeat.tolist(),
        repeat_voltage_relative=repeated_loops(root, edge),
        longitude=longitude_sensitivity(root),
        frozen=read(root / "frozen" / "comparison.json"),
        magnetic=switches,
        voltage=read(root / "voltages.json"),
        wind_degree=[read(lower / f"k{k}.json") for k in (24, 26)],
        lower_change=read(lower / "lower.json"),
        history=state,
    )


def figure(data, output):
    """Compare the switch and wind refinements in their own norms."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    from experiments.gap_native.common_report import save_figure

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.7), layout="constrained")
    blue, teal, ochre = "#194e79", "#007968", "#b54d16"
    a.set_title("A   Closed loops after voltage step 2", loc="left", weight="bold", pad=12)
    a.set_ylabel("RMS loop voltage (% of magnetic scale)")
    a.set_xlabel("Aligned-current longitude order")
    orders = [12, 14, 16, 18]
    runs = data["voltage"]["runs"]
    for width, marker, color in (("90", "o", blue), ("45", "s", ochre), ("22.5", "^", teal)):
        values = [runs[f"n16u18m{m}"][width]["closed"]["rms"][3] * 100 for m in orders]
        a.plot(orders, values, marker=marker, color=color, label=width + "°", lw=1.8)
    a.set_xticks(orders)
    a.set_ylim(0.003, 0.24)
    a.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    a.axhline(0.1, color="#84433d", ls="--", lw=1.2)
    a.text(17.92, 0.109, "0.1% limit", ha="right", color="#84433d", fontsize=10)
    a.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    b.set_title("B   Periodic response to travelling winds", loc="left", weight="bold", pad=12)
    b.set_xlabel("Magnetic degree")
    b.set_ylabel("Change (% of inductive correction)")
    values = data["wind_degree"][-1]["levels"]
    degrees = [entry["degree"] for entry in values[1:]]
    for j, (name, color, marker) in enumerate((("Eastward", blue, "o"), ("Westward", ochre, "s"))):
        steps = [entry["relative_step"][j] * 100 for entry in values[1:]]
        lower = [data["lower_change"][str(n)][j] * 100 for n in degrees]
        b.plot(degrees, steps, marker=marker, color=color, lw=1.8, label=name)
        b.plot(degrees, lower, color=color, ls=":", marker=marker, mfc="white", lw=1.4)
    b.set_xticks(degrees, ["12 → 16", "16 → 20", "20 → 24"])
    b.set_ylim(0.00009, 0.46)
    b.set_yticks([0.0001, 0.001, 0.01, 0.1])
    b.text(20, 0.00075, "Lower order 24 → 26", ha="center", color="#364451", fontsize=10)
    b.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    for ax in (a, b):
        ticks = ax.get_yticks()
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d8dee5", lw=0.7)
        ax.set_axisbelow(True)
        ax.margins(x=0.1)
    save_figure(fig, output)


def current_figure(data, output):
    """Show the two determinations of the grazing current."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from experiments.gap_native.common_report import save_figure

    cases = data["cap_refinement"]["cases"]
    degrees = [x["cap"] for x in cases]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharey=True, layout="constrained")
    colors = ("#194e79", "#b54d16")
    axes[0].set_ylabel("RMS radial current density (nA/m²)")
    for j, (ax, label) in enumerate(zip(axes, ("Southern leg", "Northern leg"), strict=True)):
        ax.set_title(label, loc="left", weight="bold")
        ax.set_xlabel("Cap polynomial degree")
        ax.set_xticks(degrees[::2] + degrees[-1:])
        ax.set_ylim(0.0, 0.145)
        for k, color in enumerate(colors):
            measured = [x["current_nA_m2"][j][k] for x in cases]
            expected = [x["predicted_nA_m2"][j][k] for x in cases]
            ax.plot(degrees, measured, color=color, marker=("o", "s")[k], ms=5, lw=1.6)
            ax.plot(degrees, expected, color=color, ls="--", lw=1.5)
        ax.grid(axis="y", color="#d8dee5", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    legend = [
        Line2D([], [], color=colors[0], marker="o", label="Eastward"),
        Line2D([], [], color=colors[1], marker="s", label="Westward"),
        Line2D([], [], color="#34424d", label="Cap current"),
        Line2D([], [], color="#34424d", ls="--", label="Field prediction"),
    ]
    fig.legend(handles=legend, ncol=4, frameon=False, loc="outside lower center")
    save_figure(fig, output)


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    if stage == "archive":
        for name, values in (
            ("common_pole", poles(root)),
            ("switch_orders", measurements(root, Path(args[0]))),
        ):
            (RESULTS / f"{name}_2026-12-15.json").write_text(
                json.dumps(values, indent=2, allow_nan=False) + "\n"
            )
    elif stage == "current":
        current_figure(read(RESULTS / "common_pole_2026-12-15.json"), root)
    elif stage == "figure":
        figure(read(RESULTS / "switch_orders_2026-12-15.json"), root)
    else:
        raise ValueError(stage)
