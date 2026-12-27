"""Separate row integration from current resolution for the winds."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh

from experiments.gap_native.changing_report import recover, upper
from experiments.gap_native.magnetic_resolution import changes, rms

WIND = "wind-12-28.npz"


def compare(first, last):
    """Compare all free currents and six wind states on both legs."""
    with np.load(first / "system.npz") as a, np.load(last / "system.npz") as b:
        for name in ("D", "f", "ordinary_direct", "line"):
            np.testing.assert_array_equal(a[name], b[name])
        H = b["H"]
        delta = a["H"] - H
        scale = np.sqrt(H.diagonal())
        for array in (H, delta):
            array /= scale
            array /= scale[:, None]
        spectrum = eigvalsh(delta, H)
        del H, delta
    report = changes(first / WIND, last / WIND)
    report["energy_extremes"] = spectrum[[0, -1]].tolist()
    print(first.name, last.name, report["energy_extremes"], 1e3 * np.array(report["direct"]))
    return report


def wind(base, folder, *, reconstruction=None):
    """Evaluate the endpoint, the lines and the work balance."""
    with np.load(folder / WIND) as state, np.load(base / "check" / "wind-20-16-48-12.npz") as ref:
        result = upper(state, ref, 12, 28)
        x = np.vstack((state["free"], state["magnetic"]))
        with np.load(folder / "system.npz") as system:
            _, result["power"] = recover(
                base, base, x, state["rate"], system, reconstruction=reconstruction
            )
        difference = state["direct"] - state["voltage"]
        modes = np.fft.fft(difference, axis=1) / difference.shape[1]
        high = np.abs(np.fft.fftfreq(difference.shape[1], 1 / difference.shape[1])) >= 10
        result["fraction_squared_order_10_up"] = (
            np.sum(abs(modes[:, high]) ** 2, axis=(0, 1)) / rms(difference) ** 2 / 2
        ).tolist()
        print(folder.name, "error pA/m²", 1e3 * np.asarray(result["error_nA_m2"]))
        print("high m fraction", result["fraction_squared_order_10_up"])
    return result


def reciprocal(columns):
    """Swap the source and observer on one shell at fixed locations.

    For each leg pair the rim with two ordinary rows, and two
    distinct ordinary rows with one another. Test identical real
    harmonics of unit rms through order 12 in the two directions.
    """
    from experiments.gap_native import apex_shells as A
    from experiments.gap_native import cap_triangle as T
    from experiments.gap_native import row_work
    from experiments.gap_native.igrf_pairing import RI, RM, fields
    from pynamit.simulation.electrodynamics import gap_inductance as G

    field, _ = fields(fixed_igrf=True)
    radius = (RI + RM) / 2
    rows = 8
    z = np.r_[0.0, G._unit_gauss(rows)[0]]
    lon = 360 * np.arange(columns) / columns
    angle = np.deg2rad(lon[:, None]) * np.arange(1, 13)
    currents = np.column_stack(
        (np.ones(columns), np.sqrt(2) * np.cos(angle), np.sqrt(2) * np.sin(angle))
    )
    currents *= 2 * np.pi / columns
    crossings, _ = A.shell_rows(field, RM, 1, rows, columns, [radius], rim=True)
    label = T.labels(radius, z, lon)
    report = {}
    for side, grid in zip(("south", "north"), next(crossings), strict=True):
        points = G._shell_vectors(grid).reshape(len(z), columns, 3)
        for first, last in ((0, 1), (0, 4), (3, 4)):
            pair = []
            for i, j in ((first, last), (last, first)):
                potential = row_work.correction(
                    points[i], label[i], currents.T, columns, targets=(points[j], label[j])
                )
                pair.append(currents.T @ potential)
            error = pair[0] - pair[1].T
            report[f"{side} {first}-{last}"] = dict(
                absolute=np.linalg.norm(error),
                relative=np.linalg.norm(error) / np.linalg.norm(pair[0]),
            )
    return report


def archive(base, out, destination):
    """Keep the independent integration changes and physical checks."""
    fine = out / "g112"
    product = json.loads((fine / "winds.json").read_text())
    references = {}
    for n, src in ((80, base), (112, base / "r112")):
        prior = json.loads((src / "winds.json").read_text())
        if prior["cases"] != product["cases"]:
            raise ValueError("Incompatible winds.")
        references[n] = {key: value["error_nA_m2"] for key, value in prior["runs"].items()}
    data = {
        "cases": product["cases"],
        "units": {"direct": "nA/m²", "voltage": "nA/m²", "line": "A per radian"},
        "energy_reference": "Second case in each comparison. For product112.rows use the original 80-row reference as the first case.",
        "sensitivity_columns": [
            "minimum relative energy",
            "maximum relative energy",
            "Frobenius norm after scaling by the fine diagonal",
        ],
        "gauss_error_nA_m2": references,
        "response": json.loads((out / "response.json").read_text()),
        "angular": json.loads((out / "angular.json").read_text()),
        "sensitivity": {},
        "changes": {},
        "controls": {},
        "product112": product,
        "step_residual": {
            "cases": product["cases"][1:],
            "current_unit": "nA/m²",
            "by_cap_degree": {
                degree: json.loads((fine / f"split-{degree}.json").read_text())
                for degree in (24, 26, 28)
            },
        },
        "surface": json.loads((fine / "surface.json").read_text()),
        "biot": json.loads((fine / "biot.json").read_text()),
    }
    for tag in ("80-32", "112-64"):
        with np.load(out / f"coefficient-{tag}.npz") as study:
            data["sensitivity"][tag] = {
                label: values.tolist()
                for label, values in zip(
                    ("measured", "predicted", "remainder"), study["results"], strict=True
                )
            }
    for trial in ("g80", "g112", "t48", "t64", "t48/both", "t64/both"):
        data["controls"][trial] = json.loads((out / trial / "endpoint.json").read_text())
    for key in ("prior", "old112", "product", "one_side", "both48", "both64", "triangles"):
        data["changes"][key] = json.loads((out / f"{key}.json").read_text())
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def figure(source, output, preview):
    """Compare the two integration rules across cap degrees."""
    import matplotlib.pyplot as plt

    from experiments.gap_native.changing_report import CAPS

    study = json.loads(source.read_text())
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cap_work", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained", sharey=True)
    for case, (ax, title) in enumerate(
        zip(axes, ("Eastward wind", "Westward wind"), strict=True), 1
    ):
        ax.set_title(title, loc="left", weight="bold", pad=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae3e5", lw=0.7)
        for rows, color, marker in (("80", "#6e7c91", "s"), ("112", "#a9492a", "o")):
            curves = study["gauss_error_nA_m2"][rows]
            ax.plot(
                CAPS,
                [1e3 * curves[f"12-{p}"][case] for p in CAPS],
                color=color,
                marker=marker,
                ls="--",
                lw=1.6,
                ms=5,
                label=f"Gauss, {rows} rows",
            )
        results = study["product112"]["runs"]
        ax.plot(
            CAPS,
            [1e3 * results[f"12-{p}"]["error_nA_m2"][case] for p in CAPS],
            color="#006866",
            marker="D",
            ms=5,
            lw=2,
            label="Product integration, 112 rows",
        )
        ax.set_xlabel("Cap polynomial degree")
        ax.set_xticks(CAPS)
        ax.set_yscale("log")
        ticks = [0.1, 0.2, 0.5, 1, 2, 4]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(0.1, 5)
        ax.minorticks_off()
    axes[0].set_ylabel("Radial current discrepancy (pA/m²)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncol=3
    )
    fig.savefig(output, metadata={"Date": None})
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))
    fig.savefig(preview, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    stage, root, dest, *args = sys.argv[1:]
    base, out = Path(root), Path(dest)
    if stage == "archive":
        archive(base, out, Path(args[0]))
    elif stage == "figure":
        figure(base, out, Path(args[0]))
    elif stage == "angular":
        values = {n: reciprocal(n) for n in (32, 48, 64, 96)}
        for n, checks in values.items():
            print("Reciprocity", n, max(report["relative"] for report in checks.values()))
        (out / "angular.json").write_text(json.dumps(values, allow_nan=False) + "\n")
    elif stage == "wind":
        for tag in args:
            report = wind(base, out / tag)
            (out / tag / "endpoint.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    elif stage == "compare":
        first, last, name = args
        report = compare(Path(first), Path(last))
        (out / f"{name}.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    else:
        raise ValueError(stage)
