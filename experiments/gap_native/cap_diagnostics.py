"""Check the cap endpoint against both voltage and surface divergence.

All solutions retain the same magnetic, longitude, belt and upper
voltage spaces within a series. A new current degree adds one
meridional profile per phase and per cap.
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.gap_native import changing_report as R
from experiments.gap_native import changing_surface, longitude_response
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.cap_extension import CAP, ITEMS
from experiments.gap_native.igrf_pairing import fields
from experiments.gap_native.magnetic_resolution import changes
from experiments.gap_native.regional_response import CASES
from experiments.gap_native.rim_identity import current_indices


def nested(study, root, n):
    """Compare the common subspace against the independent archive."""
    previous = study / ("l48" if n == 16 else "n20")
    folder = root / f"n{n}"
    errors = {}
    with np.load(previous / "system.npz") as old, np.load(folder / "system.npz") as new:
        ids = current_indices(new, S.ALIGNED, CAP, S.CAP, S.ALIGNED, magnetic_count=n * (n + 2))
        if int(old["pivot"]) != int(new["pivot"]):
            raise ArithmeticError("The net current constraint changed pivot.")
        for name in (
            "H",
            "D",
            "f",
            "ordinary_direct",
            "ordinary_M",
            "ordinary_N",
            "inner",
            "line",
            "density",
            "boundary",
            "loss",
        ):
            a = old[name]
            if name in ("H", "D"):
                b = new[name][np.ix_(ids, ids)]
            elif name == "loss":
                free = ids[: len(S.ITEMS) - 1]
                b = new[name][np.ix_(free, free)]
            elif name == "inner":
                b = new[name][ids]
            else:
                b = new[name][..., ids]
            errors[name] = float(np.linalg.norm(a - b) / np.linalg.norm(a))
            del a, b
    wind = "wind-12-28.npz"
    comparison = changes(previous / wind, folder / wind)
    return dict(relative=errors, response=comparison)


def endpoint(base, root, n, p, slopes=36):
    """Test the two rims, power and initial rates at one resolution."""
    folder = root / f"n{n}"
    lift = None
    if n == 16:
        with np.load(folder / "lift.npz") as data:
            lift = dict(data)
    with np.load(folder / "system.npz") as system, np.load(folder / f"wind-12-{p}.npz") as wind:
        with np.load(base / "check" / "wind-20-16-48-12.npz") as ref:
            result = R.upper_laws(wind, ref, S.ALIGNED)
        result["initial"] = longitude_response.initial(system, p, maximum=CAP)
        result["modal"] = json.loads((folder / f"modes-{p}.json").read_text())
        x = np.vstack((wind["free"], wind["magnetic"]))
        sheets, power = R.recover(
            root / "lower",
            root,
            x,
            wind["rate"],
            system,
            reconstruction=lift,
            regions=(("south", slopes), ("belt", 32), ("north", slopes)),
        )
        result["power"] = power
        with np.load(folder / "interior.npz") as interior:
            free = interior["free"]
            amplitude = free @ wind["free"].real + 1j * (free @ wind["free"].imag)
            del free
        with np.load(root / f"s128-{int(system['degree'])}" / "balance.npz") as cfg:
            result["net_A"] = abs(cfg["measured"] @ amplitude).tolist()
        if n == 20 and p in (30, 40):
            np.savez(folder / f"sheets-{p}", amplitude=amplitude, **sheets)
        # Test whether the two traces fail in the same azimuthal
        # harmonics. Combine opposite wavenumbers in the rms.
        spectrum = np.fft.fft(wind["direct"] - wind["voltage"], axis=1, norm="forward")
        order = np.abs(np.fft.fftfreq(spectrum.shape[1], 1 / spectrum.shape[1]))
        result["order_pA_m2"] = [
            (
                1e12 * np.sqrt(np.mean(abs(spectrum[:, order == m]) ** 2, axis=0).sum(axis=0))
            ).tolist()
            for m in range(S.ALIGNED + 1)
        ]
    return result


def sample_lower(root, rows, columns, *, n=20, p=40, destination=None):
    """Trace the six physical currents before forming the stream.

    A real basis for the two spatial phases suffices. This checks
    the particular solution by combining the tubes before closing
    the current, in the opposite order from the matrix assembly.
    """
    from experiments.gap_native import separatrix_refinement as F
    from experiments.gap_native.cap_extension import COUNT

    folder = root / f"check-{rows}" if destination is None else destination
    folder.mkdir(exist_ok=True)
    with np.load(root / f"n{n}" / f"sheets-{p}.npz") as data:
        amplitude = data["amplitude"]
        phases = np.column_stack((amplitude.real, amplitude.imag))
        y = np.eye(amplitude.shape[1])
        lift = np.vstack((y, 1j * y))
        sheets = {
            region: np.vstack((lift, data[region][COUNT:]))
            for region in ("south", "belt", "north")
        }
    F.geometry(
        root,
        folder / "lower",
        rows,
        columns,
        items=S.profiles(True, ITEMS),
        polar=True,
        amplitudes=phases,
    )
    np.savez(folder / "sheets", amplitude=amplitude, **sheets)


def archive(root, study):
    """Retain both failures and improvements under refinement."""
    ranks = list(range(28, 41, 2))
    series = {}
    for location, lower, upper, magnetic in (
        (root, 36, 48, 16),
        (root, 36, 48, 20),
        (root / "fine", 48, 48, 16),
        (root / "fine", 48, 48, 20),
        (root / "upper60", 48, 60, 16),
        (root / "upper60", 48, 60, 20),
    ):
        folder = location / f"n{magnetic}"
        runs = {p: json.loads((folder / f"laws-{p}.json").read_text()) for p in ranks}
        if magnetic == 20:
            for p in (36, 40) if upper == 60 else (30, 40):
                if upper == 48:
                    runs[p]["footprint"] = json.loads((folder / f"footprint-{p}.json").read_text())
                runs[p]["upper_tests"] = {
                    rows: json.loads((location / f"surface-{p}-{rows}.json").read_text())
                    for rows in (128, 160)
                }
        for a, b in zip(ranks[:-1], ranks[1:], strict=True):
            runs[b]["change_from_previous"] = changes(
                folder / f"wind-12-{a}.npz", folder / f"wind-12-{b}.npz"
            )
        for p in ranks:
            name = f"wind-12-{p}.npz"
            if magnetic == 20:
                runs[p]["change_from_magnetic_16"] = changes(
                    location / "n16" / name, folder / name
                )
            if upper == 60:
                previous = root / "fine" / f"n{magnetic}" / name
                runs[p]["change_from_voltage_48"] = changes(previous, folder / name)
        series[f"{lower}-{upper}-{magnetic}"] = runs
    steady = {}
    for degree in (28, 32, 36, 40, 44, 48):
        path = root if degree < 40 else root / "fine"
        steady[degree] = json.loads((path / f"steady-{degree}.json").read_text())
    checks = {
        key: json.loads((root / f"{key}.json").read_text())
        for key in (
            "toroidal",
            "sources",
            "balance",
            "voltage",
            "nested-16",
            "nested-20",
            "replace-16",
            "replace-20",
        )
    }
    checks["biot_savart"] = json.loads((root / "upper60" / "biot.json").read_text())
    checks["lower_tests"] = {
        r: json.loads((root / "upper60" / f"check-{r}" / "footprint.json").read_text())
        for r in (112, 144)
    }
    checks["modal_vs_exponential"] = changes(
        study / "n20" / "wind-12-28.npz", root / "control" / "wind-12-28.npz"
    )
    checks["independent_steady_60"] = json.loads(
        (root / "upper60" / "voltage-60.json").read_text()
    )
    checks["upper_48_to_60"] = json.loads((root / "fine" / "voltage-60.json").read_text())
    return dict(
        cases=CASES,
        aligned_order=S.ALIGNED,
        cap_degrees=ranks,
        checks=checks,
        steady_lower_slopes=steady,
        series_order=["lower slopes", "voltage size", "magnetic degree"],
        series=series,
    )


def figure(source, target, preview):
    """Show which boundary controls the steady and transient errors."""
    import matplotlib.pyplot as plt

    data = json.loads(source.read_text())
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cap_balance", "font.size": 10})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    for ax, title in ((left, "A   Steady wind"), (right, "B   Both surfaces refined")):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d8e2e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Cap degree of the field-aligned current")
        ax.set_ylabel("Radial current discrepancy (%)")
    for degree, color, marker in (
        (28, "#9a5818", "^"),
        (32, "#954569", "s"),
        (36, "#295b92", "D"),
        (48, "#007266", "o"),
    ):
        row = data["steady_lower_slopes"][str(degree)]
        left.plot(
            row["cap_degrees"],
            100 * np.array(row["relative"]),
            color=color,
            marker=marker,
            lw=1.9,
            ms=4.6,
            label=f"{degree} slopes",
        )
    finer = data["checks"]["independent_steady_60"]
    left.plot(
        finer["cap_degrees"],
        100 * np.array(finer["relative"]),
        ls="--",
        lw=2,
        color="#172633",
        label="48 slopes, finer upper voltage",
    )
    left.set_yscale("log")
    left.set_xticks(finer["cap_degrees"])
    ticks = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    left.set_yticks(ticks, [str(t) for t in ticks])
    left.set_ylim(0.16, 195)
    left.minorticks_off()
    left.legend(frameon=False, ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    runs = data["series"]["48-60-20"]
    for case, color, marker, name in (
        ("east", "#a34112", "s", "Eastward"),
        ("west", "#007266", "o", "Westward"),
        ("step_1", "#295b92", "^", "Step at 1 s"),
        ("step_30", "#954569", "D", "Step at 30 s"),
    ):
        i = data["cases"].index(case)
        values = [runs[str(p)]["relative"][i] for p in data["cap_degrees"]]
        right.plot(
            data["cap_degrees"],
            100 * np.array(values),
            label=name,
            color=color,
            marker=marker,
            lw=2,
            ms=5,
        )
    right.set_xticks(data["cap_degrees"])
    right.set_ylim(0, 2.4)
    right.legend(
        frameon=False, ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17)
    )
    fig.savefig(target, metadata={"Date": None})
    target.write_text("".join(line.rstrip() + "\n" for line in target.read_text().splitlines()))
    fig.savefig(preview, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    stage, original, wide, *args = sys.argv[1:]
    base, root = Path(original), Path(wide)
    if stage == "nested":
        n = int(args[0])
        result = nested(Path(args[1]), root, n)
        target = root / f"nested-{n}.json"
        print(n, result["relative"], result["response"]["direct_fraction"])
    elif stage == "laws":
        n, p = map(int, args[:2])
        result = endpoint(base, root, n, p, *map(int, args[2:]))
        target = root / f"n{n}" / f"laws-{p}.json"
        print(n, p, result["relative"], result["power"]["cap_MW"])
    elif stage == "trace":
        sample_lower(root, *map(int, args))
    elif stage in ("reconstruct", "footprint"):
        folder = root / "n20"
        if stage == "reconstruct":
            p, slopes = 40, 48
            source = root / f"check-{int(args[0])}"
            path = source / "sheets.npz"
            target = source / "footprint.json"
        else:
            p, slopes = map(int, args)
            source = root
            path = folder / f"sheets-{p}.npz"
            target = folder / f"footprint-{p}.json"
        power = json.loads((folder / f"laws-{p}.json").read_text())["power"]
        field, _ = fields(fixed_igrf=True)
        with np.load(path) as data:
            result = R.footprint(
                source,
                data,
                data["amplitude"],
                power,
                field,
                items=ITEMS,
                regions=(("south", slopes), ("belt", 32), ("north", slopes)),
            )
    elif stage == "surface":
        p, rows = map(int, args)
        folder = root / "n20"
        result = changing_surface.check(
            folder, folder / f"wind-12-{p}.npz", rows, rows // 2, 20, items=ITEMS
        )
        print(rows, result["west"])
        target = root / f"surface-{p}-{rows}.json"
    elif stage == "figure":
        figure(base, root, Path(args[0]))
    elif stage == "archive":
        result = archive(root, Path(args[0]))
        target = Path(args[1])
    else:
        raise ValueError(stage)
    if stage not in ("trace", "figure"):
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
