"""Compare line integrals along conjugate ionospheric arcs.

Orient both paths towards increasing apex longitude. Ideal motion
along the background field contributes no voltage on the connecting
legs. The north integral minus the south integral is the voltage
around the resulting closed ribbon, in volts.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from kompe import SHBasis, SphericalGrid

from experiments.gap_native import cap_diagnostics, changing_report, sheet_work
from experiments.gap_native.common_ribbons import tangent
from experiments.gap_native.igrf_pairing import RI


def longitude_voltage(grid, electric, rows, columns, radius):
    """Return E dot dx/dlambda along each closed-line parallel.

    Differentiate Cartesian positions with respect to apex
    longitude. This includes the azimuth and metric of each
    footprint. The electric components are south and east.
    """
    voltage = np.einsum("ip,ipt->pt", tangent(grid, columns, radius), electric)
    return voltage.reshape(2, rows, columns, -1)


def arc(values, width):
    """Integrate a periodic voltage density over a centred arc."""
    columns = values.shape[-2]
    m = np.fft.fftfreq(columns, d=1 / columns)
    weights = width * np.sinc(m * width / (2 * np.pi))
    return np.fft.ifft(weights[:, None] * np.fft.fft(values, axis=-2), axis=-2)


def rms(x):
    """Compute rms over field-line labels and both wind phases."""
    return np.sqrt(0.5 * np.mean(abs(x) ** 2, axis=(0, 1)))


def lower_electric(root, folder, n, p, rows, columns):
    """Reconstruct the total electric field on the caps and belt."""
    calculated = root / f"n{n}"
    record = json.loads((calculated / f"laws-{p}.json").read_text())
    cap_diagnostics.sample_lower(root, rows, columns, n=n, p=p, destination=folder)
    with np.load(folder / "sheets.npz") as data:
        grid, _, _, E, _, _ = changing_report.lower_fields(
            folder,
            data,
            record["power"],
            regions=(("south", 48), ("belt", 32), ("north", 48)),
            order=28,
        )
    return grid, E


def footprint_voltages(root, folder, n, p, rows, columns):
    """Get total and inductive voltage per radian on closed lines."""
    calculated = root / f"n{n}"
    grid, E = lower_electric(root, folder, n, p, rows, columns)
    # Reverse the southern rows to pair the two ends of each tube.
    indices = np.arange(grid.size).reshape(4, rows, columns)
    pair = np.stack((indices[1, ::-1], indices[2])).ravel()
    feet = SphericalGrid(theta=grid.theta[pair], phi=grid.phi[pair])
    electric = E[:, pair]
    voltage = longitude_voltage(feet, electric, rows, columns, RI)
    # For a complete contour the gradient contributes zero. Compute
    # the inductive circulation from the magnetic field alone.
    with np.load(calculated / f"sheets-{p}.npz") as data:
        rate = data["potential_rate"]
    basis = SHBasis(n, n)
    inductive = np.empty_like(electric)
    for take, rotated in sheet_work.sheet_blocks(basis, feet, batch=96):
        inductive[:, take] = -(rotated @ rate.real + 1j * (rotated @ rate.imag))
    magnetic = longitude_voltage(feet, inductive, rows, columns, RI)
    with np.load(folder / "lower/sheet-2.npz") as data:
        latitude = np.rad2deg(np.arcsin(data["x"]))
    return latitude, voltage, magnetic


def ribbon(root, folder, n, p, rows, columns):
    """Reintegrate the physical currents and check the full circles."""
    calculated = root / f"n{n}"
    latitude, voltage, magnetic = footprint_voltages(root, folder, n, p, rows, columns)
    use = (latitude >= 10) & (latitude <= 25)
    if not np.any(use):
        raise ValueError("Resolve the interior closed tubes.")
    # Take a common interval in label space, away from both edges.
    width = np.deg2rad(15.0)
    south, north = arc(voltage[:, use], width)
    loop = north - south
    circle = 2 * np.pi * voltage[:, use].mean(axis=2)
    predicted = 2 * np.pi * magnetic[:, use].mean(axis=2)
    report = dict(
        label_degrees=latitude[use].tolist(),
        south_V=rms(south).tolist(),
        north_V=rms(north).tolist(),
        loop_V=rms(loop).tolist(),
        full_rings_V=rms(circle).tolist(),
        faraday_error_V=rms(circle - predicted).tolist(),
    )
    print(
        "Loop V",
        report["loop_V"],
        "rings",
        report["full_rings_V"],
        "Faraday",
        report["faraday_error_V"],
    )
    if columns == 80:
        np.save(calculated / f"ribbon-{p}", loop)
        (calculated / f"ribbon-{p}.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    else:
        original = np.load(calculated / f"ribbon-{p}.npy")
        shared = np.gcd(columns, original.shape[1])
        delta = loop[:, :: columns // shared] - original[:, :: original.shape[1] // shared]
        report.update(columns=columns, shared_columns=int(shared), change_V=rms(delta).tolist())
        (calculated / f"sampling-{p}.json").write_text(json.dumps(report, allow_nan=False) + "\n")


def convergence(paths, pairs, ribbons, **settings):
    """Compare complex currents and voltages before taking norms."""
    from experiments.gap_native.magnetic_resolution import changes
    from experiments.gap_native.regional_response import CASES, TIMES

    cases = dict(
        cases=CASES,
        step_seconds=TIMES,
        arc_degrees=15,
        lower_order=28,
        cap_slopes=48,
        belt_degree=32,
        upper_order=16,
        upper_size=60,
        current_order=12,
        closed_count=8,
        **settings,
        runs={},
        changes={},
    )
    arcs = {}
    for key, (folder, p, count) in paths.items():
        entry = json.loads((folder / f"laws-{p}.json").read_text())
        entry["closed_count"] = count
        entry["modes"] = json.loads((folder / f"modes-{p}.json").read_text())
        if key in ribbons:
            record = json.loads((folder / f"ribbon-{p}.json").read_text())
            labels = record.pop("label_degrees")
            if labels != cases.setdefault("label_degrees", labels):
                raise ValueError("The two paths must use identical field-line labels.")
            arcs[key] = loop = np.load(folder / f"ribbon-{p}.npy")
            np.testing.assert_allclose(rms(loop), record["loop_V"])
            record["latitude_rms_V"] = np.sqrt(0.5 * np.mean(abs(loop) ** 2, axis=1)).T.tolist()
            entry["arc"] = record
        cases["runs"][key] = entry

    for a, b in pairs:
        files = [paths[key][0] / f"wind-12-{paths[key][1]}.npz" for key in (a, b)]
        delta = changes(*files)
        if a in arcs and b in arcs:
            difference = rms(arcs[b] - arcs[a])
            delta["arc_V"] = difference.tolist()
            delta["arc_fraction"] = (difference / rms(arcs[b])).tolist()
        cases["changes"][f"{a}_to_{b}"] = delta
    return cases


def archive(root):
    """Save the original cap, closed and magnetic refinement series."""
    paths = {}
    for n in (20, 24, 28):
        for p in (28, 34, 36, 38, 39, 40):
            paths[f"n{n}-p{p}"] = root / f"n{n}", p, 8
    for count in (4, 6):
        paths[f"closed-{count}"] = root / f"closed-{count}/n28", 40, count

    # Vary the closed profiles, cap profiles and magnetic degree
    # separately. Retain phase and use the finer run as reference.
    pairs = [("closed-4", "closed-6"), ("closed-6", "n28-p40")]
    for n in (20, 24, 28):
        for p in (28, 34, 36, 38, 39, 40):
            if n > 20:
                pairs.append((f"n{n - 4}-p{p}", f"n{n}-p{p}"))
            if p < 40:
                pairs.append((f"n{n}-p{p}", f"n{n}-p40"))
    cases = convergence(
        paths,
        pairs,
        {key for key, (_, p, _) in paths.items() if p in (28, 36, 40)},
        upper_control=json.loads((root / "upper-control.json").read_text()),
        sampling=json.loads((root / "n28/sampling-40.json").read_text()),
    )
    (root / "conjugate_voltage.json").write_text(json.dumps(cases, allow_nan=False) + "\n")


def figure(path, svg, png):
    """Plot the arc voltage and the local current test."""
    import matplotlib.pyplot as plt

    from experiments.gap_native.common_report import save_figure

    data = json.loads(path.read_text())
    runs = data["runs"]
    fig, (voltage, current) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    colors = ("#696c78", "#006da0", "#ae4c0c")
    labels = data["label_degrees"]
    for i in (1, 2, 0):
        name = ("Steady", "Eastward", "Westward")[i]
        for n in (28, 20):
            values = np.array(runs[f"n{n}-p40"]["arc"]["latitude_rms_V"][i])
            if n == 28:
                voltage.plot(labels, values * 1e-3, lw=2, color=colors[i], label=name)
            else:
                voltage.plot(
                    labels[::3],
                    values[::3] * 1e-3,
                    ls="none",
                    marker="o",
                    ms=4,
                    mfc="white",
                    color=colors[i],
                )
    voltage.set(
        xlabel="Field-line label at the ionosphere (°)",
        ylabel="RMS loop voltage (kV)",
        xticks=[10, 15, 20, 25],
        xlim=(10, 25),
    )
    voltage.set_title("A   Conjugate paths, 15° arcs", loc="left", fontweight="bold")
    voltage.legend(frameon=False, ncol=3, loc="upper left", fontsize=9, columnspacing=0.9)
    voltage.set_ylim(-0.12, voltage.get_ylim()[1] * 1.19)
    p = (28, 34, 36, 38, 39, 40)
    refined = "original-n28-p40" in runs
    if refined:
        original = [100 * runs[f"original-n28-p{k}"]["relative"][1] for k in p]
        current.plot(p, original, "--", color="#a45128", lw=1.5, label="Degree 28, coarse grid")
    for n, marker in zip((20, 24, 28), ("o", "^", "s"), strict=True):
        relative = [100 * runs[f"n{n}-p{k}"]["relative"][1] for k in p]
        current.plot(
            p,
            relative,
            marker=marker,
            ms={20: 7, 24: 5.5, 28: 4}[n] if refined else 5,
            lw=1.5,
            label=f"Degree {n}",
            color={20: "#158262", 24: "#67529b", 28: "#006da0"}[n],
        )
    current.set(
        xlabel="Cap current degree",
        ylabel="Current disagreement (%)",
        yscale="log",
        xticks=[28, 30, 32, 34, 36, 38, 40],
        ylim=(0.35 if refined else 0.48, 25),
    )
    current.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    current.set_title("B   Upper grazing, eastward wind", loc="left", fontweight="bold")
    current.legend(frameon=False, loc="upper right", fontsize=9)
    for ax in (voltage, current):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e5e9")
        ax.set_axisbelow(True)
    fig.savefig(png, dpi=135)
    save_figure(fig, Path(svg))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        archive(root)
    elif sys.argv[2] == "figure":
        figure(root, *sys.argv[3:])
    else:
        n, p = map(int, sys.argv[2:4])
        columns = int(sys.argv[4]) if len(sys.argv) == 5 else 80
        with TemporaryDirectory(dir=root) as temporary:
            ribbon(root, Path(temporary), n, p, 112, columns)
