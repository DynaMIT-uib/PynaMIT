"""Check the steady IGRF limit independently on shrinking tubes."""

import json
import sys
from pathlib import Path

import numpy as np
from kompe.constants import EARTH_RADIUS_M

from experiments.gap_native import graded_currents as C
from experiments.gap_native import order_study as S
from experiments.gap_native import static_rim as T
from experiments.gap_native import steady_longitude as L
from experiments.gap_native.igrf_pairing import RM, fields
from pynamit.geomagnetism.field_lines import apex_surface

HEIGHTS = np.array([1000.0, 100.0, 10.0, 1.0, 0.1, 0.01])


def rms(values):
    """Take the complex rms over both legs and all meridians."""
    return np.sqrt(np.mean(abs(values) ** 2, axis=(0, 1)))


def difference(old, new):
    """Keep phase and longitude before comparing two traces."""
    report = {}
    with np.load(old) as a, np.load(new) as b:
        for k in ("direct", "surface", "predicted", "line"):
            scale = 1 if k == "line" else 1e9
            report[k] = (scale * rms(a[k] - b[k])).tolist()
    return report


def tube_limits(folder):
    """Integrate ordinary current per radian over each strip.

    Eliminate neither leg. Compare with the leading coefficient
    inferred from the leg voltage and the signed radial field.
    """
    with np.load(folder / "balance.npz") as d:
        free = S.balanced(d["net"])
        items = L.profiles(bool(d["jacobi"]))
        measured = d["measured"]
    with np.load(folder / "wind-20-16-48-12.npz") as d:
        longitude = d["longitude"]
        x = free @ d["x"]
        direct = d["direct"]
        predicted = d["predicted"]
        br = d["br"]
        line = d["line"]
    limits = current_bands(items, longitude, x, direct, predicted, br, line, measured)
    return dict(
        **limits,
        cap_change_nA_m2=(1e9 * rms(np.diff(direct, axis=-1))).tolist(),
        voltage_change_nA_m2=(1e9 * rms(np.diff(predicted, axis=-1))).tolist(),
    )


def current_bands(items, longitude, x, direct, predicted, br, line, measured):
    """Compare the strip integral with both limiting values."""
    field, _ = fields(fixed_igrf=True)
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    _, flux = apex_surface(field, np.full(len(longitude), RM), np.rad2deg(longitude))
    factor = np.array([1, -1])[:, None] * 2 * np.sqrt(scale) * flux / br
    expected = factor[..., None] * predicted
    pole = factor[..., None] * direct
    widths, error, change = [], [], []
    for height in HEIGHTS:
        current = C.bands(field, items, longitude, 1, scale, height) @ x
        widths.append(rms(current).tolist())
        error.append((rms(current / np.sqrt(height) - expected) / rms(expected)).tolist())
        change.append((rms(current / np.sqrt(height) - pole) / rms(pole)).tolist())
    line_sum = np.sqrt(np.mean(abs(line.sum(axis=0)) ** 2, axis=0))
    return dict(
        heights_m=HEIGHTS.tolist(),
        ordinary_A_per_rad=widths,
        direct_A_per_rad_sqrt_m=rms(pole).tolist(),
        voltage_A_per_rad_sqrt_m=rms(expected).tolist(),
        relative_to_voltage=error,
        relative_to_direct=change,
        line_A_per_rad=rms(line).tolist(),
        sum_A_per_rad=line_sum.tolist(),
        net_A=abs(measured @ x).tolist(),
    )


def calibration(earlier, archive, expanded):
    """Reproduce the earlier equilibrium with freshly integrated D.

    Keep the previous upper trial space and crossing geometry.
    Report any difference in current balance and the shift
    due to the new crossings separately.
    """
    with np.load(archive / "load-12-48.npz") as d:
        free = S.balanced(d["net"])
        combined = d["net"]
    n = free.shape[1]
    with np.load(expanded / "balance.npz") as d:
        net_error = np.linalg.norm(d["net"][: n + 1] - combined) / np.linalg.norm(combined)
    old = earlier / "steady-36-32-36-12-48.npz"
    upper, _ = T.upper(archive, 12, 48, free)
    with np.load(old) as data:
        previous = data["direct"]
    D, f = L.reduced_work(expanded, 12)
    x = np.zeros((n, len(T.DEGREES)), complex)
    D = D[:n, :n] + upper
    pivot = np.argmax(np.count_nonzero(free, axis=1))
    for j, p in enumerate(T.DEGREES):
        keep = L.current_indices(dict(pivot=pivot), 6, L.CAP, p, 6)
        x[keep[keep < n], j], _ = L.scaled_solve(D, f, keep[keep < n])
    with np.load(expanded / "wind-12-12-48-6.npz") as data:
        current = data["direct"]
        longitude = data["longitude"]
    with np.load(archive / "signed-64-64.npz") as data:
        top = {k: data[k] for k in data.files if k != "jr"}
    grid = T.paired_grid(top, 64)
    br = T.pole.rim_coefficients(top, grid, 1)["br"]
    reference = br[..., None] * (C.limits(T.ITEMS, longitude, 1)[0] @ (free @ x))
    return dict(
        relative_change_in_net=net_error,
        with_previous_load_nA_m2=(1e9 * rms(previous - reference)).tolist(),
        with_retraced_load_nA_m2=(1e9 * rms(previous - current)).tolist(),
    )


def archive(legendre, weighted, output):
    """Record diagnostics and changes in complex traces."""
    report = {}
    for name, folder in (("legendre", legendre), ("jacobi", weighted)):
        reports = {}
        for stream, order, degree in (
            (12, 12, 48),
            (16, 12, 48),
            (16, 16, 48),
            (20, 16, 48),
            (20, 16, 40),
        ):
            key = f"{stream}-{order}-{degree}"
            reports[key] = json.loads((folder / f"wind-{key}.json").read_text())
        report[name] = reports
    local = {}
    for rows in (64, 96, 128):
        folder = weighted / f"s{rows}-48"
        local[rows] = json.loads((folder / "wind-20-16-48.json").read_text())
    report["local"] = local
    report["tubes"] = tube_limits(weighted / "s128-48")
    name = "wind-20-16-48"
    checks = {}
    for m in (6, 8, 10, 12):
        file = f"{name}-{m}.npz"
        checks[m] = dict(
            basis=difference(legendre / file, weighted / file),
            stream=difference(weighted / f"wind-16-16-48-{m}.npz", weighted / file),
            voltage=difference(weighted / file, weighted / "s64-48" / file),
            first=difference(weighted / "s64-48" / file, weighted / "s96-48" / file),
            last=difference(weighted / "s96-48" / file, weighted / "s128-48" / file),
        )
    report["changes"] = checks
    output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def figure(source, output, preview):
    """Show the independent voltage check and integrated current."""
    import matplotlib.pyplot as plt

    data = json.loads(source.read_text())
    current = data["local"]["128"]
    tubes = data["tubes"]
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "steady"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe4e7")
        ax.set_yscale("log")
    p = current["cap"]
    for m, color, marker in ((6, "#bb481f", "s"), (8, "#444c89", "o"), (12, "#116a68", "D")):
        y = current["runs"][str(m)]["current_error_nA_m2"]
        left.plot(p, y, marker=marker, color=color, ms=5, label=f"Order {m}")
    left.set_xticks(p)
    left.set_xlabel("Cap current degree")
    left.set_ylabel("Radial current discrepancy (nA/m²)")
    left.set_title("A   Current and leg voltage", loc="left", weight="bold")
    left.legend(loc="upper right", frameon=False)
    ticks = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    left.set_yticks(ticks, [str(t) for t in ticks])
    left.set_ylim(0.00009, 0.015)
    h = np.asarray(tubes["heights_m"])
    current = np.array(tubes["ordinary_A_per_rad"])[:, -1]
    right.set_xscale("log")
    right.set_xticks(h, [f"{v:g}" for v in h])
    right.plot(
        h,
        tubes["voltage_A_per_rad_sqrt_m"][-1] * np.sqrt(h),
        color="#116a68",
        label="Leg voltage prediction ∝ √h",
        lw=2,
    )
    right.plot(
        h, current, "o", color="#172f41", mfc="white", ms=6, mew=1.5, label="Integrated current"
    )
    right.plot(h, current[0] * h / h[0], "--", color="#a25334", label="Reference slope ∝ h")
    right.set_title("B   Ordinary current near grazing", loc="left", weight="bold")
    right.set_xlabel("Apex height interval h (m)")
    right.set_ylabel("Current per radian (A/rad)")
    right.legend(loc="lower right", frameon=False, fontsize=9)
    right.set_ylim(0.00017, 80)
    fig.savefig(output, metadata={"Date": None})
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))
    fig.savefig(preview, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    stage, *args = sys.argv[1:]
    if stage == "archive":
        archive(*map(Path, args))
    elif stage == "figure":
        figure(*map(Path, args))
    elif stage == "calibrate":
        print(json.dumps(calibration(*map(Path, args)), allow_nan=False, indent=2))
    else:
        raise ValueError(stage)
