"""Compare both travelling winds and the switch from rest in IGRF.

Test each leg against its voltage, independently of the derivatives
of the computed radial current. Use ampere per apex radian for the
line currents and physical cap area for the ordinary radial current.
All differences retain the complex phases before averaging.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M

from experiments.gap_native import lower_igrf as I
from experiments.gap_native import order_study as O
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.changing_boundaries import REGIONS, lower_chart
from experiments.gap_native.common_checks import power
from experiments.gap_native.igrf_pairing import RI, fields
from experiments.gap_native.magnetic_resolution import changes
from experiments.gap_native.oblique_jump import jump_per_amp
from experiments.gap_native.radial_report import projected_errors
from experiments.gap_native.regional_response import CASES, traces
from experiments.gap_native.rim_igrf import sheet_factor
from experiments.gap_native.static_rim import DEGREES
from experiments.gap_native.steady_report import current_bands, rms
from pynamit.simulation.electrodynamics import gap_inductance as G

ORDERS = (6, 8, 10, 12)
CAPS = (20, 24, 26, 28)


def longitude_rms(values):
    """Take the rms over the longitude samples of one parallel."""
    return np.sqrt(np.mean(abs(values) ** 2, axis=0))


def upper(state, reference, order, cap):
    """Test the two line conditions and the ordinary endpoint law."""
    direct, voltage, line = state["direct"], state["voltage"], state["line"]
    i = DEGREES.index(cap)
    # A separate equilibrium calculation removed all magnetic
    # coordinates before solving the current equations.
    benchmark = {}
    for name, sample in (
        ("x", state["free"]),
        ("line", line),
        ("direct", direct),
        ("predicted", voltage),
    ):
        expected = reference[name][..., i]
        residual = np.linalg.norm(sample[..., 0] - expected) / np.linalg.norm(expected)
        benchmark[name] = float(residual)
    return dict(equilibrium_relative=benchmark, **upper_laws(state, reference, order))


def upper_laws(state, reference, order):
    """Compare both currents with the independent leg voltages."""
    direct, voltage, line = state["direct"], state["voltage"], state["line"]
    surface = state["surface"]
    inside, outside = projected_errors(
        direct, voltage, reference["br"], reference["longitude"], order
    )
    final = CASES.index("step_3000")
    settled = {
        name: float(np.linalg.norm(v[..., final] - v[..., 0]) / np.linalg.norm(v[..., 0]))
        for name, v in (("direct", direct), ("predicted", voltage), ("line", line))
    }
    through = (line[1] - line[0]) / 2
    total = line.sum(axis=0)
    report = dict(
        direct_nA_m2=1e9 * rms(direct),
        voltage_nA_m2=1e9 * rms(voltage),
        error_nA_m2=1e9 * rms(direct - voltage),
        relative=rms(direct - voltage) / rms(voltage),
        inside_nA_m2=inside,
        outside_nA_m2=outside,
        surface_error_nA_m2=1e9 * rms(direct - surface),
        surface_voltage_nA_m2=1e9 * rms(voltage - surface),
        line_A=rms(line),
        sum_A=longitude_rms(total),
        sum_error_A=longitude_rms(total - state["boundary_sum"]),
        through_A=longitude_rms(through),
        through_error_A=longitude_rms(through - state["through_voltage"]),
        along_V=longitude_rms(state["along"]),
    )
    return dict(
        **{k: v.tolist() for k, v in report.items()},
        final_step_relative=settled,
        rate_fraction_of_tolerance=float(state["rate_error"]),
    )


def ground_rms_nT(ell, inner):
    """Return global vector rms over the two wind phases in nT.

    The inward regular poloidal field continues from the
    ionosphere to ground. Use Schmidt angular normalization.
    """
    radial = (ell * (ell + 1) / RI * (EARTH_RADIUS_M / RI) ** (ell - 1))[:, None] * inner
    return 1e9 * np.sqrt(0.5 * np.sum(abs(radial) ** 2 / ell[:, None], axis=0))


def recover(base, root, x, rate, system, *, regions=REGIONS, order=20, reconstruction=None):
    """Undo both Schur eliminations and check physical power in MW."""
    n = len(x) - system["inner"].shape[1]
    full = x
    keep = slice(None)
    if reconstruction is not None:
        # Missing magnetic modes still carry lower sheet current.
        # Their conjugate inductive voltages vanish.
        keep = reconstruction["keep"]
        count = len(x) + len(reconstruction["missing"])
        full = np.empty((count, x.shape[1]), dtype=x.dtype)
        full[reconstruction["linked"]] = x
        full[reconstruction["missing"]] = (
            reconstruction["X"] @ x + reconstruction["offset"][:, None]
        )
    with np.load(root / "reduced.npz") as load:
        z = np.vstack((x[:n], load["X"] @ full + load["offset"][:, None]))
        # The regional solve can retain more magnetic test rows
        # than are linked. Their voltage multipliers are zero.
        projection = slice(None)
        region_inputs = z
        if "full_size" in load:
            projection = load["keep"]
            region_inputs = np.zeros((int(load["full_size"]), x.shape[1]), complex)
            region_inputs[load["linked"]] = z
    projected = np.zeros_like(full[n:])
    supplied = np.zeros(x.shape[1])
    sheets, heat = {}, {}
    for region, degree in regions:
        with np.load(root / f"mixed-{region}.npz") as lift:
            X = lift["X"]
            slopes = X @ region_inputs.real + 1j * (X @ region_inputs.imag)
            slopes += lift["offset"][:, None]
            del X
        with np.load(base / f"{region}.npz") as data:
            width = len(F.profiles(region, int(data["degree"])))
            edge, local = F.local_columns(width, len(F.profiles(region, degree)), order)
            y = np.zeros((len(data["wind"]), x.shape[1]), complex)
            y[np.r_[:n, n + edge, n + local]] = np.vstack((z[: n + len(edge)], slopes))
            sheets[region] = y
            supplied += 0.5e-6 * (data["wind"].conj() @ y).real
            P = data["P"]
            projected += (P @ y.real + 1j * (P @ y.imag))[projection]
            del P
            D = data["D"]
            heat[region] = 0.5e-6 * (power(y.real, D) + power(y.imag, D))
            del D
    resistance = system["loss"]
    upper_loss = 0.5e-6 * (power(x[:n].real, resistance) + power(x[:n].imag, resistance))
    del resistance
    H = system["H"]
    induction = H @ rate.real + 1j * (H @ rate.imag)
    del H
    storage = 0.5e-6 * (x.conj() * induction).sum(axis=0).real
    mismatch = abs((sum(heat.values()) + upper_loss + storage) / supplied - 1)
    defect = np.linalg.norm(projected - full[n:], axis=0) / np.linalg.norm(full[n:], axis=0)
    multiplier = z[-len(projected) :]
    voltage = np.zeros_like(projected)
    voltage[keep] = induction[n:]
    error = np.linalg.norm(multiplier - voltage, axis=0) / np.linalg.norm(voltage[:, 1:3])
    if not np.all(np.maximum.reduce((mismatch, defect, error)) < 1e-8):
        raise ArithmeticError(f"Work {mismatch}, projection {defect} or voltage {error} failed.")
    ell = I.magnetic_basis(len(full) - n).n[keep]
    summary = dict(
        belt_MW=heat["belt"],
        cap_MW=heat["south"] + heat["north"],
        upper_MW=upper_loss,
        storage_MW=storage,
        wind_MW=supplied,
        work_error=mismatch,
        projection_error=defect,
        multiplier_error=error,
        ground_nT=ground_rms_nT(ell, system["inner"].T @ x),
    )
    return sheets, {k: v.tolist() for k, v in summary.items()}


def lower_fields(root, sheets, heat, *, regions=REGIONS, order=20):
    """Reconstruct sheet currents and check heating by integration."""
    current, electric, theta, phi, areas = [], [], [], [], []
    losses = []
    for i, region in enumerate(("south", "belt", "belt", "north")):
        degree = dict(regions)[region]
        grid, area, B, chart = lower_chart(root / "lower", region, degree, i)
        rows, columns = grid.size // len(chart[3]), len(chart[3])
        y = sheets[region]
        R, wind = I.sheet_fields(grid, B, area)
        K = np.empty((2, grid.size, y.shape[1]), complex)
        blocks = ((slice(j, j + 96), None) for j in range(0, grid.size, 96))
        for take, _, samples in I.surface_samples(
            grid, chart, order, F.profiles(region, degree), blocks
        ):
            K[:, take] = samples @ y.real + 1j * (samples @ y.imag)
        loss = np.einsum("abp,bpt->apt", R, K)
        losses.append(0.5e-6 * (area @ (K.conj() * loss).sum(axis=0).real))
        areas.append(area)
        current.append(K)
        electric.append(loss + wind[:, :, None])
        theta.append(grid.theta)
        phi.append(grid.phi)
        del chart
    np.testing.assert_allclose(losses[0] + losses[3], heat["cap_MW"], rtol=1e-8)
    np.testing.assert_allclose(losses[1] + losses[2], heat["belt_MW"], rtol=1e-8)
    grid = SphericalGrid(theta=np.concatenate(theta), phi=np.concatenate(phi))
    return (
        grid,
        np.concatenate(areas),
        np.concatenate(current, axis=1),
        np.concatenate(electric, axis=1),
        rows,
        columns,
    )


def footprint(root, sheets, amplitude, heat, field, *, items=S.ITEMS, regions=REGIONS):
    """Check both physical traces on both ionospheric footprints."""
    grid, _, K, E, rows, columns = lower_fields(root, sheets, heat, regions=regions)
    longitude = np.arange(columns) * (360 / columns)
    factor = sheet_factor(field, columns)
    line = (
        np.stack(
            [
                G.sheet_current_matrix(items, longitude, "sheet_" + side) @ amplitude
                for side in ("south", "north")
            ]
        )
        * factor[None, :, None]
    )
    result = {}
    for width in (8, 10):
        report = traces(dict(grid=grid), K, E, line, rows, columns, width)
        result[str(width)] = {k: v.tolist() for k, v in report.items()}
    return result


def lower_trial(base, fine, trial, cap, belt, order):
    """Recover one solution with fewer free ionospheric slopes."""
    with np.load(base / "balance.npz") as data:
        free = O.balanced(data["net"])
    regions = (("south", cap), ("belt", belt), ("north", cap))
    with np.load(trial / "system.npz") as system, np.load(trial / "wind-12-28.npz") as wind:
        x = np.vstack((wind["free"], wind["magnetic"]))
        sheets, heat = recover(base, trial, x, wind["rate"], system, regions=regions, order=order)
        field, _ = fields(fixed_igrf=True)
        jump = footprint(base, sheets, free @ wind["free"], heat, field)
        error = 1e9 * rms(wind["direct"] - wind["voltage"])
    difference = changes(trial / "wind-12-28.npz", fine / "wind-12-28.npz")
    result = dict(footprint=jump, power=heat, error_nA_m2=error.tolist(), change=difference)
    print(cap, belt, order, jump["8"]["along_uV_m"])
    (trial / f"lower-{cap}-{belt}-{order}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def archive(base, steady, destination):
    """Save the orthogonal split and independent physical checks."""
    root = destination.parent
    ref = steady / "s128-48"
    with np.load(base / "balance.npz") as data:
        free = O.balanced(data["net"])
        errors = data["errors"].tolist()
    with np.load(ref / "balance.npz") as data:
        measured = data["measured"]
    results = {}
    levels = [(m, 28) for m in ORDERS] + [(12, p) for p in CAPS[:-1]]
    with np.load(root / "system.npz") as system:
        for m, p in levels:
            key = f"{m}-{p}"
            path = root / f"wind-{key}.npz"
            with (
                np.load(path) as wind,
                np.load(base / "check" / f"wind-20-16-48-{m}.npz") as reference,
            ):
                result = upper(wind, reference, m, p)
                with np.load(ref / f"wind-20-16-48-{m}.npz") as prior:
                    i = DEGREES.index(p)
                    delta = reference["direct"][..., i] - prior["direct"][..., i]
                    result["equilibrium_flux_change_nA_m2"] = float(1e9 * rms(delta))
                x = np.vstack((wind["free"], wind["magnetic"]))
                amplitude = free @ wind["free"]
                result["net_A"] = abs(measured @ amplitude).tolist()
                sheets, power_report = recover(base, base, x, wind["rate"], system)
                result["power"] = power_report
                results[key] = result
                print(key, result["equilibrium_relative"], max(power_report["work_error"]))
                if (m, p) == (12, 28):
                    field, _ = fields(fixed_igrf=True)
                    jumps = jump_per_amp(field, wind["line"].shape[1])
                    result["jump_nT"] = (
                        1e9 * np.sqrt(np.mean(abs(jumps[..., None] * wind["line"]) ** 2, axis=1))
                    ).tolist()
                    result["bands"] = current_bands(
                        S.profiles(True),
                        reference["longitude"],
                        amplitude,
                        wind["direct"],
                        wind["voltage"],
                        reference["br"],
                        wind["line"],
                        measured,
                    )
                    result["footprint"] = footprint(base, sheets, amplitude, power_report, field)
    comparisons = {}
    for series in ([f"{m}-28" for m in ORDERS], [f"12-{p}" for p in CAPS]):
        for first, last in zip(series[:-1], series[1:], strict=True):
            comparisons[first + " to " + last] = changes(
                root / f"wind-{first}.npz", root / f"wind-{last}.npz"
            )
    data = dict(cases=CASES, flux_errors=errors, runs=results, changes=comparisons)
    if root != base:
        with np.load(root / "system.npz") as system:
            data["energy_extremes"] = system["energy_extremes"].tolist()
        data["rows"] = {
            key: changes(base / f"wind-{key}.npz", root / f"wind-{key}.npz") for key in results
        }
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def bundle(base, destination):
    """Bundle both independent refinements and the surface audit."""
    fine = base / "r112"
    data = {"cases": CASES, "rows": {}}
    for key, folder in (("80", base), ("112", fine)):
        report = json.loads((folder / "winds.json").read_text())
        if tuple(report.pop("cases")) != CASES:
            raise ValueError("Inconsistent wind sequence.")
        data["rows"][key] = report
    data["upper"] = json.loads((fine / "surface.json").read_text())
    data["biot_savart"] = json.loads((fine / "biot.json").read_text())
    data["lower"] = {
        name: json.loads((base / "trial" / f"lower-{name}.json").read_text())
        for name in ("24-20-20", "30-26-20", "36-32-16", "30-32-20", "34-32-20", "36-26-20")
    }
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def figure(source, output, preview):
    """Compare changes of current space and integration separately."""
    import matplotlib.pyplot as plt

    data = json.loads(source.read_text())
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "longitude", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    curves = (
        ("112", "outside_nA_m2", "Outside the retained modes", "#b34828", "o", "-"),
        ("80", "inside_nA_m2", "Within the modes, 80 rows", "#617487", "s", "--"),
        ("112", "inside_nA_m2", "Within the modes, 112 rows", "#006866", "D", "-"),
    )
    for i, (ax, title) in enumerate(
        zip(axes, ("A   Eastward wind", "B   Westward wind"), strict=True), 1
    ):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae3e5", lw=0.7)
        ax.set_yscale("log")
        ax.set_xticks(ORDERS)
        ax.set_xlabel("Maximum longitude order of the current")
        for rows, metric, label, color, marker, style in curves:
            runs = data["rows"][rows]["runs"]
            values = [1e3 * runs[f"{m}-28"][metric][i] for m in ORDERS]
            ax.plot(
                ORDERS, values, color=color, marker=marker, ms=5, lw=1.9, ls=style, label=label
            )
        ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set_ylim(0.015, 3)
        ax.minorticks_off()
    axes[0].set_ylabel("Radial current discrepancy (pA/m²)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        frameon=False,
        ncol=3,
        fontsize=9,
    )
    fig.savefig(output, metadata={"Date": None})
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))
    fig.savefig(preview, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "archive":
        archive(*map(Path, args))
    elif mode == "bundle":
        bundle(*map(Path, args))
    elif mode == "figure":
        figure(*map(Path, args))
    elif mode == "lower":
        lower_trial(*map(Path, args[:3]), *map(int, args[3:]))
    else:
        raise ValueError(mode)
