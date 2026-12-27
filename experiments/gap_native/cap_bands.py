"""Integrate the two ordinary cap currents up to fixed apex heights.

Use one more current degree at a time. Retain the complex field
at each longitude through the last subtraction. The separately
represented surface currents have units A per radian and are
excluded from every integral over the ordinary volume density.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe.constants import EARTH_RADIUS_M

from experiments.gap_native import (
    bounded_winds,
    cap_projection,
    common_pole,
    graded_currents,
    steady_longitude,
)
from experiments.gap_native.cap_extension import CAP, ITEMS
from experiments.gap_native.changing_report import upper_laws
from experiments.gap_native.grazing_integral import radial_slope
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.magnetic_resolution import rms
from experiments.gap_native.paired_boundary import paired_grid
from experiments.gap_native.regional_response import CASES
from pynamit.geomagnetism.field_lines import apex_surface

DEGREES = np.arange(28, CAP + 1)
HEIGHTS = 10.0 ** np.arange(-2, 6)
WINDOWS = np.array([0.01, 0.1, 1.0, 10, 30, 100, 300, 1000, 3000, 10000])


def restore_currents(net, pivot, free):
    """Restore the omitted tube amplitude using both line currents."""
    ix = np.arange(len(net)) != pivot
    full = np.empty((len(net), *free.shape[1:]), dtype=free.dtype)
    full[ix] = free
    full[pivot] = -(net[ix] @ free.reshape(len(free), -1)).reshape(free.shape[1:]) / net[pivot]
    return full


def wind_fields(folder, net, pivot):
    """Collect nested solutions without averaging the two legs."""
    samples = {key: [] for key in ("free", "direct", "voltage", "line", "surface")}
    for degree in DEGREES:
        with np.load(folder / f"wind-12-{degree}.npz") as data:
            for key, group in samples.items():
                group.append(data[key])
    values = {key: np.stack(group, axis=-2) for key, group in samples.items()}
    values["amplitude"] = restore_currents(net, pivot, values.pop("free"))
    return values


def cap_limits(items, phi):
    """Return coefficients of 1/z and 1 in the Jacobi expansion.

    The factor (1-z²)^(m/2) has zero derivative at z=0. In this
    basis the ratio of the first derivative of the numerator to
    its value there is -k(k+m+1), including the zonal modes.
    """
    pole, _ = graded_currents.limits(items, phi, 1)
    ratio = np.array([-k * (k + m + 1) for _, k, m, _ in items])
    return pole, pole * ratio


def band_coefficient(first, second, height):
    """Recover C in I(h)=S+C sqrt(h)+D h from adjacent intervals.

    First covers [h,4h], second [4h,16h]. Neither touches a sheet.
    This combination also cancels any density constant in height.
    """
    return (4 * first - second) / (2 * np.sqrt(height))


def grazing_factors(field, phi, scale):
    """Return signed flux, B_r/z and the factor from j_r to C."""
    apex, flux = apex_surface(field, np.full(len(phi), RM), np.rad2deg(phi))
    # Signed B_r/z from IGRF curvature on each great circle tangent
    # to B at grazing. This uses no field values from the upper rows.
    sign = np.array([1, -1])[:, None]
    slope = sign * radial_slope(field, apex) * np.sqrt(scale / RM)
    coefficient = 2 * np.sqrt(scale) * sign * flux / slope
    return sign * flux, slope, coefficient


def band_currents(field, phi, scale, amplitudes, rows, heights=HEIGHTS, windows=WINDOWS):
    """Integrate complex currents from the edge and between bands."""
    items = steady_longitude.profiles(True, ITEMS)
    x = amplitudes.reshape(len(items), -1)

    def current(a, b):
        matrix = graded_currents.bands(field, items, phi, 1, scale, b, rows=rows, start=a)
        return (matrix @ x.real + 1j * (matrix @ x.imag)).reshape(
            2, len(phi), *amplitudes.shape[1:]
        )

    ordinary = np.stack([current(0, h) for h in heights])
    first = np.stack([current(h, 4 * h) for h in windows])
    second = np.stack([current(4 * h, 16 * h) for h in windows])
    return ordinary, first, second


def integrate(source, destination, rows):
    """Integrate both magnetic degrees with and without the pole."""
    field, _ = fields(fixed_igrf=True)
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    with np.load(source / "s128-60" / "balance.npz") as data:
        net = data["net"]
    with np.load(source / "s128-60" / "signed-128-64.npz") as data:
        top = dict(data)
    grid = paired_grid(top, 64)
    phi = grid[-1]
    trace_slope = common_pole.rim_coefficients(top, grid, 1)["br"]
    del top
    signed_flux, slope, coefficient = grazing_factors(field, phi, scale)
    pole, regular = cap_limits(ITEMS, phi)
    samples = {}
    for n in (16, 20):
        folder = destination / f"n{n}"
        with np.load(folder / "system.npz") as system:
            pivot = int(system["pivot"])
        for root in (destination, destination / "bounded"):
            data = wind_fields(root / f"n{n}", net, pivot)
            samples[root / f"bands-{n}-{rows}"] = data
    amplitudes = np.stack([v.pop("amplitude") for v in samples.values()], axis=1)
    ordinary, first, second = band_currents(field, phi, scale, amplitudes, rows)
    for i, (name, data) in enumerate(samples.items()):
        amp = amplitudes[:, i].reshape(len(ITEMS), -1)
        shape = data["direct"].shape
        direct = slope[..., None, None] * (pole @ amp).reshape(shape)
        errors = rms(direct - data["direct"]) / rms(data["voltage"])
        print(name.name, "curvature", errors.max())
        leading = coefficient[..., None, None] * data["voltage"]
        # Constant term of dI/dh, including the polar factor.
        finite = signed_flux[..., None, None] * (regular @ amp).reshape(shape)
        np.savez(
            name,
            ordinary=ordinary[:, :, :, i],
            longitude=phi,
            br=trace_slope,
            coefficient=coefficient,
            leading=leading,
            finite=finite,
            first=first[:, :, :, i],
            second=second[:, :, :, i],
            curvature=errors,
            **data,
        )


def relative(a, reference):
    """Compare complex spectra over both legs and longitude."""
    return (rms(a - reference) / rms(reference)).tolist()


def successive(x, scale=None):
    """Compare consecutive cap degrees against the finer scale."""
    if scale is None:
        scale = x
    return (rms(np.diff(x, axis=2)) / rms(scale[:, :, 1:])).tolist()


def longitude_test(folder, reference):
    """Separate the available longitude orders from the remainder."""
    results = {}
    for degree in (28, 34, 40):
        runs = {}
        for m in (6, 8, 10, 11, 12):
            with np.load(folder / f"wind-{m}-{degree}.npz") as data:
                laws = upper_laws(data, reference, m)
            runs[m] = {
                key: (np.array(laws[name]) / laws[scale]).tolist()
                for key, name, scale in (
                    ("inside", "inside_nA_m2", "voltage_nA_m2"),
                    ("outside", "outside_nA_m2", "voltage_nA_m2"),
                    ("sum", "sum_error_A", "sum_A"),
                    ("through", "through_error_A", "through_A"),
                )
            }
            runs[m]["relative"] = laws["relative"]
        results[degree] = runs
    return results


def report(folder, n, coarse, fine, scale):
    """Compare independent intervals keeping both legs and phases."""
    with (
        np.load(folder / f"bands-{n}-{fine}.npz") as data,
        np.load(folder / "bounded" / f"bands-{n}-{fine}.npz") as control,
    ):
        direct, voltage, line = (data[k] for k in ("direct", "voltage", "line"))
        current, leading = data["ordinary"], data["leading"]
        bounded, predicted = control["ordinary"], control["leading"]
        shift = control["line"] - line
        inner, outer = data["first"], data["second"]
        limited_inner, limited_outer = control["first"], control["second"]
        result = dict(
            longitude=longitude_test(folder / f"n{n}", data),
            increments=cap_projection.increments(
                scale,
                DEGREES,
                HEIGHTS,
                line,
                data["coefficient"][..., None, None] * direct,
                current + line,
            ),
            local_work=cap_projection.compare(
                scale,
                DEGREES,
                HEIGHTS,
                leading,
                shift,
                control["finite"] - data["finite"],
                bounded - current + shift,
            ),
            max_curvature_error=float(data["curvature"].max()),
            direct_pA_m2=(1e12 * rms(direct)).tolist(),
            voltage_pA_m2=(1e12 * rms(voltage)).tolist(),
            relative=relative(direct, voltage),
            divergence=(rms(direct - data["surface"]) / rms(voltage)).tolist(),
            line_A=rms(line).tolist(),
            leading_A_per_sqrt_m=rms(leading).tolist(),
            direct_change=successive(direct),
            voltage_change=successive(voltage),
            line_change=successive(line),
            bounded=dict(
                max_direct_fraction=float(
                    (rms(control["direct"]) / rms(control["voltage"])).max()
                ),
                leading_change=relative(predicted, leading),
                line_change=relative(control["line"], line),
                shift_A=rms(shift).tolist(),
                density_A_per_m=rms(control["finite"]).tolist(),
            ),
            strips=[],
            windows=[],
        )
    with (
        np.load(folder / f"bands-{n}-{coarse}.npz") as a,
        np.load(folder / "bounded" / f"bands-{n}-{coarse}.npz") as b,
    ):
        quadrature = {}
        for label, groups, previous in (
            ("ordinary", (current, inner, outer), a),
            ("bounded", (bounded, limited_inner, limited_outer), b),
        ):
            quadrature[label] = {
                name: max(
                    np.max(rms(x - y) / rms(x)) for x, y in zip(group, previous[name], strict=True)
                )
                for name, group in zip(("ordinary", "first", "second"), groups, strict=True)
            }
        result["max_quadrature_change"] = quadrature
    for h, x, y in zip(HEIGHTS, current, bounded, strict=True):
        result["strips"].append(
            dict(
                height_m=h,
                rms_A=rms(x).tolist(),
                leading_error=relative(x / np.sqrt(h), leading),
                change=successive(x),
                bounded_change=relative(y, x),
                with_line_A=rms(y - x + shift).tolist(),
                with_line_change=(rms(y - x + shift) / rms(x)).tolist(),
                leg_rms_A=np.sqrt(np.mean(abs(x[:, :, -1]) ** 2, axis=1)).tolist(),
            )
        )
    for h, a, b, c, d in zip(WINDOWS, inner, outer, limited_inner, limited_outer, strict=True):
        estimate = band_coefficient(a, b, h)
        control_estimate = band_coefficient(c, d, h)
        result["windows"].append(
            dict(
                height_m=h,
                ratio=(rms(b) / rms(a)).tolist(),
                bounded_ratio=(rms(d) / rms(c)).tolist(),
                relative=relative(estimate, leading),
                bounded_relative=relative(control_estimate, predicted),
                change=successive(estimate, leading),
                bounded_change=(rms(estimate - control_estimate) / rms(leading)).tolist(),
            )
        )
    return result


def compare_degrees(folder, fine):
    """Keep the same cap degree while changing magnetic resolution."""
    with (
        np.load(folder / f"bands-16-{fine}.npz") as less,
        np.load(folder / f"bands-20-{fine}.npz") as more,
    ):
        result = {k: relative(less[k], more[k]) for k in ("direct", "voltage", "line")}
        result["strips"] = [
            relative(a, b) for a, b in zip(less["ordinary"], more["ordinary"], strict=True)
        ]
        result["windows"] = [
            relative(band_coefficient(a, b, h), band_coefficient(c, d, h))
            for h, a, b, c, d in zip(
                WINDOWS, less["first"], less["second"], more["first"], more["second"], strict=True
            )
        ]
    return result


def figure(source, target, preview):
    """Show how the bounded control transfers current to a sheet."""
    import matplotlib.pyplot as plt

    from experiments.gap_native.common_report import save_figure

    data = json.loads(source.read_text())
    series = data["series"]["20"]
    degrees = data["cap_degree"]
    west = data["cases"].index("west")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    ink, blue, orange, green = "#152b3c", "#295b92", "#a34112", "#007266"
    for ax, title in (
        (left, "A   Current in adjacent bands"),
        (right, "B   Effect of imposing bounded density"),
    ):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d8e2e7", linewidth=0.8)
        ax.set_axisbelow(True)
    windows = series["windows"]
    heights = [w["height_m"] for w in windows]
    for key, p, color, marker, label in (
        ("bounded_ratio", 28, orange, "s", "Bounded, degree 28"),
        ("bounded_ratio", 40, blue, "^", "Bounded, degree 40"),
        ("ratio", 40, green, "o", "Unrestricted, degree 40"),
    ):
        values = [w[key][degrees.index(p)][west] for w in windows]
        left.plot(heights, values, color=color, marker=marker, ms=5, lw=2, label=label)
    left.set_xscale("log")
    ticks = [0.01, 0.1, 1, 10, 100, 1000, 10000]
    left.set_xticks(ticks, ["0.01", "0.1", "1", "10", "100", "1,000", "10,000"])
    left.set_ylim(1.74, 4.27)
    left.set_xlabel("Inner apex height h (m)")
    left.set_ylabel("Ratio of rms currents")
    left.legend(frameon=False, fontsize=9, loc="upper right")
    theory = series["local_work"]
    density = np.array(theory["density_shift_A_per_m"])[:, west]
    leading = np.array(series["leading_A_per_sqrt_m"])[:, west]
    shift = np.array(series["bounded"]["shift_A"])[:, west]
    for measured, name, color, marker, label in (
        (density, "density_factor_per_sqrt_m", orange, "o", "Change in finite density"),
        (shift, "line_factor_sqrt_m", blue, "s", "Transfer to the sheet"),
    ):
        predicted = leading * np.asarray(theory[name])
        right.plot(
            degrees, measured / measured[0], color=color, marker=marker, ms=5, lw=1.6, label=label
        )
        right.plot(
            degrees,
            predicted / predicted[0],
            color=ink,
            ls="--",
            lw=1.5,
            label="Local prediction" if name.startswith("line") else None,
        )
    right.set_xticks(degrees[::2])
    right.set_ylim(0.4, 2.12)
    right.set_xlabel("Cap degree of the field-aligned current")
    right.set_ylabel("Relative to degree 28")
    right.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(preview, dpi=140)
    save_figure(fig, target)


if __name__ == "__main__":
    mode, first, *args = sys.argv[1:]
    root = Path(first)
    if mode == "integrate":
        integrate(root, Path(args[0]), int(args[1]))
    elif mode == "figure":
        figure(root, Path(args[0]), Path(args[1]))
    elif mode == "summarize":
        coarse, fine = map(int, args[:2])
        field, _ = fields(fixed_igrf=True)
        scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
        summary = dict(
            cases=CASES,
            cap_degree=DEGREES.tolist(),
            rows=(coarse, fine),
            magnetic_change=compare_degrees(root, fine),
            fields={
                n: bounded_winds.differences(
                    root / f"n{n}", root / "bounded" / f"n{n}", n, DEGREES
                )
                for n in (16, 20)
            },
            series={n: report(root, n, coarse, fine, scale) for n in (16, 20)},
        )
        Path(args[2]).write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    else:
        raise ValueError(mode)
