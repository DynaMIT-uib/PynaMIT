"""Separate a magnetic sheet jump from its finite-degree reconstruction.

Use the spherical basis (outward, south, east). The line is the
intersection of the separatrix with a sphere inside the gap.
Its strength is amperes per radian of label longitude.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.special import eval_legendre

from experiments.gap_native import apex_shells, common_ribbons
from experiments.gap_native.igrf_pairing import RI, RM, fields


def jump_vectors(field, tangent, side):
    """Cap minus belt B per A/rad from Ampere and radial curl alone.

    The field and tangent have component axes first. The latter
    has two horizontal components in metres per longitude radian.
    side is -1 in the south, +1 in the north.
    """
    u = np.sign(field[0]) * field / np.linalg.norm(field, axis=0)
    length = np.linalg.norm(tangent, axis=0)
    # t = rhat x nu where nu points into the cap on the sphere.
    t = -side * np.vstack((np.zeros_like(length), tangent)) / length
    nu = np.stack((t[0], t[2], -t[1]))
    radial = np.zeros_like(t)
    radial[0] = 1
    normal = u[0] * nu - (u * nu).sum(axis=0) * radial
    sine = np.linalg.norm(normal, axis=0)
    normal /= sine
    full = MU0 * np.cross(u.T, normal.T).T / (length * sine)
    toroidal = MU0 * t / length
    return full, toroidal


def jump_per_amp(field, columns):
    """Evaluate the Ampere jump per A/rad at 310 km altitude."""
    radius = RI + 200e3
    if field.kind == "dipole":
        return np.full((2, columns), MU0 / (radius * np.sqrt(radius / RM)))
    longitude = np.arange(columns) * 360 / columns
    apex, _ = apex_shells.apex_surface(field, RM, longitude)
    grids = next(apex_shells.descending_crossings(field, apex, [radius]))
    jump = []
    for side, grid in zip((-1, 1), grids, strict=True):
        tangent = common_ribbons.tangent(grid, columns, radius)
        B = np.asarray(field.evaluate(grid, radius))
        full, _ = jump_vectors(B, tangent, side)
        jump.append(np.linalg.norm(full, axis=0))
    return np.array(jump)


def geometry(field, columns):
    """Compare per-unit jumps on each IGRF leg at three radii."""
    longitude = np.arange(columns) * 360 / columns
    apex, _ = apex_shells.apex_surface(field, RM, longitude)
    radii = np.array([RM - 100e3, (RI + RM) / 2, RI + 200e3])
    records = []
    for r, pair in zip(radii, apex_shells.descending_crossings(field, apex, radii), strict=True):
        for side, grid in zip((-1, 1), pair, strict=True):
            B = np.asarray(field.evaluate(grid, r))
            tangent = common_ribbons.tangent(grid, columns, r)
            full, toroidal = jump_vectors(B, tangent, side)
            norm = np.linalg.norm(full, axis=0)
            relative = np.linalg.norm(full - toroidal, axis=0) / norm
            alignment = (B[1:] * tangent).sum(axis=0) / (
                np.linalg.norm(B, axis=0) * np.linalg.norm(tangent, axis=0)
            )
            np.testing.assert_allclose(relative, abs(alignment), atol=1e-13)
            records.append(
                dict(
                    radius_m=float(r),
                    leg="south" if side == -1 else "north",
                    missing_rms=float(np.sqrt(np.mean(relative**2))),
                    missing_max=float(np.max(relative)),
                    radial_max=float(np.max(abs(full[0]) / norm)),
                    full_rms_nT_per_kA=float(1e12 * np.sqrt(np.mean(norm**2))),
                )
            )
    return records


def step_modes(degree):
    """Return degrees and odd Legendre coefficients of sign(x)."""
    n = np.arange(1, degree + 1, 2)
    return n, eval_legendre(n - 1, 0) - eval_legendre(n + 1, 0)


def band_jump(degree, width):
    """Measure the radial step of sign(x) in opposite bands.

    x is the cosine of colatitude. The odd harmonic coefficients
    are P_(n-1)(0)-P_(n+1)(0). Integrate each harmonic exactly
    over 0 < x < width and compare with the unit positive mean.
    """
    n, origin = step_modes(degree)
    end = eval_legendre(n - 1, width) - eval_legendre(n + 1, width)
    return float(origin @ ((origin - end) / (2 * n + 1)) / width)


def figure(data, output):
    """Show what a progressively narrower strip can measure."""
    import matplotlib.pyplot as plt

    from experiments.gap_native.common_report import save_figure

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.0), layout="constrained")
    ink, blue, rust = "#253c48", "#175a84", "#bb5219"
    left.set_title("A    Radial field near the sheet", loc="left", weight="bold")
    x = np.linspace(-0.15, 0.15, 1201)
    for start, stop, height in ((-0.15, 0, -1), (0, 0.15, 1)):
        left.plot(
            [start, stop],
            [height, height],
            color=ink,
            lw=1.4,
            ls="--",
            label="Exact" if start < 0 else None,
        )
    for degree, color in ((32, rust), (128, blue)):
        n, c = step_modes(degree)
        field = c @ eval_legendre(n[:, None], x)
        left.plot(x, field, color=color, lw=1.8, label=f"Degree {degree}")
    left.set(
        xlim=(-0.15, 0.15),
        ylim=(-1.25, 1.78),
        yticks=[-1, -0.5, 0, 0.5, 1],
        xlabel="Cosine of colatitude",
        ylabel="Normalized radial field",
    )
    left.legend(frameon=False, ncol=3, loc="upper center", columnspacing=1.0, fontsize=9)
    right.set_title("B    Jump recovered from band means", loc="left", weight="bold")
    degrees = [int(k) for k in data["fraction"]]
    fraction = 100 * np.array(list(data["fraction"].values()))
    for i, color, marker, label in (
        (1, blue, "o", r"$w = 1/\sqrt{N}$"),
        (0, rust, "s", r"$w = 1/N^2$"),
    ):
        right.plot(degrees, fraction[:, i], color=color, lw=2, marker=marker, label=label)
    right.set(
        xscale="log",
        ylim=(-5, 105),
        xlabel="Maximum harmonic degree N",
        ylabel="Fraction of exact jump (%)",
    )
    right.set_xticks(degrees, labels=[str(n) for n in degrees])
    right.minorticks_off()
    right.legend(frameon=False, loc="center right")
    for ax in (left, right):
        ax.grid(axis="y", color="#d8dee5", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, output)


if __name__ == "__main__":
    field, _ = fields(fixed_igrf=True)
    runs = {str(c): geometry(field, c) for c in (48, 96, 128)}
    bands = {
        str(n): [band_jump(n, w) for w in (1 / n**2, 1 / np.sqrt(n), 0.1)]
        for n in (8, 32, 128, 512)
    }
    data = dict(geometry=runs, widths=["1/n^2", "1/sqrt(n)", "0.1"], fraction=bands)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if len(sys.argv) > 2:
        figure(data, Path(sys.argv[2]))
