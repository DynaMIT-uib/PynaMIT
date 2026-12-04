"""Compare two toroidal reconstructions at the same physical sites."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("step", "native_ring", "geographic_ring"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    step, sm = read_arrays(
        args.step, {}, keys=["upper_work", "response_poloidal_volume_difference"]
    )
    a, am = read_arrays(args.native_ring, {})
    b, bm = read_arrays(
        args.geographic_ring,
        {},
        keys=["fixed_drive", "total_V", "degree", "longitude_rad", "ring_offsets"],
    )
    assert am["step_sha256"] == bm["step_sha256"] == sm["sha256"]
    np.testing.assert_array_equal(a["fixed_drive"], b["fixed_drive"])
    # Each geographic ring starts with its represented control.
    edges = b["ring_offsets"]
    keep = np.concatenate(
        [np.arange(lo + 1, hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    )
    np.testing.assert_array_equal(np.diff(a["ring_offsets"]), np.diff(edges) - 1)
    np.testing.assert_array_equal(b["longitude_rad"][keep], a["apex_longitude_rad"])
    longitude = np.rad2deg(a["apex_longitude_rad"]) % 360
    native = 1000 * (np.stack([a["parent_V"], a["observed_V"]], axis=1) @ a["fixed_drive"])
    geographic = 1000 * (b["total_V"][-1, keep] @ a["fixed_drive"])
    full = len(step["upper_work"])
    sizes = [full - len(step["response_poloidal_volume_difference"]), full]

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9.8, 4.25))
    fig.subplots_adjust(left=0.081, right=0.985, bottom=0.16, top=0.72, wspace=0.12)
    fig.suptitle(
        "Closed-circuit Faraday at the IGRF switch",
        x=0.079,
        ha="left",
        weight="semibold",
        fontsize=15,
        y=0.98,
    )
    fig.text(
        0.08,
        0.875,
        "Same fixed drive and poloidal field; only the toroidal reconstruction changes.",
        fontsize=10,
    )
    for i, (ax, n) in enumerate(zip(axes, sizes, strict=True)):
        x, y = native[:, i], geographic[:, i]
        ax.axhline(0, color="#606c76", lw=1.0)
        ax.vlines(longitude, x, y, color="#858e96", lw=1)
        ax.scatter(longitude, x, s=18, color="#006b72", label="Native shell field", zorder=3)
        ax.scatter(
            longitude,
            y,
            s=46,
            marker="D",
            facecolors="none",
            edgecolors="#a74813",
            lw=1.3,
            label=f"Geographic harmonics, degree {b['degree'][-1]}",
            zorder=4,
        )
        nx, ny = np.sqrt(np.mean(np.array([x, y]) ** 2, axis=1))
        ax.set_title(f"{n} currents   /   RMS:  {nx:.1f} vs {ny:.1f} mV", loc="left", fontsize=10)
        ax.set(
            xlabel="Traced apex longitude (degrees)",
            xlim=(-10, 360),
            xticks=[0, 90, 180, 270, 360],
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.65, color="#d8dfe4")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
    axes[0].set_ylabel("Signed circuit voltage (mV)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.073, 0.843),
        ncol=2,
        fontsize=9,
        handletextpad=0.45,
    )
    fig.savefig(args.geographic_ring.with_suffix(".png"), dpi=155)
