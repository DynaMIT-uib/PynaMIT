"""Compare equilibria and voltage limits on held-out circuits."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays

here = Path(__file__).parent
a, am = read_arrays(Path(__file__).with_suffix(".npz"), {})
b, bm = read_arrays(here / "closed-bands-at-172-20261203-twelve-response-limit-both-rings.npz", {})
v, vm = read_arrays(here / "closed-bands-at-172-20261203-184-free-two-ring-physical-check.npz", {})
assert vm["step_sha256"] == am["step_sha256"] and vm["bound_sha256"] == bm["sha256"]
np.testing.assert_array_equal(a["apex_longitude_rad"], b["apex_longitude_rad"])
np.testing.assert_array_equal(a["fixed_drive"], b["fixed_drive"])
counts = a["current_counts"]
V = 1000 * (a["field_V"].sum(axis=1) @ a["fixed_drive"])
np.testing.assert_allclose(V[:, -1], 1000 * (v["observed_V"] @ a["fixed_drive"]), atol=0.0001)
rms = np.linalg.norm(V, axis=0) / np.sqrt(len(V))
floor = [rms[0]]
bands = len(a["band_ends"])
for i in range(1, bands + 1):
    groups = np.eye(i)[np.minimum(np.arange(bands), i - 1)]
    D = b["voltage_per_response"] @ np.kron(groups, np.eye(len(a["fixed_drive"])))
    Q = np.linalg.qr(D, mode="reduced")[0]
    floor.append(np.linalg.norm(V[:, 0] - Q @ (Q.T @ V[:, 0])) / np.sqrt(len(V)))

fig, (summary, sites) = plt.subplots(
    1, 2, figsize=(10.6, 4.1), width_ratios=(1, 1.55), layout="constrained"
)
blue, orange, dark = "#116877", "#b95318", "#243847"
for ax in (summary, sites):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dfe5e7", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=dark)
    ax.axhline(0, color=dark, linewidth=0.9)

summary.plot(counts, rms, "o-", color=blue, lw=2, label="Magnetic solve")
summary.plot(
    counts, floor, "s--", color=orange, lw=1.5, markerfacecolor="white", label="Lower bound"
)
summary.set(
    xticks=counts,
    xlabel="Free current patterns",
    ylabel="Voltage RMS (mV)",
    ylim=(0, 1.23 * max(rms)),
)
summary.set_title("All 16 circuits", loc="left")
summary.legend(frameon=False, ncol=2, fontsize=8.5, loc="upper center", columnspacing=1)
angle = np.degrees(a["apex_longitude_rad"]) % 360
sites.vlines(angle, V[:, 0], V[:, -1], color="#a0b2ba", lw=1.4)
sites.scatter(angle, V[:, 0], color=dark, marker="x", s=42, label=f"{counts[0]} patterns")
sites.scatter(angle, V[:, -1], color=blue, s=35, label=f"{counts[-1]} patterns")
sites.set(
    xticks=np.arange(0, 360, 45), xlabel="Apex longitude (degrees)", ylabel="Signed voltage (mV)"
)
sites.set_ylim(
    1.15 * min(V[:, 0].min(), V[:, -1].min(), 0), 1.37 * max(V[:, 0].max(), V[:, -1].max(), 0)
)
sites.set_title("Each 250 km circuit  ·  target = 0 mV", loc="left")
sites.legend(frameon=False, ncol=2, fontsize=9, loc="upper center")
fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)
