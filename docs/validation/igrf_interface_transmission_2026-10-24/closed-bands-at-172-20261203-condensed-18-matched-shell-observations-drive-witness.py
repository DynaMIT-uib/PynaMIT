"""Show which drives exclude zero on the sixteen fixed ring circuits."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays

packet = Path(__file__).with_suffix(".npz")
a, m = read_arrays(packet, {})
assert m["checks"] == [
    "closed-bands-at-172-20261203-condensed-T128-check.npz",
    "closed-bands-at-172-20261203-condensed-15-matched-shell-observations.npz",
    "closed-bands-at-172-20261203-residual-T128-check.npz",
    "closed-bands-at-172-20261203-condensed-18-matched-shell-observations.npz",
]
distance = np.sqrt(a["squared_distance_to_zero"])
interval = a["signed_bounds_V"] * (1000 / np.sqrt(len(a["site_weights"])))
labels = ["15 fields\nP", "15 fields\nP + T blocks", "18 fields\nP", "18 fields\nP + T blocks"]
x = np.arange(len(labels))
fig, (zero, voltage) = plt.subplots(1, 2, figsize=(9.1, 3.7), layout="constrained")
for ax in (zero, voltage):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_xlim(-0.4, len(x) - 0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
zero.axhline(1, color="0.28", lw=1, ls=":")
zero.plot(x, distance[:, 0], "o-", color="C0", label="Original drive")
zero.plot(x, distance[:, 1], "s--", color="C1", label="Frozen diagnostic drive")
zero.set_yscale("log")
zero.set_ylabel("Distance to zero / allowed radius")
zero.set_title("Above one excludes zero", loc="left")
zero.legend(frameon=False, fontsize=8.5)
voltage.axhline(0, color="0.28", lw=1, ls=":")
voltage.vlines(x, *interval.T, color="C1", linewidth=2.5)
for bound in interval.T:
    voltage.plot(x, bound, "_", color="C1", markersize=11, markeredgewidth=1.8)
voltage.set_ylabel("Signed site projection / √16 (mV)")
voltage.set_title("Same drive and site weights", loc="left")
fig.savefig(packet.with_suffix(".png"), dpi=160)
