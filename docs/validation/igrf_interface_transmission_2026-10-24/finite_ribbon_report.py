"""Reconcile field and circuit measurements on saved IGRF histories."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays


def report(adjoint, direct, output):
    """Check both pairings and plot the signed circuit residuals."""
    pr = {}
    a, am = read_arrays(adjoint, pr)
    b, bm = read_arrays(direct, pr)
    assert am["geometry_sha256"] == bm["geometry_sha256"] and am["bundles"] == bm["bundles"]
    assert am["rule"][0] == bm["degree"] and bm["column_indices"] == list(range(8))
    before = "u0_v0_original_potentials"
    paired = "u8_v32_paired"
    differences = []
    for j, row in enumerate(bm["rows"]):
        case = before if row["parent"] else paired
        i = next(
            i
            for i, s in enumerate(am["rows"])
            if (s["shell"], s["source"], s["case"]) == (row["model"], "fine", case)
        )
        # A no-addition re-solve reuses the original physical trial.
        # It has a new history hash. Match its full independent output,
        # not just a filename or the half-second row.
        if not row["parent"]:
            assert am["rows"][i]["trajectory"] == row["trajectory"]
        differences.append(np.max(abs(a["signed"][i] - b["signed"][:, j]), axis=0))
    dif = np.max(differences, axis=0)
    np.testing.assert_allclose(dif, 0, atol=1e-6)
    keep = [
        i for i, s in enumerate(am["rows"]) if s["shell"] == "k64-m80" and s["source"] == "fine"
    ]
    last = keep[-1]
    assert am["rows"][last]["case"] == paired
    ref = next(
        i for i, r in enumerate(bm["rows"]) if r["trajectory"] == am["rows"][last]["trajectory"]
    )
    indices = np.array([3, 4])
    signed = a["signed"][last, indices]
    bound = b["bare_tail_bound"][indices, ref]
    markers = ("o", "s")
    colors = ("#276481", "#a45225")
    labels = ("100 km, apex 1.45625", "250 km, apex 1.35")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.35), layout="constrained")
    for j, (color, marker, label) in enumerate(zip(colors, markers, labels, strict=True)):
        y = np.arange(len(keep)) + (j - 0.5) * 0.20
        left.scatter(
            a["signed"][keep, indices[j], 2],
            y,
            s=34,
            color=color,
            marker=marker,
            label=label,
            zorder=3,
        )
        left.errorbar(signed[j, 2], y[-1], xerr=bound[j, 2], fmt="none", ecolor=color, capsize=3)
        time = [0, 0.5, 5, 20]
        right.errorbar(
            time,
            signed[j, 1:5],
            yerr=bound[j, 1:5],
            color=color,
            marker=marker,
            linestyle="--" if j else "-",
            lw=1,
            capsize=3,
            ms=5,
            label=label,
        )
    left.set_yticks(
        np.arange(6),
        [
            "Original",
            "1 + partner",
            "5 + partners: longitude",
            "5 + partners: apex",
            "25 currents only",
            "25 + partners",
        ],
    )
    left.invert_yaxis()
    left.set(xlabel="Faraday imbalance at 0.5 s (mV)")
    right.axhline(0, color="#7f868b", lw=0.8)
    right.set_xscale("symlog", linthresh=1)
    right.set_xticks([0, 0.5, 5, 20], ["0", "0.5", "5", "20"])
    right.set(xlabel="Time after load step (s)", ylabel="Induced Faraday imbalance (mV)")
    left.set_title("A   Fixed distant circuits", loc="left")
    right.set_title("B   Finest trajectory", loc="left")
    right.legend(frameon=False, loc="upper right", fontsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    fig.savefig(output.with_suffix(".png"), dpi=160)
    plt.close(fig)
    summary = dict(
        scope=__doc__,
        geometry_sha256=am["geometry_sha256"],
        trajectory_sha256=am["rows"][last]["trajectory"],
        inputs=pr,
        field_vs_circuit_max_difference_mV_then_mWb=dif.tolist(),
        bundles=[am["bundles"][i] for i in indices],
        signed_mV_then_mWb=signed.tolist(),
        lower_sheet_term_tail_bound_mV_then_mWb=bound.tolist(),
        restored_instantaneous_rate_half_second_mV=a["k64-m80_q9_full"][indices, 2].tolist(),
        half_second_terms_mV=a["fields"][last][:, indices, 2].tolist(),
        terms=am["fields"],
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    with output.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("adjoint", "direct", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    report(args.adjoint, args.direct, args.output)
