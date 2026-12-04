"""Validate and compare local-current histories on fixed physical paths.

Record each trajectory and observation hash. Electric voltage and
magnetic flux are measured separately, both before the load step and
in response. Report local errors in mV as well as relative to their
own signals, not only relative to a large voltage on another circuit.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays


def measure(folder, tags, *, crossed_energy=False):
    """Match energies, fields and independent perimeters by hash."""
    sources = {}

    def report(stem):
        path = folder / (stem + "-20261119.json")
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def fields(stem):
        return read_arrays(
            folder / (stem + "-20261119.npz"),
            sources,
            keys=[
                "both_q64_magnetic",
                "both_q64_electric",
                "both_q64_induced",
                "both_q48_induced",
            ],
        )

    out = []
    for tag in tags:
        baseline = report("equilibrated-longitude-current-step-P192-" + tag)
        old, om = fields("P192-same-history-ribbons-" + tag)
        assert om["trajectory_sha256"] == baseline["sha256"]
        for source_rule in ("coarse", "fine"):
            suffix = tag + "-" + source_rule
            v = report("local-8x32-coupled-" + suffix)
            assert v["parent_history_sha256"] == baseline["sha256"]
            b = report("local-8x32-independent-boundaries-currents-" + suffix)
            # The early 162-shell energy report predates the finer field
            # measurement. Its crossed successor uses the same history.
            energy_kind = "crossed" if crossed_energy and tag == "k48-m48" else "independent"
            energy = report(f"local-8x32-{energy_kind}-energy-" + suffix)
            obs, m = fields("local-8x32-independent-ribbons-" + suffix)
            assert (
                b["trajectory_sha256"]
                == m["trajectory_sha256"]
                == energy["trajectory_sha256"]
                == v["sha256"]
            )
            assert om["paths"] == m["paths"] and b["times_s"] == m["times_s"] == v["times_s"]
            times = v["times_s"]
            assert energy["times_s"] == times
            if crossed_energy:
                assert {e["rule"] for e in energy["cases"][0]["field_measurements"]} == {
                    "k48-m48-global80-local6",
                    "k64-m80-global112-local8",
                }
            duration = np.r_[np.ones(len(times)), np.diff(times)]
            physical = []
            for data in (old, obs):
                E, F = (data["both_q64_" + key] for key in ("electric", "magnetic"))
                e, f = (x[:, 1:] - x[:, :1] * duration for x in (E, F))
                defect = data["both_q64_induced"]
                np.testing.assert_allclose(defect, e + f, rtol=3e-10, atol=1e-7)
                scale = 0.5 * (abs(e) + abs(f))
                # The physical relative imbalance is undefined at a
                # zero signal. Do not add a floor or drop that test.
                rel = np.divide(defect, scale, out=np.full_like(defect, np.nan), where=scale != 0)
                physical.append(
                    dict(
                        electric=e.tolist(),
                        flux_rate_or_change=f.tolist(),
                        imbalance=defect.tolist(),
                        relative=[
                            [float(z) if np.isfinite(z) else None for z in row] for row in rel
                        ],
                        steady_electric_mV=E[:, 0].tolist(),
                        steady_flux_rate_mV=F[:, 0].tolist(),
                        fine_minus_coarse_contour=(defect - data["both_q48_induced"]).tolist(),
                    )
                )
            signed = physical[-1]["imbalance"]
            out.append(
                dict(
                    tag=tag,
                    source_rule=source_rule,
                    history=v["sha256"],
                    baseline_history=baseline["sha256"],
                    times_s=times,
                    columns=m["columns"],
                    paths=m["paths"],
                    before_after=physical,
                    trial_comparison=v["rows"],
                    shell_checks=v["shell_checks"],
                    independent_half_second_thin_RMS_mV=float(
                        np.sqrt(np.mean(np.array(signed)[:12, 1] ** 2))
                    ),
                    independent_half_second_wide_RMS_mV=float(
                        np.sqrt(np.mean(np.array(signed)[12:, 1] ** 2))
                    ),
                    current=b["rows"][0],
                    energy=energy["cases"][0],
                )
            )
    return dict(
        scope=__doc__,
        observations=out,
        provenance=sources,
        source=Path(__file__).read_text(),
        full_model_accepted=False,
    )


def comparison_plot(data, path):
    """Plot fixed-circuit re-solves and the spatial transfer check."""
    row = data["observations"][-1]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(12.1, 5.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1.23]}
    )
    cases = row["trial_comparison"]
    x = np.arange(6)
    colors = ["#197361", "#b44b21", "#4066a0", "#70558a"]
    for t, (label, marker) in enumerate(
        zip(("0+", "0.5", "5", "20"), ("o", "s", "^", "D"), strict=True)
    ):
        vals = [r["withheld_RMS_mV_then_mWb"][t] for r in cases]
        a.plot(x, vals, color=colors[t], marker=marker, label=label + " s", lw=1.4, ms=5.5)
    a.set_xticks(x, ["none", "1\n4×16", "5\n4×32", "5\n8×16", "25\n8×32", "25 + P\n8×32"])
    a.set_yscale("log")
    a.set_ylabel("Faraday imbalance, RMS (mV)")
    a.set_xlabel("Added currents and (apex × longitude) grid")
    a.set_title("A   Three withheld 250 km circuits", loc="left", fontsize=12)
    a.legend(frameon=False, ncol=2, fontsize=9)
    a.grid(axis="y", alpha=0.2)
    before, after = (np.array(r["imbalance"])[:, 1] for r in row["before_after"])
    y = np.arange(15)
    names = []
    for pp in row["paths"][:12]:
        reg, leg, direction, lon, *_ = pp
        names.append(
            ("closed" if leg is None else f"cap {leg}")
            + ("  u" if direction == "apex" else "  v")
            + f"   {lon:g}"
        )
    names += ["wide 5", "wide 6", "wide 9"]
    b.axhline(5.5, color="#bdc4c9", lw=0.8)
    b.axhline(11.5, color="#bdc4c9", lw=0.8)
    b.axvline(0, color="#859196", lw=0.9)
    b.hlines(y, before, after, color="#aab3b7", lw=1.1)
    b.plot(before, y, "o", color="#39659c", fillstyle="none", label="original", ms=6)
    b.plot(after, y, "s", color="#aa471e", label="25 currents + partners", ms=4.4)
    b.set_yticks(y, names, fontsize=8.5)
    b.invert_yaxis()
    b.set(xlabel="Signed Faraday imbalance at 0.5 s (mV)")
    b.set_title("B   All 15 independently measured paths", loc="left", fontsize=12)
    b.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("rules", nargs="+", choices=["k48-m48", "k64-m80"])
    p.add_argument("--crossed-energy", action="store_true", help="Require both field measurements")
    args = p.parse_args()
    evidence = measure(args.folder, args.rules, crossed_energy=args.crossed_energy)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
    comparison_plot(evidence, args.output.with_suffix(".png"))
