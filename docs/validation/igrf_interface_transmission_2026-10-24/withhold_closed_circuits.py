"""Withhold localized currents without changing the physical observers.

Use the independently measured arc voltage and flux on all eight
250 km circuits, whether or not their current is used in the ODE.
The two boundary fields remain free in the same degree-192 space.
No circuit result is used to select or tune the omitted current.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step


def compare(path, output):
    """Equilibrate and evolve once per omitted current."""
    pr = {}
    s, meta = read_arrays(path, pr)
    t = s["times"]
    dt = np.diff(t)
    duration = np.r_[np.ones(len(t)), dt]
    candidates = np.arange(83, 88)
    assert meta["free_degree"] == 192 and np.isin(candidates, s["both_retained"]).all()
    rows = []
    subsets = [
        ("all_five", []),
        ("none", candidates),
        ("centre_only", candidates[1:]),
        ("meridional_triplet", candidates[3:]),
        ("longitude_triplet", candidates[1:3]),
    ]
    subsets.extend((f"omit_{i}", [c]) for i, c in enumerate(candidates))
    F, E = s["compact_flux_mWb"], s["compact_voltage_mV"]
    for label, omit in subsets:
        ix = np.setdiff1d(s["both_retained"], omit)
        if label == "all_five":
            x, v, avg, pre = (s["both_" + k] for k in ("state", "rate", "mean", "pre_rate"))
        else:
            take = np.ix_(ix, ix)
            x, v, avg, pre = equilibrated_load_step(
                s["mass"][take],
                s["work"][take],
                s["unit_drive"][ix],
                t,
                drive_scale=meta["drive_scale"],
            )
        flux = F[:, ix] @ (np.column_stack((v, np.diff(x, axis=1))) - pre[:, None] * duration)
        voltage = E[:, ix] @ (np.column_stack((x, avg * dt)) - x[:, :1] * duration)
        combined = flux + voltage
        rows.append(
            dict(
                case=label,
                omitted=(np.asarray(omit, dtype=int) - 83).tolist(),
                steady_eight_mV=(F[:, ix] @ pre + E[:, ix] @ x[:, 0]).tolist(),
                eight_flux_mV_then_mWb=flux.tolist(),
                eight_voltage_mV_then_mWb=voltage.tolist(),
                eight_sum_mV_then_mWb=combined.tolist(),
                three_never_used_RMS_mV_then_mWb=np.sqrt(
                    np.mean(combined[5:] ** 2, axis=0)
                ).tolist(),
            )
        )
    raw = Path(__file__).read_bytes()
    with output.open("x") as stream:
        json.dump(
            dict(
                scope=__doc__,
                trajectory_sha256=meta["sha256"],
                geometry_sha256=meta["geometry_sha256"],
                rule=meta["rule"],
                times_s=t.tolist(),
                rows=rows,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                executed_source=raw.decode(),
                provenance=pr,
                full_model_accepted=False,
            ),
            stream,
            allow_nan=False,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trajectory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    compare(a.trajectory, a.output)
