"""Cross-check footprint diagnostics against the preceding FAC study."""

import json

import numpy as np

from experiments.gap_native.continuity_maps import ROOT
from experiments.gap_native.continuity_return import OFFSET, SEP, null_time, rms, sample_radii
from experiments.gap_native.fac_map import exposure
from experiments.gap_native.fac_pulse import relative
from experiments.gap_native.fac_study import ROOT as REFERENCE
from experiments.gap_native.fac_summary import compare


def summary():
    """Keep spatial, time and source comparisons separate."""
    result = dict(offset=OFFSET.tolist(), travel=null_time(sample_radii(SEP)[0]).tolist())
    for name in ("null", "abrupt", "fine", "check", "joined", "split"):
        with np.load(ROOT / f"return-{name}.npz") as data:
            a, b = data["fac"][-1].transpose(1, 0, 2, 3)
            result[name] = dict(
                flux=rms(data["flux"][-1]).tolist(),
                tangent=rms(data["tangent"][-1]).tolist(),
                fac_inner=rms(a).tolist(),
                fac_outer=rms(b).tolist(),
                fac_jump=rms(a - b).tolist(),
                work=data["work"].item(),
                min_power=data["min_power"].item(),
                pre=np.max(abs(data["flux"][0])),
            )
    before = json.loads((REFERENCE / "checks.json").read_text())
    x, y = [dict(np.load(ROOT / f"wind-{n}.npz")) for n in ("medium", "large")]
    wind = {}
    for T in ["60", "10", "5"]:
        wind[T] = dict(
            previous=before["maps"]["wind"][T]["all"],
            sampled=compare(x["fac" + T], y["fac" + T], y["area"]),
        )
    result["wind"] = wind
    x, y = [dict(np.load(ROOT / f"pulse-{n}.npz")) for n in ("compact", "refined")]
    t = x["time"]
    np.testing.assert_array_equal(t, y["time"])
    pulses = {}
    for T in ["10", "5"]:
        a, b = x["fac" + T], y["fac" + T]
        avg, _, end = exposure(a, x["area"], t)
        avg_ref, area, _ = exposure(b, y["area"], t)
        early = (t >= 0) & (t <= int(T))
        visible = (end >= 0) & (end <= int(T))
        old = before["refinement"]["fast"][T]
        pulses[T] = dict(
            previous=old,
            all=compare(a, b, y["area"]),
            early=compare(a[early], b[early], y["area"]),
            exposure=compare(avg[visible], avg_ref[visible], area),
        )
        for n, data in zip(("compact", "refined"), (x, y), strict=True):
            with np.load(REFERENCE / f"pulse-{n}-fast.npz") as orig:
                p = orig["joule" + T]
                pulses[T][n + "_joule_change"] = relative(data["joule" + T], p, 1.0)
    result["pulses"] = pulses
    return result


if __name__ == "__main__":
    (ROOT / "summary.json").write_text(json.dumps(summary(), indent=2, allow_nan=False) + "\n")
