"""One-sided currents on a cut, at RM and at the exterior separatrix."""

import json

import numpy as np

from experiments.gap_native.continuity_maps import ROOT
from experiments.gap_native.continuity_return import (
    RM,
    SEP,
    differences,
    null_time,
    rms,
    sample_radii,
    traces,
)
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.lower_density import tie_snapshot

CUT = 1.5 * RE


def study(chart, snapshot, *, light=False, caps=2, wind=True, recut=True):
    """Resolve the approach to each interface at fixed global order."""
    boundaries = dict(cut=CUT, load=RM, outer=SEP)
    probes = np.concatenate([sample_radii(b).ravel() for b in boundaries.values()])
    model = assemble(
        chart,
        snapshot=snapshot,
        rows=14,
        degree=5,
        max_order=3,
        radial=4,
        order=8,
        cells=40,
        travel_time=True,
        cap_modes=caps,
        light_background=light,
        sample_apex=probes,
        cut=CUT if recut else None,
        incoming=None if wind else cap_signal,
        speed=100 if wind else 0,
    )
    delays = null_time(model["legs"][2]["apex"])
    output = {}
    for T in (60, 10):
        s = (1 + 2j * np.pi) / T
        for key, delay in [("escape", None), ("return", delays)]:
            state = solve(model, s, return_time=delay)
            v = diagnose(model, state, s)
            results = dict(work=v["error"], terminal=v["open"], heat=v["joule"])
            if recut:
                results["exchange"] = max(np.max(b["error"]) for b in exchange(model, state, s))
            for name, radius in boundaries.items():
                x = traces(model, v["sheet"], s, radius)
                a = differences(x)
                fac = a["fac"]
                results[name] = dict(
                    flux=rms(a["flux"]).tolist(),
                    tangent=rms(a["tangent"]).tolist(),
                    fac=rms(fac[:, 0] - fac[:, 1]).tolist(),
                    amplitude=rms(x[0, :, 0]).tolist(),
                )
            output[f"{key}{T}"] = results
    return output


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    chart = background(columns=24)
    snap = tie_snapshot()
    for name, opts in [
        ("wind", {}),
        ("wave", dict(wind=False)),
        ("light", dict(light=True)),
        ("smooth", dict(light=True, caps=0)),
        ("unsplit", dict(recut=False)),
    ]:
        results = study(chart, snap, **opts)
        (ROOT / f"traces-{name}.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
        print(name, [(k, round(v["load"]["flux"][-1], 3)) for k, v in results.items()], flush=True)
