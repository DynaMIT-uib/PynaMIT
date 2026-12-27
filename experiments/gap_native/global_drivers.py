"""Compare forcing from opposite boundaries using one magnetic model."""

import json

import numpy as np

from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble
from experiments.gap_native.global_pulse import CASES, ROOT, experiment
from experiments.gap_native.global_study import compare, sweep, without_mutual
from experiments.gap_native.lower_density import tie_snapshot


def cap_signal(side, q, phi):
    """Return the two derivatives of a smooth incoming potential.

    The same potential is imposed on both caps, with a zero value
    and slope at the rim. The factor 10 kV multiplies the shape.
    """
    a = 0.5 * np.pi * q
    sn, cs = np.sin(a), np.cos(a)
    return 1e4 * np.column_stack(
        (0.5 * np.pi * sn * (2 * cs**2 - sn**2) * np.cos(phi), -(sn**2) * cs * np.sin(phi))
    )


def study(chart, snap, settings, *, direct=False):
    """Retain a fixed outgoing impedance in all cases."""
    ref = assemble(chart, **settings, snapshot=snap, incoming=cap_signal, speed=0.0)
    freq, vec = sweep(ref)
    output = dict(reference=freq)
    rows = []
    for key, model in [
        ("full", ref),
        ("independent", without_mutual(ref)),
        (
            "omit",
            assemble(
                chart,
                **settings,
                snapshot=snap,
                incoming=cap_signal,
                speed=0.0,
                omit_below=1.5 * RE,
            ),
        ),
    ]:
        result, v = experiment(model, direct=direct and key == "full")
        rows.append(v if not rows else v[:, 1:])
        print(key, result, flush=True)
        output[key] = result
    for cut in (1.05, 1.50, 2.98):
        split = assemble(
            chart, **settings, snapshot=snap, incoming=cap_signal, speed=0.0, cut=cut * RE
        )
        info, state = sweep(split)
        output[str(cut)] = dict(
            difference=compare(state, vec),
            trace=np.max([r["trace_error"] for r in info.values()], axis=0).tolist(),
        )
    wind = assemble(chart, **settings, snapshot=snap)
    output["wind_independent"], _ = experiment(without_mutual(wind))
    return output, np.column_stack(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    chart = background(columns=24)
    snap = tie_snapshot()
    ROOT.mkdir(exist_ok=True, parents=True)
    for key in args.cases:
        data, history = study(chart, snap, CASES[key], direct=key in ("base", "fine"))
        (ROOT / f"drivers-{key}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        header = "time_s," + ",".join(
            prefix + "_" + name
            for prefix in ("full", "independent", "omit")
            for name in ("injected_W", "joule_W", "top_W", "storage_rate_W")
        )
        np.savetxt(
            ROOT / f"drivers-{key}.csv",
            history,
            delimiter=",",
            header=header,
            comments="",
            fmt="%.12g",
        )
