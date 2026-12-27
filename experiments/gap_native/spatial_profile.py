"""Separate sheet and volume errors on one IGRF footprint grid."""

import json

import numpy as np

from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.spatial_pulse import FINE, ROOT


def restricted_response(model, s, *, stream, potential):
    """Restrict the sheet and volume subspaces independently."""
    space = model["space"]
    k, m = space["low"].shape
    k0, m0 = space["base"]["low"].shape
    nk = k if stream else k0
    nm = m if potential else m0
    ix = np.r_[0:nm, m : m + nk]
    reduced = dict(
        model,
        space=dict(space, low=space["low"][:nk, :nm]),
        H=model["H"][np.ix_(ix, ix)],
        R=model["R"][:nk, :nk],
        f=model["f"][:nk],
        legs=[
            dict(g, B=g["B"][:, :, :nm], forward=g["forward"][:, :, :nk], back=g["back"][:, :nk])
            for g in model["legs"]
        ],
    )
    x = solve(reduced, s)
    z = np.zeros(m + k, complex)
    z[ix] = x["z"]
    return diagnose(model, dict(x, z=z), s)


def study(chart, snapshot):
    """Observe both sides of the last closed footprint."""
    s = (1 + 2j * np.pi) / 60
    settings = dict(FINE, snapshot=snapshot, speed=0.0, incoming=cap_signal, cap_modes=2)
    base = assemble(chart, degree=4, **settings)
    ref = assemble(chart, degree=10, **settings)
    legs = base["legs"]
    cols = len(chart["phi"])
    latitude = np.concatenate(
        [g["side"] * np.degrees(np.arccos(np.sqrt(RI / g["apex"])))[::cols] for g in legs]
    )
    areas = np.concatenate([g["w"] * g["foot"]["area"] for g in legs])
    results = {}
    profiles = [latitude]
    for name, stream, potential in (
        ("reference", True, True),
        ("plain", False, False),
        ("sheet", True, False),
        ("volume", False, True),
        ("both", True, True),
    ):
        if name == "reference":
            val = diagnose(ref, solve(ref, s), s)
            target = np.vstack(val["sheet"])
        else:
            val = restricted_response(base, s, stream=stream, potential=potential)
        K = np.vstack(val["sheet"])
        rms = np.sqrt(np.mean(np.sum(abs(K) ** 2, axis=1).reshape(-1, cols), axis=1))
        profiles.append(rms)
        delta = areas * np.sum(abs(K - target) ** 2, axis=1)
        total = areas @ np.sum(abs(target) ** 2, axis=1)
        results[name] = dict(
            joule_MW=val["joule"] / 1e6,
            sheet_error=np.sqrt(delta.sum() / total),
            power_error=val["error"],
        )
    return results, np.column_stack(profiles)


if __name__ == "__main__":
    result, data = study(background(columns=32), tie_snapshot())
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "profile.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savetxt(
        ROOT / "profile.csv",
        data,
        delimiter=",",
        fmt="%.12g",
        comments="",
        header="latitude_deg," + ",".join(f"{name}_A_m" for name in result),
    )
