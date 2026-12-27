"""Independent short-arc quadrature and intact-line controls.

Express the work per d(log L) dphi. The common basis consists of
unit through currents, voltages and the global potential modes.
"""

import json
from functools import partial
from time import perf_counter

import numpy as np
from kompe.constants import MU0
from numpy.polynomial.legendre import leggauss
from scipy.constants import c

from experiments.gap_native.boris_density import mass_density
from experiments.gap_native.continuity_return import OFFSET, RM, sample_radii
from experiments.gap_native.global_fields import (
    RE,
    RI,
    _axes,
    background,
    geometry,
    gradients,
    harmonics,
    medium,
)
from experiments.gap_native.global_induction import (
    _local_response,
    assemble,
    diagnose,
    exchange,
    solve,
)
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.lower_lines import lower_fractions
from experiments.gap_native.matched_study import FILL, ROOT, TOP, delays, settings, smooth_wave
from pynamit.simulation.electrodynamics.gap_tubes import _direction

PROBES = sample_radii(RM)[1, ::2][::-1]


def moments(H, g, wt, C):
    """Return the two magnetic moments and the voltage work."""
    h = H.swapaxes(-1, -2) * wt[..., None, None]
    return (h @ H).sum(axis=1), -(h @ g).sum(axis=1), C.sum(axis=1)


def intact(chart, side, space, nodes=24):
    """Integrate from the apex to RM with independent Gauss nodes.

    D and t are computed directly in log L, independent of the cap
    coordinate and the outward, nonuniform parent cells.
    """
    n = len(chart["phi"])
    a = np.repeat(PROBES, n)
    x, w = leggauss(nodes)
    angle = np.arccos(np.sqrt(RM / a))[:, None]
    beta = angle * (1 + x) / 2
    r = (a[:, None] / RI) * np.cos(beta) ** 2
    e, er, ea, ep = [
        v.reshape(nodes, -1, 3).swapaxes(0, 1)
        for v in _direction(chart, side, r.T.reshape(-1, n), beta.T.reshape(-1, n))
    ]
    radial = e + r[..., None] * er
    dl = r[..., None] * (2 * np.tan(beta)[..., None] * radial - ea)
    speed = np.linalg.norm(dl, axis=-1)
    t = dl / speed[..., None]
    ds = RI * speed * angle * w / 2
    d = r[..., None, None] * np.stack((radial, ep), axis=-1)
    d -= t[..., None] * (t[..., None, :] @ d)
    area = np.linalg.norm(np.cross(d[..., 0], d[..., 1]), axis=-1)
    theta, phi, axes = _axes(e)
    H = axes @ np.cross(d, t[..., None], axis=-2) / area[..., None, None]
    g = gradients(space, r, theta, phi)
    B2 = sum(v**2 for v in chart["field"].field_components(r * RI, theta, phi))
    rho = mass_density(a[:, None] / RE, r * RI / RE)
    C = (ds * area * (rho / B2 + 1 / (MU0 * c**2)))[..., None, None] * np.linalg.inv(
        d.swapaxes(-2, -1) @ d
    )
    return moments(H, g, MU0 * ds * area, C)


def retained(chart, side, space, cells):
    """Measure only the part of the two parent legs above RM."""
    leg = geometry(chart, RM, 2, cells, True, side, arc_top=TOP, sample_apex=PROBES)
    mask = leg["weight"] == 0
    b = np.pi * np.tan(leg["q"][mask] * np.pi / 2)
    # I_q = S I_logL, V_q = b S^-T V_logL, b = d log L/dq.
    S = np.stack((np.ones_like(b), b), axis=-1)[:, None, :]
    f = 1 - lower_fractions(leg, RM)[mask]
    C = (
        medium(leg, plasmapause=FILL)["C"][mask]
        * (f * b[:, None])[..., None, None]
        / (S[..., None] * S[..., None, :])
    )
    H = leg["H"][mask] * S[..., None, :]
    g = gradients(space, leg["radius"][mask] / RI, leg["theta"][mask], leg["phi"][mask])
    wt = MU0 * f * leg["area"][mask] * leg["length"][mask] / b[:, None]
    return moments(H, g, wt, C)


def relative(y, x):
    """Measure a relative Frobenius error across all components."""
    return float(np.linalg.norm(y - x) / np.linalg.norm(x))


def work_errors(chart):
    """Compare both legs with intact, independently sampled arcs."""
    space = harmonics(4, 4, TOP, max_order=2)

    def stacked(fun, *args):
        return [
            np.stack(v).reshape(2, len(PROBES), -1).transpose(1, 0, 2)
            for v in zip(*(fun(chart, side, space, *args) for side in (1, -1)), strict=True)
        ]

    ref = stacked(intact)
    out = {}
    for key, y in [("gauss48", stacked(intact, 48))] + [
        (k, stacked(retained, k)) for k in (32, 64, 128, 256)
    ]:
        out[key] = {
            name: [relative(i, j) for i, j in zip(a, b, strict=True)]
            for name, a, b in zip(("self", "mutual", "inertia"), y, ref, strict=True)
        }
    return out


def intact_current(ref, z, s):
    """Close both legs at the real apex with the same global field."""
    legs = ref["legs"][:2]
    response = [_local_response(leg, s) for leg in legs]
    both = response[0][:, :2] + response[1][:, :2]
    coeff = np.r_[-z, 1.0]
    V = np.linalg.solve(both[:, :, -2:], (both[:, :, :-2] @ coeff)[..., None])
    chi = z[ref["space"]["low"].shape[1] :]
    result = []
    for leg, r in zip(legs, response, strict=True):
        i = r[:, :, :-2] @ coeff - (r[:, :, -2:] @ V)[..., 0]
        K = ((leg["X"] @ i[..., None])[..., 0] + leg["foot"]["stream"] @ chi) / RI
        result.append(K[leg["w"] == 0])
    return np.stack(result).reshape(2, len(PROBES), -1)


def compare(chart, snapshot):
    """Compare physical sheet currents at fixed global potentials."""
    opts = settings("filled")
    probes = dict(sample_apex=PROBES, snapshot=snapshot)
    ref = assemble(chart, **probes, **dict(opts, rm=3 * RE))
    m = assemble(chart, **probes, **opts)
    out = {}
    for T in (60, 10, 5):
        s = (1 + 2j * np.pi) / T
        x = solve(m, s, return_time=delays(m))
        v = diagnose(m, x, s)
        a = intact_current(ref, x["z"], s)
        b = np.stack([v["sheet"][i][m["legs"][i]["w"] == 0] for i in (2, 3)]).reshape(a.shape)
        out[T] = [relative(b[:, j], a[:, j]) for j in range(len(PROBES))]
    return out


def sensitivities(chart, snapshot, wave):
    """Measure cut invariance, changing the actual model, and cost."""
    opts = settings("filled")
    out = {}
    z = {}
    for case, config in [
        ("reference", {}),
        ("low", dict(cut=1.5 * RE)),
        ("high", dict(cut=RM)),
        ("extent", dict(arc_top=3.5 * RE)),
        ("move", dict(rm=2.95 * RE)),
        ("delay", dict(arc_top=None)),
        ("resolved", dict(rows=48)),
        ("resolved_move", dict(rows=48, rm=2.95 * RE)),
        ("resolved_extent", dict(rows=48, arc_top=3.5 * RE)),
    ]:
        if wave:
            opts.update(speed=0, incoming=partial(smooth_wave, rm=config.get("rm", RM)))
        t = perf_counter()
        m = assemble(chart, snapshot=snapshot, **dict(opts, **config))
        dt = delays(m)
        result = dict(build=perf_counter() - t, unknowns=len(m["H"]))
        for T in (60, 10, 5):
            s = (1 + 2j * np.pi) / T
            t = perf_counter()
            for _ in range(3):
                x = solve(m, s, return_time=dt)
            elapsed = (perf_counter() - t) / 3
            v = diagnose(m, x, s)
            q = dict(
                heat=v["joule"],
                magnetic=v["magnetic"],
                kinetic=v["kinetic"],
                open=v["open"],
                work=v["error"],
                div=v["div"],
                seconds=elapsed,
            )
            if m["cut"] is not None:
                q["exchange"] = max(
                    np.max(a["error"]) for a in exchange(m, x, s) if a["error"].size
                )
            if case == "reference":
                z[T] = x["z"]
            else:
                base = "resolved" if case.startswith("resolved_") else "reference"
                q["relative_heat"] = abs(q["heat"] / out[base][T]["heat"] - 1)
                if case in ("low", "high"):
                    q["relative_state"] = relative(x["z"], z[T])
            result[T] = q
        out[case] = result
    return out


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    snap = tie_snapshot()
    values = dict(offset=OFFSET[::2][::-1].tolist())
    for kind in ("dipole", "igrf"):
        chart = background(kind, 16)
        values[kind] = dict(blocks=work_errors(chart), current=compare(chart, snap))
        print(kind, values[kind]["current"], flush=True)
        if kind == "igrf":
            for name, wave in (("wind", False), ("wave", True)):
                values[name] = sensitivities(chart, snap, wave)
    (ROOT / "work.json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
