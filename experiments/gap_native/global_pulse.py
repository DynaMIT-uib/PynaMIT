"""Passive frequency reduction and pulse response of the cold model.

Project the whole reciprocal magnetic form, kinetic stiffness,
Hall and Pedersen terms and outgoing resistance on real solutions
for one spatial driver. The resulting small model is reusable for
arbitrary time histories of that driver within the resolved band.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from experiments.gap_native.boris_pulse import invert
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble, solve
from experiments.gap_native.lower_density import tie_snapshot

ROOT = Path(__file__).resolve().parents[2] / "output/gap-global-energy-2026-12-27"
CASES = dict(
    base={},
    fine=dict(degree=4, radial=5, rows=16, order=6, cells=32),
    higher=dict(degree=5, radial=6, rows=16, order=6, cells=32),
    angular6=dict(degree=6, radial=7, rows=16, order=6, cells=32),
    dense=dict(degree=4, radial=5, rows=28, order=8, cells=48),
)


def reduce_drive(model, frequencies, *, cutoff=1e-13):
    """Condense the cold spatial response by real congruence.

    Keep both phases of the complex solutions. Orthonormalize
    in real power units at s=1/10 per second. Inspect retained
    eigenvalues before using the reduced solve on another band.
    """
    if model["sound"] is not None:
        raise ValueError("The acoustic states require a separate reduction.")
    if not len(frequencies) or not 0 <= cutoff < 1:
        raise ValueError("Provide sample frequencies and a relative cutoff in [0,1).")
    snapshots = [solve(model, s) for s in frequencies]

    def columns(values):
        a = np.stack(values, axis=-1)
        return np.concatenate((a.real, a.imag), axis=-1)

    Z = columns([v["z"] for v in snapshots])
    k, m = model["space"]["low"].shape
    H = Z.T @ model["H"] @ Z
    A = np.zeros_like(H)
    R = np.zeros_like(H)
    top = np.zeros_like(H)
    wind = np.zeros(len(A))
    currents = []
    for j, leg in enumerate(model["legs"]):
        U = columns([v["current"][j] for v in snapshots])
        currents.append(U)
        w = leg["w"][:, None, None]
        weighted = (U * w).reshape(-1, len(A)).T
        coupling = weighted @ (leg["B"] @ Z[:m]).reshape(-1, len(A))
        H += weighted @ (leg["L"] @ U).reshape(-1, len(A)) + coupling + coupling.T
        A += weighted @ (leg["A"] @ U).reshape(-1, len(A))
        if leg["terminal"] is not None:
            outgoing = (U[:, :2] * w).reshape(-1, len(A)).T
            top += outgoing @ (leg["terminal"] @ U[:, :2]).reshape(-1, len(A))
            if leg["source"] is not None:
                wind += outgoing @ leg["source"].ravel()
        f = leg["foot"]
        K = leg["X"] @ U + f["stream"] @ Z[m:]
        current = (K * w * f["area"][:, None, None]).reshape(-1, len(A)).T
        R += current @ (f["R"] @ K).reshape(-1, len(A))
        wind += current @ f["emf"].ravel()

    def sym(b):
        return (b + b.T) / 2

    metric = sym(0.1 * H + 10 * A + R + top)
    ev, vec = eigh(metric)
    if ev[0] < -1e-10 * ev[-1] or ev[-1] <= 0:
        raise ArithmeticError("Invalid projected energy. Check the driver and line basis.")
    keep = ev > cutoff * ev[-1]
    W = vec[:, keep] / np.sqrt(ev[keep])
    return dict(
        H=sym(W.T @ H @ W),
        A=sym(W.T @ A @ W),
        R=W.T @ R @ W,
        top=sym(W.T @ top @ W),
        f=W.T @ wind,
        Z=Z @ W,
        current=[x @ W for x in currents],
    )


def response(rom, s):
    """Reduced current coefficients for a unit spatial driver."""
    return np.linalg.solve(rom["R"] + rom["top"] + s * rom["H"] + rom["A"] / s, rom["f"])


def pulse(freq, time, modes, system):
    """Recover signed sheet currents, power and storage over time.

    modes=None selects an independent, direct frequency solve.
    """
    if modes is None:
        solutions = [solve(system, s) for s in freq]
        past = np.stack([x["z"] for x in solutions])
        current = [np.stack([x["current"][j] for x in solutions]) for j in range(4)]
        rate = None
    else:
        amplitudes = np.stack([response(modes, s) for s in freq])
        past = amplitudes @ modes["Z"].T
        current = [
            np.einsum("ink,tk->tin", u, amplitudes, optimize=True) for u in modes["current"]
        ]
        a = invert(freq, amplitudes, time)
        da = invert(freq, freq[:, None] * amplitudes, time)
        displacement = invert(freq, amplitudes / freq[:, None], time)
        rate = np.sum((a @ modes["H"]) * da + (a @ modes["A"]) * displacement, axis=1)
    k = len(system["f"])
    chi = invert(freq, past[:, -k:], time)
    joule = np.zeros_like(time)
    wind = np.zeros_like(time)
    injected = np.zeros_like(time)
    top = np.zeros_like(time)
    state = []
    for leg, x in zip(system["legs"], current, strict=True):
        # Invert only the sheet and terminating current.
        f = leg["foot"]
        w = leg["w"][:, None]
        line = (leg["X"] @ x.transpose(1, 2, 0)).transpose(2, 0, 1)
        K = invert(freq, line.reshape(len(freq), -1), time)
        K += chi @ f["stream"].reshape(-1, k).T
        K = K.reshape(len(time), -1, 2)
        area = w * f["area"][:, None]
        joule += np.sum(K * (f["R"] @ K[..., None])[..., 0] * area, axis=(1, 2))
        wind += np.sum(K * f["emf"] * area, axis=(1, 2))
        state.append((K * np.sqrt(area)).reshape(len(time), -1))
        if leg["terminal"] is not None:
            u = invert(freq, x[:, :, :2].reshape(len(freq), -1), time).reshape(len(time), -1, 2)
            top += np.sum(u * (leg["terminal"] @ u[..., None])[..., 0] * w, axis=(1, 2))
            if leg["source"] is not None:
                injected += np.sum(u * leg["source"] * w, axis=(1, 2))
    envelope = np.sin(np.pi * np.clip(time / 60, 0, 1)) ** 6
    wind *= envelope
    injected *= envelope
    sheet = np.column_stack(state)
    return dict(sheet=sheet, wind=wind, injected=injected, joule=joule, top=top, rate=rate)


def experiment(system, *, direct=False, refine=False):
    """Compare a 60 s pulse with a direct solve."""
    window, dt, sigma = (480, 1.0, 19) if refine else (384, 2.0, 15)
    freq = sigma / window + 2j * np.pi * np.fft.rfftfreq(round(window / dt), dt)
    time = np.arange(-15.0, 180.25, 0.5)
    samples = (15 + 2j * np.pi * np.r_[np.arange(24), 25, 28, 33, 39]) / 384
    t = perf_counter()
    rom = reduce_drive(system, samples)
    setup = perf_counter() - t
    start = perf_counter()
    for s in freq:
        response(rom, s)
    elapsed = perf_counter() - start
    v = pulse(freq, time, rom, system)
    peak = v["joule"].argmax()
    storage = np.cumsum(v["rate"][:-1] + v["rate"][1:]) * 0.25
    data = dict(
        modes=len(rom["f"]),
        setup_s=setup,
        solve_ms=1e3 * elapsed / len(freq),
        peak_MW=v["joule"][peak] / 1e6,
        peak_s=time[peak],
        joule_GJ=np.trapezoid(v["joule"], time) / 1e9,
        top_GJ=np.trapezoid(v["top"], time) / 1e9,
        wind_GJ=np.trapezoid(v["wind"], time) / 1e9,
        injected_GJ=np.trapezoid(v["injected"], time) / 1e9,
        stored_GJ=storage[-1] / 1e9,
        pre=v["joule"][time < 0].max() / v["joule"].max(),
        error=np.max(abs(v["wind"] + v["injected"] - v["joule"] - v["top"] - v["rate"]))
        / (v["wind"] + v["injected"]).max(),
    )
    if direct:
        t = perf_counter()
        exact = pulse(freq, time, None, system)
        data["direct_s"] = perf_counter() - t
        data["error_vs_full"] = {
            k: np.linalg.norm(v[k] - exact[k]) / np.linalg.norm(exact[k])
            for k in ("sheet", "joule", "top")
        }
        data["direct_GJ"] = np.trapezoid(exact["joule"], time) / 1e9
    return data, np.column_stack(
        (time, v["wind"] + v["injected"], v["joule"], v["top"], v["rate"])
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cases", nargs="+", choices=CASES)
    arg.add_argument("--columns", type=int, default=24)
    arg.add_argument("--direct", action="store_true")
    arg.add_argument("--refine", action="store_true")
    args = arg.parse_args()
    chart = background(columns=args.columns)
    snap = tie_snapshot()
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        base = f"pulse-{name}-{args.columns}" + ("-refined" if args.refine else "")
        rows = None
        d = {}
        for key, cut in [("full", None), ("omit", 1.5 * RE)]:
            system = assemble(chart, **CASES[name], snapshot=snap, omit_below=cut)
            d[key], v = experiment(system, direct=args.direct, refine=args.refine)
            rows = v if rows is None else np.column_stack((rows, v[:, 1:]))
            print(base, key, d[key], flush=True)
            del system
        (ROOT / (base + ".json")).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
        np.savetxt(
            ROOT / (base + ".csv"),
            rows,
            delimiter=",",
            fmt="%.12g",
            comments="",
            header="time_s,wind_W,joule_W,top_W,storage_rate_W,omit_wind_W,omit_joule_W,omit_top_W,omit_storage_rate_W",
        )
