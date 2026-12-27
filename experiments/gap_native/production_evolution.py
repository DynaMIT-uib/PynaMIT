"""Evolve and verify the full real IGRF linkage in bounded memory.

Run production_evolution DIR STEPS separately for 40, 80 and 160
uniform steps over four seconds. The 0.2 s ramp has both corners
on step boundaries. Invoke production_evolution DIR check after
running all three. Passivity and the jump are checked separately
from temporal refinement.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import linkage as L
from experiments.gap_native import operators as O
from experiments.gap_native.igrf_pairing import RI, RM
from experiments.gap_native.production import DEGREE, _save
from experiments.gap_native.production_magnetic import magnetic_operators

CASES = ("jump", "wind", "switch", "resolved", "averaged", "point")


def model(folder):
    """Keep all orders of the poloidal and equivalent harmonics."""
    basis = SHBasis(DEGREE, DEGREE)
    rule = O.gap_radial_rule(RI, RM, DEGREE)
    raw = magnetic_operators(folder, rule)
    with np.load(folder / "upper-0.npz") as boundary:
        Q = boundary["Q"]
    H = L.magnetic_blocks(raw, Q, basis, RI, RM)
    return H, raw, Q, basis


def inputs(folder, basis, norms, n):
    """Return the unit-normalized 10 nT jump and three work vectors."""
    experiment = dict(norms=norms, order=1, basis=basis)
    de = O.external_field(experiment, 1e-8, travelling=False)
    with np.load(folder / "wind-0.npz") as data:
        wind = data["source"].real
    with np.load(folder / "upper-0.npz") as data:
        switch = np.pad(data["switch"], (0, len(wind) - n))
        ramp = np.pad(data["ramp"], (0, len(wind) - n))
    return de, wind, switch, ramp


def energy(H, y):
    """Compute magnetic energy in joules for each column."""
    return 0.5 * np.sum(y * L.magnetic_flux(H, y), axis=0)


def evolve(folder, steps):
    """Advance six drives using the same real stage factorization."""
    if steps <= 0 or steps % 40:
        raise ValueError("Use a positive multiple of 40 steps for the ramp corners.")
    start = time.perf_counter()
    H, raw, Q, basis = model(folder)
    low, high = L.magnetic_spectrum(H)
    if low <= 0:
        raise ValueError("Inductance is not positive definite.")
    de, wind, switch, ramp = inputs(folder, basis, raw["norms"], Q.shape[1])
    f = L.imposed_flux(H, de[:, None])
    jump = L.magnetic_solve(H, -f)
    residual = L.magnetic_flux(H, jump) + f
    relative = np.sqrt(energy(H, L.magnetic_solve(H, residual)) / energy(H, jump))
    # The total field below R_I is a potential continuation.
    # Test all radial harmonics including the imposed field.
    n = basis.n
    current = Q @ jump[: Q.shape[1], 0]
    inner = raw["P_inner"].T @ current + MU0 * RI * jump[Q.shape[1] :, 0] / (2 * n + 1)
    applied = (RI / RM) ** (n - 1) * de
    frozen = n * (n + 1) * inner / RI + applied
    diagnostics = {
        "scaled H min": low,
        "scaled H max": high,
        "scaled condition": high / low,
        "jump residual": float(relative[0]),
        "jump energy J": float(energy(H, jump)[0]),
        "total radial relative": float(
            np.sqrt((raw["norms"] @ frozen**2) / (raw["norms"] @ applied**2))
        ),
    }
    h = 4.0 / steps
    D = np.load(folder / "load-transpose.npy").T
    stage = L.stage_factor(H, D, L.GAMMA * h)
    factored = time.perf_counter() - start
    print("factored", factored, diagnostics, flush=True)
    p = np.zeros((len(D), len(CASES)))
    y = np.zeros_like(p)
    y[:, 0] = jump[:, 0]
    history = [energy(H, y)]
    for j in range(steps):
        t0, t1 = j / steps, (j + 1) / steps
        z0, z1 = np.clip((np.array([t0, t1]) * 4 - 1.9) / 0.2, 0, 1)
        # Use the one-sided value of the rectangular pulse on
        # each interval, including at its two discontinuities.
        resolved = (z1 - z0) / h * ramp
        imposed = (f * [1, 0, 0, z0, t0, t0], f * [1, 0, 0, z1, t1, t1])
        source = tuple(
            np.column_stack(
                (np.zeros(len(D)), t * wind, switch, resolved, 0.25 * ramp, np.zeros(len(D)))
            )
            for t in (t0, t1)
        )
        p, y = L.advance(H, stage, h, p, imposed, source)
        history.append(energy(H, y))
    history = np.array(history)
    if not np.isfinite(history).all() or np.any(history < 0):
        raise ValueError("Invalid magnetic energy.")
    diagnostics["maximum free energy step over initial"] = float(
        np.max(np.diff(history[:, 0])) / history[0, 0]
    )
    diagnostics["final energy J"] = history[-1].tolist()
    _save(
        folder,
        "evolution",
        steps,
        start,
        factored=factored,
        y=y,
        p=p,
        energy=history,
        checks=json.dumps(diagnostics),
    )


def compare(folder):
    """Check endpoint errors and average versus point sampling."""
    H, _, _, _ = model(folder)
    result = {"drivers": CASES}
    states = []
    for steps in (40, 80, 160):
        with np.load(folder / f"evolution-{steps}.npz") as d:
            states.append(d["y"])
            result[str(steps)] = dict(
                json.loads(str(d["checks"])),
                seconds=float(d["seconds"]),
                peak=float(d["peak"]),
                factor=float(d["factored"]),
            )
    reference = energy(H, states[-1])
    changes = [
        np.sqrt(energy(H, first - last) / reference)
        for first, last in zip(states[:-1], states[1:], strict=True)
    ]
    result["40 to 80"] = changes[0].tolist()
    result["80 to 160"] = changes[1].tolist()
    result["order"] = np.log2(changes[0] / changes[1]).tolist()
    diff = states[-1][:, 4:] - states[-1][:, 3:4]
    result["averaged and point relative to resolved"] = np.sqrt(
        energy(H, diff) / reference[3]
    ).tolist()
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2] == "check":
        print(json.dumps(compare(folder), allow_nan=False))
    else:
        evolve(folder, int(sys.argv[2]))
