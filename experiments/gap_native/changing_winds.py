"""Test longitude convergence under both travelling winds and a step.

Scale magnetic coordinates only after restricting the current
space. The two independent predictions are passive diagnostics.
Append their differential equations without feeding either one
back into the evolution.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm, solve

from experiments.gap_native import steady_longitude as S
from experiments.gap_native.regional_response import FREQUENCIES, TIMES, phasor
from experiments.gap_native.rim_identity import current_indices


def augmented(decay, steady, periodic, equations):
    """Use one matrix exponential for both voltage comparisons.

    For each trace q, q' + a q = M x + N x'. Change variables
    to h = (q - N x)/s and scale the two diagnostics separately.
    Then h' = (M - a N)x/s - a h. All variables start at zero.
    """
    size = len(steady) + sum(a.size for a, _, _ in equations)
    A = np.zeros((size, size))
    A[: len(steady), : len(steady)] = -decay
    equilibrium = [steady]
    traces = []
    harmonic = []
    factors = []
    first = len(steady)
    for a, M, N in equations:
        a = a.reshape(-1, 1)
        M = M.reshape(len(a), len(steady))
        N = N.reshape(len(a), len(steady))
        s = max(np.max(abs(N)) + np.max(abs(M) / a), np.finfo(float).tiny)
        start = slice(first, first + len(a))
        A[start, : len(steady)] = (M - a * N) / s
        np.fill_diagonal(A[start, start], -a.ravel())
        static = (M @ steady) / a.ravel()
        equilibrium.append((static - N @ steady) / s)
        harmonic.append(
            (M @ periodic + 1j * FREQUENCIES * (N @ periodic)) / (a + 1j * FREQUENCIES)
        )
        traces.append(static)
        factors.append(np.full(len(a), s))
        first = start.stop
    return dict(
        A=A,
        equilibrium=np.concatenate(equilibrium),
        factors=np.concatenate(factors),
        N=np.vstack([N.reshape(-1, len(steady)) for _, _, N in equations]),
        y=np.column_stack((steady, periodic)),
        voltage=np.column_stack((np.concatenate(traces), np.vstack(harmonic))),
    )


def restrict(system, order, cap, *, maximum=S.CAP, closed_count=8):
    """Keep all lower magnetic coefficients and both line currents."""
    count = len(S.gap_current_items(S.ALIGNED, 8, maximum)) - 1
    magnetic_count = len(system["f"]) - count
    if magnetic_count <= 0:
        raise ValueError("Check the cap and magnetic spaces in this archive.")
    ids = current_indices(
        system,
        S.ALIGNED,
        maximum,
        cap,
        order,
        magnetic_count=magnetic_count,
        closed_count=closed_count,
    )
    select = np.ix_(ids, ids)
    H = system["H"][select]
    scale = 1 / np.sqrt(H.diagonal())
    D = system["D"][select]
    for matrix in (H, D):
        matrix *= scale
        matrix *= scale[:, None]
    return ids, scale, H, D, scale * system["f"][ids]


def prepare(root, order, cap):
    """Solve the three wind phasors and form the real step generator."""
    with np.load(root / "system.npz") as system:
        ids, scale, H, D, f = restrict(system, order, cap)
        steady = solve(D, f)
        periodic = np.column_stack([phasor(H, D, f, w) for w in FREQUENCIES])
        # Positive magnetic energy is required in every retained mode.
        decay = cho_solve(cho_factor(H), D)
        del H, D
        equations = [
            (
                system[name + "_a"],
                system[name + "_M"][..., ids] * scale,
                system[name + "_N"][..., ids] * scale,
            )
            for name in ("ordinary", "through")
        ]
    data = augmented(decay, steady, periodic, equations)
    np.savez(root / "evolution", order=order, cap=cap, **data)
    print("Wind space", order, cap, len(ids))


def advance(A, equilibrium, N, factors, time):
    """Switch on a fixed wind from rest and evolve for time seconds."""
    response = equilibrium - expm(time * A) @ equilibrium
    x = response[: N.shape[1]]
    q = factors * response[len(x) :] + N @ x
    return x, q


def step(root, time):
    """Evaluate a single step without retaining any factorizations."""
    with np.load(root / "evolution.npz") as data:
        y, q = advance(data["A"], data["equilibrium"], data["N"], data["factors"], time)
        np.savez(root / f"step-{time:g}", order=data["order"], cap=data["cap"], y=y, q=q)


def collect(root, order, cap):
    """Undo scaling and check both phasors by their rates."""
    with np.load(root / "evolution.npz") as data:
        states = [data["y"]]
        traces = [data["voltage"]]
        if (data["order"], data["cap"]) != (order, cap):
            raise ValueError("The equilibrium and requested orders differ.")
    for time in TIMES:
        with np.load(root / f"step-{time}.npz") as state:
            if (state["order"], state["cap"]) != (order, cap):
                raise ValueError("The step and requested orders differ.")
            states.append(state["y"])
            traces.append(state["q"])
    y, q = np.column_stack(states), np.column_stack(traces)
    with np.load(root / "system.npz") as system:
        ids, scale, H, D, f = restrict(system, order, cap)
        rate = cho_solve(cho_factor(H), f[:, None] - D @ y)
        expected = y[:, 1:3] * (1j * FREQUENCIES)
        tolerance = 1e-7 * np.max(abs(y))
        np.testing.assert_allclose(rate[:, 1:3], expected, atol=tolerance, rtol=1e-6)
        rate_error = np.max(abs(rate[:, 1:3] - expected) / (tolerance + 1e-6 * abs(expected)))
        del H, D
        save_response(root / f"wind-{order}-{cap}", system, ids, scale, y, rate, q, rate_error)


def save_response(path, system, ids, scale, y, rate, q, rate_error):
    """Recover physical units and test the two sheet currents."""
    count = len(system["f"]) - system["inner"].shape[1]
    x = np.zeros((len(system["f"]), y.shape[1]), complex)
    dx = np.zeros_like(x)
    x[ids] = scale[:, None] * y
    dx[ids] = scale[:, None] * rate
    line = system["line"] @ x
    (F, U), (G, V) = system["boundary"]
    direct = system["ordinary_direct"] @ x
    voltage = q[: 2 * line.shape[1]].reshape(direct.shape)
    through = q[2 * line.shape[1] :]
    np.savez(
        path,
        free=x[:count],
        magnetic=x[count:],
        rate=dx,
        direct=direct,
        voltage=voltage,
        line=line,
        through_voltage=through,
        surface=system["density"] @ x,
        boundary_sum=F @ x + G @ dx,
        along=U @ x + V @ dx,
        rate_error=rate_error,
    )
    print(
        "Direct versus voltage, nA/m²",
        1e9 * np.sqrt(np.mean(abs(direct - voltage) ** 2, axis=(0, 1))),
    )
    print("Rate error relative to tolerance", rate_error)


if __name__ == "__main__":
    stage, folder, *args = sys.argv[1:]
    dest = Path(folder)
    if stage == "prepare":
        prepare(dest, *map(int, args))
    elif stage == "step":
        step(dest, float(args[0]))
    elif stage == "collect":
        collect(dest, *map(int, args))
    else:
        raise ValueError(stage)
