"""Check the voltage equations with the high-order IGRF wind data.

Use the independent Legendre calculation of the closed currents
and the regional stream of order 20. Restrict the aligned order,
cap degree or belt count at fixed magnetic and surface quadrature.
All upper fields follow from the same closure as in common_pole.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg import block_diag, cho_factor, cho_solve

from experiments.gap_native import common_pole as pole
from experiments.gap_native import common_trace as trace
from experiments.gap_native import graded_currents, lower_igrf, order_study, paired_igrf
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.regional_endpoint import igrf_equations
from experiments.gap_native.regional_response import CASES, states
from experiments.gap_native.separatrix_refinement import ITEMS


def prepare(base, lower, output):
    """Save the reduced wind operators and the voltage observations."""
    nf = len(ITEMS)
    basis = SHBasis(16, 16)
    _, net, K, potentials, flux, load, H, inner, outer, delta = lower_igrf.magnetic_terms(
        base, 16, np.arange(nf), base / "load-12-48.npz"
    )
    del load, inner, delta
    free = order_study.balanced(net)
    pivot = np.argmax(np.count_nonzero(free, axis=1))
    Q = block_diag(free, np.eye(len(basis.n)))
    H = Q.T @ H @ Q
    phi = potentials @ Q[:nf]
    beta = basis.n[:, None] * (outer.T @ Q)
    source = (basis.n[:, None] + 1) * beta / RM
    psi = -cho_solve(cho_factor(K.T, overwrite_a=True), flux @ source) / trace.IMPEDANCE**2
    del source, potentials, K, outer, flux
    field, _ = fields(fixed_igrf=True)
    top, grid = paired_igrf.native_grid(base, ITEMS)
    del top["jr"]
    longitude = grid[-1]
    alpha, _ = graded_currents.limits(ITEMS, longitude, 1)
    geo = pole.rim_coefficients(top, grid, 1)
    direct = geo["br"][..., None] * (alpha @ Q[:nf])
    line = (top["sheet_current"].T @ Q[:nf]).reshape(2, len(longitude), -1)
    del Q
    print("Evaluating rim fields on", len(H), "independent wind circuits.", flush=True)
    equations, boundary = igrf_equations(
        field, top, grid, basis, 12, 48, direct, line, phi, psi, beta
    )
    values = {
        f"{name}_{key}": value
        for name, eq in zip(("ordinary", "through"), equations, strict=True)
        for key, value in zip(("direct", "a", "M", "N"), eq, strict=True)
    }
    with np.load(lower / "reduced.npz") as reduced:
        np.savez(
            output,
            H=H,
            D=reduced["D"],
            f=reduced["f"],
            line=line,
            pivot=pivot,
            boundary=boundary,
            **values,
        )


def check(data, order, cap, closed, *, compare_jumps=False, trace_path=None, items=ITEMS):
    """Keep the magnetic harmonics and both separatrix currents free."""
    keep = [
        m <= order
        and (region != "closed" or k < closed)
        and (region not in ("south", "north") or k <= cap)
        for region, k, m, _ in items
    ]
    pivot = int(data["pivot"])
    if not keep[pivot]:
        raise ValueError("Keep the circuit eliminated by net current balance.")
    columns = np.flatnonzero(
        np.r_[np.delete(keep, pivot), np.ones(len(data["H"]) + 1 - len(items), bool)]
    )
    index = np.ix_(columns, columns)
    H = data["H"][index]
    scale = 1 / np.sqrt(H.diagonal())
    equations = []
    for name in ("ordinary", "through"):
        direct, a, M, N = (data[f"{name}_{key}"] for key in ("direct", "a", "M", "N"))
        equations.append(
            (direct[..., columns] * scale, a, M[..., columns] * scale, N[..., columns] * scale)
        )
    x, dx, results = states(
        H, data["D"][index], data["f"][columns], equations, keep_prediction=trace_path is not None
    )
    line = data["line"][..., columns] @ x
    (F, U), (G, V) = data["boundary"][..., columns]
    upper = F @ x + G @ dx
    along = U @ x + V @ dx

    def rms(q):
        return np.sqrt(np.mean(abs(q) ** 2, axis=0))

    if trace_path is not None:
        # Preserve physical coefficients rather than energy coordinates.
        amplitudes = np.zeros((len(data["H"]), x.shape[1]), complex)
        amplitudes[columns] = x
        np.savez(
            trace_path,
            pivot=pivot,
            free=amplitudes[: len(items) - 1],
            magnetic=amplitudes[len(items) - 1 :],
            line=line,
            direct=data["ordinary_direct"] @ amplitudes,
            voltage=results.pop("voltage_current"),
        )
    if compare_jumps:
        # Compare the full sheet jump and the one obtained when
        # the two limits precede poloidal harmonic refinement.
        field, _ = fields(fixed_igrf=True)
        longitude = np.arange(len(upper)) * (2 * np.pi / len(upper))
        _, L = pole.leg_impedances(field, longitude, 20)
        _, shell = pole.leg_impedances(field, longitude, 20, toroidal_only=True)
        direct, a, M, N = equations[1]
        y, dy = x / scale[:, None], dx / scale[:, None]
        residual = (L[0] + L[1])[:, None] * (
            direct @ dy + a[:, None] * (direct @ y) - M @ y - N @ dy
        )
        change = (shell - L)[..., None] * (data["line"][..., columns] @ dx)
        correction = change[1] - change[0]
        results.update(
            full_voltage_error_V=rms(residual),
            shell_voltage_error_V=rms(residual + correction),
            jump_correction_V=rms(correction),
        )
    results.update(
        sum_A=rms(line[0] + line[1]),
        sum_error_A=rms(line[0] + line[1] - upper),
        along_V=rms(along),
        south_A=rms(line[0]),
        north_A=rms(line[1]),
    )
    return {case: {k: float(v[j]) for k, v in results.items()} for j, case in enumerate(CASES)}


if __name__ == "__main__":
    action, path, *args = sys.argv[1:]
    if action == "prepare":
        prepare(Path(args[0]), Path(args[1]), Path(path))
    elif action == "trace":
        with np.load(path) as data:
            check(data, *map(int, args[1].split(",")), trace_path=Path(args[0]))
    elif action in ("check", "jump"):
        with np.load(path) as data:
            study = {}
            for label in args[1:]:
                results = check(data, *map(int, label.split(",")), compare_jumps=action == "jump")
                study[label] = results
                print(
                    label,
                    "sheet residuals in A/rad",
                    [round(r["through_error_A"], 2) for r in results.values()],
                    flush=True,
                )
        Path(args[0]).write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
    else:
        raise ValueError(action)
