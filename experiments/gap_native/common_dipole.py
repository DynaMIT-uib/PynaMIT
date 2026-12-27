"""Test the common upper sheet on the axial reference geometry.

Keep the old reference with both grazing phases and compare the
new current law at fixed radii, wind, lower circuit basis and load.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from experiments.gap_native import common_surface as S
from experiments.gap_native import operators as O
from experiments.gap_native.grazing_linkage import magnetic_blocks
from experiments.gap_native.igrf_heating import OMEGA, RI, RM, hall_contrast


def magnetic(model, load):
    """Use unit upper potential modes and add all magnetic terms."""
    Q, basis = model["Q"], model["basis"]
    n = basis.n
    moments, work = S.surface_moments(model["upper"], basis, 1, model["load_degree"])
    factor = cho_factor(load["K"])
    coeff = cho_solve(factor, load["J"] @ Q)
    scale = np.sqrt(load["K"].diagonal())
    error = np.max(abs(work - load["K"]) / scale[:, None] / scale)
    if error > 1e-10:
        raise ValueError(f"Load work mismatch {error}")
    moment = coeff.T @ moments
    old = Q.T @ model["inductance"]["P_outer"]
    extra, delta = S.sheet_work_change(n, old, moment)
    H = model["H"] + extra
    # External radial harmonics pair with the changed P(R_M).
    F = model["F"] + delta * (model["norms"] * RM**2 * (2 * n + 1) / MU0)
    return H, F, old + delta, coeff, error


def powers(model, ion, load, wind, H):
    """Reintegrate both footprint regions and the Hall identity."""
    D = ion["D"] + load
    currents = model["currents"]
    band = currents["closed"]
    x = np.sin(np.deg2rad(model["latitude"]))
    core = np.maximum(1 - x**2 / (1 - x**2) / (RM / RI - 1), 0.0) ** 3
    scale = np.sqrt(H.diagonal())
    minimum = float(eigvalsh(H / scale[:, None] / scale)[0])
    if minimum <= 0:
        raise ArithmeticError("Nonpositive magnetic work.")
    result = dict(minimum_scaled=minimum)
    states = []
    for name, omega in (("frozen", 0.0), ("east", OMEGA), ("west", -OMEGA)):
        A = D + 1j * omega * H
        y = np.linalg.solve(A, wind)
        states.append(y)
        K = currents["current"].transpose(0, 2, 1) @ (model["Q"] @ y)
        E = np.einsum("akp,k->ap", ion["E"], y)
        heat = 0.5 * np.sum(K.conj() * E, axis=0).real * currents["area"]
        upper = 0.5 * np.vdot(y, load @ y).real
        power = 0.5 * np.vdot(y, wind).real
        if omega > 0:
            east, east_work = K, power
        elif omega < 0:
            contrast = hall_contrast(currents["field"], east, K, currents["area"])
            np.testing.assert_allclose(contrast, east_work - power, rtol=1e-9)
        balance = abs(heat.sum() + upper - power) / power
        if balance > 1e-8:
            raise ArithmeticError("Check ionospheric and upper losses.")
        result[name] = dict(
            global_MW=heat.sum() * 1e-6,
            closed_MW=heat[band].sum() * 1e-6,
            caps_MW=heat[~band].sum() * 1e-6,
            interior_MW=heat @ core * 1e-6,
            load_MW=upper * 1e-6,
            work_error=balance,
            residual=np.linalg.norm((A @ y - wind) / scale) / np.linalg.norm(wind / scale),
        )
    return result, np.column_stack(states)


def compare(out, degree, cap, closed, load_degree, nodes):
    """Compare upper closures at fixed resolution."""
    model = O.build(
        order=1,
        inner_radius=RI,
        outer_radius=RM,
        degree=degree,
        cap_degree=cap,
        closed_count=closed,
        load_degree=load_degree,
        boundary_cap_count=nodes,
    )
    ion = O.ionospheric_load(model, (5, 8), (5, 8))
    upper = O.alfven_load(model, 1e6)
    _, wind = O.neutral_wind(model, 100)
    work = upper["D"]
    ref = magnetic_blocks(model["H"], model["F"], model["basis"], model["norms"], RM)
    initial, y0 = powers(model, ion, work, wind, ref["H"])
    H, F, P, coeff, error = magnetic(model, upper["load"])
    common, y = powers(model, ion, work, wind, H)
    np.testing.assert_array_equal(y[:, 0], y0[:, 0])
    np.savez(out.with_suffix(".npz"), P=y.T @ P, phi=coeff @ y, J=model["Q"] @ y, external=y.T @ F)
    report = dict(
        degree=degree,
        cap=cap,
        closed=closed,
        load_degree=load_degree,
        nodes=nodes,
        work_error=error,
        reference=initial,
        common=common,
    )
    for variant in (initial, common):
        print(
            degree, [(variant[k]["global_MW"], variant[k]["closed_MW"]) for k in ("east", "west")]
        )
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), *map(int, sys.argv[2:]))
