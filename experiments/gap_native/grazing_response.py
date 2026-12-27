"""Couple narrow grazing currents to the resolved IGRF wind.

Compute the ordinary solution's response to the magnetic moment
of the subtracted rotational sheet. These columns are diagnostic
transfer functions. A line by itself is not a finite-energy trial.
Keep the dense factor in its own guarded worker.
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.gap_native import linkage, response_convergence

ORDER = 8
TEST_ORDER = 16
DIRECT_ORDERS = (ORDER, 12, TEST_ORDER)


def profiles(phi, order):
    """Sample real Fourier amplitudes on the curve, in pairs."""
    phase = phi[:, None] * np.arange(1, order + 1)
    pairs = np.stack((np.cos(phase), np.sin(phase)), axis=-1)
    return np.column_stack((np.ones_like(phi), pairs.reshape(len(phi), -1)))


def sheet_moments(basis, grid, direction, weights):
    """Integrate along b against minus the rotated Schmidt gradient."""
    from experiments.gap_native import sheet_work

    moments = np.zeros((weights.shape[1], len(basis.n)))
    for rows, projected in sheet_work.sheet_blocks(basis, grid, direction, batch=16):
        moments += weights[rows].T @ projected
    return moments


def line_coupling(main, model, degree):
    """Pair minus the line sheet with the resolved field in H m².

    The radial response to FAC is n(n+1) P_outer / R_M.
    The work metric cancels that factor. Retain only the same
    degrees as in the ordinary magnetic operator.
    """
    from kompe import SHBasis
    from kompe.constants import MU0

    from experiments.gap_native.igrf_grazing import sampled_curve
    from experiments.gap_native.igrf_pairing import RI, RM

    basis = SHBasis(80, 80)
    grid, phi, ds, direction, _, _ = sampled_curve(1, 256)
    weights = ds[:, None] * profiles(phi, TEST_ORDER)
    keep = basis.n <= degree
    n = basis.n[keep]
    moments = sheet_moments(basis, grid, direction, weights)[:, keep].T
    with np.load(main / "poloidal-0.npz") as sources:
        fac = model["Q"].T @ (sources["P_outer"][:, keep] @ moments)
    sheet = MU0 * RM * (RI / RM) ** (n + 2) / (2 * n + 1)
    coupling = -(RM**2) * np.vstack((fac, sheet[:, None] * moments))
    self_work = MU0 * RM**3 * (moments.T / (4 * np.pi * n * (n + 1))) @ moments
    H = {key: model[key] for key in ("fac", "mutual", "sheet")}
    remaining = self_work - coupling.T @ linkage.magnetic_solve(H, coupling)
    np.linalg.cholesky(remaining)
    return coupling, self_work


def solve_winds(folder, lower, out, index, degree):
    """Reuse one real factor for two orders of elimination.

    First solve the response to each of the low angular moments.
    Then eliminate the layer and solve for the two actual winds.
    The second route also admits weak high angular moments that
    are hard to solve individually to relative accuracy. Check
    both in the original equations after releasing the factor.
    """
    with np.load(out / "layer.npz") as data:
        impedance = data["impedance"]
        omega = float(data["omega"])
        radius = float(data["radius"])
    with np.load(out / f"moments-{degree}.npz") as data:
        G = data["coupling"]
    with np.load(folder / f"model-8-{index}.npz") as model:
        wind = model["wind"]
    with np.load(folder / f"scaled-8-{index}.npz") as scaled:
        transform = scaled["transform"]
        n = len(transform)
        wind[:n] = transform.T @ wind[:n]
        G[:n] = transform.T @ G[:n]
        del transform
        D = response_convergence.matrix(lower, scaled, len(wind) - n)
        H = {key: scaled[key] for key in ("fac", "mutual", "sheet")}
        weight = 20.0
        stage = linkage.stage_factor(H, D, weight)
        currents = []
        for column in G[:, : 2 * ORDER + 1].T:
            currents.append(
                linkage.harmonic_response(H, stage, weight, omega, -1j * omega * column)
            )
        for order in DIRECT_ORDERS:
            m = 2 * order + 1
            # a = -i omega Z_s^-1 G.T y / R_M² in the ordinary
            # equation. The two signed impedances are conjugate.
            left = G[:, :m]
            right = (omega / radius) ** 2 * np.linalg.solve(impedance[:m, :m], left.T)
            for frequency, voltage in ((omega, right), (-omega, right.conj())):
                y = linkage.harmonic_response(
                    H, stage, weight, frequency, wind, extra_voltage=(left, voltage)
                )
                currents.append(y)
        del stage, D, H
        states = np.column_stack(currents)
        states[:n] = scaled["transform"] @ states[:n]
    np.save(out / f"response-{degree}.npy", states[:, : 2 * ORDER + 1])
    np.save(out / f"direct-{degree}.npy", states[:, 2 * ORDER + 1 :])


if __name__ == "__main__":
    main, lower, study, out = map(Path, sys.argv[1:5])
    stage, degree = sys.argv[5], int(sys.argv[6])
    name = f"degree-{degree}" if degree != 80 else "upper-2"
    folder = study / name
    index = degree if degree != 80 else 2
    if degree != 80:
        lower = folder
    path = out / f"moments-{degree}.npz"
    if stage == "project":
        with np.load(folder / f"model-8-{index}.npz") as model:
            coupling, work = line_coupling(main, model, degree)
        np.savez(path, coupling=coupling, work=work)
    elif stage == "solve":
        solve_winds(folder, lower, out, index, degree)
    elif stage == "check":
        from kompe import SHBasis
        from kompe.constants import MU0

        from experiments.gap_native.igrf_grazing import (
            grazing_electric_integral,
            sampled_curve,
            wind_radial,
        )
        from experiments.gap_native.igrf_heating import OMEGA, residuals
        from experiments.gap_native.igrf_pairing import RI, RM

        y = np.load(out / f"response-{degree}.npy")
        with np.load(path) as projected, np.load(out / "layer.npz") as layer:
            coupling = projected["coupling"]
            np.testing.assert_allclose(
                layer[f"work_{degree}"], projected["work"] / RM**2, atol=1e-10
            )
        model_path = folder / f"model-8-{index}.npz"
        with np.load(model_path) as model:
            rhs = -1j * OMEGA * coupling
            error, _ = residuals(model, lower, y, OMEGA, drive=rhs[:, : y.shape[1]])
        # Compare the sign and normalization with Faraday's law
        # using the public diagnostic and a different quadrature.
        wind = np.load(study / f"{name}-wind.npy")
        basis = SHBasis(80, 80)
        n = basis.n
        inner = MU0 * n * (n + 1) * (RI / RM) ** (n + 2) / (2 * n + 1)
        with np.load(main / "poloidal-0.npz") as sources:
            radial = wind_radial(model_path, wind, degree, n, sources["P_outer"], inner)[0]
        grid, phi, ds, direction, _, _ = sampled_curve(1, 192)
        h = grazing_electric_integral(
            dict(grid=grid, direction=direction),
            basis,
            RM,
            (1j * OMEGA * radial)[:, None],
            np.zeros((len(n), 1)),
        )[:, 0]
        electric = profiles(phi, TEST_ORDER).T @ (ds * h)
        mismatch = np.linalg.norm(electric + rhs.T @ wind / RM**2) / np.linalg.norm(electric)
        if not mismatch < 1e-9:
            raise ArithmeticError(mismatch)
        # Narrow one-sided voltage tests in the smooth reconstructed
        # magnetic field. Limiting transverse profile of unit norm
        # sqrt(8/3) sin²(pi x) has integral sqrt(2/3) on [0,1].
        from scipy.signal import resample

        with np.load(out / "layer.npz") as layer:
            kappa = resample(layer["kappa"], len(phi))
        limit = np.sqrt((ds @ (abs(h) ** 2 / kappa)) / (3 * ds.sum()))
        result = dict(
            dual_residual_max=max(error),
            relative_trace_error=mismatch,
            limiting_test_mV_m=1e3 * limit,
        )
        print(result)
        (out / f"check-{degree}.json").write_text(json.dumps(result, allow_nan=False))
    else:
        raise ValueError(stage)
