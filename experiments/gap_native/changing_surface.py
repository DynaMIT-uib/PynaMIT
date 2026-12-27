"""Check the upper geometry again with the evolved wind currents.

The circuit solve uses charge and magnetic linkage. Reconstruct
the local electric field separately and test both surface equations
in geographic harmonics. The test functions may have a nonzero
slope at grazing. The two line currents enter the charge equation
and the field from the closing sheet enters Faraday's law.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_trace as T
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.lower_igrf import magnetic_basis
from experiments.gap_native.regional_response import CASES
from experiments.gap_native.rim_igrf import sheet_factor
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import gap_grazing_gradient, load_spline


def harmonic_work(grid, area, basis, K, E):
    """Test div K, curl E and the rotational sheet moments.

    All vector components are south and east, with axes
    (component, position, wind). The normal points outwards.
    Surface integration by parts gives -grad(Y) dot K for
    charge and (-n cross grad Y) dot E for radial curl.
    """
    south, east = [
        basis.scalar_evaluation_array(grid, gradient_component=q, persist=False)
        for q in ("theta", "phi")
    ]
    weights = area[:, None] / RM
    divergence = -(south.T @ (weights * K[0]) + east.T @ (weights * K[1]))
    curl = east.T @ (weights * E[0]) - south.T @ (weights * E[1])
    moment = (east.T @ (weights * K[0]) - south.T @ (weights * K[1])) / RM
    return divergence, curl, moment


def crossing_currents(field, top, columns, amplitude, *, items=S.ITEMS):
    """Evaluate ordinary radial density and both line sources."""
    items = S.profiles(True, items)
    longitude = np.arange(columns) * 360.0 / columns
    jr = np.empty((len(top["area"]), amplitude.shape[1]), complex)
    for first in range(0, len(jr), 8 * columns):
        take = slice(first, first + 8 * columns)
        side = "north" if top["branch"][first] > 0 else "south"
        rule = dict(tau=top["tau"][take][::columns], longitude=longitude)
        alpha = G.fac_rule_matrix(items, rule, side, None)
        jr[take] = top["field"][0, take, None] * (
            alpha @ amplitude.real + 1j * (alpha @ amplitude.imag)
        )
    line = np.vstack(
        [
            G.sheet_current_matrix(items, longitude, "sheet_" + side) @ amplitude
            for side in ("south", "north")
        ]
    )
    return jr, line * np.tile(sheet_factor(field, columns), 2)[:, None]


def ampere_moment(ell, radial):
    """Infer the angular moment of K from its normal field.

    For each Schmidt mode the coefficients of the horizontal
    magnetic field on the two sides multiply grad_Omega Y.
    The tangential jump gives K in A/m. Its moment against
    -n cross grad_Omega Y uses dOmega and also has units A/m.
    """
    norm = 4 * np.pi / (2 * ell + 1)
    jump = -radial * (1 / ell + 1 / (ell + 1))[:, None]
    return -(ell * (ell + 1) * norm / MU0)[:, None] * jump


def upper_fields(base, wind, test):
    """Recover the two potentials, the total normal rate and the jump.

    The upper rotational moment M adds mu0 M/(4 pi) to the
    Schmidt coefficients of the normal magnetic field. The
    potential on the outer face decays with radius.
    """
    basis = magnetic_basis(len(wind["magnetic"]))
    ell = basis.n
    keep = np.flatnonzero(ell <= test.max_degree)
    if not (np.array_equal(ell[keep], test.n) and np.array_equal(basis.m[keep], test.m)):
        raise ArithmeticError("Inconsistent harmonic ordering.")
    n = len(wind["free"]) + 1
    with np.load(base / "interior.npz") as interior:
        free = interior["free"]
        x, dx = wind["free"], wind["rate"]
        aligned = free @ x.real + 1j * (free @ x.imag)
        d = free @ dx[: n - 1].real + 1j * (free @ dx[: n - 1].imag)
        derivative = np.vstack((d, dx[n - 1 :]))
        del free
        normal_rate = (ell * (ell + 1) / RM)[:, None] * (interior["outer"].T @ derivative)
    with np.load(base / "surface.npz") as load:
        moment = load["moment"]
        br = MU0 / (4 * np.pi) * moment.T
        normal_rate += br @ derivative[:n]
        profiles = load["phi"]
        phi = profiles @ aligned.real + 1j * (profiles @ aligned.imag)
        psi = load["psi"] @ normal_rate
    norm = 4 * np.pi / (2 * test.n + 1)
    upper = br[keep] @ aligned
    required = ampere_moment(test.n, upper)
    return aligned, phi, psi, (RM**2 * norm)[:, None] * normal_rate[keep], required


def check(base, wind_path, rows, columns, degree=6, *, items=S.ITEMS):
    """Recompute weak residuals on an independently traced surface."""
    if rows % 8 or columns < 64:
        raise ValueError("Resolve both legs and the voltage longitude modes.")
    field, _ = fields(fixed_igrf=True)
    test = SHBasis(degree, degree)
    with np.load(wind_path) as wind:
        aligned, phi, psi, flux, required = upper_fields(base, wind, test)
    top = A.upper_crossings(field, items[:1], RI, RM, rows, columns)
    top["gradient_map"] = gap_grazing_gradient(top, columns)
    jr, lines = crossing_currents(field, top, columns, aligned, items=items)
    normal = top["field"] / np.linalg.norm(top["field"], axis=0)
    area = top["area"]
    Ys = test.scalar_evaluation_array(top["sheet_grid"], persist=False)
    sheets = Ys.T @ (lines * top["sheet_weight"][:, None])
    with np.load(base / "surface.npz") as voltage:
        order, size = int(voltage["order"]), int(voltage["degree"])
    voltage_space = load_spline(size)
    E = np.empty((2, *jr.shape), complex)
    K = np.empty_like(E)
    diagnostics = {}
    total_line = sum(np.split(lines, 2))
    for i, case in enumerate(CASES):
        grad = T.passive_field(top, phi[:, i], order, size, spline=voltage_space)
        stream = T.passive_field(top, psi[:, i], order, size, spline=voltage_space)
        E[:, :, i], Er, K[:, :, i], loop = T.total_field(normal, grad, stream)
        collar = T.collar(top, Er, K[:, :, i] + loop, total_line[:, i])
        e3 = np.vstack((Er, E[:, :, i]))
        along = (e3 * normal).sum(axis=0)
        diagnostics[case] = dict(
            radial_mV_m=collar["limit_mVm"],
            radial_step_mV_m=collar["difference_mVm"],
            radial_fit_mV_m=collar["fit_change_mVm"],
            sum_error_A=collar["jump_error_A"],
            ideal=float(np.linalg.norm(along) / np.linalg.norm(e3)),
        )
    # Keep the three independent harmonic evaluations bounded
    # even when testing every magnetic mode in the solution.
    grid = top["grid"]
    ordinary = np.zeros_like(sheets)
    divergence, curl, rotational = np.zeros((3, *sheets.shape), complex)
    for start in range(0, len(area), 512):
        take = slice(start, start + 512)
        part = SphericalGrid(theta=grid.theta[take], phi=grid.phi[take])
        Y = test.scalar_evaluation_array(part, persist=False)
        ordinary += Y.T @ (jr[take] * area[take, None])
        div, rot, moment = harmonic_work(part, area[take], test, K[:, take], E[:, take])
        divergence += div
        curl += rot
        rotational += moment
    for i, case in enumerate(CASES):
        source = ordinary[:, i] + sheets[:, i]
        residual = curl[:, i] + flux[:, i]
        diagnostics[case].update(
            charge=float(np.linalg.norm(divergence[:, i] - source) / np.linalg.norm(source)),
            without_lines=float(
                np.linalg.norm(divergence[:, i] - ordinary[:, i]) / np.linalg.norm(source)
            ),
            faraday_V=float(np.linalg.norm(residual)),
            flux_rate_V=float(np.linalg.norm(flux[:, i])),
            ampere=float(
                np.linalg.norm(rotational[:, i] - required[:, i]) / np.linalg.norm(required[:, i])
            ),
        )
    return diagnostics


if __name__ == "__main__":
    base, path, output = map(Path, sys.argv[1:4])
    degrees = [int(argument) for argument in sys.argv[4:]]
    report = {}
    for rows, columns in ((128, 64), (160, 80)):
        result = check(base, path, rows, columns, *degrees)
        report[f"{rows}-{columns}"] = result
        print(rows, result["west"])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
