"""Couple the finite cap sheets to both sides of the grazing current.

Use x = log(width/d), with d the first-order normal distance
on the upper sphere, measured in radians. Normalize the upper
test so that its pairing is integrated in ds dx, s in radians
along the curve. Cross terms with smooth fields in the volume
and at the lower edge start at order d. At the top retain the
variation across the first several cap rows.
"""

import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import solve_triangular

from experiments.gap_native import apex_shells as A
from experiments.gap_native.grazing_response import profiles, sheet_moments
from experiments.gap_native.grazing_transition import WIDTH
from experiments.gap_native.igrf_grazing import sampled_curve
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles


def potential_derivative(tau, branch, phi, direction, order, degree, *, spline=None):
    """Project -grad Phi on b_t in the upper load coordinates."""
    s = np.sqrt(1 - tau**2)
    blocks = []
    for m in range(order + 1):
        value, slope = _load_profiles(m, degree, tau, branch, spline=spline)
        polar = s ** max(m - 1, 0) * value
        south = -branch * (s ** (m + 1) * slope - m * tau * polar)
        angle = m * phi
        for phase, derivative in (
            (np.cos(angle), -m * np.sin(angle)),
            (np.sin(angle), m * np.cos(angle)),
        )[: 1 + (m > 0)]:
            blocks.append(south * (phase * direction[0]) + polar * (derivative * direction[1]))
    return -np.vstack(blocks).T / RM


def top_rows(main, layer, study, degree, angular_order, *, unit_load=False):
    """Compute upper magnetic and passive work on cap rows."""
    count = 64
    field, _ = fields(fixed_igrf=True)
    grid, phi, ds, direction, _, sine = sampled_curve(1, count)
    tests = ds[:, None] * profiles(phi, angular_order)
    order, size, file = (10, 32, "upper-10-32") if degree == 80 else (8, 24, "upper-8")
    with np.load(study / "upper-2" / f"{file}.npz") as d:
        K = d["K"]
        coefficients = np.linalg.solve(K, d["J"])
        if unit_load:
            # Include every potential of unit passive work,
            # irrespective of which FAC combinations excite it.
            inverse = solve_triangular(np.linalg.cholesky(K).T, np.eye(len(K)))
            coefficients = np.column_stack((coefficients, inverse))
    with np.load(layer / "layer.npz") as d:
        kappa = d["kappa"][:: len(d["phi"]) // count]
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    scale = np.sqrt(2 * np.sqrt(1 - sine**2) * (1 + offset / RM) / kappa)
    with np.load(main / "top-0.npz") as data:
        B = data["field"]
        unit = B[1:] / np.linalg.norm(B, axis=0)
        proj = np.einsum("ap,abp->bp", unit, data["gradient_map"])
        t = data["tau"].reshape(2, -1, count)
        if t.shape[1] != 64:
            raise ValueError("Expected the saved 64 by 64 cap rule.")
    basis = SHBasis(degree, degree)
    n = basis.n
    with np.load(main / "poloidal-0.npz") as data:
        outer = data["P_outer"][:, SHBasis(80, 80).n <= degree]
    inner = MU0 * RM * (RI / RM) ** (n + 2) / (2 * n + 1)
    base = sheet_moments(basis, grid, direction, tests)
    g = proj.reshape(2, 2, -1, count)
    rows = np.arange(10)
    # At fixed longitude use a one-sided interpolation of the
    # smooth metric only. The potential slopes are analytic.
    metric = []
    for j, idx in enumerate((-1 - rows, rows)):
        lagrange = BarycentricInterpolator(t[j, idx, 0], np.eye(len(rows)), rng=0)
        metric.append((lagrange, g[:, j, idx]))

    def sample(d):
        tau = d / scale
        drop = (RM + offset) * tau**2 / (1 - tau**2)
        apex, _ = A.apex_surface(field, RM + drop, np.rad2deg(phi))
        pair = next(A.descending_crossings(field, apex, [RM], first_drop=drop))
        upper = []
        magnetic = []
        for j, cap in enumerate(pair):
            lagrange, values = metric[j]
            b = np.einsum("pr,arp->ap", lagrange(tau), values)
            derivative = potential_derivative(tau, 2 * j - 1, phi, b, order, size)
            upper.append((tests.T @ derivative) @ coefficients)
            B = np.array(field.field_components(RM, cap.theta, cap.phi))
            delta = sheet_moments(basis, cap, B[1:] / np.linalg.norm(B, axis=0), tests) - base
            magnetic.append(-np.column_stack((delta @ outer.T, delta * inner)))
        return np.array(upper), np.array(magnetic)

    return sample


def top_expansion(sample, order):
    """Interpolate the two voltage rows in d/WIDTH with zero at d=0."""
    x = (1 - np.cos(np.pi * np.arange(1, order + 1) / order)) / 2
    samples = [sample(z * WIDTH) for z in x]
    coefficients = []
    for values in zip(*samples, strict=True):
        shape = np.shape(values)
        rhs = np.reshape(values, (order, -1))
        array = np.linalg.solve(x[:, None] ** np.arange(1, order + 1), rhs)
        coefficients.append(array.reshape(shape))
    return coefficients


if __name__ == "__main__":
    main, layer, study, out = map(Path, sys.argv[1:5])
    degree = int(sys.argv[5])
    evaluate = top_rows(main, layer, study, degree, int(sys.argv[6]), unit_load=True)
    passive, magnetic = top_expansion(evaluate, 6)
    for x in (0.17, 0.63):
        for coeff, expected in zip((passive, magnetic), evaluate(WIDTH * x), strict=True):
            prediction = np.einsum("k,k...->...", x ** np.arange(1, len(coeff) + 1), coeff)
            print(x, np.linalg.norm(expected - prediction) / np.linalg.norm(expected))
    with np.load(main / "poloidal-0.npz") as data:
        nf = len(data["H"])
    np.savez(
        out / f"top-{degree}.npz",
        passive=passive[..., :nf],
        unit=passive[..., nf:] * RM,
        magnetic=magnetic,
    )
