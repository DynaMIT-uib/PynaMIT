"""Audit upper geometry by flux, Cartesian wave stress and Biot–Savart.

Check the potential return of the common-current sheet. Its radial
magnetic field is independent of the curl-free part of that sheet.
Use two test spheres away from the current, so direct integration
does not require a singular quadrature.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from experiments.gap_native.grazing_fields import passive_field
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_alfven_load,
    gap_grazing_gradient,
    load_spline,
    upper_boundary_from_shell,
)
from pynamit.simulation.electrodynamics.gap_evolution import gap_circuit_basis
from pynamit.simulation.electrodynamics.gap_inductance import (
    gap_cap_footprints,
    gap_shell_quadrature,
    gap_upper_sheet_work,
)


def axes(grid):
    """Return unit radial, south and east vectors in model axes."""
    t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    normal = np.column_stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
    east = np.column_stack([-np.sin(p), np.cos(p), np.zeros_like(p)])
    return normal, np.cross(east, normal), east


def radial_field(top, sheet, degree, moments):
    """Compare radial magnetic fields from the same upper current."""
    n, _, _ = axes(top["grid"])
    targets = SphericalGrid(
        theta=np.array([21.0, 64.0, 89.0, 113.0, 163.0]),
        phi=np.array([12.0, 117.0, 217.0, 177.0, 293.0]),
    )
    directions = axes(targets)[0]
    basis = SHBasis(degree, degree)
    ell = basis.n
    norms = 4 * np.pi / (2 * ell + 1)
    Y = basis.scalar_evaluation_array(targets, persist=False)
    _, P = gap_upper_sheet_work(ell, norms, np.zeros_like(moments), moments, RM)
    radial = ell * (ell + 1) * P[0] / RM
    stats = {}
    for tag, r in (("inside", 0.45), ("outside", 2.2)):
        reference = []
        for unit in directions:
            separation = r * unit - n
            kernel = (np.cross(sheet, separation) @ unit) / np.linalg.norm(separation, axis=1) ** 3
            reference.append(MU0 / (4 * np.pi * RM**2) * (kernel @ top["area"]))
        power = ell - 1 if r < 1 else -ell - 2
        for order in (6, 12, degree):
            value = Y @ (r**power * radial * (ell <= order))
            stats[f"{tag}_{order}"] = np.linalg.norm(value - reference) / np.linalg.norm(reference)
    return stats


def ampere(top, y, sheet, radial, moments, basis):
    """Compare the harmonic Ampère jump and both rim fluxes."""
    from experiments.gap_native.common_trace import collar

    _, south, east = axes(top["grid"])
    K = np.stack([np.sum(sheet * axis, axis=1) for axis in (south, east)])
    lines = y @ top["sheet_current"]
    line = sum(np.split(lines, 2))
    limit = collar(top, radial, K, line)
    # Independent smooth test functions need not have zero slope.
    Y = basis.scalar_evaluation_array(top["grid"], persist=False)
    boundary = basis.scalar_evaluation_array(top["sheet_grid"], persist=False)
    current = (y @ top["jr"] * top["area"]) @ Y
    rim = (lines * top["sheet_weight"]) @ boundary
    theta, phi = [
        basis.scalar_evaluation_array(top["grid"], gradient_component=q, persist=False)
        for q in ("theta", "phi")
    ]
    a, b = K * (top["area"] / RM)
    div = -(a @ theta + b @ phi)
    curl = a @ phi - b @ theta

    # On each harmonic, the sheet adds the same b_r to both sides.
    # The regular and decaying fields have different gradients.
    ell = basis.n
    norm = 4 * np.pi / (2 * ell + 1)
    _, P = gap_upper_sheet_work(ell, norm, np.zeros_like(moments), moments, RM)
    br = P[0] * ell * (ell + 1) / RM
    step = -br / (ell + 1) - br / ell
    circulation = -step * RM * ell * (ell + 1) * norm / MU0
    return dict(
        charge=np.linalg.norm(div - current - rim) / np.linalg.norm(current + rim),
        omit_line=np.linalg.norm(div - current) / np.linalg.norm(current + rim),
        rotational=np.linalg.norm(curl - circulation) / np.linalg.norm(curl),
        rim_error_A_per_rad=limit["jump_error_A"],
        rim_rms_A_per_rad=limit["line_A"],
        radial_step_mV_per_m=limit["difference_mVm"],
    )


def sheet_test(top, y, order, size, basis, *, local=False):
    """Evaluate one upper load against independent surface tests."""
    B = top["field"]
    area = top["area"]
    strength = np.linalg.norm(B, axis=0)
    c = B[0] / strength
    speed = 1e6
    report = dict(order=order, degree=size)
    load = gap_alfven_load(
        top,
        (strength / speed) ** 2 / MU0,
        max_order=order,
        load_degree=size,
        sheet_basis=basis,
        local_profiles=local,
    )
    phi = np.linalg.solve(load["K"], load["J"] @ y)
    spline = load_spline(size) if local else None
    G = passive_field(top, phi, order, size, spline=spline).real
    n, south, east = axes(top["grid"])
    b = n * c[:, None] + south * (B[1] / strength)[:, None] + east * (B[2] / strength)[:, None]
    Et = south * G[0, :, None] + east * G[1, :, None]
    E = Et - n * (np.sum(Et * b, axis=1) / c)[:, None]
    delta = np.sign(c)[:, None] * np.cross(b, E) / speed
    sheet = np.cross(delta, n) / MU0
    work = area @ np.sum(E * sheet, axis=1)
    report["wave_work_error"] = abs(work / (y @ load["D"] @ y) - 1)
    report["ideal_error"] = np.max(abs(np.sum(b * E, axis=1))) / np.max(np.linalg.norm(E, axis=1))
    moments = y[None, :] @ load["sheet_moments"]
    return report, sheet, np.sum(E * n, axis=1), moments


def audit(kind, rows, columns, *, endpoints=False):
    """Follow two cap currents and a rim current to the upper sphere."""
    from pynamit.geomagnetism import MainField

    if kind == "igrf":
        main = fields(fixed_igrf=True)[0]
    elif kind == "dipole":
        main = MainField(kind="dipole", epoch=2020)
    else:
        raise ValueError("Choose dipole or igrf.")
    items = [
        ("north", 1, 1, "cos"),
        ("south", 2, 2, "sin"),
        ("sheet_south", 0, 1, "sin"),
        ("north", 0, 0, "cos"),
        ("south", 0, 0, "cos"),
    ]
    caps = gap_cap_footprints(main, items, RI, RM, rows, columns, flux_weighted_sheets=True)
    rule = caps["rule"]
    parts, sheets = gap_shell_quadrature(main, items, RI, RM, RM, caps, 2)
    top = upper_boundary_from_shell(main, items, RM, rule, parts, sheets)
    if kind == "igrf":
        top["gradient_map"] = gap_grazing_gradient(top, columns)
    area = top["area"]
    gradient = top["gradient_map"]
    jacobian = 1 / np.linalg.det(np.moveaxis(gradient, 2, 0))
    weight = np.r_[rule["tau_weights"][::-1], rule["tau_weights"]]
    metric = jacobian * np.repeat(weight, columns) * (2 * np.pi * RM**2 / columns)
    report = dict(
        rows=rows,
        columns=columns,
        kind=kind,
        area_error=abs(area.sum() / (4 * np.pi * RM**2) - 1),
        metric_l1=np.sum(abs(metric - area)) / area.sum(),
        metric_max=np.max(abs(metric / area - 1)),
    )
    for side, part in zip(("south", "north"), (parts[0], parts[-1]), strict=True):
        source = main.evaluate(rule[side], RI)[0]
        lower = source * rule[side].area_weights * RI**2
        order = slice(None, None, -1 if side == "south" else 1)
        upper = (part["field"][0] * part["solid_angle"] * RM**2)[order].ravel()
        report[side + "_flux_l1"] = np.sum(abs(upper - lower)) / np.sum(abs(lower))
        expected = caps[side + "_alpha"].T * lower
        actual = (part["jr"] * part["solid_angle"] * RM**2)[:, order].reshape(len(items), -1)
        active = np.sum(abs(expected), axis=1) > 0
        report[side + "_current_l1"] = np.max(
            np.sum(abs(actual - expected), axis=1)[active] / np.sum(abs(expected), axis=1)[active]
        )
    B = top["field"]
    strength = np.linalg.norm(B, axis=0)
    c = B[0] / strength
    report["min_cosine"] = np.min(abs(c))
    Q = gap_circuit_basis(main, items, RI, RM, 0, upper=top)
    y = np.array([1e-4, 0.6e-4, 1e4, 0.0, 0.0])
    # Remove the net radial current on a nonaxisymmetric field.
    net = top["jr"] @ area + top["sheet_current"] @ top["sheet_weight"]
    y[-1] = -net @ y / net[-1]
    np.testing.assert_allclose(Q @ (Q.T @ y), y, atol=1e-9)
    power, sheet, _, moments = sheet_test(top, y, 4, 12, SHBasis(20, 20))
    report.update(power, biot_savart=radial_field(top, sheet, 20, moments))
    basis = SHBasis(6, 6)
    report["ampere"] = []
    cases = ((4, 12), (4, 20), (6, 20), (8, 20), (10, 20), (10, 28))
    for order, size in (cases[0], cases[-1]) if endpoints else cases:
        check, sheet, radial, moments = sheet_test(top, y, order, size, basis)
        check.update(ampere(top, y, sheet, radial, moments, basis))
        report["ampere"].append(check)
        print(order, size, check["charge"], check["rim_error_A_per_rad"], flush=True)
    print(kind, rows, columns, report["biot_savart"], flush=True)
    return report


if __name__ == "__main__":
    if sys.argv[5:] not in ([], ["--endpoints"]):
        raise SystemExit("Use OUTPUT dipole|igrf ROWS COLUMNS [--endpoints].")
    result = audit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), endpoints=bool(sys.argv[5:]))
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
