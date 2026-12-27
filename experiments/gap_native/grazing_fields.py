"""Reconstruct both parts of the upper electric field on IGRF caps."""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from experiments.gap_native import apex_shells, sheet_work
from experiments.gap_native.igrf_grazing import wind_radial
from experiments.gap_native.igrf_heating import OMEGA
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles
from pynamit.simulation.electrodynamics.gap_inductance import _label_gradient


def passive_field(top, coefficients, order, degree, *, spline=None):
    """Synthesize Phi then differentiate its interpolant on each cap.

    Use the signed crossing cosine, increasing south to north.
    Interpolate the sampled voltage after removing the polar
    factor. For splines this provides a separate check of the
    analytic derivatives used in the work and at the edge.
    """
    columns = len(top["sheet_longitude"]) // 2
    phi = top["longitude"][:columns]
    tau = top["tau"][::columns]
    branch = top["branch"][::columns]
    values = np.zeros((len(tau), columns), complex)
    offset = 0
    for m in range(order + 1):
        radial, _ = _load_profiles(m, degree, tau, branch, spline=spline)
        radial *= (1 - tau**2) ** (m / 2)
        for trig in (np.cos, np.sin) if m else (np.cos,):
            amplitude = coefficients[offset : offset + len(radial)] @ radial
            values += amplitude[:, None] * trig(m * phi)
            offset += len(radial)
    if offset != len(coefficients):
        raise ValueError("Inconsistent upper potential space.")
    gradient = []
    for v, x in zip(np.split(values, 2), np.split(tau * branch, 2), strict=True):
        rule = dict(x=x, dx=np.ones_like(x), weights=np.array([1.0]))
        latitude, longitude = _label_gradient(np.stack((v.real, v.imag)), rule)
        south = -(latitude[0] + 1j * latitude[1])
        east = (longitude[0] + 1j * longitude[1]) / np.sqrt(1 - x[:, None] ** 2)
        gradient.append(np.stack((south.ravel(), east.ravel())))
    return -np.einsum("abp,bp->ap", top["gradient_map"], np.hstack(gradient)) / RM


def electric_fields(main, study, caps):
    """Inspect the closest pairs of rings and check passive work."""
    with np.load(main / "top-0.npz") as data:
        top = {
            k: data[k]
            for k in (
                "tau",
                "branch",
                "sheet_longitude",
                "longitude",
                "gradient_map",
                "area",
                "field",
            )
        }
    field, _ = fields(fixed_igrf=True)
    count = len(top["sheet_longitude"]) // 2
    rows = len(top["area"]) // (2 * count)
    shells, _ = apex_shells.shell_rows(field, RM, 1.0, rows, count, [RM])
    south, north = next(shells)
    # The stored grid is ordered from the south to the north.
    flip = np.arange(rows * count).reshape(rows, count)[::-1].ravel()
    grid = SphericalGrid(
        theta=np.r_[south.theta[flip], north.theta], phi=np.r_[south.phi[flip], north.phi]
    )
    B = np.array(field.field_components(RM, grid.theta, grid.phi))
    np.testing.assert_allclose(top["field"], B, atol=1e-15)
    b = B / np.linalg.norm(B, axis=0)
    cases = {}
    basis = SHBasis(80, 80)
    n = basis.n
    inner = MU0 * n * (n + 1) * (RI / RM) ** (n + 2) / (2 * n + 1)
    with np.load(main / "poloidal-0.npz") as data:
        outer = data["P_outer"]
    streams = []
    levels = [("degree-24", 24), ("degree-48", 48), ("polar-2", 80), ("upper-2", 80)]
    for name, degree in levels + [(f"main-{i}", 80) for i in range(3)]:
        order, size, path = (10, 32, "upper-10-32") if name == "upper-2" else (8, 24, "upper-8")
        with np.load(study / "upper-2" / f"{path}.npz") as load:
            K, J, D = load["K"], load["J"], load["D"]
        folder, model = study, study / "model-8-2.npz"
        frequencies = [("wind", OMEGA), ("westward", -OMEGA)]
        if name.startswith("main-"):
            folder, model = caps, main / f"model-8-{name[-1]}.npz"
            frequencies = frequencies[:1]
        for direction, omega in frequencies:
            label = f"{name}-{direction}"
            y = np.load(folder / f"{label}.npy")
            radial, fac, _ = wind_radial(model, y, degree, n, outer, inner)
            streams.append(1j * omega * RM * radial / (n * (n + 1)))
            electric = passive_field(top, np.linalg.solve(K, J @ fac), order, size)
            projection = (electric * b[1:]).sum(axis=0)
            work = abs(b[0]) * (abs(electric) ** 2).sum(axis=0) + abs(projection) ** 2 / abs(b[0])
            ratio = (top["area"] @ work) / (MU0 * 1e6 * np.vdot(fac, D @ fac).real)
            if not abs(ratio - 1) < 1e-8:
                raise ArithmeticError(f"Passive work error {ratio - 1}")
            cases[label] = dict(load_error=abs(ratio - 1), gradient=projection)
    stream = np.column_stack(streams)
    h = np.empty((grid.size, len(cases)), complex)
    for indices, projection in sheet_work.sheet_blocks(basis, grid, b[1:], batch=64):
        h[indices] = -(projection @ stream.real + 1j * (projection @ stream.imag))

    # Compare the complex fields before averaging across each
    # paired row. Normalize by the area on that pair only.
    rings = [0, 1, 2, 3, 5, 8, 12]
    points = np.arange(grid.size).reshape(2, rows, count)
    indices = np.hstack((points[0, ::-1], points[1]))[rings]
    area = top["area"][indices]

    def rms(values):
        return (
            1e3 * np.sqrt((abs(values[indices]) ** 2 * area).sum(axis=1) / (2 * area.sum(axis=1)))
        ).tolist()

    reference = {}
    for (label, case), magnetic in zip(cases.items(), h.T, strict=True):
        potential = case.pop("gradient")
        total = magnetic + potential
        direction = "cap" if label.startswith("main-") else label.split("-")[-1]
        if direction in reference:
            case["change"] = rms(total - reference[direction])
        reference[direction] = total
        case.update(
            magnetic=rms(magnetic),
            passive=rms(potential),
            total=rms(total),
            radial=rms(total / b[0]),
        )
    return dict(tau=top["tau"][indices[:, 0]].tolist(), rms_mV_m=cases)


if __name__ == "__main__":
    main, study, caps, output = map(Path, sys.argv[1:])
    result = electric_fields(main, study, caps)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
