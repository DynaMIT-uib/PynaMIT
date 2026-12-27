"""Test the fields of the six common-current wind solutions.

Recover E from the sheet laws. Fit the Mie voltage on one rule and
differentiate it on another. Compare physical E on identical points
under independent magnetic and cap refinement. Use only saved wind
states and the field geometry. All internal fields are in SI.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid

from experiments.gap_native import (
    cap_diagnostics,
    changing_report,
    common_trace,
    sheet_work,
    steady_longitude,
)
from experiments.gap_native.cap_extension import ITEMS
from experiments.gap_native.igrf_pairing import RI, RM
from experiments.gap_native.local_voltage import voltage_space
from experiments.gap_native.lower_igrf import perpendicular_resistance_tensor
from experiments.gap_native.lower_reference import EDGE
from experiments.gap_native.regional_response import CASES
from experiments.gap_native.ribbon_flux import poloidal_rates
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import load_functions
from pynamit.simulation.electrodynamics.gap_potential import project_voltage, voltage_on_rows


def vector_rate(grid, degree, rate):
    """Evaluate dA_t/dt from P-dot using -rhat cross grad Y."""
    A = np.empty((2, grid.size, rate.shape[1]), complex)
    for s, J in sheet_work.sheet_blocks(SHBasis(degree, degree), grid, batch=96):
        A[:, s] = J @ rate.real + 1j * (J @ rate.imag)
    return A


def lower(root, folder, n, p, rows=64, columns=96):
    """Recover all three components and check the analytic wind."""
    cap_diagnostics.sample_lower(root, rows, columns, n=n, p=p, destination=folder)
    record = json.loads((root / f"n{n}/laws-{p}.json").read_text())
    with np.load(folder / "sheets.npz") as data:
        grid, area, K, tangent, _, _ = changing_report.lower_fields(
            folder,
            data,
            record["power"],
            regions=(("south", 48), ("belt", 32), ("north", 48)),
            order=28,
        )
    with np.load(root / f"n{n}/sheets-{p}.npz") as data:
        A = vector_rate(grid, n, data["potential_rate"])
    field, latitude, maps = [], [], []
    for i in range(4):
        with np.load(folder / f"lower/sheet-{i}.npz") as d:
            field.append(d["field"].reshape(3, -1))
            latitude.append(d["x"])
            maps.append(d["piola"])
    (a, b), (c, d) = np.concatenate(maps, axis=2)
    gradient_map = np.array([[d, -c], [-b, a]])
    B = np.concatenate(field, axis=1)
    R = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, B / np.linalg.norm(B, axis=0)))[
        :, 1:
    ]
    # Evaluate the complex travelling wind directly, independently
    # of the normalized Legendre functions in the paper calculation.
    x = np.cos(np.deg2rad(grid.theta))
    phase = 100 * np.sqrt(15 / (8 * np.pi)) * np.exp(-1j * np.deg2rad(grid.phi))
    south = phase * (2 * x * x - 1)
    east = -1j * phase * x
    emf = np.stack([east * B[1] - south * B[2], -east * B[0], south * B[0]])
    E = np.einsum("abp,bpt->apt", R, K) + emf[:, :, None]
    np.testing.assert_allclose(E[1:], tangent, atol=1e-16, rtol=0)
    np.savez(
        folder / "fields",
        E=E,
        A=A,
        B=B,
        w=area / RI**2,
        x=np.stack(latitude),
        J=gradient_map,
        theta=grid.theta,
        phi=grid.phi,
        wind_error=np.max(abs(E[1:] - tangent)),
    )


def upper(root, folder, n, rows=128, columns=64):
    """Recover both upper potentials and use the ideal radial lift."""
    folder.mkdir(exist_ok=True)
    if (rows, columns) == (128, 64):
        with np.load(root / "s128-60/signed-128-64.npz") as s:
            top = dict(s)
    else:
        top = steady_longitude.signed_surface(rows, ITEMS[:1], columns)
    ell = SHBasis(n, n).n
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
    with np.load(root / f"ribbons/source-{n}.npz") as src:
        P = poloidal_rates(ell, src["source"], src["lower"], src["upper"], rule, [RM])[0][0].T
    radial = (ell * (ell + 1) / RM)[:, None] * P
    keep = SHBasis(28, 28).n <= n
    with np.load(root / f"n{n}/sheets-40.npz") as data:
        current = data["amplitude"]
    with np.load(root / "surface.npz") as data:
        degree, order, piece = (int(data[k]) for k in ("degree", "order", "piece"))
        spline = voltage_space(degree, piece, "uniform")
        T = data["phi"]
        phi = T @ current.real + 1j * (T @ current.imag)
        del T
        T = data["psi"][:, keep]
        psi = T @ radial.real + 1j * (T @ radial.imag)
        del T
    V = np.column_stack([phi.real, phi.imag, psi.real, psi.imag])
    gradients = np.empty((2, len(top["area"]), V.shape[1]))
    for j in range(0, len(top["area"]), 64):
        s = slice(j, j + 64)
        grad = load_functions(top, s, order, degree, spline=spline)[2]
        gradients[:, s] = -grad[1:] @ V
    a, b, c, d = np.split(gradients, 4, axis=2)
    B = top["field"] / np.linalg.norm(top["field"], axis=0)
    E = np.empty((3, len(top["area"]), len(CASES)), complex)
    for i in range(len(CASES)):
        E[1:, :, i], E[0, :, i], _, _ = common_trace.total_field(
            B, a[:, :, i] + 1j * b[:, :, i], c[:, :, i] + 1j * d[:, :, i]
        )
    grid = SphericalGrid(theta=top["theta"], phi=top["phi"])
    A = vector_rate(grid, n, P)
    x = (top["tau"] * top["branch"])[::columns].reshape(2, rows)
    np.savez(
        folder / "fields",
        E=E,
        A=A,
        B=B,
        w=top["area"] / RM**2,
        x=x,
        J=top["gradient_map"],
        theta=grid.theta,
        phi=grid.phi,
    )


def rms(field, weight):
    """RMS over physical area and both real spatial phases."""
    return np.sqrt(np.einsum("ipt,p->t", abs(field) ** 2, weight) / (2 * weight.sum()))


def limits(data, width):
    """Take radial, transverse and along-curve limits of E."""
    E, x = data["E"], data["x"]
    # The first column of J^(-T) is normal to a label parallel.
    u, v = data["J"][:, 0]
    normal = (E[1] * u[:, None] + E[2] * v[:, None]) / np.hypot(u, v)[:, None]
    along = (E[2] * u[:, None] - E[1] * v[:, None]) / np.hypot(u, v)[:, None]
    field = np.stack([E[0], normal, along]).reshape(3, *x.shape, -1, len(CASES))
    result = []
    for i, row in enumerate(x):
        # Use distance in upper crossing cosine on a cap and
        # distance in sin(latitude) in the closed belt.
        q = abs(row)
        if len(x) == 4:
            if i in (0, 3):
                q = np.sqrt((q**2 - EDGE**2) / (1 - EDGE**2))
            else:
                q = EDGE - q
        near = np.argsort(q)[:width]
        t = 2 * q[near] / q[near[-1]] - 1
        modes = np.polynomial.legendre.legvander(t, 4)
        weights = np.linalg.lstsq(modes.T, (-1.0) ** np.arange(5), rcond=None)[0]
        result.append(np.einsum("i,aijt->ajt", weights, field[:, i, near]))
    return np.array(result)


def trace_stats(faces):
    """Keep the two footprints distinct and both upper limits."""
    jumps = faces[::2] - faces[1::2]
    return dict(
        jump_uV_m=(1e6 * np.sqrt(0.5 * np.mean(abs(jumps) ** 2, axis=2))).tolist(),
        max_absolute_uV_m=(1e6 * abs(faces).max(axis=(0, 2))).tolist(),
    )


def voltage_check(data, test, side):
    """Fit and differentiate on different grids at fixed currents."""
    x, A, w = data["x"].ravel(), data["J"], data["w"]
    if side == "lower":
        radius, edge, degrees = RI, EDGE, (8, 16, 24, 32, 40, 48)
    else:
        radius, edge, degrees = RM, 0.0, (16, 32, 48, 64)
    W = -radius * (data["E"][1:] + data["A"])
    results = {}
    for degree in degrees:
        c, _, _ = project_voltage(x, edge, A, w, np.dstack([W.real, W.imag]), degree)
        _, gradient = voltage_on_rows(test["x"].ravel(), edge, test["J"], degree, c)
        real, imag = np.split(gradient, 2, axis=2)
        residual = test["E"][1:] + test["A"] + (real + 1j * imag) / radius
        results[degree] = dict(
            order=len(c) - 1,
            relative=(rms(residual, test["w"]) / rms(test["E"][1:], test["w"])).tolist(),
            peak_uV_m=(abs(residual).max(axis=(0, 1)) * 1e6).tolist(),
        )
    return results


def harmonic_check(data, test):
    """Resolve gradient and circulation on a single smooth sphere."""
    basis = SHBasis(32, 32)
    n = basis.n
    weight = 4 * np.pi * n * (n + 1) / (2 * n + 1)
    grid = SphericalGrid(theta=data["theta"], phi=data["phi"])
    W = data["E"][1:] + data["A"]
    moments = np.zeros((2, len(n), len(CASES)), complex)
    for rows, K in sheet_work.sheet_blocks(basis, grid, batch=96):
        # K = -rhat cross grad Y. Project both orthogonal parts.
        p, q = W[:, rows] * data["w"][rows, None]
        moments[0] += K[0].T @ q - K[1].T @ p
        moments[1] += K[0].T @ p + K[1].T @ q
    grid = SphericalGrid(theta=test["theta"], phi=test["phi"])
    south, east = vector_rate(grid, 32, moments[0] / weight[:, None])
    residual = test["E"][1:] + test["A"] - np.stack([-east, south])
    circulation = np.sqrt((abs(moments[1]) ** 2 / weight[:, None]).sum(axis=0) / (8 * np.pi))
    scale = rms(test["E"][1:], test["w"])
    return dict(
        relative=(rms(residual, test["w"]) / scale).tolist(),
        rotational_relative=(circulation / scale).tolist(),
    )


def report(out, side):
    """Separate re-evaluation error, truncation and local limits."""
    with np.load(out / f"{side}-28-40/fields.npz") as f:
        data = dict(f)
    with np.load(out / f"{side}-check/fields.npz") as f:
        test = dict(f)
    E = data["E"]
    w = data["w"]
    B = data["B"] / np.linalg.norm(data["B"], axis=0)
    faces = limits(data, 8)
    checks = limits(test, 8)
    record = dict(
        field_uV_m=(1e6 * rms(E, w)).tolist(),
        ideal_error_V_m=abs(np.einsum("ip,ipt->pt", B, E)).max(),
        voltage=voltage_check(data, test, side),
        traces=trace_stats(faces),
        width_change_uV_m=(1e6 * abs(faces - limits(data, 12)).max(axis=(0, 1, 2))).tolist(),
        independent_grid=trace_stats(checks),
        refinement={},
    )
    variations = [(20, 40), (24, 40)]
    if side == "lower":
        variations.extend([(28, 28), (28, 34)])
        record["analytic_check_V_m"] = data["wind_error"].item()
        record["harmonic_32"] = harmonic_check(data, test)
    for n, p in variations:
        with np.load(out / f"{side}-{n}-{p}/fields.npz") as f:
            for key in ("theta", "phi", "x", "w"):
                np.testing.assert_array_equal(data[key], f[key])
            delta = f["E"] - E
            df = limits(f, 8) - faces
        record["refinement"][f"{n}-{p}"] = dict(
            field_uV_m=(1e6 * rms(delta, w)).tolist(),
            radial_uV_m=(1e6 * rms(delta[:1], w)).tolist(),
            max_uV_m=(1e6 * abs(delta).max(axis=(0, 1))).tolist(),
            trace_uV_m=(
                1e6 * np.sqrt(0.5 * np.mean(abs(df) ** 2, axis=2)).max(axis=(0, 1))
            ).tolist(),
        )
    return record


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    action = sys.argv[3]
    if action == "report":
        record = {side: report(out, side) for side in ("upper", "lower")}
        for name in ("regional_igrf", "regional_dipole"):
            record[name] = json.loads((out / f"{name}.json").read_text())
        record["stability"] = [
            json.loads((out / f"stability-{p}.json").read_text())
            for p in (4, 8, 12, 20, 28, 34, 40)
        ]
        (out / "local_fields.json").write_text(
            json.dumps(dict(cases=CASES, **record), indent=2, allow_nan=False) + "\n"
        )
    elif action == "lower":
        n, p = map(int, sys.argv[4:6])
        lower(root, out / f"lower-{n}-{p}", n, p)
    elif action == "upper":
        n = int(sys.argv[4])
        upper(root, out / f"upper-{n}-40", n)
    elif action == "upper-check":
        upper(root, out / action, 28, 144, 80)
    elif action == "lower-check":
        lower(root, out / action, 28, 40, 80, 112)
    else:
        raise SystemExit(action)
