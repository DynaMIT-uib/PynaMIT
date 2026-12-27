"""Test each surface independently in the steady IGRF wind.

At equilibrium the magnetic voltage is zero. Eliminate the entire
lower stream directly on its two cap charts and its closed belt,
without a magnetic expansion. Compare to the equilibrium obtained
by eliminating interior slopes at fixed magnetic coordinates.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M
from scipy.linalg import cho_factor, cho_solve, solve

from experiments.gap_native import common_pole as pole
from experiments.gap_native import local_voltage, rim_igrf
from experiments.gap_native import order_study as S
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native.graded_currents import limits
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.paired_boundary import paired_grid
from experiments.gap_native.regional_endpoint import leg_equations, limit_fields
from experiments.gap_native.rim_identity import current_indices
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

ORDER = 20
ITEMS = gap_current_items(6, 8, 28)
DEGREES = (12, 16, 20, 24, 26, 28)


def lower(folder, region, degree, output, order=ORDER, *, items=ITEMS):
    """Eliminate local slopes with zero magnetic voltage."""
    n = len(items) - 1
    with np.load(folder / f"{region}.npz") as data:
        maximum = int(data["degree"])
        if degree > maximum or order > int(data["order"]):
            raise ValueError("Assemble the lower sheet at the requested resolution.")
        width = len(F.profiles(region, maximum))
        edge, local = F.local_columns(width, len(F.profiles(region, degree)), order)
        ids = np.r_[:n, n + edge, n + local]
        D = data["D"][np.ix_(ids, ids)]
        wind = data["wind"][ids]
    work, force, _, _ = F.eliminate(D, wind, n + len(edge))
    np.savez(output / f"{region}-{degree}", D=work, f=force)


def upper(base, order, degree, free):
    """Solve only the prescribed surface potential moments."""
    with np.load(base / "surface.npz") as data:
        ids = S.load_indices(order, degree)
        K = data["K"][np.ix_(ids, ids)]
        J = data["J"][ids] @ free
    voltage = cho_solve(cho_factor(K, overwrite_a=True), J)
    return J.T @ voltage, voltage


def compare(output, base, south, belt, north, order, degree, rows=0):
    """Reconstruct charge, leg voltages and line transfer."""
    with np.load(base / "load-12-48.npz") as load:
        free = S.balanced(load["net"])
    n = free.shape[1]
    with np.load(output / f"belt-{belt}.npz") as sheet:
        total = len(sheet["f"])
    D = np.zeros((total, total))
    f = np.zeros(total, complex)
    for region, count in (("south", south), ("belt", belt), ("north", north)):
        with np.load(output / f"{region}-{count}.npz") as sheet:
            D += sheet["D"]
            f += sheet["f"]
    if rows:
        with np.load(output / f"voltage-{rows}-{order}-{degree}.npz") as data:
            np.testing.assert_allclose(
                data["net"] @ free, 0, atol=1e-9 * np.linalg.norm(data["net"])
            )
            load = free.T @ data["loss"] @ free
            phi = data["phi"] @ free
    else:
        load, phi = upper(base, order, degree, free)
    D[:n, :n] += load
    reduced, force, _, _ = F.eliminate(D, f, n)
    scale = np.sqrt(reduced.diagonal())
    x = np.zeros((n, len(DEGREES)), complex)
    geometry = output / f"signed-{rows}-64.npz" if rows else base / "signed-64-64.npz"
    pivot = np.argmax(np.count_nonzero(free, axis=1))
    for j, p in enumerate(DEGREES):
        keep = current_indices(dict(pivot=pivot), 6, 28, p, 6)
        ids = keep[keep < n]
        s = scale[ids]
        x[ids, j] = solve(reduced[np.ix_(ids, ids)] / np.outer(s, s), force[ids] / s) / s
    report, traces = steady_traces(geometry, ITEMS, order, degree, phi @ x, free @ x)
    report.update(
        slopes=[south, belt, north],
        lower_order=(total - n - 1) // 4,
        order=order,
        degree=degree,
        cap=DEGREES,
    )
    name = f"steady-{south}-{belt}-{north}-{order}-{degree}"
    if rows:
        name += f"-r{rows}"
        report["upper_rows"] = rows
    print(
        name,
        np.round(report["current_error_nA_m2"], 7),
        np.round(report["surface_error_nA_m2"], 7),
    )
    np.savez(
        output / name,
        direct=traces["direct"],
        predicted=traces["predicted"],
        line=traces["line"],
        x=x,
    )
    (output / f"{name}.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def steady_traces(geometry, items, order, degree, voltage, currents, *, spline=None):
    """Compare the ordinary density, line transfer and charge."""
    with np.load(geometry) as samples:
        top = {key: samples[key] for key in samples.files if key != "jr"}
    grid = paired_grid(top, 64)
    longitude = grid[-1]
    field, _ = fields(fixed_igrf=True)
    geo = pole.rim_coefficients(top, grid, 1)
    R, L = pole.leg_impedances(field, longitude, 32)
    direct = geo["br"][..., None] * (limits(items, longitude, 1)[0] @ currents)
    line = (top["sheet_current"].T @ currents).reshape(direct.shape)
    basis = SHBasis(16, 16)
    zeros = np.zeros((len(basis.n), voltage.shape[1]))
    fixed, changing, surface = limit_fields(
        field, longitude, geo, basis, order, degree, voltage, np.zeros_like(voltage), zeros, spline
    )
    radius = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    equations, boundary = leg_equations(radius, R, L, geo, direct, line, fixed, changing)
    (_, a, M, _), (through, b, V, _) = equations
    predicted = M / a[..., None]
    upper_sum = boundary[0][0]

    def rms(values):
        return np.sqrt(np.mean(abs(values) ** 2, axis=tuple(range(values.ndim - 1)))).tolist()

    report = dict(
        direct_nA_m2=rms(1e9 * direct),
        voltage_nA_m2=rms(1e9 * predicted),
        current_error_nA_m2=rms(1e9 * (direct - predicted)),
        surface_error_nA_m2=rms(1e9 * (surface - direct)),
        through_A=rms(through),
        through_error_A=rms(through - V / b[:, None]),
        sum_error_A=rms(line.sum(axis=0) - upper_sum),
    )
    traces = dict(
        direct=direct,
        predicted=predicted,
        surface=surface,
        line=line,
        br=geo["br"],
        longitude=longitude,
        through=through,
        required=V / b[:, None],
        upper_sum=upper_sum,
    )
    return report, traces


if __name__ == "__main__":
    stage, dest, original, *args = sys.argv[1:]
    folder, archive = Path(dest), Path(original)
    if stage == "geometry":
        F.geometry(
            archive, folder / "lower", int(args[0]), 56, items=ITEMS, polar=bool(int(args[1]))
        )
    elif stage == "integrate":
        degree, index, order = map(int, args)
        F.integrate(archive, folder / "lower", degree, index, 0, order)
    elif stage == "upper":
        rows, order, degree = map(int, args)
        if (folder / f"signed-{rows}-64.npz").exists():
            raise FileExistsError("Use a new grid.")
        rim_igrf.upper(folder, 16, 6, 28, 8, rows, 64, order, degree, 1, nested=True)
    elif stage == "voltage":
        rows, order, degree = map(int, args)
        local_voltage.surface(
            folder,
            rows,
            order,
            degree,
            folder / f"voltage-{rows}-{order}-{degree}",
            piece=0,
            items=ITEMS,
        )
    elif stage == "lower":
        order = int(args[2]) if len(args) > 2 else ORDER
        lower(archive / "lower", args[0], int(args[1]), folder, order)
    elif stage == "compare":
        compare(folder, archive, *map(int, args))
    else:
        raise ValueError(stage)
