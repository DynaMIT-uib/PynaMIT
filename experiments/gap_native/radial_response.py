"""Separate magnetic quadrature errors at fixed load and forcing."""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M
from scipy.linalg import lu_factor, lu_solve

from experiments.gap_native import common_pole as pole
from experiments.gap_native import order_study as S
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.paired_boundary import paired_grid
from experiments.gap_native.regional_endpoint import leg_equations, limit_fields
from experiments.gap_native.rim_dipole import OMEGA
from experiments.gap_native.rim_identity import current_indices, measure
from experiments.gap_native.separatrix_reference import check
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def archive(base, rim, n):
    """Read the three independently integrated magnetic operators."""
    if n not in (48, 60, 72):
        raise ValueError("Select one of the 48, 60 or 72 shell archives.")
    work = base if n == 48 else rim / f"radial{n}" / "r24"
    record = rim / ("cap" if n == 48 else f"radial{n}")
    return work, record


def equations(base, rim, n):
    """Read the balanced magnetic work and its toroidal part."""
    work, record = archive(base, rim, n)
    with np.load(record / "trace.npz") as data:
        H = data["H"]
    with np.load(base / "load-12-48.npz") as data:
        Q = S.balanced(data["net"])
    T = np.zeros_like(H)
    k = Q.shape[1]
    T[:k, :k] = Q.T @ np.load(work / "toroidal.npy") @ Q
    return H, T


def responses(base, rim, old, new, cap, output):
    """Apply the resolvent identity to two quadratures."""
    H, T = equations(base, rim, new)
    H0, T0 = equations(base, rim, old)
    with np.load(rim / "cap" / "trace.npz") as trace:
        keep = current_indices(trace, 6, 28, cap, 6)
        edge = trace["br"][..., None] * trace["direct"] * 1e9
        maps = {
            "edge": edge[..., keep],
            "line": trace["line"][..., keep],
            "band": trace["bands"][-1][..., keep],
        }
    with np.load(base / "lower" / "reduced.npz") as data:
        D = data["D"][np.ix_(keep, keep)]
        f = data["f"][keep]
    scale = np.sqrt(D.diagonal())
    D /= np.outer(scale, scale)
    f /= scale

    def sub(a):
        return a[np.ix_(keep, keep)] / np.outer(scale, scale)

    H, H0, dT = sub(H), sub(H0), sub(T - T0)
    report = dict(previous=old, next=new, cap=cap, winds=[])
    for w in OMEGA:
        A = D + 1j * w * H
        factor = lu_factor(A)
        x = lu_solve(factor, f)
        y = lu_solve(lu_factor(D + 1j * w * H0), f)
        tor = lu_solve(factor, -1j * w * (dT @ y))
        pol = lu_solve(factor, -1j * w * ((H - H0 - dT) @ y))
        values = {}
        for key, matrix in maps.items():
            v = matrix @ (
                np.column_stack((x, x - y, tor, pol, x - y - tor - pol)) / scale[:, None]
            )
            norms = np.sqrt(np.mean(abs(v) ** 2, axis=(0, 1)))
            values[key] = norms.tolist()
            print(new, cap, np.sign(w), key, norms, flush=True)
        report["winds"].append(values)
    (output / f"response-{new}-{cap}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def add_rows(work, folder, n, repeat):
    """Sum disjoint shell ranges exactly once in radial order."""
    paths = folder.glob(f"change-{n}-*-*-{repeat}.npy")
    spans = sorted((*map(int, p.stem.split("-")[2:4]), p) for p in paths)
    start = 0
    for first, last, path in spans:
        if first != start or last <= first or last > n:
            raise ValueError("Shell ranges must cover the rule once in order.")
        delta = np.load(path)
        if delta.shape != work.shape or not np.isfinite(delta).all():
            raise ValueError(f"Invalid shell work in {path}.")
        work += delta
        start = last
    if start != n:
        raise ValueError(f"Expected {n} shells, found {start}.")


def integrated_shells(output, n):
    """Sum a complete, independently traced toroidal quadrature."""
    folder = output / f"fresh{n}"
    work = np.load(folder / "tor-0.npy")
    for j in range(1, n):
        work += np.load(folder / f"tor-{j}.npy")
    return work


def comparison(output, base, rim, common, n, sampling):
    """Hold the poloidal operator and both surface loads fixed."""
    if sampling == "integrated":
        T = integrated_shells(output, n)
    else:
        work, _ = archive(base, rim, n)
        T = np.load(work / "toroidal.npy")
    if sampling == "fresh":
        add_rows(T, output, n, 2)
        # Independently retrace the same shells and integrate both
        # parts of the Green function with the production row rule.
        fresh = integrated_shells(output, n)
        scale = np.sqrt(fresh.diagonal())
        difference = (fresh - T) / np.outer(scale, scale)
        check = dict(
            relative=np.linalg.norm(fresh - T) / np.linalg.norm(fresh),
            scaled=np.max(abs(difference)),
        )
        print("Full integration", check)
        (output / f"check-{n}.json").write_text(json.dumps(check, allow_nan=False) + "\n")
        T = fresh
    elif sampling != "integrated":
        if int(sampling) > 1:
            add_rows(T, output, n, int(sampling))
        elif int(sampling) != 1:
            raise ValueError("Expected a positive sample count, 'fresh' or 'integrated'.")
    T -= np.load(common / "toroidal.npy")
    with np.load(common / "load-12-48.npz") as load:
        Q = S.balanced(load["net"])
    k = Q.shape[1]
    with np.load(common / "trace.npz") as trace:
        data = dict(trace)
    data["H"][:k, :k] += Q.T @ T @ Q
    return data


def study(output, base, rim, common, n, repeat, degree):
    """Compare unrestricted currents and the voltage constraint."""
    data = comparison(output, base, rim, common, n, repeat)
    result = measure(data, base / "lower", 6, 28, degree, 6)
    print(n, repeat, degree, [c["bands"]["A_rad"][-1] for c in result["cases"]])
    (output / f"wind-{n}-{repeat}-{degree}.json").write_text(
        json.dumps(result, allow_nan=False) + "\n"
    )


def wind_equations(output, base, rim, common, n, sampling, *, magnetic_degree=16):
    """Build the work matrices and both independent leg equations."""
    data = comparison(output, base, rim, common, n, sampling)
    with np.load(common / "signed-64-64.npz") as samples:
        top = {key: samples[key] for key in samples.files if key != "jr"}
    grid = paired_grid(top, 64)
    longitude = grid[-1]
    np.testing.assert_array_equal(longitude, data["longitude"])
    field, _ = fields(fixed_igrf=True)
    geo = pole.rim_coefficients(top, grid, 1)
    np.testing.assert_allclose(geo["br"], data["br"], rtol=2e-10)
    R, L = pole.leg_impedances(field, longitude, 32)
    with np.load(common / "maps.npz") as maps:
        fixed, changing, density = limit_fields(
            field,
            longitude,
            geo,
            SHBasis(magnetic_degree, magnetic_degree),
            12,
            48,
            maps["phi"],
            maps["psi"],
            maps["beta"],
            None,
        )
    radius = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    direct = data["br"][..., None] * data["direct"]
    equations, boundary = leg_equations(radius, R, L, geo, direct, data["line"], fixed, changing)
    for name, eq in zip(("ordinary", "through"), equations, strict=True):
        for key, value in zip(("direct", "a", "M", "N"), eq, strict=True):
            data[f"{name}_{key}"] = value
    data["boundary"] = np.array(boundary)
    with np.load(base / "lower" / "reduced.npz") as load:
        data.update(D=load["D"], f=load["f"])
    return data, density


def wind_cases(output, base, rim, common, n, sampling, cap, *, magnetic_degree=16):
    """Check the two independent voltage laws without imposing them."""
    data, density = wind_equations(
        output, base, rim, common, n, sampling, magnetic_degree=magnetic_degree
    )
    items = gap_current_items(6, 8, 28)
    path = output / f"cases-{n}-{sampling}-{cap}"
    traces = path.with_suffix(".npz")
    report = check(data, 6, cap, 8, items=items, trace_path=traces)
    with np.load(traces) as states:
        x = np.vstack((states["free"], states["magnetic"]))
        surface_error = density @ x - states["direct"]
        voltage = states["voltage"]
    # Compare the analytic voltage derivative with the earlier
    # one-sided extrapolation on both legs of the same solution.
    for j, (case, row) in enumerate(report.items()):
        row["surface_error_nA_m2"] = 1e9 * np.sqrt(np.mean(abs(surface_error[..., j]) ** 2))
        if case in ("east", "west"):
            predict = data["prediction"][0]
            if case == "west":
                predict = predict.conj()
            fitted = data["br"] * (predict @ x[:, j])
            row["voltage_fit_error_nA_m2"] = 1e9 * np.sqrt(
                np.mean(abs(fitted - voltage[..., j]) ** 2)
            )
        print(
            case,
            *[
                round(row[k], 7)
                for k in (
                    "direct_nA_m2",
                    "predicted_nA_m2",
                    "current_error_nA_m2",
                    "surface_error_nA_m2",
                    "through_error_A",
                    "sum_error_A",
                )
            ],
        )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    mode, output, base, rim, *args = sys.argv[1:]
    base, rim, output = map(Path, (base, rim, output))
    if mode == "split":
        responses(base, rim, *map(int, args), output)
    elif mode in ("study", "cases"):
        evaluate = study if mode == "study" else wind_cases
        evaluate(output, base, rim, Path(args[0]), int(args[1]), args[2], int(args[3]))
    else:
        raise ValueError(mode)
