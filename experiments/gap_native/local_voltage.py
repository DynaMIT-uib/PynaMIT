"""Change the upper voltage space in the 1,187-circuit IGRF problem.

Re-use the resolved shell work and lower equations. Recompute the
resistive loss, magnetic moments, both flux maps and all coupled
responses. Tracing, assembly, time evolution and the independent
regional power calculation run in separate bounded workers.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg import solve as linear_solve

from experiments.gap_native import common_pole as pole
from experiments.gap_native import common_trace as trace
from experiments.gap_native import (
    graded_currents,
    lower_igrf,
    order_study,
    paired_igrf,
    sheet_work,
)
from experiments.gap_native.common_checks import norm
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.paired_boundary import paired_grid
from experiments.gap_native.regional_endpoint import leg_equations, limit_fields
from experiments.gap_native.regional_response import CASES, FREQUENCIES
from experiments.gap_native.separatrix_reference import check
from experiments.gap_native.separatrix_refinement import ITEMS, regional_power
from pynamit.simulation.electrodynamics.gap_alfven import _load_integrals, load_spline
from pynamit.simulation.electrodynamics.gap_inductance import gap_upper_sheet_work


def interior(base, lower, output, *, items=ITEMS, toroidal=None):
    """Remove the earlier upper load before reclosing both circuits."""
    nf = len(items)
    _, H, inner, outer = lower_igrf.open_magnetic_terms(base, 16, np.arange(nf))
    if toroidal is not None:
        H[:nf, :nf] += toroidal - np.load(base / "toroidal.npy")
    with np.load(base / "load-12-48.npz") as previous:
        phi = previous["phi"]
        resistance = (previous["K"] @ phi).T @ phi
        net = previous["net"]
    free = order_study.balanced(net)
    with np.load(lower / "reduced.npz") as saved:
        D = saved["D"]
        f = saved["f"]
    D[: nf - 1, : nf - 1] -= free.T @ resistance @ free
    np.savez(output, H=H, inner=inner, outer=outer, D=D, f=f, free=free, net=net)


def voltage_space(degree, piece, spacing):
    """Test the distribution of knots independently of the source."""
    if piece == 0:
        return None
    spline = load_spline(degree) if piece is None else load_spline(degree, piece_degree=piece)
    if spacing == "uniform":
        return spline
    x = spline.t
    if spacing == "lobatto":
        t = (1 - np.cos(np.pi * x)) / 2
    elif spacing == "latitude":
        t = np.sin(np.pi / 2 * x)
    elif spacing == "rim":
        t = 1 - np.cos(np.pi / 2 * x)
    else:
        raise ValueError(spacing)
    t[x == 1] = 1
    return BSpline(t, spline.c, spline.k, extrapolate=False)


def surface(
    folder, rows, order, degree, output, *, piece=None, spacing="uniform", items=ITEMS, strip=None
):
    """Assemble voltage and magnetic work on the same physical sheet."""
    selection = slice(None) if strip is None else strip
    if strip is None:
        top, _ = paired_igrf.native_grid(folder, items, nodes=(rows, 64))
    else:
        with np.load(folder / f"signed-{rows}-64.npz") as raw:
            top = {k: raw[k] for k in raw.files if k != "jr"}
        top["jr"] = np.load(folder / f"radial-{rows}.npy", mmap_mode="r").T
    grid = SphericalGrid(theta=top["theta"][selection], phi=top["phi"][selection])
    basis = SHBasis(16, 16)
    density = (np.linalg.norm(top["field"], axis=0) / 1e6) ** 2 / MU0
    # Stream the same upper work by rows. Avoid holding the trial
    # voltage at all points for all incident currents.
    count = (2 * degree - 1) * (2 * order + 1) - 1
    spline = voltage_space(degree, piece, spacing)
    K = np.zeros((count, count))
    J = np.zeros((count, len(items)))
    flux = np.zeros((count, len(basis.n)))
    moments = np.zeros_like(flux)
    means = np.zeros(count)
    monopole = np.zeros(len(basis.n))
    start = selection.start or 0
    for local, block in sheet_work.sheet_blocks(basis, grid, batch=96, scalar=True):
        take = slice(start + local.start, start + min(local.stop, grid.size))
        # The native harmonic recurrence returns -n cross grad Y.
        values, rim, work, magnetic = _load_integrals(
            top, take, density[take], order, degree, None, -block[:2], spline=spline
        )
        K += work
        del work
        moments += magnetic
        measure = values * top["area"][take]
        means += measure.sum(axis=1)
        monopole += top["area"][take] @ block[2]
        J += measure @ top["jr"][:, take].T
        flux += measure @ block[2]
    net = top["jr"][:, selection] @ top["area"][selection]
    if start == 0:
        J += (rim * top["sheet_weight"]) @ top["sheet_current"].T
        net += top["sheet_current"] @ top["sheet_weight"]
    means /= top["area"].sum()
    if strip is not None:
        np.savez(
            output, K=K, J=J, flux=flux, moments=moments, net=net, monopole=monopole, means=means
        )
        return
    solve_surface(
        output,
        rows,
        order,
        degree,
        0 if spline is None else spline.k,
        K,
        J,
        flux,
        moments,
        net,
        monopole,
        means,
    )


def solve_surface(output, rows, order, degree, piece, K, J, flux, moments, net, monopole, means):
    """Remove monopoles after all rows and solve for both potentials."""
    J -= means[:, None] * net
    flux -= means[:, None] * monopole
    factor = cho_factor((K + K.T) / 2)
    phi = cho_solve(factor, J)
    psi = -cho_solve(factor, flux) / trace.IMPEDANCE**2
    loss = J.T @ phi
    np.savez(
        output,
        net=net,
        rows=rows,
        order=order,
        degree=degree,
        phi=phi,
        psi=psi,
        piece=piece,
        moment=phi.T @ moments,
        loss=(loss + loss.T) / 2,
    )


def rim_voltages(load, keep, spacing):
    """Keep exactly the coefficients used by the two leg equations.

    Only derivatives through order three at tau = 0 enter these
    tests. For a clamped spline only the first four basis functions
    can contribute. Keep the original knots and polynomial order.
    """
    order, degree, piece = (int(load[k]) for k in ("order", "degree", "piece"))
    spline = voltage_space(degree, piece, spacing)
    if spline is None or degree <= 3:
        return load["phi"], load["psi"][:, keep], degree, spline
    # The two first coefficients are one shared value. Each leg
    # contributes the next two coefficients in every Fourier phase.
    ids = np.arange(-1, (2 * order + 1) * (2 * degree - 1) - 1).reshape(2 * order + 1, -1)
    rows = ids[:, [0, 1, 2, degree, degree + 1]].ravel()[1:]
    local = BSpline(spline.t, spline.c[:, :4], spline.k, extrapolate=False)
    return load["phi"][rows], load["psi"][rows][:, keep], 3, local


def couple(
    interior_file,
    folder,
    surface_file,
    output,
    *,
    spacing="uniform",
    items=ITEMS,
    magnetic_degree=16,
    lower_file=None,
    trace_rows=None,
):
    """Reassemble the inductance and resistance, then test both legs."""
    basis = SHBasis(magnetic_degree, magnetic_degree)
    ell = basis.n
    nf = len(items)
    with np.load(interior_file) as old, np.load(surface_file) as load:
        # A balanced current uses at most two basis functions.
        free = sparse.csr_matrix(old["free"])
        Q = sparse.block_diag((free, sparse.eye(len(ell))), format="csr")
        net = old["net"]
        mismatch = np.linalg.norm(load["net"] - net) / np.linalg.norm(net)
        print("Net-current functional change", mismatch)
        if mismatch > 1e-9:
            raise ArithmeticError("Resolve the common flux quadrature first.")
        outer = old["outer"]
        moments = np.zeros_like(outer)
        source = load["moment"]
        full = lower_igrf.magnetic_basis(source.shape[1])
        keep = full.n <= magnetic_degree
        if not (np.array_equal(full.n[keep], ell) and np.array_equal(full.m[keep], basis.m)):
            raise ValueError("Incompatible magnetic harmonics on the two spheres.")
        moments[:nf] = source[:, keep]
        del source
        phi, psi, profiles, spline = rim_voltages(load, keep, spacing)
        added, delta = gap_upper_sheet_work(ell, 4 * np.pi / (2 * ell + 1), outer, moments, RM)
        if "balanced_H" in old:
            # When replacing the upper sheet, the interior work
            # may already be restricted to zero net current.
            H = old["balanced_H"]
            tests = Q.T.tocsr()
            for start in range(0, len(H), 128):
                rows = slice(start, start + 128)
                H[rows] += (tests[rows] @ added) @ Q
        else:
            H = old["H"]
            H += added
            H = (Q.T @ H) @ Q
        del added, moments
        inner = Q.T @ (old["inner"] + delta * (RI / RM) ** ell)
        beta = ell[:, None] * ((outer + delta).T @ Q)
        del outer, delta
        piece = int(load["piece"])
        rows, order, degree = (int(load[k]) for k in ("rows", "order", "degree"))
    # Keep the extrapolation nodes fixed when changing quadrature.
    if trace_rows is None:
        trace_rows = rows
    with np.load(folder / f"signed-{trace_rows}-64.npz") as raw:
        top = {k: raw[k] for k in raw.files if k != "jr"}
    top["sheet_current"] = top["sheet_current"][:nf]
    grid = paired_grid(top, 64)
    longitude = grid[-1]
    field, _ = fields(fixed_igrf=True)
    geo = pole.rim_coefficients(top, grid, 1)
    alpha, _ = graded_currents.limits(items, longitude, 1)
    balanced = alpha.reshape(-1, nf) @ Q[:nf]
    direct = geo["br"][..., None] * balanced.reshape(*alpha.shape[:2], -1)
    del balanced, alpha
    line = (top["sheet_current"].T @ Q[:nf]).reshape(2, len(longitude), -1)
    fixed, changing, density = limit_fields(
        field,
        longitude,
        geo,
        basis,
        order,
        profiles,
        phi,
        psi,
        beta,
        spline,
        currents=Q[:nf],
        flux_rate=(ell[:, None] + 1) * beta / RM,
    )
    R, L = pole.leg_impedances(field, longitude, 20)
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    equations, boundary = leg_equations(scale, R, L, geo, direct, line, fixed, changing)
    values = {
        f"{name}_{key}": value
        for name, eq in zip(("ordinary", "through"), equations, strict=True)
        for key, value in zip(("direct", "a", "M", "N"), eq, strict=True)
    }
    del phi, psi, beta, fixed, changing, top, Q
    pivot = np.argmax(free.getnnz(axis=1))
    with (
        np.load(interior_file if lower_file is None else lower_file) as old,
        np.load(surface_file) as load,
    ):
        loss = (free.T @ load["loss"]) @ free
        D = old["D"]
        D[: nf - 1, : nf - 1] += loss
        f = old["f"]
    np.savez(
        output,
        H=H,
        D=D,
        f=f,
        line=line,
        density=density,
        boundary=boundary,
        inner=inner,
        loss=loss,
        pivot=pivot,
        trace_rows=trace_rows,
        piece=piece,
        rows=rows,
        order=order,
        degree=degree,
        mismatch=mismatch,
        **values,
    )


def solve(path, trace_path, report_path, cap, *, items=ITEMS):
    """Evaluate the coupled currents and magnetic response at ground."""
    with np.load(path) as data:
        results = check(data, items[-1][2], cap, 8, trace_path=trace_path, items=items)
        with np.load(trace_path) as amplitudes:
            x = np.vstack((amplitudes["free"], amplitudes["magnetic"]))
            density = data["density"] @ x
            surface_error = density - amplitudes["direct"]
            voltage_error = density - amplitudes["voltage"]
        ell = SHBasis(16, 16).n
        ground = (ell * (ell + 1) / RI * (EARTH_RADIUS_M / RI) ** (ell - 1))[:, None] * (
            data["inner"].T @ x
        )
        report = dict(
            rows=int(data["rows"]),
            order=int(data["order"]),
            degree=int(data["degree"]),
            cap=cap,
            piece=int(data["piece"]),
            net_change=float(data["mismatch"]),
            cases=results,
        )
    for j, case in enumerate(CASES):
        values = results[case]
        values["surface_error_nA_m2"] = 1e9 * np.mean(abs(surface_error[..., j]) ** 2) ** 0.5
        values["voltage_surface_nA_m2"] = 1e9 * np.mean(abs(voltage_error[..., j]) ** 2) ** 0.5
        values["ground_nT"] = 1e9 * np.sqrt(0.5 * np.sum(abs(ground[:, j]) ** 2 / ell))
        print(
            case,
            *[
                round(values[k], 7)
                for k in (
                    "sum_error_A",
                    "through_error_A",
                    "surface_error_nA_m2",
                    "current_error_nA_m2",
                    "voltage_surface_nA_m2",
                    "ground_nT",
                )
            ],
        )
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def power(path, trace_path, lower, output):
    """Check both travelling winds on the original lower work forms."""
    info = json.loads((lower / "wind.json").read_text())
    order, cap, belt = (info[key] for key in ("lower", "cap_slopes", "belt_slopes"))
    regions = [("south", cap), ("belt", belt), ("north", cap)]
    n = len(ITEMS) - 1
    with np.load(trace_path) as state, np.load(lower / "reduced.npz") as saved:
        x = np.vstack((state["free"], state["magnetic"]))[:, 1:3]
        z = np.vstack((x[:n], saved["X"] @ x + saved["offset"][:, None]))
    with np.load(path) as data:
        upper = data["loss"]
        rate = 1j * FREQUENCIES * (data["H"] @ x)[n:]
        multiplier = z[-len(rate) :]
        error = norm(multiplier - rate) / norm(rate)
    _, heat, load, balance, projection = regional_power(
        lower.parent, lower, x, z, upper, order, regions
    )
    if max(np.max(error), np.max(balance), np.max(projection)) > 1e-8:
        raise ArithmeticError("The reconstructed state violates work or linkage.")
    results = dict(
        winds=list(CASES[1:3]),
        south_MW=heat[0].tolist(),
        belt_MW=heat[1].tolist(),
        north_MW=heat[2].tolist(),
        sheet_MW=sum(heat).tolist(),
        load_MW=load.tolist(),
        balance=balance.tolist(),
        projection=projection.tolist(),
        multiplier=error.tolist(),
    )
    print(results, flush=True)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


def phasors(path, spacing):
    """Separate the harmonic response from the step calculation."""
    with np.load(path) as data:
        H, D, f = data["H"], data["D"], data["f"]
        scale = np.sqrt(D.diagonal())
        omega = 1j * FREQUENCIES
        x = np.column_stack(
            [linear_solve((D + w * H) / scale / scale[:, None], f / scale) / scale for w in omega]
        )

        def error(name):
            direct, a, M, N = (data[name + "_" + key] for key in ("direct", "a", "M", "N"))
            ref = (M @ x + (N @ x) * omega) / (a[..., None] + omega)
            return np.sqrt(np.mean(abs(direct @ x - ref) ** 2, axis=tuple(range(a.ndim))))

        mismatch = np.sqrt(
            np.mean(abs((data["density"] - data["ordinary_direct"]) @ x) ** 2, axis=(0, 1))
        )
        values = dict(
            winds=list(CASES[1:3]),
            spacing=spacing if int(data["piece"]) else None,
            rows=int(data["rows"]),
            order=int(data["order"]),
            degree=int(data["degree"]),
            piece=int(data["piece"]),
            current_error_nA_m2=(1e9 * error("ordinary")).tolist(),
            through_error_A=error("through").tolist(),
            surface_error_nA_m2=(1e9 * mismatch).tolist(),
        )
        print(values, flush=True)
        path.with_suffix(".json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    job, root, *args = sys.argv[1:]
    root = Path(root)
    if job == "interior":
        interior(Path(args[0]), Path(args[1]), root / "interior.npz")
    else:
        rows, order, degree = map(int, args[:3])
        folder = root / f"g{rows}"
        path = folder / f"load-{order}-{degree}.npz"
        joined = folder / f"coupled-{order}-{degree}.npz"
        spacing = args[4] if len(args) > 4 else "uniform"
        if job == "trial" or (job in ("couple", "phasors") and len(args) > 3):
            piece = int(args[3])
            tag = f"{order}-{degree}-{piece}" + (f"-{spacing}" if spacing != "uniform" else "")
            path = folder / f"trial-{tag}.npz"
            joined = folder / f"pair-{tag}.npz"
        if job == "trial":
            surface(folder, rows, order, degree, path, piece=piece, spacing=spacing)
        elif job == "phasors":
            phasors(joined, spacing)
        elif job == "surface":
            surface(folder, rows, order, degree, path)
        elif job == "couple":
            couple(root / "interior.npz", folder, path, joined, spacing=spacing)
        elif job == "power":
            power(
                joined,
                folder / f"wind-{order}-{degree}-12.npz",
                Path(args[3]),
                folder / f"power-{order}-{degree}.json",
            )
        elif job == "solve":
            cap = int(args[3])
            tag = folder / f"wind-{order}-{degree}-{cap}"
            solve(joined, tag.with_suffix(".npz"), tag.with_suffix(".json"), cap)
        else:
            raise ValueError(job)
