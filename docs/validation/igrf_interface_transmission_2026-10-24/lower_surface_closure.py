"""Solve lower surface Faraday with fixed physical FACs and sheets.

Write K = K_source + n cross grad(chi), and solve
    integral (n cross grad(test)).(R K) = 0.
The scalar chi is continuous across the four joined charts; its normal
derivative is determined by the equation rather than prescribed. Thus
this control tests the lower representation, not a new boundary law.
The source current and its tied transmission potential remain unchanged.

Use local splines and Fourier modes, with a single scalar gauge.
Keep Hall asymmetry; solve the banded system without regularization.
Independent paths and interface traces must still pass. This is NOT a
coupled equilibrium, magnetic reconstruction, or dynamic validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, lower_source_rings
from closed_hodge_check import CHARTS, fourier, hodge_fields, splines
from kompe.constants import MU0
from lower_work_fields import digest
from scipy.linalg import solve_banded
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import INNER, igrf_snapshot, read_steady
from surface_form import SurfaceForm

from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def lower_resistance(field, points):
    """Evaluate the unchanged Hall/Pedersen load, in audit units."""
    n = points / INNER
    B = field(points)[0]
    b = B / np.linalg.norm(B, axis=1)[:, None]
    sp, sh = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
    return np.asarray(
        perpendicular_resistance_tensor(sp / (sp**2 + sh**2), sh / (sp**2 + sh**2), b.T)
    ).transpose(2, 0, 1) / (MU0 * REFERENCE_RADIUS_M)


def surface_closure(samples, intervals, m, nv, *, degree):
    """Solve weak curl(R*(K_source+n cross grad chi))=0 on the sphere.

    Samples supply chart, q, dual tangents, normal, area weights, R and
    the source electric field. All values use the experiment's units.
    The longitude grid is periodic and shared by every ring. Only local
    radial splines overlap, so the nonsymmetric operator is banded.
    """
    basis = splines(intervals, degree)
    local_count, width = len(basis.c), 2 * m + 1
    nodes = 4 * (local_count - 1) + 1
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    blocks = np.zeros((nodes, 2 * degree + 1, width, width))
    rhs = np.zeros((nodes, width))
    for chart, q, dual, normal, weights, resistance, source_E in samples:
        value, slope = basis(q), basis(q, nu=1)
        take = np.flatnonzero(value)
        patch = CHARTS.index(chart)
        rows = patch * (local_count - 1) + (local_count - 1 - take if patch < 2 else take)
        currents = np.cross(normal[:, None], dual)
        metric = currents @ resistance @ currents.transpose(0, 2, 1)
        metric *= weights[:, None, None]
        qq = V.T @ (metric[:, 0, 0, None] * V)
        qv = V.T @ (metric[:, 0, 1, None] * Vv)
        vq = Vv.T @ (metric[:, 1, 0, None] * V)
        vv = Vv.T @ (metric[:, 1, 1, None] * Vv)
        forcing = np.einsum("pdc,pc,p->pd", currents, source_E, weights)
        fq, fv = V.T @ forcing[:, 0], Vv.T @ forcing[:, 1]
        for i, row in zip(take, rows, strict=True):
            rhs[row] -= slope[i] * fq + value[i] * fv
            for j, col in zip(take, rows, strict=True):
                blocks[row, degree + row - col] += (
                    slope[i] * slope[j] * qq
                    + slope[i] * value[j] * qv
                    + value[i] * slope[j] * vq
                    + value[i] * value[j] * vv
                )
    # A_ij is stored at band[bw+i-j,j]; keep both Hall directions.
    bw = (degree + 1) * width - 1
    band = np.zeros((2 * bw + 1, nodes * width))
    for d in range(-degree, degree + 1):
        cols = np.arange(max(0, -d), min(nodes, nodes - d))
        for j in range(width):
            i = np.arange(width)
            band[(bw + d * width + i - j)[:, None], cols * width + j] = blocks[
                cols + d, degree + d, :, j
            ].T
    del blocks
    rhs = rhs.ravel()
    # Scalar values are single-valued at both poles. Fix the first
    # pole's constant as the gauge, not a physical boundary datum.
    fixed = np.r_[np.arange(width), np.arange((nodes - 1) * width + 1, nodes * width)]
    for col in fixed:
        band[:, col] = 0
        columns = np.arange(max(0, col - bw), min(len(rhs), col + bw + 1))
        band[bw + col - columns, columns] = 0
        band[bw, col], rhs[col] = 1.0, 0.0
    scale = np.sqrt(band[bw])
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ArithmeticError("The retained surface work needs positive finite diagonal power.")
    scaled = band.copy()
    for d in range(-bw, bw + 1):
        cols = np.arange(max(0, -d), min(len(rhs), len(rhs) - d))
        scaled[bw + d, cols] /= scale[cols + d] * scale[cols]
    coefficients = (
        solve_banded((bw, bw), scaled, rhs / scale, overwrite_ab=True, overwrite_b=True) / scale
    )
    residual = -rhs.copy()
    for d in range(-bw, bw + 1):
        cols = np.arange(max(0, -d), min(len(rhs), len(rhs) - d))
        residual[cols + d] += band[bw + d, cols] * coefficients[cols]
    return coefficients.reshape(nodes, width), dict(
        coordinates=len(rhs),
        half_bandwidth=bw,
        scaled_residual_norm=float(np.linalg.norm(residual / scale)),
        scaled_rhs_norm=float(np.linalg.norm(rhs / scale)),
    )


def scalar_current(coefficients, table, intervals, m, *, degree):
    """Synthesize the divergence-free current from one scalar."""
    paired = np.stack((np.zeros_like(coefficients), coefficients), axis=-1)
    return hodge_fields(paired, table, intervals, m, degree=degree)[2][..., 0]


def refine_saved_lower_scalar(solve_path, output, *, intervals, m, degree, order):
    """Re-solve only chi, keeping saved FACs, sheets and source fields.

    This conditional control isolates the lower scalar approximation.
    It is not a new coupled equilibrium: current work must be re-solved
    before claiming that the modified boundary fields map consistently.
    Save the complete boundary state for the same independent observer.
    """
    started = perf_counter()
    report = json.loads(solve_path.read_text())
    state_path = solve_path.with_suffix(".npz")
    if digest(state_path) != report["sha256"]:
        raise ValueError("Changed saved boundary state.")
    options = report["options"].copy()
    preparation, geometry_path = Path(options["steady"]), Path(report["geometry"])
    for path in (preparation, geometry_path):
        if digest(path) != report["provenance"][str(path)]:
            raise ValueError("Changed physical input: " + str(path))
    k, source_m, nv, _, source_degree = options["lower_source"]
    if max(k, intervals) % min(k, intervals) or m > source_m:
        raise ValueError("Use nested scalar/source knots and source-resolved Fourier modes.")
    paths = [solve_path, state_path, preparation, geometry_path, Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            lower_source_rings,
            lower_resistance,
            SurfaceForm.__init__,
            splines,
            load_tube_geometry,
            igrf_snapshot,
            perpendicular_resistance_tensor,
        )
    ]
    provenance = {str(path): digest(path) for path in paths}
    with np.load(preparation) as z:
        trial = {
            key.removeprefix("trial_"): z[key]
            for key in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if key in z
        }
    with np.load(state_path) as z:
        saved = {
            key: z[key]
            for key in z.files
            if key == "amplitudes" or key.startswith(("lower_", "upper_"))
        }
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    rows = []
    for patch, chart in enumerate(CHARTS):
        for _, _, q, dual, weights, table in lower_source_rings(
            trial, geometry, chart, max(k, intervals), nv, order
        ):
            rows.append((patch, q, dual, table["points"] / INNER, weights))
    arrays = tuple(np.array([row[i] for row in rows]) for i in range(5))
    del rows, geometry
    source = SurfaceForm(*arrays, charts=CHARTS, intervals=k, m=source_m, degree=source_degree)
    scalar = SurfaceForm(*arrays, charts=CHARTS, intervals=intervals, m=m, degree=degree)
    cf, df = np.split(saved["lower_source"], 2, axis=-1)
    current = source.gradient(cf) + source.gradient(df, rotated=True)
    tensor = lower_resistance(field, INNER * scalar.normal.reshape(-1, 3))
    tensor = tensor.reshape(*scalar.weights.shape, 3, 3)
    print("Prepared fixed lower source", perf_counter() - started, flush=True)
    scalar.factor(tensor, rotated=True)
    forcing = scalar.gradient_work(tensor @ current, rotated=True)
    chi = scalar.solve(-forcing)
    current += scalar.gradient(chi, rotated=True)
    electric = tensor @ current
    residual = scalar.gradient_work(electric, rotated=True).reshape(-1)
    residual[scalar.fixed] = 0
    rhs = forcing.reshape(-1)
    rhs[scalar.fixed] = 0
    rhs_norm = float(np.linalg.norm(rhs / scalar.scale))
    residual_norm = float(np.linalg.norm(residual / scalar.scale))
    saved.update(lower_scalar=chi, lower_scalar_work=residual)
    options.update(lower_scalar=[intervals, m, degree], output=str(output))
    np.savez_compressed(output.with_suffix(".npz"), **saved)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed conditional lower-closure input: " + path)
    result = dict(
        scope=refine_saved_lower_scalar.__doc__,
        options=options,
        provenance=provenance,
        sha256=digest(output.with_suffix(".npz")),
        geometry=str(geometry_path),
        parent_solve=str(solve_path),
        parent_state_sha256=report["sha256"],
        coordinate_system=report["coordinate_system"],
        current_basis=report["current_basis"],
        all_currents_free=False,
        both_boundary_scalars_free=False,
        coupled_solve=False,
        dynamic_solve=False,
        full_model_accepted=False,
        relative_work=None,
        current_work_rechecked=False,
        scalar_rule=[intervals, m, degree, order],
        scalar_scaled_residual_norm=residual_norm,
        scalar_scaled_forcing_norm=rhs_norm,
        scalar_relative_work=residual_norm / rhs_norm if rhs_norm else None,
        lower_load_power=float(np.einsum("qvcf,qvcf,qv->", current, electric, scalar.weights)),
        elapsed_seconds=perf_counter() - started,
    )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Completed conditional lower closure",
        {key: result[key] for key in ("scalar_relative_work", "elapsed_seconds")},
        flush=True,
    )


def main():
    """Reuse verified currents and save the independent scalar solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--control", type=Path, help="Completed historical lower-curl control.")
    source.add_argument("--coupled-solve", type=Path, help="Saved coupled boundary state.")
    parser.add_argument("--intervals", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.intervals, args.degree, args.order) < 1 or args.longitude_degree < 0:
        parser.error("Use positive spline/quadrature orders and nonnegative Fourier degree.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose fresh outputs.")
    if args.coupled_solve:
        refine_saved_lower_scalar(
            args.coupled_solve,
            args.output,
            intervals=args.intervals,
            m=args.longitude_degree,
            degree=args.degree,
            order=args.order,
        )
        return
    control = json.loads(args.control.read_text())
    validation = Path(control["options"]["validation"])
    if digest(validation) != control["provenance"][str(validation)]:
        parser.error("Changed parent validation.")
    observed = json.loads(validation.read_text())
    state_path = Path(observed["options"]["steady"])
    h, geometry, parent = read_steady(state_path)
    if parent["sha256"] != control["steady_sha256"]:
        parser.error("The source inverse must describe this exact magnetic state.")
    source_path = args.control.with_suffix(".parts") / "source.npz"
    if digest(source_path) != control["checkpoints"][str(source_path)]:
        parser.error("Changed source-current inverse.")
    with np.load(source_path) as z:
        source = z["source_coefficients"]
    k, source_m, nv, _ = control["inverse_rule"]
    source_degree = control["inverse_degree"]
    if k % args.intervals or nv <= 2 * args.longitude_degree:
        parser.error("Use resolved Fourier quadrature and a scalar mesh dividing the source mesh.")
    trial = {
        key.removeprefix("trial_"): value for key, value in h.items() if key.startswith("trial_")
    }
    basis, field = splines(k, source_degree), igrf_snapshot()
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, source_m)
    paths = [
        args.control,
        validation,
        state_path,
        state_path.with_suffix(".json"),
        source_path,
        Path(parent["geometry"]),
        Path(__file__),
        Path(chart_gradients.__code__.co_filename),
        Path(hodge_fields.__code__.co_filename),
        Path(perpendicular_resistance_tensor.__code__.co_filename),
    ]
    provenance = {str(path): digest(path) for path in paths}

    def samples():
        for chart in CHARTS:
            for _, _, q, dual, weights, table in lower_source_rings(
                trial, geometry, chart, k, nv, args.order
            ):
                n = table["points"] / INNER
                gradients = chart_gradients(source, chart, basis, q, dual, V, Vv)
                current = gradients[..., 1] + np.cross(n, gradients[..., 2])
                R = lower_resistance(field, table["points"])
                yield chart, q, dual, n, weights, R, np.einsum("pcd,pd->pc", R, current)
            print("Assembled lower chart", chart, perf_counter() - started, flush=True)

    started = perf_counter()
    coefficients, diagnostics = surface_closure(
        samples(), args.intervals, args.longitude_degree, nv, degree=args.degree
    )
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays, coefficients=coefficients)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed surface-closure input: {path}")
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        coupled_solve=False,
        independent_checks_complete=False,
        diagnostics=diagnostics,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        sha256=digest(arrays),
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(diagnostics), flush=True)


if __name__ == "__main__":
    main()
