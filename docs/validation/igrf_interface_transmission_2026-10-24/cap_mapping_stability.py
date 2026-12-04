"""Test CF mapping errors in well-conditioned cap-current directions.

Keep the exact bounded-current span. A weighted QR only changes test
coordinates; it does not change the physical solution, remove a mode,
or fit a correction. Compare individual normalized moments with the
largest moment in their joint span. The norm is source-flux L2(dmu dv),
not dissipation or a bound on ribbon voltages. Different longitude
blocks are not orthogonal under the IGRF flux weight.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import CHARTS as LOWER_CHARTS
from closed_hodge_check import fourier, splines
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.linalg import qr, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import INNER
from upper_chart_hodge import CHARTS as UPPER_CHARTS


def conditioned_moments(source, weights, values):
    """Evaluate a functional directly on orthonormal source samples.

    Never form a Gram matrix or obtain these moments by subtracting
    nearly equal old moments. Return the full-rank coordinate change
    too, so selected physical tests can be checked independently.
    """
    A = np.sqrt(weights)[:, None] * source
    norms = np.linalg.norm(A, axis=0)
    if np.any(norms == 0):
        raise ValueError("A source test has zero norm.")
    Q, R = qr(A / norms, mode="economic")
    transform = solve_triangular(R, np.eye(len(R))) / norms[:, None]
    weighted_values = np.sqrt(weights)[:, None] * values
    ordinary = A.T @ weighted_values / norms[:, None]
    stable = Q.T @ weighted_values
    return (
        ordinary,
        stable,
        transform,
        dict(
            scaled_source_condition=float(np.linalg.cond(R)),
            changed_coordinate_evaluation_error=float(np.linalg.norm(A @ transform - Q)),
            orthogonality_error=float(np.linalg.norm(Q.T @ Q - np.eye(len(R)))),
        ),
    )


def mapping_samples(lower, upper, nv, order):
    """Evaluate both scalar traces on one knot-split flux quadrature."""
    lc, lk, lm = lower
    uc, uk, um = upper
    lb, ub = splines(lk), splines(uk)
    le, ue = np.unique(lb.t), np.unique(ub.t)
    edges = np.union1d(np.sqrt(le * (2 - le)), np.sin(np.pi * ue / 2))
    z, w = roots_legendre(order)
    mid, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
    mu = (mid[:, None] + half[:, None] * z).ravel()
    weights = np.repeat((half[:, None] * w).ravel() * 2 * np.pi / nv, nv)
    v = np.arange(nv) * 2 * np.pi / nv
    lq = mu**2 / (1 + np.sqrt(1 - mu**2))
    uq = 2 * np.arcsin(mu) / np.pi
    delta = []
    for leg in (0, 1):
        values = []
        for C, basis, q, m, charts in (
            (lc, lb, lq, lm, LOWER_CHARTS),
            (uc, ub, uq, um, UPPER_CHARTS),
        ):
            patch, count = charts.index(("cap", leg)), len(basis.c) - 1
            block = C[patch * count : (patch + 1) * count + 1]
            if patch < len(charts) // 2:
                block = block[::-1]
            values.append(
                np.einsum("qi,imf,vm->qvf", basis(q), block, fourier(v, m)[0], optimize=True)
            )
        delta.append((values[1] - values[0]).reshape(len(weights), -1))
    return mu, v, weights, np.concatenate(delta, axis=1)


def main():
    """Observe saved scalar fields without altering the solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=128)
    parser.add_argument("--degrees", type=int, nargs="+", default=[20, 24])
    parser.add_argument("--orders", type=int, nargs="+", default=[0, 12, 20, 24, 25, 32])
    parser.add_argument("--quadrature", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    if min(args.degrees) < 4 or min(args.orders) < 0:
        parser.error("Use degrees >= 4 and nonnegative longitude orders.")
    report = json.loads(args.attribution.read_text())
    validation = Path(report["options"]["validation"])
    observed = json.loads(validation.read_text())
    steady_path = Path(observed["options"]["steady"]).with_suffix(".json")
    steady = json.loads(steady_path.read_text())
    paths = [
        args.attribution,
        args.attribution.with_suffix(".npz"),
        validation,
        steady_path,
        Path(__file__),
    ]
    for p in paths[1:3]:
        expected = report["arrays_sha256"] if p.suffix == ".npz" else report["provenance"][str(p)]
        if digest(p) != expected:
            raise ValueError(f"Changed observation input: {p}")
    lower = []
    for key in ("seed_work_checkpoint", "final_work_checkpoint"):
        p = Path(steady[key])
        if digest(p) != steady["work_checkpoints"][str(p)]:
            raise ValueError("Changed physical-work checkpoint.")
        with np.load(p) as saved:
            lower.append(saved["potentials"][..., :1])
        paths.append(p)
    lower = (np.concatenate(lower, axis=-1), *steady["physical_work_rule"][:2])
    with np.load(args.attribution.with_suffix(".npz")) as saved:
        upper = (
            saved[f"coefficients_k{args.intervals}"][..., :2],
            args.intervals,
            report["options"]["longitude_degree"],
        )
    geometry_path = Path(steady["geometry"])
    if digest(geometry_path) != steady["provenance"][str(geometry_path)]:
        raise ValueError("Changed flux geometry.")
    paths += [geometry_path, Path(current_flux_density.__code__.co_filename)]
    provenance = {str(p): digest(p) for p in paths}
    geometry = load_tube_geometry(geometry_path)
    nv, started = steady["physical_work_rule"][2], perf_counter()
    if nv <= 2 * max(args.orders):
        parser.error("Longitude tests must be below the observation Nyquist order.")
    mu, v, weights, delta = mapping_samples(lower, upper, nv, args.quadrature)
    angle = np.arcsin(mu)
    density = (
        current_flux_density(
            geometry["cap"]["boundaries"][INNER],
            np.repeat(angle, nv),
            np.tile(v, len(mu)),
            radial_degree=0,
            longitude_degree=max(args.orders),
            cap_profile="grazing",
        )
        / np.repeat(np.cos(angle), nv)[:, None]
    )
    constant = 2 * np.repeat(mu, nv) * density[:, 0]
    base_flux = weights @ constant
    arrays, rows = {}, []
    voltage_scale = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2 / np.sqrt(2 * np.pi)
    for degree in args.degrees:
        polynomial = legvander(2 * mu - 1, degree)[:, 4:] - (-1.0) ** np.arange(4, degree + 1)
        for m in args.orders:
            for index in [0] if m == 0 else [2 * m - 1, 2 * m]:
                source = np.repeat(polynomial, nv, axis=0) * density[:, index, None]
                mean = weights @ source / base_flux
                source -= constant[:, None] * mean
                ordinary, stable, transform, checks = conditioned_moments(source, weights, delta)
                name = f"p{degree}-m{m}-{'cos' if index % 2 else 'sin'}"
                arrays[name + "-moments"] = stable * voltage_scale
                arrays[name + "-transform"] = transform
                rows.append(
                    dict(
                        degree=degree,
                        order=m,
                        fourier_column=index,
                        ordinary_max_voltage_V=(abs(ordinary).max(axis=0) * voltage_scale)
                        .reshape(2, 2)
                        .tolist(),
                        joint_span_max_voltage_V=(np.linalg.norm(stable, axis=0) * voltage_scale)
                        .reshape(2, 2)
                        .tolist(),
                        **checks,
                    )
                )
                print(json.dumps(rows[-1]), flush=True)
    if any(digest(Path(p)) != expected for p, expected in provenance.items()):
        raise ValueError("An audit input changed.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                changes_state=False,
                full_model_accepted=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                cases=report["cases"],
                rows=rows,
                axes=["cap leg", "saved state"],
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
