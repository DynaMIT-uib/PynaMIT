"""Lower scalars for closed logarithmic FACs, including curvature.

The physical source is alpha=log((R-u)/(R-a))*F_m(v), shared by both
closed legs. Its Green potential obeys -Delta_S psi=alpha*Br. Near a
footprint, psi contains A(v)*mu^2*(1-mu)^2*log(1-mu), with
A=-Br/(2*|grad_S mu|^2). Subtract this known leading term before the
ordinary scalar Hermite preparation, then restore its exact derivatives.
The remainder still needs independent convergence checks. This is not
a smooth replacement of the FAC or a new transmission condition.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    lower_current_potential,
    tube_jacobian,
)

DIRECTORY = Path(__file__).parent
sys.path.insert(0, str(DIRECTORY))
from experiments.igrf.boundary_geometry import lower_surface_jacobian  # noqa: E402
from geometry import footprint_tangent  # noqa: E402
from work import lower_scalar_maps  # noqa: E402


def closed_log_coefficients(geometry, *, longitudes, longitude_degree):
    """Derive A from the conserved endpoint flux and chart metric.

    Flux coefficients contain |F|*u^2, while |X_u cross X_v| is the
    physical area per du*dv. Thus signed Br=+/-|F|/|X_u cross X_v|.
    No independently sampled background field or displaced endpoint is
    substituted. All Fourier modes of the sampled A are retained.
    """
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    g = geometry["closed"]
    labels = np.column_stack((np.full_like(v, np.pi / 2), v, np.ones_like(v)))
    _, jacobian = tube_jacobian(g, labels)
    xu, xv = footprint_tangent(g, v), jacobian[:, 1]
    flux = (
        np.exp(1j * v[:, None] * g["orders"])
        @ g["boundaries"][INNER]["coefficients"][..., 6].sum(axis=0)
    ).real / OUTER**2
    area = np.linalg.norm(np.cross(xu, xv), axis=-1)
    br = flux[:, None] * np.array([1.0, -1.0]) / area
    du_dmu = 2 * OUTER * (OUTER - INNER) / INNER
    tangent = np.stack((du_dmu * xu, xv), axis=2)
    metric = tangent @ tangent.swapaxes(-1, -2)
    grad_mu_squared = np.linalg.inv(metric)[..., 0, 0]
    fourier = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    coefficient = -br[..., None] * fourier[:, None] / (2 * grad_mu_squared[..., None])
    return np.fft.fft(coefficient, axis=0) / longitudes, np.fft.fftfreq(longitudes, 1 / longitudes)


def closed_log_singular_scalar(source, geometry, table, *, amplitudes=None, include_gradient=True):
    """Evaluate the singular scalar and its Cartesian gradient."""
    coefficients = source["closed_log_singular_coefficients"]
    if amplitudes is not None:
        coefficients = coefficients @ amplitudes
    values = np.zeros((len(table["points"]), coefficients.shape[-1]))
    gradients = np.zeros((len(values), 3, coefficients.shape[-1])) if include_gradient else None
    rows = np.flatnonzero((table["region"] == 0) & (table["labels"][:, 0] < np.pi / 2))
    if not len(rows):
        return values, gradients
    angle, v = table["labels"][rows, :2].T
    leg = table["leg"][rows]
    u = INNER + (OUTER - INNER) * np.sin(angle) ** 2
    mu = np.sqrt(OUTER / u) * np.sin(angle)
    # Factored 1-mu retains the physical distance near the footprint.
    s = INNER * np.cos(angle) ** 2 / (u * (1 + mu))
    logarithm = np.log(s)
    shape = mu**2 * s**2 * logarithm
    phase = np.exp(1j * v[:, None] * source["closed_log_orders"])
    coefficient = np.einsum("pk,kpf->pf", phase, coefficients[:, leg]).real
    values[rows] = shape[:, None] * coefficient
    if include_gradient:
        slope = 2 * mu * s * (s - mu) * logarithm - mu**2 * s
        slope *= INNER * np.sqrt(OUTER) * np.cos(angle) / u**1.5
        longitudinal = np.einsum(
            "pk,kpf->pf", phase * (1j * source["closed_log_orders"]), coefficients[:, leg]
        ).real
        derivatives = np.stack(
            (slope[:, None] * coefficient, shape[:, None] * longitudinal), axis=1
        )
        jacobian = tube_jacobian(geometry["closed"], table["labels"][rows])[1]
        tangent = jacobian[np.arange(len(rows)), :2, leg]
        metric = tangent @ tangent.swapaxes(-1, -2)
        gradients[rows] = np.einsum("pac,paf->pcf", tangent, np.linalg.solve(metric, derivatives))
    return values, gradients


def prepare_closed_log_sources(
    geometry, *, grid_order, longitudes, source_order, longitude_degree
):
    """Integrate the Green source, then prepare its remainder."""
    if (
        grid_order < 12
        or longitudes <= 2 * longitude_degree
        or source_order < 2
        or longitude_degree < 0
    ):
        raise ValueError(
            "Use grid order >=12, source order >=2 and enough longitudes for the FAC modes."
        )
    table = chart_quadrature(
        geometry, "inner", order=grid_order, longitudes=longitudes, coordinate="dipole_mu"
    )
    width = 2 * longitude_degree + 1
    amplitudes = np.zeros((5 * width, width))
    amplitudes[:width] = np.eye(width)
    coefficients, orders = closed_log_coefficients(
        geometry, longitudes=longitudes, longitude_degree=longitude_degree
    )
    saved = dict(
        closed_log_singular_coefficients=coefficients,
        closed_log_orders=orders,
        closed_log_amplitudes=amplitudes,
        closed_log_longitude_degree=np.array(longitude_degree),
        closed_log_footprint_side=np.array("cap"),
    )
    value = np.empty((len(table["points"]), width))
    gradient = np.empty((len(value), 3, width))
    for v in np.unique(table["labels"][:, 1]):
        rows = table["labels"][:, 1] == v
        samples = {k: val[rows] for k, val in table.items()}
        value[rows], gradient[rows] = lower_current_potential(
            geometry,
            samples,
            amplitudes,
            order=source_order,
            radial_degree=0,
            longitude_degree=longitude_degree,
            closed_profile="logarithmic",
        )
    singular, singular_gradient = closed_log_singular_scalar(saved, geometry, table)
    source = dict(
        table,
        current_values=value - singular,
        current_gradients=gradient - singular_gradient,
        current_amplitudes=amplitudes,
        current_longitude_degree=longitude_degree,
    )
    # The closed remainder retains subleading distance^3 log(distance)
    # terms. Its smooth cap-side continuation provides the common value
    # and gradient without importing a less regular extrapolation error.
    prepared = lower_scalar_maps(source, geometry, kinds=("current",), footprint_side="cap")
    for prefix in ("lower_source_", "lower_current_"):
        saved.update(
            {
                "closed_log_" + k.removeprefix(prefix): val
                for k, val in prepared.items()
                if k.startswith(prefix)
            }
        )
    return saved


def evaluate_closed_log_sources(
    source, geometry, table, *, amplitudes=None, include_gradient=True
):
    """One scalar for work, currents, magnetic energy and probes."""
    grid = {k: source["closed_log_" + k] for k in ("points", "labels", "region", "leg")}
    values = source["closed_log_values"]
    parameters = dict(
        mu_derivatives=source["closed_log_slopes"],
        endpoint_values=source["closed_log_endpoints"],
        footprint_derivatives=source["closed_log_footprint_derivatives"],
    )
    if amplitudes is not None:
        values = values @ amplitudes
        parameters = {k: val @ amplitudes for k, val in parameters.items()}
    parameters["cap_coordinate"] = str(source["closed_log_cap_coordinate"])
    scalar = evaluate_lower_source_interpolant(
        values, grid, table["labels"], table["region"], table["leg"], **parameters
    )
    gradient = None
    if include_gradient:
        jacobian = table.get("surface_jacobian")
        if jacobian is None:
            jacobian = lower_surface_jacobian(geometry, table)
        gradient = interpolate_lower_potential_gradient(
            values, grid, table, jacobian, **parameters
        )
    singular, derivative = closed_log_singular_scalar(
        source, geometry, table, amplitudes=amplitudes, include_gradient=include_gradient
    )
    return scalar + singular, gradient + derivative if include_gradient else None


def main():
    """Save sources and compare independent off-grid Green fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--grid-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--probe-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite prepared sources or evidence.")
    started = perf_counter()
    geometry = load_tube_geometry(args.geometry)
    saved = prepare_closed_log_sources(
        geometry,
        grid_order=args.grid_order,
        longitudes=args.longitudes,
        source_order=args.source_order,
        longitude_degree=args.longitude_degree,
    )
    np.savez_compressed(args.output, **saved)
    records = []
    for region, angles in (
        ("closed", (0.4, 1.2, 1.54, np.pi / 2 - 0.0075, np.pi / 2 - 0.00375, np.pi / 2 - 0.0005)),
        ("cap", (0.0005, 0.001, 0.00375, 0.0075, 0.2, 0.8)),
    ):
        angle, v, leg = np.meshgrid(angles, [0.137, 1.417], [0, 1], indexing="ij")
        labels = np.column_stack((angle.ravel(), v.ravel(), np.ones(angle.size)))
        points = tube_jacobian(geometry[region], labels)[0][np.arange(angle.size), leg.ravel()]
        table = dict(
            points=points,
            labels=labels,
            region=np.full(angle.size, int(region == "cap")),
            leg=leg.ravel(),
        )
        value, gradient = evaluate_closed_log_sources(saved, geometry, table)
        direct, direct_gradient = lower_current_potential(
            geometry,
            table,
            saved["closed_log_amplitudes"],
            order=args.probe_order,
            radial_degree=0,
            longitude_degree=args.longitude_degree,
            closed_profile="logarithmic",
        )
        footprint_labels = labels.copy()
        footprint_labels[:, 0] = np.pi / 2 if region == "closed" else 0
        footprint_points = tube_jacobian(geometry[region], footprint_labels)[0][
            np.arange(angle.size), leg.ravel()
        ]
        footprint_value = evaluate_closed_log_sources(
            saved,
            geometry,
            dict(table, points=footprint_points, labels=footprint_labels),
            include_gradient=False,
        )[0]
        # An independent first-order endpoint extrapolation; its
        # O(distance^2 log(distance)) remainder is tested by approach.
        endpoint_estimate = direct - np.einsum(
            "pc,pcf->pf", points - footprint_points, direct_gradient
        )
        for i in range(len(points)):
            scale = np.linalg.norm(direct_gradient[i])
            records.append(
                dict(
                    region=region,
                    angle=float(labels[i, 0]),
                    longitude=float(labels[i, 1]),
                    leg=int(leg.ravel()[i]),
                    scalar_difference=float(np.linalg.norm(value[i] - direct[i])),
                    scalar_difference_array=(value[i] - direct[i]).tolist(),
                    gradient_difference=float(np.linalg.norm(gradient[i] - direct_gradient[i])),
                    gradient_difference_array=(gradient[i] - direct_gradient[i]).tolist(),
                    gradient_scale=float(scale),
                    relative_gradient_difference=float(
                        np.linalg.norm(gradient[i] - direct_gradient[i]) / scale
                    ),
                )
            )
            offset = np.pi / 2 - labels[i, 0] if region == "closed" else labels[i, 0]
            if offset < 0.01:
                records[-1]["endpoint_scalar_extrapolation_difference"] = float(
                    np.linalg.norm(footprint_value[i] - endpoint_estimate[i])
                )
    paths = [
        args.geometry,
        Path(__file__),
        DIRECTORY / "work.py",
        DIRECTORY / "geometry.py",
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        off_grid_green_check=records,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Saved closed-log scalar sources",
        args.output,
        "seconds",
        result["elapsed_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
