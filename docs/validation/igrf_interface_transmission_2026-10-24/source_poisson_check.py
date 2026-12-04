"""Independent Poisson and curl identities for the paired Green sources.

The saved alpha is fixed. For psi=G(j_r), chi=G(kappa*j_r), check
Delta psi+j_r-mean(j_r)=0 and Delta chi+kappa*j_r-mean(kappa*j_r)=0.
The weighted source need NOT have zero mean. Its mean is integrated
independently, without a Green kernel or differentiation. A rotated
gradient has zero divergence even when its Poisson equation is wrong,
so the existing total-current continuity test is not this check.

Source integration orders and diagnostic stencil widths vary separately.
Neither changes the state, spatial trial, boundary law or quadrature
used in the original solve. Both conjugate legs reuse the same source
integrals. These CPU checks do not certify the whole boundary problem.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    endpoint_coordinates,
    endpoint_curve,
    endpoint_sources,
)
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor
from sources import closed_log_scalar_fields
from steady_check import INNER, igrf_snapshot, read_steady, tube_jacobian


def source_means(geometry, raw, *, field, degree, order, longitudes):
    """Integrate signed endpoint fluxes, with and without resistance.

    A quadratic coordinate grades the integrable logarithm at the
    closed separator. The paired endpoint fluxes already contain the
    physical surface measure and share alpha; do not add a second
    area Jacobian or assign independent footpoint coefficients.
    """
    z, w = roots_legendre(order)
    u = (z + 1) / 2
    angle = np.pi / 2 * (1 - (1 - u) ** 2)
    weights = np.pi * (1 - u) * w / 2
    longitude = 2 * np.pi * np.arange(longitudes) / longitudes
    a, v = np.meshgrid(angle, longitude, indexing="ij")
    a, v = a.ravel(), v.ravel()
    endpoint = geometry["closed"]["boundaries"][INNER]
    points, flux = endpoint_sources(
        endpoint,
        a,
        v,
        radial_degree=0,
        longitude_degree=degree,
        cap_profile="grazing",
        closed_profile="logarithmic",
    )
    _, tangent = endpoint_curve(endpoint, a, v)
    kappa = footprint_transmission_factor(
        field, points.reshape(-1, 3), tangent.reshape(-1, 3)
    ).reshape(-1, 2)
    signed = flux @ raw[: 2 * degree + 1]
    densities = np.stack((signed, kappa[..., None] * signed), axis=-2)
    rule = np.repeat(weights, longitudes) * (2 * np.pi / longitudes)
    return np.einsum("p,plkf->kf", rule, densities) / (4 * np.pi * INNER**2)


def poisson_probes(h, geometry, *, field, region, angle, longitude, steps, order, means):
    """Differentiate Green gradients on both physical endpoints."""
    labels = np.concatenate(
        [
            np.array([angle, longitude, 1.0])
            + np.vstack(
                (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
            )
            for step in steps
        ]
    )
    labels, inverse = np.unique(labels, axis=0, return_inverse=True)
    x, J = tube_jacobian(geometry[region], labels)
    count = len(labels)
    points = np.concatenate((x[:, 0], x[:, 1]))
    jacobian = np.concatenate((J[:, :, 0], J[:, :, 1]))
    table = dict(
        points=points,
        labels=np.tile(labels, (2, 1)),
        region=np.full(2 * count, int(region == "cap")),
        leg=np.repeat([0, 1], count),
    )
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    first += h["current_amplitudes"].shape[1]
    amplitudes = h["steady"][first:, None]
    fields = closed_log_scalar_fields(
        geometry, table, h, field=field, order=order, amplitudes=amplitudes
    )
    gradient = np.concatenate((fields["current_gradients"], fields["lifting_gradients"]), axis=-1)
    # Flux/Jacobian is the source actually integrated by G. Compare
    # it separately with alpha B0r to expose geometry inconsistencies.
    degree = int(h["closed_log_longitude_degree"])
    raw = h["closed_log_amplitudes"] @ amplitudes
    density = np.zeros(2 * count)
    provider_density = np.zeros(2 * count)
    if region == "closed":
        _, flux = endpoint_sources(
            geometry[region]["boundaries"][INNER],
            labels[:, 0],
            labels[:, 1],
            radial_degree=0,
            longitude_degree=degree,
            cap_profile="grazing",
            closed_profile="logarithmic",
        )
        signed = (flux @ raw[: 2 * degree + 1])[..., 0]
        area = np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=-1)
        density = (signed / area).T.ravel()
        u = endpoint_coordinates(region, labels[:, 0])[0]
        alpha = source_profile(region, u, labels[:, 1], 0, degree) @ raw[: 2 * degree + 1, 0]
        alpha *= 2 * np.log(np.cos(labels[:, 0]))
        provider_density = np.tile(alpha, 2) * np.einsum(
            "pc,pc->p", field(points)[0], points / INNER
        )
    kappa = footprint_transmission_factor(field, points, jacobian[:, 1])
    source = np.stack((density, kappa * density), axis=-1)
    rotation = np.cross(points[..., None] / INNER, gradient, axis=1)
    rows = []
    for i, step in enumerate(steps):
        for leg in (0, 1):
            indices = leg * count + inverse[9 * i : 9 * (i + 1)]
            curl = surface_curl_at_probe(
                points[indices], jacobian[indices], gradient[indices], step
            )
            laplacian = surface_curl_at_probe(
                points[indices], jacobian[indices], rotation[indices], step
            )
            expected = -source[indices[0]] + means[:, 0]
            scale = abs(source[indices[0]]) + abs(means[:, 0])
            rows.append(
                dict(
                    region=region,
                    leg=leg,
                    angle=angle,
                    longitude=longitude,
                    source_order=order,
                    step=step,
                    laplacian=laplacian.tolist(),
                    expected_laplacian=expected.tolist(),
                    poisson_defect=(laplacian - expected).tolist(),
                    curl_gradient=curl.tolist(),
                    source_scale=scale.tolist(),
                    geometry_source_defect=float(
                        density[indices[0]] - provider_density[indices[0]]
                    ),
                )
            )
    return rows


def main():
    """Check a saved source state using independent integration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--steps", type=float, nargs="+", default=[1e-4, 5e-5])
    parser.add_argument(
        "--regions", nargs="+", choices=("closed", "cap"), default=["closed", "cap"]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report path.")
    h, geometry, parent = read_steady(args.steady)
    if not h.get("closed_log_steady_lifting", False):
        parser.error("This check requires the paired direct-Green logarithmic trial.")
    if min(args.orders) < 2 or not all(0 < s < 0.00375 / 2 for s in args.steps):
        parser.error("Use positive source orders and stencils inside the probe charts.")
    field, started = igrf_snapshot(), perf_counter()
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    first += h["current_amplitudes"].shape[1]
    raw = h["closed_log_amplitudes"] @ h["steady"][first:, None]
    degree = int(h["closed_log_longitude_degree"])
    means = [
        source_means(geometry, raw, field=field, degree=degree, order=q, longitudes=n)
        for q, n in ((48, 128), (96, 256))
    ]
    print("Independent source means", [a.tolist() for a in means], flush=True)
    rows = []
    for order in args.orders:
        for region in args.regions:
            rows += poisson_probes(
                h,
                geometry,
                field=field,
                region=region,
                angle=np.pi / 2 - 0.00375 if region == "closed" else 0.00375,
                longitude=2.7 if region == "closed" else 0.7,
                steps=args.steps,
                order=order,
                means=means[-1],
            )
            print("Poisson check", region, order, rows[-2:], flush=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("sources.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=parent["sha256"],
        source_mean_rules=[[48, 128], [96, 256]],
        source_means=[a.tolist() for a in means],
        source_columns=["unweighted log FAC", "resistance-weighted log FAC"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        results=rows,
        elapsed_seconds=perf_counter() - started,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved independent source identities", args.output, flush=True)


if __name__ == "__main__":
    main()
