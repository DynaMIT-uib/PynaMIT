"""Check potential projection against the physical gradient norm.

Work coordinates are normalized by the surface-current norm. Parseval
requires every truncated harmonic gradient norm to be no larger than
the full physical norm. Test the most violating combination on a new
quadrature, using scalar and gradient moments independently. This
does not change a saved trajectory or supply a repaired energy matrix.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import regional_traces
from kompe import SHBasis
from scipy.linalg import eigh
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Separate unresolved norm integration from projection aliasing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--boundary", choices=("lower", "upper"), default="lower")
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed projection control.")
    h = dict(np.load(args.history))
    geometry_path = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
    geometry = dict(np.load(geometry_path))
    charts = {
        region: dict(
            region=region,
            **{
                key: geometry[f"{region}_{key}"]
                for key in ("coefficients", "derivatives", "orders")
            },
        )
        for region in ("closed", "cap")
    }
    degree = int(h[args.boundary + "_interface_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    C = h[args.boundary + "_interface_coefficients"]
    gram = C.T @ ((ell * (ell + 1) * norm)[:, None] * C)
    largest, vector = eigh(gram, subset_by_index=[len(gram) - 1, len(gram) - 1])
    vector = vector[:, 0]
    if args.boundary == "lower":
        raw = h["lower_interface_coordinates"] @ vector
        projection = h["lower_interface_projection"] @ vector
        low = ell <= int(h["lower_potential_degree"])
        radius, domain, intervals = INNER, "inner", h.get("lower_interface_intervals")
    else:
        raw = h["upper_potential_coordinates"] @ vector
        radius, domain, intervals = OUTER, "upper", None
    work = chart_quadrature(
        charts,
        domain,
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=intervals,
    )
    scalar_moments = np.zeros(len(ell))
    gradient_moments = np.zeros(len(ell))
    physical_norm = scalar_integral = scalar_square = 0.0
    offset = None
    scalar_weight = np.zeros(basis.coefficient_count)
    centered_moments = np.zeros(basis.coefficient_count)
    for begin in range(0, len(work["points"]), 256):
        table = {k: v[begin : begin + 256] for k, v in work.items()}
        if args.boundary == "lower":
            value, gradient = regional_traces(
                table,
                charts,
                int(h["lower_interface_order"]),
                logarithmic=bool(h["lower_interface_logarithmic"]),
                shared_footprints=bool(h["lower_interface_shared_footprints"]),
                radial_intervals=intervals,
            )
        else:
            _, J = tube_jacobian(charts["cap"], table["labels"])
            value, gradient = enriched_potential_traces(
                table["points"],
                table["labels"],
                table["leg"],
                J[np.arange(len(J)), :, table["leg"]],
                SHBasis(16, 16, legendre_method="scipy"),
                interface_order=int(h["upper_interface_radial_degree"]),
                longitude_degree=12,
            )
        _, _, Y, G = spherical_arrays(table["points"], basis)
        G /= radius
        value, gradient = value @ raw, gradient @ raw
        if args.boundary == "lower":
            value -= Y[:, low] @ projection
            gradient -= G[..., low] @ projection
        weights = table["weights"]
        physical_norm += np.sum(weights * np.sum(gradient**2, axis=1))
        if offset is None:
            offset = value[0]
        centered_value = value - offset
        # Accumulate small physical variations, not the difference of
        # two gauge-sized squares. The latter loses the variance.
        scalar_integral += weights @ centered_value
        scalar_square += weights @ centered_value**2
        centered_moments += Y.T @ (weights * centered_value)
        scalar_weight += Y.T @ weights
        scalar_moments += Y.T @ (weights * value)
        gradient_moments += np.einsum("pck,pc,p->k", G, gradient, weights, optimize=True)
    area = np.sum(work["weights"])
    centered_mean = scalar_integral / area
    mean = offset + centered_mean
    scalar = scalar_moments / (radius**2 * norm)
    centered = (centered_moments - centered_mean * scalar_weight) / (radius**2 * norm)
    gradient = gradient_moments / (ell * (ell + 1) * norm)
    metric = ell * (ell + 1) * norm
    result = dict(
        history=str(args.history),
        boundary=args.boundary,
        order=args.order,
        longitudes=args.longitudes,
        points=len(work["points"]),
        stored_gradient_norm=float(largest[0]),
        physical_gradient_norm=float(physical_norm),
        scalar_projected_gradient_norm=float(np.sum(metric * scalar**2)),
        centered_scalar_projected_gradient_norm=float(np.sum(metric * centered**2)),
        gradient_projected_gradient_norm=float(np.sum(metric * gradient**2)),
        scalar_mean=float(mean),
        scalar_mean_free_rms=float(np.sqrt(scalar_square / area - centered_mean**2)),
        centered_scalar_gradient_projection_difference=float(
            np.sqrt(np.sum(metric * (centered - gradient) ** 2) / physical_norm)
        ),
        scalar_gradient_projection_difference=float(
            np.sqrt(np.sum(metric * (scalar - gradient) ** 2) / physical_norm)
        ),
        stored_scalar_projection_difference=float(
            np.sqrt(np.sum(metric * (C @ vector - scalar) ** 2) / physical_norm)
        ),
    )
    print(result, flush=True)
    paths = [
        Path(__file__),
        Path(__file__).with_name("lower_enrichment.py"),
        args.history,
        geometry_path,
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                result=result,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
