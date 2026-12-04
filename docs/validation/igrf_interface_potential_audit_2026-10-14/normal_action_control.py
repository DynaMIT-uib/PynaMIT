"""Check the lower Green action without solving an induction model.

Use exact l=1,2 fields and C1 logarithmic scalars on the actual traced
surface. Report the directed Green pairing BEFORE symmetrization.
The harmonic/interface cross pairings also have an independent value
from the known harmonic normal trace. This checks quadrature, not a
trajectory or the physical adequacy of a finite magnetic trial space.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import lower_surface_jacobian
from scipy.special import xlogy
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import chart_quadrature
from surface_energy import surface_green_action


def control_fields(geometry, table, *, include_gradient=True):
    """Four harmonics and one log-curvature scalar per region."""
    n = table["points"] / INNER
    values = np.zeros((len(n), 6))
    values[:, :3], values[:, 3] = n, n[:, 0] * n[:, 1]
    a = table["labels"][:, 0]
    r = INNER + (OUTER - INNER) * np.sin(a) ** 2
    x = np.sin(a) * np.sqrt(OUTER / r)
    cap = table["region"] == 1
    y = np.where(cap, np.sin(a) ** 2, 1 - x)
    # The factors make the closed scalar C1 at the equator as well as
    # at the footprint. xlogy evaluates the exact zero limits; there
    # is no logarithm floor or displaced interface.
    factor = np.where(cap, 1, x**2)
    scalar = xlogy(y**2, y) * factor
    for region in (0, 1):
        selected = (table["region"] == region) & (table["leg"] == 0)
        values[selected, 4 + region] = scalar[selected]
    if not include_gradient:
        return values, None
    gradient = np.zeros((len(n), 3, 6))
    gradient[:, :, :3] = (np.eye(3)[None] - n[:, :, None] * n[:, None, :]) / INNER
    gradient[:, :, 3] = (
        np.column_stack((n[:, 1], n[:, 0], np.zeros(len(n))))
        - 2 * (n[:, 0] * n[:, 1])[:, None] * n
    ) / INNER
    dx = INNER * np.sqrt(OUTER) * np.cos(a) / r**1.5
    dy = np.where(cap, np.sin(2 * a), -dx)
    derivative = (xlogy(2 * y, y) + y) * dy * factor
    derivative += xlogy(y**2, y) * np.where(cap, 0, 2 * x * dx)
    J = lower_surface_jacobian(geometry, table)
    metric = J @ J.transpose(0, 2, 1)
    derivative = np.column_stack((derivative, np.zeros(len(n))))
    tangential = np.einsum("pac,pa->pc", J, np.linalg.solve(metric, derivative[..., None])[..., 0])
    for region in (0, 1):
        selected = (table["region"] == region) & (table["leg"] == 0)
        gradient[selected, :, 4 + region] = tangential[selected]
    return values, gradient


def main():
    """Record a manufactured quadrature check with input hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--near-order", type=int, required=True)
    parser.add_argument("--intervals", type=int, default=4)
    parser.add_argument(
        "--sampled", action="store_true", help="Only evaluate selected footprint probes."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a quadrature control.")
    start = time.monotonic()
    paths = [
        args.geometry,
        Path(__file__),
        Path(__file__).with_name("surface_energy.py"),
        Path(__file__).with_name("steady_geometry.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(args.geometry) as g:
        geometry = {
            region: dict(
                region=region,
                **{k: g[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=args.intervals,
    )
    values, gradient = control_fields(geometry, rule)
    indices = None
    if args.sampled:
        indices = []
        for region, angle in ((0, 1.55), (1, 0.05)):
            for leg in (0, 1):
                candidates = np.flatnonzero((rule["region"] == region) & (rule["leg"] == leg))
                distance = (rule["labels"][candidates, 0] - angle) ** 2
                distance += (rule["labels"][candidates, 1] - 26 * 2 * np.pi / 128) ** 2
                indices.append(candidates[np.argmin(distance)])
    normal = surface_green_action(
        geometry,
        rule,
        values,
        gradient,
        lambda t: control_fields(geometry, t, include_gradient=False)[0],
        intervals=args.intervals,
        order=args.near_order,
        observation_indices=indices,
    )
    selected = slice(None) if indices is None else indices
    exact = -values[selected, :4] * np.array([2 / 3, 2 / 3, 2 / 3, 6 / 5]) / INNER
    error = np.linalg.norm(normal[:, :4] - exact, axis=1) / np.linalg.norm(exact, axis=1)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        points=len(rule["points"]),
        maximum_harmonic_error=float(error.max()),
        sampled_harmonic_errors=error.tolist() if args.sampled else None,
    )
    if not args.sampled:
        weights = rule["weights"]
        pairing = -values.T @ (weights[:, None] * normal)
        reference = -exact.T @ (weights[:, None] * values)
        if np.any(np.diag(pairing) <= 0):
            raise ValueError("Nonpositive Green self-pairing: quadrature control failed.")
        norm = np.sqrt(np.diag(pairing))
        scale = norm[:, None] * norm[None]
        result.update(
            harmonic_rms_error=float(
                np.sqrt(
                    np.sum(weights[:, None] * (normal[:, :4] - exact) ** 2)
                    / np.sum(weights[:, None] * exact**2)
                )
            ),
            pairing=pairing.tolist(),
            maximum_norm_scaled_reciprocity=float(np.max(abs(pairing - pairing.T) / scale)),
            maximum_harmonic_pairing_defect=float(
                np.max(abs(pairing[:4] - reference) / scale[:4])
            ),
            normal_flux=(weights @ normal).tolist(),
        )
    result["provenance"] = provenance
    result["elapsed_seconds"] = time.monotonic() - start
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if "error" in k or "defect" in k or "reciprocity" in k or k == "elapsed_seconds"
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
