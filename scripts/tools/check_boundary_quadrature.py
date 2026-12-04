"""Check boundary quadrature without a solved magnetic state.

For E_theta=0 and E_phi=(E0/l)*d_theta P_l(cos(theta)),
curl_S E=-(E0/a)*(l+1)*P_l. Its exact projection on every other
zonal harmonic is zero, including when l is above the test band.

This CPU diagnostic uses SciPy's Jacobi identity for the source and
Kompe for the test gradients. Refining quadrature must reduce leakage
without filtering the field or changing the physical boundary law.
The returned norms are surface RMS in T/s, not relative errors.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.math import backend_context
from scipy.special import eval_jacobi

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def manufactured_curl_error(grid, basis, source_degrees, *, radius, amplitude):
    """Return zonal curl error, shape (test, source), in T/s.

    Use independent analytic sources, including resolved harmonics.
    Stream the test gradients to avoid a grid-by-degree allocation.
    This diagnostic runs on NumPy; SciPy evaluates the source modes.
    """
    source_degrees = np.asarray(source_degrees)
    curl = np.zeros((basis.coefficient_count, source_degrees.size))
    for first in range(0, grid.size, 256):
        part = slice(first, first + 256)
        points = SphericalGrid(theta=grid.theta[part], phi=0)
        gradient = np.asarray(basis.surface_gradient_array(points, persist=False))[0]
        theta = np.deg2rad(points.theta)[:, None]
        electric_phi = (
            -amplitude
            * (source_degrees + 1)
            / (2 * source_degrees)
            * np.sin(theta)
            * eval_jacobi(source_degrees - 1, 1, 1, np.cos(theta))
        )
        curl -= gradient.T @ (electric_phi * np.asarray(grid.area_weights[part, None])) / radius
    curl *= (2 * basis.n[:, None] + 1) / (4 * np.pi)
    exact = -amplitude / radius * (source_degrees + 1) * (basis.n[:, None] == source_degrees)
    return curl - exact


def main():
    """Write the specified quadrature comparisons to a JSON record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-degree", type=int, default=3072)
    parser.add_argument("--source-degrees", type=int, nargs="+", default=[1, 6144, 12288])
    parser.add_argument("--band-edges", type=int, nargs="+", default=[192, 384, 768, 1536, 3072])
    parser.add_argument("--inner-radius", type=float, default=6.5e6)
    parser.add_argument("--outer-radius", type=float, default=9567149.797516344)
    parser.add_argument("--amplitude", type=float, default=1e-3, help="Electric scale in V/m.")
    parser.add_argument(
        "--rule",
        action="append",
        nargs=3,
        metavar=("COORDINATE", "PANELS", "ORDER"),
        help="Repeat to compare rules; default: cosine/angle, 32/64 panels, order 400.",
    )
    args = parser.parse_args()
    if min(args.source_degrees) < 1:
        parser.error("Source degrees must be positive.")
    if args.band_edges[-1] != args.test_degree or np.any(np.diff([0, *args.band_edges]) <= 0):
        parser.error("Band edges must increase from zero to the test degree.")
    rules = args.rule or [("cosine", 32, 400), ("angle", 32, 400), ("angle", 64, 400)]
    report = {key: value for key, value in vars(args).items() if key not in ("output", "rule")}
    report["units"] = "surface RMS T/s"
    report["sources"] = "E_phi=(amplitude/l)*d_theta P_l(cos(theta)); E_theta=0"
    report["rules"] = []
    with backend_context("numpy"):
        currents = DipoleCurrentBasis(
            2,
            0,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius,
            dipole_moment=-8e15,
        )
        basis = SHBasis(args.test_degree, 0)
        for coordinate, panels, order in rules:
            panels, order = int(panels), int(order)
            start = perf_counter()
            grid = dipole_boundary_grid(
                currents, order, 1, panels=panels, cap_coordinate=coordinate
            )
            error = manufactured_curl_error(
                grid,
                basis,
                args.source_degrees,
                radius=args.inner_radius,
                amplitude=args.amplitude,
            )
            bands = {}
            for low, high in zip([0, *args.band_edges[:-1]], args.band_edges, strict=True):
                keep = (basis.n > low) & (basis.n <= high)
                bands[f"{low + 1}:{high}"] = np.sqrt(
                    np.sum(error[keep] ** 2 / (2 * basis.n[keep, None] + 1), axis=0)
                ).tolist()
            record = dict(
                coordinate=coordinate,
                panels=panels,
                order=order,
                points=grid.size,
                seconds=perf_counter() - start,
                bands=bands,
            )
            report["rules"].append(record)
            print(json.dumps(record), flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
