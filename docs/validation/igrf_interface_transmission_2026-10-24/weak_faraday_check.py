"""Compare local weak and strong Faraday on the SAME represented field.

For a compact scalar test eta on one ionospheric chart,
integral (n cross grad eta).E dS = -integral eta curl_S(E) dS.
The left side differentiates only the known test. The right side uses
independent fourth-order differences of the physical electric field.
Agreement with a NONZERO value identifies a residual visible to new
weak tests, not an omitted term in integration by parts. Agreement is
not convergence of the solved representation. These windows do not
cross the footprint: no interface jump is silently dropped.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from patch_grid import patch_area, surface_coordinates
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady


def test_function(u, v, bounds):
    """Compact C1 scalar bump and its two coordinate derivatives."""
    u0, u1, v0, v1 = bounds
    a, b = np.pi * (u - u0) / (u1 - u0), np.pi * (v - v0) / (v1 - v0)
    eta = np.sin(a) ** 2 * np.sin(b) ** 2
    du = np.pi / (u1 - u0) * np.sin(2 * a) * np.sin(b) ** 2
    dv = np.pi / (v1 - v0) * np.sin(2 * b) * np.sin(a) ** 2
    return eta, du, dv


def weak_and_strong(u, v, xu, xv, weights, electric, electric_u, electric_v, bounds):
    """Calculate both integrals with the same chart orientation."""
    eta, eta_u, eta_v = test_function(u, v, bounds)
    Eu, Ev = np.einsum("pc,pc->p", electric, xu), np.einsum("pc,pc->p", electric, xv)
    curl_density = np.einsum("pc,pc->p", electric_u, xv) - np.einsum("pc,pc->p", electric_v, xu)
    weak = weights @ (eta_u * Ev - eta_v * Eu)
    strong = weights @ (eta * curl_density)
    scale = weights @ (abs(eta_u * Ev) + abs(eta_v * Eu))
    return dict(
        weak_work=float(weak),
        weighted_curl=float(strong),
        identity_defect=float(weak + strong),
        absolute_work_scale=float(scale),
        normalized_weak_work=float(weak / scale) if scale else None,
        normalized_identity_defect=float((weak + strong) / scale) if scale else None,
    )


def check(h, geometry, *, offsets, longitude, leg, order, source_order, step):
    """Evaluate independent nodes without changing the solution."""
    if offsets[0] * offsets[1] <= 0:
        raise ValueError("This test requires a one-sided footprint window.")
    u0, u1 = OUTER + np.asarray(offsets)
    width = np.pi / int(h["trial_lower_interface_longitude_degree"])
    v0, v1 = longitude - width / 2, longitude + width / 2
    intervals = int(h["trial_lower_interface_intervals"])
    knots = (np.arange(1, intervals) / intervals,) * 2
    table, areas = patch_area(geometry, leg, (u0, u1), (v0, v1), knots, order=order)
    angle, v = table["labels"][:, :2].T
    u = np.where(
        table["region"] == 0,
        INNER + (OUTER - INNER) * np.sin(angle) ** 2,
        OUTER / np.cos(angle) ** 2,
    )
    _, xu, xv = surface_coordinates(geometry, leg, u, v)
    weights = np.linalg.norm(areas, axis=1) / np.linalg.norm(np.cross(xu, xv), axis=1)
    # Small stencils must remain on the same side and inside the window.
    hu = np.minimum(step * (u1 - u0), np.minimum(u - u0, u1 - u) / 4)
    hv = np.full_like(v, step * (v1 - v0))
    stencil = np.vstack((np.zeros(2), [k * e for e in np.eye(2) for k in (-2, -1, 1, 2)]))
    sample_u = u[:, None] + hu[:, None] * stencil[None, :, 0]
    sample_v = v[:, None] + hv[:, None] * stencil[None, :, 1]
    samples = surface_coordinates(geometry, leg, sample_u, sample_v)[0]
    E = boundary_values(
        h,
        geometry,
        igrf_snapshot(),
        samples,
        lower=True,
        source_order=source_order,
        cap_m=int(h["cap_longitude_degree"]),
    )[1]
    E = E.reshape(len(u), 9, 3)
    Eu = np.einsum("k,pkc->pc", [1, -8, 8, -1], E[:, 1:5]) / (12 * hu[:, None])
    Ev = np.einsum("k,pkc->pc", [1, -8, 8, -1], E[:, 5:9]) / (12 * hv[:, None])
    return dict(
        offsets=list(offsets),
        longitude=longitude,
        leg=leg,
        order=order,
        source_order=source_order,
        step_fraction=step,
        **weak_and_strong(u, v, xu, xv, weights, E[:, 0], Eu, Ev, (u0, u1, v0, v1)),
    )


def main():
    """Save a same-state weak/strong comparison with its inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--offsets", type=float, nargs=2, default=[-0.003, -0.0003])
    parser.add_argument("--longitude", type=float, default=0.7)
    parser.add_argument("--leg", type=int, choices=[0, 1], default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing evidence; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    started = perf_counter()
    rows = []
    for order in args.orders:
        row = check(
            h,
            geometry,
            offsets=args.offsets,
            longitude=args.longitude,
            leg=args.leg,
            order=order,
            source_order=args.source_order,
            step=1e-3,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    paths = [
        Path(__file__),
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__).with_name("patch_grid.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                steady_sha256=parent["sha256"],
                rows=rows,
                seconds=perf_counter() - started,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
