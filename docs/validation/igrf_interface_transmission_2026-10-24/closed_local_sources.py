"""Prepare curl-free sheet currents for closed FAC trial spaces.

Both contain the six global Legendre degrees 0--5. One adds P6,P7;
the other adds two C2 cubic hinges on the outer half and quarter of
the closed apex interval. The same alpha drives the two conjugate
endpoints, with opposite radial fluxes. Solve -Delta_S psi=jr for
their curl-free sheet currents. Alternatively select explicit Legendre
degrees for a nested global refinement. This inverse is prepared once;
the physical FACs are unchanged by its numerical resolution.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import (
    CHARTS,
    chart_geometry_rows,
    dual_vectors,
    fourier,
    meridian,
    splines,
    surface_poisson,
)
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.linalg import solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    curl_free_sheet_kernel,
    current_flux_density,
    endpoint_rule,
    endpoint_sources,
)
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import INNER, OUTER

KNOTS = np.array([0.5, 0.75])


def hinges(t):
    """Compact additions in normalized apex radius, not altitude."""
    return (np.maximum(np.asarray(t)[..., None] - KNOTS, 0) / (1 - KNOTS)) ** 3


def hinge_coordinates():
    """Condition the new columns without altering their span.

    Remove only their components in the retained P0--P5 space and
    orthonormalize the two remainders. Split Gauss integration is
    exact for these piecewise polynomials. No SVD or cutoff is used.
    """
    z, w = roots_legendre(8)
    edges = np.r_[0, KNOTS, 1]
    t = ((edges[1:] + edges[:-1])[:, None] / 2 + np.diff(edges)[:, None] * z / 2).ravel()
    weights = (np.diff(edges)[:, None] * w / 2).ravel()
    P = legvander(2 * t - 1, 5)
    projection = (2 * np.arange(6) + 1)[:, None] * (P.T @ (weights[:, None] * hinges(t)))
    rest = hinges(t) - P @ projection
    L = np.linalg.cholesky(rest.T @ (weights[:, None] * rest))
    return projection, solve_triangular(L.T, np.eye(2), lower=False)


def radial_shapes(t, coordinates):
    """P6, P7 and the two conditionally independent local additions."""
    projection, scale = coordinates
    P = legvander(2 * np.atleast_1d(t) - 1, 7)
    return np.column_stack((P[:, 6:8], (hinges(np.atleast_1d(t)) - P[:, :6] @ projection) @ scale))


def labels_fourier(v, m):
    """Physical FAC ordering: 1, cos(v), sin(v), cos(2v), ..."""
    phase = v[:, None] * np.arange(1, m + 1)
    return np.column_stack(
        (np.ones(len(v)), np.stack((np.cos(phase), np.sin(phase)), axis=-1).reshape(len(v), 2 * m))
    )


def flux_samples(geometry, intervals, nv, order, current_m, *, degrees=None):
    """Weak normal flux on both legs, without division by B_r.

    Select Legendre degrees explicitly, or use the equal-size P6/P7
    and local-hinge comparison. Every shape drives both endpoints
    with equal and opposite flux; no compensating polar current.
    """
    z, w = roots_legendre(order)
    v = np.arange(nv) * 2 * np.pi / nv
    angular = labels_fourier(v, current_m)
    coordinates = hinge_coordinates() if degrees is None else None
    count = 4 if degrees is None else len(degrees)
    for region, leg in CHARTS:
        edges = np.unique(splines(intervals).t)
        if region == "closed" and degrees is None:
            edges = np.union1d(edges, meridian(np.arcsin(np.sqrt(KNOTS)), region)[0])
        half = np.diff(edges) / 2
        q = ((edges[1:] + edges[:-1])[:, None] / 2 + half[:, None] * z).ravel()
        dq = (half[:, None] * w).ravel()
        angle = (
            np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q * q)))
            if region == "closed"
            else 2 * np.arcsin(np.sqrt(q / 2))
        )
        if region == "closed":
            aa, vv = np.broadcast_arrays(angle[:, None], v)
            flux = current_flux_density(
                geometry[region]["boundaries"][INNER],
                aa,
                vv,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="bounded",
            )
            measure = (
                flux.reshape(aa.shape)
                * (1 - 2 * leg)
                * (dq / meridian(angle, region)[1])[:, None]
                * 2
                * np.pi
                / nv
            )
            t = np.sin(angle) ** 2
            shapes = (
                radial_shapes(t, coordinates)
                if degrees is None
                else legvander(2 * t - 1, max(degrees))[:, degrees]
            )
        zero = np.zeros((nv, count * angular.shape[1]))
        for i, dual, n, W in chart_geometry_rows(geometry, region, leg, angle, dq, v):
            load = (
                (
                    measure[i, :, None, None] * shapes[i, None, :, None] * angular[:, None, :]
                ).reshape(nv, -1)
                if region == "closed"
                else zero
            )
            yield (region, leg), q[i], dual, n, W, load


def sheet_gradients(coeff, rule, table):
    """Synthesize grad_S psi on work or independent probe nodes."""
    intervals, m = rule[:2]
    basis = splines(intervals)
    count = len(basis.c)
    result = np.empty((len(table["points"]), 3, coeff.shape[-1]))
    for patch, (region, leg) in enumerate(CHARTS):
        sel = (table["region"] == (region == "cap")) & (table["leg"] == leg)
        if not sel.any():
            continue
        a, v = table["labels"][sel, :2].T
        q, dq = meridian(a, region)
        C = coeff[patch * (count - 1) : patch * (count - 1) + count]
        if patch < 2:
            C = C[::-1]
        V, Vv = fourier(v, m)
        if np.all(v == v[0]):
            grad_a = (basis(q, nu=1) @ np.einsum("m,imf->if", V[0], C)) * dq[:, None]
            grad_v = basis(q) @ np.einsum("m,imf->if", Vv[0], C)
        else:
            grad_a = np.einsum("pi,pm,imf->pf", basis(q, nu=1), V, C, optimize=True) * dq[:, None]
            grad_v = np.einsum("pi,pm,imf->pf", basis(q), Vv, C, optimize=True)
        dual, _ = dual_vectors(table["surface_jacobian"][sel])
        result[sel] = dual[:, 0, :, None] * grad_a[:, None] + dual[:, 1, :, None] * grad_v[:, None]
    return result


def direct_closed_gradients(geometry, table, order, current_m, *, degrees=None):
    """Independent Green integral at interior closed probes."""
    boundary = geometry["closed"]["boundaries"][INNER]
    coordinates = hinge_coordinates() if degrees is None else None
    values = []
    for point, label in zip(table["points"], table["labels"], strict=True):
        a, v = label[:2]
        # Split the physical source domain at both knots. Grading only
        # the singular triangle would leave far rectangles unsplit.
        edges = (
            np.r_[0, np.arcsin(np.sqrt(KNOTS)), np.pi / 2] if degrees is None else [0, np.pi / 2]
        )
        panels = [
            endpoint_rule(
                np.clip(a, lo, hi), v, order=order, normal_coordinate="sin", angle_bounds=(lo, hi)
            )
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        a_src, v_src = np.concatenate([x for x, _ in panels]).T
        w = np.concatenate([weight for _, weight in panels])
        x, flux = endpoint_sources(
            boundary,
            a_src,
            v_src,
            radial_degree=0,
            longitude_degree=current_m,
            cap_profile="bounded",
        )
        kernel = curl_free_sheet_kernel(point, x.reshape(-1, 3)).reshape(-1, 2, 3)
        t = np.sin(a_src) ** 2
        shapes = (
            radial_shapes(t, coordinates)
            if degrees is None
            else legvander(2 * t - 1, max(degrees))[:, degrees]
        )
        K = np.einsum("nlc,nlk,nh,n->chk", kernel, flux, shapes, w, optimize=True)
        values.append(K.reshape(3, -1))
    return np.stack(values)


def main():
    """Prepare both branches of the equal-dimensional comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--rule", nargs=4, type=int, required=True)
    parser.add_argument("--current-m", type=int, default=28)
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        help="Global Legendre degrees instead of the local comparison.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve previous sources; use a fresh path.")
    g = load_tube_geometry(args.geometry)
    k, m, nv, order = args.rule
    if nv <= 2 * m or m < args.current_m:
        parser.error("Resolve the Poisson and current Fourier spaces.")
    if args.degrees is not None and (
        min(args.degrees) < 0 or args.degrees != sorted(set(args.degrees))
    ):
        parser.error("Select distinct, increasing, nonnegative Legendre degrees.")
    C = surface_poisson(
        flux_samples(g, k, nv, order, args.current_m, degrees=args.degrees),
        k,
        m,
        nv,
        source="current_flux",
    )
    np.savez_compressed(args.output, coeff=C)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                geometry=str(args.geometry),
                geometry_sha256=digest(args.geometry),
                rule=args.rule,
                current_m=args.current_m,
                degrees=args.degrees,
                sha256=digest(args.output),
                executed_source=Path(__file__).read_text(),
                poisson_source=Path(surface_poisson.__code__.co_filename).read_text(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Prepared source potentials", args.output, flush=True)


if __name__ == "__main__":
    main()
