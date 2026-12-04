"""Test a frozen steady magnetic solution with additional closed FACs.

For a conserved closed-tube current, -Delta_S psi = j_r and
K_test = grad_S psi. Its upper load is zero in the chosen boundary
coordinates. Hence steady closure requires integral K_test.E_I = 0.
Compute this work from independently integrated harmonic moments,
not the rows of the solved matrix. Compact interior FAC profiles add
tests outside the retained polynomial space without new sheet sources.

The harmonic cutoff approximates the TEST current, not the saved
electric field or physical source. Alternatively --direct evaluates
the same currents with the complete surface Green kernel, without a
harmonic cutoff. Refine source and boundary-work quadratures separately.
Neither route changes the state or certifies dynamics, interfaces or
full validity. The complete test Gram also measures the worst work
over their span, rather than only inspecting each column separately.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from experiments.igrf.scalar_sources import lower_scalar_source, read_lower_scalar_sources
from kompe import SHBasis
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    curl_free_sheet_kernel,
    endpoint_panels,
    endpoint_rule,
    endpoint_sources,
)
from scripts.tools.check_igrf_boundary_work import interpolate_lower_potential_gradient
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    spherical_arrays,
)

PROFILE_BOUNDS = np.array([[0.2, 0.65], [0.65, 1.1], [1.1, 1.5]])


def closed_test_profiles(a, v):
    """Two retained and three compact C2 FAC profiles, each at m=0,1."""
    radial = np.column_stack((np.ones(len(a)), 2 * np.sin(a) ** 2 - 1))
    local = (2 * a[:, None] - PROFILE_BOUNDS.sum(axis=1)) / np.diff(PROFILE_BOUNDS, axis=1).ravel()
    radial = np.column_stack((radial, np.maximum(1 - local**2, 0) ** 3))
    fourier = np.column_stack((np.ones(len(v)), np.cos(v), np.sin(v)))
    return (radial[:, :, None] * fourier[:, None]).reshape(len(a), -1)


def closed_test_moments(geometry, basis, *, order, longitudes):
    """Endpoint flux moments for two retained and three local profiles.

    Each radial profile has longitude modes 1, cos(v), sin(v).
    P0/P1 are controls; the C2 compact polynomials are independent
    of the retained global polynomial current space. The same signed
    flux reaches both endpoints, so there is exactly zero net current.
    """
    edges = np.unique(np.r_[0, PROFILE_BOUNDS.ravel(), np.pi / 2])
    z, w = roots_legendre(order)
    angle = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z) / 2
    weights = (np.diff(edges)[:, None] * w / 2).ravel()
    a, v = np.broadcast_arrays(
        angle.ravel()[:, None], np.arange(longitudes) * 2 * np.pi / longitudes
    )
    a, v = a.ravel(), v.ravel()
    weights = np.repeat(weights, longitudes) * 2 * np.pi / longitudes
    profiles = closed_test_profiles(a, v)
    points, flux = endpoint_sources(
        geometry, a, v, radial_degree=0, longitude_degree=0, cap_profile="bounded"
    )
    moments = np.zeros((basis.coefficient_count, profiles.shape[1]))
    for start in range(0, len(a), 256):
        part = slice(start, start + 256)
        for leg in (0, 1):
            Y = spherical_arrays(points[part, leg], basis, include_gradient=False)[2]
            moments += Y.T @ (weights[part, None] * flux[part, leg] * profiles[part])
    return moments


def closed_test_current(geometry, points, *, angle, longitude, order):
    """Integrate the untruncated CF test currents at shared tube labels.

    Both signed endpoints contribute. Split at every compact-profile
    join and use the physical-distance Duffy rule at the observation.
    A cap observation lies outside the closed source region: grade its
    last panel to the actual footprint separation, without shifting a
    source, clipping a field, or adding a radial conducting segment.
    """
    edges = np.unique(np.r_[0, PROFILE_BOUNDS.ravel(), np.pi / 2])
    near_breakpoints = ()
    if angle == np.pi / 2:
        footprint = endpoint_sources(
            geometry,
            [angle],
            [longitude],
            radial_degree=0,
            longitude_degree=0,
            cap_profile="bounded",
        )[0][0]
        separation = np.min(np.linalg.norm(points[:, None] - footprint[None], axis=-1)) / INNER
        near_breakpoints = endpoint_panels(edges[-2:], cap=False, separation=separation)
    labels, weights = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        q, w = endpoint_rule(
            np.clip(angle, lo, hi),
            longitude,
            order=order,
            normal_coordinate="sin",
            angle_bounds=(lo, hi),
            # Grade the vertex triangles only. Distant rectangles stay
            # smooth as the probe approaches the footprint; do not
            # repeat them on every tiny transverse strip.
            angle_breakpoints=near_breakpoints if hi == np.pi / 2 else (),
        )
        labels.append(q)
        weights.append(w)
    q, weights = np.concatenate(labels), np.concatenate(weights)
    positions, flux = endpoint_sources(
        geometry, q[:, 0], q[:, 1], radial_degree=0, longitude_degree=0, cap_profile="bounded"
    )
    profiles = closed_test_profiles(q[:, 0], q[:, 1])
    result = np.empty((len(points), 3, profiles.shape[1]))
    for start in range(0, len(points), 32):
        part = points[start : start + 32]
        kernel = curl_free_sheet_kernel(part, positions.reshape(-1, 3), radius=INNER)
        kernel = kernel.reshape(len(part), -1, 2, 3)
        result[start : start + len(part)] = np.einsum(
            "pqlc,ql,qk,q->pck", kernel, flux[..., 0], profiles, weights, optimize=True
        )
    return result


def current_work_residual(work, gram, electric_norm2):
    """Work in individual test norms and in their full L2 test space.

    The dual norm is ||projection_span(K_tests) E|| / ||E_t||.
    Scale coordinates to unit current norm before the positive solve;
    do not discard nearly overlapping tests or regularize this metric.
    This is one finite test space, not a bound on every missing mode.
    """
    current_norm = np.sqrt(np.diag(gram))
    scaled = gram / np.outer(current_norm, current_norm)
    norm = current_norm * np.sqrt(electric_norm2)
    residual = work / norm
    return dict(
        work=work.tolist(),
        current_times_electric_norm=norm.tolist(),
        relative_work=residual.tolist(),
        normalized_current_gram=scaled.tolist(),
        relative_test_space_dual_norm=float(
            np.sqrt(residual @ solve(scaled, residual, assume_a="pos"))
        ),
    )


def main():
    """Measure additional current-test work on a frozen steady state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    representation = parser.add_mutually_exclusive_group(required=True)
    representation.add_argument("--degrees", type=int, nargs="+")
    representation.add_argument("--direct", action="store_true")
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--source-orders", type=int, nargs="+", required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a steady-work check.")
    started = time.monotonic()
    report_path = args.history.with_suffix(".json")
    report = json.loads(report_path.read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("Changed source preparation.")
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady configuration.")
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    if (
        hashlib.sha256(geometry_path.read_bytes()).hexdigest()
        != steady["provenance"][str(geometry_path)]
    ):
        parser.error("Changed geometry.")
    paths = [
        args.history,
        report_path,
        steady_path,
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("conforming_sources.py"),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(args.history) as data:
        h = {
            k: data[k]
            for k in data.files
            if k.startswith("trial_") or k in ("D", "f", "coordinates")
        }
        h.update(read_lower_scalar_sources(data))
    if "lower_current_values" not in h:
        parser.error("This check requires the conforming scalar-current representation.")
    trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    state = solve(h["D"], -h["f"])
    # Contract before interpolation, retaining the same scalar, slopes
    # and interface traces as the frozen steady solution.
    cf, grid, cf_options = lower_scalar_source(
        h, None, kind="current", amplitudes=state[first:, None]
    )
    chi, _, chi_options = lower_scalar_source(
        h, None, amplitudes=state[first : first + h["coordinates"].shape[1], None]
    )
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
        endpoint = dict(
            region="closed",
            radius=INNER,
            orders=data["closed_orders"],
            coefficients=data["closed_inner"],
        )
    moments = {}
    if not args.direct:
        basis = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
        ell = np.asarray(basis.n)
        gradient_norm = ell * (ell + 1) * 4 * np.pi / (2 * ell + 1)
        for order in args.source_orders:
            moments[order] = closed_test_moments(
                endpoint, basis, order=order, longitudes=args.longitudes
            )
            print("Integrated closed test flux", order, flush=True)
    field, rows = igrf_snapshot(), []
    for order in args.orders:
        rule = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=h["lower_source_breakpoints"],
        )
        electric = np.empty_like(rule["points"])
        if not args.direct:
            electric_moments = np.zeros(len(ell))
        electric_norm2 = 0.0
        for start in range(0, len(rule["points"]), 256):
            table = {k: v[start : start + 256] for k, v in rule.items()}
            jac = lower_surface_jacobian(geometry, table)
            K = interpolate_lower_potential_gradient(cf, grid, table, jac, **cf_options)
            gradient = interpolate_lower_potential_gradient(chi, grid, table, jac, **chi_options)
            n = table["points"] / INNER
            K += np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
            K += potential_boundary_modes(
                trial,
                geometry,
                table,
                trial["projection"],
                lower=True,
                amplitudes=state[:lc, None],
            )
            E = boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
            electric[start : start + len(E)] = E
            if not args.direct:
                G = spherical_arrays(table["points"], basis)[3] / INNER
                electric_moments += np.einsum("pci,pc,p->i", G, E, table["weights"], optimize=True)
            Et = E - n * np.einsum("pc,pc->p", n, E)[:, None]
            electric_norm2 += np.einsum("pc,pc,p->", Et, Et, table["weights"])
            if start % 8192 == 0:
                print(
                    "Integrated electric work", order, start, "/", len(rule["points"]), flush=True
                )
        if args.direct:
            labels, membership = np.unique(
                np.column_stack(
                    (
                        rule["region"],
                        np.where(rule["region"] == 0, rule["labels"][:, 0], np.pi / 2),
                        rule["labels"][:, 1],
                    )
                ),
                axis=0,
                return_inverse=True,
            )
            for source_order in args.source_orders:
                work, gram = np.zeros(15), np.zeros((15, 15))
                for index, (region, angle, longitude) in enumerate(labels):
                    selected = membership == index
                    K = closed_test_current(
                        endpoint,
                        rule["points"][selected],
                        angle=angle if region == 0 else np.pi / 2,
                        longitude=longitude,
                        order=source_order,
                    )
                    work += np.einsum(
                        "pck,pc,p->k", K, electric[selected], rule["weights"][selected]
                    )
                    gram += np.einsum("pci,pcj,p->ij", K, K, rule["weights"][selected])
                    if index % 128 == 0:
                        print(
                            "Integrated Green tests",
                            source_order,
                            index,
                            "/",
                            len(labels),
                            flush=True,
                        )
                rows.append(
                    dict(
                        order=order,
                        source_order=source_order,
                        degree=None,
                        **current_work_residual(work, gram, electric_norm2),
                    )
                )
        for source_order, flux in moments.items():
            for degree in args.degrees:
                selected = ell <= degree
                # -Delta psi=j_r cancels the physical radius factors.
                psi = flux[selected] / gradient_norm[selected, None]
                work = psi.T @ electric_moments[selected]
                gram = psi.T @ (gradient_norm[selected, None] * psi)
                rows.append(
                    dict(
                        order=order,
                        source_order=source_order,
                        degree=degree,
                        **current_work_residual(work, gram, electric_norm2),
                    )
                )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                source_sha256=digest,
                dynamic_validation=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                tests=[
                    f"{profile}:{mode}"
                    for profile in (
                        "P0",
                        "P1",
                        "angle_0.2_0.65",
                        "angle_0.65_1.1",
                        "angle_1.1_1.5",
                    )
                    for mode in ("constant", "cos1", "sin1")
                ],
                relative_steady_algebraic_residual=float(
                    np.linalg.norm(h["D"] @ state + h["f"]) / np.linalg.norm(h["f"])
                ),
                checks=rows,
                provenance=provenance,
                elapsed_seconds=time.monotonic() - started,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            [
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("work", "current_times_electric_norm", "normalized_current_gram")
                }
                for row in rows
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
