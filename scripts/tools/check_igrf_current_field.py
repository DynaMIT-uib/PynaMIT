"""Reconstruct nonuniform IGRF currents with the gap SH operators.

This independently audits the next step after check_igrf_currents:
does a solenoidal, zero-normal-trace magnetic reconstruction recover
nonuniform FACs on actual IGRF lines? The two smooth source modes share
alpha between the two legs of every line, so global current balance is
physical, not a mean removed by the projection. Independent caps and
singular sheets are deliberately not part of this reconstruction test.

All tracing and fitting are setup operations. The stored radial-edge
and horizontal-cell coefficient maps act on arbitrary current states
and rates without retracing. This does not solve a loaded time history.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context
from scipy.integrate import solve_ivp
from scipy.optimize import elementwise
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_evolution import (
    MAGNETIC_SCALE_T,
    REFERENCE_RADIUS_M,
    spherical_frame,
)
from scripts.tools.check_igrf_mapping import igrf_snapshot

from pynamit.simulation.electrodynamics.gap_field import (
    gap_current_projection_operators,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)

APEX_SUPPORT_LIMIT = 2.2


def current_profile(apex_radius, longitude):
    """Evaluate the shared compact alpha for both tracing directions."""
    fraction = (np.asarray(apex_radius) - INNER) / (APEX_SUPPORT_LIMIT - INNER)
    profile = 64 * fraction**2 * (1 - fraction) ** 4
    return profile[..., None] * np.stack(
        (1 + 0.25 * np.cos(longitude), np.sin(2 * longitude)), axis=-1
    )


def nonuniform_current(field, position, *, rtol=2e-10, batch_size=128):
    """Return two Cartesian current columns from exact traced labels.

    position is (...,3) in reference radii; output is (...,3,2) in
    B*/(mu0 L). Integrate OUTWARD to Br=0, not toward a dipole apex.
    Both legs receive the same alpha(u,v). The smooth profile vanishes
    at apex radius 2.2; reaching that radius before an apex proves that
    the source is zero. This finite support is the defined test input,
    not an approximation that truncates an unknown nonzero current.
    """
    shape = np.shape(position)[:-1]
    positions = np.asarray(position).reshape(-1, 3)
    B = field(positions)[0]
    amplitudes = np.zeros((positions.shape[0], 2))

    # Trace batches with the same numerical equations. Each tube keeps
    # its own apex; the common ODE error norm is tightened by sqrt(N).
    # Short arclength windows locate first turning points, then remove
    # finished tubes. The window is not a magnetic discretization.
    for first in range(0, len(positions), batch_size):
        indices = np.arange(first, min(first + batch_size, len(positions)))
        x = positions[indices]
        radial = np.sum(B[indices] * x, axis=-1)
        at_apex = radial == 0
        amplitudes[indices[at_apex]] = current_profile(
            np.linalg.norm(x[at_apex], axis=-1), np.arctan2(x[at_apex, 1], x[at_apex, 0])
        )
        indices, x = indices[~at_apex], x[~at_apex]
        direction = np.sign(radial[~at_apex])
        length = 0.0
        while len(indices):
            count = len(indices)

            def rhs(_s, flat, direction=direction):
                value = field(flat.reshape(-1, 3))[0]
                return (
                    direction[:, None] * value / np.linalg.norm(value, axis=1)[:, None]
                ).ravel()

            solution = solve_ivp(
                rhs,
                (length, length + 0.25),
                x.ravel(),
                method="DOP853",
                rtol=rtol / np.sqrt(count),
                atol=rtol / (20 * np.sqrt(count)),
                dense_output=True,
            )
            if not solution.success or length >= 20:
                raise RuntimeError("IGRF source trace did not reach its apex or support limit.")
            end = solution.y[:, -1].reshape(-1, 3)
            turning = direction * np.sum(field(end)[0] * end, axis=-1) <= 0
            selected = np.flatnonzero(turning)
            if len(selected):

                def radial_at(s, selected, curve=solution.sol, count=count, direction=direction):
                    traced = curve(s).reshape(count, 3, -1)
                    points = traced[selected, :, np.arange(len(selected))]
                    return direction[selected] * np.sum(field(points)[0] * points, axis=-1)

                root = elementwise.find_root(
                    radial_at,
                    (np.full(len(selected), length), np.full(len(selected), solution.t[-1])),
                    args=(selected,),
                    tolerances={"xatol": 2e-13},
                )
                if not np.all(root.success):
                    raise RuntimeError("The batch trace did not resolve an individual apex.")
                apex = solution.sol(root.x).reshape(count, 3, -1)[
                    selected, :, np.arange(len(selected))
                ]
                u = np.linalg.norm(apex, axis=-1)
                supported = u < APEX_SUPPORT_LIMIT
                amplitudes[indices[selected[supported]]] = current_profile(
                    u[supported], np.arctan2(apex[supported, 1], apex[supported, 0])
                )
            finished = turning | (np.linalg.norm(end, axis=-1) >= APEX_SUPPORT_LIMIT)
            indices, x, direction = indices[~finished], end[~finished], direction[~finished]
            length = solution.t[-1]
    return (B[..., None] * amplitudes[:, None]).reshape(*shape, 3, 2)


def field_line_current_samples(field, radius, *, order, longitude_count, sheet=False):
    """Sample current and angular measure in traced source coordinates.

    Return positions (point,3), Cartesian current (point,3,2) and
    solid-angle weights (point,). The ordinary source uses its declared
    compact support. Substitution u=r+(u_max-r)*t^2 resolves grazing.
    A sheet is integrated at u=OUTER, without finite-width replacement;
    its delta Jacobian is included in the measure. It is defined below
    the upper sphere, not at its singular trace. Geometry is CPU setup.
    """
    v = np.arange(longitude_count) * 2 * np.pi / longitude_count
    if sheet:
        u = np.full_like(v, OUTER)
        weight = np.full_like(v, 2 * np.pi / longitude_count)
        alpha = np.stack((np.cos(v), np.sin(2 * v)), axis=-1)
    else:
        nodes, weights = roots_legendre(order)
        t, dt = (nodes + 1) / 2, weights / 2
        u = radius + (APEX_SUPPORT_LIMIT - radius) * t**2
        weight = 2 * (APEX_SUPPORT_LIMIT - radius) * t * dt * (2 * np.pi / longitude_count)
        u, v = np.broadcast_arrays(u[:, None], v[None])
        weight = np.broadcast_to(weight[:, None], u.shape).ravel()
        u, v = u.ravel(), v.ravel()
        alpha = current_profile(u, v)
    position, B, area = apex_sphere_samples(field, u, v, radius)
    position, B = position.reshape(-1, 3), B.reshape(-1, 3)
    weight = (area * weight[None]).ravel()
    current = (B.reshape(2, -1, 3)[..., None] * alpha[None, :, None]).reshape(-1, 3, 2)
    return position, current, weight


def field_line_current_coefficients(field, basis, radius, *, order, longitude_count, sheet=False):
    """Integrate full-sphere current moments and signed/unsigned flux.

    The returned (jr,j_cf,j_df) coefficients use B*/(mu0 L). Sheet
    columns are sigma=(cos(v),sin(2v)); volume columns retain the
    declared current_profile on both legs. This is an inner product,
    not a least-squares fit over just the source support.
    """
    position, current, weight = field_line_current_samples(
        field, radius, order=order, longitude_count=longitude_count, sheet=sheet
    )
    grid = SphericalGrid(
        theta=np.rad2deg(np.arccos(position[:, 2] / radius)),
        phi=np.rad2deg(np.arctan2(position[:, 1], position[:, 0])),
    )
    spherical = np.einsum("icp,pcm->ipm", spherical_frame(grid), current)
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))
    rotated = np.stack((-gradient[1], gradient[0]))
    N = np.asarray(basis.n) * (np.asarray(basis.n) + 1)
    norms = 4 * np.pi * np.asarray(basis.scalar_smoothness_operator().diagonal()) ** 2 / N
    radial = Y.T @ (weight[:, None] * spherical[0]) / norms[:, None]
    cf, df = [
        np.einsum("cpk,cpm,p->km", vector, spherical[1:], weight) / (N * norms)[:, None]
        for vector in (gradient, rotated)
    ]
    signed = weight @ spherical[0]
    unsigned = weight @ abs(spherical[0])
    return np.stack((radial, cf, df)), signed / unsigned


def reconstruct_current(
    field, degree, cells, *, sampling_degree, rtol=2e-10, field_line_quadrature=None
):
    """Prepare compact magnetic maps and retain source-flux errors."""
    basis = SHBasis(degree, degree, legendre_method="scipy")
    grid = gauss_legendre_grid(sampling_degree)
    frame = spherical_frame(grid)
    transform = SphericalTransform(basis, grid, area_weighted=True)
    edges = REFERENCE_RADIUS_M * np.linspace(INNER, OUTER, cells + 1)
    source_checks = []

    if field_line_quadrature is not None:
        projected = []
        for radii, component in ((edges, 0), ((edges[:-1] + edges[1:]) / 2, 2)):
            rows = []
            for radius in radii:
                coefficients, balance = field_line_current_coefficients(
                    field, basis, radius / REFERENCE_RADIUS_M, **field_line_quadrature
                )
                rows.append(
                    MAGNETIC_SCALE_T / (MU0 * REFERENCE_RADIUS_M) * coefficients[component]
                )
                source_checks.append(dict(radius_m=radius, relative_net_current=balance.tolist()))
                print(f"Source sphere {len(source_checks)}/{2 * cells + 1}", flush=True)
            projected.append(as_linear_map(np.stack(rows), input_shape=(2,)))
        return dict(
            basis=basis,
            radial=projected[0],
            horizontal=projected[1],
            edges=edges,
            source_checks=source_checks,
        )

    def current_at_radius(radius):
        position = radius / REFERENCE_RADIUS_M * frame[0].T
        current = nonuniform_current(field, position, rtol=rtol)
        current = np.einsum("icp,pcm->ipm", frame, current)
        signed = np.asarray(grid.area_weights) @ current[0]
        unsigned = np.asarray(grid.area_weights) @ abs(current[0])
        source_checks.append(
            dict(radius_m=radius, relative_net_current=(signed / unsigned).tolist())
        )
        print(
            f"Source sphere {len(source_checks)}/{2 * cells + 1}: r/L={radius / REFERENCE_RADIUS_M:.5f}",
            flush=True,
        )
        return as_linear_map(
            MAGNETIC_SCALE_T / (MU0 * REFERENCE_RADIUS_M) * current, input_shape=(2,)
        )

    radial, horizontal = gap_current_projection_operators(
        current_at_radius, transform, shell_edges=edges
    )
    return dict(
        basis=basis, radial=radial, horizontal=horizontal, edges=edges, source_checks=source_checks
    )


def cell_field(reconstruction, grid, radius):
    """Evaluate spherical tesla using the existing radial-cell kernels.

    Radius is in reference radii; both current sectors use the same
    magnetic reconstruction and boundary conditions.
    """
    solid = SolidHarmonicOperators(reconstruction["basis"])
    toroidal = gap_radial_current_field_operator(
        solid, grid, radius * REFERENCE_RADIUS_M, reconstruction["edges"]
    )
    poloidal = gap_shell_current_field_operator(
        solid, grid, radius * REFERENCE_RADIUS_M, reconstruction["edges"]
    )
    field = toroidal(reconstruction["radial"].to_array()) + poloidal(
        reconstruction["horizontal"].to_array()
    )
    return np.asarray(field)


def reconstruction_checks(field, spherical_field, *, probe_positions=None):
    """Differentiate reconstructed B at independent off-grid points.

    spherical_field(grid,radius) returns (r,theta,phi) tesla, with
    radius in reference radii. The same checks audit both radial-cell
    and continuous reconstructions against independently traced j.
    """

    def cartesian_field(position):
        radius = np.linalg.norm(position, axis=1)
        grid = SphericalGrid(
            theta=np.rad2deg(np.arccos(position[:, 2] / radius)),
            phi=np.rad2deg(np.arctan2(position[:, 1], position[:, 0])),
        )
        return np.einsum("icp,ipm->pcm", spherical_frame(grid), spherical_field(grid, radius))

    if probe_positions is None:
        grid = SphericalGrid(theta=[36, 54, 73, 96, 114, 139], phi=[19, 78, 147, 206, 267, 333])
        radii = INNER + (OUTER - INNER) * np.array([0.13, 0.29, 0.43, 0.61, 0.77, 0.91])
        position = radii[:, None] * spherical_frame(grid)[0].T
    else:
        position = np.asarray(probe_positions)
        radii = np.linalg.norm(position, axis=1)
        grid = SphericalGrid(
            theta=np.rad2deg(np.arccos(position[:, 2] / radii)),
            phi=np.rad2deg(np.arctan2(position[:, 1], position[:, 0])),
        )
    expected = MAGNETIC_SCALE_T / REFERENCE_RADIUS_M * nonuniform_current(field, position)
    derivative_checks = []
    for step in (2e-4, 1e-4):
        derivatives = []
        for offset in np.eye(3) * step:
            minus2, minus, plus, plus2 = [
                cartesian_field(position + k * offset) for k in (-2, -1, 1, 2)
            ]
            derivatives.append(
                (minus2 - 8 * minus + 8 * plus - plus2) / (12 * step * REFERENCE_RADIUS_M)
            )
        dx, dy, dz = derivatives
        curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
        divergence = dx[:, 0] + dy[:, 1] + dz[:, 2]
        derivative_checks.append(
            dict(
                step_reference_radii=step,
                ampere_relative_error=(
                    np.linalg.norm(curl - expected, axis=(0, 1))
                    / np.linalg.norm(expected, axis=(0, 1))
                ).tolist(),
                divergence_relative_error=(
                    np.linalg.norm(divergence, axis=0) / np.linalg.norm(expected, axis=(0, 1))
                ).tolist(),
                curl_T_per_m=curl.tolist(),
                expected_mu0_current_T_per_m=expected.tolist(),
            )
        )
    traces = []
    for radius in (INNER, OUTER):
        # Use the exact sphere radius, not a norm-roundtripped radius
        # that can fall just outside the closed reconstruction domain.
        b = spherical_field(grid, radius)
        traces.append(float(np.linalg.norm(b[0]) / np.linalg.norm(b)))
    return dict(
        derivative_checks=derivative_checks,
        boundary_normal_relative_errors=traces,
        probe_positions_reference_radii=position.tolist(),
        field_T=cartesian_field(position).tolist(),
    )


def main():
    """Record refinement without relabelling it full validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--degrees", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--cells", type=int, default=4)
    parser.add_argument("--sampling-degree", type=int, default=16)
    parser.add_argument("--projection", choices=("spherical", "field-line"), default="spherical")
    parser.add_argument("--quadrature-order", type=int, default=20)
    parser.add_argument("--longitudes", type=int, default=64)
    parser.add_argument(
        "--replay", type=Path, help="Replay the saved source projection without tracing."
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    records = []
    paths = [
        Path(__file__),
        Path("scripts/tools/check_igrf_currents.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
        Path("src/pynamit/simulation/electrodynamics/gap_field.py"),
    ]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with backend_context("numpy"):
        field = igrf_snapshot()
        start = time.perf_counter()
        source_path = args.replay or args.output.with_suffix(".npz")
        if args.replay:
            with np.load(source_path, allow_pickle=False) as saved:
                metadata = json.loads(str(saved["metadata"]))
                basis = SHBasis(metadata["degree"], metadata["degree"], legendre_method="scipy")
                reconstruction = dict(
                    basis=basis,
                    edges=saved["edges"],
                    radial=as_linear_map(saved["radial"], input_shape=(2,)),
                    horizontal=as_linear_map(saved["horizontal"], input_shape=(2,)),
                    source_checks=metadata["source_checks"],
                )
            if max(args.degrees) > metadata["degree"]:
                parser.error("Replay cannot increase the stored magnetic bandlimit.")
        else:
            if source_path.exists():
                parser.error("Sources already exist; use --replay or a new output path.")
            reconstruction = reconstruct_current(
                field,
                max(args.degrees),
                args.cells,
                sampling_degree=args.sampling_degree,
                field_line_quadrature=(
                    dict(order=args.quadrature_order, longitude_count=args.longitudes)
                    if args.projection == "field-line"
                    else None
                ),
            )
            metadata = dict(
                degree=max(args.degrees),
                cells=args.cells,
                sampling_degree=args.sampling_degree,
                trace_rtol=2e-10,
                projection=args.projection,
                quadrature_order=args.quadrature_order
                if args.projection == "field-line"
                else None,
                longitude_count=args.longitudes if args.projection == "field-line" else None,
                source_checks=reconstruction["source_checks"],
                source_sha256=hashes,
            )
            # Preserve expensive geometry BEFORE diagnostics. A failed
            # check can be repaired/replayed without retracing sources.
            with source_path.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    edges=reconstruction["edges"],
                    radial=reconstruction["radial"].to_array(),
                    horizontal=reconstruction["horizontal"].to_array(),
                    metadata=json.dumps(metadata),
                )
        setup_seconds = time.perf_counter() - start
        for degree in args.degrees:
            start = time.perf_counter()
            # GL orthogonality makes lower-degree columns a restriction
            # of the same fitted current. Do not repeat the IGRF traces
            # or change the source quadrature while varying bandlimit.
            keep = np.flatnonzero(np.asarray(reconstruction["basis"].n) <= degree)
            reduced = dict(
                reconstruction,
                basis=SHBasis(degree, degree, legendre_method="scipy"),
                radial=as_linear_map(
                    reconstruction["radial"].to_array()[:, keep], input_shape=(2,)
                ),
                horizontal=as_linear_map(
                    reconstruction["horizontal"].to_array()[:, keep], input_shape=(2,)
                ),
            )
            record = dict(
                degree=degree,
                cells=metadata["cells"],
                sampling_degree=metadata["sampling_degree"],
                source_checks=reconstruction["source_checks"],
                **reconstruction_checks(
                    field, lambda grid, radius, reduced=reduced: cell_field(reduced, grid, radius)
                ),
            )
            record["elapsed_seconds"] = time.perf_counter() - start
            records.append(record)
            print(
                json.dumps(
                    dict(
                        degree=degree,
                        elapsed_seconds=record["elapsed_seconds"],
                        ampere_errors=record["derivative_checks"][-1]["ampere_relative_error"],
                    )
                ),
                flush=True,
            )
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope="Two nonuniform globally balanced IGRF volume-current modes; no sheet or loaded evolution",
        command=sys.argv,
        cases=records,
        setup_seconds=setup_seconds,
        source_projection=str(source_path),
        source_projection_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        source_sha256=hashes,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
