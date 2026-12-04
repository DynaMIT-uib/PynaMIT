"""Manufactured induction in a degree-13 IGRF background.

This CPU audit has four magnetic coordinates: three infinitesimal rigid
rotations of IGRF and one constant-alpha current. With B0=-grad(V),

    E_k = -(e_k cross x) cross B0,
    b_k = e_k cross B0 - ((e_k cross x).grad) B0,
    b_J = sum(x cross B_n/n) / L,

where L=6371.2 km and b_J has the same units as B0. Thus curl(E_k)=-b_k,
E_k.B0=0, curl(b_k)=0, div(b_k)=div(b_J)=0 and curl(b_J)=B0/L.
For state coordinates (rotation_x,rotation_y,rotation_z,beta),
the current is j=beta*B0/(mu0*L). It is retained, not eliminated.

The manufactured history varies all three rotation coordinates, with a
nonzero but CONSTANT beta. Analytic boundary fields prescribe the sheet
forcing E_I-RK and upper drive E_M-Zg. No computed ODE rate is used to
define these drives. Both normal magnetic traces evolve. The field below
the sheet is the regular potential continuation of its normal trace.

This tests the production reconstruction, work-equation compiler and
time integrator together, including Hall and the full tangential load.
It is NOT a general IGRF solver: the manufactured current rate is zero,
arbitrary field-line-dependent alpha and connectivity sheets are absent,
and the boundary data are manufactured, not native MAGE input.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
from kompe import SolidHarmonicOperators, SphericalGrid, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    backend_context,
    pointwise_component_map,
    prepare_linear_evolution,
)
from scipy.optimize import brentq
from scipy.special import roots_legendre
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot, mapping_check_data

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators
from pynamit.simulation.electrodynamics.gap_field import (
    gap_boundary_field_operator,
    gap_radial_current_field_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators

REFERENCE_RADIUS_M = 6371200.0
MAGNETIC_SCALE_T = 3e-5
INNER_RADIUS_M = 6500000.0
OUTER_RADIUS_M = 1.5 * REFERENCE_RADIUS_M


def spherical_frame(grid):
    """Cartesian unit vectors (r,theta,phi), shaped (3,3,N)."""
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    return np.array(
        [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, np.zeros_like(sp)]]
    )


def rotation_benchmark():
    """Prepare exact magnetic modes and independently prescribed E.

    Geometry/SH setup is deliberately CPU-only. Returned sampled arrays
    can be transferred once to either backend when compiling the model.
    No field-line tracing, coordinate remapping or radial cells are
    needed for this exact subspace of the IGRF problem.
    """
    basis, main_coefficients = igrf_coefficients()
    n = np.asarray(basis.n)
    background = igrf_snapshot()
    projection = gauss_legendre_grid(16)
    normal = spherical_frame(projection)[0].T
    B0 = background(normal)[0]
    # Rotation differentiates the scalar potential, not the magnetic
    # reconstruction under test: dV_k=(e_k cross x).B0 at r=L.
    velocity = np.cross(np.eye(3)[:, None, :], normal[None])
    potential = np.einsum("kpc,pc->pk", velocity, B0)
    Y = np.asarray(basis.scalar_evaluation_array(projection))
    weight = np.asarray(projection.area_weights)
    norms = np.sum(weight[:, None] * Y**2, axis=0)
    rotations = (Y.T @ (weight[:, None] * potential)) / norms[:, None]
    a, R = INNER_RADIUS_M / REFERENCE_RADIUS_M, OUTER_RADIUS_M / REFERENCE_RADIUS_M
    normal_coefficients = np.zeros((2, n.size, 4))
    normal_coefficients[..., :3] = (
        MAGNETIC_SCALE_T
        * (n + 1)[None, :, None]
        * np.array([a, R])[:, None, None] ** (-n[None, :, None] - 2)
        * rotations[None]
    )

    def analytic_field(grid, radius, *, below=False):
        """Exact spherical magnetic modes (3,N,4), in tesla.

        Direct solid-harmonic formulas are independent of the gap
        normal-trace reconstruction used in the numerical assembly.
        """
        radius = np.broadcast_to(np.asarray(radius), (grid.size,)) / REFERENCE_RADIUS_M
        Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
        gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))
        result = np.zeros((3, grid.size, 4))
        if below:
            radial = (radius[:, None] / a) ** (n - 1)
            coefficients = normal_coefficients[0, :, :3]
            result[0, :, :3] = (Y * radial) @ coefficients
            result[1:, :, :3] = np.einsum("cpk,pk,kj->cpj", gradient, radial / n, coefficients)
        else:
            radial = radius[:, None] ** (-n - 2)
            result[0, :, :3] = MAGNETIC_SCALE_T * (Y * radial * (n + 1)) @ rotations
            result[1:, :, :3] = -MAGNETIC_SCALE_T * np.einsum(
                "cpk,pk,kj->cpj", gradient, radial, rotations
            )
            toroidal = np.stack((-gradient[1], gradient[0]))
            result[1:, :, 3] = -MAGNETIC_SCALE_T * np.einsum(
                "cpk,pk,k->cp", toroidal, radius[:, None] ** (-n - 1), main_coefficients / n
            )
        return result

    def reconstructed_field(grid, radius):
        """Reconstruct poloidal fields from both normal traces."""
        field = np.asarray(
            gap_boundary_field_operator(
                SolidHarmonicOperators(basis),
                grid,
                radius,
                inner_radius=INNER_RADIUS_M,
                outer_radius=OUTER_RADIUS_M,
            )(normal_coefficients)
        )
        field[..., 3] = analytic_field(grid, radius)[..., 3]
        return field

    def electric_field(grid, radius):
        """Exact ideal E per rotation rate, in V s/m, shaped (3,N,3)."""
        frame = spherical_frame(grid)
        position = frame[0].T * (np.asarray(radius) / REFERENCE_RADIUS_M)[..., None]
        B0 = MAGNETIC_SCALE_T * background(position)[0]
        velocity = np.cross(np.eye(3)[:, None, :], REFERENCE_RADIUS_M * position[None])
        electric = -np.cross(velocity, B0[None])
        return np.einsum("icp,kpc->ipk", frame, electric)

    # Exact volume integrals. H includes the entire potential lower
    # ball and the gap; there is no stored energy beyond the upper load.
    scale = MAGNETIC_SCALE_T**2 * REFERENCE_RADIUS_M**3 / MU0
    H = np.zeros((4, 4))
    radial = (n + 1) * ((2 * n + 1) / n * a ** (-2 * n - 1) - R ** (-2 * n - 1))
    H[:3, :3] = scale * rotations.T @ ((norms * radial)[:, None] * rotations)
    H[3, 3] = scale * np.sum(
        norms
        * (n + 1)
        / n
        * main_coefficients**2
        * (a ** (1 - 2 * n) - R ** (1 - 2 * n))
        / (2 * n - 1)
    )
    return dict(
        basis=basis,
        main_coefficients=main_coefficients,
        rotations=rotations,
        normal_coefficients=normal_coefficients,
        energy_metric=H,
        background=background,
        analytic_field=analytic_field,
        field=reconstructed_field,
        electric=electric_field,
    )


def grazing_quadrature(benchmark, latitude_order, longitude_count):
    """Split upper-sphere quadrature at its actual IGRF Br=0 curve.

    This fixed 2020 IGRF sphere has one grazing latitude per geographic
    longitude. That property is NOT assumed for arbitrary main fields
    or radii. The two panels integrate the same unchanged |Br| load;
    their nodes do not move or smooth a physical boundary. States are
    still global magnetic modes, not independent longitude sectors.
    """
    basis = benchmark["basis"]
    n = np.asarray(basis.n)
    radial = (
        (OUTER_RADIUS_M / REFERENCE_RADIUS_M) ** (-n - 2)
        * (n + 1)
        * benchmark["main_coefficients"]
    )
    longitudes = np.arange(longitude_count) * 360 / longitude_count

    def normal_field(mu, longitude):
        point = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=longitude)
        return float((np.asarray(basis.scalar_evaluation_array(point, persist=False)) @ radial)[0])

    grazing = np.array(
        [brentq(normal_field, -1, 1, args=(phi,), xtol=2e-14) for phi in longitudes]
    )
    left = np.stack((-np.ones_like(grazing), grazing))
    right = np.stack((grazing, np.ones_like(grazing)))
    nodes, weights = roots_legendre(latitude_order)
    mu = ((right + left)[..., None] + (right - left)[..., None] * nodes) / 2
    area = (right - left)[..., None] * weights / 2 * (2 * np.pi / longitude_count)
    return SphericalGrid(
        theta=np.rad2deg(np.arccos(mu)),
        phi=np.broadcast_to(longitudes[None, :, None], mu.shape),
        area_weights=area,
    )


def boundary_assembly(benchmark, grid):
    """Assemble sheet/impedance evolution on a unit-area quadrature."""
    field, exact = benchmark["field"], benchmark["analytic_field"]
    lower = exact(grid, INNER_RADIUS_M, below=True)
    jump = field(grid, INNER_RADIUS_M) - lower
    K = np.stack((-jump[2], jump[1])) / MU0
    upper = field(grid, OUTER_RADIUS_M)
    G = np.stack((np.zeros_like(upper[0]), upper[2], -upper[1])) / MU0
    frame = spherical_frame(grid)
    normals = np.broadcast_to([[1.0], [0.0], [0.0]], (3, grid.size))
    background = [
        np.einsum(
            "icp,pc->ip",
            frame,
            MAGNETIC_SCALE_T
            * benchmark["background"](radius / REFERENCE_RADIUS_M * frame[0].T)[0],
        )
        for radius in (INNER_RADIUS_M, OUTER_RADIUS_M)
    ]
    SigmaP, SigmaH = 5 * (1 + 0.2 * frame[0, 2]), 3 * (1 + 0.1 * frame[0, 0])
    denominator = SigmaP**2 + SigmaH**2
    resistance = perpendicular_resistance_tensor(
        SigmaP / denominator,
        SigmaH / denominator,
        background[0] / np.linalg.norm(background[0], axis=0),
    )[1:, 1:]
    R = pointwise_component_map(resistance)
    Z = alfven_impedance_operator(background[1], 2e-18, normals, boris_speed=1e6)
    operators = magnetic_energy_evolution_operators(
        benchmark["energy_metric"],
        as_linear_map(K),
        R,
        INNER_RADIUS_M**2 * grid.area_weights,
        boundary_magnetic_load=as_linear_map(G),
        boundary_impedance=Z,
        boundary_area_weights=OUTER_RADIUS_M**2 * grid.area_weights,
    )
    # These prescribed data use analytic fields, not K/G or the solved
    # rate. An error in reconstruction must not be cancelled in forcing.
    exact_jump = exact(grid, INNER_RADIUS_M) - lower
    exact_K = np.stack((-exact_jump[2], exact_jump[1])) / MU0
    exact_upper = exact(grid, OUTER_RADIUS_M)
    exact_G = np.stack((np.zeros_like(exact_upper[0]), exact_upper[2], -exact_upper[1])) / MU0
    Ei = benchmark["electric"](grid, INNER_RADIUS_M)[1:]
    Em = benchmark["electric"](grid, OUTER_RADIUS_M).copy()
    Em[0] = 0

    def forcing(state, rate):
        return Ei @ rate[:3] - R(exact_K @ state), Em @ rate[:3] - Z(exact_G @ state)

    return dict(grid=grid, operators=operators, K=K, G=G, R=R, Z=Z, forcing=forcing)


def load_quadrature_check(benchmark):
    """Refine the load independently of manufactured-drive cancellation.

    Hold the magnetic space and physical loads fixed. Compare A in
    energy-orthonormal coordinates, S A S^-1, where H=S.T S. Latitude
    and longitude controls are varied separately. The sum of the two
    largest recent changes is an empirical uncertainty, not a bound.
    """
    S = np.linalg.cholesky(benchmark["energy_metric"]).T
    matrices, rules = {}, []
    for latitude, longitude in ((16, 65), (24, 65), (32, 65), (32, 33), (32, 49)):
        grid = grazing_quadrature(benchmark, latitude, longitude)
        A = boundary_assembly(benchmark, grid)["operators"][0].to_matrix()
        matrices[latitude, longitude] = np.linalg.solve(S.T, (S @ A).T).T
        rules.append(
            dict(
                latitude_order=latitude,
                longitude_count=longitude,
                point_count=grid.size,
                state_matrix_per_s=A.tolist(),
            )
        )
    final = matrices[32, 65]
    scale = np.linalg.norm(final)
    increments = {}
    for name, controls in (
        ("latitude", ((16, 65), (24, 65), (32, 65))),
        ("longitude", ((32, 33), (32, 49), (32, 65))),
    ):
        increments[name] = [
            float(np.linalg.norm(matrices[right] - matrices[left]) / scale)
            for left, right in zip(controls[:-1], controls[1:], strict=True)
        ]
    uncertainty = sum(max(values) for values in increments.values())
    unsplit = []
    for degree in (16, 24, 32):
        grid = gauss_legendre_grid(degree)
        A = boundary_assembly(benchmark, grid)["operators"][0].to_matrix()
        scaled = np.linalg.solve(S.T, (S @ A).T).T
        unsplit.append(
            dict(
                angular_degree=degree,
                point_count=grid.size,
                relative_difference_from_split=float(np.linalg.norm(scaled - final) / scale),
            )
        )
    return dict(
        split_rules=rules,
        unsplit_rules=unsplit,
        relative_increments=increments,
        empirical_relative_uncertainty=uncertainty,
        tolerance=1e-4,
        passed=uncertainty < 1e-4,
    )


def volume_energy(benchmark, angular_degree, radial_order):
    """Integrate B_i.B_j/mu0 independently, including the lower ball."""
    grid = gauss_legendre_grid(angular_degree)
    nodes, weights = roots_legendre(radial_order)
    H = np.zeros((4, 4))
    for start, end, below in ((0, INNER_RADIUS_M, True), (INNER_RADIUS_M, OUTER_RADIUS_M, False)):
        radii = (start + end + (end - start) * nodes) / 2
        radial_weights = (end - start) * weights * radii**2 / (2 * MU0)
        for radius, weight in zip(radii, radial_weights, strict=True):
            field = benchmark["analytic_field"](grid, radius, below=below)
            H += weight * np.einsum("cpi,p,cpj->ij", field, grid.area_weights, field)
    return H


def magnetic_norm(values, energy_metric):
    """Return sqrt(x.T H x), with coordinates on the last axis."""
    return np.sqrt(np.einsum("...i,ij,...j->...", values, energy_metric, values))


def mapped_rotation(benchmark, latitude, longitude, step):
    """Compare ribbon-mapped solved rates with the independent ideal E.

    The geometric tracer uses dimensionless reference radii. Convert
    its areas, tangents and gradients consistently to physical SI
    before applying the production map. No dipole labels are used.
    """
    data = mapping_check_data(benchmark["background"], latitude, longitude, step=step)
    position = data["positions"]
    radius = np.linalg.norm(position, axis=1)
    grid = SphericalGrid(
        theta=np.rad2deg(np.arccos(position[:, 2] / radius)),
        phi=np.rad2deg(np.arctan2(position[:, 1], position[:, 0])),
    )
    frame = spherical_frame(grid)
    magnetic_modes = np.einsum(
        "icp,ipk->cpk", frame, benchmark["field"](grid, radius * REFERENCE_RADIUS_M)
    )
    electric = np.einsum(
        "icp,ipk->cpk", frame, benchmark["electric"](grid, radius * REFERENCE_RADIUS_M)
    )
    ribbon = {
        key: data["ribbon"][key] * factor
        for key, factor in (
            ("area_weights", REFERENCE_RADIUS_M**2),
            ("endpoint_tangents", REFERENCE_RADIUS_M),
            ("endpoint_gradients", 1 / REFERENCE_RADIUS_M),
        )
    }
    transport, induction = ribbon_electric_field_operators(ribbon)
    # Apply to all magnetic coordinates. FAC's magnetic rate has a
    # column, even though it should be zero in this exact history.
    mapped = transport(electric[:, :1])
    induced = induction(magnetic_modes[:, 1:-1])
    return dict(
        endpoint=data["endpoint"],
        mapped_electric=mapped,
        magnetic_induction=induced,
        exact_electric=electric[:, -1:],
    )


def cartesian_equations(benchmark, step):
    """Differentiate the off-grid physical fields independently.

    step is in IGRF reference radii; return signed Cartesian terms
    at both boundaries and within the gap. Electric columns are per
    unit rotation rate, so their curls have magnetic-field units.
    """
    grid = SphericalGrid(theta=[17, 48, 79, 98, 133, 165], phi=[11, 59, 131, 212, 277, 329])
    radii = np.array([INNER_RADIUS_M, (INNER_RADIUS_M + OUTER_RADIUS_M) / 2, OUTER_RADIUS_M])
    positions = (radii[:, None, None] / REFERENCE_RADIUS_M * spherical_frame(grid)[0].T).reshape(
        -1, 3
    )

    def samples(position):
        radius = np.linalg.norm(position, axis=1)
        grid = SphericalGrid(
            theta=np.rad2deg(np.arccos(position[:, 2] / radius)),
            phi=np.rad2deg(np.arctan2(position[:, 1], position[:, 0])),
        )
        field = benchmark["analytic_field"](grid, radius * REFERENCE_RADIUS_M)
        electric = benchmark["electric"](grid, radius * REFERENCE_RADIUS_M)
        return np.einsum(
            "icp,ipk->pck", spherical_frame(grid), np.concatenate((field, electric), axis=-1)
        )

    values = samples(positions)
    derivatives = []
    for offset in np.eye(3) * step:
        minus2, minus, plus, plus2 = [
            samples(positions + multiple * offset) for multiple in (-2, -1, 1, 2)
        ]
        derivatives.append(
            (minus2 - 8 * minus + 8 * plus - plus2) / (12 * step * REFERENCE_RADIUS_M)
        )
    dx, dy, dz = derivatives
    curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
    B0 = MAGNETIC_SCALE_T * benchmark["background"](positions)[0]
    return dict(
        positions_reference_radii=positions,
        magnetic_modes_T=values[..., :4],
        curl_electric_T=curl[..., 4:],
        curl_magnetic_T_per_m=curl[..., :4],
        divergence_magnetic_T_per_m=(dx[:, 0] + dy[:, 1] + dz[:, 2])[..., :4],
        electric_dot_background=np.einsum("pc,pcj->pj", B0, values[..., 4:]),
        expected_current_curl_T_per_m=B0 / REFERENCE_RADIUS_M,
    )


def current_reconstruction(benchmark, cells):
    """Check radial-cell reconstruction of constant-alpha IGRF."""
    basis = benchmark["basis"]
    n = np.asarray(basis.n)
    edges = np.linspace(INNER_RADIUS_M, OUTER_RADIUS_M, cells + 1)
    jr = (
        MAGNETIC_SCALE_T
        / (MU0 * REFERENCE_RADIUS_M)
        * (
            (edges[:, None] / REFERENCE_RADIUS_M) ** (-n - 2)
            * (n + 1)
            * benchmark["main_coefficients"]
        )
    )
    grid = SphericalGrid(theta=[21, 51, 86, 119, 154], phi=[31, 89, 164, 249, 321])
    radius = INNER_RADIUS_M + (OUTER_RADIUS_M - INNER_RADIUS_M) * np.array(
        [0.13, 0.31, 0.57, 0.81, 0.93]
    )
    solid = SolidHarmonicOperators(basis)
    field = gap_radial_current_field_operator(solid, grid, radius, edges)(jr)
    exact = benchmark["analytic_field"](grid, radius)[..., 3]
    field_error = float(np.linalg.norm(field - exact) / np.linalg.norm(exact))
    position = radius[:, None] * spherical_frame(grid)[0].T

    def cartesian_field(position):
        radius = np.linalg.norm(position, axis=1)
        grid = SphericalGrid(
            theta=np.rad2deg(np.arccos(position[:, 2] / radius)),
            phi=np.rad2deg(np.arctan2(position[:, 1], position[:, 0])),
        )
        field = gap_radial_current_field_operator(solid, grid, radius, edges)(jr)
        return np.einsum("icp,ip->pc", spherical_frame(grid), field)

    step = 7.5e-5 * REFERENCE_RADIUS_M
    derivatives = []
    for offset in np.eye(3) * step:
        minus2, minus, plus, plus2 = [
            cartesian_field(position + multiple * offset) for multiple in (-2, -1, 1, 2)
        ]
        derivatives.append((minus2 - 8 * minus + 8 * plus - plus2) / (12 * step))
    dx, dy, dz = derivatives
    curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
    expected = (
        MAGNETIC_SCALE_T
        / REFERENCE_RADIUS_M
        * benchmark["background"](position / REFERENCE_RADIUS_M)[0]
    )
    return dict(
        relative_field_error=field_error,
        relative_current_error=float(np.linalg.norm(curl - expected) / np.linalg.norm(expected)),
    )


def manufactured_history(time):
    """Steady before t=0, then two ramps with a rate change at 2.4 s."""
    initial = np.array([1e-4, -0.7e-4, 0.2e-4, 0.4e-4])
    first = np.array([2e-5, -1.3e-5, 0.7e-5, 0])
    second = np.array([-1.1e-5, 0.9e-5, 1.4e-5, 0])
    return (
        initial + np.clip(time, 0, 2.4) * first + max(time - 2.4, 0) * second,
        np.zeros(4) if time < 0 else first if time < 2.4 else second,
    )


def advance_history(assembly, step):
    """Exponential solve with midpoint-held external data.

    The manufactured forcing is linear between physical input knots.
    Refining this hold checks temporal error without altering a solver
    or adding a clock state. Midpoints never straddle a physical knot.
    """
    A, electric_rate, boundary_rate = assembly["operators"]
    state, _ = manufactured_history(0)
    states, times = [state], [0.0]
    for start, end in ((0, 2.4), (2.4, 4.8)):
        edges = np.linspace(start, end, round((end - start) / step) + 1)
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            exact, rate = manufactured_history((left + right) / 2)
            sheet, upper = assembly["forcing"](exact, rate)
            forcing = electric_rate(sheet) + boundary_rate(upper)
            advance = prepare_linear_evolution(A, forcing)
            state = np.asarray(list(advance(state, [right - left]))[0][:, -1])
            states.append(state)
            times.append(right)
    return np.array(times), np.array(states)


def main():
    """Archive manufactured checks, not full-model acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with backend_context("numpy"):
        benchmark = rotation_benchmark()
        H = benchmark["energy_metric"]
        scale = np.sqrt(np.diag(H))
        report = dict(
            completed=False,
            full_model_accepted=False,
            scope=__doc__,
            state_coordinates=["rotation_x", "rotation_y", "rotation_z", "constant_alpha"],
            geometry=dict(
                inner_radius_m=INNER_RADIUS_M,
                outer_radius_m=OUTER_RADIUS_M,
                epoch="2020-01-01",
                degree=13,
                max_order=13,
            ),
            assembly=[],
            energy_quadrature=[],
            time_refinement=[],
            differential_identities=[],
            current_reconstruction=[],
            ribbon_mapping=[],
        )
        for degree in (10, 16, 24):
            assembly = boundary_assembly(benchmark, gauss_legendre_grid(degree))
            A, electric_rate, boundary_rate = assembly["operators"]
            errors, omissions, powers = [], [], []
            for time in (-1, 0, 1.2, 2.4, 3.6, 4.8):
                state, rate = manufactured_history(time)
                sheet, upper = assembly["forcing"](state, rate)
                computed = A(state) + electric_rate(sheet) + boundary_rate(upper)
                rate_scale = magnetic_norm(manufactured_history(0)[1], H)
                errors.append(float(magnetic_norm(computed - rate, H) / rate_scale))
                omissions.append(
                    float(magnetic_norm(A(state) + electric_rate(sheet) - rate, H) / rate_scale)
                )
                Ei = assembly["R"](assembly["K"] @ state) + sheet
                Em = assembly["Z"](assembly["G"] @ state) + upper
                work = -np.sum(
                    assembly["grid"].area_weights
                    * (
                        INNER_RADIUS_M**2 * np.sum(Ei * (assembly["K"] @ state), axis=0)
                        + OUTER_RADIUS_M**2 * np.sum(Em * (assembly["G"] @ state), axis=0)
                    )
                )
                powers.append([float(state @ H @ rate), float(work)])
            result = dict(
                angular_degree=degree,
                max_relative_rate_error=max(errors),
                omitted_upper_drive_relative_error=max(omissions),
                energy_rate_and_net_input_power_W=powers,
            )
            report["assembly"].append(result)
            print(json.dumps(result), flush=True)
        for degree, order in ((10, 16), (16, 16), (24, 4), (24, 8), (24, 16)):
            error = (volume_energy(benchmark, degree, order) - H) / (scale[:, None] * scale)
            report["energy_quadrature"].append(
                dict(
                    angular_degree=degree,
                    radial_order=order,
                    max_normalized_error=float(np.max(np.abs(error))),
                )
            )
        for step in (0.8, 0.4, 0.2):
            times, states = advance_history(assembly, step)
            exact = np.array([manufactured_history(t)[0] for t in times])
            reference = magnetic_norm(exact[-1] - exact[0], H)
            report["time_refinement"].append(
                dict(
                    step_seconds=step,
                    max_relative_state_error=float(
                        np.max(magnetic_norm(states - exact, H)) / reference
                    ),
                )
            )
        for step in (3e-3, 1.5e-3, 7.5e-4):
            terms = cartesian_equations(benchmark, step)
            B = terms["magnetic_modes_T"]
            residual = B[..., :3] + terms["curl_electric_T"]
            expected_curl = np.zeros_like(B)
            expected_curl[..., 3] = terms["expected_current_curl_T_per_m"]
            report["differential_identities"].append(
                dict(
                    step_reference_radii=step,
                    faraday_relative_norm=float(
                        np.linalg.norm(residual) / np.linalg.norm(B[..., :3])
                    ),
                    ampere_relative_norm=float(
                        np.linalg.norm(terms["curl_magnetic_T_per_m"] - expected_curl)
                        / np.linalg.norm(expected_curl)
                    ),
                    divergence_relative_norm=float(
                        np.linalg.norm(terms["divergence_magnetic_T_per_m"])
                        / np.linalg.norm(expected_curl)
                    ),
                    signed_terms={key: value.tolist() for key, value in terms.items()},
                )
            )
        for cells in (4, 8, 16, 32):
            report["current_reconstruction"].append(
                dict(radial_cells=cells, **current_reconstruction(benchmark, cells))
            )
        state, rate = manufactured_history(1.2)
        sheet, upper = assembly["forcing"](state, rate)
        computed_rate = A(state) + electric_rate(sheet) + boundary_rate(upper)
        for latitude, longitude in ((60, 90), (20, 0), (-20, 90), (-60, 210)):
            errors = []
            for step in (1e-3, 5e-4, 2.5e-4):
                mapped = mapped_rotation(benchmark, latitude, longitude, step)
                exact = mapped["exact_electric"] @ rate[:3]
                electric = (
                    mapped["mapped_electric"] @ rate[:3]
                    + mapped["magnetic_induction"] @ computed_rate
                )
                errors.append(float(np.linalg.norm(electric - exact) / np.linalg.norm(exact)))
            report["ribbon_mapping"].append(
                dict(
                    latitude_deg=latitude,
                    longitude_deg=longitude,
                    endpoint=mapped["endpoint"],
                    transverse_steps_rad=[1e-3, 5e-4, 2.5e-4],
                    relative_errors=errors,
                )
            )
        temporal = np.array([row["max_relative_state_error"] for row in report["time_refinement"]])
        report["independent_load_quadrature"] = load_quadrature_check(benchmark)
        report["normalization"] = (
            "Rates and state errors use sqrt(x.T H x), including gap and lower potential energy. Rate scale: first ramp. State scale: full history endpoint change."
        )
        report["checks"] = dict(
            boundary_rate=report["assembly"][-1]["max_relative_rate_error"] < 1e-11,
            upper_drive_negative_control=report["assembly"][-1][
                "omitted_upper_drive_relative_error"
            ]
            > 0.01,
            volume_energy=report["energy_quadrature"][-1]["max_normalized_error"] < 1e-11,
            local_equations=all(
                report["differential_identities"][-1][key] < 1e-8
                for key in (
                    "faraday_relative_norm",
                    "ampere_relative_norm",
                    "divergence_relative_norm",
                )
            ),
            current_reconstruction=report["current_reconstruction"][-1]["relative_field_error"]
            < 1e-8
            and report["current_reconstruction"][-1]["relative_current_error"] < 1e-6,
            time_convergence=bool(
                temporal[-1] < 1e-4 and np.allclose(temporal[1:] / temporal[:-1], 0.25, rtol=0.01)
            ),
            ribbon_mapping=all(
                row["relative_errors"][-1] < 5e-6 for row in report["ribbon_mapping"]
            ),
            load_quadrature=report["independent_load_quadrature"]["passed"],
        )
        report["manufactured_benchmark_passed"] = all(report["checks"].values())
        report["completed"] = True
        paths = [
            Path(__file__),
            Path("scripts/tools/check_igrf_mapping.py"),
            *[
                Path("src/pynamit/simulation/electrodynamics") / (name + ".py")
                for name in (
                    "alfven",
                    "gap_field",
                    "field_line_induction",
                    "ionospheric_closure",
                    "magnetic_energy",
                )
            ],
        ]
        paths += sorted(
            {
                Path(module.__file__)
                for name, module in sys.modules.items()
                if name.startswith("kompe") and getattr(module, "__file__", "").endswith(".py")
            }
        )
        report["sources"] = [
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in paths
        ]
        report["environment"] = dict(
            python=platform.python_version(),
            platform=platform.platform(),
            packages={
                name: importlib.metadata.version(name)
                for name in ("numpy", "scipy", "ppigrf", "jax")
            },
        )
        report["command"] = [sys.executable, *sys.argv]
        report["igrf_coefficients_in_30_microtesla"] = benchmark["main_coefficients"].tolist()
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        if not report["manufactured_benchmark_passed"]:
            raise SystemExit("Manufactured validation failed; see the saved checks.")


if __name__ == "__main__":
    main()
