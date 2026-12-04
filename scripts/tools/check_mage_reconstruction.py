"""Replay a fixed MAGE input with physical magnetic-potential traces.

This is an experimental continuum-energy Galerkin study, NOT an enabled
Simulation model or a transparent magnetosphere. It preserves the
declared sheet law and passive upper impedance. Current-field, potential
continuation, physical state space and diagnostic quadratures need
independent refinement. Stability alone cannot validate the mapping.
By default each fixed load starts at its own equilibrium under the
first incoming datum. --initialization reference-equilibrium instead
starts both at the reference equilibrium, deliberately switching the
response load at t0. These are different physical experiments.

Consume the JSON/NPZ input fit saved by check_mage_impedance and an
explicit Green table made by check_gap_reconstruction. Select a Fourier
sector of that SAME input; never refit when changing model resolution.
SciPy evolution, factorizations and audit serialization are CPU work.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context, diagonal_linear_map, take_linear_map
from scipy.linalg import cholesky, eigh, solve, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_impedance import (
    dipole_faraday_residuals,
    impedance_ribbon_residuals,
    surface_electric_curl,
)
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    dipole_magnetic_residuals,
    footprint_gradient_jumps,
    footprint_potential_energy_tail,
    footprint_potential_traces,
    poloidal_field_interpolator,
    potential_trace_operators,
)
from scripts.tools.check_grazing_current import (
    grazing_current_field_operator,
    grazing_volume_current_operator,
)
from scripts.tools.check_mage_impedance import input_cadence_report, reference_fields
from scripts.tools.check_normal_trace import spherical_weak_faraday
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    regional_newton_trace,
    regional_potential_traces,
    regional_sheet_energy,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gap import evolve_gap_history


def regional_state_orders(
    currents, inner_degree, cap_degree, outer_basis, grazing_orders, *, equatorial, signed=False
):
    """Fourier order of each regional magnetic coordinate.

    Axisymmetric geometry and loads preserve |m|, including both real
    phases and their Hall coupling. This labels exact invariant blocks;
    it does not remove small matrix entries to infer a symmetry.
    With signed=True retain negative sine labels for real synthesis.
    """
    phases = np.asarray(currents.orders)
    inner = np.concatenate(
        [
            np.full(inner_degree + 1 + 2 * (cap_degree + 1) + (1 if m == 0 else 2), m)
            for m in phases
        ]
    )
    raw = np.broadcast_to(phases[None, :, None], currents.raw_shape).ravel()
    embedding = currents.embedding.to_matrix()
    current = raw[np.argmax(abs(embedding), axis=0)]
    outer = np.r_[outer_basis.cosine_order.ravel(), -outer_basis.sine_order.ravel()]
    if equatorial:
        outer = np.r_[outer, np.repeat(phases, 2)]
    result = np.r_[inner, current, phases, grazing_orders, outer]
    return result if signed else abs(result)


def main(argv=None):
    """Evolve and independently audit one declared reconstruction."""
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("reference", type=Path, help="JSON/NPZ prefix from check_mage_impedance.")
    parser.add_argument("--continuation", type=int, default=768)
    parser.add_argument("--outer-degree", type=int, default=96)
    parser.add_argument(
        "--outer-trace-space",
        choices=("harmonic", "equatorial"),
        default="harmonic",
        help="Optionally add independent cubic/logarithmic equatorial potential tails; --energy-degree resolves their energy.",
    )
    parser.add_argument("--boundary-order", type=int, default=400)
    parser.add_argument(
        "--inner-normal-tolerance",
        type=float,
        help="Independently evaluate regional inner Br_dot by Newton integration at this relative tolerance; retain the harmonic result for comparison.",
    )
    parser.add_argument(
        "--upper-faraday-tests",
        type=int,
        nargs=2,
        metavar=("DEGREE", "QUADRATURE"),
        help="Independently test whole-sphere upper Faraday through DEGREE with QUADRATURE Gaussian nodes per hemisphere; refine both beyond the evolved trace space.",
    )
    parser.add_argument("--ribbon-order", type=int, default=24)
    parser.add_argument(
        "--ribbon-theta-intervals",
        type=int,
        help="Split 0..180 degrees into this many intervals as well as at radial table nodes; resolve angular structure near apices.",
    )
    parser.add_argument("--trace-order", type=int, default=48)
    parser.add_argument("--derivative-step", type=float, default=1e-4)
    parser.add_argument(
        "--input-cadence-strides",
        type=int,
        nargs="+",
        help="Also replay every Nth existing input sample (N>=2), keeping the input fit, endpoints, initial state and output times fixed; compare full-cadence exponential/adaptive integration separately.",
    )
    parser.add_argument(
        "--interior-faraday",
        action="store_true",
        help="Also differentiate the ribbon-reconstructed E at fixed interior probes; expensive, independent of endpoint checks.",
    )
    parser.add_argument("--pedersen-scale", type=float, default=1.25)
    parser.add_argument("--hall-scale", type=float, default=1.25)
    parser.add_argument(
        "--initialization",
        choices=("own-equilibrium", "reference-equilibrium"),
        default="own-equilibrium",
        help="Start each load in its own equilibrium, or deliberately switch the response load from the reference equilibrium at t0.",
    )
    parser.add_argument(
        "--conductance-contrast",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("LATITUDE", "LONGITUDE"),
        help="Multiply both response conductances by 1 + LATITUDE*cos(theta) + LONGITUDE*sin(theta)*cos(phi).",
    )
    parser.add_argument(
        "--longitude-points",
        type=int,
        help="Independent periodic boundary quadrature; required for longitude-dependent conductance.",
    )
    parser.add_argument("--inner-degree", type=int, default=192)
    parser.add_argument(
        "--cap-degree",
        type=int,
        help="Independent cap resolution for regional traces; default is --inner-degree.",
    )
    parser.add_argument("--trace-space", choices=("footprint", "regional"), default="footprint")
    parser.add_argument(
        "--cap-coordinates",
        choices=("integrated", "polar-weighted"),
        default="integrated",
        help="Equivalent regional cap polynomials; polar-weighted resolves high-order polar modes without near-dependent coordinates.",
    )
    parser.add_argument("--trace-quadrature", type=int)
    parser.add_argument(
        "--closed-coordinates", choices=("integrated", "sine-graded"), default="integrated"
    )
    parser.add_argument(
        "--trace-energy-order",
        type=int,
        help="Use the regional surface-current energy integral at this quadrature order, instead of --energy-degree.",
    )
    parser.add_argument(
        "--grazing-order",
        type=int,
        help="Add independent terminating half-sheets through this Fourier order (0 is axisymmetric).",
    )
    parser.add_argument(
        "--enforce-footprint-continuity",
        action="store_true",
        help="Test [E_phi]=0 at both footprints for this fixed-ratio, zero-wind benchmark.",
    )
    parser.add_argument("--energy-degree", type=int, default=24576)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assembly-only",
        action="store_true",
        help="Save only the -assembly.npz checkpoint for operator/history refinement; do not write a completed field-audit report.",
    )
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument(
        "--boundary-table",
        type=Path,
        help="Independently refine boundary B_cf with a two-radius Green table; volume/energy still use --table.",
    )
    parser.add_argument(
        "--boundary-singularities",
        action="store_true",
        help="Evaluate the derived footprint and grazing tails analytically at the boundaries.",
    )
    parser.add_argument(
        "--current-degree", type=int, help="Select a nested current space from the stored table."
    )
    parser.add_argument("--energy-panels", type=int, default=32)
    parser.add_argument("--energy-angular", type=int, default=128)
    parser.add_argument("--energy-radial", type=int, default=12)
    args = parser.parse_args(argv)
    if args.upper_faraday_tests is not None and min(args.upper_faraday_tests) < 1:
        parser.error("Upper Faraday test degree and quadrature must be positive.")
    if args.input_cadence_strides is not None and any(s < 2 for s in args.input_cadence_strides):
        parser.error("Input cadence strides must be at least two.")
    if args.ribbon_theta_intervals is not None and args.ribbon_theta_intervals < 1:
        parser.error("--ribbon-theta-intervals must be positive.")
    if args.trace_space == "regional" and args.trace_quadrature is None:
        parser.error("Regional traces require an explicit --trace-quadrature order.")
    if args.cap_degree is not None and args.trace_space != "regional":
        parser.error("--cap-degree is a regional-trace resolution.")
    if args.cap_coordinates != "integrated" and args.trace_space != "regional":
        parser.error("--cap-coordinates requires regional traces.")
    if args.closed_coordinates != "integrated" and args.trace_space != "regional":
        parser.error("--closed-coordinates requires regional traces.")
    if args.trace_energy_order is not None and args.trace_space != "regional":
        parser.error("--trace-energy-order requires regional traces.")
    if args.inner_normal_tolerance is not None and (
        args.trace_space != "regional" or not 0 < args.inner_normal_tolerance < 1
    ):
        parser.error("--inner-normal-tolerance requires regional traces and 0 < tolerance < 1.")
    if not (np.isfinite(args.pedersen_scale) and args.pedersen_scale > 0):
        parser.error("--pedersen-scale must be finite and positive.")
    if not (np.isfinite(args.hall_scale) and args.hall_scale >= 0):
        parser.error("--hall-scale must be finite and nonnegative.")
    if not np.linalg.norm(args.conductance_contrast) < 1:
        parser.error(
            "The conductance contrast vector must have norm below one: keep Pedersen positive everywhere."
        )
    if args.conductance_contrast[1] and args.longitude_points is None:
        parser.error("Resolve longitude-dependent resistance with explicit --longitude-points.")
    if args.enforce_footprint_continuity and args.pedersen_scale != args.hall_scale:
        parser.error("The fixed matching constraint requires an unchanged Hall/Pedersen ratio.")
    reference_conductance = (5.0, 3.0)
    response_conductance = (
        reference_conductance[0] * args.pedersen_scale,
        reference_conductance[1] * args.hall_scale,
    )
    started = perf_counter()
    source = args.reference
    previous = json.loads(source.with_suffix(".json").read_text())
    data = np.load(source.with_suffix(".npz"))
    native = previous["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    table = np.load(args.table)
    if "current_indices" in table:
        raise ValueError("A selected Fourier-sector table cannot define a full-space solve.")
    if "boundary_only" in table and bool(table["boundary_only"]):
        raise ValueError("A boundary-only Green file cannot define the volume field or energy.")
    max_order = int(table["max_order"])
    if args.upper_faraday_tests is not None and args.upper_faraday_tests[0] < max_order:
        parser.error("Upper Faraday test degree must resolve the magnetic Fourier order.")
    longitude_points = (
        args.longitude_points if args.longitude_points is not None else 2 * max_order + 1
    )
    if longitude_points < 2 * max_order + 1:
        parser.error("Longitude quadrature must resolve products of the magnetic Fourier modes.")
    if args.grazing_order is not None and not 0 <= args.grazing_order <= max_order:
        parser.error("Resolve the nonnegative grazing order in the stored current field.")
    grazing_orders = (
        np.r_[np.arange(args.grazing_order + 1), -np.arange(1, args.grazing_order + 1)]
        if args.grazing_order is not None
        else np.array([], dtype=int)
    )
    basis = SHBasis(args.continuation, max_order)
    outer_basis = SHBasis(args.outer_degree, max_order)
    solid = SolidHarmonicOperators(basis)
    field_basis = SHBasis(int(table["degree"]), max_order)
    table_currents = DipoleCurrentBasis(
        int(table["current_degree"]), max_order, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    if str(table["current_coordinates"]) != table_currents.coordinate_convention:
        raise ValueError("The Green table uses different current coordinates.")
    if not np.array_equal(
        [table[key] for key in ("inner_radius", "outer_radius", "dipole_moment")], [a, R, M]
    ):
        raise ValueError("Current table and native reference must use the same geometry.")
    if not max_order <= args.outer_degree <= args.continuation:
        raise ValueError("Resolve the outer trace in the harmonic continuation.")
    if args.trace_energy_order is None and args.energy_degree <= args.continuation:
        raise ValueError("Sum harmonic energy beyond the continuation.")
    current_embedding = None
    currents = table_currents
    if args.current_degree is not None:
        if not 0 <= args.current_degree <= table_currents.degree:
            raise ValueError("The stored table must resolve the requested current degree.")
        currents = DipoleCurrentBasis(
            args.current_degree, max_order, inner_radius=a, outer_radius=R, dipole_moment=M
        )
        # Inject the same normalized polynomials, then change only
        # the coordinates enforcing global current balance. No refit.
        raw = np.zeros(table_currents.raw_shape + (currents.coefficient_count,))
        raw[:, :, : currents.degree + 1] = currents.embedding.to_matrix().reshape(
            currents.raw_shape + (currents.coefficient_count,)
        )
        current_embedding = table_currents.embedding.adjoint()(
            raw.reshape(-1, currents.coefficient_count)
        )
    radial, tangential = table["radial"], table["tangential"]
    if current_embedding is not None:
        radial, tangential = (value @ current_embedding for value in (radial, tangential))
    poloidal = poloidal_field_interpolator(field_basis, table["radii"], radial, tangential)
    boundary_basis = field_basis
    boundary_tangential = tangential[[0, -1]]
    boundary_source_order = int(table["source_order"])
    if args.boundary_table is not None:
        boundary = np.load(args.boundary_table)
        if (
            not np.array_equal(
                [boundary[key] for key in ("inner_radius", "outer_radius", "dipole_moment")],
                [a, R, M],
            )
            or int(boundary["max_order"]) != max_order
            or int(boundary["current_degree"]) != table_currents.degree
            or str(boundary["current_coordinates"]) != table_currents.coordinate_convention
            or int(boundary["degree"]) < field_basis.max_degree
        ):
            raise ValueError(
                "Boundary and volume tables must share geometry and current coordinates."
            )
        boundary_basis = SHBasis(int(boundary["degree"]), max_order)
        boundary_source_order = int(boundary["source_order"])
        boundary_tangential = boundary["tangential"]
        if current_embedding is not None:
            boundary_tangential = boundary_tangential @ current_embedding
        if boundary_tangential.shape != (
            2,
            boundary_basis.coefficient_count,
            currents.coefficient_count,
        ):
            raise ValueError("Supply B_cf at a then R, with shape (2,Nsh,Ncurrent).")
    # The interpolator owns flux and its derivative; do not retain
    # duplicate volume-sized component arrays through the audit.
    del radial, tangential
    n, k, Q = basis.coefficient_count, currents.coefficient_count, int(table["source_order"])
    junction_count = currents.orders.size
    count = k + junction_count + grazing_orders.size
    edges = table["radii"]
    energy_edges = (
        a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, args.energy_panels + 1))) / 2
    )
    Hc = continuous_current_energy(
        currents,
        field_basis,
        poloidal,
        energy_edges,
        source_order=Q,
        angular_order=args.energy_angular,
        radial_order=args.energy_radial,
        grazing_orders=grazing_orders,
    )
    print("Current energy assembled", perf_counter() - started, flush=True)
    refine_boundary = args.boundary_table is not None or args.boundary_singularities
    if refine_boundary:
        boundary_current_field = prepare_current_boundary_field(
            currents,
            boundary_basis,
            boundary_tangential,
            quadrature_order=boundary_source_order,
            grazing_orders=grazing_orders,
            singularities=args.boundary_singularities,
        )
    grid = dipole_boundary_grid(
        currents,
        args.boundary_order,
        longitude_points,
        closed_coordinate="sine" if args.closed_coordinates == "sine-graded" else "cosine",
    )

    def current_field(points, radius):
        """Evaluate the same volume and junction fields used in H."""
        radii = np.broadcast_to(radius, (points.size,))
        if refine_boundary and (np.all(radii == a) or np.all(radii == R)):
            return boundary_current_field(points, radii[0])
        boundary = (radii == a) | (radii == R)
        if refine_boundary and np.any(boundary):
            values = np.empty((3, points.size, count))
            for mask in (radii == a, radii == R, ~boundary):
                if not np.any(mask):
                    continue
                samples = SphericalGrid(theta=points.theta[mask], phi=points.phi[mask])
                # Each boundary uses its own refined trace; only
                # interior samples use the volume reconstruction.
                values[:, mask] = current_field(samples, radii[mask]).to_array()
            return as_linear_map(values, input_shape=(count,))
        blocks = []
        # Bound radial Green temporaries for ALL current parts, not
        # only the tabulated volume field. Keep every quadrature point.
        for first in range(0, points.size, 24):
            part = slice(first, first + 24)
            samples = SphericalGrid(theta=points.theta[part], phi=points.phi[part])
            unique, inverse = np.unique(radii[part], return_inverse=True)
            br, bt = poloidal(unique)
            values = np.concatenate(
                (
                    np.einsum(
                        "pn,pnk->pk",
                        field_basis.scalar_evaluation_array(samples, persist=False),
                        br[inverse],
                    )[None],
                    np.einsum(
                        "cpn,pnk->cpk",
                        field_basis.surface_gradient_array(samples, persist=False),
                        bt[inverse],
                    ),
                )
            )
            values += currents.toroidal_field_operator(
                samples, radii[part], quadrature_order=Q
            ).to_array()
            fields = [
                values,
                junction_current_field_operator(
                    field_basis,
                    currents.orders,
                    samples,
                    radii[part],
                    inner_radius=a,
                    outer_radius=R,
                    quadrature_order=Q,
                ).to_array(),
            ]
            if grazing_orders.size:
                fields.append(
                    grazing_current_field_operator(
                        field_basis,
                        grazing_orders,
                        samples,
                        radii[part],
                        inner_radius=a,
                        outer_radius=R,
                        quadrature_order=Q,
                    ).to_array()
                )
            blocks.append(np.concatenate(fields, axis=-1))
        values = np.concatenate(blocks, axis=1)
        return as_linear_map(values, input_shape=(count,))

    def impedance(points):
        """Apply the chosen local passive boundary impedance."""
        angle = np.deg2rad(points.theta)
        B0 = M / R**3 * np.stack((2 * np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        return alfven_impedance_operator(
            B0,
            native["load_mass_density_kg_m3"],
            np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape),
            boris_speed=native["boris_speed_m_s"],
        )

    def conductance_profile(points):
        """Evaluate the load without projecting its products."""
        theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
        latitude, longitude = args.conductance_contrast
        return 1 + latitude * np.cos(theta) + longitude * np.sin(theta) * np.cos(phi)

    def electric(points, K, conductance=reference_conductance, *, varying=False):
        """Apply full ideal sheet resistance to horizontal current."""
        angle = np.deg2rad(points.theta)
        direction = np.sign(M) * np.stack((2 * np.cos(angle), np.sin(angle), np.zeros_like(angle)))
        direction /= np.linalg.norm(direction, axis=0)
        tensor = perpendicular_resistance_tensor(
            *conductance_to_resistance(*conductance), direction
        )
        if varying:
            tensor = tensor / conductance_profile(points)
        return np.einsum("cdp,dp...->cp...", tensor[:, 1:], K)

    input_basis = SHBasis(previous["input_degree"], previous["input_order"])
    # A finer magnetic space may respond in orders absent from the
    # prescribed drive, particularly for nonuniform conductance.
    # Keep that input exactly; do not refit or extend its bandlimit.
    keep = input_basis.m <= max_order
    reference = {
        "basis": SHBasis(input_basis.max_degree, min(input_basis.max_order, max_order)),
        "voltage": data["input/voltage_coefficients"][keep],
        "magnetic": {"linear": data["input/tangential_magnetic_coefficients/linear"][:, keep]},
    }
    E, B = reference_fields(reference, grid, R, "linear")
    Z = impedance(grid)
    drive = E - Z(np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0)
    inputs = np.asarray(native["time_seconds"])
    if not np.array_equal(inputs, data["input/time_seconds"]):
        raise ValueError("The stored input fit and metadata clocks differ.")
    times = np.unique(
        np.concatenate(
            [np.linspace(t0, t1, 3) for t0, t1 in zip(inputs[:-1], inputs[1:], strict=True)]
        )
    )
    held = np.searchsorted(inputs[1:], times, side="right").clip(max=inputs.size - 2)
    normal_map, potential_energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    if args.outer_trace_space == "equatorial":
        Pv, grad_v, outer_energy_tail = equatorial_potential_traces(
            basis, args.outer_degree, outer_radius=R, energy_degree=args.energy_degree
        )
    else:
        Pv = (
            take_linear_map((n,), np.flatnonzero(basis.n <= args.outer_degree))
            .adjoint()
            .to_matrix()
        )
        grad_v = outer_basis.surface_gradient_array
        outer_energy_tail = None
    print("Common setup", perf_counter() - started, flush=True)
    report = {
        "meaning": "Continuous-current Green reconstruction; experimental energy form, not full MAGE validation",
        "native": native,
        "reference": str(source),
        "longitude_order": max_order,
        "longitude_quadrature_points": longitude_points,
        "input_degree": reference["basis"].max_degree,
        "input_order": reference["basis"].max_order,
        "initialization": args.initialization,
        # Reuse input provenance, not the preceding experiment's
        # conductance change, evolution or interior reconstruction.
        "input_assumptions": {
            name: value
            for name, value in previous["assumptions"].items()
            if name
            in (
                "source",
                "reference_E",
                "reference_E_fidelity",
                "reference_B",
                "load_density",
                "input_filter",
            )
        },
        "model_assumptions": {
            "background": "Fixed axis-aligned dipole in the input coordinates; no background-field rate",
            "boundary": "Local full tangential impedance; dynamic outer Br; no remote return or exact transparency",
            "reference_interior": "First reduced equilibrium then the same incoming drive; not a MAGE volume reconstruction",
            "neutral_wind": "Zero in the reference and response",
            "time": "Zero-order-held native drive; original input knots and no extrapolation",
            "saved_rates": "Right-held input at interior knots; final endpoint retains the last interval's input",
            "gap_inertia": "Omitted; gap transit-time separation is not established by boundary density",
        },
        "sheet_conductance_S": {
            "component_order": ["Pedersen", "Hall"],
            "reference": reference_conductance,
            "response": response_conductance,
            "response_profile": "1 + latitude*cos(theta) + longitude*sin(theta)*cos(phi)",
            "response_contrast": args.conductance_contrast,
            "meaning": (
                "Two fixed loads, each initialized at its own equilibrium; no initial load switch"
                if args.initialization == "own-equilibrium"
                else "Instantaneous load change for a numerical step-response audit, not a slow-forcing assumption"
            ),
        },
        "table": str(args.table),
        "current_degree": currents.degree,
        "table_current_degree": table_currents.degree,
        "current_field_degree": field_basis.max_degree,
        "boundary_field_degree": boundary_basis.max_degree,
        "boundary_evaluation": "Analytic singular tails"
        if args.boundary_singularities
        else "Truncated SH",
        "energy_evaluation": "Volume table only; boundary-only refinements are not a full energy convergence test",
        "trace_energy_evaluation": "Surface-current integral"
        if args.trace_energy_order is not None
        else "Harmonic sum",
        "radial_table_panels": int(table["panels"]),
        "green_quadrature_order": int(table["green_order"]),
        "current_source_order": Q,
        "boundary_source_order": boundary_source_order,
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "cases": {},
    }
    saved = {
        "assembly_metadata_json": json.dumps(report),
        "times": times,
        "current_energy": Hc,
        "input/time_seconds": inputs,
        "input/voltage_coefficients": reference["voltage"],
        "input/tangential_magnetic_coefficients/linear": reference["magnetic"]["linear"],
    }
    if current_embedding is not None:
        saved["current_embedding"] = current_embedding
    degree = args.inner_degree
    if args.trace_space == "regional":
        Pu, grad_u, energy_tail, gradient_jump, jump_columns = regional_potential_traces(
            basis,
            degree,
            inner_radius=a,
            outer_radius=R,
            energy_degree=args.continuation
            if args.trace_energy_order is not None
            else args.energy_degree,
            quadrature_order=args.trace_quadrature,
            cap_degree=args.cap_degree,
            cap_coordinates=args.cap_coordinates,
            closed_coordinates=args.closed_coordinates,
        )
        if args.trace_energy_order is not None:
            # Replace only the free-space inner-potential energy sum.
            # The outer-image and cross-boundary terms below are still
            # the exact finite-gap harmonic continuation. No states or
            # boundary work are changed by this independent integral.
            sheet_energy = regional_sheet_energy(
                grad_u,
                degree,
                max_order,
                cap_degree=args.cap_degree,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=args.trace_energy_order,
                closed_coordinates=args.closed_coordinates,
            )
            free_weights = (
                a**3 / MU0 * 4 * np.pi * basis.n * (basis.n + 1) / (2 * basis.n + 1) ** 2
            )
            energy_tail = sheet_energy - Pu.T @ (free_weights[:, None] * Pu)
    else:
        Pu, grad_u = footprint_potential_traces(basis, degree, inner_radius=a, outer_radius=R)
        energy_tail = footprint_potential_energy_tail(
            basis, degree, args.energy_degree, inner_radius=a, outer_radius=R
        )
        gradient_jump = footprint_gradient_jumps(basis, degree, inner_radius=a, outer_radius=R)
        jump_columns = np.argmax(abs(gradient_jump), axis=-1)
    nu, nv = Pu.shape[1], Pv.shape[1]
    size = nu + count + nv
    U = take_linear_map((size,), np.arange(nu))
    J = take_linear_map((size,), np.arange(nu, nu + count))
    V = take_linear_map((size,), np.arange(nu + count, size))
    # Potential jump, zero-normal current field, upper potential.
    P = np.concatenate(
        (
            np.stack((Pu, np.zeros_like(Pu))),
            np.zeros((2, n, count)),
            np.stack((np.zeros_like(Pv), Pv)),
        ),
        axis=-1,
    )
    normal_array = normal_map(P)
    qi, qm = (as_linear_map(value) for value in normal_array)
    normals = as_linear_map(normal_array, input_shape=(size,))
    H = P.reshape(-1, size).T @ potential_energy(P).reshape(-1, size)
    H[nu : nu + count, nu : nu + count] = Hc
    H[:nu, :nu] += energy_tail
    if outer_energy_tail is not None:
        H[-nv:, -nv:] += outer_energy_tail
    print(
        "Normal energy assembled",
        report["trace_energy_evaluation"],
        perf_counter() - started,
        flush=True,
    )
    uniform_scaling = args.pedersen_scale == args.hall_scale and not any(args.conductance_contrast)
    WI, WM, response_work = (np.zeros_like(H) for _ in range(3))
    F = np.zeros((size, inputs.size))
    # Integrate every original point, bounding only the workspace.
    # Do not retain boundary maps with (point,state) axes globally.
    for first in range(0, grid.size, 256):
        part = slice(first, first + 256)
        points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
        Gu, Gv = grad_u(points), grad_v(points)
        bi, bm = current_field(points, a).to_array(), current_field(points, R).to_array()
        K = (
            np.concatenate(
                (
                    np.stack((Gu[1], -Gu[0])),
                    np.stack((-bi[2], bi[1])),
                    np.zeros((2, points.size, nv)),
                ),
                axis=-1,
            )
            / MU0
        )
        G = (
            np.concatenate(
                (
                    np.zeros((3, points.size, nu)),
                    np.stack((np.zeros_like(bm[0]), bm[2], -bm[1])),
                    np.concatenate((np.zeros((1, points.size, nv)), np.stack((-Gv[1], Gv[0])))),
                ),
                axis=-1,
            )
            / MU0
        )
        weights = grid.area_weights[part]
        WI -= np.einsum(
            "cpi,cpj,p->ij", K, electric(points, K)[1:], a * a * weights, optimize=True
        )
        WM -= np.einsum("cpi,cpj,p->ij", G, impedance(points)(G), R * R * weights, optimize=True)
        F -= np.einsum("cpi,cpt,p->it", G, drive[:, part], R * R * weights, optimize=True)
        if not uniform_scaling:
            response_work -= np.einsum(
                "cpi,cpj,p->ij",
                K,
                electric(points, K, response_conductance, varying=True)[1:],
                a * a * weights,
                optimize=True,
            )
    if uniform_scaling:
        # Uniform conductance scaling inverts the full resistance.
        response_work = WI / args.pedersen_scale
    W0, W1 = WI + WM, response_work + WM
    embedding = None
    if args.enforce_footprint_continuity:
        # Test the necessary Maxwell transmission condition using
        # this benchmark's fixed etaH/etaP and zero wind. Eliminate
        # only the chosen jump coordinates; do not fit a residual,
        # damp an eigenmode or alter any physical coefficient.
        etaP, etaH = conductance_to_resistance(*reference_conductance)
        cosine = np.sqrt(1 - a / R) * np.array([1, -1])
        hr = np.sign(M) * 2 * cosine / np.sqrt(1 + 3 * cosine**2)
        jump = np.zeros((2, currents.orders.size, size))
        jump[..., :nu] = -etaP * gradient_jump
        jump[..., nu + k : nu + k + junction_count] = (
            etaH * hr * np.array([1, -1]) / np.sqrt(a / R)
        )[:, None, None] * np.eye(currents.orders.size)[None]
        if grazing_orders.size:
            # Increasing-theta magnetic jumps are -beta/sin(theta_h)
            # at BOTH footprints, in each included Fourier phase.
            jump[..., nu + k + junction_count : nu + count] = (
                -etaH
                * hr[:, None, None]
                / np.sqrt(a / R)
                * (currents.orders[:, None] == grazing_orders[None])
            )
        jump = jump.reshape(-1, size)
        removed = jump_columns.ravel()
        keep = np.setdiff1d(np.arange(size), removed)
        embedding = np.eye(size)[:, keep]
        embedding[removed] = -solve(jump[:, removed], jump[:, keep])
        H, W0, W1 = (embedding.T @ value @ embedding for value in (H, W0, W1))
        F = embedding.T @ F
        coordinates = as_linear_map(embedding)
        U, J, V, qi, qm, normals = (value @ coordinates for value in (U, J, V, qi, qm, normals))
        size = embedding.shape[1]
        saved["state_embedding"] = embedding
    # Direct approximation of the continuum magnetic-energy equation.
    # Green integration and field tabulation have separate errors.
    # This experiment does not drop C inside the old DipoleGap model.
    # H=L L^T, z=L^T x: U=|z|²/2. This is an exact coordinate
    # change, not an energy cutoff or regularization. The physical
    # trace/current amplitudes can be poorly scaled at high degree;
    # solve the equilibrium and evolve in the magnetic-energy norm.
    groups = [np.arange(size)]
    if args.trace_space == "regional" and not args.conductance_contrast[1] and embedding is None:
        labels = regional_state_orders(
            currents,
            degree,
            degree if args.cap_degree is None else args.cap_degree,
            outer_basis,
            grazing_orders,
            equatorial=outer_energy_tail is not None,
        )
        groups = [np.flatnonzero(labels == m) for m in range(max_order + 1)]
        off_block = labels[:, None] != labels
        # Check the physical forms before whitening: a global
        # Cholesky can amplify roundoff between unrelated m sectors.
        # The symmetry is analytic, not inferred by dropping small
        # entries. Diagonal scaling gives every coordinate unit norm.
        scale = np.sqrt(np.diag(H))
        symmetry_error = []
        for matrix in (H, W0, W1):
            normalized = matrix / scale[:, None] / scale[None, :]
            symmetry_error.append(
                float(np.linalg.norm(normalized[off_block]) / np.linalg.norm(normalized))
            )
        if max(symmetry_error) > 1e-10:
            raise ValueError(
                f"Axisymmetric forms do not separate ({symmetry_error}): "
                "check longitude quadrature."
            )
        report["fourier_off_block_relative_norm"] = symmetry_error
        report["fourier_symmetry_forms"] = ["magnetic energy", "reference work", "response work"]
    report["evolution_block_sizes"] = [len(group) for group in groups]
    report["evolution_block_meaning"] = (
        "Exact |m| separation for axisymmetric loads; both real phases retained."
        if len(groups) > 1
        else "Full coupled state."
    )
    L, A0_energy, A1_energy = (np.zeros_like(H) for _ in range(3))
    drive_energy, initial = np.empty_like(F), np.empty((size, 2))
    for group in groups:
        block = np.ix_(group, group)
        factor = cholesky(H[block], lower=True)
        L[block] = factor
        for W, A in ((W0, A0_energy), (W1, A1_energy)):
            work = solve_triangular(factor, W[block], lower=True)
            A[block] = solve_triangular(factor, work.T, lower=True).T
        drive_energy[group] = solve_triangular(factor, F[group], lower=True)
        initial[group, 0] = solve(A0_energy[block], -drive_energy[group, 0])
        initial[group, 1] = (
            solve(A1_energy[block], -drive_energy[group, 0])
            if args.initialization == "own-equilibrium"
            else initial[group, 0]
        )
    original_energy, response_energy = (np.empty((size, times.size)) for _ in range(2))
    for group in groups:
        for load, (matrix, values) in enumerate(
            ((A0_energy, original_energy), (A1_energy, response_energy))
        ):
            values[group] = evolve_gap_history(
                as_linear_map(matrix[np.ix_(group, group)]),
                inputs,
                drive_energy[group],
                initial[group, load],
                times,
            )
        print("Evolved block", len(group), "seconds", perf_counter() - started, flush=True)
    if args.input_cadence_strides is not None:
        report["input_cadence"] = {
            name: input_cadence_report(
                as_linear_map(A),
                inputs,
                drive_energy,
                initial[:, load],
                times,
                strides=args.input_cadence_strides,
            )
            for load, (name, A) in enumerate((("reference", A0_energy), ("response", A1_energy)))
        }
    original, response = (
        solve_triangular(L.T, z, lower=False) for z in (original_energy, response_energy)
    )
    rate0, rate1 = (
        solve_triangular(L.T, A @ z + drive_energy[:, held], lower=False)
        for A, z in ((A0_energy, original_energy), (A1_energy, response_energy))
    )
    # Saved operators still act on the documented physical coordinates.
    A0, A1 = (solve_triangular(L.T, A @ L.T, lower=False) for A in (A0_energy, A1_energy))
    f = solve_triangular(L.T, drive_energy, lower=False)
    label = str(degree)
    saved.update(
        {
            f"{label}/{key}": value
            for key, value in [
                ("Pu", Pu),
                ("Pv", Pv),
                ("H", H),
                ("A0", A0),
                ("A1", A1),
                ("forcing", f),
                ("reference", original),
                ("response", response),
                ("reference_rate", rate0),
                ("response_rate", rate1),
            ]
        }
    )
    # A distinct checkpoint cannot masquerade as a completed audit
    # or replace arrays paired with an older report on interruption.
    arrays_path = args.output.with_suffix(".npz")
    checkpoint = arrays_path.with_name(arrays_path.stem + "-assembly.npz")
    report["assembly_and_history_seconds"] = perf_counter() - started
    saved["assembly_metadata_json"] = json.dumps(report)
    np.savez(checkpoint, **saved)
    print("Native history assembled", perf_counter() - started, flush=True)
    if args.assembly_only:
        return report

    def field(points, radius):
        """Continue the potentials, retaining their actual gradients."""
        normal = (
            gap_boundary_field_operator(solid, points, radius, inner_radius=a, outer_radius=R)
            @ normals
        )
        r = np.broadcast_to(radius, (points.size,))
        # Apply the continuation to the requested state before the
        # SH gradient, rather than materializing every trace column.
        tangential = take_linear_map((3, points.size), [1, 2], axis=0).adjoint()
        for boundary, continuation, gradient, coordinates in (
            (a, Pu, grad_u, U),
            (R, Pv, grad_v, V),
        ):
            if not np.any(r == boundary) or (boundary == R and outer_energy_tail is None):
                continue
            missing = as_linear_map(gradient(points)) - (
                basis.surface_gradient_operator(points, persist=False)
                @ as_linear_map(continuation)
            )
            at_boundary = diagonal_linear_map(np.broadcast_to(r == boundary, (2, points.size)))
            normal = normal - tangential @ at_boundary @ missing @ coordinates
        return normal + current_field(points, radius) @ J

    gap = SimpleNamespace(
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        basis=basis,
        shell_edges=edges,
        field_operator=field,
        inner_Br_operator=qi,
        outer_Br_operator=qm,
    )
    q0 = qi(original[:, -1])

    def sheet_delta(points, dK):
        """Subtract the unmodified reference sheet law."""
        b = field(points, a)(original[:, -1])
        below = basis.surface_gradient_operator(points)(q0 / basis.n)
        K0 = np.stack((-(b[2] - below[1]), b[1] - below[0])) / MU0
        return electric(points, K0 + dK, response_conductance, varying=True) - electric(points, K0)

    def upper_delta(points, dB):
        """Superpose the load response and recover ideal radial E."""
        E = impedance(points)(np.stack((np.zeros_like(dB[0]), dB[2], -dB[1])) / MU0)
        return np.stack((-0.5 * np.tan(np.deg2rad(points.theta)) * E[1], E[1], E[2]))

    theta_breaks = (
        np.linspace(0, 180, args.ribbon_theta_intervals + 1)[1:-1]
        if args.ribbon_theta_intervals is not None
        else None
    )
    ribbon = impedance_ribbon_residuals(
        gap,
        response[:, -1] - original[:, -1],
        rate1[:, -1] - rate0[:, -1],
        sheet_electric=sheet_delta,
        boundary_electric=upper_delta,
        order=args.ribbon_order,
        derivative_step=args.derivative_step,
        # This optional attribution assumes a Fourier-limited E.
        # Longitude-dependent resistance is not Fourier limited;
        # the ordinary ribbon and pointwise checks still use it exactly.
        trace_order=None if args.conductance_contrast[1] else args.trace_order,
        theta_breaks=theta_breaks,
    )
    print("Ribbon checks complete", perf_counter() - started, flush=True)
    # Check both total fields as well as their correction. Subtracting
    # two histories first can conceal a shared equilibrium error.
    final_states = np.stack((original[:, -1], response[:, -1]), axis=-1)
    final_rates = np.stack((rate0[:, -1], rate1[:, -1]), axis=-1)

    def total_sheet_electric(samples):
        B = field(samples, a)(final_states)
        below = basis.surface_gradient_operator(samples)(qi(final_states) / basis.n[:, None])
        K = np.stack((-(B[2] - below[1]), B[1] - below[0])) / MU0
        return np.stack(
            (
                electric(samples, K[..., 0]),
                electric(samples, K[..., 1], response_conductance, varying=True),
            ),
            axis=-1,
        )

    def total_upper_electric(samples):
        """Both upper load laws with the unchanged incoming drive."""
        B = field(samples, R)(final_states)
        Z = impedance(samples)
        native_E, native_B = reference_fields(reference, samples, R, "linear")
        incoming = native_E - Z(
            np.stack((np.zeros_like(native_B[0]), native_B[2], -native_B[1])) / MU0
        )
        E = Z(np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0) + incoming[..., held[-1], None]
        E[0] = -0.5 * np.tan(np.deg2rad(samples.theta))[:, None] * E[1]
        return E

    flux, longitude = np.asarray(ribbon["flux_labels"]), np.asarray(ribbon["longitudes_deg"])
    inner_theta = np.rad2deg(np.arcsin(np.sqrt(flux)))
    inner_theta[3:6] = 180 - inner_theta[3:6]
    outer_theta = np.rad2deg(np.arcsin(np.sqrt(flux[:6] * R / a)))
    outer_theta[3:] = 180 - outer_theta[3:]
    boundary_totals = {}
    for name, radius, angles, azimuths, normal_operator in (
        (
            "inner",
            a,
            np.r_[inner_theta, 180 - inner_theta[6:]],
            np.r_[longitude, longitude[6:]],
            qi,
        ),
        ("outer", R, outer_theta, longitude[:6], qm),
    ):
        points = SphericalGrid(theta=angles, phi=azimuths)
        boundary_electric = total_sheet_electric if radius == a else total_upper_electric
        normal_rate = np.asarray(
            basis.scalar_evaluation_operator(points)(normal_operator(final_rates))
        )
        normal_evaluation = {"method": "harmonic", "continuation_degree": basis.max_degree}
        if radius == a and args.inner_normal_tolerance is not None:
            # The same physical potential has a slowly convergent normal
            # SH trace. Integrate its singular Newton layer directly;
            # retain only the smooth finite-gap image in harmonics.
            newton, estimates = regional_newton_trace(
                U(final_rates),
                points,
                degree,
                max_order,
                inner_radius=a,
                outer_radius=R,
                cap_degree=args.cap_degree,
                cap_coordinates=args.cap_coordinates,
                closed_coordinates=args.closed_coordinates,
                relative_tolerance=args.inner_normal_tolerance,
            )
            n = basis.n
            smooth = (n * n / (2 * n + 1) * (a / R) ** (2 * n + 1))[:, None] * (
                Pu @ U(final_rates)
            )
            smooth -= (n * (a / R) ** (n - 1))[:, None] * (Pv @ V(final_rates))
            normal_evaluation.update(
                method="Newton integral plus harmonic finite-gap image",
                relative_quadrature_tolerance=args.inner_normal_tolerance,
                integration_error_estimates=estimates.tolist(),
                harmonic_rate_T_per_s=normal_rate.tolist(),
            )
            normal_rate = newton + basis.scalar_evaluation_operator(points)(smooth)
        curl = surface_electric_curl(
            lambda samples, radii, evaluate=boundary_electric: evaluate(samples),
            points,
            radius,
            derivative_step=args.derivative_step,
        )
        normal_rate = np.column_stack((normal_rate, normal_rate[:, 1] - normal_rate[:, 0]))
        curl = np.column_stack((curl, curl[:, 1] - curl[:, 0]))
        checked = {}
        for i, state_name in enumerate(("reference", "response", "correction")):
            residual = normal_rate[:, i] + curl[:, i]
            scale = np.linalg.norm(normal_rate[:, i])
            checked[state_name] = {
                "radial_rate_T_per_s": normal_rate[:, i].tolist(),
                "radial_curl_E_T_per_s": curl[:, i].tolist(),
                "radial_residual_T_per_s": residual.tolist(),
                "residual_rms_T_per_s": float(np.sqrt(np.mean(residual**2))),
                "rate_rms_T_per_s": float(np.sqrt(np.mean(normal_rate[:, i] ** 2))),
                "relative_to_rate": float(np.linalg.norm(residual) / scale) if scale else None,
            }
        boundary_totals[name] = {
            "theta_deg": angles.tolist(),
            "phi_deg": azimuths.tolist(),
            "derivative_step_radians": args.derivative_step,
            "radial_direction": "outward from Earth's center",
            "normal_evaluation": normal_evaluation,
            "states": checked,
        }
    print("Total boundary checks complete", perf_counter() - started, flush=True)
    upper_weak_faraday = None
    if args.upper_faraday_tests is not None:
        test_degree, quadrature = args.upper_faraday_tests
        # Separate hemispheres resolve the grazing trace without
        # sampling on its interface. This is not the assembly grid.
        nodes, weights = roots_legendre(quadrature)
        mu = np.r_[-(nodes + 1) / 2, (nodes + 1) / 2]
        count_phi = 2 * max_order + 1
        test_grid = SphericalGrid(
            theta=np.repeat(np.rad2deg(np.arccos(mu)), count_phi),
            phi=np.tile(17 + np.arange(count_phi) * 360 / count_phi, mu.size),
            area_weights=np.repeat(np.tile(weights / 2, 2), count_phi) * 2 * np.pi / count_phi,
        )
        normal_rates, tangential_electric = [], []
        qdot = qm(final_rates)
        for start in range(0, test_grid.size, 256):
            part = slice(start, start + 256)
            points = SphericalGrid(theta=test_grid.theta[part], phi=test_grid.phi[part])
            normal_rates.append(basis.scalar_evaluation_operator(points, persist=False)(qdot))
            tangential_electric.append(total_upper_electric(points)[1:])
        checked = spherical_weak_faraday(
            test_grid,
            np.concatenate(normal_rates),
            np.concatenate(tangential_electric, axis=1),
            inner_radius=R,
            degree=test_degree,
            max_order=max_order,
        )
        upper_weak_faraday = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in checked.items()
        }
        upper_weak_faraday.update(
            state_order=["reference", "response"],
            quadrature_per_hemisphere=quadrature,
            meaning="Independent finite SH tests, not a bound on the untested tail or a projection of the solution",
        )
        print("Upper weak Faraday checks complete", perf_counter() - started, flush=True)
    interior_faraday = None
    if args.interior_faraday:
        # Evaluate both totals and their correction on the same
        # quadrature. A shared error must not cancel before checking it.
        rates = np.column_stack((final_rates, final_rates[:, 1] - final_rates[:, 0]))

        def seed_electric(points):
            E = total_sheet_electric(points)
            return np.concatenate((E, (E[..., 1] - E[..., 0])[..., None]), axis=-1)

        interior_faraday = dipole_faraday_residuals(
            lambda points, radius: field(points, radius)(rates),
            seed_electric,
            SphericalGrid(theta=[25, 75, 100, 155], phi=[17, 73, 153, 291]),
            a + (R - a) * np.array([0.23, 0.43, 0.69, 0.36]),
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
            quadrature_order=args.ribbon_order,
            derivative_step=args.derivative_step,
            radial_breaks=edges[1:-1],
            theta_breaks=theta_breaks,
        )
        interior_faraday = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in interior_faraday.items()
        }
        interior_faraday["state_order"] = ["reference", "response", "correction"]
    # Fixed off-interface radii/latitudes, with enough independent
    # longitudes to resolve every retained current mode's squared
    # norm. Differentiate the actual field (including radial
    # interpolation), not its source. Longitude starts off-grid.
    probe_r, probe_theta, probe_phi = np.meshgrid(
        a + (R - a) * np.array([0.2, 0.5, 0.8]),
        [20, 40, 80, 100, 140, 160],
        17 + np.arange(2 * max_order + 1) * 360 / (2 * max_order + 1),
        indexing="ij",
    )
    probes = SphericalGrid(theta=probe_theta, phi=probe_phi)
    correction_current = J(response[:, -1] - original[:, -1])
    # Include the regular cap current carried by the terminating
    # modes too; only their delta sheets vanish at these probes.
    source_curl = MU0 * currents.current_operator(probes, probe_r.ravel())(correction_current[:k])
    if grazing_orders.size:
        source_curl += MU0 * grazing_volume_current_operator(
            grazing_orders, probes, probe_r.ravel(), inner_radius=a, outer_radius=R
        )(correction_current[k + junction_count :])
    source_norm = np.linalg.norm(source_curl)
    volume = {
        "meaning": "Off-interface current-field correction; excludes the curl-free normal-potential field",
        "theta_deg": probe_theta.ravel().tolist(),
        "phi_deg": probe_phi.ravel().tolist(),
        "radii_m": probe_r.ravel().tolist(),
        "checks": [],
    }
    for step in (args.derivative_step, args.derivative_step / 2):
        checked = dipole_magnetic_residuals(
            lambda points, radius: current_field(points, radius)(correction_current),
            probes,
            probe_r.ravel(),
            derivative_step=step,
        )
        current_error = checked["curl_T_per_m"] - source_curl
        checked.update(
            curl_source_T_per_m=source_curl,
            curl_residual_T_per_m=current_error,
            curl_residual_relative_to_source=float(np.linalg.norm(current_error) / source_norm)
            if source_norm
            else None,
        )
        volume["checks"].append(
            {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in checked.items()
            }
        )
    print("Volume current checks complete", perf_counter() - started, flush=True)
    growth = float(
        eigh(A1_energy.T + A1_energy, eigvals_only=True, subset_by_index=[size - 1] * 2)[0]
    )
    # Distributional surface Faraday also requires continuous E_phi
    # at each fixed footprint: this state contains no delta-function Br.
    # Finite SH fields and the integrable volume current are continuous;
    # only the junction and |mu-mu_h| trace contribute jumps.
    sheet_states = np.stack((original[:, -1], response[:, -1]), axis=-1)
    if embedding is not None:
        sheet_states = embedding @ sheet_states
    gradient_jump = gradient_jump @ sheet_states[:nu]
    cosine = np.sqrt(1 - a / R) * np.array([1, -1])
    hr = np.sign(M) * 2 * cosine / np.sqrt(1 + 3 * cosine**2)
    magnetic_jump = (
        np.array([1, -1])[:, None, None]
        * sheet_states[nu + k : nu + k + junction_count]
        / np.sqrt(a / R)
    )
    if grazing_orders.size:
        grazing_phase = currents.orders[:, None] == grazing_orders[None]
        magnetic_jump -= (
            grazing_phase @ sheet_states[nu + k + junction_count : nu + count]
        ) / np.sqrt(a / R)
    etaP, etaH = conductance_to_resistance(
        *np.asarray((reference_conductance, response_conductance)).T
    )
    electric_jump = (etaH * hr[:, None, None] * magnetic_jump - etaP * gradient_jump) / MU0
    jump_phi = np.arange(longitude_points) * 360 / longitude_points
    phase_angle = abs(currents.orders[:, None]) * np.deg2rad(jump_phi)
    phases = np.where(currents.orders[:, None] < 0, np.sin(phase_angle), np.cos(phase_angle))
    jump_grid = SphericalGrid(
        theta=np.broadcast_to(np.rad2deg(np.arccos(cosine))[:, None], (2, longitude_points)),
        phi=np.broadcast_to(jump_phi, (2, longitude_points)),
    )
    jump_samples = np.stack(
        (
            electric_jump[..., 0] @ phases,
            electric_jump[..., 1] @ phases / conductance_profile(jump_grid).reshape(2, -1),
        ),
        axis=-1,
    )
    jump_samples = np.concatenate((jump_samples, np.diff(jump_samples, axis=-1)), axis=-1)
    electric_jump = np.concatenate((electric_jump, np.diff(electric_jump, axis=-1)), axis=-1)
    jumps = {}
    for index, name in enumerate(("reference", "response", "correction")):
        jumps[name] = {
            "E_phi_jump_coefficients_V_m": electric_jump[..., index].tolist()
            if index == 0 or not any(args.conductance_contrast)
            else None,
            "E_phi_jump_samples_V_m": jump_samples[..., index].tolist(),
            "longitude_rms_V_m": np.sqrt(np.mean(jump_samples[..., index] ** 2, axis=1)).tolist(),
        }
    report["cases"][label] = {
        "state_count": size,
        "max_relative_energy_growth_per_s": growth,
        "ribbon": ribbon,
        "total_boundary_faraday": boundary_totals,
        "upper_weak_faraday": upper_weak_faraday,
        "interior_faraday": interior_faraday,
        "volume_magnetic": volume,
        "footprint_electric_jump": {
            "quantity": "final sheet electric field; each total and their correction",
            "orientation": "increasing colatitude; north then south footprint",
            "signed_fourier_orders": currents.orders.tolist(),
            "phi_deg": jump_phi.tolist(),
            "states": jumps,
        },
    }
    checkpoint.replace(arrays_path)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "degree": degree,
                "seconds": perf_counter() - started,
                "growth": growth,
                "caps": ribbon["caps"],
                "closed": ribbon["closed"],
            }
        ),
        flush=True,
    )

    return report


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
