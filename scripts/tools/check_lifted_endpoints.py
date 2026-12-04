"""Independent endpoint Faraday checks of the lifted native history.

The two total solutions share the prescribed m=6 incoming datum. Lower
and upper electric fields use their own sheet/impedance laws. Magnetic
rates come from the saved ODE rates, including BOTH current-potential
lifts. No endpoint equation supplies a magnetic rate. This diagnostic
does not re-solve the history or enable Simulation. Optional ribbon
and volume checks reconstruct the SAME lifted magnetic rate, including
both current-potential lifts and independent upper coordinates.
--potential-only replays just the potential ribbon contribution; it
does not report an endpoint mapping residual or repeat current fields.
"""

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.check_boundary_lifting import (
    lifted_history_samples,
    prepare_lifted_potential_field,
    upper_history_extension,
)
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_impedance import (
    _ribbon_field_values,
    dipole_faraday_residuals,
    surface_electric_curl,
)
from scripts.tools.check_gap_reconstruction import (
    potential_trace_operators,
    prepare_current_layer_field,
    spherical_vector_derivatives,
)
from scripts.tools.check_grazing_current import (
    grazing_toroidal_field,
    grazing_volume_current_operator,
)
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import sheet_electric_field
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    prepare_regional_potential_field,
    regional_newton_trace,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def separator_ribbon_endpoints(radius_ratio, offsets, order):
    """Approach cap and closed limits without crossing a sheet.

    Offsets are positive fractional distances from f=a/R in the label
    f=a*sin(theta)**2/r. Retain both real Fourier phases. The closed
    ribbon runs north to south; each cap runs from its own ionosphere
    to the upper sphere. In particular, the southern seed must not be
    replaced by the northern one across the connectivity change.
    """
    offsets = np.asarray(offsets, dtype=float)
    if (
        offsets.ndim != 1
        or not offsets.size
        or not np.all(
            np.isfinite(offsets) & (offsets > 0) & (offsets < min(1, 1 / radius_ratio - 1))
        )
    ):
        raise ValueError("Use positive separator offsets with both labels strictly inside (0,1).")
    flux = radius_ratio * (1 + np.array([-1, -1, 1])[:, None] * offsets)
    flux = np.repeat(flux.ravel(), 2)
    phi = np.tile([0, 90 / order], 3 * offsets.size)
    closed = flux > radius_ratio
    start = np.rad2deg(np.arcsin(np.sqrt(flux)))
    end = np.empty_like(start)
    end[closed] = 180 - start[closed]
    end[~closed] = np.rad2deg(np.arcsin(np.sqrt(flux[~closed] / radius_ratio)))
    south = slice(2 * offsets.size, 4 * offsets.size)
    start[south], end[south] = 180 - start[south], 180 - end[south]
    return flux, phi, start, end, closed


def dipole_boundary_clearance(grid, radii, *, inner_radius, outer_radius):
    """Distance to a pole or nonsmooth boundary trace, in radians.

    The inner sphere has the two cap/closed footprints. The outer
    sphere has the grazing equator. A local curl stencil must stay
    on one side; crossing a trace measures a different distributional
    quantity, not the pointwise Faraday equation at its centre.
    """
    r = np.broadcast_to(radii, (grid.size,))
    if not np.all((r == inner_radius) | (r == outer_radius)):
        raise ValueError("Use points on the inner or outer boundary sphere.")
    theta = np.deg2rad(grid.theta)
    footprint = np.arcsin(np.sqrt(inner_radius / outer_radius))
    lower_distance = np.minimum(abs(theta - footprint), abs(theta - (np.pi - footprint)))
    interior_distance = np.where(r == inner_radius, lower_distance, abs(theta - np.pi / 2))
    return np.minimum(interior_distance, np.minimum(theta, np.pi - theta))


def main():
    """Compare independently reconstructed rates and boundary curls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--lift-degree", type=int, default=5120)
    parser.add_argument("--normal-degrees", type=int, nargs="+", default=[2048, 4096, 5120])
    parser.add_argument("--derivative-steps", type=float, nargs="+", default=[1e-4, 5e-5, 2.5e-5])
    parser.add_argument("--sample-indices", type=int, nargs="+")
    parser.add_argument("--upper-extension", type=Path)
    parser.add_argument("--upper-degree", type=int, default=384)
    parser.add_argument("--subspace-history", type=Path)
    parser.add_argument(
        "--subspace-level", type=int, nargs=4, metavar=("CURRENT", "CLOSED", "CAP", "UPPER")
    )
    parser.add_argument("--newton-tolerance", type=float, default=1e-9)
    parser.add_argument("--upper-test-degrees", type=int, nargs="+")
    parser.add_argument("--upper-quadratures", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--mapped-electric", action="store_true")
    parser.add_argument("--potential-only", action="store_true")
    parser.add_argument(
        "--volume",
        nargs="?",
        const="faraday",
        choices=("magnetic", "faraday"),
        help="Check volume Ampere/divergence only, or also reconstruct and differentiate E.",
    )
    parser.add_argument("--interface", action="store_true")
    parser.add_argument(
        "--separator-offsets",
        type=float,
        nargs="+",
        help="Replace the nine ordinary ribbons by both cap and closed limits of the separator.",
    )
    parser.add_argument("--ribbon-order", type=int, default=8)
    parser.add_argument("--theta-intervals", type=int, default=16)
    parser.add_argument("--flux-order", type=int, default=32)
    parser.add_argument("--surface-order", type=int, default=160)
    parser.add_argument("--image-order", type=int, default=64)
    parser.add_argument("--image-degree", type=int, default=192)
    parser.add_argument("--current-cache-size", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.potential_only and (not args.mapped_electric or args.volume):
        parser.error("--potential-only requires --mapped-electric without --volume.")
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.normal_degrees) < 1024 or max(args.normal_degrees) > 5120:
        parser.error("Current-field cutoffs must lie between 1024 and the saved table's 5120.")
    started = perf_counter()
    data, samples, x, xd, sources = lifted_history_samples(
        args.history, args.lift_degree, both_rate_limits=True
    )
    extension = None
    if args.upper_extension is not None:
        if args.lift_degree != 5120:
            parser.error("Upper re-solves use the original lift-degree-5120 history.")
        x, xd, extension = upper_history_extension(
            args.upper_extension, args.history, samples, degree=args.upper_degree
        )
        sources.append(args.upper_extension)
    if args.subspace_history is not None or args.subspace_level is not None:
        if (
            args.subspace_history is None
            or args.subspace_level is None
            or args.upper_degree != 192
        ):
            parser.error("Select a subspace checkpoint and level of the degree-192 parent.")
        if extension is None or not np.array_equal(extension["extra_degree"], [-1, -1]):
            parser.error("Subspace histories require the original two-cusp upper extension.")
        with np.load(args.subspace_history) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            if not metadata["completed"] or metadata["samples"] != samples:
                raise ValueError("Use a completed subspace re-solve on the same clock.")
            if args.subspace_level not in metadata["levels"]:
                raise ValueError("The requested level is not in the subspace checkpoint.")
            np.testing.assert_array_equal(metadata["levels"][-1], [32, 128, 64, 192])
            prefix = "_".join(map(str, args.subspace_level))
            state, rate = (saved[prefix + "/" + key] for key in ("state", "rate"))
        if state.shape != (len(x) + 2, len(samples), 2) or rate.shape != state.shape:
            raise ValueError("Keep the complete parent coordinates, both cusps and both totals.")
        x, xd = state[:-2], rate[:-2]
        extension["extra_state"], extension["extra_rate"] = state[-2:], rate[-2:]
        sources.append(args.subspace_history)
    if args.sample_indices is not None:
        if not all(0 <= i < len(samples) for i in args.sample_indices):
            parser.error("Sample indices refer to the thirty two-sided rate samples.")
        samples = [samples[i] for i in args.sample_indices]
        x, xd = x[:, args.sample_indices], xd[:, args.sample_indices]
        if extension is not None:
            for name in ("extra_state", "extra_rate"):
                extension[name] = extension[name][:, args.sample_indices]
    # Keep both total loads, not the matched-domain experiment.
    batch = (len(samples), 2)
    x, xd = (v[..., :2].reshape(len(v), -1) for v in (x, xd))
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = 6
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    U, V = data["Pu"].shape[1], data["Pv"].shape[1]
    J = len(data["current_indices"])
    uids, jids = data["inner_indices"], data["current_indices"]
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), currents.orders, equatorial=True, signed=True
    )
    nv = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(labels) - nv)
    _, lower_gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(m, m),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=m,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    regional_rate = np.zeros((jumps.shape[-1], xd.shape[1]))
    regional_rate[uids] = xd[:U]
    basis = SHBasis(max(args.normal_degrees), m)
    upper_projection, upper_gradient, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=basis.max_degree, columns=vids
    )
    upper_rate = upper_projection @ xd[-V:]
    upper_projection_difference = float(
        np.max(abs(upper_projection[basis.n <= 1024] - data["Pv"]))
    )
    del upper_projection
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    table_path = Path(
        "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
    )
    sources.append(table_path)
    with np.load(table_path) as table:
        table_basis = SHBasis(int(table["degree"]), m)
        if not np.array_equal(table["current_indices"], jids[: len(table["current_indices"])]):
            raise ValueError("The boundary table must use the saved current ordering.")
        volume = table["tangential"][:, table_basis.n <= basis.max_degree]
        p = current_boundary_potential(
            currents,
            basis,
            volume,
            quadrature_order=int(table["source_order"]),
            grazing_orders=currents.orders,
        )
        count = volume.shape[-1]
        columns = np.r_[np.arange(count), count + jids[count:] - currents.coefficient_count]
        current_trace = p[..., columns] @ xd[U : U + J]
        q = np.asarray(normal(current_trace))
    del volume, p
    continuation = SHBasis(1024, m)
    n = np.asarray(continuation.n)
    u, v = data["Pu"] @ xd[:U], upper_rate[basis.n <= 1024]
    retained = basis.n <= 1024
    q[0, retained] += (n**2 / (2 * n + 1) * (a / R) ** (2 * n + 1))[:, None] * u
    q[0, retained] -= (n * (a / R) ** (n - 1))[:, None] * v
    q[1, retained] += (n * (a / R) ** (n + 2))[:, None] * u
    q[1] -= np.asarray(basis.n)[:, None] * upper_rate
    if extension is not None:
        extra_basis = SHBasis(args.upper_degree, m)
        harmonic = np.flatnonzero(extension["extra_degree"] > 0)
        cusp_columns = np.flatnonzero(extension["extra_degree"] == -1)
        if harmonic.size + cusp_columns.size != len(extension["extra_degree"]):
            raise ValueError("Use harmonic degrees or the recorded -1 quadratic-cusp marker.")
        extra_state, extra_rate = (
            extension[name].reshape(len(extension["extra_degree"]), -1)
            for name in ("extra_state", "extra_rate")
        )
        if cusp_columns.size:
            if not np.array_equal(extension["extra_order"][cusp_columns], [m, -m]):
                raise ValueError("Use canonical cosine/sine cusp coordinates.")
            cusp, cusp_gradient = equatorial_quadratic_traces(basis, 192, m)
            cusp_rate = cusp @ extra_rate[cusp_columns]
            n = np.asarray(basis.n)
            q[0] -= (n * (a / R) ** (n - 1))[:, None] * cusp_rate
            q[1] -= n[:, None] * cusp_rate
            upper_rate += cusp_rate

        if harmonic.size:
            phases = np.r_[extra_basis.cosine_order.ravel(), -extra_basis.sine_order.ravel()]
            extra_ids = [
                np.flatnonzero((extra_basis.n == n) & (phases == order))[0]
                for n, order in zip(
                    extension["extra_degree"][harmonic],
                    extension["extra_order"][harmonic],
                    strict=True,
                )
            ]
            phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
            ids = [
                np.flatnonzero((basis.n == n) & (phases == order))[0]
                for n, order in zip(
                    extension["extra_degree"][harmonic],
                    extension["extra_order"][harmonic],
                    strict=True,
                )
            ]
            n = extension["extra_degree"][harmonic]
            q[0, ids] -= (n * (a / R) ** (n - 1))[:, None] * extra_rate[harmonic]
            q[1, ids] -= n[:, None] * extra_rate[harmonic]
            upper_rate[ids] += extra_rate[harmonic]

        def extra_gradient(grid):
            """Keep appended harmonics and cusps in checkpoint order."""
            gradient = np.empty((2, grid.size, len(extension["extra_degree"])))
            if harmonic.size:
                gradient[..., harmonic] = np.asarray(
                    extra_basis.surface_gradient_array(grid, persist=False)
                )[..., extra_ids]
            if cusp_columns.size:
                gradient[..., cusp_columns] = cusp_gradient(grid)
            return gradient

    etaP, etaH = np.array(
        [
            conductance_to_resistance(*meta["sheet_conductance_S"][name])
            for name in ("reference", "response")
        ]
    ).T
    input_basis = SHBasis(meta["input_degree"], meta["input_order"])
    voltage = data["input/voltage_coefficients"].copy()
    magnetic = data["input/tangential_magnetic_coefficients/linear"].copy()
    voltage[input_basis.m != m] = 0
    magnetic[:, input_basis.m != m] = 0
    reference = dict(basis=input_basis, voltage=voltage, magnetic={"linear": magnetic})
    intervals = np.array([sample["input_interval_index"] for sample in samples])

    def electric(points, radii):
        """Endpoint laws with the current CF gradients cancelled."""
        radii = np.broadcast_to(radii, (points.size,))
        result = np.empty((3, points.size) + batch)
        if not np.all((radii == a) | (radii == R)):
            raise ValueError("Endpoint laws are defined on the two bounding spheres.")
        for radius in (a, R):
            ids = np.flatnonzero(radii == radius)
            for first in range(0, len(ids), 128):
                selected = ids[first : first + 128]
                grid = SphericalGrid(theta=points.theta[selected], phi=points.phi[selected])
                th, ph = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
                rho = np.full(grid.size, radius / a)
                B = (
                    np.concatenate(
                        (
                            currents.toroidal_field_operator(
                                grid, radius, quadrature_order=256
                            ).to_array(),
                            _junction_toroidal_field(currents.orders, th, ph, rho, R / a),
                            grazing_toroidal_field(currents.orders, th, ph, rho, R / a),
                        ),
                        axis=-1,
                    )[..., jids]
                    @ x[U : U + J]
                )
                if radius == a:
                    trace = B[1:] - lower_gradient(grid)[..., uids] @ x[:U]
                    K = np.stack((-trace[1], trace[0])) / MU0
                    E = sheet_electric_field(
                        grid, K, M, np.tile(etaP, len(samples)), np.tile(etaH, len(samples))
                    )
                    E[..., 1::2] /= (1 + settings["conductance_contrast"][0] * np.cos(th))[:, None]
                    result[1:, selected] = E.reshape((2, grid.size) + batch)
                    result[0, selected] = -0.5 * np.tan(th)[:, None, None] * result[1, selected]
                else:
                    B[1:] -= upper_gradient(grid) @ x[-V:]
                    if extension is not None:
                        B[1:] -= extra_gradient(grid) @ extra_state
                    B0 = M / R**3 * np.stack((2 * np.cos(th), np.sin(th), np.zeros_like(th)))
                    Z = alfven_impedance_operator(
                        B0,
                        native["load_mass_density_kg_m3"],
                        np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape),
                        boris_speed=native["boris_speed_m_s"],
                    )
                    g = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
                    E0, B0ref = reference_fields(reference, grid, R, "linear")
                    g0 = np.stack((np.zeros_like(B0ref[0]), B0ref[2], -B0ref[1])) / MU0
                    drive = E0 - Z(g0)
                    E = Z(g).reshape((3, grid.size) + batch) + drive[:, :, intervals, None]
                    E[0] = -0.5 * np.tan(th)[:, None, None] * E[1]
                    result[:, selected] = E
        return result

    fc = a / R
    flux = np.r_[fc * np.tile([0.15, 0.55, 0.88], 2), fc + (1 - fc) * np.array([0.16, 0.5, 0.84])]
    phi = np.array([17, 133, 243, 47, 183, 303, 43, 157, 277])
    closed = flux > fc
    start = np.rad2deg(np.arcsin(np.sqrt(flux)))
    end = np.empty_like(start)
    end[closed] = 180 - start[closed]
    end[~closed] = np.rad2deg(np.arcsin(np.sqrt(flux[~closed] / fc)))
    start[3:6], end[3:6] = 180 - start[3:6], 180 - end[3:6]
    if args.separator_offsets is not None:
        flux, phi, start, end, closed = separator_ribbon_endpoints(fc, args.separator_offsets, m)
    line_count = len(flux)
    points = SphericalGrid(theta=np.r_[start, end], phi=np.tile(phi, 2))
    radii = np.r_[np.full(line_count, a), np.where(closed, a, R)]
    theta_breaks = np.linspace(0, 180, args.theta_intervals + 1)[1:-1]
    ribbon = dipole_ribbon_quadrature(
        M / a * flux,
        phi,
        start,
        end,
        dipole_moment=M,
        quadrature_order=args.ribbon_order,
        theta_breaks=theta_breaks,
    )
    transport, induction = ribbon_electric_field_operators(ribbon)
    endpoint_E = electric(points, radii).reshape((3, 2, line_count) + batch).swapaxes(0, 1)
    transported = transport(endpoint_E[0])
    lower = radii == a
    clearance = dipole_boundary_clearance(points, radii, inner_radius=a, outer_radius=R)
    lower_points = SphericalGrid(theta=points.theta[lower], phi=points.phi[lower])
    direct, estimates = regional_newton_trace(
        regional_rate,
        lower_points,
        128,
        m,
        inner_radius=a,
        outer_radius=R,
        cap_degree=64,
        relative_tolerance=args.newton_tolerance,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    print("Endpoint Newton field evaluated", perf_counter() - started, flush=True)
    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        lift_degree=args.lift_degree,
        state_upper_degree=192 if extension is None else args.upper_degree,
        subspace_level=args.subspace_level,
        quadratic_cusp=extension is not None and bool(np.any(extension["extra_degree"] == -1)),
        samples=samples,
        states=["reference", "response"],
        theta_deg=[start.tolist(), end.tolist()],
        phi_deg=phi.tolist(),
        radii_m=radii.reshape(2, line_count).tolist(),
        closed=closed.tolist(),
        separator_offsets=args.separator_offsets,
        ribbon_flux_labels=flux.tolist(),
        axes=["endpoint", "ribbon", "sample", "total_state"],
        continuation_degree=1024,
        upper_trace_continuation_degree=basis.max_degree,
        maximum_saved_upper_projection_difference=upper_projection_difference,
        current_source_order=256,
        maximum_newton_estimate_T_s=float(estimates.sum(axis=-1).max()),
        newton_relative_tolerance=args.newton_tolerance,
        sources=[],
        checks=[],
        normal_stencil_clearance_rad=clearance.reshape(2, line_count).tolist(),
        electric_endpoints=dict(
            meaning="Endpoint laws and geometric transport only. Their difference is the REQUIRED induction, not a mapped-E residual. Magnetic ribbon integration is checked separately.",
            axes=["component", "ribbon", "sample", "total_state"],
            start_V_m=endpoint_E[0].tolist(),
            required_V_m=endpoint_E[1].tolist(),
            transported_V_m=transported.tolist(),
            required_induction_V_m=(endpoint_E[1] - transported).tolist(),
        ),
    )
    sources += [
        Path(__file__),
        Path(inspect.getfile(SHBasis)),
        Path("scripts/tools/check_boundary_lifting.py"),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_gap_impedance.py"),
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("scripts/tools/check_current_boundary.py"),
        Path("scripts/tools/check_grazing_current.py"),
        Path("scripts/tools/check_mage_gap_history.py"),
        Path("src/pynamit/simulation/electrodynamics/gap_field.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
        Path("src/pynamit/simulation/electrodynamics/field_line_induction.py"),
    ]
    for path in sources:
        with path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    normal_values = {}
    Y = basis.scalar_evaluation_array(points, persist=False)
    for degree in args.normal_degrees:
        ids = np.flatnonzero(basis.n <= degree)
        normal_values[degree] = np.einsum("pn,pnb->pb", Y[:, ids], q[(~lower).astype(int)][:, ids])
        normal_values[degree][lower] += direct
    del Y
    if args.upper_test_degrees is not None:
        degrees = np.asarray(args.upper_test_degrees)
        if np.any((degrees < m) | (degrees > basis.max_degree)):
            parser.error("Upper test degrees must lie within the magnetic evaluator.")
        test_basis = SHBasis(int(degrees.max()), m)
        phases = np.r_[test_basis.cosine_order.ravel(), -test_basis.sine_order.ravel()]
        selected = np.flatnonzero(np.isin(test_basis.n, degrees) & (abs(phases) == m))
        labels = list(
            zip(
                np.asarray(test_basis.n)[selected].tolist(), phases[selected].tolist(), strict=True
            )
        )
        magnetic_phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
        ids = [np.flatnonzero((basis.n == n) & (magnetic_phases == p))[0] for n, p in labels]
        magnetic = q[1, ids].reshape((len(ids),) + batch)
        norm = 4 * np.pi / (2 * np.asarray(test_basis.n)[selected] + 1)
        report["upper_moments"] = dict(
            meaning="Independent global SH tests of upper normal Faraday, including tests outside the evolved upper harmonic space.",
            labels_degree_signed_order=labels,
            normal_rate_coefficients_T_s=magnetic.tolist(),
            checks=[],
        )
        for order in args.upper_quadratures:
            nodes, weights = roots_legendre(order)
            mu = np.r_[(nodes - 1) / 2, (nodes + 1) / 2]
            longitude = 2 * np.pi * np.arange(2 * m + 1) / (2 * m + 1)
            grid = SphericalGrid(
                theta=np.repeat(np.rad2deg(np.arccos(mu)), len(longitude)),
                phi=np.tile(np.rad2deg(longitude), len(mu)),
            )
            area = np.repeat(np.tile(weights / 2, 2), len(longitude)) * (
                2 * np.pi / len(longitude)
            )
            curl = np.zeros((len(ids),) + batch)
            for first in range(0, grid.size, 128):
                part = slice(first, first + 128)
                points_part = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
                G = np.asarray(test_basis.surface_gradient_array(points_part, persist=False))[
                    ..., selected
                ]
                E = electric(points_part, R)[1:]
                curl -= np.einsum("cpn,cpsl,p->nsl", np.stack((-G[1], G[0])), E, area[part]) / R
            curl /= norm[:, None, None]
            residual = magnetic + curl
            report["upper_moments"]["checks"].append(
                dict(
                    quadrature_order=order,
                    curl_coefficients_T_s=curl.tolist(),
                    residual_T_s=residual.tolist(),
                )
            )
            print("Upper moments", order, np.max(abs(residual), axis=(1, 2)), flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    del q
    for step in args.derivative_steps:
        curl = surface_electric_curl(electric, points, radii, derivative_step=step).reshape(
            (2, line_count) + batch
        )
        for degree in args.normal_degrees:
            normal_rate = normal_values[degree].reshape((2, line_count) + batch)
            residual = normal_rate + curl
            report["checks"].append(
                dict(
                    normal_degree=degree,
                    derivative_step=step,
                    stencil_inside_region=(4 * step < clearance).reshape(2, line_count).tolist(),
                    normal_rate_T_s=normal_rate.tolist(),
                    curl_T_s=curl.tolist(),
                    residual_T_s=residual.tolist(),
                    maximum_residual_T_s=abs(residual).max(axis=(0, 1, 2)).tolist(),
                )
            )
            print(
                degree,
                step,
                abs(residual).max(axis=(0, 1, 2)),
                perf_counter() - started,
                flush=True,
            )
        if np.any(4 * step >= clearance):
            print(
                "Normal-curl stencil crosses an interface: these pointwise residuals are ineligible.",
                flush=True,
            )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.interface:
        state = np.zeros((jumps.shape[-1], x.shape[1]))
        state[uids] = x[:U]
        k, nj = currents.coefficient_count, len(currents.orders)
        current = np.zeros((k + 2 * nj, x.shape[1]))
        current[jids] = x[U : U + J]
        longitude = np.arange(0, 360, 2)
        jump = footprint_electric_jumps(
            (jumps @ state).reshape((2, nj) + batch),
            current[k : k + nj].reshape((nj,) + batch),
            current[k + nj :].reshape((nj,) + batch),
            phases=currents.orders,
            grazing_orders=currents.orders,
            radius_ratio=a / R,
            dipole_moment=M,
            conductances=[meta["sheet_conductance_S"][s] for s in ("reference", "response")],
            contrast=settings["conductance_contrast"],
            phi=longitude,
        )
        report["interface"] = dict(
            meaning="Analytic increasing-theta E_phi jump; not a finite-difference layer thickness or a supremum over longitude. The lifted sheet law uses u_tilde, not u_tilde+p_I*j.",
            axes=["hemisphere", "longitude", "sample", "total_state"],
            phi_deg=longitude.tolist(),
            jump_V_m=jump.tolist(),
            maximum_abs_jump_V_m=np.max(abs(jump), axis=(0, 1, 2)).tolist(),
        )
        print("Interface jump V/m", report["interface"]["maximum_abs_jump_V_m"], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    if args.mapped_electric or args.volume:
        # The lower nonharmonic field is evaluated directly. Its smooth
        # finite-gap image, independent upper trace, and BOTH lifts use
        # the same retained SH representation as the normal checks.
        free = prepare_regional_potential_field(
            regional_rate,
            128,
            m,
            inner_radius=a,
            outer_radius=R,
            cap_degree=64,
            cap_coordinates=settings["cap_coordinates"],
            closed_coordinates=settings["closed_coordinates"],
            relative_tolerance=args.newton_tolerance,
        )
        lower_trace = np.zeros_like(upper_rate)
        lower_trace[retained] = u
        potential = prepare_lifted_potential_field(
            free, basis, lower_trace, upper_rate, current_trace, inner_radius=a, outer_radius=R
        )
        k, nj = currents.coefficient_count, len(currents.orders)
        current_rate = np.zeros((k + 2 * nj, xd.shape[1]))
        current_rate[jids] = xd[U : U + J]
        layer_settings = dict(
            flux_order=args.flux_order,
            surface_order=args.surface_order,
            image_order=args.image_order,
            image_degree=args.image_degree,
        )
        current_field = prepare_current_layer_field(
            currents,
            grazing_orders=currents.orders,
            current_indices=jids,
            cache_size=args.current_cache_size,
            **layer_settings,
        )
        report["volume_reconstruction"] = dict(
            potential_degree=basis.max_degree,
            lower_image_degree=1024,
            current_field=layer_settings,
            current_coordinate_count=len(jids),
            ribbon_order_per_interval=args.ribbon_order,
            theta_intervals=args.theta_intervals,
            current_cache_size=args.current_cache_size,
            maximum_free_field_quadrature_estimate_T_s=0.0,
            meaning="Direct regional free sheet plus regular image, upper potential, both current lifts and zero-normal current field. Quadrature estimate covers only the free sheet, not the other truncations.",
        )
        report["volume_progress"] = dict(
            sampled_magnetic_points=0, elapsed_seconds=perf_counter() - started
        )

        def magnetic_rate(grid, radii, *, separate_parts=False):
            radii = np.broadcast_to(radii, (grid.size,))
            values = []
            for first in range(0, grid.size, 24):
                part = slice(first, first + 24)
                g = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
                value, error = potential(g, radii[part])
                error = float(np.max(np.sum(error, axis=1)))
                diagnostics = report["volume_reconstruction"]
                diagnostics["maximum_free_field_quadrature_estimate_T_s"] = max(
                    diagnostics["maximum_free_field_quadrature_estimate_T_s"], error
                )
                if args.potential_only:
                    values.append(value.reshape((3, g.size) + batch))
                else:
                    current = current_field(g, radii[part])(xd[U : U + J])
                    if separate_parts:
                        values.append(
                            np.stack((value, current), axis=2).reshape((3, g.size, 2) + batch)
                        )
                    else:
                        values.append((value + current).reshape((3, g.size) + batch))
                progress = report["volume_progress"]
                progress["sampled_magnetic_points"] += g.size
                elapsed = perf_counter() - started
                if elapsed - progress["elapsed_seconds"] >= 60:
                    progress["elapsed_seconds"] = elapsed
                    # Progress only, not a resumable field checkpoint or
                    # a completed equation check. Keep completed=False.
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    print("Volume sampling progress", progress, flush=True)
            return np.concatenate(values, axis=1)

        if args.potential_only:
            contribution = induction(_ribbon_field_values(magnetic_rate, ribbon))
            report["ribbon_potential"] = dict(
                meaning="Potential-field contribution to ribbon E, including both lifts. Not a full magnetic rate or endpoint-law residual.",
                axes=["component", "ribbon", "sample", "total_state"],
                inductive_V_m=contribution.tolist(),
            )
            print("Potential ribbon replay", perf_counter() - started, flush=True)
        elif args.mapped_electric:
            print("Mapping the same lifted magnetic rate", perf_counter() - started, flush=True)
            parts = _ribbon_field_values(
                lambda g, r: magnetic_rate(g, r, separate_parts=True), ribbon
            )
            inductive = induction(parts.sum(axis=2))
            # Retain the full-field integral above. The separate linear
            # contributions diagnose cancellation without another field
            # evaluation or changing the magnetic rate being tested.
            potential_induction, current_induction = np.moveaxis(induction(parts), 2, 0)
            report["mapped_electric"] = dict(
                axes=["component", "ribbon", "sample", "total_state"],
                required_V_m=endpoint_E[1].tolist(),
                transported_V_m=transported.tolist(),
                inductive_V_m=inductive.tolist(),
                potential_inductive_V_m=potential_induction.tolist(),
                current_inductive_V_m=current_induction.tolist(),
                residual_V_m=(transported + inductive - endpoint_E[1]).tolist(),
            )
            print(
                "Mapped-E residual V/m",
                np.max(abs(transported + inductive - endpoint_E[1]), axis=(0, 1, 2)),
                perf_counter() - started,
                flush=True,
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        if args.volume:
            probes = SphericalGrid(theta=[25, 75, 100, 155], phi=[17, 73, 153, 291])
            heights = np.array([7.2e6, 7.8e6, 8.6e6, 7.6e6])
            # The source is field-aligned current, not a derivative of
            # the reconstructed B. Paired separating sheets are outside
            # these probes; terminating modes also have volume current.
            source = MU0 * (
                currents.current_operator(probes, heights)(current_rate[:k])
                + grazing_volume_current_operator(
                    currents.orders, probes, heights, inner_radius=a, outer_radius=R
                )(current_rate[k + nj :])
            ).reshape((3, probes.size) + batch)
            report["volume_equations"] = args.volume
            report["volume"] = []
            if args.volume == "magnetic":
                rate = magnetic_rate(probes, heights)
            for step in args.derivative_steps:
                if args.volume == "magnetic":
                    curl, divergence = spherical_vector_derivatives(
                        magnetic_rate, probes, heights, derivative_step=step
                    )
                    checked = dict(
                        theta_deg=np.asarray(probes.theta),
                        phi_deg=np.asarray(probes.phi),
                        radii_m=heights,
                        derivative_step=step,
                        magnetic_rate_T_per_s=rate,
                        curl_B_rate_T_per_s_m=curl,
                        div_B_rate_T_per_s_m=divergence,
                    )
                else:
                    checked = dipole_faraday_residuals(
                        magnetic_rate,
                        lambda g: electric(g, a),
                        probes,
                        heights,
                        inner_radius=a,
                        outer_radius=R,
                        dipole_moment=M,
                        quadrature_order=args.ribbon_order,
                        derivative_step=step,
                        theta_breaks=theta_breaks,
                        # The current field has exactly zero normal
                        # trace. Do not infer it from its unstable
                        # on-sphere layer integral. This changes only
                        # the seed diagnostic, not E or volume Faraday.
                        seed_normal_rate=lambda g: np.asarray(potential(g, a)[0])[0].reshape(
                            (g.size,) + batch
                        ),
                    )
                checked["ampere_source_T_per_s_m"] = source
                checked["ampere_residual_T_per_s_m"] = checked["curl_B_rate_T_per_s_m"] - source
                report["volume"].append(
                    {
                        name: value.tolist() if isinstance(value, np.ndarray) else value
                        for name, value in checked.items()
                    }
                )
                print("Volume check", step, perf_counter() - started, flush=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
