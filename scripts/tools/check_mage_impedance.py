"""Native-driven convergence of the local full-impedance dipole gap.

This is an explicit CPU experiment, not the default MAGE workflow.
ReMIX supplies a convection potential on the true inner MHD sphere;
GAMERA perturbation B is extrapolated from cells to that same face.
Fit those inputs ONCE, then vary magnetic/current resolutions without
changing the imposed fields. Report the input losses separately.
Neither exact native edge E nor a native gap reference is available.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid, SphericalTransform
from kompe.constants import MU0
from kompe.math import backend_context, pointwise_component_map, take_linear_map
from kompe.spherical_coordinates import cartesian_to_spherical, ecef_to_enu
from scipy.special import roots_legendre
from scripts.tools.check_dipole_gap import boundary_quadrature, current_reconstruction_residuals
from scripts.tools.check_gap_impedance import (
    impedance_ribbon_residuals,
    impedance_work_balance,
    magnetic_energy_stability,
)
from scripts.tools.check_mage_gap import surface_rms
from scripts.tools.check_normal_trace import (
    footprint_test_grid,
    footprint_weak_faraday,
    spherical_weak_faraday,
)

from pynamit.simulation.electrodynamics.alfven import (
    alfven_impedance_operator,
    dipole_boundary_voltage_embedding,
    impedance_boundary_traces,
)
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.dipole_normal import dipole_normal_embedding
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gamera import GameraBoundaryReader
from pynamit.workflows.mage.gap import evolve_gap_history
from pynamit.workflows.mage.plasma import read_gamera_run_metadata
from pynamit.workflows.mage.remix import read_remix_boundary

# Inner/outer Br degree, current polynomial degree, current-field SH
# degree, radial shells, boundary/source quadrature order. Each step
# changes just ONE approximation; the fitted native input stays fixed.
RESOLUTIONS = {
    "base": (6, 2, 10, 12, 24),
    "normal": (10, 2, 10, 12, 24),
    "magnetic": (10, 2, 18, 12, 24),
    "radial": (10, 2, 18, 24, 24),
    "current": (10, 4, 18, 24, 24),
    "quadrature": (10, 4, 18, 24, 36),
    "magnetic_fine": (10, 4, 34, 24, 36),
    "normal_fine": (18, 4, 34, 24, 36),
    "current_fine": (18, 6, 34, 24, 36),
}
INTERFACE_HALF_WIDTH_DEGREES = 5.0


def input_cadence_report(state_operator, input_times, forcing, initial, sample_times, *, strides):
    """Separate sampled-driver sensitivity from integration error.

    Coordinates must be magnetic-energy coordinates: U=|state|^2/2,
    so all absolute trajectory differences below have units sqrt(J).
    Keep the operator, initial condition, output times and fitted input
    fixed. Discard input knots only, retaining both history endpoints;
    the input is still left-held. Compare exponential and implicit
    Radau integration of the FULL input as a separate diagnostic.
    Radau uses the fixed Jacobian, resolving stiff spectral modes
    without an explicit solver's stability-limited steps. Tolerances
    below control this diagnostic solve, not the physical equations.

    This explicit CPU study cannot bound the error from unobserved
    driving between the original input samples. A small coarsening
    difference is not evidence that the original cadence was adequate.
    No input fit, smoothing, time interpolation or new model is used.
    """
    if not strides or any(not isinstance(s, (int, np.integer)) or s < 2 for s in strides):
        raise ValueError("Input cadence strides must be integers of at least two.")
    times = np.asarray(input_times)
    forcing = np.asarray(forcing)
    baseline = np.asarray(
        evolve_gap_history(state_operator, times, forcing, initial, sample_times)
    )
    axes = tuple(range(baseline.ndim - 1))
    scale = float(np.max(np.sqrt(np.sum(baseline**2, axis=axes))))
    # Components can cross zero or be tiny next to an equilibrium.
    # Scale their absolute integration tolerance to the known energy
    # norm, rather than requesting sub-roundoff cancellation accuracy.
    # An identically zero reference has no relative accuracy scale.
    absolute_tolerance = 1e-12 * scale if scale else 1e-12
    adaptive = np.asarray(
        evolve_gap_history(
            state_operator,
            times,
            forcing,
            initial,
            sample_times,
            method="Radau",
            rtol=1e-10,
            atol=absolute_tolerance,
        )
    )
    integration = float(np.max(np.sqrt(np.sum((adaptive - baseline) ** 2, axis=axes))))
    cases = []
    for stride in strides:
        indices = np.unique(np.r_[np.arange(0, times.size - 1, stride), times.size - 1])
        coarsened = np.asarray(
            evolve_gap_history(
                state_operator, times[indices], forcing[..., indices], initial, sample_times
            )
        )
        difference = np.sqrt(np.sum((coarsened - baseline) ** 2, axis=axes))
        peak = float(np.max(difference))
        cases.append(
            {
                "stride": int(stride),
                "retained_input_indices": indices.tolist(),
                "input_times_seconds": times[indices].tolist(),
                "maximum_input_interval_seconds": float(np.max(np.diff(times[indices]))),
                "difference_sqrt_J": difference.tolist(),
                "maximum_difference_sqrt_J": peak,
                "maximum_relative_difference": peak / scale if scale else None,
            }
        )
    return {
        "meaning": "Sensitivity to discarding supplied input samples, not a bound on unobserved driving or spatial/model error",
        "input_reconstruction": "Left-held forcing; final input bounds the history",
        "input_times_seconds": times.tolist(),
        "sample_times_seconds": np.asarray(sample_times).tolist(),
        "peak_reference_norm_sqrt_J": scale,
        "integration_check": {"method": "Radau", "rtol": 1e-10, "atol_sqrt_J": absolute_tolerance},
        "integration_difference_sqrt_J": integration,
        "integration_relative_difference": integration / scale if scale else None,
        "coarsening": cases,
    }


def interface_regions(grid, inner_radius, outer_radius):
    """Mark fixed five-degree bands for diagnostics, not smoothing."""
    footprint = np.rad2deg(np.arcsin(np.sqrt(inner_radius / outer_radius)))
    inner = (
        np.minimum(abs(grid.theta - footprint), abs(grid.theta - (180 - footprint)))
        <= INTERFACE_HALF_WIDTH_DEGREES
    )
    outer = abs(grid.theta - 90) <= INTERFACE_HALF_WIDTH_DEGREES
    return {"Br": inner, "outer_Br": outer, "K": inner}


def field_history_report(fields, area_weights, near_interface, *, reference=None):
    """Report absolute regional RMS with one whole-history error scale.

    Every region uses its own area for RMS, but relative differences
    share the peak GLOBAL reference RMS over the whole output history.
    This keeps initially zero and weak regional signals from producing
    misleading relative errors. If the whole reference is zero, report
    None, not an arbitrary denominator floor. Areas are quadrature
    estimates on the same comparison grid for every resolution.
    """
    result = {}
    for quantity, unit in (("Br", "T"), ("outer_Br", "T"), ("K", "A/m")):
        values = np.asarray(fields[quantity])
        output = {"unit": unit}
        if reference is not None:
            difference = values - np.asarray(reference[quantity])
            scale = float(np.max(surface_rms(reference[quantity], area_weights)))
            output["peak_global_reference_rms"] = scale
        for region, mask in (
            ("global", np.ones(area_weights.size, dtype=bool)),
            ("near_interface", near_interface[quantity]),
            ("bulk", ~near_interface[quantity]),
        ):
            weights = area_weights[mask]
            if not weights.size or not np.sum(weights) > 0:
                raise ValueError(f"The comparison grid does not resolve the {quantity} {region}.")
            rms = surface_rms(values[..., mask, :], weights)
            regional = {
                "area_fraction": float(np.sum(weights) / np.sum(area_weights)),
                "rms": rms.tolist(),
                "peak_rms": float(np.max(rms)),
            }
            if reference is not None:
                error = surface_rms(difference[..., mask, :], weights)
                regional.update(
                    difference_rms=error.tolist(),
                    relative_difference=(error / scale).tolist() if scale else None,
                    maximum_relative_difference=float(np.max(error) / scale) if scale else None,
                )
            output[region] = regional
        result[quantity] = output
    return result


def fit_reference(basis, grid, potential, magnetic_fields):
    """Fit a grazing-compatible potential and both tangential B parts.

    All histories share the same declared source basis and quadrature.
    Fit a constant potential gauge jointly, not by subtracting a mean
    from a nonorthogonal source grid. There is no regularization or
    singular-value truncation. The input potential constraint is
    explicit and does not constrain the responding boundary E to a
    gradient. Magnetic Br is not fitted or clamped in this experiment.
    """
    embedding = dipole_boundary_voltage_embedding(basis)
    values = (basis.scalar_evaluation_operator(grid) @ embedding).to_matrix()
    design = np.column_stack((np.ones(grid.size), values))
    weighted = design.T * np.asarray(grid.area_weights)
    coefficients = np.linalg.solve(weighted @ design, weighted @ potential)
    voltage = embedding(coefficients[1:])
    remainder = potential - design @ coefficients
    transform = SphericalTransform(basis, grid, area_weighted=True)
    fields, residuals = {}, {}
    for name, magnetic in magnetic_fields.items():
        fields[name] = transform.analyze_helmholtz(magnetic[1:], solver="normal_solve")
        residuals[name] = magnetic[1:] - transform.helmholtz_synthesis_operator(fields[name])
    return {
        "basis": basis,
        "voltage": voltage,
        "magnetic": fields,
        "diagnostics": {
            "potential_rms_V": surface_rms(
                potential - coefficients[:1], grid.area_weights
            ).tolist(),
            "potential_fit_rms_V": surface_rms(remainder, grid.area_weights).tolist(),
            "potential_gram_condition": float(np.linalg.cond(weighted @ design)),
            "magnetic_tangential_rms_T": {
                name: surface_rms(values[1:], grid.area_weights).tolist()
                for name, values in magnetic_fields.items()
            },
            "magnetic_fit_rms_T": {
                name: surface_rms(values, grid.area_weights).tolist()
                for name, values in residuals.items()
            },
        },
    }


def reference_fields(reference, grid, radius, reconstruction):
    """Evaluate the fixed input fields on an arbitrary boundary grid."""
    basis = reference["basis"]
    electric = -basis.surface_gradient_operator(grid)(reference["voltage"]) / radius
    magnetic = SphericalTransform(basis, grid).helmholtz_synthesis_operator(
        reference["magnetic"][reconstruction]
    )
    zero = np.zeros((1,) + electric.shape[1:])
    return np.concatenate((zero, electric)), np.concatenate((zero, magnetic))


def normal_trace_attribution(
    gap, state, rate, *, sheet_electric, derivative_step=1e-4, quadrature_order=None
):
    """Attribute the unrepresented inner-sphere radial Faraday source.

    On the nine fixed ribbon-start footpoints, independently evaluate
    ``curl(E)_r - P_N curl(E)_r`` for inner normal, outer normal, volume
    current and junction states, and for their unmasked total. Direct
    curl uses fourth-order angular differences away from interfaces.
    Weak curl uses integration by parts on split-sphere quadrature::

        (curl E)_nm = - integral E_h.(rhat x grad_Omega Y_nm) dOmega
                       / (a * integral Y_nm^2 dOmega).

    These are signed T/s residuals, not the individual raw curls, which
    may cancel even in a resolved equilibrium. Also report total
    Br_dot+curl(E)_r and Br_dot+P_N curl(E)_r. The latter tests the
    full continuation band, which may exceed the normal state space;
    it need not vanish at an enriched-space equilibrium.

    This CPU diagnostic requires dynamic outer Br and a junction state.
    ``sheet_electric(grid,K)`` must be a local homogeneous linear law,
    returning spherical E (3,N,batch) from horizontal K (2,N,batch).
    Masked states use gap.field_operator; magnetic reconstruction is
    not duplicated.
    Longitude quadrature 2*M+1 suffices for this experiment's uniform
    conductances and axisymmetric dipole resistance, not arbitrary laws.
    Refine weak latitude quadrature and derivative_step independently.
    """
    if not np.isfinite(derivative_step) or derivative_step <= 0:
        raise ValueError("derivative_step must be a finite positive angle in radians.")
    if gap.outer_Br_operator is None or gap.junction_amplitude_operator is None:
        raise ValueError("Normal-trace attribution requires dynamic outer Br and junction states.")
    state, rate = np.asarray(state), np.asarray(rate)
    if state.shape != gap.state_shape or rate.shape != gap.state_shape:
        raise ValueError("Supply one state and its rate, not a history.")
    if quadrature_order is None:
        quadrature_order = 2 * max(
            gap.basis.max_degree, gap.current_field_basis.max_degree, gap.current_quadrature_order
        )
    a, R, basis = gap.inner_radius, gap.outer_radius, gap.basis
    components = {
        "inner_normal": gap.inner_normal_coordinates,
        "outer_normal": gap.outer_normal_coordinates,
        "volume_current": gap.volume_current_coordinates,
        "junction": gap.junction_amplitude_operator,
    }
    labels = [*components, "total"]
    states = np.column_stack(
        (*[operator.adjoint()(operator(state)) for operator in components.values()], state)
    )

    def electric(points):
        values = []
        normal = gap.inner_Br_operator(states) / np.asarray(basis.n)[:, None]
        for start in range(0, points.size, 512):
            part = slice(start, start + 512)
            samples = SphericalGrid(theta=points.theta[part], phi=points.phi[part])
            magnetic = np.asarray(gap.field_operator(samples, a)(states))
            below = basis.surface_gradient_operator(samples)(normal)
            current = np.stack((-(magnetic[2] - below[1]), magnetic[1] - below[0])) / MU0
            field = np.asarray(sheet_electric(samples, current))
            if field.shape != (3, samples.size, len(labels)):
                raise ValueError("The sheet law must retain the component and state-batch axes.")
            values.append(field)
        return np.concatenate(values, axis=1)

    fc = a / R
    flux = np.r_[fc * np.tile([0.15, 0.55, 0.88], 2), fc + (1 - fc) * np.array([0.16, 0.5, 0.84])]
    theta = np.rad2deg(np.arcsin(np.sqrt(flux)))
    theta[3:6] = 180 - theta[3:6]
    phi = np.array([17, 133, 243, 47, 183, 303, 43, 157, 277])
    probes = SphericalGrid(theta=theta, phi=phi)
    offsets = np.rad2deg(derivative_step) * np.array([-2, -1, 1, 2])
    shifted_theta = np.concatenate(
        (theta[None] + offsets[:, None], np.broadcast_to(theta, (4, theta.size)))
    )
    shifted_phi = np.concatenate(
        (np.broadcast_to(phi, (4, phi.size)), phi[None] + offsets[:, None])
    )
    shifted = SphericalGrid(theta=shifted_theta.ravel(), phi=shifted_phi.ravel())
    E = electric(shifted).reshape(3, 8, theta.size, len(labels))
    direct = (
        np.einsum(
            "q,qpb->pb",
            [1, -8, 8, -1],
            np.sin(np.deg2rad(shifted_theta[:4]))[..., None] * E[2, :4] - E[1, 4:],
        )
        / (12 * derivative_step * a * np.sin(np.deg2rad(theta)))[:, None]
    )

    longitude_count = 2 * max(basis.max_order, gap.current_field_basis.max_order) + 1
    weak_grid = dipole_boundary_grid(
        gap.current_basis if gap.current_basis is not None else gap.segments,
        quadrature_order,
        longitude_count,
    )
    n = np.asarray(basis.n)
    norms = (
        4 * np.pi * np.asarray(basis.scalar_smoothness_operator().diagonal()) ** 2 / (n * (n + 1))
    )
    coefficients = np.zeros((basis.coefficient_count, len(labels)))
    for start in range(0, weak_grid.size, 512):
        part = slice(start, start + 512)
        samples = SphericalGrid(theta=weak_grid.theta[part], phi=weak_grid.phi[part])
        grad = np.asarray(basis.surface_gradient_array(samples))
        rotated = np.stack((-grad[1], grad[0]))
        coefficients -= np.einsum(
            "cpb,cpi,p->ib", electric(samples)[1:], rotated, weak_grid.area_weights[part]
        )
    coefficients /= a * norms[:, None]
    Y = basis.scalar_evaluation_operator(probes)
    weak = np.asarray(Y(coefficients))
    residual = direct - weak
    radial_rate = np.asarray(Y(gap.inner_Br_operator(rate)))
    direct_faraday = radial_rate + direct[:, -1]
    projected_faraday = radial_rate + weak[:, -1]
    return {
        "theta_deg": theta.tolist(),
        "phi_deg": phi.tolist(),
        "radial_direction": "outward from Earth's center",
        "component_order": labels,
        "projection_residual_definition": "direct curl(E)_r minus independently weak-projected curl(E)_r",
        "projected_faraday_meaning": "Br_dot plus weak curl in the full SH continuation band; this can exceed the evolved normal subspace and need not vanish at its equilibrium",
        "normal_degree": basis.max_degree,
        "current_field_degree": gap.current_field_basis.max_degree,
        "source_quadrature_order": gap.current_quadrature_order,
        "weak_latitude_order": quadrature_order,
        "weak_longitude_count": longitude_count,
        "weak_node_count": weak_grid.size,
        "derivative_step_radians": derivative_step,
        "direct_curl_T_per_s": dict(zip(labels, direct.T.tolist(), strict=True)),
        "weak_curl_T_per_s": dict(zip(labels, weak.T.tolist(), strict=True)),
        "projection_residual_T_per_s": dict(zip(labels, residual.T.tolist(), strict=True)),
        "projection_residual_rms_T_per_s": dict(
            zip(labels, np.sqrt(np.mean(residual**2, axis=0)).tolist(), strict=True)
        ),
        "radial_rate_T_per_s": radial_rate.tolist(),
        "total_radial_faraday_residual_T_per_s": direct_faraday.tolist(),
        "total_radial_faraday_residual_rms_T_per_s": float(np.sqrt(np.mean(direct_faraday**2))),
        "projected_radial_faraday_residual_T_per_s": projected_faraday.tolist(),
        "projected_radial_faraday_residual_rms_T_per_s": float(
            np.sqrt(np.mean(projected_faraday**2))
        ),
    }


def footprint_faraday_history(gap, state, rate, *, sheet_electric, quadrature_order):
    """Test evolving Faraday balance across both footprints.

    Fixed smooth test functions integrate qdot+curl(E) by parts.
    The five-degree support is a diagnostic region, never a physical
    smoothing width. Retain signed rate and curl contributions, since
    either can be small while the other is not. Field evaluation uses
    bounded CPU batches; no dense operator for all probe points is kept.
    """
    a, R = gap.inner_radius, gap.outer_radius
    order = gap.basis.max_order
    grid = footprint_test_grid(
        inner_radius=a, outer_radius=R, longitude_order=order, quadrature_order=quadrature_order
    )
    q, qdot = gap.inner_Br_operator(state), gap.inner_Br_operator(rate)
    normal_rate, electric = [], []
    for start in range(0, grid.size, 512):
        points = SphericalGrid(
            theta=grid.theta[start : start + 512], phi=grid.phi[start : start + 512]
        )
        B = gap.field_operator(points, a)(state)
        below = gap.basis.surface_gradient_operator(points, persist=False)(
            q / np.asarray(gap.basis.n)[:, None]
        )
        jump = B[1:] - below
        current = np.stack((-jump[1], jump[0])) / MU0
        electric.append(sheet_electric(points, current)[1:])
        normal_rate.append(gap.basis.scalar_evaluation_operator(points, persist=False)(qdot))
    normal_rate, electric = np.concatenate(normal_rate, axis=0), np.concatenate(electric, axis=1)
    labels, residual, normal, curl = footprint_weak_faraday(
        grid, normal_rate, electric, inner_radius=a, outer_radius=R, max_order=order
    )
    spectral = {}
    for degree in (gap.basis.max_degree, 2 * gap.basis.max_degree):
        check = spherical_weak_faraday(
            grid, normal_rate, electric, inner_radius=a, degree=degree, max_order=order
        )
        spectral[str(degree)] = {
            "test_degree": degree,
            "mean_normal_rate_nT_s": (check["mean_normal_rate_T_per_s"] * 1e9).tolist(),
            **{
                f"{name}_H_minus_1_angular_rms_nT_s": (
                    check[f"{name}_H_minus_1_angular_rms_T_per_s"] * 1e9
                ).tolist()
                for name in ("normal_rate", "electric_curl", "residual")
            },
        }
    return {
        "meaning": "normalized weak Br_dot+curl(E), using actual evolving fields and fixed smooth footprint tests, not a projected equation",
        "labels": labels,
        "quadrature_order_per_interval": quadrature_order,
        "quadrature_coordinate": "sqrt-distance",
        "band_half_width_degrees": 5.0,
        "residual_nT_s": (residual * 1e9).tolist(),
        "normal_rate_nT_s": (normal * 1e9).tolist(),
        "curl_nT_s": (curl * 1e9).tolist(),
        "max_abs_residual_nT_s": (np.max(abs(residual), axis=0) * 1e9).tolist(),
        "spectral_faraday": spectral,
        "spectral_meaning": "angular H^-1 RMS from independent weak SH tests; mean rate reported separately; the higher test degree includes unresolved source modes and is not additional model filtering",
    }


def run_case(
    native,
    reference,
    settings,
    comparison_grid,
    *,
    samples_per_interval=4,
    ribbon_order=6,
    radial_quadrature_order=4,
    normal_subspace=None,
    radial_grid="uniform",
    check_stability=False,
    trace_order=None,
    exchange_quadrature_order=4,
):
    """Compare native-driven histories and spatial residuals."""
    if (
        not isinstance(exchange_quadrature_order, (int, np.integer))
        or exchange_quadrature_order < 1
    ):
        raise ValueError("Boundary exchange quadrature order must be a positive integer.")
    started = perf_counter()
    normal_degree, current_degree, field_degree, shells, order = settings
    a, R, M = (native[key] for key in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    magnetic_order = reference["basis"].max_order
    currents = DipoleCurrentBasis(
        current_degree, magnetic_order, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    grid = dipole_boundary_grid(currents, order, 2 * magnetic_order + 1)
    basis = SHBasis(normal_degree, magnetic_order)
    inner_embedding = outer_embedding = None
    if normal_subspace is not None:
        inner_degree, outer_degree = normal_subspace
        if not max(1, magnetic_order) <= outer_degree <= normal_degree:
            raise ValueError(
                "The outer normal degree must retain the input orders and fit the SH continuation."
            )
        inner_embedding = dipole_normal_embedding(
            basis,
            inner_degree,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=2 * normal_degree + 4,
        )
        outer_embedding = take_linear_map(
            (basis.coefficient_count,), np.flatnonzero(basis.n <= outer_degree)
        ).adjoint()
    if radial_grid not in ("uniform", "cosine", "apex-cosine"):
        raise ValueError("Use a uniform, cosine or apex-cosine radial grid.")
    coordinate = np.linspace(0, 1, shells + 1)
    if radial_grid != "uniform":
        coordinate = (1 - np.cos(np.pi * coordinate)) / 2
    if radial_grid == "apex-cosine":
        # Cosine spacing in c=sqrt((R-r)/(R-a)) gives fourth-order
        # clustering toward the grazing upper boundary. These are
        # radial cell edges, not a smoothing width or state filter.
        coordinate = 1 - (1 - coordinate) ** 2
    shell_edges = a + (R - a) * coordinate
    gap = DipoleGap(
        currents,
        basis,
        grid,
        shell_edges,
        current_quadrature_order=order,
        radial_quadrature_order=radial_quadrature_order,
        current_field_basis=SHBasis(field_degree, magnetic_order),
        include_junction_current=True,
        outer_normal="dynamic",
        inner_normal_embedding=inner_embedding,
        outer_normal_embedding=outer_embedding,
    )
    print(
        f"  magnetic space: {gap.state_shape[0]} states, {perf_counter() - started:.1f}s",
        flush=True,
    )

    def impedance(points):
        theta = np.deg2rad(points.theta)
        B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        normal = np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape)
        return alfven_impedance_operator(
            B0, native["load_mass_density_kg_m3"], normal, boris_speed=native["boris_speed_m_s"]
        )

    def sheet_electric(points, current, *, conductance_factor=1):
        theta = np.deg2rad(points.theta)
        direction = np.sign(M) * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        direction /= np.linalg.norm(direction, axis=0)
        etaP, etaH = conductance_to_resistance(5.0, 3.0)
        resistance = perpendicular_resistance_tensor(etaP, etaH, direction)
        return np.einsum("cdp,dp...->cp...", resistance[:, 1:], current) / conductance_factor

    theta = np.deg2rad(grid.theta)
    direction = np.sign(M) * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    direction /= np.linalg.norm(direction, axis=0)
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(*conductance_to_resistance(5.0, 3.0), direction)[1:, 1:]
    )
    Z = impedance(grid)
    baseline = gap.impedance_evolution_operators(resistance, Z)
    # A conductance change alters only the sheet electric law. Reuse
    # the same induction solves mapping sheet/upper E into state rates.
    changed_state = (
        baseline["electric"] @ ((1 / 1.25) * resistance) @ gap.sheet_current
        + baseline["boundary_electric"] @ Z @ gap.outer_magnetic_load
    )
    stability = None
    if check_stability:
        stability = {
            name: magnetic_energy_stability(gap.energy_metric, evolution, times=(1, 10))
            for name, evolution in (("reference", baseline["state"]), ("response", changed_state))
        }
        print(f"  unforced energy stability: {stability}", flush=True)
    inputs = np.asarray(native["time_seconds"])
    times = np.unique(
        np.concatenate(
            [
                np.linspace(start, end, samples_per_interval + 1)
                for start, end in zip(inputs[:-1], inputs[1:], strict=True)
            ]
        )
    )
    held = np.searchsorted(inputs[1:], times, side="right").clip(max=inputs.size - 2)
    # Integrate work inside each input interval, never across a driving
    # jump. Extra samples do not change the held input or state.
    # Two orders expose sensitivity, not a rigorous error bound.
    exchange_rules = []
    for exchange_order in (exchange_quadrature_order, 2 * exchange_quadrature_order):
        nodes, weights = roots_legendre(exchange_order)
        duration = np.diff(inputs)[:, None]
        instants = inputs[:-1, None] + duration * (nodes + 1) / 2
        exchange_rules.append((instants, duration * weights / 2))
    evolution_times = np.unique(np.concatenate([times, *[t.ravel() for t, _ in exchange_rules]]))
    sample_indices = np.searchsorted(evolution_times, times)
    normal = np.broadcast_to([[1.0], [0.0], [0.0]], (3, grid.size))
    boundary_areas = R**2 * grid.area_weights
    field = gap.field_operator(comparison_grid, a)
    gradient = gap.basis.surface_gradient_operator(comparison_grid)
    Y = gap.basis.scalar_evaluation_operator(comparison_grid)
    results, histories = {}, {}
    histories.update(
        {
            "boundary/theta_degrees": grid.theta,
            "boundary/phi_degrees": grid.phi,
            "boundary/areas_m2": boundary_areas,
        }
    )
    regions = interface_regions(comparison_grid, a, R)
    for name in reference["magnetic"]:
        E_M, b_M = reference_fields(reference, grid, R, name)
        drive = impedance_boundary_traces(E_M, b_M, Z, normal, boundary_areas)["incoming_electric"]
        forcing = baseline["boundary_electric"](drive)
        initial = np.linalg.solve(baseline["state"].to_matrix(), -forcing[:, 0])
        original_evolution = evolve_gap_history(
            baseline["state"], inputs, forcing, initial, evolution_times
        )
        response_evolution = evolve_gap_history(
            changed_state, inputs, forcing, initial, evolution_times
        )
        original = original_evolution[:, sample_indices]
        response = response_evolution[:, sample_indices]
        print(f"  {name} histories evolved: {perf_counter() - started:.1f}s", flush=True)
        correction = response - original
        rate = changed_state(response) + forcing[:, held]
        reference_rate = baseline["state"](original) + forcing[:, held]
        K = gap.sheet_current(response)
        g = gap.outer_magnetic_load(response)
        E_upper = Z(g) + drive[..., held]
        results[name] = {
            **impedance_work_balance(
                gap, response, rate, sheet_E=resistance(K) / 1.25, upper_E=E_upper
            ),
            "final_outer_correction_rms_T": float(
                surface_rms(Y(gap.outer_Br_operator(correction)), comparison_grid.area_weights)[-1]
            ),
        }
        histories[f"{name}/input/incoming_electric"] = drive
        exchange = {}
        for label, evolution in (
            ("reference", original_evolution),
            ("response", response_evolution),
        ):
            state = evolution[:, sample_indices]
            electric = Z(gap.outer_magnetic_load(state)) + drive[..., held]
            traces = impedance_boundary_traces(
                electric, gap.outer_field(state), Z, normal, boundary_areas
            )
            histories.update(
                {f"{name}/{label}/boundary/{key}": value for key, value in traces.items()}
            )
            energies = []
            for instants, weights in exchange_rules:
                quadrature_state = evolution[:, np.searchsorted(evolution_times, instants)]
                magnetic = gap.outer_field(quadrature_state)
                electric = Z(gap.outer_magnetic_load(quadrature_state)) + drive[..., :-1, None]
                power = impedance_boundary_traces(electric, magnetic, Z, normal, boundary_areas)[
                    "power"
                ]
                energies.append(np.sum(weights * power, axis=-1))
            exchange[label] = {
                "outward_energy_J": energies[1].tolist(),
                "quadrature_change_J": (energies[1] - energies[0]).tolist(),
            }
        # Work is quadratic: the total-power change is NOT the work
        # of the correction alone. Keep the interference terms.
        histories[f"{name}/boundary_power_change_W"] = (
            histories[f"{name}/response/boundary/power"]
            - histories[f"{name}/reference/boundary/power"]
        )
        exchange["response_minus_reference"] = {
            key: (np.asarray(exchange["response"][key]) - exchange["reference"][key]).tolist()
            for key in ("outward_energy_J", "quadrature_change_J")
        }
        results[name]["boundary_exchange"] = exchange
        for label, state in (
            ("reference", original),
            ("response", response),
            ("correction", correction),
        ):
            q = gap.inner_Br_operator(state)
            B = field(state)
            jump = B[1:] - gradient(q / np.asarray(gap.basis.n)[:, None])
            histories[f"{name}/{label}/Br"] = Y(q)
            histories[f"{name}/{label}/outer_Br"] = Y(gap.outer_Br_operator(state))
            histories[f"{name}/{label}/K"] = np.stack((-jump[1], jump[0])) / MU0
            # Save physical SH normal coefficients for independent field
            # replay, not an unlabelled reduced-coordinate vector.
            histories[f"{name}/{label}/state"] = np.concatenate(
                (
                    q,
                    gap.volume_current_coordinates(state),
                    gap.junction_amplitude_operator(state),
                    gap.outer_Br_operator(state),
                )
            )
        for label, state_rate in (
            ("response", rate),
            ("reference", reference_rate),
            ("correction", rate - reference_rate),
        ):
            histories[f"{name}/{label}/rate"] = np.concatenate(
                (
                    gap.inner_Br_operator(state_rate),
                    gap.volume_current_coordinates(state_rate),
                    gap.junction_amplitude_operator(state_rate),
                    gap.outer_Br_operator(state_rate),
                )
            )

        results[name]["correction_rms"] = field_history_report(
            {
                quantity: histories[f"{name}/correction/{quantity}"]
                for quantity in ("Br", "outer_Br", "K")
            },
            comparison_grid.area_weights,
            regions,
        )

        if name != "linear":
            continue

        results[name]["initial_reference_normal_trace"] = normal_trace_attribution(
            gap, original[:, 0], reference_rate[:, 0], sheet_electric=sheet_electric
        )
        results[name]["response_footprint_faraday"] = footprint_faraday_history(
            gap,
            response,
            rate,
            sheet_electric=lambda points, K: sheet_electric(points, K, conductance_factor=1.25),
            # Tests extend to 2N; their products with retained degree-N
            # fields need degree-3N quadrature, even before checking
            # convergence of the nonpolynomial current cusp.
            quadrature_order=max(64, (3 * normal_degree + 2) // 2),
        )
        ribbon_components = {}
        for instant, index in (("initial", 0), ("final", -1)):
            checks = {"time_seconds": float(times[index])}
            for solution, state, state_rate in (
                ("reference", original[:, index], reference_rate[:, index]),
                ("response", response[:, index], rate[:, index]),
                ("correction", correction[:, index], rate[:, index] - reference_rate[:, index]),
            ):

                def sheet_probe(
                    points, current, solution=solution, original_state=original[:, index]
                ):
                    if solution == "reference":
                        return sheet_electric(points, current)
                    electric = sheet_electric(points, current, conductance_factor=1.25)
                    if solution == "correction":
                        # delta E_I=R1*K_delta+(R1-R0)*K_reference.
                        # The conductance-change forcing is nonzero at
                        # t=0+ even though the correction state is zero.
                        B = gap.field_operator(points, a)(original_state)
                        below = gap.basis.surface_gradient_operator(points)(
                            gap.inner_Br_operator(original_state) / gap.basis.n
                        )
                        original_current = np.stack((-(B[2] - below[1]), B[1] - below[0])) / MU0
                        electric += (1 / 1.25 - 1) * sheet_electric(points, original_current)
                    return electric

                def boundary_probe(points, B, solution=solution, index=index, name=name):
                    if solution != "correction":
                        E_ref, b_ref = reference_fields(reference, points, R, name)
                        B = B - b_ref[..., held[index]]
                    load = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
                    E = impedance(points)(load)
                    if solution != "correction":
                        E = E + E_ref[..., held[index]]
                    # The common native drive cancels from delta E_M.
                    # Probes are off grazing; no offset is introduced.
                    theta = np.deg2rad(points.theta)
                    return np.stack((-np.tan(theta) / 2 * E[1], E[1], E[2]))

                checks[solution] = impedance_ribbon_residuals(
                    gap,
                    state,
                    state_rate,
                    sheet_electric=sheet_probe,
                    boundary_electric=boundary_probe,
                    order=ribbon_order,
                    trace_order=trace_order,
                )
            ribbon_components[instant] = checks
        results[name]["ribbon_closure_components"] = ribbon_components
        # Preserve the established total-response report. The split
        # diagnoses baseline error; it does not remove it from totals.
        results[name]["ribbon_closure"] = ribbon_components["final"]["response"]
        results[name]["current_reconstruction"] = current_reconstruction_residuals(
            gap,
            np.stack(
                (
                    original[:, -1],
                    correction[:, -1],
                    rate[:, -1],
                    rate[:, -1] - reference_rate[:, -1],
                ),
                axis=-1,
            ),
            order=16,
        )
        results[name]["current_reconstruction"]["columns"] = [
            "reference_state",
            "correction_state",
            "response_rate",
            "correction_rate",
        ]
        results[name]["current_reconstruction"]["coordinate_units"] = ["T", "T", "T/s", "T/s"]
        results[name]["current_reconstruction"]["current_rms_units"] = [
            "A/m^2",
            "A/m^2",
            "A/(m^2 s)",
            "A/(m^2 s)",
        ]
        print(f"  {name} spatial checks complete; checking DOP853", flush=True)
        adaptive = evolve_gap_history(
            changed_state, inputs, forcing, initial, times, method="DOP853", rtol=1e-11, atol=1e-20
        )
        results[name]["adaptive_relative_error"] = float(
            np.linalg.norm(adaptive - response) / np.linalg.norm(response)
        )
    return (
        {
            "settings": list(settings),
            "radial_quadrature_order": radial_quadrature_order,
            "radial_grid": radial_grid,
            "shell_edges_m": gap.shell_edges.tolist(),
            "energy_stability": stability,
            "state_count": gap.state_shape[0],
            "normal_subspace": list(normal_subspace) if normal_subspace is not None else None,
            "saved_state_coordinates": "full SH normal traces; connected-current and junction coordinates",
            "boundary_exchange": {
                "meaning": "Signed reduced magnetic-energy work at the existing sphere; recorded, not deposited in MAGE; not necessarily radiation or full MHD energy flux",
                "interval_start_seconds": inputs[:-1].tolist(),
                "interval_end_seconds": inputs[1:].tolist(),
                "quadrature_orders": [exchange_quadrature_order, 2 * exchange_quadrature_order],
                "quadrature_change": "fine minus coarse, not a bound; refine independently of input cadence and output sampling",
                "frame": "orthonormal (r,theta,phi); normal points radially out of the gap",
                "trace_units": {
                    "tangential_electric": "V/m",
                    "magnetic_field": "T, perturbation relative to fixed B0",
                    "magnetic_load": "A/m",
                    "incoming_electric": "V/m, E_t-Zg; not a general MHD characteristic",
                    "outgoing_electric": "V/m, E_t+Zg; not a general MHD characteristic",
                    "power_density": "W/m^2, positive outward",
                    "power": "W, positive outward",
                },
            },
            "diagnostics": results,
            "elapsed_seconds": perf_counter() - started,
        },
        histories,
        times,
    )


def main(argv=None):
    """Separate native-input sensitivity from model refinement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run-log", required=True, type=Path)
    parser.add_argument("--ionosphere-radius", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Save the fixed native input fit without assembling an experimental gap model.",
    )
    resolutions = parser.add_mutually_exclusive_group()
    resolutions.add_argument("--cases", choices=tuple(RESOLUTIONS), nargs="+")
    resolutions.add_argument(
        "--resolution",
        nargs=5,
        type=int,
        action="append",
        metavar=("NORMAL", "CURRENT", "MAGNETIC", "SHELLS", "QUADRATURE"),
        help="Explicit resolution; repeat to refine independently of the fixed input fit.",
    )
    parser.add_argument("--steps", nargs="+", type=int)
    parser.add_argument("--input-degree", type=int, default=6)
    parser.add_argument("--input-order", type=int, default=3)
    parser.add_argument(
        "--radial-orders", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2]
    )
    parser.add_argument("--ribbon-order", type=int, default=6)
    parser.add_argument(
        "--exchange-quadrature-order",
        type=int,
        default=4,
        help="Gaussian order for interval boundary work; also evaluated at twice this order.",
    )
    parser.add_argument(
        "--trace-order",
        type=int,
        help="Independent Gaussian order for separating normal-Faraday and remaining ribbon errors; does not modify the solution.",
    )
    parser.add_argument(
        "--radial-grid",
        choices=("uniform", "cosine", "apex-cosine"),
        default="uniform",
        help="Shell spacing: cosine clusters physical radius; apex-cosine clusters sqrt(R-r), more strongly resolving the upper grazing boundary.",
    )
    parser.add_argument(
        "--check-stability", action="store_true", help="Audit unforced physical-energy growth."
    )
    parser.add_argument(
        "--normal-subspace",
        nargs=2,
        type=int,
        metavar=("INNER_SMOOTH", "OUTER"),
        help="Independent inner sqrt/log/xlog footprint modes plus low SH, and an outer SH degree; the resolution's NORMAL still sets their magnetic continuation degree.",
    )
    parser.add_argument(
        "--radial-quadrature-order",
        type=int,
        default=4,
        help="Gaussian nodes per radial interval for magnetic energy and volume work.",
    )
    args = parser.parse_args(argv)
    cases = (
        {f"resolution_{i + 1}": tuple(setting) for i, setting in enumerate(args.resolution)}
        if args.resolution is not None
        else {name: RESOLUTIONS[name] for name in args.cases or RESOLUTIONS}
    )
    if 1 not in args.radial_orders:
        parser.error("Include radial order 1 as the primary reconstruction.")
    metadata = read_gamera_run_metadata(args.run_log)
    with (
        backend_context("numpy"),
        GameraBoundaryReader(
            args.directory, radial_indices=tuple(range(max(args.radial_orders) + 1))
        ) as reader,
    ):
        if not np.isclose(metadata["length_scale_m"], reader.length_scale_m, rtol=1e-12):
            raise ValueError("Run-log and history length scales differ.")
        steps = reader.steps[:3] if args.steps is None else np.asarray(args.steps)
        if (
            len(steps) < 2
            or np.any(np.diff(steps) <= 0)
            or not np.all(np.isin(steps, reader.steps))
        ):
            raise ValueError("Choose at least two increasing saved GAMERA steps.")
        indices = np.searchsorted(reader.steps, steps)
        _, theta, phi = cartesian_to_spherical(reader.radial_face_position_m[:, 0, 0])
        source_grid = SphericalGrid(
            theta=theta, phi=phi, area_weights=reader.radial_face_solid_angle[0, 0]
        )
        R = float(
            np.average(
                reader.radial_face_radius_m[0, 0], weights=reader.radial_face_solid_angle[0, 0]
            )
        )
        if np.max(abs(reader.radial_face_radius_m[0, 0] / R - 1)) > 1e-6:
            raise ValueError("The dipole experiment needs a spherical MHD boundary.")
        sample = reader.read(int(steps[0]))
        native = {
            "directory": str(args.directory.resolve()),
            "run_log": metadata["source_log"],
            "steps": steps.tolist(),
            "time_seconds": reader.time_seconds[indices].tolist(),
            "inner_radius_m": args.ionosphere_radius,
            "outer_radius_m": R,
            "dipole_moment_T_m3": reader.mag_m0_nT * 1e-9 * reader.length_scale_m**3,
            "load_mass_density_kg_m3": float(
                np.average(sample["number_density"][0], weights=reader.solid_angle[0])
                * metadata["mass_per_number_kg"]
            ),
            "boris_speed_m_s": metadata.get("boris_speed_m_s"),
        }
        source = read_remix_boundary(
            args.directory / "msphere.mix.h5",
            steps,
            source_grid.theta,
            source_grid.phi,
            ionosphere_radius=args.ionosphere_radius,
            boundary_radius=R,
            fields=("potential",),
        )
        if not np.array_equal(
            source["time_seconds"], reader.time_seconds[indices]
        ) or not np.array_equal(source["mjd"], reader.mjd[indices]):
            raise ValueError("ReMIX and GAMERA clocks differ.")
        fields = {}
        for radial_order in args.radial_orders:
            values = []
            for step in steps:
                cartesian = reader.reconstruct_inner_magnetic_field(
                    int(step), radial_order=radial_order
                )
                enu = np.moveaxis(
                    ecef_to_enu(np.moveaxis(cartesian, 0, -1), 90 - theta, phi), -1, 0
                )
                values.append(np.stack((enu[2], -enu[1], enu[0])).reshape(3, -1))
            fields[("constant", "linear", "quadratic")[radial_order]] = np.stack(values, axis=-1)
        reference = fit_reference(
            SHBasis(args.input_degree, args.input_order), source_grid, source["potential"], fields
        )
        native["zero_extended_potential_area_fraction"] = float(
            source_grid.area_weights @ ~source["potential_coverage"] / (4 * np.pi)
        )

    c = np.sqrt(1 - args.ionosphere_radius / R)
    comparison_grid = boundary_quadrature([-1, -c, 0, c, 1], 40, 4 * args.input_order + 7)
    regions = interface_regions(comparison_grid, args.ionosphere_radius, R)
    report = {
        "completed": False,
        "current_coordinates": DipoleCurrentBasis.coordinate_convention,
        "native": native,
        "input_degree": args.input_degree,
        "input_order": args.input_order,
        "input_fit": reference["diagnostics"],
        "comparison_regions": {
            "interface_half_width_degrees": INTERFACE_HALF_WIDTH_DEGREES,
            "inner_interface_colatitudes_degrees": [
                float(np.rad2deg(np.arccos(c))),
                float(180 - np.rad2deg(np.arccos(c))),
            ],
            "outer_interface_colatitude_degrees": 90.0,
            "meaning": "fixed diagnostic bands, not a physical sheet width or input smoothing",
            "relative_error_scale": "peak whole-history GLOBAL reference correction RMS, shared by all regions; None for a zero reference",
            "reference_for_comparisons": "newer resolution for spatial refinement; linear cell-to-face reconstruction for input sensitivity",
        },
        "assumptions": {
            "boundary": "local full impedance; dynamic outer Br; no remote return or exact transparency",
            "reference_E": "curl-free fitted ReMIX convection potential on true face; explicit finite-ideal grazing constraint, not native edge EMF",
            "reference_E_fidelity": "voltage-fit RMS does not establish electric-field fidelity; native edge EMF is unavailable and the mapped potential has interpolation/zero-extension boundaries",
            "reference_B": "fitted tangential cell-to-face perturbation reconstruction; normal field not imposed",
            "reference_interior": "reduced first equilibrium then same native drive; NOT a MAGE interior reconstruction",
            "load_density": "frozen first-cell area mean, not measured face density",
            "sheet": "SigmaP=5S, SigmaH=3S, zero wind; both conductances raised25% at initial time",
            "time": "zero-order-held native drive; input knots never moved to output samples",
            "saved_rates": "equation rates with the right-held input at interior knots; final endpoint retains the last interval's input",
            "gap_inertia": "omitted; gap transit-time separation not established by boundary density",
            "input_filter": "fixed SH input bandlimit and declared grazing constraint; no internal damping or singular-value truncation",
        },
        "cases": {},
        "comparisons": {},
        "history_comparisons": {},
    }
    saved = {
        # Retain the actual fixed fit, so independent boundary replays
        # need neither the native providers nor another input fit.
        "input/time_seconds": np.asarray(native["time_seconds"]),
        "input/voltage_coefficients": np.asarray(reference["voltage"]),
        **{
            f"input/tangential_magnetic_coefficients/{name}": np.asarray(value)
            for name, value in reference["magnetic"].items()
        },
        "theta": comparison_grid.theta,
        "phi": comparison_grid.phi,
        "area_weights": comparison_grid.area_weights,
        **{f"near_interface/{quantity}": mask for quantity, mask in regions.items()},
    }
    previous = None
    if args.prepare_only:
        report["completed"] = True
        report["scope"] = "Prepared native input only; no model validation claimed."
        np.savez_compressed(args.output.with_suffix(".npz"), **saved)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved fixed native input {args.output}", flush=True)
        return
    for name, settings in cases.items():
        print(f"Running {name}: {settings}", flush=True)
        with backend_context("numpy"):
            result, histories, times = run_case(
                native,
                reference,
                settings,
                comparison_grid,
                ribbon_order=args.ribbon_order,
                radial_quadrature_order=args.radial_quadrature_order,
                radial_grid=args.radial_grid,
                check_stability=args.check_stability,
                trace_order=args.trace_order,
                exchange_quadrature_order=args.exchange_quadrature_order,
                normal_subspace=args.normal_subspace,
            )
        report["cases"][name] = result
        report["sample_times_seconds"] = times.tolist()
        if previous is not None:
            prior, old = previous
            report["comparisons"][f"{prior}->{name}"] = {
                quantity: float(
                    surface_rms(
                        histories[f"linear/correction/{quantity}"]
                        - old[f"linear/correction/{quantity}"],
                        comparison_grid.area_weights,
                    )[-1]
                    / surface_rms(
                        histories[f"linear/correction/{quantity}"], comparison_grid.area_weights
                    )[-1]
                )
                for quantity in ("Br", "outer_Br", "K")
            }
            report["history_comparisons"][f"{prior}->{name}"] = field_history_report(
                {
                    quantity: old[f"linear/correction/{quantity}"]
                    for quantity in ("Br", "outer_Br", "K")
                },
                comparison_grid.area_weights,
                regions,
                reference={
                    quantity: histories[f"linear/correction/{quantity}"]
                    for quantity in ("Br", "outer_Br", "K")
                },
            )
        report["comparisons"][f"{name}/input"] = {
            reconstruction: {
                quantity: float(
                    surface_rms(
                        histories[f"{reconstruction}/correction/{quantity}"]
                        - histories[f"linear/correction/{quantity}"],
                        comparison_grid.area_weights,
                    )[-1]
                    / surface_rms(
                        histories[f"linear/correction/{quantity}"], comparison_grid.area_weights
                    )[-1]
                )
                for quantity in ("Br", "outer_Br", "K")
            }
            for reconstruction in reference["magnetic"]
            if reconstruction != "linear"
        }
        report["history_comparisons"][f"{name}/input"] = {
            reconstruction: field_history_report(
                {
                    quantity: histories[f"{reconstruction}/correction/{quantity}"]
                    for quantity in ("Br", "outer_Br", "K")
                },
                comparison_grid.area_weights,
                regions,
                reference={
                    quantity: histories[f"linear/correction/{quantity}"]
                    for quantity in ("Br", "outer_Br", "K")
                },
            )
            for reconstruction in reference["magnetic"]
            if reconstruction != "linear"
        }
        saved.update({f"{name}/{key}": values for key, values in histories.items()})
        saved["time_seconds"] = times
        previous = name, histories
        # Preserve completed histories if a finer case is unresolved.
        np.savez_compressed(args.output.with_suffix(".npz"), **saved)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"  done in {result['elapsed_seconds']:.1f}s", flush=True)
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
