"""Check native input assumptions and dipole-gap spatial convergence.

Run from the repository root with
python -m scripts.tools.check_mage_gap.
This experiment does not change the normal input reader or Simulation.
It uses the true inner magnetospheric face, fixed outer perturbation Br,
a stationary Boris-corrected shear load, uniform sheet conductances and
zero wind. The initial state is the reduced model's equilibrium, NOT
a reconstructed native MAGE interior. The incoming shear reference uses
ReMIX voltage and current moments integrated directly from magnetic B.
Cell-to-face magnetic reconstruction is varied separately from the
model resolution.
The fixed-normal CORRECTION is a separate experimental constraint,
not a consequence of the native reference's fixed normal flux.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context, get_array_module, pointwise_component_map, take_linear_map
from kompe.spherical_coordinates import cartesian_to_spherical, ecef_to_enu
from scripts.tools.check_current_potential import (
    regional_weak_faraday_residual,
    weak_faraday_residual,
)
from scripts.tools.check_dipole_gap import boundary_quadrature, current_reconstruction_residuals

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
    ribbon_flux_operator,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gamera import GameraBoundaryReader
from pynamit.workflows.mage.gap import evolve_gap_history, project_gap_reference
from pynamit.workflows.mage.plasma import read_gamera_run_metadata
from pynamit.workflows.mage.remix import read_remix_boundary

# Degree, cap/closed patches, radial shells, quadrature.
RESOLUTIONS = {
    "base": (6, 2, 1, 12, 12),
    "harmonics": (8, 2, 1, 12, 12),
    "higher_harmonics": (10, 2, 1, 12, 12),
    "patches": (10, 3, 2, 12, 12),
    "radial": (10, 3, 2, 24, 12),
    "quadrature": (10, 3, 2, 24, 18),
    "more_harmonics": (14, 3, 2, 24, 18),
    "more_patches": (14, 4, 3, 24, 18),
    # Nested flux partitions; hold the incoming field (or the whole
    # voltage space) fixed to separate input and state resolution.
    "sh14": (14, 2, 1, 24, 36),
    "sh22": (22, 2, 1, 24, 36),
    "sh30": (30, 2, 1, 24, 36),
    "flux4": (30, 4, 2, 24, 36),
    "flux8": (30, 8, 4, 24, 36),
    "sh46": (46, 8, 4, 24, 36),
    "flux16": (46, 16, 8, 24, 36),
    "sh62": (62, 8, 4, 24, 48),
    "flux16_sh62": (62, 16, 8, 24, 48),
    "flux4_sh62": (62, 4, 2, 24, 48),
    "flux8_sh94": (94, 8, 4, 48, 64),
    "flux16_sh94": (94, 16, 8, 48, 64),
    "radial48": (62, 8, 4, 48, 48),
}


def surface_rms(values, weights):
    """Area-weighted scalar/vector RMS at each time, on the CPU."""
    values = np.asarray(values).reshape(-1, weights.size, values.shape[-1])
    return np.sqrt(np.einsum("cpt,p,cpt->t", values, weights, values) / np.sum(weights))


def ribbon_closure_residuals(gap, state, rate, voltage, *, conductance_factor=1, order=48):
    """Compare endpoint E with full magnetic ribbon induction.

    Four fixed off-grid lines sample both cap branches and two closed
    connectors, at locations independent of the state-space resolution.
    This benchmark uses the same declared uniform conductances and zero
    wind as run_case, with unprojected Ohm's law at the endpoints.
    Both the potential and current-carrying parts of B_dot are retained.
    """
    a, R, M = gap.inner_radius, gap.outer_radius, gap.dipole_moment
    fc = a / R
    f = np.array([0.25 * fc, 0.7 * fc, fc + 0.3 * (1 - fc), fc + 0.75 * (1 - fc)])
    phi = np.array([17.0, 133.0, 43.0, 217.0])
    closed = f > fc
    start = np.arcsin(np.sqrt(f))
    end = np.where(closed, np.pi - start, np.arcsin(np.sqrt(np.minimum(f / fc, 1))))
    start[1], end[1] = np.pi - start[1], np.pi - end[1]
    ribbon = dipole_ribbon_quadrature(
        M / a * f, phi, np.rad2deg(start), np.rad2deg(end), dipole_moment=M, quadrature_order=order
    )
    samples = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
    magnetic_rate = gap.field_operators(samples, ribbon["r"].ravel())[0](rate)
    flux_rate = ribbon_flux_operator(ribbon["area_weights"])(magnetic_rate)
    ends = SphericalGrid(
        theta=ribbon["endpoint_theta"].ravel(), phi=ribbon["endpoint_phi"].ravel()
    )
    radii = np.stack((np.full(4, a), np.where(closed, a, R)))
    B = gap.field_operators(ends, radii.ravel())[0](state)
    below = gap.basis.surface_gradient_operator(ends)(gap.inner_Br_operator(state) / gap.basis.n)
    jump = np.asarray(B[1:] - below)
    K = np.stack((-jump[1], jump[0])) / MU0
    theta = np.deg2rad(ends.theta)
    direction = np.sign(M) * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    direction /= np.linalg.norm(direction, axis=0)
    etaP, etaH = conductance_to_resistance(5 * conductance_factor, 3 * conductance_factor)
    resistance = perpendicular_resistance_tensor(etaP, etaH, direction)
    E_sheet = np.einsum("cdp,dp->cp", resistance[:, 1:], K)
    E_upper = (
        -np.asarray(
            gap.voltage_basis.surface_gradient_operator(ends)(gap.voltage_embedding(voltage))
        )
        / R
    )
    E_upper = np.concatenate(((-np.tan(theta) / 2 * E_upper[0])[None], E_upper))
    is_sheet = np.r_[np.ones(4, dtype=bool), closed]
    E = np.where(is_sheet[None], E_sheet, E_upper).reshape(3, 2, 4).transpose(1, 0, 2)
    covectors = np.einsum("elcp,ecp->elp", ribbon["endpoint_tangents"], E)
    endpoint_difference = covectors[0] - covectors[1]
    transport, induction = ribbon_electric_field_operators(ribbon)
    reconstructed = np.asarray(transport(E[0]) + induction(magnetic_rate))
    return {
        "quadrature_order": order,
        "flux_labels": f.tolist(),
        "longitudes_deg": phi.tolist(),
        "endpoint_E_V_m": E.tolist(),
        "reconstructed_endpoint_E_V_m": reconstructed.tolist(),
        "flux_rate": np.asarray(flux_rate).tolist(),
        "endpoint_covector_difference": endpoint_difference.tolist(),
        "electric_relative_rms": {
            name: float(
                np.linalg.norm((reconstructed - E[1])[:, selected])
                / np.linalg.norm(E[1][:, selected])
            )
            for name, selected in (("caps", ~closed), ("closed", closed))
        },
    }


def embed_incoming_voltage(basis, coefficients, gap):
    """Embed the same SH voltage field in a finer boundary space.

    This changes neither the forcing function nor its gauge. It allows
    the outgoing-load approximation to be refined independently of
    incoming data. Every source mode and its finite-energy grazing
    condition must be retained; no least-squares refitting is used.
    """
    target = gap.voltage_basis
    if basis.schmidt_quasi_normalized != target.schmidt_quasi_normalized:
        raise ValueError("Incoming voltage bases must share their SH normalization.")
    source_modes = [
        *(("cos", *p) for p in basis.cosine_index_pairs),
        *(("sin", *p) for p in basis.sine_index_pairs),
    ]
    target_modes = [
        *(("cos", *p) for p in target.cosine_index_pairs),
        *(("sin", *p) for p in target.sine_index_pairs),
    ]
    indices = {mode: i for i, mode in enumerate(target_modes)}
    if not all(mode in indices for mode in source_modes):
        raise ValueError("The refined voltage space must retain every source harmonic.")
    selection = take_linear_map(
        (target.coefficient_count,), [indices[mode] for mode in source_modes]
    )
    coefficients = selection.adjoint()(coefficients)
    voltage = gap.voltage_embedding.adjoint()(coefficients)
    xp = get_array_module(coefficients)
    residual = xp.linalg.norm(gap.voltage_embedding(voltage) - coefficients, axis=0)
    roundoff = 20 * target.coefficient_count * xp.finfo(coefficients.dtype).eps
    if bool(xp.any(residual > roundoff * xp.linalg.norm(coefficients, axis=0))):
        raise ValueError("The supplied incoming field does not satisfy the grazing condition.")
    return voltage


def run_case(
    native,
    settings,
    comparison_grid,
    source,
    *,
    magnetic_order=3,
    voltage_basis=None,
    incoming_reference=None,
    current_degree=None,
    current_field_degree=None,
    flux_spacing="flux",
    check_ribbons=False,
    ribbon_order=48,
    check_weak=False,
    weak_test_degree=4,
    weak_radial_order=4,
    samples_per_interval=8,
):
    """Precompute the equations, then compare drives and sheet loads."""
    started = perf_counter()
    degree, cap_count, closed_count, shells, order = settings
    # An even 2*M partition loses one Nyquist phase. Retain all sine
    # and cosine currents admitted by the magnetic/voltage spaces.
    sectors = 2 * magnetic_order + 1
    a, R = native["inner_radius_m"], native["outer_radius_m"]
    ratio = a / R
    basis = SHBasis(degree, magnetic_order)
    current_field_basis = (
        basis if current_field_degree is None else SHBasis(current_field_degree, magnetic_order)
    )
    voltage_basis = basis if voltage_basis is None else voltage_basis
    if voltage_basis.max_order > magnetic_order:
        raise ValueError("The magnetic current space must resolve every voltage longitude order.")
    # The material coefficients are axisymmetric. Longitude quadrature
    # need only resolve products of the retained Fourier modes.
    longitudes = 2 * max(basis.max_order, voltage_basis.max_order) + 1
    if current_degree is not None:
        flux_edges = None
        currents = DipoleCurrentBasis(
            current_degree,
            magnetic_order,
            inner_radius=a,
            outer_radius=R,
            dipole_moment=native["dipole_moment_T_m3"],
        )
    elif flux_spacing == "flux":
        flux_edges = np.r_[
            np.linspace(0, ratio, cap_count + 1), np.linspace(ratio, 1, closed_count + 1)[1:]
        ]
    elif flux_spacing == "colatitude":
        theta_c = np.arcsin(np.sqrt(ratio))
        theta_edges = np.r_[
            np.linspace(0, theta_c, cap_count + 1),
            np.linspace(theta_c, np.pi / 2, closed_count + 1)[1:],
        ]
        flux_edges = np.sin(theta_edges) ** 2
        # Retain the exactly declared physical endpoints and separator.
        flux_edges[[0, cap_count, -1]] = [0, ratio, 1]
    else:
        raise ValueError("flux_spacing must be flux or colatitude.")
    if current_degree is None:
        currents = dipole_gap_segments(
            flux_edges,
            np.linspace(0, 360, sectors + 1),
            inner_radius=a,
            outer_radius=R,
            dipole_moment=native["dipole_moment_T_m3"],
        )
    if sectors == 1 and current_degree is None:
        grid = dipole_boundary_grid(currents, order, longitudes)
    else:
        # The regular non-axisymmetric field is a finite SH sum, so
        # its trace is smooth across current-patch edges. Only the
        # actual junction jump and the grazing load need splitting.
        c = np.sqrt(1 - ratio)
        grid = boundary_quadrature(
            [-1, -c, 0, c, 1],
            max(
                order, degree + 2, current_field_basis.max_degree + 2, voltage_basis.max_degree + 2
            ),
            longitudes,
        )
    gap = DipoleGap(
        currents,
        basis,
        grid,
        np.linspace(a, R, shells + 1),
        current_quadrature_order=order,
        radial_quadrature_order=4,
        voltage_basis=voltage_basis,
        current_field_basis=current_field_basis,
        include_junction_current=True,
    )
    xp = get_array_module()
    theta = xp.deg2rad(xp.asarray(grid.theta))
    direction = np.sign(gap.dipole_moment) * xp.stack(
        (2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta))
    )
    direction /= xp.linalg.norm(direction, axis=0)
    etaP, etaH = conductance_to_resistance(xp.full(grid.size, 5.0), xp.full(grid.size, 3.0))
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(etaP, etaH, direction)[1:, 1:]
    )
    boundary = gap.boundary_operators(
        xp.full(grid.size, native["load_mass_density_kg_m3"]),
        boris_speed=native["boris_speed_m_s"],
    )
    baseline = gap.evolution_operators(resistance, boundary)
    # Raise BOTH conductances by 25%; their inverse tensor scales down.
    changed = gap.evolution_operators((1 / 1.25) * resistance, boundary)
    condition = float(np.linalg.cond(baseline["state"].to_matrix(backend="numpy")))

    if not (
        np.array_equal(source["time_seconds"], native["time_seconds"])
        and np.array_equal(source["mjd"], native["mjd"])
    ):
        raise ValueError("ReMIX and GAMERA clocks do not match exactly.")
    references = source["magnetic_field"]
    source_grid = source["grid"]
    # One quadrature/Gram solve for all independent input histories.
    if incoming_reference is None:
        projected_all = project_gap_reference(
            gap,
            boundary,
            np.tile(source["potential"], (1, len(references))),
            magnetic_field=np.concatenate(list(references.values()), axis=-1),
            grid=source_grid,
        )
        incoming_reference = {
            "basis": gap.voltage_basis,
            "coefficients": gap.voltage_embedding(projected_all["incoming_voltage"]),
            "projection": projected_all,
        }
    else:
        projected_all = {
            **incoming_reference["projection"],
            "incoming_voltage": embed_incoming_voltage(
                incoming_reference["basis"], incoming_reference["coefficients"], gap
            ),
        }

    inputs = source["time_seconds"]
    times = np.unique(
        np.concatenate(
            [
                np.linspace(start, end, samples_per_interval + 1)
                for start, end in zip(inputs[:-1], inputs[1:], strict=True)
            ]
        )
    )
    held_indices = np.searchsorted(inputs[1:], times, side="right").clip(max=inputs.size - 2)
    Y = gap.basis.scalar_evaluation_operator(comparison_grid)
    current = gap.current_operator(comparison_grid, a)
    above, _ = gap.field_operators(comparison_grid, a)
    grad = gap.basis.surface_gradient_array(comparison_grid) / xp.asarray(gap.basis.n)
    admittance = boundary["admittance"].to_matrix()
    diagnostics, histories = {}, {}
    for index, (name, magnetic) in enumerate(references.items()):
        projected = {
            key: values[..., index * inputs.size : (index + 1) * inputs.size]
            for key, values in projected_all.items()
        }
        chi = projected["incoming_voltage"]
        initial = xp.linalg.solve(baseline["state"].to_matrix(), -baseline["incoming"](chi[:, 0]))
        baseline_forcing = baseline["incoming"](chi)
        changed_forcing = changed["incoming"](chi)
        reference = evolve_gap_history(baseline["state"], inputs, baseline_forcing, initial, times)
        response = evolve_gap_history(changed["state"], inputs, changed_forcing, initial, times)
        correction = response - reference
        K = gap.sheet_current(response)
        J = boundary["current_moments"](gap.outer_field(response))
        delta_J = boundary["current_moments"](gap.outer_field(correction))
        voltage = xp.linalg.solve(admittance, J) + chi[:, held_indices]
        sheet_power = xp.sum(
            a**2 * xp.asarray(grid.area_weights)[None, :, None] * K * (resistance(K) / 1.25),
            axis=(0, 1),
        )
        boundary_power = xp.sum(J * voltage, axis=0)
        rate = changed["state"](response) + changed["incoming"](chi[:, held_indices])
        energy_rate = xp.sum(response * gap.energy_metric(rate), axis=0)
        volume_work = (
            xp.zeros_like(energy_rate)
            if gap.volume_induction is None
            else xp.sum(response * gap.volume_induction(rate), axis=0)
        )
        # This experiment fixes z=Br_outer=0, so H_xz and C_outer
        # contribute no prescribed-boundary work or energy derivative.
        boundary_only = energy_rate + sheet_power + boundary_power
        energy_residual = boundary_only + volume_work
        balance_scale = float(
            xp.max(
                xp.abs(energy_rate)
                + xp.abs(sheet_power)
                + xp.abs(boundary_power)
                + xp.abs(volume_work)
            )
        )
        correction_power = xp.sum(delta_J * xp.linalg.solve(admittance, delta_J), axis=0)
        diagnostics[name] = {
            "magnetic_energy_rate_W": np.asarray(energy_rate).tolist(),
            "sheet_power_W": np.asarray(sheet_power).tolist(),
            "upper_boundary_power_W": np.asarray(boundary_power).tolist(),
            "volume_induction_work_W": np.asarray(volume_work).tolist(),
            "boundary_only_energy_residual_W": np.asarray(boundary_only).tolist(),
            "energy_balance_residual_W": np.asarray(energy_residual).tolist(),
            "energy_balance_relative_error": float(xp.max(xp.abs(energy_residual))) / balance_scale
            if balance_scale
            else None,
            "volume_work_meaning": "signed state.C.rate with fixed zero outer Br; finite-space induction work, not dissipation or an energy metric",
            "potential_fit_relative_rms": (
                surface_rms(projected["potential_remainder"], source_grid.area_weights)
                / surface_rms(
                    source["potential"] - np.asarray(projected["potential_gauge"]),
                    source_grid.area_weights,
                )
            ).tolist(),
            "magnetic_remainder_relative_rms": (
                surface_rms(projected["magnetic_remainder"], source_grid.area_weights)
                / surface_rms(magnetic, source_grid.area_weights)
            ).tolist(),
            "net_source_current_A": np.asarray(projected["net_current"]).tolist(),
            "minimum_correction_load_power_W": float(xp.min(correction_power)),
            "final_correction_load_power_W": float(correction_power[-1]),
        }
        # Retain the boundary closure itself, not only plotted fields.
        # Input coefficients use native times; state/rate/voltage use
        # output times. Applied incoming/response voltage uses the
        # load basis; source voltage/current moments retain the first
        # projection basis, recorded as input_voltage_degree/order.
        histories[f"{name}/input/incoming_voltage"] = np.asarray(chi)
        histories[f"{name}/input/voltage"] = np.asarray(projected["voltage"])
        histories[f"{name}/input/current_moments"] = np.asarray(projected["current_moments"])
        histories[f"{name}/response/voltage"] = np.asarray(voltage)
        histories[f"{name}/response/current_moments"] = np.asarray(J)
        histories[f"{name}/response/rate"] = np.asarray(rate)
        for label, state in (
            ("reference", reference),
            ("response", response),
            ("correction", correction),
        ):
            q = gap.inner_Br_operator(state)
            field = above(state)
            delta_Bt = field[1:] - xp.einsum("cpk,kt->cpt", grad, q)
            histories[f"{name}/{label}/Br"] = np.asarray(Y(q))
            histories[f"{name}/{label}/K"] = np.asarray(
                xp.stack((-delta_Bt[1], delta_Bt[0])) / MU0
            )
            histories[f"{name}/{label}/junction_B"] = np.asarray(
                gap.junction_amplitude_operator(state)
            )
            histories[f"{name}/{label}/jr"] = np.asarray(current(state)[0])
            histories[f"{name}/{label}/state"] = np.asarray(state)
        if name == "linear":
            if check_weak:
                reference_rate = baseline["state"](reference) + baseline["incoming"](
                    chi[:, held_indices]
                )
                E_response = resistance(K) / 1.25
                E_reference = resistance(gap.sheet_current(reference))
                for label, check in (
                    ("weak_faraday", weak_faraday_residual),
                    ("regional_weak_faraday", regional_weak_faraday_residual),
                ):
                    diagnostics[name][label] = check(
                        gap,
                        xp.stack((rate, rate - reference_rate), axis=-1),
                        xp.stack((E_response, E_response - E_reference), axis=-1),
                        xp.stack((voltage, xp.linalg.solve(admittance, delta_J)), axis=-1),
                        test_degree=weak_test_degree,
                        radial_order=weak_radial_order,
                    )
                    diagnostics[name][label]["history_axes"] = ["output_time", "solution"]
                    diagnostics[name][label]["solutions"] = ["response", "correction"]
            if check_ribbons:
                diagnostics[name]["ribbon_closure"] = ribbon_closure_residuals(
                    gap,
                    response[:, -1],
                    rate[:, -1],
                    voltage[:, -1],
                    conductance_factor=1.25,
                    order=ribbon_order,
                )
            diagnostics[name]["current_reconstruction"] = current_reconstruction_residuals(
                gap, xp.stack((reference[:, -1], correction[:, -1]), axis=1), order=16
            )
            diagnostics[name]["current_reconstruction"]["columns"] = [
                "final_reference",
                "final_correction",
            ]
            adaptive = evolve_gap_history(
                changed["state"],
                inputs,
                changed_forcing,
                initial,
                times,
                method="DOP853",
                rtol=1e-11,
                atol=1e-20,
            )
            identical = evolve_gap_history(
                baseline["state"],
                inputs,
                baseline_forcing,
                initial,
                times,
                method="DOP853",
                rtol=1e-11,
                atol=1e-20,
            )
            denser_times = np.unique(np.r_[times, (times[:-1] + times[1:]) / 2])
            denser = evolve_gap_history(
                changed["state"], inputs, changed_forcing, initial, denser_times
            )
            diagnostics[name]["adaptive_relative_error"] = float(
                xp.linalg.norm(adaptive - response) / xp.linalg.norm(response)
            )
            diagnostics[name]["unchanged_reference_relative_error"] = float(
                xp.linalg.norm(identical - reference) / xp.linalg.norm(reference)
            )
            diagnostics[name]["output_refinement_relative_error"] = float(
                xp.linalg.norm(denser[:, np.searchsorted(denser_times, times)] - response)
                / xp.linalg.norm(response)
            )
    return (
        {
            "settings": {
                "degree": degree,
                "current_field_degree": current_field_basis.max_degree,
                "radial_shells": shells,
                "quadrature_order": order,
                **(
                    {"cap_patches": cap_count, "closed_patches": closed_count}
                    if current_degree is None
                    else {"current_degree": current_degree}
                ),
            },
            "state_count": gap.state_shape[0],
            "longitude_sectors": sectors if current_degree is None else None,
            "current_degree": current_degree,
            "current_coordinates": (
                DipoleCurrentBasis.coordinate_convention if current_degree is not None else None
            ),
            "magnetic_order": basis.max_order,
            "voltage_degree": voltage_basis.max_degree,
            "voltage_order": voltage_basis.max_order,
            "input_voltage_degree": incoming_reference["basis"].max_degree,
            "input_voltage_order": incoming_reference["basis"].max_order,
            "model_longitudes": longitudes,
            "flux_spacing": flux_spacing if current_degree is None else None,
            "flux_edges": flux_edges.tolist() if current_degree is None else None,
            "equilibrium_condition": condition,
            "junction_orders": gap.junction_orders.tolist(),
            "diagnostics": diagnostics,
            "elapsed_seconds": perf_counter() - started,
        },
        histories,
        times,
        incoming_reference,
    )


def main(argv=None):
    """Compare input, spatial and temporal errors independently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current-degree",
        type=int,
        help="Use connected-region polynomials with regular upper normal current and Fourier longitude modes.",
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run-log", required=True, type=Path)
    parser.add_argument("--ionosphere-radius", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", nargs="+", type=int, help="Saved IDs; default: first three.")
    parser.add_argument(
        "--all-steps", action="store_true", help="Use every saved native timestamp."
    )
    parser.add_argument(
        "--samples-per-interval",
        type=int,
        default=8,
        help="Output intervals per native input interval; events always use native times.",
    )
    parser.add_argument("--magnetic-order", type=int, default=3)
    parser.add_argument("--flux-spacing", choices=("flux", "colatitude"), default="flux")
    parser.add_argument(
        "--voltage-degree",
        type=int,
        default=6,
        help="Fixed voltage/load space, independent of state refinement.",
    )
    parser.add_argument("--voltage-order", type=int, default=3)
    parser.add_argument(
        "--load-degrees",
        nargs="+",
        type=int,
        help="Refine one case's outgoing voltage space; hold the first incoming projection fixed.",
    )
    parser.add_argument(
        "--current-field-degrees",
        type=int,
        nargs="+",
        help="Refine one case's volume-current magnetic reconstruction without adding state variables.",
    )
    parser.add_argument(
        "--check-ribbons",
        action="store_true",
        help="Audit independent gap-to-boundary electric matching (slower).",
    )
    parser.add_argument(
        "--ribbon-order", type=int, default=48, help="Independent field-line quadrature order."
    )
    parser.add_argument(
        "--check-weak",
        action="store_true",
        help="Test Faraday against exact smooth magnetic fields.",
    )
    parser.add_argument("--weak-test-degree", type=int, default=4)
    parser.add_argument("--weak-radial-order", type=int, default=4)
    parser.add_argument(
        "--radial-orders",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Cell-to-face magnetic reconstructions; one is the primary reference.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(RESOLUTIONS),
        default=["sh14", "sh22", "sh30", "flux4", "flux8"],
    )
    args = parser.parse_args(argv)
    if args.all_steps and args.steps is not None:
        parser.error("Choose --steps or --all-steps, not both.")
    if args.samples_per_interval < 1:
        parser.error("--samples-per-interval must be positive.")
    if args.ribbon_order < 1:
        parser.error("--ribbon-order must be positive.")
    if args.weak_test_degree < 0 or args.weak_radial_order < 1:
        parser.error("--weak-test-degree must be nonnegative and --weak-radial-order positive.")
    if 1 not in args.radial_orders or not set(args.radial_orders) <= {0, 1, 2}:
        parser.error("--radial-orders must include 1 and select from 0, 1, 2.")
    cases = [(name, RESOLUTIONS[name], args.voltage_degree) for name in args.cases]
    if args.load_degrees is not None:
        if len(cases) != 1 or np.any(np.diff(args.load_degrees) <= 0):
            parser.error("--load-degrees needs one magnetic case and increasing degrees.")
        name, settings, _ = cases[0]
        cases = [(f"{name}_load{degree}", settings, degree) for degree in args.load_degrees]
    if args.current_field_degrees is not None:
        if len(args.cases) != 1 or np.any(np.diff(args.current_field_degrees) <= 0):
            parser.error(
                "--current-field-degrees needs one normal-field case and increasing degrees."
            )
    cases = [
        (
            name if field_degree is None else f"{name}_field{field_degree}",
            settings,
            load,
            field_degree,
        )
        for name, settings, load in cases
        for field_degree in (args.current_field_degrees or [None])
    ]
    metadata = read_gamera_run_metadata(args.run_log)
    with (
        backend_context("numpy"),
        GameraBoundaryReader(
            args.directory, radial_indices=tuple(range(max(args.radial_orders) + 1))
        ) as reader,
    ):
        if not np.isclose(metadata["length_scale_m"], reader.length_scale_m, rtol=1e-12):
            raise ValueError("Run-log and grid length normalizations disagree.")
        steps = (
            (reader.steps if args.all_steps else reader.steps[:3])
            if args.steps is None
            else np.asarray(args.steps)
        )
        if (
            len(steps) < 2
            or np.any(np.diff(steps) <= 0)
            or not np.all(np.isin(steps, reader.steps))
        ):
            raise ValueError("Choose at least two increasing saved GAMERA steps.")
        indices = np.searchsorted(reader.steps, steps)
        sample = reader.read(int(steps[0]))
        _, theta, phi = cartesian_to_spherical(reader.radial_face_position_m[:, 0, 0])
        source_grid = SphericalGrid(
            theta=theta, phi=phi, area_weights=reader.radial_face_solid_angle[0, 0]
        )
        radius = float(
            np.average(
                reader.radial_face_radius_m[0, 0],
                weights=source_grid.area_weights.reshape(theta.shape),
            )
        )
        if np.max(abs(reader.radial_face_radius_m[0, 0] / radius - 1)) > 1e-6:
            raise ValueError("This reduced reference requires a spherical inner MHD boundary.")
        native = {
            "source_directory": str(args.directory.resolve()),
            "run_log": metadata["source_log"],
            "steps": steps.tolist(),
            "time_seconds": reader.time_seconds[indices].tolist(),
            "mjd": reader.mjd[indices].tolist(),
            "inner_radius_m": args.ionosphere_radius,
            "outer_radius_m": radius,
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
            boundary_radius=radius,
            fields=("potential",),
        )
        source["grid"] = source_grid
        source["magnetic_field"] = {}
        for radial_order in args.radial_orders:
            fields = []
            for step in steps:
                cartesian = reader.reconstruct_inner_magnetic_field(
                    int(step), radial_order=radial_order
                )
                enu = np.moveaxis(
                    ecef_to_enu(np.moveaxis(cartesian, 0, -1), 90 - theta, phi), -1, 0
                )
                fields.append(np.stack((enu[2], -enu[1], enu[0])).reshape(3, -1))
            name = ("constant", "linear", "quadratic")[radial_order]
            source["magnetic_field"][name] = np.stack(fields, axis=-1)
        native["zero_extended_potential_area_fraction"] = float(
            source_grid.area_weights @ ~source["potential_coverage"] / (4 * np.pi)
        )
        native["magnetic_input_rms_T"] = {
            name: surface_rms(B, source_grid.area_weights).tolist()
            for name, B in source["magnetic_field"].items()
        }
        native["magnetic_trace_change_relative_rms"] = {
            name: (
                surface_rms(B - source["magnetic_field"]["linear"], source_grid.area_weights)
                / surface_rms(source["magnetic_field"]["linear"], source_grid.area_weights)
            ).tolist()
            for name, B in source["magnetic_field"].items()
            if name != "linear"
        }
        max_degree = max(RESOLUTIONS[name][0] for name in args.cases)
        if args.current_field_degrees is not None:
            max_degree = max(max_degree, max(args.current_field_degrees))
        c = np.sqrt(1 - args.ionosphere_radius / radius)
        comparison_grid = boundary_quadrature(
            [-1, -c, 0, c, 1], max(64, max_degree + 1), 4 * (args.magnetic_order + 1)
        )
        report = {
            "completed": False,
            "requested_cases": [name for name, _, _, _ in cases],
            "native": native,
            "assumptions": {
                "background": "fixed centered dipole; linear perturbation, inertia-free ideal gap",
                "normal_boundary": "fixed zero Br for BOTH reference and correction; the correction constraint is a separate model choice, not inferred from native flux",
                "boundary_load": "passive scalar FAC/voltage load; not a transparent vector-wave boundary",
                "reference": "stationary convection-only, no flow advection or corotation dynamics",
                "magnetic_trace": "one-sided Cartesian perturbation extrapolation along logical radial cells; NOT observed face data",
                "load_density": "first snapshot, area mean of FIRST CELL; not face data",
                "sheet": "uniform SigmaP=5 S, SigmaH=3 S, zero wind; both raised 25%",
                "initial_state": "each reduced reference's first equilibrium; not native interior reconstruction",
                "uncovered_voltage": "zero, following Kaiju's potential mapping; no FAC extension",
                "incoming_drive": "phi - inverse(Y_A)*J(B) in the first voltage space; that incoming field is held fixed during state or load refinement",
                "junction": "weak absorbing interface with independent Fourier current sheet and full magnetic energy; NOT the short exterior-connector transmission limit",
                "gap_transit_time": "not established: no gap inertia profile is supplied; rapid transients are numerical experiments, not a validated quasistatic regime",
                "jr": "volume current only; junction_B retains the separate delta current. For polynomial currents jr is an SH reconstruction, not an L2 convergence observable: the grazing limit of the underlying volume current need not be square integrable",
            },
            "cases": {},
            "comparisons": {},
        }
        saved = {
            "theta": comparison_grid.theta,
            "phi": comparison_grid.phi,
            "area_weights": comparison_grid.area_weights,
            "input_time_seconds": source["time_seconds"],
        }
        incoming_reference = None
        for name, settings, load_degree, field_degree in cases:
            print(f"Running {name}: {settings}", flush=True)
            result, histories, times, incoming_reference = run_case(
                native,
                settings,
                comparison_grid,
                source,
                magnetic_order=args.magnetic_order,
                voltage_basis=SHBasis(load_degree, args.voltage_order),
                incoming_reference=incoming_reference,
                current_degree=args.current_degree,
                current_field_degree=field_degree,
                flux_spacing=args.flux_spacing,
                check_ribbons=args.check_ribbons,
                ribbon_order=args.ribbon_order,
                check_weak=args.check_weak,
                weak_test_degree=args.weak_test_degree,
                weak_radial_order=args.weak_radial_order,
                samples_per_interval=args.samples_per_interval,
            )
            report["cases"][name] = result
            saved.update({f"{name}/{key}": value for key, value in histories.items()})
            saved["time_seconds"] = times
            for reconstruction in source["magnetic_field"]:
                if reconstruction == "linear":
                    continue
                report["comparisons"][f"input/{name}/{reconstruction}->linear"] = {
                    quantity: (
                        surface_rms(
                            histories[f"{reconstruction}/correction/{quantity}"]
                            - histories[f"linear/correction/{quantity}"],
                            comparison_grid.area_weights,
                        )[1:]
                        / surface_rms(
                            histories[f"linear/correction/{quantity}"],
                            comparison_grid.area_weights,
                        )[1:]
                    ).tolist()
                    for quantity in ("Br", "K", "jr")
                }
            print(
                f"  completed in {result['elapsed_seconds']:.1f}s, condition={result['equilibrium_condition']:.3g}",
                flush=True,
            )
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for first, second in combinations(cases, 2):
            # Change one declared control at a time, never compare
            # diagonally across a load/reconstruction refinement grid.
            if sum(a != b for a, b in zip(first[1:], second[1:], strict=True)) != 1:
                continue
            left, right = first[0], second[0]
            report["comparisons"][f"resolution/{left}->{right}"] = {
                quantity: (
                    surface_rms(
                        saved[f"{left}/linear/correction/{quantity}"]
                        - saved[f"{right}/linear/correction/{quantity}"],
                        comparison_grid.area_weights,
                    )[1:]
                    / surface_rms(
                        saved[f"{right}/linear/correction/{quantity}"],
                        comparison_grid.area_weights,
                    )[1:]
                ).tolist()
                for quantity in ("Br", "K", "jr")
            }
        np.savez_compressed(args.output.with_suffix(".npz"), **saved)
        report["completed"] = True
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {args.output} and {args.output.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
