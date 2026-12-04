"""Convergence of the incorporated axisymmetric junction current.

Compare the original space with one jump of F=r*sin(theta)*b_phi.
The new coordinate follows the same magnetic-work equations, without an
added matching law, damping, or fitted amplitude. This is a convergence
diagnostic of DipoleGap, not a general Simulation validation. With Hall,
inspect finite-area fields and the logarithmic Br footprint. This
does not establish bounded pointwise or non-axisymmetric accuracy.
"""

import argparse
import json

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import pointwise_component_map, set_backend
from scipy.linalg import expm
from scripts.tools.check_dipole_gap import absorbing_twist_decay_rate, boundary_quadrature

from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_boundary_grid,
    dipole_gap_segments,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def sheet_fields(gap, states, grid, etaP, etaH):
    """Evaluate all components, retaining the below-sheet field."""
    a = gap.inner_radius
    theta = np.deg2rad(grid.theta)
    B = gap.field_operators(grid, a)[0](states)
    below = gap.basis.surface_gradient_operator(grid)(
        gap.inner_Br_operator(states) / gap.basis.n[:, None]
    )
    jump = B[1:] - below
    K = np.stack((-jump[1], jump[0])) / MU0
    direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    direction /= np.linalg.norm(direction, axis=0)
    E = np.einsum("cdp,dpt->cpt", perpendicular_resistance_tensor(etaP, etaH, direction)[:, 1:], K)
    return B[0:1], K, E


def check_junction(degree, flux_count, *, etaH, order, output_grid):
    """Evolve both spaces from the same constant alpha."""
    a, R, M, etaP, speed, beta0 = 6.5e6, 13e6, 8e15, 0.1, 8e5, 1e-9
    segments = dipole_gap_segments(
        np.r_[np.linspace(0, 0.5, flux_count + 1), np.linspace(0.5, 1, flux_count + 1)[1:]],
        [0, 360],
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
    )
    grid = dipole_boundary_grid(segments, order, 1)
    args = segments, SHBasis(degree, 0), grid, [a, R]
    options = dict(current_quadrature_order=order, radial_quadrature_order=4)
    gap = DipoleGap(*args, **options, include_junction_current=True)
    original_gap = DipoleGap(*args, **options)
    mu = np.cos(np.deg2rad(grid.theta))
    direction = np.stack((2 * mu, np.sqrt(1 - mu**2), np.zeros_like(mu)))
    direction /= np.linalg.norm(direction, axis=0)
    resistance = pointwise_component_map(
        perpendicular_resistance_tensor(etaP, etaH, direction)[1:, 1:]
    )
    boundary = gap.boundary_operators((M / R**3) ** 2 * (1 + 3 * mu**2) / (MU0 * speed**2))
    A = gap.evolution_operators(resistance, boundary)["state"].to_matrix()
    H = gap.energy_metric.to_matrix()
    original = original_gap.evolution_operators(resistance, boundary)["state"].to_matrix()
    embedding = gap.alpha_operator.to_matrix() * MU0 * M / a**2
    initial = embedding.T @ np.full(embedding.shape[0], beta0)
    old_embedding = original_gap.alpha_operator.to_matrix() * MU0 * M / a**2
    old_initial = old_embedding.T @ np.full(old_embedding.shape[0], beta0)
    times = np.array([5.0, 20.0, 60.0])
    states = np.column_stack([expm(A * t) @ initial for t in times])
    baseline = np.column_stack([expm(original * t) @ old_initial for t in times])
    values = sheet_fields(gap, states, output_grid, etaP, etaH)
    old_values = sheet_fields(original_gap, baseline, output_grid, etaP, etaH)
    weights = output_grid.area_weights
    n = np.asarray(gap.basis.n)
    decay = etaP * (2 * n + 1) / (MU0 * a * (1 - (a / R) ** (2 * n + 1)))
    q, qdot = gap.inner_Br_operator(states), gap.inner_Br_operator(A @ states)
    sheet_beta = gap.junction_amplitude_operator(states)[0]
    source = qdot + decay[:, None] * q
    high = (n > degree / 2) & (n % 2 == 0)
    norms = 4 * np.pi / (2 * n + 1)
    junction = SphericalGrid(theta=[45.0, 135.0], phi=[0.0, 0.0])
    result = {
        "degree": degree,
        "flux_bins_per_region": flux_count,
        "etaH_ohm": etaH,
        "time_s": times.tolist(),
        "sheet_beta_T": sheet_beta.tolist(),
        "Br_at_northern_junction_T": gap.basis.scalar_evaluation_operator(junction)(q)[0].tolist(),
        "predicted_Br_log_N_coefficient_T": (
            etaH * (2 / np.sqrt(5)) * sheet_beta / (2 * np.pi * etaP * np.sqrt(0.5))
        ).tolist(),
        "energy_J": (0.5 * np.einsum("it,ij,jt->t", states, H, states)).tolist(),
        "rms": {
            name: np.sqrt(np.einsum("cpt,p,cpt->t", v, weights, v) / sum(weights)).tolist()
            for name, v in zip(("Br", "K", "E"), values, strict=True)
        },
    }
    if etaH != 0:
        result["high_mode_qdot_over_hall_source"] = np.sqrt(
            np.sum(norms[high, None] * qdot[high] ** 2, axis=0)
            / np.sum(norms[high, None] * source[high] ** 2, axis=0)
        ).tolist()
    else:
        theta = np.deg2rad(output_grid.theta)
        f = np.sin(theta) ** 2
        rate = absorbing_twist_decay_rate(
            f, inner_radius=a, outer_radius=R, etaP=etaP, alfven_speed=speed
        )
        F = a * beta0 * f[:, None] * np.exp(-rate[:, None] * times)
        K_exact = np.stack((-F / (MU0 * a * np.sin(theta)[:, None]), np.zeros_like(F)))
        direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        direction /= np.linalg.norm(direction, axis=0)
        E_exact = np.einsum(
            "cdp,dpt->cpt", perpendicular_resistance_tensor(etaP, 0, direction)[:, 1:], K_exact
        )
        result["exact_relative_error"] = {
            label: {
                name: np.sqrt(
                    np.einsum("cpt,p,cpt->t", v - w, weights, v - w)
                    / np.einsum("cpt,p,cpt->t", w, weights, w)
                ).tolist()
                for name, v, w in zip(("K", "E"), fields[1:], (K_exact, E_exact), strict=True)
            }
            for label, fields in (("original", old_values), ("junction_sheet", values))
        }
    return result, values, old_values


def main():
    """Report field refinement and the Hall singularity diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolution", type=int, nargs=2, action="append", metavar=("DEGREE", "FLUX_COUNT")
    )
    parser.add_argument(
        "--etaH",
        type=float,
        default=0.03,
        help="Hall resistance in ohms; use 0 for the exact benchmark.",
    )
    parser.add_argument(
        "--order", type=int, default=48, help="Per-patch assembly quadrature order."
    )
    parser.add_argument("--output-order", type=int, default=256)
    args = parser.parse_args()
    set_backend("numpy")
    grid = boundary_quadrature(
        np.sort(np.cos(np.deg2rad([0, 42, 45, 48, 90, 132, 135, 138, 180]))), args.output_order, 1
    )
    previous = None
    for degree, flux_count in args.resolution or ((16, 6), (32, 12), (64, 24)):
        result, values, baseline = check_junction(
            degree, flux_count, etaH=args.etaH, order=args.order, output_grid=grid
        )
        if previous is not None:
            result["relative_change_from_previous"] = {
                label: {
                    name: np.sqrt(
                        np.einsum("cpt,p,cpt->t", v - w, grid.area_weights, v - w)
                        / np.einsum("cpt,p,cpt->t", v, grid.area_weights, v)
                    ).tolist()
                    for name, v, w in zip(("Br", "K", "E"), current, old, strict=True)
                    if name != "Br" or args.etaH != 0
                }
                for label, current, old in zip(
                    ("junction_sheet", "original"), (values, baseline), previous, strict=True
                )
            }
        previous = values, baseline
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
