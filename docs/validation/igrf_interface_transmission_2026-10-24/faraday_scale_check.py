"""Resolve steady Faraday errors versus physical interface distance.

The state and trial space are fixed. Varying the probe distance is NOT
model refinement. Two fourth-order stencils at each point distinguish
local derivative error from the curl of the represented electric field.
Keep individual source/lifting/free-potential contributions so a failure
of physical cancellation is visible. This diagnostic changes no field.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from experiments.igrf.scalar_sources import lower_scalar_source
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor
from sources import boundary_values, radial_current
from steady_check import (
    INNER,
    OUTER,
    boundary_electric,
    igrf_snapshot,
    read_steady,
    source_profile,
    tube_jacobian,
)


def main():
    """Compare fixed-state scales and isolate logarithmic curvature."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 2.7])
    parser.add_argument(
        "--regions", choices=("closed", "cap"), nargs="+", default=["closed", "cap"]
    )
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument(
        "--distances", type=float, nargs="+", default=[0.06 / 2**k for k in range(9)]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite diagnostic evidence.")
    if any(not 0 < d < np.pi / 4 for d in args.distances):
        parser.error("Use positive chart distances smaller than pi/4.")
    if args.source_order < 2:
        parser.error("Use a source integration order of at least two.")
    started = perf_counter()
    h, geometry, report = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if not trial["lower_interface_logarithmic"]:
        parser.error("This coefficient audit requires the declared logarithmic trial.")
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    current = h["steady"][first : first + h["current_amplitudes"].shape[1], None]
    lower_sources = (
        None
        if str(h.get("lower_source_representation", "")) == "direct-green"
        else {
            kind: lower_scalar_source(h, {}, kind=kind, amplitudes=amplitudes)
            for kind, amplitudes in (
                ("current", current),
                ("lifting", current[: h["coordinates"].shape[1]]),
            )
        }
    )
    harmonic, regional = lower_potential_coefficients(
        trial, trial["projection"], h["steady"][: int(trial["upper_interface_start"]), None]
    )
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    bubbles = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
    # Canonical lower_interface_traces ordering: four bubble blocks,
    # two equatorial traces, four logarithmic blocks, then footprints.
    start = (4 * bubbles + 2) * width - int(
        trial.get("lower_interface_hermite_traces", False)
        and trial["lower_interface_shared_footprints"]
    )
    log_coefficients = np.zeros_like(regional)
    log_coefficients[start : start + 4 * width] = regional[start : start + 4 * width]
    log_fourier = regional[start : start + 4 * width, 0].reshape(4, width)
    field, rows = igrf_snapshot(), []
    stencil = np.vstack((np.zeros(3), [k * a for a in np.eye(3)[:2] for k in (-2, -1, 1, 2)]))
    for longitude in args.longitudes:
        fourier = np.r_[
            1,
            np.array(
                [
                    (np.cos(m * longitude), np.sin(m * longitude))
                    for m in range(1, (width + 1) // 2)
                ]
            ).ravel(),
        ]
        log_amplitudes = log_fourier @ fourier
        for region in args.regions:
            edge_angle = np.pi / 2 if region == "closed" else 0.0
            edge, edge_J = tube_jacobian(geometry[region], np.array([[edge_angle, longitude, 1]]))
            for distance in args.distances:
                angle = np.pi / 2 - distance if region == "closed" else distance
                for step in (min(2e-4, distance / 32), min(1e-4, distance / 64)):
                    labels = np.array([angle, longitude, 1]) + step * stencil
                    x, J = tube_jacobian(geometry[region], labels)
                    for leg in (0, 1):
                        points, jacobian = x[:, leg], J[:, :, leg]
                        table = dict(
                            points=points,
                            labels=labels,
                            region=np.full(len(labels), region == "cap", dtype=int),
                            leg=np.full(len(labels), leg),
                            surface_jacobian=jacobian[:, :2],
                        )
                        load, E, components = boundary_values(
                            h,
                            geometry,
                            field,
                            table,
                            lower=True,
                            source_order=args.source_order,
                            cap_m=report["physical_options"]["cap_longitude_degree"],
                            lower_sources=lower_sources,
                        )
                        normal = points / INNER
                        curl_components = surface_curl_at_probe(points, jacobian, components, step)
                        curl = surface_curl_at_probe(points, jacobian, E, step)
                        _, log_gradient = lower_potential_traces(
                            trial,
                            geometry,
                            table,
                            trial["projection"],
                            coefficients=(np.zeros_like(harmonic), log_coefficients),
                            include_scalar=False,
                        )
                        log_K = np.cross(normal[..., None], log_gradient, axis=1)
                        _, log_E, _ = boundary_electric(field, points, log_K, sheet_current=log_K)
                        log_curl = surface_curl_at_probe(points, jacobian, log_E[..., 0], step)
                        div = surface_curl_at_probe(points, jacobian, np.cross(normal, load), step)
                        jr = radial_current(h, field, table)[0]
                        tangent = edge_J[0, 1, leg] / np.linalg.norm(edge_J[0, 1, leg])
                        conormal = np.cross(tangent, edge[0, leg] / INNER)
                        # atan2 avoids the near-footprint arccos loss.
                        arc = INNER * np.arctan2(
                            np.linalg.norm(np.cross(points[0], edge[0, leg])),
                            points[0] @ edge[0, leg],
                        )
                        rows.append(
                            dict(
                                region=region,
                                leg=leg,
                                longitude=longitude,
                                chart_distance=distance,
                                surface_distance=arc,
                                step=step,
                                electric=E[0].tolist(),
                                electric_norm=float(np.linalg.norm(E[0])),
                                electric_tangent=float(E[0] @ tangent),
                                electric_conormal=float(E[0] @ conormal),
                                curl=float(curl),
                                curl_components=curl_components.tolist(),
                                logarithmic_potential_curl=float(log_curl),
                                regular_free_potential_curl=float(curl_components[-2] - log_curl),
                                radius_normalized_curl=float(
                                    abs(curl) * INNER / np.linalg.norm(E[0])
                                ),
                                local_distance_normalized_curl=float(
                                    abs(curl) * arc / np.linalg.norm(E[0])
                                ),
                                radial_current=float(jr),
                                current_defect=float(div + jr),
                                radius_normalized_current_defect=float(
                                    abs(div + jr) * INNER / np.linalg.norm(load[0])
                                ),
                            )
                        )
                        if region == "closed":
                            # chi=A(v)*mu^2*(1-mu)^2*log(1-mu) gives
                            # curl(R K_chi) ~ 2*A*K_mu.RK_mu*log(1-mu).
                            # No electric differentiation enters this.
                            radius = INNER + (OUTER - INNER) * np.sin(angle) ** 2
                            dmu = INNER * np.sqrt(OUTER) * np.cos(angle) / radius**1.5
                            tangents = jacobian[0, :2]
                            grad_mu = tangents.T @ np.linalg.solve(tangents @ tangents.T, [dmu, 0])
                            K_mu = np.cross(normal[0], grad_mu)[None, :, None]
                            _, E_mu, _ = boundary_electric(
                                field, points[:1], K_mu, sheet_current=K_mu
                            )
                            rows[-1].update(
                                log_amplitude=float(log_amplitudes[leg]),
                                predicted_curl_log_coefficient=float(
                                    2 * log_amplitudes[leg] * (K_mu[0, :, 0] @ E_mu[0, :, 0])
                                ),
                            )
                            if "closed_log_amplitudes" in h:
                                log_start = first + h["current_amplitudes"].shape[1]
                                raw = h["closed_log_amplitudes"] @ h["steady"][log_start:]
                                log_m = int(h["closed_log_longitude_degree"])
                                log_phase = source_profile(
                                    "sheet", np.array([OUTER]), np.array([longitude]), 0, log_m
                                )[0]
                                alpha_log = raw[: len(log_phase)] @ log_phase
                                # -Delta psi=alpha*Br fixes psi_log.
                                # Direct states have no cached scalar
                                # interpolant or singular coefficients.
                                # These local coefficients approach
                                # their interface limits as distance
                                # tends to zero.
                                br = field(points[:1])[0][0] @ normal[0]
                                cf_amplitude = -alpha_log * br / (2 * (grad_mu @ grad_mu))
                                _, E_grad, _ = boundary_electric(
                                    field,
                                    points[:1],
                                    grad_mu[None, :, None],
                                    sheet_current=grad_mu[None, :, None],
                                )
                                current_coefficient = (
                                    2 * cf_amplitude * (K_mu[0, :, 0] @ E_grad[0, :, 0])
                                )
                                lifting_coefficient = 0.0
                                if h.get("closed_log_steady_lifting", False):
                                    # chi=G(kappa*j_r) contributes
                                    # kappa*psi_log curvature. Keep
                                    # this cancelled source term in
                                    # the TOTAL curl diagnostic.
                                    kappa = footprint_transmission_factor(
                                        field, points[:1], jacobian[:1, 1]
                                    )[0]
                                    lifting_coefficient = (
                                        2 * cf_amplitude * kappa * (K_mu[0, :, 0] @ E_mu[0, :, 0])
                                    )
                                rows[-1].update(
                                    closed_fac_log_coefficient=float(alpha_log),
                                    predicted_current_curl_log_coefficient=float(
                                        current_coefficient
                                    ),
                                    predicted_lifting_curl_log_coefficient=float(
                                        lifting_coefficient
                                    ),
                                    predicted_total_curl_log_coefficient=float(
                                        rows[-1]["predicted_curl_log_coefficient"]
                                        + current_coefficient
                                        + lifting_coefficient
                                    ),
                                )
            print("Completed", region, longitude, flush=True)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=report["sha256"],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reproduction_source=Path(__file__).read_text(),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        component_order=[
            "curl_free_current",
            "tied_lifting",
            *(["paired_potential"] if "lower_current_potential_indices" in h else []),
            "free_potential",
            "drive",
        ],
        rows=rows,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
