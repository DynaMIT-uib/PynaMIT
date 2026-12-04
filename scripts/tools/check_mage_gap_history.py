"""Audit interface jumps and volume Faraday on a native gap history.

This CPU diagnostic reads the experimental untransformed regional state,
not a production Simulation result. It changes no state, input, boundary
law or fit. Retain all saved times and both held-input rate limits.
Check both totals before their difference: a common error can cancel.
With --startup-integrals, instead check delta B+curl(integral E dt)
on the exact affine replay, retaining its initial zero window.
With --startup-rates, check instantaneous states and rates, including
the initial right limit. Neither mode changes the startup.

Footprint jumps are analytic, with no finite-difference or harmonic-tail
cutoff. Optional volume checks independently differentiate the electric
field reconstructed by ribbon induction and report the inherited seed
Faraday defect separately. Endpoint checks compare that mapping with
the actual conjugate sheet or driven upper load. An independent Newton
normal trace separates a harmonic-cutoff error from a state residual.
--endpoint-normals checks normal Faraday at those same endpoints without
the ribbon integrals; it does not claim to check electric-field mapping.
With seed loops, the same tolerance also enables a Newton vector
potential: its circulation checks sharp magnetic flux without the
normal-field harmonic cutoff. Neither route corrects reconstructed E.
These finite probes do not certify interfaces
throughout the volume or the complete weak magnetoquasistatic problem.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_impedance import (
    _ribbon_field_values,
    boundary_faraday_fluxes,
    dipole_faraday_residuals,
    dipole_mapped_electric_field,
    surface_electric_curl,
)
from scripts.tools.check_gap_reconstruction import (
    continuous_poloidal_coefficients,
    dipole_current_log_coefficients,
    poloidal_field_interpolator,
    potential_trace_operators,
    prepare_current_layer_field,
    spherical_vector_derivatives,
)
from scripts.tools.check_grazing_current import (
    grazing_current_field_operator,
    grazing_volume_current_operator,
)
from scripts.tools.check_mage_footprints import history_samples, startup_samples
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    prepare_regional_potential_field,
    regional_newton_trace,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)


def footprint_electric_jumps(
    gradient_jump,
    paired_current,
    grazing_current,
    *,
    phases,
    grazing_orders,
    radius_ratio,
    dipole_moment,
    conductances,
    contrast,
    phi,
):
    """Return the increasing-theta E_phi jump in V/m on both footprints.

    gradient_jump is [grad_Omega(u)_theta], shaped (hemisphere,phase,
    sample,load). Paired/grazing current coordinates have (phase,sample,
    load), in tesla; loads are reference and response. Volume currents
    and boundary singular-potential gradients have no finite B_phi
    jump. The explicit sheets give [B_phi]=(s*paired-grazing)/sqrt(a/R),
    with s=+1 north, -1 south. Hence the sheet law gives

        [E_phi] = (etaH*h_r*[B_phi] - etaP*[grad_Omega(u)_theta])/mu0.

    Apply the actual continuous conductance profile after Fourier
    synthesis, so longitude-dependent loads are not aliased back into
    the current band. Output is (hemisphere,longitude,sample,load).
    A nonzero jump is a line source in lower-surface curl(E); it must
    not be erased or interpreted as a finite sheet thickness.
    """
    phases, grazing_orders = np.asarray(phases), np.asarray(grazing_orders)
    # Each grazing phase belongs to the declared current Fourier space.
    indices = [list(phases).index(m) for m in grazing_orders]
    half = np.zeros_like(paired_current)
    half[indices] = grazing_current
    magnetic_jump = (np.array([1, -1])[:, None, None, None] * paired_current - half) / np.sqrt(
        radius_ratio
    )
    mu = np.sqrt(1 - radius_ratio) * np.array([1, -1])
    hr = np.sign(dipole_moment) * 2 * mu / np.sqrt(1 + 3 * mu**2)
    etaP, etaH = conductance_to_resistance(*np.asarray(conductances).T)
    electric = (etaH * hr[:, None, None, None] * magnetic_jump - etaP * gradient_jump) / MU0
    angle = np.deg2rad(phi)
    phase = abs(phases[:, None]) * angle
    factors = np.where(phases[:, None] < 0, np.sin(phase), np.cos(phase))
    values = np.einsum("hmsl,mp->hpsl", electric, factors)
    profile = 1 + contrast[0] * mu[:, None] + contrast[1] * np.sqrt(radius_ratio) * np.cos(angle)
    values[..., 1] /= profile[..., None]
    return values


def regular_current_curl_spectrum(
    currents, coefficients, grid, radii, degrees, *, source_order, derivative_step
):
    """Predict angular curl error without radial Green integration.

    For B=T+P_L, the radial Green equation gives
    curl(P_L)=mu0*sum(j_df,lm*rhat cross grad_Omega(Y_lm)). Thus
    curl(T)+mu0*projection_L(j_df)-mu0*j isolates angular truncation.
    Differentiate only the analytic toroidal field T here. The complete
    field must STILL be differentiated independently: agreement with
    this prediction identifies a source of error, not a passing Ampere
    check. In particular it must not replace a failed measured curl.

    Coefficients have (Ncurrent,Nfields), radii are metres, and outputs
    retain (component,point,field). This is a CPU validation boundary.
    No magnetic state, field, source or projection is corrected.
    """
    toroidal_curl, _ = spherical_vector_derivatives(
        lambda p, r: currents.toroidal_field_operator(p, r, quadrature_order=source_order)(
            coefficients
        ),
        grid,
        radii,
        derivative_step=derivative_step,
    )
    source = MU0 * np.asarray(currents.current_operator(grid, radii)(coefficients))
    residuals = []
    for degree in degrees:
        basis = SHBasis(degree, currents.max_order)
        gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))
        rotated = np.stack((-gradient[1], gradient[0]))
        projected = np.asarray(
            currents.projection_operator(
                basis, radii, component="divergence_free", quadrature_order=source_order
            )(coefficients)
        )
        residual = toroidal_curl - source
        residual[1:] += MU0 * np.einsum("cpn,pnf->cpf", rotated, projected)
        residuals.append(residual)
    return np.stack(residuals)


def main():
    """Check a saved history without changing its physical inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-indices", type=int, nargs="+")
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--startup-integrals", type=Path, help="Exact affine startup replay NPZ.")
    startup.add_argument(
        "--startup-rates", type=Path, help="Instantaneous values from that replay."
    )
    parser.add_argument("--volume", action="store_true", help="Also run the slower volume audit.")
    parser.add_argument(
        "--magnetic-only",
        action="store_true",
        help="Check curl(Bdot)=mu0*jdot and div(Bdot) without reconstructing E; not a Faraday check.",
    )
    parser.add_argument(
        "--direct-current-order",
        type=int,
        help="Evaluation-only radial Green quadrature, bypassing the saved radial interpolant. State and input stay fixed.",
    )
    parser.add_argument(
        "--current-field-degree",
        type=int,
        help="Evaluation-only current-field SH degree; requires --direct-current-order.",
    )
    parser.add_argument(
        "--current-field",
        choices=("harmonic", "layers"),
        default=None,
        help="Volume reconstruction: harmonic field or direct flux layers. Boundary evaluation is independent; neither override changes the saved solve or its energy metric.",
    )
    parser.add_argument("--current-boundary", choices=("harmonic", "layers"))
    parser.add_argument("--flux-order", type=int)
    parser.add_argument("--sheet-order", type=int)
    images = parser.add_mutually_exclusive_group()
    images.add_argument("--image-degree", type=int)
    images.add_argument(
        "--kelvin-images",
        action="store_true",
        help="With direct layers, integrate the spherical images without a harmonic cutoff.",
    )
    parser.add_argument("--image-order", type=int)
    parser.add_argument(
        "--current-curl-degrees",
        type=int,
        nargs="+",
        help="With --magnetic-only, predict regular-current angular curl defects at these cutoffs without changing the field. Default: the evaluated field's degree.",
    )
    parser.add_argument(
        "--loop-orders",
        type=int,
        nargs="+",
        help="Also compare gap magnetic flux and E circulation on fixed off-interface patches.",
    )
    parser.add_argument(
        "--seed-loop-orders",
        type=int,
        nargs="+",
        help="Check the same loops' mapped lower footprints, without gap reconstruction.",
    )
    parser.add_argument(
        "--loop-longitude-order",
        type=int,
        help="Independent longitude quadrature; default matches each loop latitude order.",
    )
    parser.add_argument(
        "--endpoints", action="store_true", help="Check both laws on nine ribbons."
    )
    parser.add_argument(
        "--endpoint-normals",
        action="store_true",
        help="Check normal Faraday at the same endpoints without the ribbon integrals.",
    )
    parser.add_argument(
        "--endpoint-indices",
        type=int,
        nargs="+",
        help="Select zero-based members of the nine fixed endpoint ribbons for a focused refinement.",
    )
    parser.add_argument(
        "--endpoint-loop-orders",
        type=int,
        nargs="+",
        help="Independent flux/circulation quadratures on patches centred at the selected endpoints. Both boundary laws, no mapped E or field differentiation.",
    )
    parser.add_argument(
        "--endpoint-half-width", type=float, default=0.5, help="Patch half-width in degrees."
    )
    parser.add_argument(
        "--boundary-traces",
        action="store_true",
        help="Compare volume magnetic traces with the fields used by both boundary laws.",
    )
    parser.add_argument(
        "--boundary-probe",
        type=float,
        nargs=2,
        action="append",
        metavar=("THETA_DEG", "PHI_DEG"),
        help="With --boundary-traces, append fixed probes to the four original points on both spheres.",
    )
    parser.add_argument("--derivative-step", type=float, default=1e-4)
    parser.add_argument("--theta-intervals", type=int, default=192)
    parser.add_argument("--ribbon-order", type=int, default=6)
    parser.add_argument(
        "--source-order",
        type=int,
        help="Current Green quadrature; default: the saved assembly's order.",
    )
    parser.add_argument("--normal-degree", type=int, help="Refine the saved normal continuation.")
    parser.add_argument(
        "--inner-table",
        type=Path,
        help="Evaluate the unchanged history with a different lower boundary-field cutoff; geometry, currents and source quadratures must match the saved table. Not a re-solve.",
    )
    parser.add_argument(
        "--inner-field-degree",
        type=int,
        help="Truncate the same lower current-field table for an evaluation-only cutoff check; no state or source-quadrature change.",
    )
    parser.add_argument(
        "--direct-potential-tolerance",
        type=float,
        help="Evaluate the lower potential by its Newton layer, retaining SH only for the smooth image and upper potential.",
    )
    parser.add_argument(
        "--potential-heights",
        type=float,
        nargs="+",
        help="Compare direct and SH potential fields at these heights in metres above the sheet; requires --direct-potential-tolerance.",
    )
    parser.add_argument(
        "--seed-normal-tolerance",
        type=float,
        help="Newton tolerance for the four seed normal traces and, with seed loops, cutoff-free magnetic flux.",
    )
    parser.add_argument(
        "--seed-offsets",
        type=float,
        nargs="+",
        default=[0.0],
        help="Colatitude offsets in degrees around each normal-trace seed; does not move the fixed flux patches.",
    )
    parser.add_argument(
        "--normal-order", type=int, default=8192, help="Regional projection order."
    )
    args = parser.parse_args()
    if args.boundary_probe is not None and not args.boundary_traces:
        parser.error("Additional boundary probes require --boundary-traces.")
    if args.current_curl_degrees is not None and (
        not args.magnetic_only or min(args.current_curl_degrees) < 1
    ):
        parser.error("Current curl spectra require --magnetic-only and positive degrees.")
    if args.current_field_degree is not None and args.direct_current_order is None:
        parser.error("Changing the volume field degree requires direct Green integration.")
    endpoint_checks = (
        args.endpoints or args.endpoint_normals or args.endpoint_loop_orders is not None
    )
    if args.endpoint_loop_orders is not None and (
        min(args.endpoint_loop_orders) < 1
        or not np.isfinite(args.endpoint_half_width)
        or args.endpoint_half_width <= 0
    ):
        parser.error("Use positive endpoint patch widths and quadrature orders.")
    if args.endpoint_indices is not None and (
        not endpoint_checks or min(args.endpoint_indices) < 0 or max(args.endpoint_indices) >= 9
    ):
        parser.error("Endpoint indices require an endpoint check and values from 0 through 8.")
    if args.potential_heights is not None and (
        args.direct_potential_tolerance is None
        or not np.isfinite(args.potential_heights).all()
        or min(args.potential_heights) < 0
    ):
        parser.error(
            "Potential-height checks need the direct evaluator and nonnegative finite heights."
        )
    if (
        not np.isfinite(args.derivative_step)
        or args.derivative_step <= 0
        or min(args.theta_intervals, args.ribbon_order, args.normal_order) < 1
        or (args.source_order is not None and args.source_order < 1)
        or (args.direct_current_order is not None and args.direct_current_order < 1)
        or (args.loop_orders is not None and min(args.loop_orders) < 1)
        or (args.seed_loop_orders is not None and min(args.seed_loop_orders) < 1)
        or (args.loop_longitude_order is not None and args.loop_longitude_order < 1)
    ):
        parser.error("Use a finite positive derivative step and positive quadrature orders.")
    started = perf_counter()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        reconstruction = meta.get("current_reconstruction", {"method": "harmonic"})
        if reconstruction["method"] not in ("harmonic", "layers"):
            raise ValueError("Unknown saved current reconstruction.")
        if args.current_field is None:
            args.current_field = reconstruction["method"]
        if args.current_boundary is None:
            args.current_boundary = meta.get("current_boundary_field", reconstruction["method"])
        if args.current_boundary not in ("harmonic", "layers"):
            raise ValueError("Unknown saved current boundary field.")
        for name, key, default in (
            ("flux_order", "flux_order", 32),
            ("sheet_order", "surface_order", 192),
            ("image_order", "image_order", 64),
            ("image_degree", "image_degree", 192),
        ):
            if getattr(args, name) is None:
                setattr(args, name, reconstruction.get(key, default))
        if min(args.flux_order, args.sheet_order, args.image_order, args.image_degree) < 1:
            parser.error("Layer quadrature controls must be positive.")
        if args.current_field == "layers" and any(
            value is not None
            for value in (
                args.direct_current_order,
                args.current_field_degree,
                args.current_curl_degrees,
            )
        ):
            parser.error("Direct current layers cannot use harmonic current controls.")
        if args.kelvin_images and "layers" not in (args.current_field, args.current_boundary):
            parser.error("Kelvin images require the direct-layer current field.")
        image_degree = None if args.kelvin_images else args.image_degree
        settings, native = meta["settings"], meta["native"]
        source_order_origin = "checkpoint" if args.source_order is None else "explicit override"
        boundary_source_order = (
            meta.get("boundary_source_order", meta["current_source_order"])
            if args.source_order is None
            else args.source_order
        )
        if args.source_order is None:
            args.source_order = meta["current_source_order"]
        if settings["trace_space"] != "regional" or any(
            name in saved for name in ("state_embedding", "current_embedding", "inner_log/P")
        ):
            raise NotImplementedError("Use the untransformed regional checkpoint ordering.")
        if meta["model_assumptions"]["neutral_wind"] != "Zero in the reference and response":
            raise NotImplementedError("This audit implements the saved zero-wind sheet law.")
        key = str(settings["inner_degree"]) + "/"
        replay_path = args.startup_integrals or args.startup_rates
        if replay_path is None:
            samples, electric_coordinates, magnetic_coordinates = history_samples(
                saved, key, args.time_indices
            )
        else:
            if args.time_indices is not None:
                parser.error("Startup samples use their own offsets; omit --time-indices.")
            with np.load(replay_path) as replay:
                samples, electric_coordinates, magnetic_coordinates = startup_samples(
                    saved, key, replay, integrated=args.startup_integrals is not None
                )
        Pu, Pv = saved[key + "Pu"], saved[key + "Pv"]
        closed_embedding = saved["closed_embedding"] if "closed_embedding" in saved else None
        if args.boundary_traces:
            # The zero-normal current field is orthogonal to every
            # potential field. Compare the potential block separately:
            # its physical metric includes tails absent from a finite
            # SH continuation. Do not clip a negative quadrature defect.
            potential = magnetic_coordinates.reshape(magnetic_coordinates.shape[0], -1).copy()
            potential[Pu.shape[1] : -Pv.shape[1]] = 0
            potential_metric = np.sum(potential * (saved[key + "H"] @ potential), axis=0)
        if endpoint_checks:
            reference = dict(
                basis=SHBasis(meta["input_degree"], meta["input_order"]),
                voltage=saved["input/voltage_coefficients"],
                magnetic={"linear": saved["input/tangential_magnetic_coefficients/linear"]},
            )
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    if args.potential_heights is not None and a + max(args.potential_heights) > R:
        parser.error("Potential probes must remain inside the gap.")
    m = meta["longitude_order"]
    nu, nv = Pu.shape[1], Pv.shape[1]
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    k, nj = currents.coefficient_count, len(currents.orders)
    g = settings["grazing_order"]
    grazing_orders = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    if electric_coordinates.shape[0] != nu + k + nj + grazing_orders.size + nv:
        raise ValueError("The saved state does not match its declared regional/current spaces.")
    current, current_rate = electric_coordinates[nu:-nv], magnetic_coordinates[nu:-nv]
    # Only actual gradients and analytic jumps are needed here. This
    # small auxiliary SH projection does not define either quantity.
    _, gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(max(1, m), m),
        settings["inner_degree"],
        cap_degree=settings["cap_degree"],
        cap_coordinates=settings.get("cap_coordinates", "integrated"),
        closed_coordinates=settings.get("closed_coordinates", "integrated"),
        inner_radius=a,
        outer_radius=R,
        energy_degree=max(1, m),
        quadrature_order=8,
        closed_embedding=closed_embedding,
    )
    conductances = [meta["sheet_conductance_S"][name] for name in ("reference", "response")]
    contrast = settings["conductance_contrast"]
    # A fixed longitude grid for the pointwise jump, not quadrature of
    # an arbitrary load. Retain every value and do not claim a supremum.
    phi = np.arange(0.0, 360.0, 2.0)
    jump = footprint_electric_jumps(
        np.einsum("hpn,nsl->hpsl", jumps, electric_coordinates[:nu]),
        current[k : k + nj],
        current[k + nj :],
        phases=currents.orders,
        grazing_orders=grazing_orders,
        radius_ratio=a / R,
        dipole_moment=M,
        conductances=conductances,
        contrast=contrast,
        phi=phi,
    )
    jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
    report = dict(
        completed=False,
        requested_checks=[
            name
            for name, requested in (
                ("footprint", True),
                ("seed_normal", args.seed_normal_tolerance is not None),
                ("boundary_traces", args.boundary_traces),
                ("potential_probes", args.potential_heights is not None),
                ("endpoints", args.endpoints),
                ("endpoint_normals", args.endpoint_normals and not args.endpoints),
                ("seed_loops", args.seed_loop_orders is not None),
                ("gap_loops", args.loop_orders is not None),
                ("endpoint_loops", args.endpoint_loop_orders is not None),
                ("volume", args.volume),
                ("magnetic_only", args.magnetic_only),
            )
            if requested
        ],
        checkpoint=str(args.checkpoint.resolve()),
        startup_replay=str(replay_path.resolve()) if replay_path is not None else None,
        source_metadata=meta,
        balance="instantaneous" if args.startup_integrals is None else "time-integrated",
        samples=samples,
        states=["reference", "response", "correction"],
        footprint=dict(
            orientation="increasing theta: value on larger-theta side minus smaller-theta side",
            axes=["hemisphere", "longitude", "sample", "state"],
            hemispheres=["north", "south"],
            phi_deg=phi.tolist(),
            E_phi_jump_V_m=jump.tolist(),
            rms_over_longitude_V_m=np.sqrt(np.mean(jump**2, axis=1)).tolist(),
            max_abs_over_longitude_V_m=abs(jump).max(axis=1).tolist(),
        ),
    )
    if args.startup_integrals is not None:
        footprint = report["footprint"]
        for key in ("E_phi_jump_V_m", "rms_over_longitude_V_m", "max_abs_over_longitude_V_m"):
            footprint[key.replace("_V_m", "_V_s_m")] = footprint.pop(key)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Analytic footprint jumps saved", perf_counter() - started, flush=True)
    if not (
        args.volume
        or args.magnetic_only
        or endpoint_checks
        or args.boundary_traces
        or args.seed_normal_tolerance is not None
        or args.loop_orders is not None
        or args.seed_loop_orders is not None
        or args.potential_heights is not None
    ):
        report["completed"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return

    # Contract the magnetic reconstruction once for the entire history.
    # The saved continuation and table remain explicit approximations;
    # no boundary-only singular tail is extended into the volume.
    batch = electric_coordinates.shape[1:]
    electric_coordinates = electric_coordinates.reshape(electric_coordinates.shape[0], -1)
    magnetic_coordinates = magnetic_coordinates.reshape(magnetic_coordinates.shape[0], -1)
    current, current_rate = (
        current.reshape(current.shape[0], -1),
        current_rate.reshape(current_rate.shape[0], -1),
    )
    normal_degree = settings["continuation"] if args.normal_degree is None else args.normal_degree
    if normal_degree < settings["continuation"]:
        parser.error("Normal refinement must retain the saved continuation degree.")
    basis = SHBasis(normal_degree, m)
    if normal_degree != settings["continuation"]:
        Pu, _, _, _, _ = regional_potential_traces(
            basis,
            settings["inner_degree"],
            cap_degree=settings["cap_degree"],
            cap_coordinates=settings.get("cap_coordinates", "integrated"),
            closed_coordinates=settings.get("closed_coordinates", "integrated"),
            inner_radius=a,
            outer_radius=R,
            energy_degree=normal_degree,
            quadrature_order=args.normal_order,
            closed_embedding=closed_embedding,
        )
        if settings["outer_trace_space"] != "equatorial":
            raise NotImplementedError(
                "Normal refinement here requires the equatorial outer trace."
            )
        Pv, _, _ = equatorial_potential_traces(
            basis, settings["outer_degree"], outer_radius=R, energy_degree=normal_degree
        )
    solid = SolidHarmonicOperators(basis)
    normal, energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    potential_coordinates = np.stack(
        (Pu @ magnetic_coordinates[:nu], Pv @ magnetic_coordinates[-nv:])
    )
    normal_rate = normal(potential_coordinates)
    if args.direct_potential_tolerance is not None:
        free_potential = prepare_regional_potential_field(
            magnetic_coordinates[:nu],
            settings["inner_degree"],
            m,
            inner_radius=a,
            outer_radius=R,
            cap_degree=settings["cap_degree"],
            cap_coordinates=settings.get("cap_coordinates", "integrated"),
            closed_coordinates=settings.get("closed_coordinates", "integrated"),
            closed_embedding=closed_embedding,
            relative_tolerance=args.direct_potential_tolerance,
        )
        n = np.asarray(basis.n)
        # V_image = -R*w_n*(r/R)^n*Y_n. This regular field adds
        # no lower jump. It completes the same finite-gap solution,
        # without subtracting two copies of a truncated free field.
        image_field = (n / (2 * n + 1) * (a / R) ** (n + 2))[:, None] * potential_coordinates[
            0
        ] - potential_coordinates[1]
    if args.boundary_traces:
        retained = np.sum(potential_coordinates * energy(potential_coordinates), axis=(0, 1))
        report["potential_energy_reconstruction"] = dict(
            meaning="Squared magnetic norm of the same potential rate/change, including the lower field; no claim about the current-field energy tail.",
            units="J/s^2" if args.startup_integrals is None else "J",
            axes=["sample", "total_state"],
            physical_metric=potential_metric.reshape(batch).tolist(),
            volume_continuation=retained.reshape(batch).tolist(),
            difference=(potential_metric - retained).reshape(batch).tolist(),
        )
    if args.seed_normal_tolerance is not None:
        n = np.asarray(basis.n)
        # Evaluate the smooth finite-gap terms directly, without
        # subtracting two large copies of the free normal trace.
        image = (n**2 / (2 * n + 1) * (a / R) ** (2 * n + 1))[:, None] * potential_coordinates[0]
        image -= (n * (a / R) ** (n - 1))[:, None] * potential_coordinates[1]
    del potential_coordinates
    del Pu, Pv
    # Direct layers have no tabulated radial cells. Their smooth
    # ribbons need only the independently controlled angular rule.
    fb, radial_breaks = None, None
    if args.current_field == "harmonic":
        fb = SHBasis(
            meta["current_field_degree"]
            if args.current_field_degree is None
            else args.current_field_degree,
            m,
        )
        with np.load(meta["table"]) as table:
            radii = table["radii"]
            radial_breaks = radii[1:-1]
            if args.direct_current_order is None:
                poloidal = poloidal_field_interpolator(
                    fb,
                    radii,
                    table["radial"] @ current_rate[:k],
                    table["tangential"] @ current_rate[:k],
                )
    if args.direct_current_order is not None:

        def poloidal(r):
            # Contract the unchanged current coordinates BEFORE Green
            # integration: no new state, table or radial interpolation.
            return continuous_poloidal_coefficients(
                fb,
                lambda s: currents.projection_operator(
                    fb, s, component="divergence_free", quadrature_order=args.source_order
                )(current_rate[:k]),
                r,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=args.direct_current_order,
                logarithmic_coefficients=lambda s: dipole_current_log_coefficients(
                    currents, fb, s, coefficients=current_rate[:k]
                ),
            )

    # A separate lower refinement overrides the common boundary table
    # only when it was explicitly part of the saved assembly.
    saved_table_path = (
        meta["inner_boundary_refinement"]["table"]
        if "inner_boundary_refinement" in meta
        else settings["boundary_table"]
    )
    table_path, table_basis, inner_degree = None, None, None
    if args.current_boundary == "harmonic":
        table_path = saved_table_path
        if table_path is None:
            raise ValueError("The harmonic comparison requires an explicit boundary Green table.")
        if args.inner_table is not None:
            # Only the field cutoff changes in this frozen-state check.
            # A new source quadrature or current convention defines a
            # different experiment; do not silently mix them here.
            with np.load(table_path) as original, np.load(args.inner_table) as replacement:
                for name in (
                    "inner_radius",
                    "outer_radius",
                    "dipole_moment",
                    "max_order",
                    "current_degree",
                    "current_coordinates",
                    "green_quadrature",
                    "green_order",
                    "source_order",
                ):
                    if not np.array_equal(original[name], replacement[name]):
                        raise ValueError(f"Boundary-field refinement must preserve {name}.")
            table_path = str(args.inner_table)
        with np.load(table_path) as table:
            table_basis = SHBasis(int(table["degree"]), m)
            inner_degree = (
                table_basis.max_degree
                if args.inner_field_degree is None
                else args.inner_field_degree
            )
            if not max(1, m) <= inner_degree <= table_basis.max_degree:
                parser.error(
                    "Lower field degree must resolve all phases and not exceed the table."
                )
            tangential = table["tangential"]
            if inner_degree != table_basis.max_degree:
                tangential = tangential[:, table_basis.n <= inner_degree]
            inner_current = prepare_current_boundary_field(
                currents,
                SHBasis(inner_degree, m),
                tangential,
                quadrature_order=boundary_source_order,
                grazing_orders=grazing_orders,
                singularities=True,
            )
    elif args.inner_table is not None or args.inner_field_degree is not None:
        parser.error("Harmonic boundary overrides require --current-boundary harmonic.")
    report["field_evaluation"] = dict(
        axes=["component", "point", "sample", "total_state"],
        units="T/s" if args.startup_integrals is None else "T",
        states=["reference", "response"],
        normal_degree=basis.max_degree,
        normal_projection_order=args.normal_order
        if normal_degree != settings["continuation"]
        else settings["trace_quadrature"],
        current_field_degree=None if fb is None else fb.max_degree,
        current_field=args.current_field,
        current_boundary=args.current_boundary,
        direct_current_order=args.direct_current_order,
        current_radial_evaluation="direct Green integral"
        if args.direct_current_order is not None
        else "saved cubic Hermite flux table",
        source_order=args.source_order,
        boundary_source_order=boundary_source_order,
        source_order_origin=source_order_origin,
        theta_intervals=args.theta_intervals,
        ribbon_order_per_interval=args.ribbon_order,
        derivative_step=args.derivative_step,
        surface_derivative_order=8,
        volume_derivative_order=4,
        inner_boundary_table=table_path,
        saved_inner_boundary_table=saved_table_path,
        inner_field_degree=inner_degree,
        inner_table_degree=None if table_basis is None else table_basis.max_degree,
        inner_field_cutoff_meaning=(
            "No harmonic boundary field is used."
            if table_path is None
            else "Harmonic evaluation with saved geometry, currents and analytic singular tails. Its use in the electric law is specified by current_boundary; volume/boundary agreement remains an independent check."
        ),
        direct_potential_tolerance=args.direct_potential_tolerance,
        meaning=(
            "Direct lower Newton layer plus regular SH image/upper potential; current evaluation is specified separately."
            if args.direct_potential_tolerance is not None
            else "Explicit SH normal continuation; no claim of unmeasured tail convergence."
        ),
    )
    if "layers" in (args.current_field, args.current_boundary):
        if args.current_field == "layers":
            report["field_evaluation"]["current_radial_evaluation"] = "direct flux-sheet integral"
        report["field_evaluation"]["current_layers"] = dict(
            flux_order=args.flux_order,
            surface_order=args.sheet_order,
            image_degree=image_degree,
            image_order=args.image_order,
            image_reflections=12,
            meaning="Direct current field, used where current_field or current_boundary specifies layers. Nearest images use Kelvin quadrature; remote images use SH or the full reflection series. Axisymmetric fields are exact. Evaluation only: the saved energy and evolution are unchanged.",
        )
        layer_field = prepare_current_layer_field(
            currents,
            grazing_orders=grazing_orders,
            flux_order=args.flux_order,
            surface_order=args.sheet_order,
            image_degree=image_degree,
            image_order=args.image_order,
            reflections=12,
        )
    lower_current_field = layer_field if args.current_boundary == "layers" else inner_current
    etaP, etaH = conductance_to_resistance(*np.asarray(conductances).T)
    if args.direct_potential_tolerance is not None:
        report["field_evaluation"]["direct_quadrature"] = dict(
            calls=0,
            max_estimated_error=np.zeros(batch).tolist(),
            meaning="Maximum over evaluation points of summed regional adaptive error estimates; not a bound on state error.",
        )

    def sheet(points):
        b = lower_current_field(points, a)(current)
        jump = b[1:] - gradient(points) @ electric_coordinates[:nu]
        K = np.stack((-jump[1], jump[0])).reshape((2, points.size) + batch) / MU0
        t, p = np.deg2rad(points.theta), np.deg2rad(points.phi)
        direction = np.sign(M) * np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
        direction /= np.linalg.norm(direction, axis=0)
        tensor = perpendicular_resistance_tensor(etaP, etaH, direction[..., None])
        E = np.einsum("cdpl,dpsl->cpsl", tensor[:, 1:], K)
        E[..., 1] /= (1 + contrast[0] * np.cos(t) + contrast[1] * np.sin(t) * np.cos(p))[
            None, :, None
        ]
        return E

    def potential_field(points, radius):
        """Evaluate the same potential state, exposing truncation."""
        if args.direct_potential_tolerance is None:
            return gap_boundary_field_operator(
                solid, points, radius, inner_radius=a, outer_radius=R
            )(normal_rate)
        value, errors = free_potential(points, radius)
        diagnostics = report["field_evaluation"]["direct_quadrature"]
        diagnostics["calls"] += 1
        diagnostics["max_estimated_error"] = np.maximum(
            diagnostics["max_estimated_error"], errors.sum(axis=1).max(axis=0).reshape(batch)
        ).tolist()
        radial = (np.asarray(radius)[..., None] / R) ** (n - 1)
        G = basis.surface_gradient_array(points, persist=False)
        Y = basis.scalar_evaluation_array(points, persist=False)
        value[0] += np.einsum("pn,pn,nb->pb", Y * n, radial, image_field)
        value[1:] += np.einsum("cpn,pn,nb->cpb", G, radial, image_field)
        return value

    def magnetic_rate(points, radius, *, components=False):
        radius = np.broadcast_to(radius, (points.size,))
        values = []
        for first in range(0, points.size, 24):
            part = slice(first, first + 24)
            grid = SphericalGrid(theta=points.theta[part], phi=points.phi[part])
            r = radius[part]
            potential = potential_field(grid, r)
            if args.current_field == "layers":
                field = layer_field(grid, r)
                if components:
                    maps = np.split(np.asarray(field.to_array()), [k, k + nj], axis=-1)
                    rates = np.split(current_rate, [k, k + nj])
                    values.append(
                        np.stack(
                            (potential, *(B @ x for B, x in zip(maps, rates, strict=True))), axis=2
                        )
                    )
                else:
                    values.append(potential + field(current_rate))
                continue
            value = np.zeros_like(potential)
            br, bt = poloidal(r)
            value[0] += np.einsum(
                "pn,pnb->pb", fb.scalar_evaluation_array(grid, persist=False), br
            )
            value[1:] += np.einsum(
                "cpn,pnb->cpb", fb.surface_gradient_array(grid, persist=False), bt
            )
            value += currents.toroidal_field_operator(grid, r, quadrature_order=args.source_order)(
                current_rate[:k]
            )
            paired = junction_current_field_operator(
                fb,
                currents.orders,
                grid,
                r,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=args.source_order,
            )(current_rate[k : k + nj])
            grazing = grazing_current_field_operator(
                fb,
                grazing_orders,
                grid,
                r,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=args.source_order,
            )(current_rate[k + nj :])
            values.append(
                np.stack((potential, value, paired, grazing), axis=2)
                if components
                else potential + value + paired + grazing
            )
        return np.concatenate(values, axis=1).reshape(
            (3, points.size) + ((4,) if components else ()) + batch
        )

    if args.magnetic_only:
        probes = SphericalGrid(theta=[25, 75, 100, 155], phi=[17, 73, 153, 291])
        probe_radii = np.array([7.2e6, 7.8e6, 8.6e6, 7.6e6])
        B = magnetic_rate(probes, probe_radii, components=True)
        curl, divergence = spherical_vector_derivatives(
            lambda p, r: magnetic_rate(p, r, components=True),
            probes,
            probe_radii,
            derivative_step=args.derivative_step,
        )
        source = np.zeros_like(curl)
        source[:, :, 1] = MU0 * currents.current_operator(probes, probe_radii)(
            current_rate[:k]
        ).reshape((3, probes.size) + batch)
        source[:, :, 3] = MU0 * grazing_volume_current_operator(
            grazing_orders, probes, probe_radii, inner_radius=a, outer_radius=R
        )(current_rate[k + nj :]).reshape((3, probes.size) + batch)
        unit = "T_per_s" if args.startup_integrals is None else "T"
        report["magnetic_only"] = dict(
            meaning="Off-interface Ampere/divergence on unchanged state, split by magnetic reconstruction; no Faraday or boundary-law validation.",
            axes=["component", "point", "field_part", "sample", "total_state"],
            field_parts=["potential", "regular_current", "paired_sheet", "grazing_sheet"],
            theta_deg=probes.theta.tolist(),
            phi_deg=probes.phi.tolist(),
            radius_m=probe_radii.tolist(),
            **{
                f"field_{unit}": B.tolist(),
                f"curl_{unit}_m": curl.tolist(),
                f"divergence_{unit}_m": divergence.tolist(),
                f"source_{unit}_m": source.tolist(),
                f"residual_{unit}_m": (curl - source).tolist(),
            },
        )
        if args.current_field == "harmonic":
            degrees = args.current_curl_degrees or [fb.max_degree]
            predicted = regular_current_curl_spectrum(
                currents,
                current_rate[:k],
                probes,
                probe_radii,
                degrees,
                source_order=args.source_order,
                derivative_step=args.derivative_step,
            ).reshape((len(degrees), 3, probes.size) + batch)
            report["magnetic_only"]["regular_current_curl_spectrum"] = dict(
                meaning="Predicted angular truncation only, not a replacement for the measured field curl above or a corrected physical field. Compare the matching degree with the regular_current residual.",
                axes=["degree", "component", "point", "sample", "total_state"],
                degrees=degrees,
                **{f"predicted_residual_{unit}_m": predicted.tolist()},
            )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("Magnetic-only audit saved", perf_counter() - started, flush=True)

    if args.potential_heights is not None:
        points = SphericalGrid(theta=[23, 61, 119, 157], phi=[17, 73, 153, 291])
        checks = []
        report["potential_probes"] = dict(
            meaning="Same saved potential state: direct lower layer versus truncated SH continuation. Neither is a re-solve or a Faraday residual.",
            theta_deg=points.theta.tolist(),
            phi_deg=points.phi.tolist(),
            axes=["component", "point", "sample", "total_state"],
            units=report["field_evaluation"]["units"],
            checks=checks,
        )
        for height in args.potential_heights:
            radius = np.full(points.size, a + height)
            direct = potential_field(points, radius)
            harmonic = gap_boundary_field_operator(
                solid, points, radius, inner_radius=a, outer_radius=R
            )(normal_rate)
            checks.append(
                dict(
                    height_m=height,
                    direct=direct.reshape((3, points.size) + batch).tolist(),
                    harmonic=harmonic.reshape((3, points.size) + batch).tolist(),
                    difference=(harmonic - direct).reshape((3, points.size) + batch).tolist(),
                )
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Direct potential at height {height:g} m", perf_counter() - started, flush=True)

    if args.seed_normal_tolerance is not None:
        # Distinguish a cutoff error from an error of the actual state.
        # This comparison never fits a correction to ribbon E.
        angles, heights = np.deg2rad([25, 75, 100, 155]), np.array([7.2e6, 7.8e6, 8.6e6, 7.6e6])
        flux = a / heights * np.sin(angles) ** 2
        start = np.rad2deg(np.arcsin(np.sqrt(flux)))
        start = np.where((flux < a / R) & (angles > np.pi / 2), 180 - start, start)
        seed_centers = start.copy()
        start = (start[:, None] + np.asarray(args.seed_offsets)).ravel()
        seeds = SphericalGrid(
            theta=start, phi=np.repeat([17, 73, 153, 291], len(args.seed_offsets))
        )
        newton_coefficients = magnetic_coordinates[:nu].reshape((nu,) + batch)
        if args.startup_integrals is not None:
            # Keep the adaptive quadrature from resolving only the
            # largest time window. Linearity restores physical T below.
            durations = np.array([s["offset_seconds"] for s in samples])
            newton_coefficients = newton_coefficients[:, 1:] / durations[None, 1:, None]
        direct, errors = regional_newton_trace(
            newton_coefficients,
            seeds,
            settings["inner_degree"],
            m,
            inner_radius=a,
            outer_radius=R,
            cap_degree=settings["cap_degree"],
            cap_coordinates=settings.get("cap_coordinates", "integrated"),
            closed_coordinates=settings.get("closed_coordinates", "integrated"),
            closed_embedding=closed_embedding,
            relative_tolerance=args.seed_normal_tolerance,
        )
        if args.startup_integrals is not None:
            direct = np.concatenate(
                (np.zeros((seeds.size, 1, 2)), direct * durations[None, 1:, None]), axis=1
            )
        direct += basis.scalar_evaluation_operator(seeds)(image).reshape((seeds.size,) + batch)
        harmonic = basis.scalar_evaluation_operator(seeds)(normal_rate[0]).reshape(
            (seeds.size,) + batch
        )
        curl = surface_electric_curl(
            lambda p, r: sheet(p), seeds, a, derivative_step=args.derivative_step
        )
        report["seed_normal"] = dict(
            center_theta_deg=seed_centers.tolist(),
            colatitude_offsets_deg=args.seed_offsets,
            point_order="seed, then colatitude offset",
            theta_deg=start.tolist(),
            phi_deg=seeds.phi.tolist(),
            axes=["point", "sample", "total_state"],
            units="T/s" if args.startup_integrals is None else "T",
            direct_normal=direct.tolist(),
            harmonic_normal=harmonic.tolist(),
            electric_curl=curl.tolist(),
            direct_residual=(direct + curl).tolist(),
            harmonic_residual=(harmonic + curl).tolist(),
            relative_quadrature_tolerance=args.seed_normal_tolerance,
            quadrature_error_norms=errors.tolist(),
            error_units="T/s",
            error_meaning="Adaptive estimates for each region's batched norm, not rigorous point/sample bounds; when time-integrated changes are used, they are divided by positive durations before quadrature.",
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("Untruncated normal trace audited", perf_counter() - started, flush=True)

    if endpoint_checks or args.boundary_traces:
        # Upper g=-rhat cross b/mu0 depends on the actual tangential
        # trace, not on a differentiated/truncated normal-field fit.
        if args.current_boundary == "harmonic":
            with np.load(settings["boundary_table"]) as table:
                upper_current = prepare_current_boundary_field(
                    currents,
                    SHBasis(int(table["degree"]), m),
                    table["tangential"],
                    quadrature_order=boundary_source_order,
                    grazing_orders=grazing_orders,
                    singularities=True,
                )
        upper_current_field = layer_field if args.current_boundary == "layers" else upper_current
        if settings["outer_trace_space"] == "equatorial":
            _, upper_gradient, _ = equatorial_potential_traces(
                SHBasis(settings["outer_degree"] + 1, m),
                settings["outer_degree"],
                outer_radius=R,
                energy_degree=settings["outer_degree"] + 1,
            )
        else:
            upper_basis = SHBasis(settings["outer_degree"], m)
            upper_gradient = upper_basis.surface_gradient_array

    if args.boundary_traces:
        # An exact reconstruction has one trace, regardless of whether
        # it is reached from the volume or evaluated by the load law.
        # Compare the ACTUAL evaluator used by each law, not an unused
        # harmonic approximation when the direct boundary is selected.
        # Separate potential and current errors; never correct either
        # field by fitting the measured difference.
        probes = np.array(
            [[23, 17], [61, 73], [119, 153], [157, 291], *(args.boundary_probe or [])]
        )
        points = SphericalGrid(theta=probes[:, 0], phi=probes[:, 1])
        shared_current_evaluator = args.current_field == args.current_boundary == "layers"
        checks = []
        for radius, prepared, physical_gradient, coefficients in (
            (a, lower_current_field, gradient, magnetic_coordinates[:nu]),
            (R, upper_current_field, upper_gradient, magnetic_coordinates[-nv:]),
        ):
            parts = magnetic_rate(points, radius, components=True)
            potential_field_values = parts[:, :, 0]
            full_field = parts.sum(axis=2)
            current_normal = parts[0, :, 1:].sum(axis=1)
            potential, total = potential_field_values[1:], full_field[1:]
            if radius == a:
                # Subtract the regular-below tangential field, so the
                # comparison is the ionospheric magnetic jump mu0*K.
                if args.direct_potential_tolerance is None:
                    below = basis.surface_gradient_operator(points)(
                        normal_rate[0] / np.asarray(basis.n)[:, None]
                    ).reshape((2, points.size) + batch)
                else:
                    # The direct layer implements the analytic jump;
                    # this boundary equality is then a construction
                    # check, not an independent convergence result.
                    below = potential + (gradient(points) @ magnetic_coordinates[:nu]).reshape(
                        (2, points.size) + batch
                    )
                potential = potential - below
                total = total - below
            boundary_potential = -(physical_gradient(points) @ coefficients).reshape(
                (2, points.size) + batch
            )
            # Do not recompute an identical expensive current integral
            # and call that independent evidence. Its trace agreement
            # is by construction; quadrature convergence is separate.
            boundary_current = (
                parts[1:, :, 1:].sum(axis=2)
                if shared_current_evaluator
                else np.asarray(prepared(points, radius)(current_rate))[1:].reshape(
                    (2, points.size) + batch
                )
            )
            expected = boundary_potential + boundary_current
            potential_error = potential - boundary_potential
            checks.append(
                dict(
                    radius_m=radius,
                    quantity="inner magnetic jump" if radius == a else "outer tangential field",
                    volume_trace=total.tolist(),
                    boundary_trace=expected.tolist(),
                    potential_difference=potential_error.tolist(),
                    current_difference=(total - expected - potential_error).tolist(),
                    current_normal=current_normal.tolist(),
                    total_difference=(total - expected).tolist(),
                    potential_jump_enforced=(
                        radius == a and args.direct_potential_tolerance is not None
                    ),
                )
            )
        report["boundary_traces"] = dict(
            meaning="Volume minus boundary-law reconstruction of the same saved magnetic rate/change; no residual correction.",
            current_field=args.current_field,
            current_boundary=args.current_boundary,
            shared_current_evaluator=shared_current_evaluator,
            independence="Identical direct current evaluators check wiring, not convergence. The lower direct potential jump is also imposed analytically. Refine their quadratures and check volume equations separately.",
            units="T/s" if args.startup_integrals is None else "T",
            axes=["tangential_component", "point", "sample", "total_state"],
            theta_deg=points.theta.tolist(),
            phi_deg=points.phi.tolist(),
            boundaries=checks,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("Volume/boundary magnetic traces compared", perf_counter() - started, flush=True)

    if endpoint_checks:
        intervals = np.array([s["input_interval_index"] for s in samples])
        durations = (
            np.array([s["offset_seconds"] for s in samples])
            if args.startup_integrals is not None
            else np.ones(len(samples))
        )

        def upper(points):
            theta = np.deg2rad(points.theta)
            B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
            Z = alfven_impedance_operator(
                B0,
                native["load_mass_density_kg_m3"],
                np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape),
                boris_speed=native["boris_speed_m_s"],
            )
            B = np.array(upper_current_field(points, R)(current), copy=True)
            B[1:] -= upper_gradient(points) @ electric_coordinates[-nv:]
            g = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
            native_E, native_B = reference_fields(reference, points, R, "linear")
            native_g = np.stack((np.zeros_like(native_B[0]), native_B[2], -native_B[1])) / MU0
            incoming = native_E - Z(native_g)
            E = Z(g).reshape((3, points.size) + batch)
            E += incoming[:, :, intervals, None] * durations[None, None, :, None]
            # Ideality applies to the full driven field, not only Zg.
            E[0] = -0.5 * np.tan(theta)[:, None, None] * E[1]
            return E

        fc = a / R
        flux = np.r_[
            fc * np.tile([0.15, 0.55, 0.88], 2), fc + (1 - fc) * np.array([0.16, 0.5, 0.84])
        ]
        phi = np.array([17, 133, 243, 47, 183, 303, 43, 157, 277])
        closed = flux > fc
        start = np.rad2deg(np.arcsin(np.sqrt(flux)))
        end = np.empty_like(start)
        end[closed] = 180 - start[closed]
        end[~closed] = np.rad2deg(np.arcsin(np.sqrt(flux[~closed] / fc)))
        start[3:6], end[3:6] = 180 - start[3:6], 180 - end[3:6]
        indices = (
            np.arange(9) if args.endpoint_indices is None else np.asarray(args.endpoint_indices)
        )
        flux, phi, closed, start, end = (v[indices] for v in (flux, phi, closed, start, end))
        count = len(indices)
        points = SphericalGrid(theta=np.r_[start, end], phi=np.tile(phi, 2))
        boundary_radii = np.r_[np.full(count, a), np.where(closed, a, R)]

        def boundary(points, radius):
            # Evaluate each law only on its own sphere. np.where
            # evaluates BOTH expensive field reconstructions before
            # selecting values, including irrelevant singular traces.
            radius = np.broadcast_to(radius, (points.size,))
            value = np.empty((3, points.size) + batch)
            for r, law in ((a, sheet), (R, upper)):
                selected = radius == r
                if np.any(selected):
                    grid = SphericalGrid(theta=points.theta[selected], phi=points.phi[selected])
                    value[:, selected] = law(grid)
            return value

        endpoint_report = dict(
            upper_boundary_table=(
                settings["boundary_table"] if args.current_boundary == "harmonic" else None
            ),
            current_reconstruction=args.current_field,
            current_boundary=args.current_boundary,
            indices=indices.tolist(),
            theta_deg=np.stack((start, end)).tolist(),
            phi_deg=phi.tolist(),
            radii_m=boundary_radii.reshape(2, count).tolist(),
            closed=closed.tolist(),
        )
        if args.endpoints or args.endpoint_normals:
            print("Checking endpoint normal Faraday", perf_counter() - started, flush=True)
            if args.current_boundary == "harmonic":
                # The Neumann current trace has zero normal component;
                # only the potential state contributes qdot at a sphere.
                # --boundary-traces separately checks the volume limit.
                radial = potential_field(points, boundary_radii)[0]
            else:
                radial = magnetic_rate(points, boundary_radii)[0]
            radial = radial.reshape((2, count) + batch)
            curl = surface_electric_curl(
                boundary, points, boundary_radii, derivative_step=args.derivative_step
            ).reshape((2, count) + batch)
            E = boundary(points, boundary_radii).reshape((3, 2, count) + batch).swapaxes(0, 1)
            endpoint_report.update(
                normal_axes=["endpoint", "ribbon", "sample", "total_state"],
                magnetic_units="T/s" if args.startup_integrals is None else "T",
                normal_magnetic=radial.tolist(),
                normal_curl=curl.tolist(),
                normal_residual=(radial + curl).tolist(),
                boundary_electric_axes=[
                    "endpoint",
                    "component",
                    "ribbon",
                    "sample",
                    "total_state",
                ],
                electric_units="V/m" if args.startup_integrals is None else "V s/m",
                boundary_electric=E.tolist(),
            )
            report["endpoints" if args.endpoints else "endpoint_normals"] = endpoint_report
            # Preserve this independent check before the much slower
            # ribbon/volume reconstruction. The report stays incomplete
            # until every requested check has actually finished.
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        if args.endpoints:
            print(
                "Checking the other endpoint's electric law", perf_counter() - started, flush=True
            )
            ribbon = dipole_ribbon_quadrature(
                M / a * flux,
                phi,
                start,
                end,
                dipole_moment=M,
                quadrature_order=args.ribbon_order,
                radial_breaks=radial_breaks,
                theta_breaks=np.linspace(0, 180, args.theta_intervals + 1)[1:-1],
            )
            transport, induction = ribbon_electric_field_operators(ribbon)
            mapped = transport(E[0]) + induction(_ribbon_field_values(magnetic_rate, ribbon))
            endpoint_report.update(
                electric_axes=["component", "ribbon", "sample", "total_state"],
                electric_units="V/m" if args.startup_integrals is None else "V s/m",
                required_electric=E[1].tolist(),
                mapped_electric=mapped.tolist(),
                electric_residual=(mapped - E[1]).tolist(),
            )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("Endpoint checks saved", perf_counter() - started, flush=True)
        if args.endpoint_loop_orders is not None:
            # These are independent surface patches, not the Faraday
            # ribbons used to reconstruct E in the gap. Keep both laws
            # on their own spheres and retain both physical sides.
            width = np.deg2rad(args.endpoint_half_width)
            theta = np.deg2rad(points.theta)
            interfaces = np.where(
                boundary_radii[:, None] == a,
                [np.arcsin(np.sqrt(a / R)), np.pi - np.arcsin(np.sqrt(a / R))],
                [np.pi / 2, np.pi / 2],
            )
            if np.any(abs(theta[:, None] - interfaces) <= width):
                raise ValueError(
                    "Endpoint patches must not straddle a sheet or equatorial interface."
                )
            report["endpoint_loops"] = dict(
                meaning="Boundary-law circulation versus independently reconstructed magnetic flux; not a mapped-E identity or a replacement for pointwise convergence.",
                indices=indices.tolist(),
                theta_deg=endpoint_report["theta_deg"],
                phi_deg=phi.tolist(),
                radii_m=endpoint_report["radii_m"],
                closed=closed.tolist(),
                half_width_degrees=args.endpoint_half_width,
                area_m2=(
                    2 * width * boundary_radii**2 * (np.cos(theta - width) - np.cos(theta + width))
                )
                .reshape(2, count)
                .tolist(),
                axes=["endpoint", "ribbon", "sample", "total_state"],
                units="Wb" if args.startup_integrals is not None else "Wb/s",
                checks=[],
            )
            radial_field = (
                potential_field if args.current_boundary == "harmonic" else magnetic_rate
            )
            for order in args.endpoint_loop_orders:
                flux, circulation = boundary_faraday_fluxes(
                    points,
                    boundary_radii,
                    lambda p, r: radial_field(p, r)[0].reshape((p.size,) + batch),
                    boundary,
                    half_width=width,
                    quadrature_order=(order, 8),
                )
                flux, circulation = (v.reshape((2, count) + batch) for v in (flux, circulation))
                report["endpoint_loops"]["checks"].append(
                    dict(
                        quadrature_order=order,
                        longitude_quadrature_order=8,
                        magnetic_flux=flux.tolist(),
                        electric_circulation=circulation.tolist(),
                        residual=(flux + circulation).tolist(),
                    )
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    "Endpoint loop order", order, "seconds", perf_counter() - started, flush=True
                )
    if args.loop_orders is not None or args.seed_loop_orders is not None:
        # Fixed two-degree patches around the original volume probes.
        # They remain off both separating sheets. This is an independent
        # Stokes check, not a loop aligned with the ribbons.
        points = SphericalGrid(theta=[25, 75, 100, 155], phi=[17, 73, 153, 291])
        heights = np.array([7.2e6, 7.8e6, 8.6e6, 7.6e6])
        width = np.deg2rad(2.0)
        theta = np.deg2rad(points.theta)
        area = heights**2 * (2 * width) * (np.cos(theta - width) - np.cos(theta + width))

    if args.seed_loop_orders is not None:
        # A dipole maps constant-r patch edges to constant-theta seed
        # edges. The southern closed patch reverses orientation when
        # mapped to its northern seed; the southern cap does not.
        edge = theta + np.array([-width, width])[:, None]
        flux = a / heights * np.sin(edge) ** 2
        seed_edge = np.arcsin(np.sqrt(flux))
        seed_edge = np.where((flux < a / R) & (edge > np.pi / 2), np.pi - seed_edge, seed_edge)
        orientation = np.sign(seed_edge[1] - seed_edge[0])
        seed_width = abs(seed_edge[1] - seed_edge[0]) / 2
        seeds = SphericalGrid(theta=np.rad2deg(seed_edge.mean(axis=0)), phi=points.phi)
        report["seed_loops"] = dict(
            meaning="Seed flux defect transported to the gap patch with its orientation; conditional prediction, not an independent gap check.",
            theta_edges_deg=np.rad2deg(seed_edge).tolist(),
            phi_deg=points.phi.tolist(),
            phi_half_width_degrees=2.0,
            orientation=orientation.tolist(),
            gap_area_m2=area.tolist(),
            axes=["patch", "sample", "total_state"],
            units="Wb" if args.startup_integrals is not None else "Wb/s",
            checks=[],
        )
        estimates = []
        for order in args.seed_loop_orders:
            longitude_order = (
                order if args.loop_longitude_order is None else args.loop_longitude_order
            )
            flux, circulation = boundary_faraday_fluxes(
                seeds,
                a,
                lambda p, r: basis.scalar_evaluation_operator(p, persist=False)(
                    normal_rate[0]
                ).reshape((p.size,) + batch),
                lambda p, r: sheet(p),
                half_width=np.stack((seed_width, np.full_like(seed_width, width))),
                quadrature_order=(order, longitude_order),
            )
            report["seed_loops"]["checks"].append(
                dict(
                    quadrature_order=order,
                    longitude_quadrature_order=longitude_order,
                    magnetic_flux=flux.tolist(),
                    electric_circulation=circulation.tolist(),
                    transported_residual=(
                        orientation[:, None, None] * (flux + circulation)
                    ).tolist(),
                )
            )
            if args.seed_normal_tolerance is not None:
                estimates.clear()

                def vector_potential(p, r):
                    value, error = regional_newton_trace(
                        newton_coefficients,
                        p,
                        settings["inner_degree"],
                        m,
                        inner_radius=a,
                        outer_radius=R,
                        cap_degree=settings["cap_degree"],
                        cap_coordinates=settings.get("cap_coordinates", "integrated"),
                        closed_coordinates=settings.get("closed_coordinates", "integrated"),
                        closed_embedding=closed_embedding,
                        relative_tolerance=args.seed_normal_tolerance,
                        quantity="vector_potential",
                    )
                    estimates.append(error)
                    if args.startup_integrals is not None:
                        value = np.concatenate(
                            (np.zeros((2, p.size, 1, 2)), value * durations[None, None, 1:, None]),
                            axis=2,
                        )
                    # Curl_Omega(value)=Br_free. The physical vector
                    # potential is a*value, so its circulation is Wb.
                    return a * np.concatenate((np.zeros_like(value[:1]), value), axis=0)

                image_flux, free_flux = boundary_faraday_fluxes(
                    seeds,
                    a,
                    lambda p, r: basis.scalar_evaluation_operator(p, persist=False)(image).reshape(
                        (p.size,) + batch
                    ),
                    vector_potential,
                    half_width=np.stack((seed_width, np.full_like(seed_width, width))),
                    quadrature_order=(order, longitude_order),
                )
                newton_flux = image_flux + free_flux
                report["seed_loops"]["checks"][-1].update(
                    newton_magnetic_flux=newton_flux.tolist(),
                    newton_transported_residual=(
                        orientation[:, None, None] * (newton_flux + circulation)
                    ).tolist(),
                    newton_flux_difference=(newton_flux - flux).tolist(),
                    newton_relative_tolerance=args.seed_normal_tolerance,
                    newton_max_source_error=float(
                        np.max(np.sum(np.concatenate(estimates), axis=1))
                    ),
                    newton_error_meaning="Adaptive source-integral norm estimate in T/s before Fourier/tangential synthesis; positive startup changes are divided by duration. Not a flux error bound. Refine edge quadrature separately.",
                )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print("Seed loop order", order, "seconds", perf_counter() - started, flush=True)

    if args.loop_orders is not None:

        def mapped(points, radius):
            return dipole_mapped_electric_field(
                magnetic_rate,
                sheet,
                points,
                radius,
                inner_radius=a,
                outer_radius=R,
                dipole_moment=M,
                quadrature_order=args.ribbon_order,
                radial_breaks=radial_breaks,
                theta_breaks=np.linspace(0, 180, args.theta_intervals + 1)[1:-1],
            )

        report["gap_loops"] = dict(
            meaning="Outward magnetic flux plus positively oriented electric circulation; fixed off-interface patches, not a complete weak volume norm.",
            theta_deg=points.theta.tolist(),
            phi_deg=points.phi.tolist(),
            radii_m=heights.tolist(),
            half_width_degrees=2.0,
            area_m2=area.tolist(),
            axes=["patch", "sample", "total_state"],
            units="Wb" if args.startup_integrals is not None else "Wb/s",
            ribbon_order=args.ribbon_order,
            theta_intervals=args.theta_intervals,
            checks=[],
        )
        for order in args.loop_orders:
            longitude_order = (
                order if args.loop_longitude_order is None else args.loop_longitude_order
            )
            flux, circulation = boundary_faraday_fluxes(
                points,
                heights,
                lambda p, r: magnetic_rate(p, r)[0],
                mapped,
                half_width=width,
                quadrature_order=(order, longitude_order),
            )
            report["gap_loops"]["checks"].append(
                dict(
                    quadrature_order=order,
                    longitude_quadrature_order=longitude_order,
                    magnetic_flux=flux.tolist(),
                    electric_circulation=circulation.tolist(),
                    residual=(flux + circulation).tolist(),
                )
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print("Gap loop order", order, "seconds", perf_counter() - started, flush=True)
    if not args.volume:
        report["completed"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return

    # Fixed off-interface probes used in the earlier native audit.
    # They cover both caps and both halves of a closed-line region.
    print("Prepared full-history volume fields", perf_counter() - started, flush=True)
    probes = SphericalGrid(theta=[25, 75, 100, 155], phi=[17, 73, 153, 291])
    probe_radii = np.array([7.2e6, 7.8e6, 8.6e6, 7.6e6])
    checked = dipole_faraday_residuals(
        magnetic_rate,
        sheet,
        probes,
        probe_radii,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        quadrature_order=args.ribbon_order,
        derivative_step=args.derivative_step,
        radial_breaks=radial_breaks,
        theta_breaks=np.linspace(0, 180, args.theta_intervals + 1)[1:-1],
    )
    # The same aligned-current reconstruction must hold for the rate
    # (or integrated change), including regular half-sheet cap currents.
    source = MU0 * (
        currents.current_operator(probes, probe_radii)(current_rate[:k])
        + grazing_volume_current_operator(
            grazing_orders, probes, probe_radii, inner_radius=a, outer_radius=R
        )(current_rate[k + nj :])
    ).reshape((3, probes.size) + batch)
    checked["ampere_source_T_per_s_m"] = source
    checked["ampere_residual_T_per_s_m"] = checked["curl_B_rate_T_per_s_m"] - source
    # Keep signed dimensional terms. Instantaneous relative summaries
    # are explanatory only, not the contract's frozen-scale acceptance.
    report["volume"] = {
        name: value.tolist() if isinstance(value, np.ndarray) else value
        for name, value in checked.items()
    }
    if args.startup_integrals is not None:
        # The same linear ribbon identity holds after integration in
        # time. Do not label changes as rates or seconds as timesteps.
        report["volume"] = {
            name.replace("_rate_T_per_s", "_change_T")
            .replace("_T_per_s", "_T")
            .replace("curl_E_T", "curl_integrated_E_T")
            .replace("electric_field_V_m", "electric_integral_V_s_m")
            .replace("parallel_electric_V_m", "parallel_electric_integral_V_s_m"): value
            for name, value in report["volume"].items()
        }
        report["volume"]["relative_scale"] = "magnetic-change norm; None if exactly zero"
        report["volume"]["divergence_relative_scale"] = (
            "norm of r*div(delta B) divided by norm of delta B"
        )
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Volume audit saved", perf_counter() - started, flush=True)


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
