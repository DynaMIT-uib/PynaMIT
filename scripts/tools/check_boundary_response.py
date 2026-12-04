"""Compare terminating exterior approximations with the exact response.

Run from the repository root with
python -m scripts.tools.check_boundary_response --output /tmp/check.json
This CPU diagnostic needs no native MAGE files. Its nominal plasma uses
the first-cell area-mean density from the inspected Gamera_Dong archive,
not a measured face density or a spatially resolved exterior.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.linalg import expm

from pynamit.simulation.electrodynamics.alfven import (
    cold_plasma_half_space_admittance,
    quasistatic_half_space_response_operators,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def force_free_gap_response(
    B_ref, wavevector, frequency, gap_height, sheet_resistance, boundary_admittance, *, heights
):
    """Solve the planar sheet--gap--exterior boundary problem.

    CPU Fourier/Laplace diagnostic, not a time integrator or a curved
    boundary factory. The uniform fixed B_ref has a nonzero z component;
    the inertia-free ideal gap is 0<z<gap_height, with a potential
    magnetic field below z=0. Units are T, rad/m, 1/s, m, ohm and S.
    Every frequency has Re(p)>0 and all perturbations start from zero.
    At the sheet E_t=R*K+f; at the top g=Y*E_t, g=-zhat cross b/mu0.
    The two columns are responses to the Cartesian unit drives f (V/m).

    Write u=k/|k|, v=(-u_y,u_x), B_ref/|B_ref|=(t,c), zeta=|k|*z,
    and h=mu0*p*g/|k|. Faraday and j parallel B_ref give directly::

        dE_t/dzeta = -i*u*(t.E_t)/c - h
        dh/dzeta   = -v*(v.E_t) - i*t*(u.h)/c

    This spatial transfer is independent of frequency. The lower
    potential field has g_minus=-|k|*v*(v.E_t)/(mu0*p); the sheet jump
    gives K=g_minus-g_plus. The full upper admittance is imposed once,
    not together with an independently prescribed b_n or FAC.

    Return SI field responses, their analytic z derivatives, sheet
    current and solve diagnostics. No fitted state, pseudoinverse,
    force-free residual correction or finite-difference derivative.
    This transfer calculation is intended for moderate |k|*gap_height;
    its condition number is reported, not repaired by a cutoff.
    """
    B, k = np.asarray(B_ref, dtype=float), np.asarray(wavevector, dtype=float)
    p = complex(frequency)
    z = np.asarray(heights, dtype=float)
    if B.shape != (3,) or k.shape != (2,) or not np.all(np.isfinite(np.r_[B, k])):
        raise ValueError("Use finite Cartesian B_ref (3,) and wavevector (2,).")
    if B[2] == 0 or np.linalg.norm(k) == 0 or not np.isfinite(p) or p.real <= 0:
        raise ValueError("Require a nongrazing field, nonzero wavevector and Re(p)>0.")
    if not np.isfinite(gap_height) or gap_height < 0 or z.ndim != 1:
        raise ValueError("Use a nonnegative finite gap height and a 1D height array.")
    if z.size == 0 or not np.all(np.isfinite(z) & (z >= 0) & (z <= gap_height)):
        raise ValueError("Sample heights must lie inside the gap, including its boundaries.")
    R, Y = np.asarray(sheet_resistance), np.asarray(boundary_admittance)
    if R.shape != (2, 2) or Y.shape != (2, 2):
        raise ValueError("Supply 2-by-2 tangential resistance and admittance arrays.")
    K = np.linalg.norm(k)
    u, direction = k / K, B / np.linalg.norm(B)
    v, t, c = np.array([-u[1], u[0]]), direction[:2], direction[2]
    rotation = np.array([[0, -1], [1, 0]])
    transverse = np.outer(v, v)
    propagation = np.block(
        [[-1j * np.outer(u, t) / c, -np.eye(2)], [-transverse, -1j * np.outer(t, u) / c]]
    )
    top = expm(K * gap_height * propagation)
    scaled_resistance = K / (MU0 * p) * R
    equations = np.concatenate(
        (
            np.concatenate(
                (np.eye(2) + scaled_resistance @ transverse, scaled_resistance), axis=1
            ),
            np.concatenate((-MU0 * p / K * Y, np.eye(2)), axis=1) @ top,
        )
    )
    drive = np.concatenate((np.eye(2), np.zeros((2, 2))))
    initial = np.linalg.solve(equations, drive)
    states = np.stack([expm(K * height * propagation) @ initial for height in z])
    derivatives = K * np.einsum("ij,zjk->zik", propagation, states)
    fields = {}
    for suffix, values in (("", states), ("_dz", derivatives)):
        electric, traction = values[:, :2], values[:, 2:]
        fields["electric" + suffix] = np.concatenate(
            (electric, -np.einsum("i,zij->zj", t / c, electric)[:, None]), axis=1
        )
        fields["magnetic" + suffix] = (
            K
            / p
            * np.concatenate(
                (
                    np.einsum("ij,zjk->zik", rotation, traction),
                    -1j * np.einsum("i,zij->zj", v, electric)[:, None],
                ),
                axis=1,
            )
        )
    fields["sheet_current"] = -K / (MU0 * p) * (initial[2:] + transverse @ initial[:2])
    fields["condition_number"] = float(np.linalg.cond(equations))
    fields["boundary_residual"] = float(np.linalg.norm(equations @ initial - drive))
    return fields


def response_errors(B_ref, mass_density, wavevector, frequency, *, boris_speed=None):
    """Compare 2-component actions without a dense mode-size matrix.

    Each column experiment has unit electric field in one Cartesian
    direction. Only the resulting independent 2-by-2 response arrays
    are passed to dense linear algebra. Output-relative error is
    max_E ||(Y_approx-Y)E|| / ||Y E||, including mixed polarizations.
    """
    kx, ky, p = np.broadcast_arrays(wavevector[0], wavevector[1], np.atleast_1d(frequency))
    k = np.stack((kx, ky))
    columns = np.broadcast_to(np.eye(2)[:, None, :], (2, p.size, 2))
    exact = cold_plasma_half_space_admittance(B_ref, mass_density, k, p, boris_speed=boris_speed)(
        columns
    )
    # k=0 gives the complete normal-incidence impedance, not just the
    # scalar FAC/shear load. It is independent of frequency.
    constant = cold_plasma_half_space_admittance(
        B_ref, mass_density, np.zeros_like(k), p, boris_speed=boris_speed
    )(columns)
    magnetic, electric = quasistatic_half_space_response_operators(
        B_ref, mass_density, k, boris_speed=boris_speed
    )
    normal_B = -1j * (kx[:, None] * columns[1] - ky[:, None] * columns[0]) / p[:, None]
    quasistatic = magnetic(normal_B) + electric(columns)
    exact = np.moveaxis(exact, 0, 1)
    gradient = np.moveaxis(k / np.linalg.norm(k, axis=0), 0, 1)
    coexact = np.stack((-gradient[:, 1], gradient[:, 0]), axis=1)
    errors = {}
    for name, approximation in (("constant", constant), ("quasistatic", quasistatic)):
        difference = np.moveaxis(approximation, 0, 1) - exact
        errors[name] = {
            f"{direction}_relative_action": (
                np.linalg.norm(np.einsum("nij,nj->ni", difference, vector), axis=1)
                / np.linalg.norm(np.einsum("nij,nj->ni", exact, vector), axis=1)
            ).tolist()
            for direction, vector in (("gradient", gradient), ("coexact", coexact))
        }
        # Solve X Y = difference; no inverse or singular-value cutoff.
        relative = np.linalg.solve(exact.swapaxes(-1, -2), difference.swapaxes(-1, -2)).swapaxes(
            -1, -2
        )
        errors[name]["worst_output_relative"] = np.linalg.norm(
            relative, ord=2, axis=(1, 2)
        ).tolist()
    return errors


def loaded_response_errors(
    B_ref, mass_density, wavevector, frequency, gap_height, sheet_resistance
):
    """Compare sheet responses with the same gap and forcing.

    Two independent unit electric drives determine the whole response.
    Report gradient/rotational drives separately and the worst complex
    mixture for BOTH sheet current and electric field. These are errors
    against the same reduced gap with an exact uniform exterior, not
    against a full-MHD gap or a native MAGE solution.
    """
    k = np.asarray(wavevector)
    u = k / np.linalg.norm(k)
    v = np.array([-u[1], u[0]])
    magnetic, electric = quasistatic_half_space_response_operators(B_ref, mass_density, k)
    rows = []
    for p in np.atleast_1d(frequency):
        responses = {}
        for name in ("exact", "constant", "quasistatic"):
            if name == "quasistatic":
                b_n = -1j * np.linalg.norm(k) * v / p
                Y = np.asarray(magnetic(b_n) + electric(np.eye(2)))
            else:
                Y = np.asarray(
                    cold_plasma_half_space_admittance(
                        B_ref, mass_density, k if name == "exact" else np.zeros(2), p
                    ).to_matrix()
                )
            result = force_free_gap_response(
                B_ref, k, p, gap_height, sheet_resistance, Y, heights=[0, gap_height]
            )
            responses[name] = {
                "electric": result["electric"][0, :2],
                "current": result["sheet_current"],
                "condition_number": result["condition_number"],
                "boundary_residual": result["boundary_residual"],
            }
        row = {
            "condition_number": {name: r["condition_number"] for name, r in responses.items()},
            "boundary_residual": {name: r["boundary_residual"] for name, r in responses.items()},
        }
        for method in ("constant", "quasistatic"):
            row[method] = {}
            for observable in ("electric", "current"):
                exact = responses["exact"][observable]
                difference = responses[method][observable] - exact
                relative = np.linalg.solve(exact.T, difference.T).T
                row[method][observable] = {
                    "gradient_relative_action": float(
                        np.linalg.norm(difference @ u) / np.linalg.norm(exact @ u)
                    ),
                    "coexact_relative_action": float(
                        np.linalg.norm(difference @ v) / np.linalg.norm(exact @ v)
                    ),
                    "worst_output_relative": float(np.linalg.norm(relative, ord=2)),
                    "exact_drive_response_norm": float(np.linalg.norm(exact, ord=2)),
                }
        rows.append(row)
    return rows


def main(argv=None):
    """Write accuracy sweeps and nominal physical scales."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--radius", type=float, default=9567149.797516344, help="Outer radius (m)."
    )
    parser.add_argument("--dipole-moment", type=float, default=-7.684585057622637e15, help="T m³.")
    parser.add_argument("--mass-density", type=float, default=6.1103702238154e-18, help="kg/m³.")
    parser.add_argument(
        "--boris-speed", type=float, default=1e6, help="Boris limiting speed (m/s)."
    )
    parser.add_argument(
        "--magnetic-latitude", type=float, default=30, help="Nominal latitude (deg)."
    )
    parser.add_argument(
        "--coupled-gap",
        action="store_true",
        help="Also compare complete planar sheet/gap responses.",
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("--radius must be finite and positive.")
    if not np.isfinite(args.magnetic_latitude) or not 0 < abs(args.magnetic_latitude) <= 90:
        parser.error("--magnetic-latitude must be nonzero and within [-90, 90].")

    epsilon = np.unique(np.r_[np.geomspace(1e-4, 1e2, 61), 1.0])
    frequency_directions = {
        "real": 1.0,
        "oscillatory_positive": 0.02 + 1j,
        "oscillatory_negative": 0.02 - 1j,
    }
    angles = (0, 45, 90)
    cases = []
    with backend_context("numpy"):
        for C in (1.0, 0.6, 0.2, 0.05):
            for polarity in (-1, 1):
                # Unit field and rho=1/mu0 give vA=1: p/|k| is epsilon.
                B_ref = polarity * np.array([np.sqrt(1 - C**2), 0.0, C])
                for angle in angles:
                    k = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                    for name, direction in frequency_directions.items():
                        p = epsilon * direction / abs(direction)
                        cases.append(
                            {
                                "normal_direction_cosine": C,
                                "magnetic_polarity": polarity,
                                "wavevector_angle_deg": angle,
                                "frequency_direction": name,
                                "errors": response_errors(B_ref, 1 / MU0, k, p),
                            }
                        )

        latitude = np.deg2rad(args.magnetic_latitude)
        B_ref = (
            args.dipole_moment
            / args.radius**3
            * np.array([np.cos(latitude), 0.0, 2 * np.sin(latitude)])
        )
        B_magnitude = np.linalg.norm(B_ref)
        effective_density = args.mass_density + B_magnitude**2 / (MU0 * args.boris_speed**2)
        speed = B_magnitude / np.sqrt(MU0 * effective_density)
        degrees = np.repeat([1, 6, 14, 30, 94], 6)
        times = np.tile([20, 60, 300, 1, 10, 60], 5)
        kinds = np.tile(["oscillation_period"] * 3 + ["laplace_time"] * 3, 5)
        k_magnitude = np.sqrt(degrees * (degrees + 1)) / args.radius
        # A small positive real part selects the causal boundary value;
        # the listed oscillation period determines Im(p), not |p|.
        p = np.where(kinds == "oscillation_period", (0.02 + 1j) * 2 * np.pi / times, 1 / times)
        nominal = []
        for angle in angles:
            k = (
                np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])[:, None]
                * k_magnitude
            )
            nominal.append(
                {
                    "wavevector_angle_deg": angle,
                    "errors": response_errors(
                        B_ref, args.mass_density, k, p, boris_speed=args.boris_speed
                    ),
                }
            )

        loaded = []
        loaded_epsilon = np.array([0.001, 0.01, 0.1, 1.0])
        if args.coupled_gap:
            for C in (1.0, 0.6, 0.2):
                for polarity in (-1, 1):
                    direction = polarity * np.array([np.sqrt(1 - C**2), 0, C])
                    # Dimensionless v_A=1, |k|=1. R/(mu0*v_A) has
                    # perpendicular Pedersen/Hall values 0.2/0.12.
                    resistance = np.asarray(
                        perpendicular_resistance_tensor(
                            0.2 * MU0, 0.12 * MU0, direction[[2, 0, 1], None]
                        )
                    )[1:, 1:, 0]
                    for angle in angles:
                        loaded_k = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                        for depth in (0.25, 1.0, 3.0):
                            for kind in ("real", "oscillatory_positive"):
                                frequency_direction = frequency_directions[kind]
                                loaded_p = (
                                    loaded_epsilon * frequency_direction / abs(frequency_direction)
                                )
                                loaded.append(
                                    {
                                        "normal_direction_cosine": C,
                                        "magnetic_polarity": polarity,
                                        "wavevector_angle_deg": angle,
                                        "gap_depth_times_wavenumber": depth,
                                        "frequency_direction": kind,
                                        "samples": loaded_response_errors(
                                            direction,
                                            1 / MU0,
                                            loaded_k,
                                            loaded_p,
                                            depth,
                                            resistance,
                                        ),
                                    }
                                )

    summary = []
    for name in frequency_directions:
        selected = [case for case in cases if case["frequency_direction"] == name]
        for target in (1e-3, 1e-2, 0.1, 1.0, 10.0):
            index = int(np.argmin(abs(epsilon - target)))
            row = {"frequency_direction": name, "epsilon": float(epsilon[index])}
            for method in ("constant", "quasistatic"):
                row[f"{method}_worst_output_relative"] = max(
                    case["errors"][method]["worst_output_relative"][index] for case in selected
                )
            summary.append(row)

    report = {
        "schema": "pynamit_boundary_response_accuracy_v1",
        "assumptions": {
            "exterior": "stationary uniform cold ideal plasma in a planar half-space; no remote return",
            "reference": "MAGE remains prescribed; this tests correction-boundary approximations only",
            "constant": "exact k=0 full impedance, applied at nonzero k; not the scalar FAC load",
            "quasistatic": "g=M*b_n+D*E_t with p*b_n=-i*(kx*Ey-ky*Ex); initially unexcited exterior",
            "nominal_density": "uniform first-cell solid-angle-weighted mean, not face data or gap inertia",
            "nominal_wavevector": "sqrt(l*(l+1))/R is a scale conversion, not a curved boundary derivation",
            "limits": "small epsilon does not validate local planarity, grazing, gap inertia neglect, or global MAGE coupling",
            "errors": "relative to exact traction for each polarization; worst metric includes arbitrary complex mixtures",
        },
        "default_scale_provenance": {
            "archive": "Gamera_Dong, 2011-10-24",
            "log": "volt-019.out",
            "density": "Step#1098 first cell: average(number_density, cell_solid_angle)*logged_mass_per_number",
            "radius": "first inner radial face, face-solid-angle-weighted radius",
            "dipole_moment": "MagM0*1e-9*length_scale_m**3",
            "boris_speed": "logged Ca*velocity_scale_m_s",
            "first_three_frames_duration_s": 19.55787789090391,
            "full_361_frames_duration_s": 3599.5463028680897,
            "runtime_native_reads": False,
        },
        "dimensionless": {
            "normalization": "|B_ref|=1, mass_density=1/mu0, |k|=1, v_A=1, no Boris correction",
            "epsilon": epsilon.tolist(),
            "frequency_direction": {
                name: {
                    "real": float(np.real(direction / abs(direction))),
                    "imaginary": float(np.imag(direction / abs(direction))),
                }
                for name, direction in frequency_directions.items()
            },
            "cases": cases,
            "summary": summary,
        },
        "nominal": {
            "radius_m": args.radius,
            "dipole_moment_T_m3": args.dipole_moment,
            "mass_density_kg_m3": args.mass_density,
            "boris_speed_m_s": args.boris_speed,
            "magnetic_latitude_deg": args.magnetic_latitude,
            "B_ref_T": B_ref.tolist(),
            "alfven_speed_m_s": float(speed),
            "degree": degrees.tolist(),
            "time_kind": kinds.tolist(),
            "time_s": times.tolist(),
            "wavevector_magnitude_rad_m": k_magnitude.tolist(),
            "laplace_frequency_real_s_inv": p.real.tolist(),
            "laplace_frequency_imag_s_inv": p.imag.tolist(),
            "epsilon": (abs(p) / (k_magnitude * speed)).tolist(),
            "cases": nominal,
        },
    }
    if args.coupled_gap:
        report["loaded_gap"] = {
            "assumptions": "Uniform fixed nongrazing B0; ideal force-free inertia-free gap; potential lower half-space; resistive Hall/Pedersen sheet; initially unexcited correction. No curved geometry or exterior return.",
            "drive": "Same prescribed sheet electric forcing for every boundary model; homogeneous upper correction load.",
            "normalization": "|B0|=1, mass_density=1/mu0, |k|=1, v_A=1; etaP/(mu0*v_A)=0.2, etaH/(mu0*v_A)=0.12; no Boris correction.",
            "epsilon": loaded_epsilon.tolist(),
            "frequency_direction": report["dimensionless"]["frequency_direction"],
            "method": "Analytic 4-component spatial transfer; 4-by-4 boundary solve; no gap mesh or additional dynamical state.",
            "limits": "Finite, moderate |k|*d benchmark. Report conditioning. Exact exterior does not make the inertia-free gap exact MHD; no native accuracy inference.",
            "cases": loaded,
        }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"Saved {len(cases)} dimensionless sweeps and {len(degrees) * len(angles)} nominal cases to {args.output}"
    )
    print("Worst relative traction error across sampled obliquities, directions and polarities:")
    for row in summary:
        print(
            f"{row['frequency_direction']:22s} epsilon={row['epsilon']:7.3g}: "
            f"constant={row['constant_worst_output_relative']:.4g}, "
            f"quasistatic={row['quasistatic_worst_output_relative']:.4g}"
        )
    print("Nominal scales and planar-response agreement do not certify curved MAGE coupling.")
    if args.coupled_gap:
        print(
            f"Also saved {len(loaded)} sheet/gap sensitivity sweeps with separate E and K errors."
        )


if __name__ == "__main__":
    main()
