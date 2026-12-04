"""Refine upper-boundary evaluation of a frozen periodic junction state.

Read a check_junction_frequency JSON record. Do not re-solve, smooth,
or fit its coefficients. First vary only magnetic-potential continuation
(flux); then vary only the current-field Green evaluation (electric
circulation). Keep raw complex phasors so cancellation stays visible.
This is a CPU diagnostic, not an evolution or boundary-model option.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_junction_frequency import (
    complex_values,
    junction_boundary_field,
    spherical_loop,
)
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def upper_loop_flux(basis, coefficients, grid, dl, radius):
    """Integrate A.dl for Br coefficients; curl_S A=Br, in Wb.

    A=-r*rhat cross grad_Omega(Br/[ell*(ell+1)]). Complex
    histories are linear phasors; no conjugation enters Stokes' law.
    """
    n = basis.n
    gradient = basis.surface_gradient_array(grid, persist=False) @ (
        coefficients / (n * (n + 1))[:, None]
    )
    return radius * np.einsum("cp,cpw->w", dl[1:], np.stack((gradient[1], -gradient[0])))


def upper_loop_circulation(currents, field, gradient, v, current, grid, dl, *, speed, amplitude):
    """Integrate the unchanged dipole impedance E_t=Z*g+d, in V.

    Evaluate its known eigenvalues directly, independently of the
    assembly: Z_theta=mu0*vA*|B0r|/|B0|, Z_phi=mu0*vA.
    B_t=B_current,t-grad_Omega(v); g=(B_phi,-B_theta)/mu0.
    """
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    c = np.cos(theta)
    B = field(grid, currents.outer_radius)(current)[1:] - gradient(grid) @ v
    E = speed * np.stack((2 * abs(c)[:, None] / np.sqrt(1 + 3 * c**2)[:, None] * B[1], -B[0]))
    E += amplitude * np.stack((c**2 * np.cos(phi), -c * np.sin(phi)))[:, :, None]
    return np.einsum("cp,cpw->w", dl[1:], E)


def replay_upper(record, *, continuations, field_degrees, source_orders, loop_order):
    """Refine evaluation, not the final saved solution."""
    if not record["completed"]:
        raise ValueError("Replay a completed frequency study.")
    settings, parameters = record["settings"], record["physical_parameters"]
    case = record["cases"][-1]
    state = np.asarray(case["state"]["real"]) + 1j * np.asarray(case["state"]["imag"])
    frequencies = np.asarray(settings["frequencies"])
    a, R = parameters["inner_radius_m"], parameters["outer_radius_m"]
    currents = DipoleCurrentBasis(
        settings["current_degree"],
        1,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=parameters["dipole_moment_T_m3"],
    )
    original = SHBasis(settings["continuation"], 1)
    Pu, _, _, _, _ = regional_potential_traces(
        original,
        case["degree"],
        inner_radius=a,
        outer_radius=R,
        cap_degree=case["degree"],
        energy_degree=original.max_degree,
        quadrature_order=settings["assembly_order"],
    )
    nu = Pu.shape[1]
    nc = currents.coefficient_count + 2 * len(currents.orders)
    u, current, v = state[:nu], state[nu : nu + nc], state[nu + nc :]
    # Freeze the lower contribution at its original continuation. Its
    # images decay as (a/R)^(ell+2); only the upper tail is refined.
    lower = original.n[:, None] * (a / R) ** (original.n[:, None] + 2) * (Pu @ u)
    loops = [
        spherical_loop(
            np.pi / 2,
            np.deg2rad(37),
            np.deg2rad([width, 12]),
            R,
            order=loop_order,
            interfaces=[np.pi / 2],
        )
        for width in [4.0, 1.0, 0.25]
    ]
    result = dict(
        degree=case["degree"],
        loop_order=loop_order,
        theta_half_widths_deg=[4.0, 1.0, 0.25],
        frequencies_rad_s=frequencies.tolist(),
        potential_evaluations=[],
        current_evaluations=[],
    )
    for continuation in continuations:
        if continuation < original.max_degree:
            raise ValueError("Preserve the original lower continuation when refining the upper.")
        basis = SHBasis(continuation, 1)
        Pv, gradient, _ = equatorial_potential_traces(
            basis, settings["outer_degree"], outer_radius=R, energy_degree=continuation
        )
        q = -basis.n[:, None] * (Pv @ v)
        # SH ordering groups cosine then sine. Degree extension changes
        # offsets, so embed by signed (ell,m), never by array prefix.
        original_m = np.r_[original.cosine_order.ravel(), -original.sine_order.ravel()]
        target_m = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
        lookup = {
            (int(n), int(m)): i for i, (n, m) in enumerate(zip(basis.n, target_m, strict=True))
        }
        indices = [lookup[(int(n), int(m))] for n, m in zip(original.n, original_m, strict=True)]
        q[indices] += lower
        flux = np.stack([upper_loop_flux(basis, q, grid, dl, R) for grid, dl in loops])
        result["potential_evaluations"].append(
            dict(continuation=continuation, flux_Wb=complex_values(flux))
        )
        print("Frozen flux continuation", continuation, flush=True)
    # gradient is the same actual trace for every continuation above.
    # Each (degree,order) below changes evaluation, not current state.
    for degree in field_degrees:
        for order in source_orders:
            field = junction_boundary_field(currents, field_degree=degree, order=order)
            circulation = np.stack(
                [
                    upper_loop_circulation(
                        currents,
                        field,
                        gradient,
                        v,
                        current,
                        grid,
                        dl,
                        speed=parameters["alfven_speed_m_s"],
                        amplitude=parameters["drive_amplitude_V_m"],
                    )
                    for grid, dl in loops
                ]
            )
            result["current_evaluations"].append(
                dict(
                    field_degree=degree,
                    source_order=order,
                    circulation_V=complex_values(circulation),
                )
            )
            print("Frozen current field", degree, "quadrature", order, flush=True)
    return result


def main():
    """Save the fixed-state diagnostic and its source hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--continuations", type=int, nargs="+", required=True)
    parser.add_argument("--field-degrees", type=int, nargs="+", required=True)
    parser.add_argument("--source-orders", type=int, nargs="+", required=True)
    parser.add_argument("--loop-order", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    started = perf_counter()
    result = dict(
        completed=False,
        source_record=str(args.record),
        source_record_sha256=hashlib.sha256(args.record.read_bytes()).hexdigest(),
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), *map(Path, record["source_sha256"])]
        },
    )
    with backend_context("numpy"):
        result["audit"] = replay_upper(
            record,
            continuations=args.continuations,
            field_degrees=args.field_degrees,
            source_orders=args.source_orders,
            loop_order=args.loop_order,
        )
    result["completed"] = True
    result["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
