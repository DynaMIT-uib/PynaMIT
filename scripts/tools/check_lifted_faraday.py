"""Independent normal-trace refinement of one frozen lifted history.

The magnetic energy and history are NOT re-solved. Project the actual
regional trace and evaluate the current's CF magnetic potential at
higher degree. The angular gradient supplies the regional potential
amplitude through its nonzero Fourier derivative; no electric equation
or time difference determines Br_dot. Both total loads, both Fourier
phases and all saved output times are retained. --both-rate-limits
also checks the left and right rates at interior held-input knots;
the magnetic state itself is continuous there.
--regional-newton evaluates the actual regional potential's normal
field by its Newton integral, including the footprint line sources.
Only the current-generated and smooth image fields retain SH cutoffs.
--regional-newton circulation instead integrates its vector potential
against the test gradient. This is an independent Stokes evaluation
of the same normal flux, without sampling its logarithmic trace.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import (
    footprint_test_grid,
    footprint_weak_faraday,
    sheet_electric_field,
)
from scripts.tools.check_regional_traces import (
    _toroidal_legendre,
    equatorial_quadratic_traces,
    regional_newton_trace,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def normal_ring_trace(grid, centres, jumps, order):
    """Newton field of -sin(theta_h)*[u_theta]*delta(mu-mu_h).

    centres are colatitudes in radians. jumps has axes
    (ring,cos/sin,history), in tesla or tesla/second, for one nonzero
    Fourier order. Evaluate the exact spherical single-layer kernel
    off each ring, not a local logarithmic approximation. SciPy's
    toroidal Legendre kernel makes this a CPU diagnostic.
    """
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    result = np.zeros((grid.size, jumps.shape[-1]))
    phases = np.stack((np.cos(order * phi), np.sin(order * phi)), -1)
    for centre, jump in zip(centres, jumps, strict=True):
        st, ss = np.sin(theta), np.sin(centre)
        # Difference in mu, without subtracting nearly equal cosines.
        difference = -2 * np.sin((theta + centre) / 2) * np.sin((theta - centre) / 2)
        if np.any(difference == 0):
            raise ValueError(
                "A normal-ring probe lies exactly on its logarithmic singularity; "
                "use a quadrature whose represented nodes remain off the ring."
            )
        distance = difference**2 / (st * ss * (1 - np.cos(theta) * np.cos(centre) + st * ss))
        kernel = _toroidal_legendre(order, distance) / (2 * np.pi * np.sqrt(st * ss))
        result -= (ss * kernel)[:, None] * (phases @ jump)
    return result


def main():
    """Resolve both magnetic contributions before testing weak curls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--lift-degree", type=int, default=1024)
    parser.add_argument("--normal-degrees", type=int, nargs="+", default=[2048, 4096, 5120])
    parser.add_argument("--projection-order", type=int, default=4096)
    parser.add_argument("--electric-orders", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--analytic-lines", action="store_true")
    parser.add_argument(
        "--regional-newton", nargs="?", const="normal", choices=["normal", "circulation"]
    )
    parser.add_argument("--newton-tolerance", type=float, default=1e-7)
    parser.add_argument("--both-rate-limits", action="store_true")
    parser.add_argument("--upper-extension", type=Path)
    parser.add_argument("--sample-indices", type=int, nargs="+")
    parser.add_argument(
        "--band-half-widths", type=float, nargs="+", default=[2.0, 0.1, 0.005, 0.00025, 0.0000125]
    )
    parser.add_argument(
        "--quadrature-coordinate", choices=("cosine", "sqrt-distance"), default="sqrt-distance"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regional_newton and args.analytic_lines:
        parser.error("The regional Newton integral already includes its exact line sources.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    source = Path("docs/validation/mage_corrected_sector6_2026-10-07.npz")
    table = Path("simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz")
    data, samples, x, xd, history_sources = lifted_history_samples(
        args.history, args.lift_degree, both_rate_limits=args.both_rate_limits
    )
    extra_sources = history_sources[2:]
    extension = None
    if args.upper_extension is not None:
        if not args.both_rate_limits or args.lift_degree != 5120:
            parser.error("The upper extension uses lift degree 5120 and both rate limits.")
        x, xd, extension = upper_history_extension(
            args.upper_extension, args.history, samples, degree=192
        )
        if not np.array_equal(extension["extra_degree"], [-1, -1]):
            parser.error("This lower-footprint replay supports the quadratic extension only.")
        extra_sources.append(args.upper_extension)
    if args.sample_indices is not None:
        if not all(0 <= i < len(samples) for i in args.sample_indices):
            parser.error("Sample indices must refer to the declared saved or two-sided clock.")
        samples = [samples[i] for i in args.sample_indices]
        x, xd = x[:, args.sample_indices], xd[:, args.sample_indices]
        if extension is not None:
            extension["extra_rate"] = extension["extra_rate"][:, args.sample_indices]
    shape = x.shape[1:]
    x, xd = x.reshape(len(x), -1), xd.reshape(len(xd), -1)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    s, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = 6
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    grazing = currents.orders
    U, V = data["Pu"].shape[1], data["Pv"].shape[1]
    J = len(data["current_indices"])
    uids, jids = data["inner_indices"], data["current_indices"]
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), grazing, equatorial=True, signed=True
    )[data["selected"]]
    _, gradient, _, trace_jumps, _ = regional_potential_traces(
        SHBasis(m, m),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=m,
        quadrature_order=8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    basis = SHBasis(max(args.normal_degrees), m)
    if min(args.normal_degrees) < 1024 or basis.max_degree > 5120:
        parser.error(
            "Use normal degrees between the saved continuation (1024) and the selected table (5120)."
        )
    n = np.asarray(basis.n)
    phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    q = np.zeros((basis.coefficient_count, xd.shape[1]))
    legendre_orders = np.asarray(basis.index_pairs)[:, 1]
    error = None
    if args.regional_newton:
        regional_rate = np.zeros((trace_jumps.shape[-1], xd.shape[1]))
        regional_rate[uids] = xd[:U]
    else:
        # Integrate longitude without a full Nsh-by-Ntrace array.
        grid = dipole_boundary_grid(currents, args.projection_order, 1, closed_coordinate="sine")
        cosine = np.flatnonzero(labels[:U] == m)
        sine = np.flatnonzero(labels[:U] == -m)
        moments = np.zeros((basis.max_degree - m + 1, 2, xd.shape[1]))
        manufactured = np.zeros(moments.shape[0])
        for start in range(0, grid.size, 128):
            part = slice(start, start + 128)
            points = SphericalGrid(theta=grid.theta[part], phi=0)
            theta = np.deg2rad(points.theta)
            # sin-phase derivative at phi=0 is m*profile/sin(theta).
            # The cos/sin blocks have the same radial profiles.
            profiles = gradient(points)[1][:, uids[sine]] * np.sin(theta)[:, None] / m
            values = np.stack((profiles @ xd[cosine], profiles @ xd[sine]), axis=1)
            L = np.asarray(basis.legendre(theta))[:, legendre_orders == m]
            weights = np.asarray(grid.area_weights[part]) / (2 * np.pi)
            moments += np.einsum("pn,pch,p->nch", L, values, weights, optimize=True)
            manufactured += L.T @ (weights * L[:, 0])
        degrees = np.arange(m, basis.max_degree + 1)
        normalization = (2 * degrees + 1) / 4
        manufactured *= normalization
        error = float(np.max(abs(manufactured - np.eye(1, len(manufactured))[0])))
        if error > 1e-10:
            raise ValueError(f"Unresolved projection quadrature: manufactured SH error {error}.")
        moments *= normalization[:, None, None]
        for phase, order in enumerate((m, -m)):
            keep = phases == order
            q[keep] = (degrees * (degrees + 1) / (2 * degrees + 1))[:, None] * moments[:, phase]
    continuation = SHBasis(1024, m)
    nn = np.asarray(continuation.n)
    image = (nn**2 / (2 * nn + 1) * (a / R) ** (2 * nn + 1))[:, None] * (data["Pu"] @ xd[:U])
    image -= (nn * (a / R) ** (nn - 1))[:, None] * (data["Pv"] @ xd[-V:])
    q[n <= 1024] += image
    if extension is not None:
        cusp, _ = equatorial_quadratic_traces(basis, 192, m)
        extra_rate = extension["extra_rate"].reshape(2, -1)
        q -= (n * (a / R) ** (n - 1))[:, None] * (cusp @ extra_rate)
    print("Regional normal method:", "Newton" if args.regional_newton else "SH", error, flush=True)
    with np.load(table) as saved:
        table_basis = SHBasis(int(saved["degree"]), m)
        if not np.array_equal(saved["current_indices"], jids[: len(saved["current_indices"])]):
            raise ValueError("Current columns must be the same native Fourier sector.")
        volume = saved["tangential"][:, table_basis.n <= basis.max_degree]
        p = current_boundary_potential(
            currents,
            basis,
            volume,
            quadrature_order=int(saved["source_order"]),
            grazing_orders=grazing,
        )
        count = volume.shape[-1]
        columns = np.r_[np.arange(count), count + jids[count:] - currents.coefficient_count]
        p = p[..., columns]
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    q += normal(p @ xd[U : U + J])[0]
    del p, volume
    centres = np.array([np.arcsin(np.sqrt(a / R)), np.pi - np.arcsin(np.sqrt(a / R))])
    phase_indices = [list(currents.orders).index(order) for order in (m, -m)]
    jump_values = trace_jumps[:, phase_indices][:, :, uids] @ xd[:U]
    if args.analytic_lines:
        # S has eigenvalue 1/(2n+1); the delta's SH coefficient is
        # (2n+1)*P_nm(mu_h)/4 for each nonzero real Fourier phase.
        # Remove those coefficients before adding the full ring field.
        # No new state, fitted amplitude or residual correction.
        L = np.asarray(basis.legendre(centres))[:, legendre_orders == m]
        for phase, order in enumerate((m, -m)):
            line = L.T @ (-np.sin(centres)[:, None] * jump_values[:, phase]) / 4
            q[phases == order] -= line
    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        lift_degree=args.lift_degree,
        quadratic_upper_extension=None
        if args.upper_extension is None
        else str(args.upper_extension),
        normal_degrees=args.normal_degrees,
        projection_order=args.projection_order,
        manufactured_SH_projection_error=error,
        analytic_normal_lines=args.analytic_lines,
        regional_normal_method=args.regional_newton or "harmonic",
        newton_relative_tolerance=args.newton_tolerance if args.regional_newton else None,
        quadrature_coordinate=args.quadrature_coordinate,
        samples=samples,
        axes=[
            "test",
            "time",
            "unmatched_reference/unmatched_response/matched_reference/matched_response"
            if extension is None
            else "reference/response",
        ],
        sources=[],
        checks=[],
    )
    for path in (
        args.history,
        source,
        table,
        *extra_sources,
        Path(__file__),
        Path(__file__).with_name("check_boundary_lifting.py"),
        Path(__file__).with_name("check_regional_traces.py"),
        Path(__file__).with_name("check_normal_trace.py"),
    ):
        with path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    for width in args.band_half_widths:
        for order in args.electric_orders:
            probes = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=m,
                quadrature_order=order,
                band_half_width_degrees=width,
                coordinate=args.quadrature_coordinate,
            )
            th = np.deg2rad(probes.theta)
            centre, band = np.arcsin(np.sqrt(a / R)), np.deg2rad(width)
            keep = np.minimum(abs(th - centre), abs(th - (np.pi - centre))) < band
            probes = SphericalGrid(
                theta=probes.theta[keep],
                phi=probes.phi[keep],
                area_weights=probes.area_weights[keep],
            )
            # Longitude is analytic in this Fourier pair. Evaluate
            # Legendre functions once per latitude, not per longitude.
            latitudes, latitude_index = np.unique(probes.theta, return_inverse=True)
            amplitudes = np.empty((2, latitudes.size, xd.shape[1], len(args.normal_degrees)))
            for start in range(0, latitudes.size, 256):
                part = slice(start, start + 256)
                L = np.asarray(basis.legendre(np.deg2rad(latitudes[part])))[
                    :, legendre_orders == m
                ]
                for index, degree in enumerate(args.normal_degrees):
                    nc = degree - m + 1
                    for phase, fourier_order in enumerate((m, -m)):
                        amplitudes[phase, part, :, index] = (
                            L[:, :nc] @ q[(phases == fourier_order) & (n <= degree)]
                        )
            angle = m * np.deg2rad(probes.phi)
            normal_values = (
                amplitudes[0, latitude_index] * np.cos(angle)[:, None, None]
                + amplitudes[1, latitude_index] * np.sin(angle)[:, None, None]
            )
            electric = []
            for start in range(0, probes.size, 128):
                points = SphericalGrid(
                    theta=probes.theta[start : start + 128], phi=probes.phi[start : start + 128]
                )
                theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
                rho = np.ones(points.size)
                B = np.concatenate(
                    (
                        currents.toroidal_field_operator(
                            points, a, quadrature_order=256
                        ).to_array(),
                        _junction_toroidal_field(currents.orders, theta, phi, rho, R / a),
                        grazing_toroidal_field(grazing, theta, phi, rho, R / a),
                    ),
                    axis=-1,
                )[..., jids]
                trace = B[1:] @ x[U : U + J] - gradient(points)[..., uids] @ x[:U]
                K = np.stack((-trace[1], trace[0])) / MU0
                ep, eh = np.array(
                    [
                        conductance_to_resistance(*meta["sheet_conductance_S"][name])
                        for name in ("reference", "response")
                    ]
                ).T
                E = sheet_electric_field(
                    points, K, M, np.tile(ep, x.shape[1] // 2), np.tile(eh, x.shape[1] // 2)
                )
                E[..., 1::2] /= (1 + s["conductance_contrast"][0] * np.cos(theta))[:, None]
                electric.append(E)
            electric = np.concatenate(electric, axis=1)
            if args.analytic_lines:
                normal_values += normal_ring_trace(probes, centres, jump_values, m)[..., None]
            newton_error = None
            regional_flux = 0
            if args.regional_newton:
                regional_field, estimates = regional_newton_trace(
                    regional_rate,
                    probes,
                    128,
                    m,
                    inner_radius=a,
                    outer_radius=R,
                    cap_degree=64,
                    relative_tolerance=args.newton_tolerance,
                    quantity="vector_potential"
                    if args.regional_newton == "circulation"
                    else "normal",
                    cap_coordinates=s["cap_coordinates"],
                    closed_coordinates=s["closed_coordinates"],
                )
                if args.regional_newton == "circulation":
                    # curl_Omega(A/a) = Br, so the weak normal rate is
                    # the curl integral of a*d(A/a)/dt. No electric
                    # boundary equation supplies this magnetic field.
                    _, regional_flux, _, _ = footprint_weak_faraday(
                        probes,
                        np.zeros_like(normal_values[..., 0]),
                        a * regional_field,
                        inner_radius=a,
                        outer_radius=R,
                        max_order=m,
                        band_half_width_degrees=width,
                    )
                else:
                    normal_values += regional_field[..., None]
                newton_error = float(np.max(np.sum(estimates, axis=-1)))
            for index, degree in enumerate(args.normal_degrees):
                names, residual, rate, curl = footprint_weak_faraday(
                    probes,
                    normal_values[..., index],
                    electric,
                    inner_radius=a,
                    outer_radius=R,
                    max_order=m,
                    band_half_width_degrees=width,
                )
                rate, residual = rate + regional_flux, residual + regional_flux
                ids = [i for i, name in enumerate(names) if name.endswith(str(m))]
                residual, rate, curl = (
                    v[ids].reshape((4,) + shape) for v in (residual, rate, curl)
                )
                row = dict(
                    half_width_degrees=width,
                    electric_order=order,
                    normal_degree=degree,
                    residual_T_s=residual.tolist(),
                    normal_T_s=rate.tolist(),
                    curl_T_s=curl.tolist(),
                    maximum_residual_T_s=abs(residual).max(axis=(0, 1)).tolist(),
                    maximum_newton_quadrature_estimate_T_s=newton_error,
                )
                report["checks"].append(row)
                print(width, order, degree, row["maximum_residual_T_s"], flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), harmonic_normal_rate_coefficients=q)


if __name__ == "__main__":
    main()
