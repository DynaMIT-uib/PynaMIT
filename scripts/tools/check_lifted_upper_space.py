"""Enlarge only the lifted history's evolving upper potential space.

Append ordinary m=6 harmonics above degree 192. The original equatorial
tails keep their physical definitions; no state, tail, or old coupling
is deleted. Assemble the new magnetic-energy and boundary-work cross
terms explicitly, then re-solve both total loads from their own steady
states under the unchanged incoming history. This is a trial-space
refinement, not a field-evaluation correction or a new boundary law.
The --quadratic-cusp experiment also retains the two real
phases of the lifted variable's analytic grazing cusp. Their amplitudes
are independent states. Degree -1 in that checkpoint labels this
nonharmonic profile, not a spherical harmonic of negative degree.
Use --degrees 192 for the cusp alone, or increasing degrees above 192
to refine harmonics while keeping that same cusp. Neither singular
profile is redefined when the harmonic space is enlarged.
--save-system retains the physical energy factor and energy-coordinate
generator/drive for exact nested Galerkin re-solves, not row truncation
of the physical ODE generator.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import longitude_components, potential_trace_operators
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.workflows.mage.gap import evolve_gap_history


def main():
    """Retain every old coordinate and add explicit upper harmonics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, nargs="+", default=[256, 384])
    parser.add_argument("--boundary-order", type=int, default=1024)
    parser.add_argument("--quadratic-cusp", action="store_true")
    parser.add_argument("--cusp-energy-degree", type=int, default=5120)
    parser.add_argument("--save-system", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    if (
        np.any(np.diff(args.degrees) <= 0)
        or min(args.degrees) < (192 if args.quadratic_cusp else 193)
        or max(args.degrees) > 1024
    ):
        parser.error(
            "Use increasing upper degrees through 1024, starting at or above 192 with the cusp."
        )
    if args.quadratic_cusp and not 1024 <= args.cusp_energy_degree <= 5120:
        parser.error("Use a cusp energy cutoff in 1024..5120.")
    started = perf_counter()
    root = Path("docs/validation")
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    work_path = root / "mage_boundary_lifting_dynamic_2026-10-08.npz"
    metric = root / "mage_radial_energy_P512_2026-10-08.npz"
    table_path = Path(
        "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
    )
    with np.load(geometry) as saved:
        data = dict(saved)
    with np.load(history) as saved:
        H = saved["L5120/H"]
    with np.load(metric) as saved:
        L = cholesky(saved["Q12/H"], lower=True)
    with np.load(work_path) as saved:
        work, forcing = saved["Q1024/work_anchor"], saved["Q1024/forcing_anchor"]
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    native = meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = 6
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    U, V = data["Pu"].shape[1], data["Pv"].shape[1]
    jids = data["current_indices"]
    J, size = len(jids), len(H)
    all_labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), currents.orders, equatorial=True, signed=True
    )
    labels = all_labels[data["selected"]]
    nv = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(all_labels) - nv)
    _, gradient, _ = equatorial_potential_traces(
        SHBasis(1024, m), 192, outer_radius=R, energy_degree=1024, columns=vids
    )
    basis = SHBasis(args.cusp_energy_degree if args.quadratic_cusp else max(args.degrees), m)
    phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    extra = np.flatnonzero((basis.n > 192) & (basis.n <= max(args.degrees)) & (abs(phases) == m))
    n, signed = np.asarray(basis.n)[extra], phases[extra]
    normalization = 4 * np.pi / (2 * n + 1)
    weights = R**3 * n * normalization / MU0
    scale = np.sqrt(weights)
    continuation = SHBasis(1024, m)
    phases0 = np.r_[continuation.cosine_order.ravel(), -continuation.sine_order.ravel()]
    rows = [
        np.flatnonzero((continuation.n == ell) & (phases0 == phase))[0]
        for ell, phase in zip(n, signed, strict=True)
    ]
    cross = np.empty((size, len(extra)))
    cross[:U] = data["Pu"][rows].T * (-(a**3) * n * (a / R) ** (n - 1) * normalization / MU0)
    cross[-V:] = data["Pv"][rows].T * weights
    extra_gram = np.eye(len(extra))
    gradient_basis = SHBasis(max(args.degrees), m)
    gradient_phases = np.r_[
        gradient_basis.cosine_order.ravel(), -gradient_basis.sine_order.ravel()
    ]
    harmonic_ids = np.flatnonzero((gradient_basis.n > 192) & (abs(gradient_phases) == m))
    if args.quadratic_cusp:
        # The lift subtracts p_M, whose leading grazing term is
        # sin(theta)^m*h_m(phi)*mu*abs(mu). Allow this shape in v_tilde
        # with independent amplitudes, not fitted current amplitudes.
        cusp, cusp_gradient = equatorial_quadratic_traces(basis, 192, m)
        cusp = np.asarray(cusp)
        degree = np.asarray(basis.n)
        normalization = 4 * np.pi / (2 * degree + 1)
        weights = R**3 * degree * normalization / MU0
        physical_gram = cusp.T @ (weights[:, None] * cusp)
        cusp_scale = np.sqrt(np.diag(physical_gram))
        # Ordinary SH modes are mutually orthogonal, but the fixed
        # degree-192 cusp contains higher harmonics. Retain these cross
        # terms: re-orthogonalizing its shape would change coordinates.
        harmonic_cusp = scale[:, None] * cusp[extra] / cusp_scale
        extra_gram = np.block(
            [
                [extra_gram, harmonic_cusp],
                [harmonic_cusp.T, physical_gram / cusp_scale[:, None] / cusp_scale],
            ]
        )
        cross = np.column_stack((cross, np.empty((size, 2))))
        keep = degree <= 1024
        weight = -(a**3) * degree * (a / R) ** (degree - 1) * normalization / MU0
        cross[:U, -2:] = data["Pu"].T @ ((weight[:, None] * cusp)[keep])
        projected, _, _ = equatorial_potential_traces(
            basis, 192, outer_radius=R, energy_degree=basis.max_degree, columns=vids
        )
        cross[-V:, -2:] = np.asarray(projected).T @ (weights[:, None] * cusp)
        del projected
        scale = np.r_[scale, cusp_scale]
    with np.load(table_path) as table:
        table_basis = SHBasis(int(table["degree"]), m)
        volume = table["tangential"][:, table_basis.n <= basis.max_degree]
        if not np.array_equal(table["current_indices"], jids[: volume.shape[-1]]):
            raise ValueError("Keep the saved current ordering.")
        potential = current_boundary_potential(
            currents,
            basis,
            volume,
            quadrature_order=int(table["source_order"]),
            grazing_orders=currents.orders,
        )
        count = volume.shape[-1]
        columns = np.r_[np.arange(count), count + jids[count:] - currents.coefficient_count]
        normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
        normal_current = np.asarray(normal(potential[..., columns]))[1]
        harmonic_normalization = 4 * np.pi / (2 * n + 1)
        cross[U : U + J, : len(extra)] = normal_current[extra].T * (
            -(R**3) * harmonic_normalization / MU0
        )
        if args.quadratic_cusp:
            cross[U : U + J, -2:] = normal_current.T @ (
                (-(R**3) * normalization / MU0)[:, None] * cusp
            )
    if args.quadratic_cusp:
        n, signed = np.r_[n, -1, -1], np.r_[signed, m, -m]
    extra_count = len(n)
    G = solve_triangular(L, H, lower=True)
    G = solve_triangular(L, G.T, lower=True).T
    cross = solve_triangular(L, cross, lower=True) / scale
    gram = np.block([[G, cross], [cross.T, extra_gram]])
    del volume, potential
    cross_work = np.zeros((size, extra_count))
    extra_work = np.zeros((extra_count, extra_count))
    extra_forcing = np.zeros((extra_count, forcing.shape[1]))
    reference = dict(
        basis=SHBasis(meta["input_degree"], meta["input_order"]),
        voltage=data["input/voltage_coefficients"],
        magnetic={"linear": data["input/tangential_magnetic_coefficients/linear"]},
    )
    grid = dipole_boundary_grid(currents, args.boundary_order, 1, closed_coordinate="sine")
    for first in range(0, grid.size, 128):
        part = slice(first, first + 128)
        points = SphericalGrid(theta=grid.theta[part], phi=0)
        th = np.deg2rad(points.theta)
        B = np.concatenate(
            (
                currents.toroidal_field_operator(points, R, quadrature_order=256).to_array(),
                _junction_toroidal_field(
                    currents.orders, th, np.zeros_like(th), np.full_like(th, R / a), R / a
                ),
                grazing_toroidal_field(
                    currents.orders, th, np.zeros_like(th), np.full_like(th, R / a), R / a
                ),
            ),
            axis=-1,
        )[..., jids]
        old = np.zeros((3, points.size, size))
        old[:, :, U : U + J] = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
        gradient_old = gradient(points)
        old[:, :, -V:] = (
            np.stack((np.zeros_like(gradient_old[0]), -gradient_old[1], gradient_old[0])) / MU0
        )
        grad = np.asarray(gradient_basis.surface_gradient_array(points, persist=False))[
            ..., harmonic_ids
        ]
        if args.quadratic_cusp:
            grad = np.concatenate((grad, np.asarray(cusp_gradient(points))), axis=-1)
        new = np.stack((np.zeros_like(grad[0]), -grad[1], grad[0])) / (MU0 * scale)
        _, C, S = longitude_components(old, labels)
        _, c, s = longitude_components(new, signed)
        C, S = [
            solve_triangular(L, v[m].reshape(-1, size).T, lower=True).T.reshape(old.shape)
            for v in (C, S)
        ]
        c, s = c[m], s[m]
        B0 = M / R**3 * np.stack((2 * np.cos(th), np.sin(th), np.zeros_like(th)))
        Z = alfven_impedance_operator(
            B0,
            native["load_mass_density_kg_m3"],
            np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape),
            boris_speed=native["boris_speed_m_s"],
        )
        area = R**2 * np.asarray(grid.area_weights[part])
        for old_part, new_part in ((C, c), (S, s)):
            E = Z(new_part)
            cross_work -= 0.5 * np.einsum("cpi,cpj,p->ij", old_part, E, area, optimize=True)
            extra_work -= 0.5 * np.einsum("cpi,cpj,p->ij", new_part, E, area, optimize=True)
        phi = 2 * np.pi * np.arange(2 * m + 1) / (2 * m + 1)
        samples = SphericalGrid(
            theta=np.repeat(points.theta, len(phi)), phi=np.tile(np.rad2deg(phi), points.size)
        )
        e, b = reference_fields(reference, samples, R, "linear")
        e, b = (v.reshape(3, points.size, len(phi), -1) for v in (e, b))
        incoming = e - Z(np.stack((np.zeros_like(b[0]), b[2], -b[1])) / MU0)
        cos = np.mean(incoming * np.cos(m * phi)[None, None, :, None], axis=2)
        sin = np.mean(incoming * np.sin(m * phi)[None, None, :, None], axis=2)
        extra_forcing -= np.einsum("cpi,cpt,p->it", c, cos, area) + np.einsum(
            "cpi,cpt,p->it", s, sin, area
        )
    print("Upper extension assembled", perf_counter() - started, flush=True)
    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        boundary_order=args.boundary_order,
        quadratic_cusp=args.quadratic_cusp,
        quadratic_phase_convention="canonical-cosine-sine" if args.quadratic_cusp else None,
        cusp_energy_degree=args.cusp_energy_degree if args.quadratic_cusp else None,
        saved_system_convention=(
            "H=K K.T; z=K.T x; z_dot=A_energy z+f_energy" if args.save_system else None
        ),
        original_history=str(history),
        sources=[],
        cases=[],
    )
    for path in (
        geometry,
        history,
        work_path,
        metric,
        table_path,
        Path(__file__),
        Path("scripts/tools/check_regional_traces.py"),
    ):
        with path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    times, inputs = data["times"], data["input/time_seconds"]
    arrays = {}
    for degree in args.degrees:
        take = np.flatnonzero(n <= degree)
        ids = np.r_[np.arange(size), size + take]
        metric = gram[np.ix_(ids, ids)]
        factor = cholesky(metric, lower=True)
        F = np.vstack((forcing, extra_forcing[take]))
        drive = solve_triangular(factor, F, lower=True)
        states, rates, physical_forcing, generators = [], [], [], []
        for load in range(2):
            W = np.block(
                [
                    [work[load], cross_work[:, take]],
                    [cross_work[:, take].T, extra_work[np.ix_(take, take)]],
                ]
            )
            A = solve_triangular(factor, W, lower=True)
            A = solve_triangular(factor, A.T, lower=True).T
            generators.append(A)
            z = evolve_gap_history(as_linear_map(A), inputs, drive, solve(A, -drive[:, 0]), times)
            intervals = np.minimum(
                np.searchsorted(inputs, times, side="right") - 1, len(inputs) - 2
            )
            x, xd, f = (
                solve_triangular(factor.T, v, lower=False)
                for v in (z, A @ z + drive[:, intervals], drive)
            )
            for v in (x, xd, f):
                v[:size] = solve_triangular(L.T, v[:size], lower=False)
                v[size:] /= scale[take, None]
            states.append(x)
            rates.append(xd)
            physical_forcing.append(f)
        checkpoint = dict(
            times=times, **{"input/time_seconds": inputs}, forcing=np.stack(physical_forcing, -1)
        )
        for i, name in enumerate(("reference", "response")):
            checkpoint[name], checkpoint[name + "_rate"] = states[i], rates[i]
        samples, values, derivatives = history_samples(checkpoint, "")
        prefix = f"D{degree}/"
        arrays.update(
            {
                prefix + "base_state": values[:size],
                prefix + "base_rate": derivatives[:size],
                prefix + "extra_state": values[size:],
                prefix + "extra_rate": derivatives[size:],
                prefix + "extra_degree": n[take],
                prefix + "extra_order": signed[take],
            }
        )
        if args.save_system:
            # H_physical = D.T gram D, D=diag(L.T,scale).
            # The product of the two lower factors is still a lower
            # factor; no inverse or refactorization changes the solve.
            physical_factor = np.empty_like(factor)
            physical_factor[:size] = L @ factor[:size]
            physical_factor[size:] = scale[take, None] * factor[size:]
            arrays.update(
                {
                    prefix + "energy_factor": physical_factor,
                    prefix + "energy_generators": np.stack(generators),
                    prefix + "energy_forcing": drive,
                    "times": times,
                    "input/time_seconds": inputs,
                }
            )
        report["cases"].append(
            dict(
                upper_degree=degree,
                state_count=len(ids),
                minimum_cholesky_diagonal=float(np.diag(factor).min()),
                elapsed_seconds=perf_counter() - started,
            )
        )
        report["samples"] = samples
        print(report["cases"][-1], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
        )
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )


if __name__ == "__main__":
    main()
