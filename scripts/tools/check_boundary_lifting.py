"""Test boundary-potential lifting in the native m=6 problem.

For the zero-normal current field b_J=T+grad_Omega(p_J), write the
independent magnetic traces as u=u_tilde+p_J(a), v=v_tilde+p_J(R).
The sheet current and upper traction then contain T-grad(u_tilde)
and T-grad(v_tilde), respectively. This is an exact continuum change
of variables, but a DIFFERENT finite trial space. It is not smoothing,
a fitted cancellation, an extra state, or a validated dynamic history.

At equilibrium the magnetic energy does not enter W*x+f=0. This lets
us test the hypothesized boundary cancellation problem BEFORE adding
the lifting's potential-current cross terms to a dynamic energy Gram.
The old energy factor below only conditions the linear algebra; it is
not used as the lifted model's magnetic energy. Optional lift-degree
re-solves assemble all potential/current energy cross terms; their
first normal-Faraday diagnostic shares the energy cutoff and does not
qualify an independent field tail. No singular-value
truncation, extra dissipation, or modified physical load is applied.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, get_array_module
from scipy.linalg import cholesky, qr, solve, solve_triangular
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import longitude_components, potential_trace_operators
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import (
    footprint_test_grid,
    footprint_weak_faraday,
    sheet_electric_field,
)
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gap import evolve_gap_history


def lifted_history_samples(history, degree, *, both_rate_limits):
    """Read the lifted study and reconstruct its exact rate clock.

    The saved state ordering is (u_tilde, current, v_tilde). Columns
    retain the unmatched reference/response, then their matched-domain
    controls. Reconstruct forcing in the energy coordinates of each
    re-solve; no time differencing determines magnetic rates.
    Return geometry, sample labels, states, rates and the input paths.
    This reads an experimental checkpoint, not a Simulation result.
    """
    root = Path("docs/validation")
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    sources = [Path(history), geometry]
    with np.load(geometry) as saved:
        data = dict(saved)
    with np.load(history) as saved:
        x, xd = (saved[f"L{degree}/" + name] for name in ("state", "rate"))
        energy = saved[f"L{degree}/H"]
    samples = [
        dict(history_index=i, time_seconds=float(t), rate_side="saved")
        for i, t in enumerate(data["times"])
    ]
    if both_rate_limits:
        work = root / "mage_boundary_lifting_dynamic_2026-10-08.npz"
        metric = root / "mage_radial_energy_P512_2026-10-08.npz"
        interface = root / "mage_interface_domain_audit_2026-10-08.npz"
        sources += [work, metric, interface]
        with np.load(work) as saved:
            forcing = saved["Q1024/forcing_anchor"]
        with np.load(metric) as saved:
            L = cholesky(saved["Q12/H"], lower=True)
        with np.load(interface) as saved:
            constraints = saved["jump_operator_V_m"].reshape(2, 4, len(L))
        G = solve_triangular(L, energy, lower=True)
        G = solve_triangular(L, G.T, lower=True).T
        scale = cholesky(G, lower=True)
        drive = solve_triangular(scale, forcing, lower=True)
        maps = []
        for matched in (False, True):
            for load in range(2):
                f = drive
                if matched:
                    C = solve_triangular(L, constraints[load].T, lower=True)
                    C = solve_triangular(scale, C, lower=True)
                    Q, _ = qr(C, mode="economic")
                    f = f - Q @ (Q.T @ f)
                maps.append(
                    solve_triangular(L.T, solve_triangular(scale.T, f, lower=False), lower=False)
                )
        columns, derivatives = [], []
        for offset in (0, 2):
            checkpoint = {
                "times": data["times"],
                "input/time_seconds": data["input/time_seconds"],
                "forcing": np.stack(maps[offset : offset + 2], -1),
            }
            for j, name in enumerate(("reference", "response")):
                checkpoint[name] = x[..., offset + j]
                checkpoint[name + "_rate"] = xd[..., offset + j]
            samples, values, rates = history_samples(checkpoint, "")
            columns.append(values)
            derivatives.append(rates)
        x, xd = np.concatenate(columns, -1), np.concatenate(derivatives, -1)
    return data, samples, x, xd, sources


def upper_history_extension(path, history, samples, *, degree):
    """Read an upper-space re-solve on the same two-sided input clock.

    Return the original-coordinate states/rates and the appended
    potential coordinates. Reject the earlier phase-error prototype;
    its current-coordinate signs cannot be read as potential phases.
    """
    with np.load(path) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        if not metadata["completed"] or metadata["samples"] != samples:
            raise ValueError("Use a completed extension of the same two-sided clock.")
        if Path(metadata["original_history"]).resolve() != Path(history).resolve():
            raise ValueError("The extension belongs to a different lifted history.")
        if metadata["quadratic_cusp"] and (
            metadata.get("quadratic_phase_convention") != "canonical-cosine-sine"
        ):
            raise ValueError("Re-solve with canonical cosine/sine cusp coordinates.")
        prefix = f"D{degree}/"
        return (
            saved[prefix + "base_state"],
            saved[prefix + "base_rate"],
            {
                name: saved[prefix + name]
                for name in ("extra_state", "extra_rate", "extra_degree", "extra_order")
            },
        )


def prepare_lifted_potential_field(
    free_lower_field, basis, lower_trace, upper_trace, current_trace, *, inner_radius, outer_radius
):
    """Compose the potential part of the lifted magnetic reconstruction.

    Traces are magnetic potentials in tesla, not electric voltages.
    lower_trace and upper_trace are SH coefficients of u_tilde and
    v_tilde; current_trace contains BOTH p_I*j and p_M*j, shaped
    (2,Nsh,...). Trailing field/history axes must agree. The caller
    supplies free_lower_field(grid,radii), returning the actual free
    regional sheet field and its quadrature error, without replacing
    its near-sheet limit by truncated harmonics.

    Add the smooth regular image completing the finite upper boundary,
    then the harmonic field of both current-potential lifts. The
    zero-normal current field must be added separately. This neither
    changes the state nor enforces an electric or Faraday equation.
    It works for states, rates and integrated changes by linearity.
    The returned error covers only the direct lower integral, not SH
    truncation or current-field quadrature. Refine those independently.
    """
    a, R = inner_radius, outer_radius
    xp = get_array_module(lower_trace, upper_trace, current_trace)
    if not (0 < a < R < np.inf) or not basis.omits_constant_mode():
        raise ValueError("Use increasing positive radii and mean-free harmonics.")
    n = xp.asarray(basis.n)
    trailing = (1,) * (lower_trace.ndim - 1)
    # For u=[V]_I/a and v=V_M/R, the finite-gap harmonic potential is
    # V=-R*regular*(r/R)^n - a*irregular*(a/r)^(n+1).
    # The direct lower field already supplies u_tilde's free branch;
    # only the lower current lift needs that extra irregular term.
    weight = (n / (2 * n + 1)).reshape((-1,) + trailing)
    image = weight * ((a / R) ** (n + 2)).reshape((-1,) + trailing)
    regular = image * (lower_trace + current_trace[0]) - upper_trace - current_trace[1]
    irregular = -weight * current_trace[0]
    # Exact zero columns need no harmonic evaluation. This CPU index
    # selection is setup only; no small-coefficient cutoff is applied.
    active = xp.any((regular != 0) | (irregular != 0), axis=tuple(range(1, regular.ndim)))
    indices = np.flatnonzero(np.asarray(active))
    n, regular, irregular = n[indices], regular[indices], irregular[indices]

    def field(grid, radii):
        free, error = free_lower_field(grid, radii)
        r = xp.broadcast_to(xp.asarray(radii), (grid.size,))
        outward, inward = (r[:, None] / R) ** (n - 1), (a / r[:, None]) ** (n + 2)
        Y = basis.scalar_evaluation_array(grid, persist=False, coefficient_indices=indices)
        G = xp.stack(
            [
                basis.scalar_evaluation_array(
                    grid, gradient_component=component, persist=False, coefficient_indices=indices
                )
                for component in ("theta", "phi")
            ]
        )
        harmonic = xp.concatenate(
            (
                (
                    xp.einsum("pn,n...->p...", outward * n * Y, regular)
                    - xp.einsum("pn,n...->p...", inward * (n + 1) * Y, irregular)
                )[None],
                xp.einsum("cpn,n...->cp...", outward[None] * G, regular)
                + xp.einsum("cpn,n...->cp...", inward[None] * G, irregular),
            ),
            axis=0,
        )
        return free + harmonic, error

    return field


def lifted_magnetic_energy(energy, lower, upper, current_potential, potential_energy):
    """Retain every mixed term when u=u_tilde+p_I*j, v=v_tilde+p_M*j.

    energy is the original (u,j,v) Gram: its zero-normal current fields
    are volume-orthogonal to the potential fields. lower and upper
    map the two trace spaces into the same SH basis as current_potential
    (2,Nsh,Ncurrent). potential_energy acts on (2,Nsh) coefficients.
    Its truncation must be independently refined, including the cross
    terms; a positive result alone does not qualify that approximation.
    """
    U, V = lower.shape[1], upper.shape[1]
    image = potential_energy(current_potential)
    result = np.array(energy, copy=True)
    result[:U, U:-V] = lower.T @ image[0]
    result[-V:, U:-V] = upper.T @ image[1]
    result[U:-V, :U] = result[:U, U:-V].T
    result[U:-V, -V:] = result[-V:, U:-V].T
    result[U:-V, U:-V] += np.einsum("cni,cnj->ij", current_potential, image)
    return result


def main():
    """Reassemble boundary work and independently test steady curl."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boundary-orders", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--lift-degrees", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    root = Path("docs/validation")
    source = root / "mage_corrected_sector6_2026-10-07.npz"
    history = root / "mage_radial_energy_P512_2026-10-08.npz"
    interface = root / "mage_interface_domain_audit_2026-10-08.npz"
    with np.load(source) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    with np.load(history) as saved:
        energy = saved["Q12/H"]
        factor = cholesky(energy, lower=True)
    with np.load(interface) as saved:
        jump = saved["jump_operator_V_m"].reshape(2, 4, len(factor))
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = 6
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    grazing = np.r_[np.arange(m + 1), -np.arange(1, m + 1)]
    U, V = data["Pu"].shape[1], data["Pv"].shape[1]
    J, size = len(data["current_indices"]), len(factor)
    uids, jids = data["inner_indices"], data["current_indices"]
    all_labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), grazing, equatorial=True, signed=True
    )
    labels = all_labels[data["selected"]]
    nv = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(all_labels) - nv)
    _, grad_u, _, _, _ = regional_potential_traces(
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
    _, grad_v, _ = equatorial_potential_traces(
        SHBasis(1024, m), 192, outer_radius=R, energy_degree=1024
    )
    reference = dict(
        basis=SHBasis(meta["input_degree"], meta["input_order"]),
        voltage=data["input/voltage_coefficients"],
        magnetic={"linear": data["input/tangential_magnetic_coefficients/linear"]},
    )
    resistances = [
        conductance_to_resistance(*meta["sheet_conductance_S"][name])
        for name in ("reference", "response")
    ]

    def toroidal(points, radius):
        theta, phi = np.deg2rad(points.theta), np.deg2rad(points.phi)
        rho = np.full(points.size, radius / a)
        return np.concatenate(
            (
                currents.toroidal_field_operator(points, radius, quadrature_order=256).to_array(),
                _junction_toroidal_field(currents.orders, theta, phi, rho, R / a),
                grazing_toroidal_field(grazing, theta, phi, rho, R / a),
            ),
            axis=-1,
        )[..., jids]

    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        scope="Own-equilibrium reference and response, m=6 only; no dynamic acceptance.",
        sources=[],
        cases=[],
    )
    for path in (source, history, interface, Path(__file__)):
        with path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    arrays = {}
    for order in args.boundary_orders:
        work = np.zeros((2, size, size))
        forcing = np.zeros((size, data["input/time_seconds"].size))
        grid = dipole_boundary_grid(currents, order, 1, closed_coordinate="sine")
        for radius in (a, R):
            active = np.arange(U + J) if radius == a else np.arange(U, size)
            for start in range(0, grid.size, 128):
                part = slice(start, start + 128)
                points = SphericalGrid(theta=grid.theta[part], phi=0)
                B = toroidal(points, radius)
                theta = np.deg2rad(points.theta)
                direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
                weights = radius**2 * np.asarray(grid.area_weights[part])
                if radius == a:
                    G = grad_u(points)[..., uids]
                    K = (
                        np.concatenate((np.stack((G[1], -G[0])), np.stack((-B[2], B[1]))), -1)
                        / MU0
                    )
                    direction *= np.sign(M) / np.linalg.norm(direction, axis=0)
                    tensors = [
                        np.asarray(perpendicular_resistance_tensor(*v, direction))[1:, 1:]
                        for v in resistances
                    ]
                    tensors[1] /= 1 + settings["conductance_contrast"][0] * np.cos(theta)
                else:
                    G = grad_v(points)[..., vids]
                    K = (
                        np.concatenate(
                            (
                                np.stack((np.zeros_like(B[0]), B[2], -B[1])),
                                np.stack((np.zeros_like(G[0]), -G[1], G[0])),
                            ),
                            -1,
                        )
                        / MU0
                    )
                    Z = alfven_impedance_operator(
                        M / R**3 * direction,
                        native["load_mass_density_kg_m3"],
                        np.broadcast_to([[1.0], [0.0], [0.0]], direction.shape),
                        boris_speed=native["boris_speed_m_s"],
                    )
                _, cosine, sine = longitude_components(K, labels[active])
                amplitudes = []
                for values in (cosine[m], sine[m]):
                    full = np.zeros(values.shape[:-1] + (size,))
                    full[..., active] = values
                    amplitudes.append(
                        solve_triangular(factor, full.reshape(-1, size).T, lower=True).T.reshape(
                            full.shape
                        )
                    )
                C, S = amplitudes
                for load in range(2):
                    EC, ES = (
                        (np.einsum("cdp,dpj->cpj", tensors[load], v) for v in (C, S))
                        if radius == a
                        else (Z(C), Z(S))
                    )
                    work[load] -= 0.5 * (
                        np.einsum("cpi,cpj,p->ij", C, EC, weights, optimize=True)
                        + np.einsum("cpi,cpj,p->ij", S, ES, weights, optimize=True)
                    )
                if radius == R:
                    phi = 2 * np.pi * np.arange(2 * m + 1) / (2 * m + 1)
                    samples = SphericalGrid(
                        theta=np.repeat(points.theta, phi.size),
                        phi=np.tile(np.rad2deg(phi), points.size),
                    )
                    e, b = reference_fields(reference, samples, R, "linear")
                    e, b = (v.reshape(3, points.size, phi.size, -1) for v in (e, b))
                    incoming = e - Z(np.stack((np.zeros_like(b[0]), b[2], -b[1])) / MU0)
                    cos = np.mean(incoming * np.cos(m * phi)[None, None, :, None], axis=2)
                    sin = np.mean(incoming * np.sin(m * phi)[None, None, :, None], axis=2)
                    forcing -= np.einsum("cpi,cpt,p->it", C, cos, weights) + np.einsum(
                        "cpi,cpt,p->it", S, sin, weights
                    )
            print("Assembled", order, radius, perf_counter() - started, flush=True)
        states, case = [], dict(boundary_order=order, equilibria=[], checks=[])
        for matched in (False, True):
            for load in range(2):
                if matched:
                    constraint = solve_triangular(factor, jump[load].T, lower=True).T
                    Q, _ = qr(constraint.T, mode="full")
                    N = Q[:, 4:]
                    z = N @ solve(N.T @ work[load] @ N, -N.T @ forcing[:, 0])
                else:
                    z = solve(work[load], -forcing[:, 0])
                state = solve_triangular(factor.T, z, lower=False)
                states.append(state)
                residual = work[load] @ z + forcing[:, 0]
                case["equilibria"].append(
                    dict(
                        matched=matched,
                        load=["reference", "response"][load],
                        maximum_jump_nV_m=float(
                            1e9 * np.linalg.norm((jump[load] @ state).reshape(2, 2), axis=1).max()
                        ),
                        weak_reaction_fraction=float(
                            np.linalg.norm(residual) / np.linalg.norm(forcing[:, 0])
                        ),
                    )
                )
        states = np.stack(states, -1)
        arrays[f"Q{order}/state"] = states
        arrays[f"Q{order}/work_anchor"] = work
        arrays[f"Q{order}/forcing_anchor"] = forcing
        for width in (2.0, 0.1, 0.005, 0.00025, 0.0000125):
            for quadrature in (64, 128):
                probes = footprint_test_grid(
                    inner_radius=a,
                    outer_radius=R,
                    longitude_order=m,
                    quadrature_order=quadrature,
                    band_half_width_degrees=width,
                )
                th = np.deg2rad(probes.theta)
                centre, band = np.arcsin(np.sqrt(a / R)), np.deg2rad(width)
                keep = np.minimum(abs(th - centre), abs(th - (np.pi - centre))) < band
                probes = SphericalGrid(
                    theta=probes.theta[keep],
                    phi=probes.phi[keep],
                    area_weights=probes.area_weights[keep],
                )
                fields = []
                for start in range(0, probes.size, 128):
                    points = SphericalGrid(
                        theta=probes.theta[start : start + 128],
                        phi=probes.phi[start : start + 128],
                    )
                    trace = (
                        toroidal(points, a)[1:] @ states[U : U + J]
                        - grad_u(points)[..., uids] @ states[:U]
                    )
                    K = np.stack((-trace[1], trace[0])) / MU0
                    ep, eh = np.array(resistances).T
                    E = sheet_electric_field(points, K, M, np.tile(ep, 2), np.tile(eh, 2))
                    E[..., 1::2] /= (
                        1 + settings["conductance_contrast"][0] * np.cos(np.deg2rad(points.theta))
                    )[:, None]
                    fields.append(E)
                electric = np.concatenate(fields, axis=1)
                names, residual, _, _ = footprint_weak_faraday(
                    probes,
                    np.zeros((probes.size, 4)),
                    electric,
                    inner_radius=a,
                    outer_radius=R,
                    max_order=m,
                    band_half_width_degrees=width,
                )
                selected = [i for i, n in enumerate(names) if n.endswith(str(m))]
                row = dict(
                    half_width_degrees=width,
                    quadrature_order=quadrature,
                    maximum_residual_T_s=abs(residual[selected]).max(axis=0).tolist(),
                    maximum_electric_V_m=abs(electric).max(axis=(0, 1)).tolist(),
                )
                case["checks"].append(row)
                print(order, row, flush=True)
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    if args.lift_degrees:
        table_path = Path(
            "simulation/validation-gap-2026-10-07/current32-sector6-boundary1024-G192.npz"
        )
        with np.load(table_path) as saved:
            basis = SHBasis(int(saved["degree"]), m)
            if not all(1 <= degree <= basis.max_degree for degree in args.lift_degrees):
                parser.error("Lift degrees must fit in the explicitly selected boundary table.")
            volume = np.zeros((2, basis.coefficient_count, currents.coefficient_count))
            volume[..., saved["current_indices"]] = saved["tangential"]
            potential = current_boundary_potential(
                currents,
                basis,
                volume,
                quadrature_order=int(saved["source_order"]),
                grazing_orders=grazing,
            )[..., jids]
        del volume
        with table_path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(table_path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
        report["dynamic"] = dict(
            scope="Lifted energy and state re-solves; all mixed terms retained through the named cutoff. No inherited dynamic or volume passes.",
            state_axes=[
                "coordinate",
                "time",
                "unmatched_reference/unmatched_response/matched_reference/matched_response",
            ],
            times_seconds=data["times"].tolist(),
            cases=[],
        )
        times, inputs = data["times"], data["input/time_seconds"]
        intervals = np.minimum(np.searchsorted(inputs, times, side="right") - 1, len(inputs) - 2)
        # Include all original outputs; no time differencing of B.
        for degree in args.lift_degrees:
            keep = basis.n <= degree
            reduced_basis = SHBasis(degree, m)
            normal, potential_energy = potential_trace_operators(
                reduced_basis, inner_radius=a, outer_radius=R
            )
            H = lifted_magnetic_energy(
                energy, data["Pu"][keep], data["Pv"][keep], potential[:, keep], potential_energy
            )
            G = solve_triangular(factor, H, lower=True)
            G = solve_triangular(factor, G.T, lower=True).T
            scale = cholesky(G, lower=True)
            drive = solve_triangular(scale, forcing, lower=True)
            all_states, all_rates, all_reactions = [], [], []
            for matched in (False, True):
                for load in range(2):
                    A = solve_triangular(scale, work[load], lower=True)
                    A = solve_triangular(scale, A.T, lower=True).T
                    f = drive
                    if matched:
                        C = solve_triangular(factor, jump[load].T, lower=True)
                        C = solve_triangular(scale, C, lower=True).T
                        Q, _ = qr(C.T, mode="full")
                        N = Q[:, 4:]
                        A, f = N.T @ A @ N, N.T @ f
                    z = evolve_gap_history(as_linear_map(A), inputs, f, solve(A, -f[:, 0]), times)
                    rate = A @ z + f[:, intervals]
                    if matched:
                        z, rate = N @ z, N @ rate
                    w = solve_triangular(scale.T, z, lower=False)
                    wd = solve_triangular(scale.T, rate, lower=False)
                    x = solve_triangular(factor.T, w, lower=False)
                    xd = solve_triangular(factor.T, wd, lower=False)
                    all_states.append(x)
                    all_rates.append(xd)
                    all_reactions.append(
                        float(
                            np.linalg.norm(
                                G @ wd - work[load] @ w - forcing[:, intervals], axis=0
                            ).max()
                            / np.linalg.norm(forcing, axis=0).max()
                        )
                    )
            states, rates = np.stack(all_states, -1), np.stack(all_rates, -1)
            arrays[f"L{degree}/H"], arrays[f"L{degree}/state"], arrays[f"L{degree}/rate"] = (
                H,
                states,
                rates,
            )
            arrays[f"L{degree}/current_potential"] = potential[:, keep]
            case = dict(
                lift_degree=degree, maximum_weak_reaction_fraction=all_reactions, checks=[]
            )
            # The first dynamic diagnostic deliberately uses the SAME
            # SH cutoff for qdot and the lifted energy. This is a
            # preliminary check, not independent tail acceptance.
            x = states.reshape(size, -1)
            xd = rates.reshape(size, -1)
            potentials = (
                np.stack((data["Pu"][keep] @ xd[:U], data["Pv"][keep] @ xd[-V:]))
                + potential[:, keep] @ xd[U : U + J]
            )
            qdot = normal(potentials)[0]
            for width in (2.0, 0.1, 0.005, 0.00025, 0.0000125):
                probes = footprint_test_grid(
                    inner_radius=a,
                    outer_radius=R,
                    longitude_order=m,
                    quadrature_order=128,
                    band_half_width_degrees=width,
                )
                th = np.deg2rad(probes.theta)
                centre, band = np.arcsin(np.sqrt(a / R)), np.deg2rad(width)
                keep_points = np.minimum(abs(th - centre), abs(th - (np.pi - centre))) < band
                probes = SphericalGrid(
                    theta=probes.theta[keep_points],
                    phi=probes.phi[keep_points],
                    area_weights=probes.area_weights[keep_points],
                )
                fields, normals = [], []
                for start in range(0, probes.size, 128):
                    points = SphericalGrid(
                        theta=probes.theta[start : start + 128],
                        phi=probes.phi[start : start + 128],
                    )
                    trace = (
                        toroidal(points, a)[1:] @ x[U : U + J] - grad_u(points)[..., uids] @ x[:U]
                    )
                    K = np.stack((-trace[1], trace[0])) / MU0
                    ep, eh = np.array(resistances).T
                    E = sheet_electric_field(
                        points, K, M, np.tile(ep, x.shape[1] // 2), np.tile(eh, x.shape[1] // 2)
                    )
                    E[..., 1::2] /= (
                        1 + settings["conductance_contrast"][0] * np.cos(np.deg2rad(points.theta))
                    )[:, None]
                    fields.append(E)
                    normals.append(
                        reduced_basis.scalar_evaluation_operator(points, persist=False)(qdot)
                    )
                electric = np.concatenate(fields, axis=1)
                normal_values = np.concatenate(normals, axis=0)
                names, residual, normal_part, curl_part = footprint_weak_faraday(
                    probes,
                    normal_values,
                    electric,
                    inner_radius=a,
                    outer_radius=R,
                    max_order=m,
                    band_half_width_degrees=width,
                )
                ids = [i for i, n in enumerate(names) if n.endswith(str(m))]
                residual, normal_part, curl_part = (
                    v[ids].reshape(4, len(times), 4) for v in (residual, normal_part, curl_part)
                )
                row = dict(
                    half_width_degrees=width,
                    residual_T_s=residual.tolist(),
                    normal_T_s=normal_part.tolist(),
                    curl_T_s=curl_part.tolist(),
                    maximum_residual_T_s=abs(residual).max(axis=(0, 1)).tolist(),
                )
                case["checks"].append(row)
                print("Dynamic", degree, width, row["maximum_residual_T_s"], flush=True)
            report["dynamic"]["cases"].append(case)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
