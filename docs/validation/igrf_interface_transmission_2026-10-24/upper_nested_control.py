"""Test missing upper potential directions at fixed currents.

Keep every existing potential column exactly. Add whole-sphere harmonic
gradients and orthogonalize their *sampled work*, not an ill-conditioned
raw coordinate matrix. Reorthogonalization preserves the physical span;
no mode is discarded, regularized or fitted to an observation path.
This isolates approximation error, not a new coupled equilibrium.

Check the correction synthesized from the scalar coefficients against
the stored sample-factor action. Nearly cancelling coordinate maps
can make these differ enough to fake stationarity. Observe the physical
correction, not the noisy factor correction, and report its work change.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from closed_hodge_check import dual_vectors, hodge_fields
from experiments.igrf.boundary_geometry import potential_boundary_modes, upper_potential_traces
from experiments.igrf.boundary_work import upper_work_factor
from kompe import SHBasis
from kompe.constants import MU0
from lower_work_fields import digest
from scipy.linalg import cho_factor, cho_solve, eigvalsh
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot
from steady_ribbon_checks import upper_geometry
from upper_chart_hodge import CHARTS, meridian
from upper_hodge_check import factor_electric, harmonic_hodge
from upper_radial_tests import radial_gradients
from upper_refinement import upper_embedding


def radial_extension(geometry, table, first_degree, degree, longitude):
    """Add complete C1 cap polynomial gradients above the old order."""
    labels = table["labels"]
    _, J = tube_jacobian(geometry["cap"], labels)
    dual, _ = dual_vectors(J[np.arange(len(labels)), :2, table["leg"]])
    columns = []
    for leg in (0, 1):
        for order in range(longitude + 1):
            for sine in range(1 + int(order > 0)):
                G = radial_gradients(labels[:, 0], labels[:, 1], dual, degree, order, sine)
                columns.append(G[..., first_degree - 2 :] * (table["leg"] == leg)[:, None, None])
    return np.concatenate(columns, axis=-1)


def manufactured_potential(geometry, table):
    """Known C1 magnetic potential: 1e-7 mu^2 P_22 F_2 on cap 1."""
    labels = table["labels"]
    _, J = tube_jacobian(geometry["cap"], labels)
    dual, _ = dual_vectors(J[np.arange(len(labels)), :2, table["leg"]])
    G = radial_gradients(labels[:, 0], labels[:, 1], dual, 24, 2, True)[..., -1]
    return 1e-7 * G * (table["leg"] == 1)[:, None]


def main():
    """Test omitted potentials with unchanged currents."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[38, 40, 44])
    parser.add_argument("--refine-interface", action="store_true")
    parser.add_argument("--radial-only", action="store_true")
    parser.add_argument("--longitude", type=int, default=4)
    parser.add_argument("--manufactured", action="store_true")
    parser.add_argument(
        "--rotational-forcing",
        type=int,
        metavar="HODGE_INTERVALS",
        help="Diagnostic identity control: conservative E does no work on a free potential.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    report = json.loads(args.iterate.read_text())
    prep = Path(report["options"]["preparation"])
    factors = Path(report["options"]["upper_work"])
    prepared = json.loads(prep.read_text())
    with np.load(prep.with_suffix(".npz")) as saved:
        trial = {k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")}
    with np.load(args.iterate.with_suffix(".npz")) as saved:
        state = saved["states"][:, 1]
        if args.rotational_forcing:
            electric_hodge = saved[f"upper_hodge_k{args.rotational_forcing}"]
    if args.rotational_forcing and args.manufactured:
        parser.error("Use the physical benchmark for the conservative-work control.")
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    old_degree = int(trial["upper_potential_degree"])
    if args.radial_only and args.refine_interface:
        parser.error("Choose either harmonic/interface or radial refinement.")
    if args.manufactured and (not args.radial_only or args.longitude < 2):
        parser.error("Manufactured control requires radial refinement including order 2.")
    first_radial = int(trial["upper_interface_radial_degree"]) + 2
    if args.radial_only and min(args.degrees) < first_radial:
        parser.error("Add radial degrees strictly above every old power.")
    if not args.radial_only and min(args.degrees) < old_degree:
        parser.error("Retain or enlarge the old harmonic space.")
    rule = json.loads((factors / "inputs.json").read_text())["upper_rule"]
    nv = rule[1]
    if 2 * max(args.degrees) >= nv:
        parser.error("Keep the harmonic space below the longitude Nyquist limit.")
    first = int(trial["upper_interface_start"])
    count = trial["upper_potential_coordinates"].shape[-1]
    potential = np.arange(first, first + count)
    columns = np.searchsorted(indices, potential)
    np.testing.assert_array_equal(indices[columns], potential)
    paths = [args.iterate, args.iterate.with_suffix(".npz"), Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            potential_boundary_modes,
            upper_work_factor,
            spherical_arrays,
            load_tube_geometry,
            boundary_electric,
            chart_quadrature,
            upper_geometry,
            factor_electric,
            harmonic_hodge,
            edge_voltages,
            upper_potential_traces,
            upper_embedding,
            radial_gradients,
            tube_jacobian,
            dual_vectors,
            hodge_fields,
            meridian,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    if provenance[str(args.iterate.with_suffix(".npz"))] != report["arrays_sha256"]:
        raise ValueError("Changed intermediate state.")
    for p in (
        prep,
        prep.with_suffix(".npz"),
        factors / "inputs.json",
        factors / "upper-indices.npz",
        Path(prepared["geometry"]),
    ):
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != report["provenance"][str(p)]:
            raise ValueError(f"Changed input: {p}")
    geometry, field = load_tube_geometry(prepared["geometry"]), igrf_snapshot()
    table = chart_quadrature(
        geometry, "upper", order=rule[0], longitudes=nv, coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    basis = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
    extra = np.asarray(basis.n) > old_degree
    degrees = np.asarray(basis.n)[extra]
    candidate = dict(trial, upper_potential_degree=max(args.degrees))
    if args.radial_only:
        degrees = np.tile(
            np.arange(first_radial, max(args.degrees) + 1), 2 * (2 * args.longitude + 1)
        )
        extra_indices = np.arange(len(degrees))
    elif args.refine_interface:
        candidate["upper_interface_longitude_degree"] = max(args.degrees)
        retained = upper_embedding(trial, candidate)
        all_degrees = np.r_[
            basis.n,
            np.tile(
                np.r_[0, np.repeat(np.arange(1, max(args.degrees) + 1), 2)],
                int(trial["upper_interface_radial_degree"]) + 2,
            ),
        ]
        extra_indices = np.setdiff1d(np.arange(len(all_degrees)), retained)
        degrees = all_degrees[extra_indices]
    else:
        extra_indices = np.flatnonzero(extra)
    size = len(degrees)
    A, cross, rhs = np.zeros((count, count)), np.zeros((count, size)), np.zeros(count)
    samples, fixed, forcing, started = [], [], [], perf_counter()
    for j in range(nv):
        p = factors / f"upper-{j:03d}.npy"
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != report["provenance"][str(p)]:
            raise ValueError("Changed upper factor.")
        F = np.load(p, mmap_mode="r")
        P = F[:, columns]
        x, W = table["points"][membership == j], table["weights"][membership == j]
        r, n, _, gradient = spherical_arrays(x, basis)
        if args.radial_only:
            local = {k: v[membership == j] for k, v in table.items()}
            gradient = radial_extension(
                geometry, local, first_radial, max(args.degrees), args.longitude
            )
        elif args.refine_interface:
            local = {k: v[membership == j] for k, v in table.items()}
            gradient = upper_potential_traces(candidate, geometry, local)[1][..., extra_indices]
        else:
            gradient = gradient[..., extra] / r[:, None, None]
        B0 = field(x)[0]
        mag = np.linalg.norm(B0, axis=1)
        rate = (
            MAGNETIC_SCALE_T
            * mag
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * mag / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        if size:
            G, _ = upper_work_factor(
                n,
                B0 / mag[:, None],
                rate,
                W,
                -np.cross(n[..., None], gradient, axis=1),
                np.zeros_like(n),
            )
        else:
            G = np.empty((len(W) * 3, 0))
        if args.manufactured:
            local = {k: v[membership == j] for k, v in table.items()}
            Btrue = manufactured_potential(geometry, local)
            _, Etrue, _ = boundary_electric(field, x, Btrue[..., None])
            _, y = upper_work_factor(
                n, B0 / mag[:, None], rate, W, np.zeros((len(x), 3, 1)), -Etrue[..., 0]
            )
        else:
            y = F[:, :-1] @ state[indices] + F[:, -1]
        target = y
        if args.rotational_forcing:
            local = {k: v[membership == j] for k, v in table.items()}
            _, J = tube_jacobian(geometry["cap"], local["labels"])
            local["surface_jacobian"] = J[np.arange(len(J)), :2, local["leg"]]
            _, _, df = hodge_fields(
                electric_hodge,
                local,
                args.rotational_forcing,
                56,
                charts=CHARTS,
                coordinate=meridian,
                radius=OUTER,
            )
            tangent = B0 / mag[:, None]
            c = np.einsum("pc,pc->p", n, tangent)
            t = tangent - c[:, None] * n
            root = np.sqrt(abs(c))
            if np.any(root == 0):
                raise ValueError("The identity control uses interior quadrature nodes.")
            e = df[..., 1]
            # Inverse sqrt(Z) only for this diagnostic tangential field;
            # E_DF alone is not an independently prescribed ideal drive.
            target = (
                np.sqrt(W / rate)[:, None]
                * (
                    e
                    + t
                    * (np.einsum("pc,pc->p", t, e) / (root * (1 + root) * (1 + abs(c))))[:, None]
                )
            ).ravel()
        A += P.T @ P
        cross += P.T @ G
        rhs += P.T @ target
        samples.append(G)
        fixed.append(y)
        forcing.append(target)
    factor = cho_factor(A)
    projection = cho_solve(factor, cross)
    old_correction = -cho_solve(factor, rhs)
    # Correct projection and old equations against the original samples.
    for _ in range(2):
        cross.fill(0)
        rhs.fill(0)
        for j, G in enumerate(samples):
            F = np.load(factors / f"upper-{j:03d}.npy", mmap_mode="r")
            P = F[:, columns]
            cross += P.T @ (G - P @ projection)
            rhs += P.T @ (forcing[j] + P @ old_correction)
        projection += cho_solve(factor, cross)
        old_correction -= cho_solve(factor, rhs)
    S, force = np.zeros((size, size)), np.zeros(size)
    for j, G in enumerate(samples):
        F = np.load(factors / f"upper-{j:03d}.npy", mmap_mode="r")
        P = F[:, columns]
        R = G - P @ projection
        S += R.T @ R
        force += R.T @ (forcing[j] + P @ old_correction)
    print("Prepared nested physical space", size, perf_counter() - started, flush=True)
    records, arrays = [], dict(projection=projection, old_correction=old_correction)
    for degree in args.degrees:
        keep = degrees <= degree
        block = S[np.ix_(keep, keep)]
        scale = np.sqrt(np.diag(block))
        balanced = block / scale[:, None] / scale
        eigen = eigvalsh(balanced, subset_by_index=(0, 0))[0] if np.any(keep) else None
        if eigen is not None and eigen <= 1e-12:
            raise ArithmeticError(f"Unresolved nested space at degree {degree}: {eigen}")
        a = (
            cho_solve(cho_factor(balanced), -force[keep] / scale) / scale
            if np.any(keep)
            else np.empty(0)
        )
        old_delta = old_correction - projection[:, keep] @ a
        selected = extra_indices[keep]
        E = np.empty((len(table["points"]), 3, 1))
        seed_E = np.empty_like(E)
        residual_old, residual_new = np.zeros(count), np.zeros(sum(keep))
        dissipation, linear_work, factor_difference = 0.0, 0.0, 0.0
        for j, G in enumerate(samples):
            F = np.load(factors / f"upper-{j:03d}.npy", mmap_mode="r")
            y = fixed[j] + F[:, columns] @ old_delta + G[:, keep] @ a
            residual_old += F[:, columns].T @ y
            residual_new += G[:, keep].T @ y
            take = membership == j
            x, W = table["points"][take], table["weights"][take]
            B0 = field(x)[0]
            mag = np.linalg.norm(B0, axis=1)
            rate = (
                MAGNETIC_SCALE_T
                * mag
                / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * mag / 1e6) ** 2)
                / REFERENCE_RADIUS_M
            )
            local = {k: v[take] for k, v in table.items()}
            old_B = potential_boundary_modes(
                trial,
                geometry,
                local,
                trial["projection"],
                lower=False,
                amplitudes=old_delta[:, None],
            )
            old_physical, _ = upper_work_factor(
                x / OUTER,
                B0 / mag[:, None],
                rate,
                W,
                -np.cross(x[:, :, None] / OUTER, old_B, axis=1),
                np.zeros_like(x),
            )
            physical_delta = old_physical[:, 0] + G[:, keep] @ a
            numerical_delta = F[:, columns] @ old_delta + G[:, keep] @ a
            dissipation += physical_delta @ physical_delta
            linear_work += physical_delta @ fixed[j]
            factor_difference += np.sum((physical_delta - numerical_delta) ** 2)
            E[take] = factor_electric(
                x / OUTER,
                B0 / mag[:, None],
                rate,
                W,
                (fixed[j] + physical_delta).reshape(len(x), 3, 1),
            )
            seed_E[take] = factor_electric(
                x / OUTER, B0 / mag[:, None], rate, W, fixed[j].reshape(len(x), 3, 1)
            )
        test_degree = max(old_degree + 12, max(args.degrees) + 4)
        hb, hc, control = harmonic_hodge(table, E, test_degree)
        ell = np.asarray(hb.n)
        moments = hc[:, 1] * np.sqrt(4 * np.pi * ell * (ell + 1) / (2 * ell + 1))
        moments *= MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
        checks = []
        for item in report["checks"]:
            if item["intervals"] != max(report["options"]["intervals"]):
                continue
            p = Path(item["path"])
            provenance[str(p)] = digest(p)
            if provenance[str(p)] != report["provenance"][str(p)]:
                raise ValueError("Changed physical path.")
            with np.load(p) as saved:
                endpoint = dict(saved)
            top = upper_geometry(geometry, endpoint)
            B = potential_boundary_modes(
                trial,
                geometry,
                top,
                trial["projection"],
                lower=False,
                amplitudes=old_delta[:, None],
            )
            if args.radial_only:
                gradient = radial_extension(
                    geometry, top, first_radial, max(args.degrees), args.longitude
                )
                B[..., 0] += gradient[..., selected] @ a
            elif args.refine_interface:
                gradient = upper_potential_traces(candidate, geometry, top)[1]
                B[..., 0] += gradient[..., selected] @ a
            else:
                r, _, _, gradient = spherical_arrays(top["points"], basis)
                B[..., 0] += (gradient[..., selected] @ a) / r[:, None]
            _, delta, _ = boundary_electric(field, top["points"], B)
            voltage = edge_voltages(endpoint, delta, upper=True)[:, 0]
            if args.manufactured:
                Btrue = manufactured_potential(geometry, top)
                _, Etrue, _ = boundary_electric(field, top["points"], Btrue[..., None])
                initial = -edge_voltages(endpoint, Etrue, upper=True)[:, 0]
            else:
                initial = np.asarray(item["reconstructed_ribbon_V"])[:, 1]
            checks.append(
                dict(
                    path=str(p),
                    voltage_change_V=voltage.tolist(),
                    reconstructed_ribbon_V=(initial + voltage).tolist(),
                )
            )
        row = dict(
            degree=degree,
            added_count=int(sum(keep)),
            minimum_scaled_eigenvalue=None if eigen is None else float(eigen),
            old_equation_residual=float(np.linalg.norm(residual_old)),
            added_equation_residual=float(np.linalg.norm(residual_new)),
            physical_factor_difference_relative=float(np.sqrt(factor_difference / dissipation)),
            physical_stationarity_relative=float(abs(dissipation + linear_work) / dissipation),
            physical_objective_change=float(dissipation + 2 * linear_work),
            physical_objective_decreased=bool(dissipation + 2 * linear_work < 0),
            retained_curl_max_V=float(
                max(abs(moments[ell <= (old_degree if args.radial_only else degree)]))
            ),
            omitted_curl_max_V=float(
                max(abs(moments[ell > (old_degree if args.radial_only else degree)]))
            ),
            harmonic_control=control,
            electric_norm_relative_to_seed=float(
                np.sqrt(
                    np.einsum("pci,pci,p->", E, E, table["weights"])
                    / np.einsum("pci,pci,p->", seed_E, seed_E, table["weights"])
                )
            ),
            checks=checks,
        )
        records.append(row)
        arrays[f"old_delta_{degree}"] = old_delta
        arrays[f"extra_coefficients_{degree}"] = a
        print("Observed nested space", degree, row, perf_counter() - started, flush=True)
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed immutable input during control.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                coupled_solve=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                records=records,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
