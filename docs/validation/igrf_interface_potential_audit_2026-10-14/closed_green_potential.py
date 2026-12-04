"""Test lower closure with Green shapes or nested local splines.

For outward FAC j_r, -Delta_S psi=j_r and K_cf=grad_S psi.
Add independent chi=psi scalar jumps, whose load is n cross grad_S psi.
Their amplitudes are NOT tied to the FAC amplitudes. By default every
source and both separating sheets stay at the saved steady value.
--coupled instead re-solves all currents and upper/lower potentials,
retaining both Hall cross-work directions. Neither option evolves a
trajectory or establishes full-model acceptance.

With --closed-knots, retain the old spline space and insert local
radial knots in selected closed-line elements instead. The extra
potential amplitudes remain independent of all physical currents.
This isolates radial approximation from the FAC space and energy.

Harmonic Green synthesis preserves the gradient identity. It does not
rotate independently interpolated Cartesian components, as the rejected
earlier paired-current control did. Its cutoff is checked explicitly.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import (
    lower_potential_coordinate_matrix,
    lower_surface_jacobian,
    potential_boundary_modes,
    regional_traces,
)
from experiments.igrf.scalar_sources import lower_scalar_source, read_lower_scalar_sources
from kompe import SHBasis
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import endpoint_sources
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
    interpolate_lower_sources,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import closed_refinement_traces
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def closed_green_coefficients(
    geometry, basis, *, radial_degree, longitude_degree, order, longitudes
):
    """Scalar Green coefficients from conserved signed endpoint flux.

    If F_lm=integral Y_lm*j_r dS, psi_lm=F_lm/(l(l+1)||Y||_unit^2).
    Thus physical radius factors cancel; evaluation uses grad_Omega/a.
    Keep exactly the added closed-current columns, in their saved order.
    """
    z, w = roots_legendre(order)
    angle, longitude = np.broadcast_arrays(
        (z[:, None] + 1) * np.pi / 4, np.arange(longitudes) * 2 * np.pi / longitudes
    )
    points, flux = endpoint_sources(
        geometry,
        angle,
        longitude,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile="grazing",
    )
    weight = np.repeat(w, longitudes) * np.pi / 4 * 2 * np.pi / longitudes
    keep = np.ones((radial_degree + 1, 2 * longitude_degree + 1), bool)
    keep[:4, :25] = False
    result = np.zeros((basis.coefficient_count, keep.sum()))
    for leg in (0, 1):
        for start in range(0, len(points), 256):
            part = slice(start, start + 256)
            Y = spherical_arrays(points[part, leg], basis)[2]
            result += Y.T @ (weight[part, None] * flux[part, leg][:, keep.ravel()])
    ell = np.asarray(basis.n)
    return result / (ell * (ell + 1) * 4 * np.pi / (2 * ell + 1))[:, None]


def main():
    """Refine lower potentials conditionally or in the coupled solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=64)
    parser.add_argument("--work-order", type=int, default=24)
    parser.add_argument("--longitudes", type=int, default=160)
    parser.add_argument(
        "--probe-source-order",
        type=int,
        help="Independently integrate sources and test both closed endpoints at angle 1.3, longitude 2.4.",
    )
    parser.add_argument(
        "--coupled",
        action="store_true",
        help="Re-solve every retained current and potential, without freezing FAC amplitudes.",
    )
    parser.add_argument(
        "--closed-knots",
        type=float,
        nargs="+",
        help="Instead of Green shapes, refine the closed radial elements at these normalized-mu knots.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed control.")
    history_report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != history_report["sha256"]:
        parser.error("History differs from its report.")
    steady_path = Path(history_report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != history_report["provenance"][str(steady_path)]
    ):
        parser.error("Steady trial differs from the history input.")
    report = json.loads(steady_path.read_text())
    options = report["options"]
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        Path(__file__).with_name("conforming_sources.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
    ]
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        path = Path(options[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed source: {path}")
        paths.append(path)
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(args.history) as saved:
        h = {
            k: saved[k]
            for k in saved.files
            if k.startswith("trial_")
            or k in ("D", "f", "state", "coordinates", "lifting", "cap_coordinates")
        }
        h.update(read_lower_scalar_sources(saved))
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    transform = lower_potential_coordinate_matrix(trial)
    native_basis = SHBasis(
        int(trial["lower_potential_degree"]),
        int(trial["lower_potential_degree"]),
        legendre_method="scipy",
    )
    # The steady equation does not require magnetic energy. Solve it
    # from this preparation, not from an older history's coefficients.
    state = solve(h["D"], -h["f"])
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    count = h["coordinates"].shape[1]
    source, closed, cap = [
        dict(np.load(options[k]))
        for k in ("lower", "closed_current_sources", "cap_current_sources")
    ]
    extra = closed["closed_current"].shape[-1]
    fixed = source["sheet_current"] @ (h["coordinates"] @ state[first : first + count])
    fixed += closed["closed_current"] @ state[first + count : first + count + extra]
    fixed += cap["inner_cap_current"] @ state[first + count + extra :]
    lifting = source["footprint_potential"][:, 4:7] @ (h["lifting"] @ state[first : first + count])
    values = np.stack((fixed, lifting), axis=-1)
    conforming = "lower_current_values" in h
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for radius, key in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g

    def scalar_source_load(table, amplitudes=None):
        """K_cf + n cross grad(chi) of the prepared scalar sources."""
        cf, grid, cf_interpolation = lower_scalar_source(
            h, source, kind="current", amplitudes=amplitudes
        )
        chi, _, chi_interpolation = lower_scalar_source(
            h, source, amplitudes=None if amplitudes is None else amplitudes[:count]
        )
        jac = lower_surface_jacobian(geometry, table)
        load = interpolate_lower_potential_gradient(cf, grid, table, jac, **cf_interpolation)
        gradient = interpolate_lower_potential_gradient(chi, grid, table, jac, **chi_interpolation)
        lifting = np.cross(table["points"] / INNER, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
        if amplitudes is None:
            load[..., :count] += lifting
        else:
            load += lifting
        return load

    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    C = None
    if args.closed_knots:
        extra = (
            2 * len(args.closed_knots) * (2 * int(trial["lower_interface_longitude_degree"]) + 1)
        )
    else:
        C = closed_green_coefficients(
            geometry["closed"]["boundaries"][INNER],
            basis,
            radial_degree=options["closed_degree"],
            longitude_degree=options["closed_longitude_degree"],
            order=max(48, args.degree),
            longitudes=max(160, 2 * args.degree + 1),
        )
        # Remove native harmonics exactly; they are already independent
        # potentials. This changes coordinates, not the enlarged span.
        C[np.asarray(basis.n) <= int(trial["lower_potential_degree"])] = 0
    print("Prepared additional potential shapes", extra, flush=True)

    def added_gradient(table):
        if C is not None:
            return spherical_arrays(table["points"], basis)[3] @ C / INNER
        jac = np.empty((len(table["points"]), 3, 3))
        for region in ("closed", "cap"):
            select = table["region"] == int(region == "cap")
            if np.any(select):
                _, J = tube_jacobian(geometry[region], table["labels"][select])
                jac[select] = J[np.arange(len(J)), :, table["leg"][select]]
        return closed_refinement_traces(
            table["labels"],
            table["region"],
            table["leg"],
            jac,
            knots=args.closed_knots,
            radial_degree=int(trial["lower_interface_order"]),
            radial_intervals=int(trial["lower_interface_intervals"]),
            longitude_degree=int(trial["lower_interface_longitude_degree"]),
        )[1]

    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.work_order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=np.union1d(
            args.closed_knots or (), h.get("lower_source_breakpoints", ())
        ),
    )
    if args.closed_knots:
        # New potential loads vanish on the caps. All cap/FAC sources
        # still contribute to their nonlocal lower sheet-current field.
        rule = {k: v[rule["region"] == 0] for k, v in rule.items()}
    if args.coupled:
        if conforming:
            work_current = scalar_source_load(rule)
        else:
            current_sources = np.concatenate(
                (
                    source["sheet_current"] @ h["coordinates"],
                    closed["closed_current"],
                    cap["inner_cap_current"],
                ),
                axis=-1,
            )
            lifting_sources = source["footprint_potential"][:, 4:7] @ h["lifting"]
            work_current = interpolate_lower_sources(current_sources, source, rule)
            work_lifting = interpolate_lower_sources(lifting_sources, source, rule)
            work_current[..., :count] += np.cross(
                rule["points"] / INNER, work_lifting.transpose(2, 0, 1)
            ).transpose(1, 2, 0)
            del work_lifting
        Dcn, Dnc = np.zeros((len(state) - first, extra)), np.zeros((extra, len(state) - first))
    raw_count = transform.shape[0]
    Dpn = np.zeros((raw_count, extra))
    Dnp, Dnn = np.zeros((extra, raw_count)), np.zeros((extra, extra))
    rhs = np.zeros(extra)
    field = igrf_snapshot()
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        points, w = table["points"], table["weights"]
        n = points / INNER
        # Integrate in unscaled scalar coordinates, then transform once.
        # Both Hall cross directions remain; no work entries are fitted.
        _, regional = regional_traces(
            table,
            geometry,
            int(trial["lower_interface_order"]),
            logarithmic=bool(trial["lower_interface_logarithmic"]),
            shared_footprints=bool(trial["lower_interface_shared_footprints"]),
            radial_intervals=int(trial["lower_interface_intervals"]),
            longitude_degree=int(trial["lower_interface_longitude_degree"]),
            hermite_traces=bool(trial.get("lower_interface_hermite_traces", False)),
        )
        raw = np.concatenate(
            (spherical_arrays(points, native_basis)[3] / INNER, regional), axis=-1
        )
        Kp = np.cross(n, raw.transpose(2, 0, 1)).transpose(1, 2, 0)
        gradient = added_gradient(table)
        Kn = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
        _, Ep, _ = boundary_electric(field, points, Kp, sheet_current=Kp)
        _, En, _ = boundary_electric(field, points, Kn, sheet_current=Kn)
        Dpn += np.einsum("pci,pcj,p->ij", Kp, En, w, optimize=True)
        Dnp += np.einsum("pci,pcj,p->ij", Kn, Ep, w, optimize=True)
        Dnn += np.einsum("pci,pcj,p->ij", Kn, En, w, optimize=True)
        if args.coupled:
            Kc = work_current[start : start + 256]
            _, Ec, _ = boundary_electric(field, points, Kc, sheet_current=Kc)
            Dcn += np.einsum("pci,pcj,p->ij", Kc, En, w, optimize=True)
            Dnc += np.einsum("pci,pcj,p->ij", Kn, Ec, w, optimize=True)
        else:
            if conforming:
                Kfixed = scalar_source_load(table, state[first:, None])
            else:
                particular = evaluate_lower_source_interpolant(
                    values, source, table["labels"], table["region"], table["leg"]
                )
                Kfixed = (particular[..., 0] + np.cross(n, particular[..., 1]))[..., None]
            _, Ef, _ = boundary_electric(field, points, Kfixed, sheet_current=Kfixed)
            rhs -= np.einsum("pci,pc,p->i", Kn, Ef[..., 0], w, optimize=True)
        if start % 8192 == 0:
            print("Lower cross work", start, "/", len(rule["points"]), flush=True)
    Dpn, Dnp = transform.T @ Dpn, Dnp @ transform
    retained = lc
    if args.coupled:
        del work_current
        Dpn = np.vstack((Dpn, np.zeros((first - lc, extra)), Dcn))
        Dnp = np.hstack((Dnp, np.zeros((extra, first - lc)), Dnc))
        rhs[:] = 0
        retained = len(state)
    inverse_cross = solve(h["D"][:retained, :retained], Dpn)
    schur = Dnn - Dnp @ inverse_cross
    residual = rhs - Dnp @ state[:retained]
    scale = np.sqrt(np.diag(schur))
    scaled = schur / scale[:, None] / scale[None, :]
    minimum = np.linalg.eigvalsh((scaled + scaled.T) / 2)[0]
    if minimum <= 0:
        raise ArithmeticError(f"Enriched work unresolved: {minimum}")
    added = solve(scaled, residual / scale) / scale
    original_state = state.copy()
    state[:retained] -= inverse_cross @ added
    potential = state[:lc]
    algebraic_residual = None
    if args.coupled:
        if not conforming:
            values = np.stack(
                (current_sources @ state[first:], lifting_sources @ state[first : first + count]),
                axis=-1,
            )
        algebraic_residual = float(
            np.linalg.norm(np.r_[h["D"] @ state + Dpn @ added + h["f"], Dnp @ state + Dnn @ added])
            / np.linalg.norm(h["f"])
        )
    print(
        "Solved",
        "coupled" if args.coupled else "conditional",
        "potential; minimum scaled Schur eigenvalue",
        minimum,
        flush=True,
    )
    # Compare both solutions at the SAME independent rings. Evaluate
    # their sources together; only the refined solution has the added
    # potential coordinates. This is a steady comparison, not dynamics.
    probe_states = np.column_stack((original_state, state))
    if not conforming:
        fixed = source["sheet_current"] @ (h["coordinates"] @ probe_states[first : first + count])
        closed_count = closed["closed_current"].shape[-1]
        fixed += (
            closed["closed_current"] @ probe_states[first + count : first + count + closed_count]
        )
        fixed += cap["inner_cap_current"] @ probe_states[first + count + closed_count :]
        lifting = source["footprint_potential"][:, 4:7] @ (
            h["lifting"] @ probe_states[first : first + count]
        )
        values = np.stack((fixed, lifting), axis=-1)
    checks = []
    step = 2e-4
    offsets = np.vstack(
        (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    for region, angle in [
        ("closed", 0.35),
        ("closed", 0.8),
        ("closed", 1.3),
        ("cap", 0.15),
        ("cap", 0.4),
    ]:
        longitude = (np.arange(128) + 0.37) * 2 * np.pi / 128
        labels = (
            np.column_stack((np.full(128, angle), longitude, np.ones(128)))[:, None] + offsets
        ).reshape(-1, 3)
        points, jac = tube_jacobian(geometry[region], labels)
        for leg in (0, 1):
            x, J = points[:, leg], jac[:, :, leg]
            table = dict(
                points=x,
                labels=labels,
                region=np.full(len(x), int(region == "cap")),
                leg=np.full(len(x), leg),
            )
            if conforming:
                K = scalar_source_load(table, probe_states[first:])
            else:
                particular = evaluate_lower_source_interpolant(
                    values, source, labels, table["region"], table["leg"]
                )
                K = particular[..., 0] + np.cross(
                    x / INNER, particular[..., 1].transpose(2, 0, 1)
                ).transpose(1, 2, 0)
            K += potential_boundary_modes(
                trial,
                geometry,
                table,
                h["trial_projection"],
                lower=True,
                amplitudes=probe_states[:lc],
            )
            K[..., 1] += np.cross(x / INNER, added_gradient(table) @ added)
            _, E, _ = boundary_electric(field, x, K, sheet_current=K)
            E = E.reshape(128, 9, 3, 2)
            dE = np.einsum("s,qascf->qacf", [1, -8, 8, -1], E[:, 1:].reshape(128, 2, 4, 3, 2)) / (
                12 * step
            )
            ja, jv = J[::9, 0], J[::9, 1]
            curl = (
                np.einsum("qc,qcf->qf", jv, dE[:, 0]) - np.einsum("qc,qcf->qf", ja, dE[:, 1])
            ) / np.einsum("qc,qc->q", x[::9] / INNER, np.cross(ja, jv))[:, None]
            row = dict(
                region=region,
                angle=angle,
                leg=leg,
                curl_rms=float(np.sqrt(np.mean(curl[:, 1] ** 2))),
                relative_electric_scale=float(
                    INNER * np.linalg.norm(curl[:, 1]) / np.linalg.norm(E[:, 0, :, 1])
                ),
                reference_curl_rms=float(np.sqrt(np.mean(curl[:, 0] ** 2))),
                reference_relative_electric_scale=float(
                    INNER * np.linalg.norm(curl[:, 0]) / np.linalg.norm(E[:, 0, :, 0])
                ),
                curl_values=curl[:, 1].tolist(),
                electric_values=E[:, 0, :, 1].tolist(),
                reference_curl_values=curl[:, 0].tolist(),
                reference_electric_values=E[:, 0, :, 0].tolist(),
            )
            power = abs(np.fft.rfft(curl[:, 1]) / len(curl)) ** 2
            power[1:-1] *= 2
            row.update(
                mode_power=power.tolist(), fraction_above_24=float(power[25:].sum() / power.sum())
            )
            checks.append(row)
            print({k: v for k, v in row.items() if not isinstance(v, list)}, flush=True)
    direct_checks = None
    if args.probe_source_order is not None:
        direct_checks = steady_checks(
            trial,
            geometry,
            h["trial_projection"],
            h["coordinates"],
            h["lifting"],
            state,
            source_order=args.probe_source_order,
            step=step,
            closed_degree=options["closed_degree"],
            closed_longitude_degree=options["closed_longitude_degree"],
            cap_coordinates=h["cap_coordinates"],
            cap_longitude_degree=options["cap_longitude_degree"],
            lines=(("closed", 1.3, 2.4),),
            extra_lower_gradient=lambda table: added_gradient(table) @ added,
        )
        print("Fresh-source closed-line checks", direct_checks, flush=True)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        **({"coefficients": C} if C is not None else {"closed_knots": args.closed_knots}),
        potential=potential,
        added=added,
        Dpn=Dpn,
        Dnp=Dnp,
        Dnn=Dnn,
        rhs=rhs,
        state=state,
        reference_state=original_state,
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                coupled_steady=args.coupled,
                dynamic_validation=False,
                source_representation="conforming-scalar" if conforming else "components",
                relative_algebraic_residual=algebraic_residual,
                history_sha256=digest,
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
                minimum_scaled_schur_eigenvalue=float(minimum),
                checks=checks,
                direct_checks=direct_checks,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
