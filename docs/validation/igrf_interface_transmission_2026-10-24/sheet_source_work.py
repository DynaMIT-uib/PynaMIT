"""Pair boundary work through physical sources, not unit Green fields.

If -Delta psi=rho and L h=grad* E, then
  integral grad(psi).E = integral (rho-mean(rho))*h.
The second Hodge scalar gives the work of n cross grad(psi).
Keep the actual signed FAC flux, separating line measures and tied
transmission sources. No electric conjugacy condition is imposed.
Fourier/Legendre moments are accumulated before the physical coordinate
maps, so thousands of unit-current fields are never materialized.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import lower_source_rings, lower_source_rule
from closed_hodge_check import CHARTS, fourier, splines
from numpy.polynomial.legendre import legvander
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from steady_check import INNER, OUTER, igrf_snapshot
from volume_sources import saved_current_coordinates


def current_work_moments(h, geometry, potentials, rule, *, degree=3):
    """Integrate every lower current test against Hodge scalars of E.

    potentials has axes (joined spline node, Fourier mode, CF/DF field).
    The last axis contains all CF scalars followed by all DF scalars,
    as returned by surface_poisson(source='electric'). A constant gauge
    cancels against the mean-free source, including its line charges.
    """
    intervals, m, nv, order = rule
    basis = splines(intervals, degree)
    n = len(basis.c) - 1
    fields = potentials.shape[-1] // 2
    if potentials.shape != (4 * n + 1, 2 * m + 1, 2 * fields):
        raise ValueError("Supply paired Hodge potentials in this source rule.")
    coordinates, logs = saved_current_coordinates(h)
    if logs is None:
        raise ValueError("This experiment retains explicit logarithmic source coordinates.")
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    regular = np.zeros((len(coordinates), fields + 1))
    log_cf, log_df = np.zeros((2, len(logs), fields + 1))
    tied = np.zeros((h["lifting"].shape[0], fields + 1))
    lift_width = h["lifting"].shape[0] // 10
    lift_size = 4 * lift_width
    integral, area = np.zeros(2 * fields), 0.0
    v, dv = 2 * np.pi * np.arange(nv) / nv, 2 * np.pi / nv
    V = fourier(v, m)[0]
    field = igrf_snapshot()
    trial = {k.removeprefix("trial_"): x for k, x in h.items() if k.startswith("trial_")}
    for patch, (region, leg) in enumerate(CHARTS):
        block = potentials[patch * n : (patch + 1) * n + 1]
        if patch < 2:
            block = block[::-1]
        cap, sign = region == "cap", 1 - 2 * leg
        log_weights = lower_source_rule(trial, (region, leg), intervals, order)[2]
        for (a, wa, q, _, W, table), wlog in zip(
            lower_source_rings(trial, geometry, (region, leg), intervals, nv, order),
            log_weights,
            strict=True,
        ):
            value = V @ np.einsum("i,imf->mf", basis(q), block)
            integral += W @ value
            area += W.sum()
            cf = np.column_stack((value[:, :fields], np.ones(nv)))
            df = np.column_stack((value[:, fields:], np.ones(nv)))
            kappa = footprint_transmission_factor(
                field, table["points"], table["surface_jacobian"][:, 1]
            )
            profile = current_flux_density(
                geometry[region]["boundaries"][INNER],
                a,
                v,
                radial_degree=0,
                longitude_degree=M,
                cap_profile="grazing",
            )
            t = 2 * np.sin(a) - 1 if cap else 2 * np.sin(a) ** 2 - 1
            polynomial = legvander(t, P)[0]
            k = 1 + leg if cap else 0
            regular[k * size : (k + 1) * size] += (
                polynomial[:, None, None] * (profile.T @ cf)[None]
            ).reshape(size, fields + 1) * (sign * wa * dv)
            if cap:
                tied[leg * lift_size : (leg + 1) * lift_size] += (
                    legvander(t, 3)[0, :, None, None]
                    * (profile[:, :lift_width].T @ (kappa[:, None] * df))[None]
                ).reshape(lift_size, fields + 1) * (sign * wa * dv)
            else:
                profile = current_flux_density(
                    geometry[region]["boundaries"][INNER],
                    a,
                    v,
                    radial_degree=0,
                    longitude_degree=(len(logs) - 1) // 2,
                    cap_profile="grazing",
                )
                log_cf += (profile.T @ cf) * (sign * wlog * dv)
                if h.get("closed_log_steady_lifting", False):
                    log_df += (profile.T @ (kappa[:, None] * df)) * (sign * wlog * dv)
        if not cap:
            continue
        labels = np.column_stack((np.zeros(nv), v, np.ones(nv)))
        points, J = tube_jacobian(geometry["cap"], labels)
        sheet = tube_sheet_geometry(geometry["cap"])
        flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
        kappa = footprint_transmission_factor(field, points[:, leg], J[:, 1, leg])
        value = V @ np.einsum("i,imf->mf", basis(0), block)
        cf = np.column_stack((value[:, :fields], np.ones(nv)))
        df = np.column_stack((value[:, fields:], np.ones(nv)))
        profile = source_profile("sheet", np.full(nv, OUTER), v, 0, M)
        regular[3 * size + leg * width : 3 * size + (leg + 1) * width] += profile.T @ (
            (sign * dv * flux)[:, None] * cf
        )
        tied[2 * lift_size + leg * lift_width : 2 * lift_size + (leg + 1) * lift_width] += profile[
            :, :lift_width
        ].T @ ((sign * dv * flux * kappa)[:, None] * df)
    mean_cf, mean_df = np.split(integral / area, 2)
    for values, mean in (
        (regular, mean_cf),
        (log_cf, mean_cf),
        (log_df, mean_df),
        (tied, mean_df),
    ):
        values[:, :-1] -= values[:, -1, None] * mean
    work = coordinates.T @ regular[:, :-1] + logs.T @ (log_cf[:, :-1] + log_df[:, :-1])
    work[: h["coordinates"].shape[1]] += h["lifting"].T @ tied[:, :-1]
    return work


def lower_cross_work(h, geometry, samples, rule, *, degree=3):
    """Lower work against R K_new and R.T K_new, in audit units.

    Each sample supplies (chart, q, dual, normal, weight, table, K_new).
    Apply the full three-component resistance before pairing tangential
    currents. Its transpose reverses Hall; do not symmetrize the form.
    Integrate raw potential moments before their coordinate transform.
    Hodge reciprocity then pairs E with regular, sheet and log sources.
    New lower potentials and closed currents have no upper load.
    A sample may supply its already evaluated ``potential_gradient``
    in the table, in the same raw regional coordinates used below.
    """
    from itertools import chain

    from closed_hodge_check import surface_poisson
    from experiments.igrf.boundary_geometry import regional_traces
    from kompe.constants import MU0
    from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M

    from pynamit.simulation.electrodynamics.ionospheric_closure import (
        perpendicular_resistance_tensor,
    )

    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if int(trial["lower_potential_degree"]) or "lower_potential_harmonics" in trial:
        raise ValueError("This extension uses regional-only lower potentials.")
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    samples = iter(samples)
    initial = next(samples)
    count = initial[-1].shape[-1]
    raw = np.zeros((len(trial["lower_interface_coordinates"]), 2 * count))
    field = igrf_snapshot()

    def electric_samples():
        for chart, q, dual, n, W, table, K in chain((initial,), samples):
            B = field(table["points"])[0]
            b = B / np.linalg.norm(B, axis=1)[:, None]
            sp, sh = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
            R = np.asarray(
                perpendicular_resistance_tensor(sp / (sp**2 + sh**2), sh / (sp**2 + sh**2), b.T)
            ).transpose(2, 0, 1) / (MU0 * REFERENCE_RADIUS_M)
            E = np.concatenate((R @ K, R.transpose(0, 2, 1) @ K), axis=-1)
            # Supply zero E outside the added scalars' support to
            # retain the full-sphere Poisson metric.
            if np.any(K):
                G = table.get("potential_gradient")
                if G is None:
                    _, G = regional_traces(
                        table,
                        geometry,
                        int(trial["lower_interface_order"]),
                        logarithmic=bool(trial["lower_interface_logarithmic"]),
                        shared_footprints=bool(trial["lower_interface_shared_footprints"]),
                        radial_intervals=int(trial["lower_interface_intervals"]),
                        longitude_degree=int(trial["lower_interface_longitude_degree"]),
                        hermite_traces=bool(trial["lower_interface_hermite_traces"]),
                        closed_log_remainder=bool(trial.get("lower_closed_log_remainder", False)),
                        closed_knots=trial.get("lower_closed_knots", ()),
                        closed_spline_coefficients=trial.get("lower_closed_spline_coefficients"),
                        cap_knots=trial.get("lower_cap_knots", ()),
                        cap_spline_coefficients=trial.get("lower_cap_spline_coefficients"),
                    )
                active = np.flatnonzero(np.any(G != 0, axis=(0, 1)))
                weighted = np.cross(E, n[..., None], axis=1) * W[:, None, None]
                raw[active] += G[..., active].reshape(-1, len(active)).T @ weighted.reshape(
                    -1, 2 * count
                )
            yield chart, q, dual, n, W, E

    potentials = surface_poisson(electric_samples(), *rule[:3], source="electric", degree=degree)
    work = np.zeros((len(h["steady"]), 2 * count))
    work[:lower] = trial["lower_interface_coordinates"].T @ raw
    work[first:] = current_work_moments(h, geometry, potentials, rule, degree=degree)
    return np.split(work, 2, axis=1)


def lower_source_work(h, geometry, states, rule, *, degree=3):
    """Integrate all lower work rows, powers and electric Hodge fields.

    Contract physical sources first, then apply the boundary law.
    Integrate raw scalar moments before applying their coordinate map.
    This avoids both unit-current field tables and a dense transform
    at every ring. No assembled work matrix enters this calculation.
    """
    from circuit_sheet_work import sheet_electric_fields
    from closed_hodge_check import surface_poisson
    from experiments.igrf.boundary_geometry import potential_work_moments
    from scipy.sparse import eye_array

    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    work_trial = trial
    if "lower_potential_harmonics" not in trial:
        coordinates = trial["lower_interface_coordinates"]
        native = lower - coordinates.shape[1]
        work_trial = dict(trial, lower_interface_coordinates=eye_array(len(coordinates)))
        potential_work = np.zeros((native + len(coordinates), states.shape[1]))
    else:
        potential_work = np.zeros((lower, states.shape[1]))
    power = np.zeros(states.shape[1])
    samples, charge = sheet_electric_fields(
        h,
        geometry,
        states,
        *rule,
        qtest=np.zeros(len(h["steady"]) - first),
        total_current=True,
        degree=degree,
    )
    tables = (
        dict(table, weights=W)
        for chart in CHARTS
        for _, _, _, _, W, table in lower_source_rings(
            trial, geometry, chart, rule[0], rule[2], rule[3]
        )
    )

    def electric_samples():
        for (c, q, dual, n, W, K, parts), table in zip(samples, tables, strict=True):
            E = parts.sum(axis=2)
            potential_work[:] += potential_work_moments(
                work_trial, geometry, table, trial["projection"], E, lower=True
            )
            power[:] += np.einsum("pcf,pcf,p->f", K, E, W)
            yield c, q, dual, n, W, E

    potentials = surface_poisson(electric_samples(), *rule[:3], source="electric", degree=degree)
    if work_trial is not trial:
        potential_work = np.concatenate(
            (potential_work[:native], coordinates.T @ potential_work[native:])
        )
    work = np.zeros_like(states)
    work[:lower] = potential_work
    work[first:] = current_work_moments(h, geometry, potentials, rule, degree=degree)
    return work, power, potentials, charge


def main():
    """Check current-source work, including closed logarithmic modes.

    Every field comes from the fixed state's sources and load law.
    Include every lower free-potential test and the lower power.
    The matrix is used only for the assembled comparison and norms.
    A pure closed-current test has no upper load: its lower integral
    is its complete steady equation. Other rows report lower work only.
    This does not re-solve a state or validate a dynamic trajectory.
    """
    from check_blas_concurrency import verify_worker_environment
    from circuit_sheet_work import sheet_electric_fields
    from closed_hodge_check import surface_poisson
    from experiments.igrf.boundary_geometry import lower_potential_traces, potential_work_moments
    from kompe.constants import MU0
    from lower_work_fields import digest
    from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
    from steady_check import boundary_electric, read_steady

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--rule", type=int, nargs=4, required=True, metavar=("K", "M", "NV", "Q"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed checks; use a fresh output.")
    k, m, nv, order = args.rule
    if min(k, m, order) < 2 or nv <= 2 * m:
        parser.error("Resolve the Fourier quadrature and use positive inverse orders.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    state = h["steady"]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    work, powers, potentials, charge = lower_source_work(h, geometry, state[:, None], args.rule)
    potential_work, moments, power = work[:lower, 0], work[first:, 0], powers[0]
    coordinates, logs = saved_current_coordinates(h)
    width = (int(h["current_degree"]) + 1) * (2 * int(h["current_longitude_degree"]) + 1)
    closed = ~np.any(coordinates[width:] != 0, axis=0)
    logarithmic = np.any(logs != 0, axis=0)
    indices = first + np.flatnonzero(closed)
    with np.load(args.steady) as saved:
        D, f = saved["D"], saved["f"]
    norm = np.sqrt(np.diag(D)[first:] * (state @ D @ state))
    assembled = D[indices] @ state + f[indices]
    discrepancy = (moments[closed] - assembled) / norm[closed]
    potential_norm = np.sqrt(np.diag(D)[:lower] * (state @ D @ state))
    groups = dict(
        lower_potential=dict(
            count=lower,
            max_scaled_work=float(np.max(abs(potential_work / potential_norm))),
            scaled_work_norm=float(np.linalg.norm(potential_work / potential_norm)),
        )
    )
    for name, selected in (
        ("regular_closed", closed & ~logarithmic),
        ("logarithmic_closed", closed & logarithmic),
    ):
        values = moments[selected] / norm[selected]
        groups[name] = dict(
            count=int(selected.sum()),
            max_scaled_work=float(np.max(abs(values))),
            scaled_work_norm=float(np.linalg.norm(values)),
        )
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(
        arrays,
        potentials=potentials,
        lower_work=moments,
        normalization=norm,
        closed=closed,
        logarithmic=logarithmic,
        tested=indices,
        moments=moments[closed],
        assembled=assembled,
        current_indices=np.arange(first, len(state)),
        integrated_sources=charge,
        lower_potential_work=potential_work,
        lower_potential_normalization=potential_norm,
    )
    paths = [args.steady, args.steady.with_suffix(".json"), Path(parent["geometry"])]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            main,
            sheet_electric_fields,
            surface_poisson,
            lower_potential_traces,
            potential_work_moments,
            boundary_electric,
            igrf_snapshot,
            footprint_transmission_factor,
            tube_jacobian,
            saved_current_coordinates,
        )
    ]
    result = dict(
        scope=main.__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options=dict(steady=str(args.steady), rule=args.rule),
        steady_sha256=parent["sha256"],
        rule=args.rule,
        groups=groups,
        independent_lower_power_W=float(power * MAGNETIC_SCALE_T**2 * REFERENCE_RADIUS_M**3 / MU0),
        lower_work_power_identity_relative=(
            float((state[:lower] @ potential_work + state[first:] @ moments - power) / power)
            if power != 0
            else None
        ),
        max_scaled_closed_discrepancy=float(np.max(abs(discrepancy))),
        provenance={str(p): digest(p) for p in paths},
        arrays_sha256=digest(arrays),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Independent lower work", groups, flush=True)


if __name__ == "__main__":
    main()
