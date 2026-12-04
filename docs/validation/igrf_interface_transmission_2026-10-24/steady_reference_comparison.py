"""Compare the complete magnetic trial with independent steady voltages.

For every magnetic test, integrate the reference tangential E and the
computed tangential E. Work and path voltages need no normal extension.
The lower adjoint retains volume FAC, line-sheet and tied-potential
sources. Upper fields use the physical Green reconstruction, not a
presumed cancellation against lower work. Upper work uses the existing
endpoint-adapted rule; lower work splits native/current knots. Control
quadrature separately from physical trial resolution.

These vectors distinguish boundary/source compatibility from numerical
solution error. Electric-field error norms are tangential L2 norms,
not inverse-load or energy norms: the polynomial chart can misplace
grazing, making the inverse-load reference singular. No field is fitted
or substituted into the magnetic solution.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import lower_source_rings, lower_source_rule, sheet_electric_fields
from closed_hodge_check import CHARTS, surface_poisson
from experiments.igrf.boundary_geometry import potential_work_moments
from experiments.igrf.surface_scalar import splines
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.sparse import eye_array
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from sheet_source_work import current_work_moments
from sources import upper_current_fields
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_voltage import read_reference, voltage
from volume_sources import saved_current_coordinates


def reference_fields(table, references):
    """Scalar voltage and surface gradient, without a B_r inverse.

    J E_t = -dPhi and E_t is tangent: E_t = -J.T (J J.T)^-1 dPhi.
    These are the same tangential components as the full ideal E, but
    their evaluation does not require an artificial normal extension.
    """
    values, covectors = [], []
    for reference in references:
        value, da, dv = voltage.potential_traces(table, **reference["space"])
        values.append(value @ reference["state"])
        covectors.append(np.stack((da @ reference["state"], dv @ reference["state"]), axis=1))
    if not covectors:
        return np.empty((len(table["points"]), 0)), np.empty((len(table["points"]), 3, 0))
    J = table["surface_jacobian"]
    components = np.linalg.solve(J @ J.transpose(0, 2, 1), -np.stack(covectors, axis=-1))
    return np.stack(values, axis=-1), J.transpose(0, 2, 1) @ components


def load_comparison(field, table, reference_E, currents, *, lower):
    """Apply the full forward load, including Hall, and compare E_t."""
    x = table["points"]
    n = x / (INNER if lower else OUTER)
    _, homogeneous, drive = boundary_electric(
        field,
        x,
        np.cross(n[..., None], currents, axis=1),
        sheet_current=currents if lower else None,
    )
    total_E = homogeneous + drive[..., None]
    total_E -= n[..., None] * np.einsum("pc,pci->pi", n, total_E)[:, None]
    electric = np.concatenate((reference_E, total_E), axis=-1)
    weights = table["weights"]
    difference = total_E[..., :, None] - reference_E[..., None, :]
    stats = dict(
        reference_electric_squared=np.einsum("pci,pci,p->i", reference_E, reference_E, weights),
        state_electric_squared=np.einsum("pci,pci,p->i", total_E, total_E, weights),
        error_squared=np.einsum("pcij,pcij,p->ij", difference, difference, weights),
    )
    return electric, stats


def lower_comparison(h, geometry, references, states, rule, *, inverse_degree):
    """Pair all lower tests; keep explicit chart error budgets."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if int(trial["lower_potential_degree"]) or "lower_potential_harmonics" in trial:
        raise ValueError("This comparison uses the current regional lower trial.")
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    count = len(references) + states.shape[1]
    raw = np.zeros((len(trial["lower_interface_coordinates"]), count))
    work_trial = dict(trial, lower_interface_coordinates=eye_array(len(raw)))
    field, budget, ring_errors = igrf_snapshot(), {}, []
    regular, logarithmic = saved_current_coordinates(h)
    nr, P, M = len(references), int(h["current_degree"]), int(h["current_longitude_degree"])
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    # Signed source/voltage integrals are independent of the Green or
    # Poisson reconstruction. Keep every chart and each line separate.
    source_work = np.zeros((6, len(regular), nr + 1))
    log_work = np.zeros((4, len(logarithmic), nr + 1))
    phi_integral, area = np.zeros(nr), 0.0
    samples, charge = sheet_electric_fields(
        h,
        geometry,
        states,
        *rule,
        qtest=np.zeros(len(h["steady"]) - first),
        total_current=True,
        degree=inverse_degree,
    )
    tables = (
        (a, wa, wlog, dict(table, weights=W))
        for chart in CHARTS
        for (a, wa, *_, W, table), wlog in zip(
            lower_source_rings(trial, geometry, chart, rule[0], rule[2], rule[3]),
            lower_source_rule(trial, chart, rule[0], rule[3])[2],
            strict=True,
        )
    )

    def electric_samples():
        nonlocal area
        for (chart, q, dual, n, W, K, _), (a, wa, wlog, table) in zip(
            samples, tables, strict=True
        ):
            phi, Eref = reference_fields(table, references)
            phi_integral[:] += W @ phi
            area += W.sum()
            patch, (region, leg) = CHARTS.index(chart), chart
            v = table["labels"][:, 1]
            profile = current_flux_density(
                geometry[region]["boundaries"][INNER],
                a,
                v,
                radial_degree=0,
                longitude_degree=M,
                cap_profile="grazing",
            )
            phi_constant = np.column_stack((phi, np.ones(len(phi))))
            t = 2 * np.sin(a) - 1 if region == "cap" else 2 * np.sin(a) ** 2 - 1
            k = 1 + leg if region == "cap" else 0
            sign = 1 - 2 * leg
            source_work[patch, k * size : (k + 1) * size] -= (
                legvander(t, P)[0, :, None, None] * (profile.T @ phi_constant)[None]
            ).reshape(size, nr + 1) * (sign * wa * 2 * np.pi / rule[2])
            if region == "closed":
                log_work[patch] -= (profile[:, : len(logarithmic)].T @ phi_constant) * (
                    sign * wlog * 2 * np.pi / rule[2]
                )
            E, stats = load_comparison(field, table, Eref, K, lower=True)
            ring_errors.append(
                np.r_[
                    patch,
                    a,
                    W.sum(),
                    stats["reference_electric_squared"],
                    stats["error_squared"].ravel(),
                ]
            )
            key = f"{chart[0]}-{chart[1]}"
            if key not in budget:
                budget[key] = {name: np.zeros_like(value) for name, value in stats.items()}
            for name, value in stats.items():
                budget[key][name] += value
            raw[:] += potential_work_moments(
                work_trial, geometry, table, trial["projection"], E, lower=True
            )
            yield chart, q, dual, n, W, E

    potentials = surface_poisson(
        electric_samples(), *rule[:3], source="electric", degree=inverse_degree
    )
    work = np.zeros((len(h["steady"]), count))
    work[:lower] = trial["lower_interface_coordinates"].T @ raw
    work[first:] = current_work_moments(h, geometry, potentials, rule, degree=inverse_degree)
    v = 2 * np.pi * np.arange(rule[2]) / rule[2]
    labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
    points, _ = tube_jacobian(geometry["cap"], labels)
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, M)
    for leg in (0, 1):
        table = dict(
            points=points[:, leg],
            labels=labels,
            region=np.ones(len(v), dtype=int),
            leg=np.full(len(v), leg),
        )
        phi = np.column_stack(
            [voltage.potential_traces(table, **r["space"])[0] @ r["state"] for r in references]
        )
        phi_constant = np.column_stack((phi, np.ones(len(v))))
        source_work[4 + leg, 3 * size + leg * width : 3 * size + (leg + 1) * width] -= (
            profile.T @ (((1 - 2 * leg) * flux * 2 * np.pi / rule[2])[:, None] * phi_constant)
        )
    source_by_chart = np.einsum("ij,pif->pjf", regular, source_work)
    source_by_chart[:4] += np.einsum("ij,pif->pjf", logarithmic, log_work)
    # The same mean-free source as the Poisson inverse; its small
    # total charge is retained as evidence, not silently discarded.
    mean_phi = phi_integral / area
    transport = np.zeros((len(h["steady"]), nr))
    transport[first:] = (
        source_by_chart[..., :nr].sum(axis=0)
        - source_by_chart[..., -1].sum(axis=0)[:, None] * mean_phi
    )
    return (
        work,
        budget,
        dict(
            potentials=potentials,
            charge=charge,
            transport_work=transport,
            source_work_by_chart=source_by_chart,
            mean_phi=mean_phi,
            ring_errors=np.array(ring_errors),
        ),
    )


def upper_comparison(h, geometry, references, states, rule, *, workers=1, checkpoint=None):
    """Direct Green pairings across the upper grazing curve."""
    from experiments.igrf.boundary_geometry import potential_boundary_modes

    order, nv, source_order = rule
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    # Split the actual magnetic and reference-voltage knots in the
    # quadrature's mu=sin(angle), not either spline's own coordinate.
    breaks = np.empty(0)
    if "upper_spline_intervals" in trial:
        basis = splines(int(trial["upper_spline_intervals"]), int(trial["upper_spline_degree"]))
        breaks = np.sin(np.pi / 2 * np.unique(basis.t)[1:-1])
    for reference in references:
        k = reference["space"]["intervals"]
        knots = np.arange(1, k) / k
        breaks = np.union1d(breaks, np.sqrt(knots * (2 - knots)))
    table = chart_quadrature(
        geometry,
        "upper",
        order=order,
        longitudes=nv,
        coordinate="endpoint_mu",
        radial_breakpoints=breaks,
    )
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    current_count = h["current_amplitudes"].shape[1]
    base, cap = h["coordinates"].shape[1], 2 * h["cap_coordinates"].shape[1]
    current_columns = np.r_[np.arange(base), np.arange(current_count - cap, current_count)]
    indices = np.r_[np.arange(lower, first), first + current_columns]
    work = np.zeros((len(h["steady"]), len(references) + states.shape[1]))
    field, budget = igrf_snapshot(), {}
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)

    def evaluate(j):
        path = None if checkpoint is None else checkpoint / f"longitude-{j:03d}.npz"
        if path is not None and path.exists():
            if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError(f"Changed upper work checkpoint: {path}")
            with np.load(path) as z:
                part = {
                    k: {name: np.asarray(value) for name, value in row.items()}
                    for k, row in json.loads(str(z["budget"])).items()
                }
                return z["work"], part
        rows = membership == j
        sample = {k: v[rows] for k, v in table.items()}
        _, jacobian = tube_jacobian(geometry["cap"], sample["labels"])
        sample["surface_jacobian"] = jacobian[np.arange(len(jacobian)), :2, sample["leg"]]
        B = np.concatenate(
            (
                potential_boundary_modes(
                    trial, geometry, sample, trial["projection"], lower=False
                ),
                upper_current_fields(
                    geometry,
                    sample,
                    h,
                    order=source_order,
                    cap_longitude_degree=int(h["cap_longitude_degree"]),
                )[..., current_columns],
            ),
            axis=-1,
        )
        loads = -np.cross(sample["points"][..., None] / OUTER, B, axis=1)
        state_loads = loads @ states[indices]
        _, Eref = reference_fields(sample, references)
        E, _ = load_comparison(field, sample, Eref, state_loads, lower=False)
        contribution = np.einsum("pci,pcj,p->ij", loads, E, sample["weights"], optimize=True)
        part_budget = {}
        for leg in (0, 1):
            take = sample["leg"] == leg
            part = {k: v[take] for k, v in sample.items()}
            _, stats = load_comparison(field, part, Eref[take], state_loads[take], lower=False)
            part_budget[f"cap-{leg}"] = stats
        if path is not None:
            encoded = json.dumps(
                {
                    k: {name: value.tolist() for name, value in row.items()}
                    for k, row in part_budget.items()
                },
                allow_nan=False,
            )
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(pending, work=contribution, budget=np.array(encoded))
            pending.replace(path)
            path.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(path))) + "\n")
        return contribution, part_budget

    def accumulate(j, contribution, part_budget):
        work[indices] += contribution
        for key, row in part_budget.items():
            if key not in budget:
                budget[key] = {name: np.zeros_like(value) for name, value in row.items()}
            for name, value in row.items():
                budget[key][name] += value
        if (j + 1) % 8 == 0 or j == nv - 1:
            print("Upper reference comparison", j + 1, "/", nv, flush=True)

    if workers == 1:
        for j in range(nv):
            accumulate(j, *evaluate(j))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, nv, workers):
                batch = range(start, min(start + workers, nv))
                for j, result in zip(batch, pool.map(evaluate, batch), strict=True):
                    accumulate(j, *result)
    return work, budget, {}


def main():
    """Save fixed-space comparisons, never a new physical trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--voltage", type=Path, nargs="+", required=True)
    parser.add_argument("--boundary", choices=("lower", "upper"), required=True)
    parser.add_argument("--rule", type=int, nargs="+", required=True)
    parser.add_argument(
        "--inverse-degree", type=int, help="Lower source degree; otherwise use the solve's record."
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    if len(args.rule) != (4 if args.boundary == "lower" else 3) or min(args.rule) < 2:
        parser.error("Use K:M:NV:Q below or Q:NV:SOURCE above.")
    if args.workers < 1 or (args.boundary == "lower" and args.workers != 1):
        parser.error("Use one worker below; independent upper longitudes may use more.")
    verify_worker_environment(args.workers)
    h, geometry, parent = read_steady(args.steady)
    inverse_degree = args.inverse_degree
    if args.boundary == "lower":
        if inverse_degree is None:
            inverse_degree = parent.get("lower_inverse_degree")
        if inverse_degree is None or inverse_degree < 1:
            parser.error("Supply --inverse-degree when the lower solve has no recorded degree.")
    elif inverse_degree is not None:
        parser.error("The direct Green upper comparison has no source-inverse degree.")
    references, paths = (
        [],
        [args.steady, args.steady.with_suffix(".json"), Path(parent["geometry"])],
    )
    for path in args.voltage:
        arrays = path.with_suffix(".npz")
        references.append(read_reference(path, parent["provenance"][parent["geometry"]]))
        paths += [path, arrays]
    states = h["steady"][:, None]
    paths += [Path(__file__), *sorted(Path("scripts/tools").glob("check_igrf_*.py"))]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            sheet_electric_fields,
            surface_poisson,
            current_work_moments,
            potential_work_moments,
            voltage.potential_traces,
            read_reference,
            upper_current_fields,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    started = perf_counter()
    if args.boundary == "lower":
        work, budget, extra = lower_comparison(
            h, geometry, references, states, args.rule, inverse_degree=inverse_degree
        )
    else:
        directory = args.output.with_suffix(".parts")
        directory.mkdir(exist_ok=True)
        signature = dict(provenance=provenance, rule=args.rule)
        manifest = directory / "inputs.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != signature:
                parser.error("Changed upper comparison; use a fresh output.")
        elif any(directory.iterdir()):
            parser.error("Unidentified upper-work checkpoint directory.")
        else:
            manifest.write_text(json.dumps(signature, indent=2) + "\n")
        work, budget, extra = upper_comparison(
            h, geometry, references, states, args.rule, workers=args.workers, checkpoint=directory
        )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed comparison input: {path}")
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays, work=work, **extra)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        physical_equilibrium=True,
        norm="Tangential electric L2; requires independent quadrature control.",
        options={
            k: str(v) if isinstance(v, Path) else [str(p) for p in v] if k == "voltage" else v
            for k, v in vars(args).items()
        },
        steady_sha256=parent["sha256"],
        geometry=parent["geometry"],
        work_columns="reference tangential E; state tangential E",
        lower_inverse_degree=inverse_degree,
        budget={
            k: {name: value.tolist() for name, value in row.items()} for k, row in budget.items()
        },
        sha256=digest(arrays),
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Reference comparison", args.boundary, report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
