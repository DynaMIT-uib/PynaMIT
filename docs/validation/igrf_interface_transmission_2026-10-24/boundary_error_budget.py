"""Separate fixed-state boundary errors without changing the equations.

Compare physical Green fields, the source inverse used in the work,
and the measured electric Hodge reconstruction on identical paths.
Vary path and source quadrature independently. Late-iterate differences
measure solver sensitivity, not a rigorous bound on all unsolved modes.
No observed voltage is used to modify a solution.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import sheet_current_potentials
from closed_hodge_check import hodge_fields
from experiments.igrf.boundary_geometry import potential_boundary_modes
from lower_work_fields import digest
from patch_grid import patch_grid
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import boundary_electric
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_closure_check import read_work_hodge
from steady_ribbon_checks import upper_endpoint_samples, upper_geometry

UNIT = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def edge_voltages(table, electric, *, upper=False):
    """Four oriented edge integrals summing to the circulation."""
    a, v = table["labels"][:, :2].T
    # Chart angle jumps at the separator; apex radius is continuous.
    u = np.where(
        table["region"] == 0, INNER + (OUTER - INNER) * np.sin(a) ** 2, OUTER / np.cos(a) ** 2
    )
    masks = (v == v.min(), v == v.max(), u == u.min(), u == u.max())
    tangent = table["upper_tangent" if upper else "tangent"]
    return UNIT * np.stack(
        [np.einsum("pc...,pc->...", electric[mask], tangent[mask]) for mask in masks]
    )


def iterate_differences(report, final, steps):
    """Use saved directions in their original physical coordinates."""
    last = np.asarray(report["history"][-1]["correction_coefficients"])
    parts = Path(report["final_work_checkpoint"]).parent
    directions = []
    for i in range(len(last)):
        path = parts / f"direction-{i + 1}.npz"
        if digest(path) != report["work_checkpoints"][str(path)]:
            raise ValueError("Changed saved solver direction.")
        with np.load(path) as saved:
            directions.append(saved["state"])
    directions = np.column_stack(directions)
    states = [final]
    for step in steps:
        previous = np.asarray(report["history"][step]["correction_coefficients"])
        difference = -last.copy()
        difference[: len(previous)] += previous
        states.append(directions @ difference)
    return np.column_stack(states)


def hodge_voltages(table, cf, df):
    """Compare direct and reconstructed fields on identical edges."""
    direct = edge_voltages(table, table["electric"][..., -1])
    pieces = edge_voltages(table, np.concatenate((cf, df), axis=-1))
    return dict(
        direct_edges_V=direct.tolist(),
        hodge_edges_V=pieces.tolist(),
        direct_loop_V=float(direct.sum()),
        hodge_loop_V=float(pieces.sum()),
        reconstruction_edge_error_V=(pieces.sum(axis=-1) - direct).tolist(),
    )


def ribbon_components(table, cf, df, *, upper_hodge=None):
    """Separate a cap ribbon without identifying a Hodge field with E.

    V_upper - V_lower = (V_upper - V_CF) - V_DF
                        + (V_CF + V_DF - V_lower).
    The last term measures lower reconstruction error. The upper field
    is still the full physical load, not its curl-free part. Keep the
    signed terms: cancellation is not convergence of either equation.
    """
    lower = edge_voltages(table, table["electric"])
    upper = edge_voltages(table, table["upper_electric"], upper=True)
    cf_voltage, df_voltage = edge_voltages(table, cf), edge_voltages(table, df)
    result = dict(
        lower_edges_V=lower.tolist(),
        upper_edges_V=upper.tolist(),
        ribbon_V=(upper - lower).tolist(),
        upper_minus_lower_cf_V=(upper - cf_voltage).tolist(),
        minus_lower_df_V=(-df_voltage).tolist(),
        lower_reconstruction_error_V=(cf_voltage + df_voltage - lower).tolist(),
    )
    if upper_hodge is not None:
        upper_cf, upper_df = (edge_voltages(table, e, upper=True) for e in upper_hodge)
        result.update(
            cf_endpoint_difference_V=(upper_cf - cf_voltage).tolist(),
            plus_upper_df_V=upper_df.tolist(),
            upper_reconstruction_error_V=(upper - upper_cf - upper_df).tolist(),
        )
    return result


def endpoint_attribution(validation, output):
    """Replay a seed/final comparison from saved fields and work audits.

    Reuse both evaluated Hodge fields, with an exact state match. Split
    lower load changes into free-potential and remaining sheet-current
    contributions. No state or field is fitted; no new Green integral
    or coupled solve is performed.
    """
    from upper_chart_hodge import CHARTS as UPPER_CHARTS
    from upper_chart_hodge import meridian as upper_meridian

    if output.exists():
        raise ValueError("Preserve evidence; choose a fresh output.")
    observed = json.loads(validation.read_text())
    if not observed["checks_complete"] or observed["dynamic_solve"]:
        raise ValueError("Use completed steady boundary observations.")
    state_path = Path(observed["options"]["steady"])
    h, geometry, solved = read_steady(state_path)
    if solved["sha256"] != observed["reference_sha256"]:
        raise ValueError("The work and observations must describe the same state.")
    states_path = Path(observed["states"])
    if digest(states_path) != observed["states_sha256"]:
        raise ValueError("Changed observed state batch.")
    with np.load(states_path) as saved:
        states = saved["states"]
    if states.shape != (len(h["steady"]), 2):
        raise ValueError("This attribution compares the seed and final states only.")
    np.testing.assert_array_equal(states[:, -1], h["steady"])
    inputs = [validation, state_path, state_path.with_suffix(".json"), states_path]
    coefficients, upper_coefficients = [], []
    for column, key in enumerate(("seed_work_checkpoint", "final_work_checkpoint")):
        path = Path(solved[key])
        if digest(path) != solved["work_checkpoints"][str(path)]:
            raise ValueError("Changed saved physical work.")
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved["state"], states[:, column])
            if not saved["driven"]:
                raise ValueError("Use the total driven states, not correction directions.")
            coefficients.append(saved["potentials"])
            if "physical_upper_work_rule" in solved:
                upper_coefficients.append(saved["upper_potentials"])
        inputs.append(path)
    # Hodge columns are all CF fields, then all DF fields.
    coefficients = np.concatenate(coefficients, axis=-1)[..., [0, 2, 1, 3]]
    if upper_coefficients:
        upper_coefficients = np.concatenate(upper_coefficients, axis=-1)[..., [0, 2, 1, 3]]
    k, m, _, _ = solved["physical_work_rule"]
    trial = {key.removeprefix("trial_"): v for key, v in h.items() if key.startswith("trial_")}
    field, checks = igrf_snapshot(), []
    provenance = {str(p): digest(p) for p in inputs}
    provenance[str(Path(solved["geometry"]))] = digest(Path(solved["geometry"]))
    # Verify the sources that generated the fields, not an old summary
    # script's text. This diagnostic changes reductions only.
    for name, expected in observed["provenance"].items():
        if name.endswith(".py"):
            if digest(Path(name)) != expected:
                raise ValueError(f"Changed observation source: {name}")
            provenance[name] = expected
    for source in (Path(__file__), Path(hodge_fields.__code__.co_filename)):
        provenance[str(source)] = digest(source)
    for record in observed["observations"]:
        path = Path(record["path"])
        if digest(path) != record["sha256"]:
            raise ValueError("Changed saved physical endpoint fields.")
        provenance[str(path)] = record["sha256"]
        with np.load(path) as saved:
            table = dict(saved)
        if "upper_electric" not in table:
            continue
        _, cf, df = hodge_fields(
            coefficients, table, k, m, degree=solved.get("lower_inverse_degree", 3)
        )
        upper = None
        if "physical_upper_work_rule" in solved:
            _, upper_cf, upper_df = hodge_fields(
                upper_coefficients,
                upper_geometry(geometry, table),
                *solved["physical_upper_work_rule"][:2],
                charts=UPPER_CHARTS,
                coordinate=upper_meridian,
                radius=OUTER,
                degree=solved.get("upper_inverse_degree", 3),
            )
            upper = upper_cf, upper_df
        free = potential_boundary_modes(
            trial,
            geometry,
            table,
            trial["projection"],
            lower=True,
            amplitudes=states[: int(trial["upper_interface_start"])],
        )
        remaining = table["current"] - free
        _, electric, drive = boundary_electric(
            field,
            table["points"],
            np.concatenate((free, remaining), axis=-1),
            sheet_current=np.concatenate((free, remaining), axis=-1),
        )
        free_electric, remaining_electric = np.split(electric, 2, axis=-1)
        np.testing.assert_allclose(
            free_electric + remaining_electric + drive[..., None],
            table["electric"],
            rtol=1e-12,
            atol=1e-14 * np.max(abs(table["electric"])),
        )
        checks.append(
            dict(
                observation=str(path),
                **ribbon_components(table, cf, df, upper_hodge=upper),
                lower_free_potential_edges_V=edge_voltages(table, free_electric).tolist(),
                lower_remaining_current_edges_V=edge_voltages(table, remaining_electric).tolist(),
                lower_drive_edges_V=edge_voltages(table, drive).tolist(),
            )
        )
    for name, expected in provenance.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed attribution input: {name}")
    output.write_text(
        json.dumps(
            dict(
                scope=endpoint_attribution.__doc__,
                full_model_accepted=False,
                changes_state=False,
                cases=observed["cases"],
                edge_order=["longitude-low", "longitude-high", "apex-low", "apex-high"],
                hodge_rule=solved["physical_work_rule"],
                lower_inverse_degree=solved.get("lower_inverse_degree", 3),
                upper_hodge_rule=solved.get("physical_upper_work_rule"),
                upper_inverse_degree=solved.get("upper_inverse_degree"),
                checks=checks,
                provenance=provenance,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def replay_hodge_summaries(report_path, output):
    """Recompute reductions while retaining saved-field provenance.

    This repairs the crossing-edge partition in the initial diagnostic.
    No physical field, inverse, solve or quadrature is recomputed. The
    original report remains intact; only a fresh summary is written.
    """
    if output.exists():
        raise ValueError("Preserve evidence; choose a fresh output.")
    report = json.loads(report_path.read_text())
    if not report.get("complete", False):
        raise ValueError("Replay only a completed field diagnostic.")
    validation = Path(report["options"]["validation"])
    if digest(validation) != report["provenance"][str(validation)]:
        raise ValueError("Changed saved observation manifest.")
    observations = {
        r["path"]: r["sha256"] for r in json.loads(validation.read_text())["observations"]
    }
    for row in report["checks"]:
        path = Path(row["arrays"])
        if digest(path) != row["sha256"]:
            raise ValueError(f"Changed saved fields: {path}")
        if not row["name"].startswith("hodge-"):
            continue
        observation = Path(row["observation"])
        if digest(observation) != observations[str(observation)]:
            raise ValueError("Changed saved physical path.")
        with np.load(observation) as table, np.load(path) as fields:
            row.update(hodge_voltages(table, fields["cf"], fields["df"]))
    report["summary_replay"] = dict(
        scope="Recomputed Hodge edge reductions only; original field provenance is unchanged.",
        input=str(report_path),
        input_sha256=digest(report_path),
        source=str(Path(__file__)),
        source_sha256=digest(Path(__file__)),
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    """Separate integration, reconstruction and solver sensitivities."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation", type=Path)
    source.add_argument(
        "--replay-summary", type=Path, help="Recompute Hodge reductions of saved fields."
    )
    source.add_argument(
        "--endpoint-attribution",
        type=Path,
        help="Separate seed/final cap ribbon contributions from saved fields and audits.",
    )
    parser.add_argument("--longitude", type=float, default=4.6)
    parser.add_argument("--rules", nargs="*", default=["12:32", "24:32", "24:48"])
    parser.add_argument("--iterate-steps", type=int, nargs="*", default=[8, 9])
    parser.add_argument("--inverse-rule", type=int, nargs=4)
    parser.add_argument(
        "--inverse-degree", type=int, help="Default: the source-inverse degree of the saved solve."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".parts").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    if args.replay_summary is not None:
        replay_hodge_summaries(args.replay_summary, args.output)
        return
    if args.endpoint_attribution is not None:
        endpoint_attribution(args.endpoint_attribution, args.output)
        return
    rules = [tuple(map(int, r.split(":"))) for r in args.rules]
    if any(len(r) != 2 or min(r) < 2 for r in rules):
        parser.error("Use path:source orders of at least two.")
    observed = json.loads(args.validation.read_text())
    state_path = Path(observed["options"]["steady"])
    h, geometry, solved = read_steady(state_path)
    if solved["sha256"] != observed["reference_sha256"]:
        parser.error("Observe the exact completed solution.")
    hodge, audit = read_work_hodge(state_path.with_suffix(".json"), h["steady"], solved["sha256"])
    k, m, _, _, coeff = hodge
    degree = solved.get("lower_inverse_degree", 3)
    inverse_degree = degree if args.inverse_degree is None else args.inverse_degree
    provenance = dict(observed["provenance"])
    provenance.update({str(p): digest(p) for p in (args.validation, audit, Path(__file__))})
    # Verify sources before using fields recorded by another run.
    for name, expected in provenance.items():
        if name.endswith(".py") and digest(Path(name)) != expected:
            raise ValueError(f"Changed observation source: {name}")
    directory = args.output.with_suffix(".parts")
    directory.mkdir()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()},
        state_sha256=solved["sha256"],
        provenance=provenance,
        checks=[],
    )
    started = perf_counter()

    def save(name, record, **arrays):
        path = directory / (name + ".npz")
        np.savez_compressed(path, **arrays)
        result["checks"].append(dict(name=name, **record, arrays=str(path), sha256=digest(path)))
        result["elapsed_seconds"] = perf_counter() - started
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(name, record, "seconds", round(result["elapsed_seconds"], 1), flush=True)

    tables = []
    for item in observed["observations"]:
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError("Changed saved physical path.")
        with np.load(path) as saved:
            table = dict(saved)
        _, cf, df = hodge_fields(coeff, table, k, m, degree=degree)
        record = dict(observation=str(path), **hodge_voltages(table, cf, df))
        save("hodge-" + path.stem, record, cf=cf, df=df)
        if np.all(table["region"] == 1) and np.isclose(
            table["labels"][:, 1].mean(), args.longitude, atol=1e-12, rtol=0
        ):
            tables.append(table)
    tables.sort(key=lambda t: t["leg"][0])
    if len(tables) != 2:
        raise ValueError("Select one existing cap patch with both legs.")
    trial = {key.removeprefix("trial_"): v for key, v in h.items() if key.startswith("trial_")}
    field = igrf_snapshot()
    if args.inverse_rule:
        first = (
            int(trial["upper_interface_start"]) + trial["upper_potential_coordinates"].shape[-1]
        )
        C, charge, _, _ = sheet_current_potentials(
            h,
            geometry,
            h["steady"][:, None],
            *args.inverse_rule,
            qtest=np.zeros(len(h["steady"]) - first),
            degree=inverse_degree,
        )
        for leg, table in enumerate(tables):
            _, cf, df = hodge_fields(
                C[..., 1:], table, *args.inverse_rule[:2], degree=inverse_degree
            )
            free = potential_boundary_modes(
                trial,
                geometry,
                table,
                trial["projection"],
                lower=True,
                amplitudes=h["steady"][: int(trial["upper_interface_start"]), None],
            )
            K = cf + df + free
            E = boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
            direct = edge_voltages(table, table["electric"][..., -1])
            reconstructed = edge_voltages(table, E)
            save(
                f"inverse-leg{leg}",
                dict(
                    rule=args.inverse_rule,
                    degree=inverse_degree,
                    direct_edges_V=direct.tolist(),
                    inverse_edges_V=reconstructed.tolist(),
                    source_inverse_error_V=(reconstructed - direct).tolist(),
                ),
                electric=E,
                source_coefficients=C,
                charge=charge,
            )
    states = iterate_differences(solved, h["steady"], args.iterate_steps) if rules else None
    drive = np.r_[1.0, np.zeros(len(args.iterate_steps))]
    intervals = int(trial["lower_interface_intervals"])
    native = np.arange(1, intervals) / intervals
    knots = (
        np.union1d(native, trial["lower_closed_knots"]),
        np.union1d(native, trial.get("lower_cap_knots", ())),
    )
    for path_order, source_order in rules:
        legs = []
        for leg in (0, 1):
            table, tangent, incidence, _ = patch_grid(
                geometry,
                leg,
                [1.5125, 1.575],
                (args.longitude - np.pi / 48, args.longitude + np.pi / 48),
                knots,
                order=path_order,
            )
            table["tangent"] = tangent * incidence[:, :1]
            legs.append(table)
        table = {key: np.concatenate([t[key] for t in legs]) for key in legs[0]}
        K, E, components = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=source_order,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states,
            drive_scale=drive,
        )
        upper = upper_endpoint_samples(
            h,
            geometry,
            field,
            table,
            source_order=source_order,
            amplitudes=states,
            drive_scale=drive,
        )
        table.update(current=K, electric=E, components=components)
        table.update({"upper_" + key: value for key, value in upper.items()})
        for leg in (0, 1):
            samples = {key: v[table["leg"] == leg] for key, v in table.items()}
            lo = edge_voltages(samples, samples["electric"])
            up = edge_voltages(samples, samples["upper_electric"], upper=True)
            save(
                f"path-q{path_order}-s{source_order}-leg{leg}",
                dict(
                    columns=["final", *[f"iterate-{s}-minus-final" for s in args.iterate_steps]],
                    lower_edges_V=lo.tolist(),
                    upper_edges_V=up.tolist(),
                    ribbon_V=(up - lo).tolist(),
                    lower_loop_V=lo.sum(axis=0).tolist(),
                    upper_loop_V=up.sum(axis=0).tolist(),
                    lower_component_edges_V=edge_voltages(samples, samples["components"]).tolist(),
                ),
                **samples,
            )
    for name, expected in provenance.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed diagnostic input: {name}")
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
