"""Compare prepared closed-FAC currents with independent Green fields.

Probe both hemispheres on three rings, off the work mesh.
Retain every polynomial/Fourier column and
separate Green quadrature changes from Poisson discretization changes.
The full-state mode instead compares independent Poisson reconstructions
with saved direct-Green fields on the SAME solved state and probe paths.
Neither mode re-solves the equations or certifies a trajectory.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_local_sources import direct_closed_gradients, sheet_gradients
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import INNER, OUTER, boundary_electric, igrf_snapshot, read_steady
from steady_mapping_spectrum import endpoint_tables


def solved_source_check(work_paths, spatial_path, output):
    """Compare lower strips and the worst closed ribbon unchanged."""
    reports = [json.loads(path.read_text()) for path in work_paths]
    steady = Path(reports[0]["options"]["steady"])
    h, geometry, parent = read_steady(steady)
    spatial = json.loads(spatial_path.read_text())
    state_path = spatial_path.with_suffix(".npz")
    if (
        not spatial["complete"]
        or spatial["reference_sha256"] != parent["sha256"]
        or digest(state_path) != spatial["states_sha256"]
    ):
        raise ValueError("Use complete Green observations of the same unchanged state.")
    with np.load(state_path) as saved:
        selected = np.flatnonzero(np.all(saved["states"] == h["steady"][:, None], axis=0))
    if len(selected) != 1:
        raise ValueError("The physical comparison must identify one exact saved state.")
    column = int(selected[0])
    case = spatial["cases"][column]
    worst = max(
        (r for r in spatial["ribbons"] if r["case"] == case and r["region"] == "closed"),
        key=lambda r: abs(r["ribbon_defect_V"]),
    )
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    free = lower_potential_coefficients(
        trial, trial["projection"], h["steady"][: int(trial["upper_interface_start"]), None]
    )
    field, unit = igrf_snapshot(), MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    provenance = {str(p): digest(p) for p in [steady, spatial_path, state_path, *work_paths]}
    values, records = {}, []
    for index, (path, work) in enumerate(zip(work_paths, reports, strict=True)):
        if work["steady_sha256"] != parent["sha256"] or work["options"]["source"] != "independent":
            raise ValueError("Only independently reconstructed sources of this state apply.")
        prepared = path.with_suffix(".parts") / "field.npz"
        provenance[str(prepared)] = digest(prepared)
        with np.load(prepared) as saved:
            coeff = saved["coeff"]
        strips, footpoints = [], {}
        for number, strip in enumerate(spatial["strips"]):
            samples = Path(strip["field_file"])
            provenance[str(samples)] = digest(samples)
            if provenance[str(samples)] != strip["field_sha256"]:
                raise ValueError("Changed direct-Green probe fields.")
            with np.load(samples) as saved:
                table = {
                    k: saved[k] for k in ("points", "labels", "region", "leg", "surface_jacobian")
                }
                grad = sheet_gradients(coeff, work["options"]["field_rule"], table)
                current = grad[..., 0] + np.cross(table["points"] / INNER, grad[..., 1])
                _, free_grad = lower_potential_traces(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    coefficients=free,
                    include_scalar=False,
                )
                current += np.cross(table["points"] / INNER, free_grad[..., 0])
                _, E, _ = boundary_electric(
                    field, table["points"], current[..., None], sheet_current=current[..., None]
                )
                E = E[..., 0]
                difference = E - saved["electric"][..., column]
                circulation = (
                    unit * saved["incidence"].T @ np.einsum("pc,pc->p", E, saved["tangent"])
                )
                change = (
                    unit
                    * saved["incidence"].T
                    @ np.einsum("pc,pc->p", difference, saved["tangent"])
                )
                strips.append(
                    dict(
                        longitude=strip["longitude"],
                        leg=strip["leg"],
                        electric_relative_change=float(
                            np.linalg.norm(difference)
                            / np.linalg.norm(saved["electric"][..., column])
                        ),
                        circulation_V=circulation.tolist(),
                        circulation_change_V=change.tolist(),
                    )
                )
                values[f"rule{index}_strip{number}_electric"] = E
                values[f"rule{index}_strip{number}_current"] = current
                if strip["longitude"] == worst["longitude"]:
                    patches = [r["apex_bounds"] for r in strip["rows"] if r["case"] == case]
                    patch = patches.index(worst["apex_bounds"])
                    mask = saved["incidence"][:, patch] != 0
                    a, v = table["labels"][:, :2].T
                    sides = (
                        v == v[mask].min(),
                        v == v[mask].max(),
                        a == a[mask].min(),
                        a == a[mask].max(),
                    )
                    mask &= sides[worst["side"]]
                    dl = saved["tangent"][mask] * saved["incidence"][mask, patch, None]
                    footpoints[strip["leg"]] = float(unit * np.sum(E[mask] * dl))
        records.append(
            dict(
                work_check=str(path),
                source_rule=work["options"]["field_rule"],
                strips=strips,
                worst_closed_ribbon_V=footpoints[0] - footpoints[1],
            )
        )
        print("Full-state source control", records[-1], flush=True)
    np.savez_compressed(output.with_suffix(".npz"), **values)
    output.write_text(
        json.dumps(
            dict(
                scope="Source accuracy on fixed solved fields; not convergence of the model.",
                full_model_accepted=False,
                case=case,
                reference_sha256=parent["sha256"],
                green_ribbon=worst,
                rows=records,
                provenance=provenance,
                fields_sha256=digest(output.with_suffix(".npz")),
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    """Observe the same unit currents with two independent inverses."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--sources", type=Path, nargs="+")
    modes.add_argument(
        "--work-checks", type=Path, nargs="+", help="Completed independent full-state work checks."
    )
    parser.add_argument(
        "--spatial-check", type=Path, help="Saved direct-Green state observations."
    )
    parser.add_argument("--orders", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve earlier source observations; use a fresh output.")
    if args.work_checks is not None:
        if args.spatial_check is None:
            parser.error("Full-state sources require the matching spatial check.")
        solved_source_check(args.work_checks, args.spatial_check, args.output)
        return
    if args.spatial_check is not None:
        parser.error("A spatial check applies only to full-state sources.")
    metadata = [json.loads(p.with_suffix(".json").read_text()) for p in args.sources]
    first = metadata[0]
    geometry_path = Path(first["geometry"])
    geometry = load_tube_geometry(geometry_path)
    if digest(geometry_path) != first["geometry_sha256"]:
        parser.error("Changed source geometry.")
    coefficients = []
    for path, report in zip(args.sources, metadata, strict=True):
        if digest(path) != report["sha256"] or any(
            report[k] != first[k] for k in ("geometry_sha256", "current_m", "degrees")
        ):
            parser.error("Compare identical physical source spaces and geometry.")
        with np.load(path) as saved:
            coefficients.append(saved["coeff"])
    values, records = {}, []
    for ring, offset in enumerate((-0.25, -0.075, -0.0125)):
        for leg, (table, _, _) in enumerate(
            endpoint_tables(geometry, OUTER + offset, np.array([0.31, 1.73, 4.91]), cap_leg=1)
        ):
            green = [
                direct_closed_gradients(
                    geometry, table, order, first["current_m"], degrees=first["degrees"]
                )
                for order in args.orders
            ]
            poisson = [
                sheet_gradients(c, r["rule"], table)
                for c, r in zip(coefficients, metadata, strict=True)
            ]
            reference = green[-1]
            scale = np.linalg.norm(reference)
            column_scale = np.linalg.norm(reference, axis=(0, 1))
            record = dict(
                apex_offset=offset,
                leg=leg,
                green_relative_changes=[
                    float(np.linalg.norm(g - reference) / scale) for g in green[:-1]
                ],
                poisson_relative_errors=[
                    float(np.linalg.norm(g - reference) / scale) for g in poisson
                ],
                poisson_column_relative_errors=[
                    (np.linalg.norm(g - reference, axis=(0, 1)) / column_scale).tolist()
                    for g in poisson
                ],
            )
            records.append(record)
            values.update(
                {
                    f"ring{ring}_leg{leg}_{name}": np.asarray(value)
                    for name, value in (
                        ("green", green),
                        ("poisson", poisson),
                        ("points", table["points"]),
                    )
                }
            )
            print(
                "Source check",
                offset,
                leg,
                record["poisson_relative_errors"],
                "Green change",
                record["green_relative_changes"],
                flush=True,
            )
    np.savez_compressed(args.output.with_suffix(".npz"), **values)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                orders=args.orders,
                sources={str(p): r["sha256"] for p, r in zip(args.sources, metadata, strict=True)},
                geometry_sha256=first["geometry_sha256"],
                degrees=first["degrees"],
                source_rules=[r["rule"] for r in metadata],
                rows=records,
                fields_sha256=digest(args.output.with_suffix(".npz")),
                executed_source=Path(__file__).read_text(),
                evaluator_source=Path(direct_closed_gradients.__code__.co_filename).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
