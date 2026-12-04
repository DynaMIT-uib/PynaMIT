"""Compare lower source inversion and direct fields on a frozen iterate.

Both evaluations retain identical FACs, sheets, transmission liftings,
free potentials and the forward Hall/Pedersen law. Refine only the
joined-chart Poisson inverse. Compare the seed, new state and their
small difference, keeping all signed edge voltages and circulations.
This is not a new equilibrium or a modification of a running solve.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import UNIT, edge_voltages
from circuit_sheet_work import sheet_current_potentials
from closed_hodge_check import hodge_fields
from experiments.igrf.boundary_geometry import potential_boundary_modes
from lower_work_fields import digest
from scripts.tools.check_igrf_source_solve import boundary_electric
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady


def main():
    """Refine source inversion at fixed magnetic coefficients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--rule", type=int, nargs=4, action="append", default=[])
    parser.add_argument("--degree", type=int, help="Default: the saved inverse degree.")
    parser.add_argument(
        "--direct-source-order",
        type=int,
        nargs="+",
        default=[],
        help="Re-integrate the lower-apex cap arcs with Green quadrature.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.rule and not args.direct_source_order:
        parser.error("Choose inverse rules, direct source orders, or both.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    observed = json.loads(args.validation.read_text())
    state_path = Path(observed["options"]["steady"])
    h, geometry, solved = read_steady(state_path)
    if (
        not observed["checks_complete"]
        or observed["dynamic_solve"]
        or observed["reference_sha256"] != solved["sha256"]
    ):
        parser.error("Use completed observations of this exact steady state.")
    degree = solved["lower_inverse_degree"] if args.degree is None else args.degree
    for k, m, nv, q in args.rule:
        if min(k, q, degree) < 1 or m < 0 or nv <= 2 * m:
            parser.error("Use positive orders and resolved longitude quadrature.")
    states_path = Path(observed["states"])
    if digest(states_path) != observed["states_sha256"]:
        raise ValueError("Changed observed states.")
    with np.load(states_path) as saved:
        states = saved["states"]
    if states.shape != (len(h["steady"]), 2):
        raise ValueError("Compare exactly the recorded seed and final states.")
    np.testing.assert_array_equal(states[:, 1], h["steady"])
    states = np.column_stack((states, states[:, 1] - states[:, 0]))
    paths = [
        args.validation,
        state_path,
        state_path.with_suffix(".json"),
        states_path,
        Path(solved["geometry"]),
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            edge_voltages,
            sheet_current_potentials,
            hodge_fields,
            potential_boundary_modes,
            boundary_electric,
            boundary_values,
            read_steady,
            igrf_snapshot,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    field = igrf_snapshot()
    probes, arrays = [], dict(states=states)
    for j, record in enumerate(observed["observations"]):
        p = Path(record["path"])
        if digest(p) != record["sha256"]:
            raise ValueError("Changed physical path.")
        provenance[str(p)] = record["sha256"]
        with np.load(p) as saved:
            table = dict(saved)
        E = table["electric"]
        E = np.concatenate((E, E[..., 1:] - E[..., :1]), axis=-1)
        free = (
            potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=True, amplitudes=states[:lower]
            )
            if args.rule
            else None
        )
        probes.append((p, table, E, free))
        arrays[f"direct_E_{j}"] = E
    records, started = [], perf_counter()
    for k, m, nv, q in args.rule:
        C = sheet_current_potentials(
            h,
            geometry,
            states,
            k,
            m,
            nv,
            q,
            qtest=np.zeros(len(h["steady"]) - first),
            degree=degree,
        )[0]
        print("Source inverse complete", (k, m, nv, q), perf_counter() - started, flush=True)
        row = dict(rule=(k, m, nv, q), degree=degree, paths=[])
        for j, (p, table, direct_E, free) in enumerate(probes):
            # The unused zero test precedes state CF columns; the
            # state DF liftings follow. Remove only that zero column.
            _, cf, df = hodge_fields(C[..., 1:], table, k, m, degree=degree)
            K = cf + df + free
            _, E, drive = boundary_electric(field, table["points"], K, sheet_current=K)
            np.testing.assert_array_equal(drive, 0)
            old, new = edge_voltages(table, direct_E), edge_voltages(table, E)
            row["paths"].append(
                dict(
                    path=str(p),
                    direct_edges_V=old.tolist(),
                    inverse_edges_V=new.tolist(),
                    inverse_minus_direct_V=(new - old).tolist(),
                    direct_loop_V=old.sum(axis=0).tolist(),
                    inverse_loop_V=new.sum(axis=0).tolist(),
                    relative_field_difference=(
                        np.linalg.norm(E - direct_E, axis=(0, 1))
                        / np.linalg.norm(direct_E, axis=(0, 1))
                    ).tolist(),
                )
            )
            arrays[f"electric_k{k}_m{m}_q{q}_path{j}"] = E
        arrays[f"source_potentials_k{k}_m{m}_q{q}"] = C
        row["elapsed_seconds"] = perf_counter() - started
        records.append(row)
        print(row, flush=True)
    direct_checks = []
    for order in args.direct_source_order:
        for j, (p, table, old, _) in enumerate(probes):
            if not np.all(table["region"] == 1):
                continue
            # The inverse error is concentrated on the lower-apex arc.
            # Preserve its original nodes, orientation and path weights.
            selected = table["labels"][:, 0] == table["labels"][:, 0].min()
            arc = {
                key: table[key][selected]
                for key in ("points", "labels", "region", "leg", "surface_jacobian", "tangent")
            }
            _, E, _ = boundary_values(
                h,
                geometry,
                field,
                arc,
                lower=True,
                source_order=order,
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=states,
                direct_lower=True,
            )
            change = UNIT * np.einsum("pcf,pc->f", E - old[selected], arc["tangent"])
            row = dict(
                path=str(p),
                edge=2,
                source_order=order,
                direct_voltage_V=(UNIT * np.einsum("pcf,pc->f", E, arc["tangent"])).tolist(),
                change_from_original_V=change.tolist(),
                elapsed_seconds=perf_counter() - started,
            )
            direct_checks.append(row)
            arrays[f"direct_order{order}_path{j}"] = E
            arrays[f"direct_indices_path{j}"] = np.flatnonzero(selected)
            print(row, flush=True)
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed immutable input during the check.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                changes_running_solve=False,
                fields=["seed", "final", "final-minus-seed"],
                inverse_degree=degree,
                state_sha256=solved["sha256"],
                geometry=solved["geometry"],
                complete=True,
                executed_source=Path(__file__).read_text(),
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                records=records,
                direct_source_checks=direct_checks,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
