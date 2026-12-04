"""Complete steady boundary work, with no inherited matrix blocks.

D_ij = integral_lower K_i . R K_j + integral_upper g_i . Z g_j,
f_i = integral_upper g_i . e_drive; solve D x = -f.

The lower current inverse, boundary integration and physical trial are
separate approximations. The small nested trials retain regular closed
and cap FACs, both separating sheets, paired logarithmic FACs, and both
free potentials. They are diagnostics of the existing model, not a new
closure. No magnetic energy, time integration or displacement current
enters this steady test. A small algebraic residual is not acceptance.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, lower_source_rings, sheet_current_potentials
from closed_hodge_check import CHARTS, fourier, splines
from experiments.igrf.boundary_geometry import potential_boundary_modes
from lower_work_fields import digest
from scipy.linalg import cho_factor
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    current_coordinates,
)
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from sheet_source_work import lower_source_work
from sources import upper_current_fields
from steady_check import INNER, igrf_snapshot
from steady_spatial_check import coupled_steady_state


def small_trial(geometry, level, *, longitude_degree=None):
    """Nested source/potential spaces; remove only known scalar gauges.

    The degree-three/order-twelve raw current layout is storage, not
    physical resolution. Embed smaller polynomials/Fourier series
    exactly. QR removes the one net-current constraint, not weak modes.
    """
    if level not in (1, 2, 3):
        raise ValueError("The small balanced study has levels 1, 2, 3.")
    p, m, intervals = level, 2 * level if longitude_degree is None else longitude_degree, 2**level
    if not 1 <= m <= 12:
        raise ValueError("This diagnostic's raw current layout supports longitude orders 1–12.")
    Q, balance = current_coordinates(geometry, radial_degree=p, longitude_degree=m)
    raw = np.arange(100).reshape(4, 25)[: p + 1, : 2 * m + 1].ravel()
    rows = np.r_[raw, 100 + raw, 200 + raw, 300 + np.arange(2 * m + 1), 325 + np.arange(2 * m + 1)]
    coordinates = np.zeros((350, Q.shape[1]))
    coordinates[rows] = Q
    lifting = coordinates[100:].copy()
    lifting[:200] = cap_residue_lifting(lifting[:200].reshape(2, 4, 25, -1)).reshape(200, -1)
    width = 2 * m + 1
    # Quintic regional bubbles plus shared value/slope and logarithms.
    lower = (4 * (intervals + 1) + 10) * width - 1
    degree, upper_order = m + 2, level
    upper = degree * (degree + 2) + (upper_order + 2) * width
    trial = dict(
        lower_potential_degree=np.array(0),
        lower_interface_order=np.array(5),
        lower_interface_intervals=np.array(intervals),
        lower_interface_longitude_degree=np.array(m),
        lower_interface_logarithmic=np.array(True),
        lower_interface_shared_footprints=np.array(True),
        lower_interface_hermite_traces=np.array(True),
        lower_interface_coordinates=np.eye(lower),
        projection=np.empty((0, lower)),
        upper_interface_start=np.array(lower),
        upper_potential_degree=np.array(degree),
        upper_interface_radial_degree=np.array(upper_order),
        upper_interface_longitude_degree=np.array(m),
        upper_potential_coordinates=np.eye(upper),
    )
    return dict(
        **{"trial_" + k: v for k, v in trial.items()},
        coordinates=coordinates,
        lifting=lifting,
        current_amplitudes=coordinates,
        current_degree=np.array(3),
        current_longitude_degree=np.array(12),
        cap_coordinates=np.empty((100, 0)),
        cap_degree=np.array(3),
        cap_longitude_degree=np.array(12),
        closed_log_amplitudes=np.vstack((np.eye(width), np.zeros((4 * width, width)))),
        closed_log_longitude_degree=np.array(m),
        closed_log_steady_lifting=np.array(True),
        lower_source_representation=np.array("direct-green"),
        steady=np.zeros(lower + upper + Q.shape[1] + width),
        net_current_constraint=balance,
    )


def lower_loads(h, geometry, rule, *, work_rule=None):
    """All lower K columns on a resolved whole-sphere source inverse.

    Free potential gradients stay analytic. Only CF currents and their
    tied DF potentials use the Poisson inverse, with line charges and
    the mean-free source kept explicitly. Upper free columns are zero.
    work_rule=(longitudes, order) changes only the outer integral:
    synthesize the SAME inverse on new nodes, splitting its knots.
    """
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    count = len(h["steady"]) - first
    states = np.zeros((len(h["steady"]), count))
    states[first:] = np.eye(count)
    C, charge, rows, tables = sheet_current_potentials(
        h, geometry, states, *rule, qtest=np.zeros(count)
    )
    k, m, nv, _ = rule
    if work_rule is None:
        samples = (
            (chart, q, dual, n, W, table)
            for (chart, q, dual, n, W, _), table in zip(rows, tables, strict=True)
        )
    else:
        nv, order = work_rule
        samples = (
            (chart, q, dual, table["points"] / INNER, W, table)
            for chart in CHARTS
            for _, _, q, dual, W, table in lower_source_rings(trial, geometry, chart, k, nv, order)
        )
    basis = splines(k)
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    for chart, q, dual, n, W, table in samples:
        gradients = chart_gradients(C, chart, basis, q, dual, V, Vv)
        K = np.zeros((nv, 3, len(h["steady"])))
        K[..., :lower] = potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=True
        )
        K[..., first:] = gradients[..., 1 : 1 + count] + np.cross(
            n[..., None], gradients[..., 1 + count :], axis=1
        )
        yield dict(table, weights=W), K


def upper_loads(h, geometry, rule, *, workers=1):
    """Direct upper Green loads, in deterministic longitude order."""
    order, nv, source_order = rule
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    count = h["current_amplitudes"].shape[1]
    table = chart_quadrature(
        geometry, "upper", order=order, longitudes=nv, coordinate="endpoint_mu"
    )
    # Both legs and all latitudes at one longitude share the expensive
    # separating-sheet quadrature. Never repeat it once per latitude.
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)

    def evaluate(index):
        row = {k: v[membership == index] for k, v in table.items()}
        B = np.zeros((len(row["points"]), 3, len(h["steady"])))
        B[..., lower:first] = potential_boundary_modes(
            trial, geometry, row, trial["projection"], lower=False
        )
        B[..., first : first + count] = upper_current_fields(
            geometry,
            row,
            h,
            order=source_order,
            cap_longitude_degree=int(h["cap_longitude_degree"]),
        )
        return row, B

    if workers == 1:
        yield from map(evaluate, range(nv))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Bound live unit-field arrays, rather than retaining all
            # completed longitudes while matrix contractions catch up.
            for start in range(0, nv, workers):
                yield from pool.map(evaluate, range(start, min(start + workers, nv)))


def assemble_work(h, geometry, lower_rule, upper_rule):
    """Assemble the complete nonsymmetric operator from both loads."""
    field = igrf_snapshot()
    size = len(h["steady"])
    result = {}
    for name, samples in (
        ("lower", lower_loads(h, geometry, lower_rule)),
        ("upper", upper_loads(h, geometry, upper_rule)),
    ):
        D, f = np.zeros((size, size)), np.zeros(size)
        for table, magnetic in samples:
            load, E, drive = boundary_electric(
                field,
                table["points"],
                magnetic,
                sheet_current=magnetic if name == "lower" else None,
            )
            weights = table["weights"]
            D += np.einsum("pci,pcj,p->ij", load, E, weights, optimize=True)
            f += np.einsum("pci,pc,p->i", load, drive, weights, optimize=True)
        result[name + "_D"], result[name + "_f"] = D, f
        print("Complete", name, "work", size, flush=True)
    result["D"] = result["lower_D"] + result["upper_D"]
    result["f"] = result["lower_f"] + result["upper_f"]
    return result


def work_action(h, geometry, states, lower_rule, upper_rule):
    """Complete boundary work with bounded inverse-RHS batches."""
    # The lower boundary has no imposed drive. Do not invert its zero
    # source merely to extract the upper forcing in an affine audit.
    result = np.zeros_like(states)
    nonzero = np.flatnonzero(np.any(states != 0, axis=0))
    for start in range(0, len(nonzero), 32):
        columns = nonzero[start : start + 32]
        result[:, columns] = lower_source_work(h, geometry, states[:, columns], lower_rule)[0]
    field = igrf_snapshot()
    for table, B in upper_loads(h, geometry, upper_rule):
        load = boundary_electric(field, table["points"], B)[0]
        _, E, drive = boundary_electric(field, table["points"], B @ states)
        result += np.einsum(
            "pci,pcj,p->ij", load, E + drive[..., None], table["weights"], optimize=True
        )
    return result


def assemble_upper_work(h, geometry, rule, *, workers=1):
    """Assemble fixed upper work on its active columns only.

    Closed FACs, closed logs and lower free potentials have no upper
    endpoint load. Keep the complete upper potential, base FAC/sheet
    and bounded-cap blocks. No small-column threshold selects them.
    Reuse this modest matrix when repeatedly solving lower work; do
    not repeat thousands of identical upper Green integrals.
    """
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    base = h["coordinates"].shape[1]
    count = h["current_amplitudes"].shape[1]
    cap = 2 * h["cap_coordinates"].shape[1]
    indices = np.r_[np.arange(lower, first + base), np.arange(first + count - cap, first + count)]
    D, f = np.zeros((len(indices), len(indices))), np.zeros(len(indices))
    field = igrf_snapshot()
    for number, (table, B) in enumerate(upper_loads(h, geometry, rule, workers=workers), 1):
        load, E, drive = boundary_electric(field, table["points"], B[..., indices])
        weights = table["weights"]
        D += np.einsum("pci,pcj,p->ij", load, E, weights, optimize=True)
        f += np.einsum("pci,pc,p->i", load, drive, weights, optimize=True)
        if number % 8 == 0 or number == rule[1]:
            print("Upper work", number, "/", rule[1], flush=True)
    return indices, D, f


def main():
    """Save a whole-operator steady solve, never inherited subblocks."""
    from check_blas_concurrency import verify_worker_environment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--level", type=int, choices=(1, 2, 3))
    mode.add_argument(
        "--steady", type=Path, help="Audit EVERY column of a saved complete operator."
    )
    parser.add_argument(
        "--state-only",
        action="store_true",
        help="With --steady, check every physical work row of just its state, without reading a matrix.",
    )
    parser.add_argument(
        "--reuse-upper-work",
        action="store_true",
        help="With --state-only, hold the saved, hash-verified upper form fixed while checking the lower inverse.",
    )
    parser.add_argument(
        "--longitude-orders",
        type=int,
        nargs="+",
        help="Refine all longitude spaces together; assemble once, restrict exactly.",
    )
    parser.add_argument(
        "--lower-rule", type=int, nargs=4, required=True, metavar=("K", "M", "NV", "Q")
    )
    parser.add_argument(
        "--upper-rule", type=int, nargs=3, required=True, metavar=("Q", "NV", "SOURCE")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workers", type=int, default=1, help="Independent upper-work longitudes."
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    verify_worker_environment(args.workers)
    if args.state_only and args.steady is None:
        parser.error("A state-only work check requires --steady.")
    if args.reuse_upper_work and not args.state_only:
        parser.error("--reuse-upper-work applies only to a state-only check.")
    if args.workers != 1 and not args.state_only:
        parser.error("--workers applies to the cached upper assembly in --state-only mode.")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    if args.longitude_orders is not None:
        if args.level is None or not all(1 <= m <= 12 for m in args.longitude_orders):
            parser.error("Longitude refinement requires a small trial and orders 1–12.")
        if args.longitude_orders != sorted(set(args.longitude_orders)):
            parser.error("Use distinct, increasing longitude orders.")
        for m in args.longitude_orders[:-1]:
            target = args.output.with_name(args.output.stem + f"-m{m}.npz")
            if target.exists() or target.with_suffix(".json").exists():
                parser.error("Preserve completed longitude controls; use a fresh output.")
    k, m, nv, q = args.lower_rule
    if min(k, m, q, *args.upper_rule) < 2 or m < 12 or nv <= 2 * m:
        parser.error("Resolve the source layout and use positive integration rules.")
    started = perf_counter()
    geometry = load_tube_geometry(args.geometry)
    if args.steady:
        from steady_check import read_steady

        h, geometry, parent = read_steady(args.steady)
        if digest(args.geometry) != parent["provenance"][parent["geometry"]]:
            parser.error("The operator and independent work must use identical geometry.")
        if args.state_only:
            # Evaluate the total lower residual directly; the upper
            # forcing remains explicit in the verified physical form.
            paths = [args.steady, args.steady.with_suffix(".json"), args.geometry, Path(__file__)]
            paths += [
                Path(fun.__code__.co_filename)
                for fun in (
                    lower_source_work,
                    sheet_current_potentials,
                    splines,
                    potential_boundary_modes,
                    upper_current_fields,
                    boundary_electric,
                )
            ]
            upper_path = None
            if args.reuse_upper_work:
                upper_path = args.steady.with_suffix(".parts") / "upper-work.npz"
                if args.upper_rule != parent.get("physical_upper_work_rule"):
                    parser.error("Reuse only the exact upper rule owned by this saved state.")
                if digest(upper_path) != parent.get("upper_work_sha256"):
                    parser.error("Changed or unverified saved upper form.")
                paths.append(upper_path)
                with np.load(upper_path) as saved:
                    indices, upper_D, upper_f = (saved[k] for k in ("indices", "D", "f"))
            provenance = {str(p): digest(p) for p in paths}
            state = h["steady"]
            work, power, potentials, charge = lower_source_work(
                h, geometry, state[:, None], args.lower_rule
            )
            if upper_path is None:
                indices, upper_D, upper_f = assemble_upper_work(
                    h, geometry, args.upper_rule, workers=args.workers
                )
            forcing = np.zeros_like(state)
            forcing[indices] = upper_f
            work[indices, 0] += upper_D @ state[indices] + upper_f
            for path, expected in provenance.items():
                if digest(Path(path)) != expected:
                    raise ValueError(f"Changed work-check input: {path}")
            np.savez_compressed(
                args.output,
                state=state,
                forcing=forcing,
                work=work[:, 0],
                upper_indices=indices,
                upper_D=upper_D,
                upper_f=upper_f,
                lower_power=power,
                potentials=potentials,
                charge=charge,
            )
            report = dict(
                scope="Complete work on one fixed state; explicitly separate a lower-inverse control from reassembly of both boundaries. No re-solve or dynamic validation.",
                full_model_accepted=False,
                dynamic_solve=False,
                steady_sha256=parent["sha256"],
                sha256=digest(args.output),
                coordinate_count=len(h["steady"]),
                complete_work_action=True,
                reused_upper_form=str(upper_path) if upper_path else None,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
                elapsed_seconds=perf_counter() - started,
                executed_source=Path(__file__).read_text(),
            )
            args.output.with_suffix(".json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            print(
                "Complete state work",
                report["coordinate_count"],
                report["elapsed_seconds"],
                flush=True,
            )
            return
        with np.load(args.steady) as saved:
            D, f = saved["D"], saved["f"]
        size = len(f)
        states = np.column_stack((np.zeros(size), np.eye(size), h["steady"]))
        action = work_action(h, geometry, states, args.lower_rule, args.upper_rule)
        checked_f = action[:, 0]
        checked_D = action[:, 1:-1] - checked_f[:, None]
        scale = np.sqrt(np.diag(D))
        difference = (checked_D - D) / scale[:, None] / scale
        np.savez_compressed(
            args.output,
            checked_D=checked_D,
            checked_f=checked_f,
            steady_work=action[:, -1],
            scaled_difference=difference,
        )
        report = dict(
            full_model_accepted=False,
            dynamic_solve=False,
            steady_sha256=parent["sha256"],
            options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            sha256=digest(args.output),
            max_scaled_entry_error=float(np.max(abs(difference))),
            scaled_operator_error=float(np.linalg.norm(difference, 2)),
            scaled_forcing_error=float(
                np.linalg.norm((checked_f - f) / scale) / np.linalg.norm(f / scale)
            ),
            elapsed_seconds=perf_counter() - started,
            provenance={
                str(p): digest(p)
                for p in (
                    args.steady,
                    args.steady.with_suffix(".json"),
                    args.geometry,
                    Path(__file__),
                    Path(lower_source_work.__code__.co_filename),
                    Path(sheet_current_potentials.__code__.co_filename),
                    Path(splines.__code__.co_filename),
                    Path(potential_boundary_modes.__code__.co_filename),
                    Path(upper_current_fields.__code__.co_filename),
                )
            },
            executed_source=Path(__file__).read_text(),
        )
        args.output.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(
            "Complete operator audit",
            {
                k: v
                for k, v in report.items()
                if k not in ("executed_source", "provenance", "options")
            },
            flush=True,
        )
        return
    h = small_trial(
        geometry,
        args.level,
        longitude_degree=None if args.longitude_orders is None else args.longitude_orders[-1],
    )
    work = assemble_work(h, geometry, args.lower_rule, args.upper_rule)
    D, f = work["D"], work["f"]
    scale = np.sqrt(np.diag(D))
    cho_factor((D + D.T) / (2 * scale[:, None] * scale))
    h["steady"], residual = coupled_steady_state(D, f)
    np.savez_compressed(args.output, **h, **work)
    paths = [args.geometry, Path(__file__)] + [
        Path(fun.__code__.co_filename)
        for fun in (
            sheet_current_potentials,
            potential_boundary_modes,
            upper_current_fields,
            boundary_electric,
            coupled_steady_state,
            current_coordinates,
            cap_residue_lifting,
        )
    ]
    report = dict(
        full_model_accepted=False,
        dynamic_solve=False,
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        geometry=str(args.geometry),
        provenance={str(p): digest(p) for p in paths},
        sha256=digest(args.output),
        coordinate_count=len(f),
        relative_residual=residual,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Completed steady solve",
        report["coordinate_count"],
        residual,
        report["elapsed_seconds"],
        flush=True,
    )
    if args.longitude_orders is not None:
        from steady_work_checks import embed_state

        for m in args.longitude_orders[:-1]:
            coarse = small_trial(geometry, args.level, longitude_degree=m)
            coarse["steady"] = np.eye(len(coarse["steady"]))
            T = embed_state(coarse, h)
            restricted = {
                key: T.T @ value @ T if key.endswith("D") else T.T @ value
                for key, value in work.items()
            }
            coarse["steady"], residual = coupled_steady_state(restricted["D"], restricted["f"])
            target = args.output.with_name(args.output.stem + f"-m{m}.npz")
            np.savez_compressed(target, **coarse, **restricted)
            control = dict(
                report,
                coordinate_count=len(coarse["steady"]),
                longitude_order=m,
                relative_residual=residual,
                sha256=digest(target),
                parent_operator=str(args.output),
                parent_sha256=report["sha256"],
                restriction="Exact physical subspace; identical integration and source inverse.",
            )
            target.with_suffix(".json").write_text(json.dumps(control, indent=2) + "\n")
            print("Restricted longitude solve", m, len(coarse["steady"]), residual, flush=True)


if __name__ == "__main__":
    main()
