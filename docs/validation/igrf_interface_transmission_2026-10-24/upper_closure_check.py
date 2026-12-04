"""Separate upper-potential, cap-FAC and integration errors.

Restrict one physical space at a time and re-solve the full work form.
Keep every separating sheet, transmission lifting and closed-current
coordinate. Upper harmonic, interface-radial and interface-longitude
controls retain the other two families. Cap controls select whole
balanced current coordinates, never pieces of their mean subtraction.

The first perimeter:source rule evaluates every coupled solution.
Later rules hold the original state fixed and refine observation only.
Optional global work rules independently reintegrate its retained upper
equations. No energy matrix, smoothing or residual fitting is used.
These are steady controls, not acceptance of a dynamic trajectory.
With no cases, observe the saved state without re-solving. A separate
norm reference may supply only the work metric and assembly comparison;
it must use identical physical coordinates, not a different field space.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from cap_ladder import nested_cap_space
from dynamic_ribbon_checks import coordinate_tangent
from dynamic_upper_checks import mapped_area, upper_balances
from experiments.igrf.boundary_geometry import potential_work_moments, upper_potential_parameters
from kompe import SHBasis
from patch_grid import patch_area, patch_grid
from scipy.linalg import cho_factor, cho_solve, solve
from sources import boundary_values, radial_current
from steady_check import OUTER, chart_quadrature, igrf_snapshot, read_steady
from steady_ribbon_checks import upper_geometry
from steady_spatial_check import coupled_steady_state


def restricted_space(h, family, level):
    """Embed a nested physical space without fitting sampled fields."""
    lower = int(h["trial_upper_interface_start"])
    coordinates = h["trial_upper_potential_coordinates"]
    if family in ("cap-degree", "cap-longitude"):
        p = level if family == "cap-degree" else int(h["cap_degree"])
        m = level if family == "cap-longitude" else int(h["cap_longitude_degree"])
        _, indices = nested_cap_space(h, p, m)
        first = lower + coordinates.shape[1]
        keep = indices[indices >= first] - first
        return first, np.eye(len(h["steady"]) - first)[:, keep], 0.0
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    degree, order, longitude = upper_potential_parameters(trial)
    native = SHBasis(degree, degree, legendre_method="scipy")
    count, width = native.coefficient_count, 2 * longitude + 1
    if coordinates.shape != (count + (order + 2) * width,) * 2:
        raise ValueError("Expected a square coordinate map matching the saved upper basis.")
    selected = np.ones(len(coordinates), dtype=bool)
    regional = selected[count:].reshape(order + 2, width)
    if family == "upper-degree" and 1 <= level <= degree:
        selected[:count] = np.asarray(native.n) <= level
    elif family == "upper-radial" and 0 <= level <= order:
        regional[level:order] = False
    elif family == "upper-longitude" and 0 <= level <= longitude:
        regional[:, 2 * level + 1 :] = False
    else:
        raise ValueError("Choose a supported nested upper degree or cap space.")
    raw = np.eye(len(coordinates))[:, selected]
    transform = solve(coordinates, raw)
    error = np.linalg.norm(coordinates @ transform - raw) / np.linalg.norm(raw)
    if error > 1e-10:
        raise ArithmeticError(f"Inexact upper coordinate embedding: {error}")
    return lower, transform, float(error)


def main():
    """Save states, then restartable upper closure observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--cases", nargs="*", default=[], help="family:level; baseline is added")
    parser.add_argument(
        "--norm-reference",
        type=Path,
        help="Matrix reference for norms/comparison only; forbids re-solving --cases.",
    )
    parser.add_argument("--rules", nargs="+", default=["24:32", "24:48", "48:48"])
    parser.add_argument("--work-rules", nargs="*", default=[], help="global area:longitude orders")
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.norm_reference and args.cases:
        parser.error("A separate norm reference cannot supply a new physical solve.")
    rules = [tuple(map(int, s.split(":"))) for s in args.rules]
    work_rules = [tuple(map(int, s.split(":"))) for s in args.work_rules]
    if args.workers < 1 or any(len(r) != 2 or min(r) < 2 for r in rules + work_rules):
        parser.error("Use positive workers and two positive quadrature orders >= 2.")
    if any(len(set(v)) != len(v) for v in (args.cases, rules, work_rules, args.longitudes)):
        parser.error("Use distinct cases, rules and longitudes.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    matrix_path = args.norm_reference or args.steady
    if args.norm_reference:
        other, _, other_parent = read_steady(matrix_path)
        if (
            set(other) != set(h)
            or parent["provenance"][parent["geometry"]]
            != other_parent["provenance"][other_parent["geometry"]]
        ):
            parser.error("The work norm must use identical physical coordinates.")
        for key in h:
            if key != "steady":
                np.testing.assert_array_equal(h[key], other[key], err_msg=key)
        del other
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(__file__).with_name(s)
            for s in (
                "steady_spatial_check.py",
                "cap_ladder.py",
                "patch_grid.py",
                "dynamic_upper_checks.py",
                "dynamic_ribbon_checks.py",
                "steady_ribbon_checks.py",
                "steady_check.py",
                "sources.py",
            )
        ],
        Path(potential_work_moments.__code__.co_filename),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.norm_reference:
        paths += [matrix_path, matrix_path.with_suffix(".json")]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("workers", "prepare_only")
    }
    signature = dict(options=options, provenance=provenance)
    state_path = args.output.with_suffix(".npz")
    names = [*args.cases, "baseline"]
    with np.load(matrix_path) as saved:
        D, f = saved["D"], saved["f"]
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report["complete"] or any(report[k] != v for k, v in signature.items()):
            parser.error("Completed or changed experiment; use a fresh output.")
        if hashlib.sha256(state_path.read_bytes()).hexdigest() != report["states_sha256"]:
            parser.error("Changed saved states.")
        with np.load(state_path) as saved:
            states = saved["states"]
    else:
        if state_path.exists():
            parser.error("Unidentified saved states; use a fresh output.")
        states, solves = [], []
        for name in args.cases:
            family, level = name.split(":")
            first, transform, error = restricted_space(h, family, int(level))
            x, residual = coupled_steady_state(D, f, transform, block_start=first)
            delta = x - h["steady"]
            rows = np.r_[np.arange(first), np.arange(first + len(transform), len(x))]
            entry = dict(
                case=name,
                count=len(x) - len(transform) + transform.shape[1],
                embedding_error=error,
                relative_residual=residual,
                unchanged_equations_relative_residual=float(
                    np.linalg.norm((D @ x + f)[rows]) / np.linalg.norm(f)
                ),
                relative_dissipation_change=float(
                    np.sqrt(delta @ D @ delta / (h["steady"] @ D @ h["steady"]))
                ),
            )
            states.append(x)
            solves.append(entry)
            print("Coupled upper control", entry, flush=True)
        states = np.column_stack([*states, h["steady"]])
        np.savez_compressed(state_path, states=states, cases=names)
        report = dict(
            scope=__doc__,
            full_model_accepted=False,
            complete=False,
            reference_sha256=parent["sha256"],
            cases=names,
            solves=solves,
            rows=[],
            work=[],
            **signature,
            states_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
            executed_source=Path(__file__).read_text(),
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.prepare_only:
        return
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    field = igrf_snapshot()
    fine = int(h["trial_lower_interface_intervals"])
    knots = (np.arange(1, fine) / fine,) * 2
    width = np.pi / int(h["trial_lower_interface_longitude_degree"])
    edges = OUTER + np.array([0.025, 0.075])
    completed = {row["key"]: row for row in report["rows"]}

    def observe(job):
        rule_index, longitude, leg = job
        q, source = rules[rule_index]
        key = f"q{q}-s{source}-v{longitude:g}-leg{leg}"
        destination = directory / (key + ".npz")
        if key in completed:
            row = completed[key]
            if hashlib.sha256(destination.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed completed fields: {destination}")
            return row
        amplitudes = states if rule_index == 0 else states[:, -1:]
        bounds = (longitude - width / 2, longitude + width / 2)
        lower, tangent, incidence, _ = patch_grid(geometry, leg, edges, bounds, knots, order=q)
        upper = upper_geometry(geometry, lower)
        dl = np.einsum(
            "pac,pa->pc",
            upper["surface_jacobian"],
            coordinate_tangent(lower, tangent * incidence[:, :1]),
        )
        g, E, components = boundary_values(
            h,
            geometry,
            field,
            upper,
            lower=False,
            source_order=source,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=amplitudes,
        )
        inside, area = patch_area(geometry, leg, edges, bounds, knots, order=48)
        top = upper_geometry(geometry, inside)
        dS = np.einsum("pc,pc->p", mapped_area(inside, top, area), top["points"] / OUTER)
        flux = np.array([dS @ radial_current(dict(h, steady=x), field, top) for x in amplitudes.T])
        result = upper_balances(upper["points"], dl, E, g, np.zeros(len(flux)), flux)
        np.savez_compressed(
            destination, **upper, tangent=dl, electric=E, current=g, components=components
        )
        print(
            "Completed upper control",
            key,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
        return dict(
            key=key,
            longitude=longitude,
            leg=leg,
            perimeter_order=q,
            source_order=source,
            cases=names if rule_index == 0 else ["baseline"],
            **result,
            fields=str(destination),
            sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        )

    jobs = [(i, v, leg) for i in range(len(rules)) for v in args.longitudes for leg in (0, 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(observe, job) for job in jobs]):
            row = future.result()
            completed[row["key"]] = row
            report["rows"] = list(completed.values())
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    # Retained upper potential equations have no lower-boundary load.
    # Reintegrating them isolates upper work, not total power.
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    first = int(trial["upper_interface_start"])
    count = trial["upper_potential_coordinates"].shape[-1]
    block = D[first : first + count, first : first + count]
    factor = cho_factor((block + block.T) / 2)
    assembled = (D @ h["steady"] + f)[first : first + count]
    power = h["steady"] @ D @ h["steady"]
    for order, n in work_rules:
        if any(r["order"] == order and r["longitudes"] == n for r in report["work"]):
            continue
        rule = chart_quadrature(
            geometry, "upper", order=order, longitudes=n, coordinate="endpoint_mu"
        )
        _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)

        def work(i, order=order, n=n, rule=rule, membership=membership):
            path = directory / f"work-q{order}-n{n}-v{i:03d}.npz"
            if path.exists():
                with np.load(path) as saved:
                    return saved["moments"]
            table = {k: v[membership == i] for k, v in rule.items()}
            _, E, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=False,
                source_order=rules[0][1],
                cap_m=int(h["cap_longitude_degree"]),
            )
            moments = potential_work_moments(
                trial, geometry, table, trial["projection"], E, lower=False
            )
            pending = path.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez_compressed(stream, moments=moments)
            pending.replace(path)
            return moments

        moments = np.zeros(count)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, value in enumerate(pool.map(work, range(n))):
                moments += value
                if (i + 1) % 16 == 0:
                    print(
                        "Upper work",
                        order,
                        n,
                        i + 1,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
        difference = moments - assembled
        report["work"].append(
            dict(
                order=order,
                longitudes=n,
                source_order=rules[0][1],
                moments=moments.tolist(),
                relative_dual_work=float(np.sqrt(moments @ cho_solve(factor, moments) / power)),
                relative_dual_difference_from_assembly=float(
                    np.sqrt(difference @ cho_solve(factor, difference) / power)
                ),
            )
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed experiment input: {path}")
    report.update(complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
