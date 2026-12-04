"""Nested, fully coupled steady solves on one fixed IGRF work form.

Restrict the free lower-potential space by exact knot insertion or
Fourier selection. Neither operation fits sampled electric fields.
With T=diag(T_lower,I), solve (T.T D T)y=-T.T f and embed x=T y.
Optionally restrict the closed FAC polynomial degree as well. Every
retained FAC, sheet and upper-potential amplitude can respond.
Both Hall cross directions are retained; no block-only correction,
field fitting, regularization or magnetic energy assembly is involved.

Evaluate every state in the original physical coordinates, on identical
lower patches and mapped upper paths. Preserve raw fields for reuse.
The unchanged work quadrature is not independently certified by this
spatial study. Neither is a dynamic trajectory or full model acceptance.
Run Python workers with one native numerical thread each.
Alternatively, --state-batch checks named, fully coupled states already
embedded in this reference trial, without solving another system.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_current_refinement import closed_degree_indices
from dynamic_ribbon_checks import coordinate_tangent
from dynamic_upper_checks import mapped_area, upper_balances
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from patch_grid import patch_area, surface_coordinates
from potential_space_check import coarser_longitude_trial, coarser_trial, normal_current_flux
from scipy.linalg import solve
from sources import boundary_values, radial_current
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_patch_checks import patch_balances
from steady_ribbon_checks import ribbon_balance, upper_geometry


def coupled_steady_state(D, f, block_map=None, *, block_start=0):
    """Restrict the work form, leaving other coordinates free.

    Assemble the block congruence without a dense identity for unchanged
    coordinates. Positive diagonal equilibration is an invertible change
    of coordinates, not a modification of the equations. Preserve
    the original equation order: gratuitous permutations can change
    sensitive coefficients even when physical fields barely change.
    """
    if block_map is None:
        scale = np.sqrt(np.diag(D))
        state = solve(D / scale[:, None] / scale, -f / scale) / scale
        residual = np.linalg.norm((D @ state + f) / scale) / np.linalg.norm(f / scale)
        return state, float(residual)
    old, new = block_map.shape
    unchanged = np.r_[np.arange(block_start), np.arange(block_start + old, len(f))]
    remaining = np.r_[np.arange(block_start), np.arange(block_start + new, len(f) - old + new)]
    selected = np.arange(block_start, block_start + old)
    reduced = np.arange(block_start, block_start + new)
    matrix = np.empty((len(f) - old + new,) * 2)
    matrix[np.ix_(remaining, remaining)] = D[np.ix_(unchanged, unchanged)]
    matrix[np.ix_(reduced, reduced)] = block_map.T @ D[np.ix_(selected, selected)] @ block_map
    matrix[np.ix_(reduced, remaining)] = block_map.T @ D[np.ix_(selected, unchanged)]
    matrix[np.ix_(remaining, reduced)] = D[np.ix_(unchanged, selected)] @ block_map
    forcing = np.empty(len(matrix))
    forcing[remaining], forcing[reduced] = f[unchanged], block_map.T @ f[selected]
    scale = np.sqrt(np.diag(matrix))
    y = solve(matrix / scale[:, None] / scale, -forcing / scale) / scale
    residual = (matrix @ y + forcing) / scale
    state = np.empty_like(f)
    state[unchanged], state[selected] = y[remaining], block_map @ y[reduced]
    return state, float(np.linalg.norm(residual) / np.linalg.norm(forcing / scale))


def embedding_errors(fine, coarse, transform, geometry):
    """Check scalar and gradient embedding away from interfaces."""
    coefficients = np.random.default_rng(816).normal(size=(transform.shape[1], 3))
    u = np.r_[
        INNER + (OUTER - INNER) * np.array([0.1, 0.5, 0.9, 0.99]),
        OUTER / (1 - np.array([0.01, 0.2, 0.5, 0.8]) ** 2),
    ]
    longitude = np.tile([0.13, 0.7, 2.2, 4.6], 2)
    values = []
    for trial, amplitudes in ((fine, transform @ coefficients), (coarse, coefficients)):
        scalar, gradient = [], []
        prepared = lower_potential_coefficients(trial, trial["projection"], amplitudes)
        for leg in (0, 1):
            table = surface_coordinates(geometry, leg, u, longitude)[0]
            s, g = lower_potential_traces(
                trial, geometry, table, trial["projection"], coefficients=prepared
            )
            scalar.append(s.ravel())
            gradient.append(g.ravel())
        values.append((np.concatenate(scalar), np.concatenate(gradient)))
    errors = {
        name: float(np.linalg.norm(a - b) / np.linalg.norm(a))
        for name, a, b in zip(("scalar", "gradient"), *values, strict=True)
    }
    if max(errors.values()) > 1e-10:
        raise ArithmeticError(f"The nested basis does not preserve physical fields: {errors}")
    return errors


def main():
    """Save coupled states, then check identical physical patches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--patch-report", type=Path, required=True)
    parser.add_argument("--intervals", type=int, nargs="+", default=[4, 8, 16])
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--state-batch", type=Path)
    controls.add_argument("--longitude-degrees", type=int, nargs="+")
    controls.add_argument(
        "--radial-spaces",
        nargs="+",
        metavar="INTERVALS:DEGREE",
        help="Paired lower-spline intervals and closed FAC degrees; end with the saved space.",
    )
    parser.add_argument("--perimeter-order", type=int, default=24)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--flux-order", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or min(args.perimeter_order, args.source_order, args.flux_order) < 2:
        parser.error("Use positive workers and quadrature orders >= 2.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    fine = int(trial["lower_interface_intervals"])
    if args.longitude_degrees is not None:
        levels = args.longitude_degrees
        if (
            sorted(set(levels)) != levels
            or levels[0] < 0
            or levels[-1] != int(trial["lower_interface_longitude_degree"])
        ):
            parser.error("Use increasing Fourier degrees ending with the saved degree.")
    elif args.radial_spaces is not None:
        try:
            radial_spaces = [tuple(map(int, value.split(":"))) for value in args.radial_spaces]
        except ValueError:
            parser.error("Radial spaces must be integer INTERVALS:DEGREE pairs.")
        if any(len(pair) != 2 or pair[0] < 1 or fine % pair[0] for pair in radial_spaces):
            parser.error("Use lower interval counts that divide the saved interval count.")
        for _, degree in radial_spaces:
            closed_degree_indices(h, degree)
        intervals, degree = radial_spaces[-1]
        if intervals != fine or len(closed_degree_indices(h, degree)) != len(h["steady"]):
            parser.error("The final radial pair must be the saved, unrestricted space.")
    elif args.state_batch is None and (
        sorted(set(args.intervals)) != args.intervals
        or args.intervals[-1] != fine
        or any(n < 1 or fine % n for n in args.intervals)
    ):
        parser.error("Use increasing divisors ending with the saved interval count.")
    patch = json.loads(args.patch_report.read_text())
    history = Path(patch["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    batch = None
    cases, case_key = args.intervals, "intervals"
    if args.longitude_degrees is not None:
        cases, case_key = args.longitude_degrees, "longitude_degree"
    if args.radial_spaces is not None:
        cases, case_key = args.radial_spaces, "radial_space"
    if args.state_batch is not None:
        batch = json.loads(args.state_batch.with_suffix(".json").read_text())
        if (
            hashlib.sha256(args.state_batch.read_bytes()).hexdigest() != batch["sha256"]
            or batch["reference_sha256"] != parent["sha256"]
        ):
            parser.error("The saved state batch must use this exact reference trial.")
        cases, case_key = batch["cases"], "case"
    patch_sources = []
    if hr["reference_sha256"] != parent["sha256"]:
        # Only the patch geometry is reused, never its old fields.
        # A different trial is allowed on identical geometry with
        # a quadrature subdivision covering the current spline knots.
        if hr["geometry_sha256"] != parent["provenance"][parent["geometry"]]:
            parser.error("Saved patches use different traced geometry.")
        reference = Path(hr["options"]["reference"])
        if hashlib.sha256(reference.read_bytes()).hexdigest() != hr["reference_sha256"]:
            parser.error("Changed original patch trial.")
        with np.load(reference) as saved:
            if int(saved["trial_lower_interface_intervals"]) % fine:
                parser.error("Saved patch quadrature does not resolve the current spline knots.")
        patch_sources.append(reference)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.patch_report,
        history.with_suffix(".json"),
        *patch_sources,
        Path(parent["geometry"]),
        Path(__file__),
        Path(lower_potential_traces.__code__.co_filename),
        *[
            Path(__file__).with_name(name)
            for name in (
                "potential_refinement.py",
                "closed_current_refinement.py",
                "potential_space_check.py",
                "patch_grid.py",
                "steady_check.py",
                "sources.py",
                "steady_patch_checks.py",
                "steady_ribbon_checks.py",
                "dynamic_ribbon_checks.py",
                "dynamic_upper_checks.py",
            )
        ],
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.state_batch is not None:
        paths += [args.state_batch, args.state_batch.with_suffix(".json")]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("workers", "prepare_only")
    }
    signature = dict(options=options, provenance=provenance)
    state_path = args.output.with_suffix(".npz")
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if any(report[k] != v for k, v in signature.items()):
            parser.error("Changed experiment inputs or code; use a fresh output.")
        if report["complete"]:
            parser.error("Preserve completed evidence; use a fresh output.")
        if hashlib.sha256(state_path.read_bytes()).hexdigest() != report["states_sha256"]:
            parser.error("Changed saved coupled states.")
        with np.load(state_path) as saved:
            states = saved["states"]
    else:
        if state_path.exists():
            parser.error("Unidentified saved states; use a fresh output.")
        with np.load(args.steady) as saved:
            D, f = saved["D"], saved["f"]
        states, solves = [], []
        lower = int(trial["upper_interface_start"])
        last = cases[-1]
        coarsen = coarser_longitude_trial if args.longitude_degrees is not None else coarser_trial
        for n in cases if batch is None else []:
            keep = np.arange(len(f))
            if n == last:
                state = h["steady"].copy()
                count = len(state)
                scale = np.sqrt(np.diag(D))
                residual = np.linalg.norm((D @ state + f) / scale) / np.linalg.norm(f / scale)
                errors = dict(scalar=0.0, gradient=0.0)
            elif args.radial_spaces is not None:
                intervals, degree = map(int, n.split(":"))
                keep = closed_degree_indices(h, degree)
                transform = None
                errors = dict(scalar=0.0, gradient=0.0)
                if intervals != fine:
                    coarse, transform = coarser_trial(trial, intervals)
                    errors = embedding_errors(trial, coarse, transform, geometry)
                retained, residual = coupled_steady_state(
                    D[np.ix_(keep, keep)], f[keep], transform
                )
                state = np.zeros_like(f)
                state[keep] = retained
                count = len(keep) if transform is None else len(keep) - lower + transform.shape[1]
            else:
                coarse, transform = coarsen(trial, n)
                errors = embedding_errors(trial, coarse, transform, geometry)
                state, residual = coupled_steady_state(D, f, transform)
                count = transform.shape[1] + len(f) - lower
            remainder = (D @ state + f)[keep[keep >= lower]]
            delta = state - h["steady"]
            solves.append(
                dict(
                    **{case_key: n},
                    coordinate_count=count,
                    retained_relative_residual=float(residual),
                    embedding_errors=errors,
                    unchanged_equations_relative_residual=float(
                        np.linalg.norm(remainder) / np.linalg.norm(f)
                    ),
                    relative_dissipation_norm_change=float(
                        np.sqrt((delta @ D @ delta) / (h["steady"] @ D @ h["steady"]))
                    ),
                )
            )
            states.append(state)
            print("Coupled steady solve", solves[-1], flush=True)
        if batch is None:
            states = np.column_stack(states)
        else:
            with np.load(args.state_batch) as saved:
                states = saved["states"]
            if states.shape != (len(h["steady"]), len(cases)):
                parser.error("The state batch does not match the reference coordinates and cases.")
            solves = batch["solves"]
        np.savez_compressed(state_path, states=states, cases=cases)
        report = dict(
            scope=__doc__,
            full_model_accepted=False,
            complete=False,
            reference_sha256=parent["sha256"],
            solves=solves,
            cases=cases,
            strips=[],
            states_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
            **signature,
            executed_source=Path(__file__).read_text(),
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        del D, f
    if args.prepare_only:
        return
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    field, edges = igrf_snapshot(), OUTER + np.asarray(patch["options"]["offsets"])
    knots = (np.arange(1, fine) / fine,) * 2
    jobs = []
    for name, digest in patch["provenance"].items():
        path = Path(name)
        if path.parent != args.patch_report.with_suffix(".parts") or path.suffix != ".npz":
            continue
        # The input report records the rule for each saved strip.
        rows = json.loads(path.with_suffix(".json").read_text())
        if (
            rows[0]["perimeter_order"] != args.perimeter_order
            or rows[0]["source_order"] != args.source_order
        ):
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"Changed saved patch geometry: {path}")
        jobs.append((path, rows[0]["longitude"], rows[0]["leg"]))
    if len(jobs) != 2 * len(patch["options"]["longitudes"]):
        parser.error("The selected patch rule must contain both legs at every longitude.")
    completed = {r["field_file"]: r for r in report["strips"]}

    def observe(job):
        path, longitude, leg = job
        destination = directory / path.name
        if str(destination) in completed:
            row = completed[str(destination)]
            if hashlib.sha256(destination.read_bytes()).hexdigest() != row["field_sha256"]:
                raise ValueError(f"Changed completed strip: {destination}")
            return row
        with np.load(path) as saved:
            table = {
                k: saved[k] for k in ("points", "labels", "region", "leg", "surface_jacobian")
            }
            tangent, incidence, ranges = saved["tangent"], saved["incidence"], saved["patches"]
        print("Evaluating spatial strip", longitude, leg, "points", len(tangent), flush=True)
        K, E, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=True,
            source_order=args.source_order,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states,
        )
        bounds = (table["labels"][:, 1].min(), table["labels"][:, 1].max())
        rows = []
        for column, (i, j) in enumerate(ranges):
            selected = incidence[:, column] != 0
            dl = tangent[selected] * incidence[selected, column, None]
            for index, n in enumerate(cases):
                flux = normal_current_flux(
                    dict(h, steady=states[:, index]),
                    geometry,
                    leg,
                    edges[[i, j]],
                    bounds,
                    order=args.flux_order,
                )
                rows.append(
                    dict(
                        **{case_key: n},
                        apex_bounds=edges[[i, j]].tolist(),
                        **patch_balances(
                            table["points"][selected],
                            dl,
                            E[selected, :, index],
                            K[selected, :, index],
                            flux[None],
                        ),
                    )
                )
        cap = table["region"] == 1
        top = upper_geometry(geometry, {k: v[cap] for k, v in table.items()})
        top_tangent = np.einsum(
            "pic,pi->pc",
            top["surface_jacobian"],
            coordinate_tangent({k: v[cap] for k, v in table.items()}, tangent[cap]),
        )
        g, upper_E, _ = boundary_values(
            h,
            geometry,
            field,
            top,
            lower=False,
            source_order=args.source_order,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states,
        )
        upper_rows = []
        for column, (i, j) in enumerate(ranges):
            if edges[i] <= OUTER:
                continue
            selected = incidence[cap, column] != 0
            dl = top_tangent[selected] * incidence[cap, column][selected, None]
            interior, area = patch_area(
                geometry, leg, edges[[i, j]], bounds, knots, order=args.flux_order
            )
            upper_inside = upper_geometry(geometry, interior)
            dS = np.einsum(
                "pc,pc->p",
                mapped_area(interior, upper_inside, area),
                upper_inside["points"] / OUTER,
            )
            flux = np.array(
                [dS @ radial_current(dict(h, steady=x), field, upper_inside) for x in states.T]
            )
            upper_rows.append(
                dict(
                    apex_bounds=edges[[i, j]].tolist(),
                    **upper_balances(
                        top["points"][selected],
                        dl,
                        upper_E[selected],
                        g[selected],
                        np.zeros(len(cases)),
                        flux,
                    ),
                )
            )
        np.savez_compressed(
            destination,
            **table,
            tangent=tangent,
            incidence=incidence,
            patches=ranges,
            electric=E,
            current=K,
            upper_points=top["points"],
            upper_tangent=top_tangent,
            upper_electric=upper_E,
            upper_current=g,
        )
        print(
            "Completed spatial strip",
            longitude,
            leg,
            round(perf_counter() - started, 1),
            flush=True,
        )
        return dict(
            longitude=longitude,
            leg=leg,
            rows=rows,
            upper_rows=upper_rows,
            field_file=str(destination),
            field_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(observe, job) for job in jobs]):
            row = future.result()
            completed[row["field_file"]] = row
            report["strips"] = list(completed.values())
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ribbons = []
    for longitude in patch["options"]["longitudes"]:
        pair = []
        for leg in (0, 1):
            row = next(
                r for r in report["strips"] if r["longitude"] == longitude and r["leg"] == leg
            )
            with np.load(row["field_file"]) as saved:
                pair.append(dict(saved))
        for key in ("labels", "region", "incidence", "patches"):
            np.testing.assert_array_equal(pair[0][key], pair[1][key])
        for column, (i, j) in enumerate(pair[0]["patches"]):
            if edges[i] < OUTER < edges[j]:
                continue
            closed = edges[j] < OUTER
            selected = pair[0]["incidence"][:, column] != 0
            a, v = pair[0]["labels"][:, :2].T
            sides = (
                selected & (v == v[selected].min()),
                selected & (v == v[selected].max()),
                selected & (a == a[selected].min()),
                selected & (a == a[selected].max()),
            )
            for side, mask in enumerate(sides):
                for index, n in enumerate(cases):
                    endpoints = [
                        dict(
                            points=p["points"][mask],
                            electric=p["electric"][mask, :, index],
                            tangent=p["tangent"][mask] * p["incidence"][mask, column, None],
                        )
                        for p in pair
                    ]
                    if closed:
                        endpoint_pairs = [(None, endpoints)]
                    else:
                        cap = pair[0]["region"] == 1
                        endpoint_pairs = [
                            (
                                leg,
                                [
                                    dict(
                                        points=p["upper_points"][mask[cap]],
                                        electric=p["upper_electric"][mask[cap], :, index],
                                        tangent=p["upper_tangent"][mask[cap]]
                                        * p["incidence"][mask, column, None],
                                    ),
                                    endpoints[leg],
                                ],
                            )
                            for leg, p in enumerate(pair)
                        ]
                    for leg, ends in endpoint_pairs:
                        ribbons.append(
                            dict(
                                longitude=longitude,
                                region="closed" if closed else "cap",
                                leg=leg,
                                side=side,
                                **{case_key: n},
                                apex_bounds=edges[[i, j]].tolist(),
                                **ribbon_balance(*ends),
                            )
                        )
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed during spatial check: {path}")
    report.update(complete=True, ribbons=ribbons, elapsed_check_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Completed coupled spatial check", args.output, flush=True)


if __name__ == "__main__":
    main()
