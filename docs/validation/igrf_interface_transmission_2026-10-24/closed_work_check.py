"""Reintegrate retained lower-potential and closed-FAC work equations.

Keep the P15 state fixed. Construct K from its physical sources, apply
the forward Pedersen/Hall law once, then integrate each test current
against E. Neither D*x nor a solved residual defines any field.

Assembly mode checks the exact saved source representations and nodes.
Independent mode recomputes ALL state currents and transmission sources
with the joined-sphere Poisson inverse, including line-charge sheets.
Its test-current inverse and surface quadrature are separate controls.
The 5069 lower-potential and 570 pure P6--P15 FAC tests have no upper
load. Their complete equations are therefore lower integrals alone.
Upper, cap and log-current test equations are outside this check.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import sheet_current_potentials
from closed_current_refinement import added_closed_modes, closed_degree_indices
from closed_hodge_check import splines
from closed_local_sources import sheet_gradients
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    lower_surface_jacobian,
    potential_work_moments,
)
from lower_longitude_refinement import lower_source_layout
from lower_work_fields import digest, lower_current_samples
from steady_check import INNER, boundary_electric, chart_quadrature, igrf_snapshot, read_steady


def lower_work(trial, geometry, table, field, current, tests):
    """Apply the load law before pairing every independent test."""
    _, electric, drive = boundary_electric(
        field, table["points"], current[..., None], sheet_current=current[..., None]
    )
    np.testing.assert_array_equal(drive, 0)
    electric = electric[..., 0]
    potential = potential_work_moments(
        trial, geometry, table, trial["projection"], electric, lower=True
    )
    closed = np.einsum("pci,pc,p->i", tests, electric, table["weights"])
    power = np.einsum("pc,pc,p->", current, electric, table["weights"])
    return np.r_[potential, closed], float(power)


def main():
    """Freeze the solved state and separate source and work errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--test-sources", type=Path, required=True)
    parser.add_argument("--source", choices=("assembly", "independent"), required=True)
    parser.add_argument("--field-rule", type=int, nargs=4, metavar=("K", "M", "NV", "Q"))
    parser.add_argument("--work-rule", type=int, nargs=2, metavar=("Q", "NV"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    if args.output.exists():
        parser.error("Preserve completed checks; use a fresh output.")
    if (args.source == "independent") != (args.field_rule is not None):
        parser.error(
            "Independent sources require an explicit field rule; assembly sources do not."
        )
    if args.source == "assembly" and args.work_rule:
        parser.error("Saved assembly sources are defined only on the original work nodes.")
    h, geometry, report = read_steady(args.steady)
    old, _, parent = read_steady(args.parent)
    if report["parent_steady_sha256"] != parent["sha256"]:
        parser.error("Use the unchanged parent of this closed-FAC extension.")
    source_report = json.loads(args.test_sources.with_suffix(".json").read_text())
    if (
        digest(args.test_sources) != source_report["sha256"]
        or source_report["geometry_sha256"] != report["provenance"][report["geometry"]]
    ):
        parser.error("Changed test currents or geometry.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    for key, value in trial.items():
        np.testing.assert_array_equal(value, old["trial_" + key])
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    kept = closed_degree_indices(h, 7)
    inserted = np.setdiff1d(np.arange(len(h["steady"])), kept)
    added, insertion, _ = added_closed_modes(old, 15)
    expected = np.column_stack(
        (old["current_amplitudes"][:, :insertion], added, old["current_amplitudes"][:, insertion:])
    )
    np.testing.assert_array_equal(h["current_amplitudes"], expected)
    width = 2 * int(h["current_longitude_degree"]) + 1
    raw = h["current_amplitudes"]
    selected = np.flatnonzero(np.any(raw[6 * width : 16 * width] != 0, axis=0))
    rows = np.argmax(abs(raw[:, selected]), axis=0)
    selected, rows = selected[np.argsort(rows)], np.sort(rows)
    np.testing.assert_array_equal(rows, np.arange(6 * width, 16 * width))
    assert np.all(np.count_nonzero(raw[:, selected], axis=0) == 1)
    np.testing.assert_array_equal(raw[rows, selected], 1)
    if source_report["degrees"] != list(range(6, 16)) or source_report["current_m"] != int(
        h["current_longitude_degree"]
    ):
        parser.error("Test sources must span these exact P6--P15 coordinates.")
    tested = np.r_[:lc, first + selected]
    with np.load(args.steady) as saved:
        D, f = saved["D"], saved["f"]
    state = h["steady"]
    assembled = D[tested] @ state + f[tested]
    scales = np.sqrt(np.diag(D)[tested])
    power = float(state @ D @ state)
    del D, f
    with np.load(args.test_sources) as saved:
        test_coeff = saved["coeff"]
    test_rule = source_report["rule"]
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    code = [
        Path(__file__),
        Path(sheet_gradients.__code__.co_filename),
        Path(sheet_current_potentials.__code__.co_filename),
        Path(potential_work_moments.__code__.co_filename),
        Path(boundary_electric.__code__.co_filename),
        Path(splines.__code__.co_filename),
    ]
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("workers", "stop_after")
    }
    signature = dict(
        options=options,
        steady_sha256=report["sha256"],
        parent_sha256=parent["sha256"],
        test_sources_sha256=source_report["sha256"],
        code={str(p): digest(p) for p in code},
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed source or numerical definitions; use fresh checkpoints.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoints.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    field_coeff = None
    if args.source == "independent":
        k, m, nv, q = args.field_rule
        if min(args.field_rule) < 2 or nv <= 2 * m:
            parser.error("Resolve the independent source Fourier space.")
        path = parts / "field.npz"
        if path.exists():
            with np.load(path) as saved:
                field_coeff, charge = saved["coeff"], saved["charge"]
        else:
            C, charge, _, _ = sheet_current_potentials(
                h, geometry, state[:, None], *args.field_rule, qtest=np.zeros(len(state) - first)
            )
            field_coeff = C[..., 1:]
            np.savez_compressed(path, coeff=field_coeff, charge=charge)
        print("Prepared independent state currents", args.field_rule, flush=True)
    source_parts = args.parent.with_suffix(".parts")
    source_path = Path(
        json.loads((source_parts / "inputs.json").read_text())["options"]["current_source"]
    )
    base, lineage, old_indices, new_indices, _ = lower_source_layout(source_path, old, parent)
    old_state = state[kept]
    original_tests = selected[: 2 * width]
    np.testing.assert_array_equal(
        original_tests, np.searchsorted(kept, first + original_tests) - first
    )
    free = lower_potential_coefficients(trial, trial["projection"], state[:lc, None])
    field = igrf_snapshot()
    quadrature = None
    if args.work_rule:
        order, longitudes = args.work_rule
        # Integrate each piece of both numerical source inverses, as
        # well as the native potential. q=mu for closed charts, while
        # On caps q=1-cos(angle); the work coordinate is sin(angle).
        knots = np.unique(
            np.concatenate([splines(rule[0]).t for rule in (test_rule, args.field_rule)])
        )
        quadrature = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=dict(closed=knots, cap=np.sqrt(knots * (2 - knots))),
        )
        _, membership = np.unique(quadrature["labels"][:, 1], return_inverse=True)
    else:
        longitudes = parent["work_rule"]["longitudes"]
    stop = longitudes if args.stop_after is None else args.stop_after
    if not 0 < stop <= longitudes:
        parser.error("Choose a stop within the surface rule.")
    started = perf_counter()

    def integrate(index):
        path = parts / f"v{index:03d}.npz"
        if path.exists():
            return
        if quadrature is None:
            table, retained, extra = lower_current_samples(
                base, lineage, source_parts, parent, index
            )
        else:
            table = {k: v[membership == index] for k, v in quadrature.items()}
            table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        tests = sheet_gradients(test_coeff, test_rule, table)
        if args.source == "assembly":
            currents = np.empty((*retained.shape[:2], len(old_state) - first))
            currents[..., old_indices], currents[..., new_indices] = retained, extra
            K = currents @ old_state[first:] + tests[..., 2 * width :] @ state[inserted]
            tests[..., : 2 * width] = currents[..., original_tests]
        else:
            gradients = sheet_gradients(field_coeff, args.field_rule, table)
            K = gradients[..., 0] + np.cross(table["points"] / INNER, gradients[..., 1])
        _, gradient = lower_potential_traces(
            trial, geometry, table, trial["projection"], coefficients=free, include_scalar=False
        )
        K += np.cross(table["points"] / INNER, gradient[..., 0])
        moments, lower_power = lower_work(trial, geometry, table, field, K, tests)
        np.savez_compressed(path, moments=moments, power=lower_power)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for begin in range(0, stop, 4 * args.workers):
            list(pool.map(integrate, range(begin, min(begin + 4 * args.workers, stop))))
            print(
                "Retained work strips",
                min(begin + 4 * args.workers, stop),
                "/",
                longitudes,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    if stop < longitudes:
        return
    moments, lower_power = np.zeros(len(tested)), 0.0
    for index in range(longitudes):
        with np.load(parts / f"v{index:03d}.npz") as saved:
            moments += saved["moments"]
            lower_power += float(saved["power"])
    groups = {}
    for name, sl in (
        ("lower_potential", slice(0, lc)),
        ("closed_P6_P7", slice(lc, lc + 2 * width)),
        ("closed_P8_P15", slice(lc + 2 * width, None)),
    ):
        observed = moments[sl] / scales[sl] / np.sqrt(power)
        defect = (moments - assembled)[sl] / scales[sl] / np.sqrt(power)
        groups[name] = dict(
            maximum_scaled_work=float(max(abs(observed))),
            maximum_scaled_matrix_disagreement=float(max(abs(defect))),
            scaled_work_norm=float(np.linalg.norm(observed)),
        )
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        moments=moments,
        assembled=assembled,
        tested=tested,
        scales=scales,
        power=power,
        lower_power=lower_power,
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        **signature,
        groups=groups,
        lower_power=lower_power,
        normalization="Each test divided by its assembled dissipative norm and sqrt(total homogeneous work); not a physical field-error percentage.",
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed retained work", groups, flush=True)


if __name__ == "__main__":
    main()
