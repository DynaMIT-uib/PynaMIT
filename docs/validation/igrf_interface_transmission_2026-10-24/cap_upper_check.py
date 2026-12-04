"""Cross bounded-cap current and upper-potential resolution.

Reuse one verified current-border assembly in the larger upper space.
The smaller upper space is its exact coordinate subspace, not a field
fit. Continue both independently corrected parent equilibria; retain
all lower potentials, FACs, sheets and Hall cross terms. Re-evaluate
physical work after every update. The inherited matrix is only a
preconditioner. Direct boundary/current/ribbon observers then evaluate
the same four physical states. No energy or dynamic acceptance follows
from this steady convergence experiment.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from cap_longitude_refinement import extend_cap_currents
from check_blas_concurrency import verify_worker_environment
from coordinated_steady_check import physical_path_checks, refine_nested_states
from lower_work_fields import digest
from sheet_source_work import current_work_moments, lower_source_work
from steady_check import read_steady
from upper_refinement import upper_embedding


def upper_state_embedding(coarse, fine):
    """Embed upper potentials exactly; every other field agrees."""
    ct = {k.removeprefix("trial_"): v for k, v in coarse.items() if k.startswith("trial_")}
    ft = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    rows = upper_embedding(ct, ft)
    nc, nf = (h["trial_upper_potential_coordinates"].shape[-1] for h in (coarse, fine))
    C = fine["trial_upper_potential_coordinates"][:, :nc]
    np.testing.assert_array_equal(C[rows], coarse["trial_upper_potential_coordinates"])
    np.testing.assert_array_equal(C[np.setdiff1d(np.arange(len(C)), rows)], 0)
    changed = {
        "steady",
        "trial_upper_potential_degree",
        "trial_upper_interface_longitude_degree",
        "trial_upper_potential_coordinates",
    }
    if set(coarse) != set(fine):
        raise ValueError("Both parent states must describe the same physical quantities.")
    for key in coarse.keys() - changed:
        np.testing.assert_array_equal(coarse[key], fine[key], err_msg=key)
    first = int(ct["upper_interface_start"]) + nc
    return np.r_[np.arange(first), np.arange(first, len(coarse["steady"])) + nf - nc]


def main():
    """Save the matched state batch before its independent observers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True, help="Current-border .parts.")
    parser.add_argument("--coarse-upper", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    if args.output.exists() and json.loads(args.output.read_text())["checks_complete"]:
        parser.error("Preserve completed evidence; choose a fresh output.")
    started = perf_counter()
    preparation = args.preparation / "inputs.json"
    inputs = json.loads(preparation.read_text())
    options = inputs["options"]
    if options["cap_degree"] is None:
        parser.error("Use a bounded-cap radial extension.")
    for path, expected in inputs["provenance"].items():
        if digest(Path(path)) != expected:
            parser.error(f"Changed assembly input: {path}")
    parent_path = Path(options["steady"])
    parent, geometry, parent_report = read_steady(parent_path)
    coarse, _, coarse_report = read_steady(args.coarse_upper)
    if coarse_report["geometry"] != parent_report["geometry"]:
        parser.error("Both corrected parents must use the same geometry.")
    for report in (parent_report, coarse_report):
        if not report["complete_work_action"] or (
            report["physical_work_rule"] != options["audit_rule"]
            or report["physical_upper_work_rule"] != options["upper_rule"]
        ):
            parser.error("Both parents need the same independently audited work rules.")
    upper_kept = upper_state_embedding(coarse, parent)
    h, _, _, kept, added = extend_cap_currents(
        geometry, parent, options["cap_degree"], int(parent["cap_longitude_degree"])
    )
    n = len(kept) + len(added)
    h["steady"] = np.zeros(n)
    seeds = np.zeros((n, 2))
    seeds[kept[upper_kept], 0], seeds[kept, 1] = coarse["steady"], parent["steady"]
    active = [np.sort(np.r_[kept[upper_kept], added]), np.arange(n)]
    paths = [
        preparation,
        args.coarse_upper,
        args.coarse_upper.with_suffix(".json"),
        Path(__file__),
        Path(refine_nested_states.__code__.co_filename),
        Path(lower_source_work.__code__.co_filename),
        *map(Path, inputs["provenance"]),
    ]
    blocks = []
    for name in ("lower-work", "upper-work"):
        path = args.preparation / (name + ".npz")
        if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            parser.error(f"Changed assembled work: {path}")
        with np.load(path) as saved:
            blocks.append(dict(saved))
        paths.extend((path, path.with_suffix(".json")))
    lower, upper = blocks
    indices = upper["indices"]
    new_local = np.searchsorted(indices, added)
    np.testing.assert_array_equal(indices[new_local], added)
    D, f = np.zeros((n, n)), np.zeros(n)
    with np.load(options["preconditioner"]) as saved:
        D[np.ix_(kept, kept)], f[kept] = saved["D"], saved["f"]
    D[:, added], D[np.ix_(added, kept)] = lower["forward"], lower["reverse"][kept].T
    D[np.ix_(indices, added)] += upper["D"][:, new_local]
    old_local = np.flatnonzero(~np.isin(indices, added))
    D[np.ix_(added, indices[old_local])] += upper["D"][np.ix_(new_local, old_local)]
    f[added] = upper["f"][new_local]
    del lower, blocks
    # The old physical E fields are unchanged by embedding. Their
    # saved Hodge scalars supply ALL new current-test moments without
    # repeating a field solve. This is source reciprocity, not D*x.
    initial = np.zeros_like(seeds)
    potential_fields, powers, charges = [], [], []
    lower_count = int(h["trial_upper_interface_start"])
    first = lower_count + h["trial_upper_potential_coordinates"].shape[-1]
    parent_actions = []
    for j, (path, report) in enumerate(
        ((args.coarse_upper, coarse_report), (parent_path, parent_report))
    ):
        checkpoint = path.with_suffix(".parts") / f"step-{report['history'][-1]['step']}.npz"
        if digest(checkpoint) != report["work_checkpoints"][str(checkpoint)]:
            parser.error("Changed parent physical work.")
        with np.load(checkpoint) as saved:
            np.testing.assert_array_equal(saved["state"], (coarse, parent)[j]["steady"])
            initial[:lower_count, j] = saved["work"][:lower_count]
            potential_fields.append(saved["potentials"])
            powers.append(saved["power"])
            charges.append(saved["charge"])
            parent_actions.append(saved["work"])
        paths.append(checkpoint)
    potentials = np.concatenate(potential_fields, axis=-1)[..., [0, 2, 1, 3]]
    initial[first:] = current_work_moments(h, geometry, potentials, options["audit_rule"])
    initial[indices] += upper["D"] @ seeds[indices] + upper["f"][:, None]
    scale = np.sqrt(np.diag(D))
    embedding_errors = [
        float(
            np.linalg.norm((initial[i, j] - parent_actions[j]) / scale[i])
            / np.linalg.norm(f[i] / scale[i])
        )
        for j, i in enumerate((kept[upper_kept], kept))
    ]
    if max(embedding_errors) > 1e-10:
        raise ArithmeticError(f"Embedded physical work changed: {embedding_errors}")
    cases = [
        dict(
            name=f"capP{options['cap_degree']}-upper{int(original['trial_upper_potential_degree'])}",
            retained_indices=selection.tolist(),
        )
        for selection, original in zip(active, (coarse, parent), strict=True)
    ]
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    provenance = {str(p): digest(p) for p in paths}
    signature = dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed comparison inputs; choose a fresh output.")
    elif any(parts.iterdir()):
        parser.error("Unidentified comparison checkpoints.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    initial_path = parts / "physical-work-0.npz"
    if not initial_path.exists():
        np.testing.assert_array_equal([q[0] for q in charges], 0)
        pending = initial_path.with_suffix(".pending.npz")
        np.savez_compressed(
            pending,
            states=seeds,
            work=initial,
            power=np.concatenate(powers),
            potentials=potentials,
            charge=np.r_[0, charges[0][1], charges[1][1], charges[0][2], charges[1][2]],
        )
        pending.replace(initial_path)
    print(
        "Embedded parents and evaluated new current-test work",
        perf_counter() - started,
        flush=True,
    )

    def work(batch):
        result, power, potentials, charge = lower_source_work(
            h, geometry, batch, options["audit_rule"]
        )
        result[indices] += upper["D"] @ batch[indices] + upper["f"][:, None]
        return result, power, potentials, charge

    states, history = refine_nested_states(
        D, f, seeds, cases, work, iterations=args.iterations, parts=parts
    )
    del D
    state_path = parts / "states.npz"
    cases = [
        dict(
            name=f"capP{int(original['cap_degree'])}-upper{int(original['trial_upper_potential_degree'])}"
        )
        for original in (coarse, parent)
    ] + cases
    states = np.column_stack((seeds, states))
    np.savez_compressed(state_path, states=states, cases=json.dumps(cases))
    carrier = args.output.with_suffix(".npz")
    np.savez_compressed(carrier, **dict(h, steady=states[:, -1]))
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent_report["geometry"],
        provenance=provenance,
        sha256=digest(carrier),
        reference_sha256=digest(carrier),
        options=dict(steady=str(carrier)),
        states=str(state_path),
        states_sha256=digest(state_path),
        cases=cases,
        history=history,
        physical_work_rule=options["audit_rule"],
        physical_upper_work_rule=options["upper_rule"],
        parent_work_embedding_errors=embedding_errors,
        work_checkpoints={str(p): digest(p) for p in sorted(parts.glob("physical-work-*.npz"))},
        executed_source=Path(__file__).read_text(),
    )
    # Save the independently re-evaluated states before long observers.
    args.output.write_text(json.dumps(dict(report, checks_complete=False), indent=2) + "\n")
    checks, observations = physical_path_checks(
        h,
        geometry,
        states,
        parts,
        longitudes=[0.7, 4.6],
        perimeter_order=12,
        source_order=32,
        flux_order=48,
        workers=args.workers,
    )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed physical input: {path}")
    args.output.write_text(
        json.dumps(
            dict(
                report,
                checks_complete=True,
                checks=checks,
                observations=observations,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Saved coupled cap/upper comparison", args.output, flush=True)


if __name__ == "__main__":
    main()
