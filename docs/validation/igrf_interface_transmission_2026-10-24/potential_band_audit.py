"""Continue a steady solution into the enlarged potential space.

Use the parent's independently evaluated residual for every old row
and the new cross-work for the added rows. The bordered matrix supplies
one correction, not the claimed new operator. This avoids throwing away
the converged old solution and restarting from its approximate matrix.
Every amplitude responds; no old field is frozen.

Re-evaluate the complete physical work of that seed, retaining the
exactly unchanged upper form. The resulting audit can be continued by
steady_work_refinement.py. This is not a dynamic or energy validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from lower_work_fields import digest
from potential_band_refinement import extend_potential_band
from sheet_source_work import lower_source_work
from steady_check import read_steady
from steady_spatial_check import coupled_steady_state


def main():
    """Make and audit an enlarged, coupled initial state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--rule", type=int, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    h, geometry, assembly = read_steady(args.extension)
    parent_path = Path(assembly["options"]["steady"])
    parent_h, _, parent = read_steady(parent_path)
    if not parent.get("complete_work_action", False):
        parser.error("Continue a state whose complete physical work was evaluated.")
    embedded, kept, added = extend_potential_band(
        parent_h, assembly["options"]["longitude_degree"], assembly["options"]["radial_degree"]
    )
    for key in h:
        if key != "steady":
            np.testing.assert_array_equal(embedded[key], h[key], err_msg=key)
    last = parent["history"][-1]["step"]
    checkpoint = parent_path.with_suffix(".parts") / f"step-{last}.npz"
    upper_path = parent_path.with_suffix(".parts") / "upper-work.npz"
    cross_path = args.extension.with_suffix(".parts") / "work.npz"
    if (
        digest(checkpoint) != parent["work_checkpoints"][str(checkpoint)]
        or digest(upper_path) != parent["upper_work_sha256"]
        or digest(cross_path) != assembly["work_sha256"]
    ):
        parser.error("Changed physical work; do not reuse mismatched equations.")
    if min(args.rule) < 2 or args.rule[2] <= 2 * args.rule[1]:
        parser.error("Resolve the declared physical work rule.")
    paths = [
        args.extension,
        args.extension.with_suffix(".json"),
        parent_path,
        parent_path.with_suffix(".json"),
        checkpoint,
        upper_path,
        cross_path,
        Path(parent["geometry"]),
        Path(__file__),
        Path(lower_source_work.__code__.co_filename),
    ]
    paths += [Path(p) for p in assembly["provenance"] if p.endswith(".py")]
    provenance = {str(p): digest(p) for p in paths}
    started = perf_counter()
    seed = args.output.with_name(args.output.stem + "-seed.npz")
    if seed.exists():
        seeded_h, _, seed_report = read_steady(seed)
        if seed_report["provenance"] != provenance:
            parser.error("Changed seed inputs; use a fresh output.")
        h = seeded_h
    else:
        residual = np.zeros(len(h["steady"]))
        with np.load(checkpoint) as saved:
            np.testing.assert_array_equal(saved["state"], parent_h["steady"])
            residual[kept] = saved["work"]
        with np.load(cross_path) as saved:
            residual[added] = saved["reverse"][kept].T @ parent_h["steady"]
        with np.load(args.extension) as saved:
            D = saved["D"]
        correction, algebraic = coupled_steady_state(D, residual)
        h["steady"] = embedded["steady"] + correction
        del D
        np.savez_compressed(seed, **h)
        seed_report = dict(
            scope=__doc__,
            full_model_accepted=False,
            dynamic_solve=False,
            complete_work_action=False,
            geometry=parent["geometry"],
            sha256=digest(seed),
            provenance=provenance,
            algebraic_correction_residual=algebraic,
            executed_source=Path(__file__).read_text(),
        )
        seed.with_suffix(".json").write_text(
            json.dumps(seed_report, indent=2, allow_nan=False) + "\n"
        )
    print("Auditing all physical rows of coupled potential seed", seed, flush=True)
    with np.load(upper_path) as saved:
        indices, upper_D, upper_f = kept[saved["indices"]], saved["D"], saved["f"]
    np.testing.assert_array_equal(np.intersect1d(indices, added), [])
    state = h["steady"]
    work, power, potentials, charge = lower_source_work(h, geometry, state[:, None], args.rule)
    forcing = np.zeros_like(state)
    forcing[indices] = upper_f
    work[indices, 0] += upper_D @ state[indices] + upper_f
    with np.load(args.extension) as saved:
        scale = np.sqrt(np.diag(saved["D"]))
    residual = float(np.linalg.norm(work[:, 0] / scale) / np.linalg.norm(forcing / scale))
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed physical input: {path}")
    np.savez_compressed(
        args.output,
        state=state,
        work=work[:, 0],
        forcing=forcing,
        upper_indices=indices,
        upper_D=upper_D,
        upper_f=upper_f,
        lower_power=power,
        potentials=potentials,
        charge=charge,
    )
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        complete_work_action=True,
        steady_sha256=seed_report["sha256"],
        sha256=digest(args.output),
        geometry=parent["geometry"],
        options=dict(
            steady=str(seed), lower_rule=args.rule, upper_rule=parent["physical_upper_work_rule"]
        ),
        reused_upper_form=str(upper_path),
        scaled_residual_relative_to_drive=residual,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Complete potential-band work audit",
        residual,
        "seconds",
        perf_counter() - started,
        flush=True,
    )


if __name__ == "__main__":
    main()
