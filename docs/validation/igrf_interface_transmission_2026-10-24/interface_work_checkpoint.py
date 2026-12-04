"""Export the bordered interface work for ordinary iterative refinement.

Reuse the verified cross blocks and final physical-work action. The
matrix remains a PRECONDITIONER, not a newly assembled physical form.
This lets steady_work_refinement continue the saved state without
repeating either boundary assembly or its completed work evaluation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from cap_longitude_refinement import extend_cap_currents
from interface_current_refinement import extend_interface_currents
from lower_work_fields import digest
from steady_check import read_steady


def main():
    """Export the verified numerical border and physical action."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matrix_path = args.output.with_name(args.output.stem + "-preconditioner.npz")
    paths = [
        args.output,
        args.output.with_suffix(".json"),
        matrix_path,
        matrix_path.with_suffix(".json"),
    ]
    if any(p.exists() for p in paths):
        parser.error("Preserve existing work evidence; choose a fresh output.")
    h, geometry, report = read_steady(args.steady)
    parts = args.steady.with_suffix(".parts")
    preparation = json.loads((parts / "inputs.json").read_text())
    options = preparation["options"]
    old_path, operator_path = Path(options["steady"]), Path(options["preconditioner"])
    for path in (old_path, operator_path):
        if digest(path) != preparation["provenance"][str(path)]:
            parser.error("Changed parent state or preconditioner.")
    old, _, _ = read_steady(old_path)
    if options.get("cap_degree") is None:
        embedded, kept, added, _ = extend_interface_currents(
            geometry, old, options["longitude_degree"]
        )
    else:
        embedded, _, _, kept, added = extend_cap_currents(
            geometry, old, options["cap_degree"], int(old["cap_longitude_degree"])
        )
    if set(h) != set(embedded):
        parser.error("Expected the declared interface-current extension.")
    for key in h:
        if key != "steady":
            np.testing.assert_array_equal(h[key], embedded[key], err_msg=key)

    work_path = parts / f"step-{report['history'][-1]['step']}.npz"
    checkpoints = [parts / "lower-work.npz", parts / "upper-work.npz", work_path]
    saved = []
    for path in checkpoints:
        if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            parser.error(f"Changed work checkpoint: {path}")
        with np.load(path) as z:
            saved.append(dict(z))
    lower, upper, action = saved
    if digest(work_path) != report["work_checkpoints"][str(work_path)]:
        parser.error("Changed final physical work.")
    np.testing.assert_array_equal(action["state"], h["steady"])
    indices = upper["indices"]
    new_local = np.searchsorted(indices, added)
    np.testing.assert_array_equal(indices[new_local], added)
    n = len(h["steady"])
    D, f = np.zeros((n, n)), np.zeros(n)
    with np.load(operator_path) as z:
        D[np.ix_(kept, kept)], f[kept] = z["D"], z["f"]
    D[:, added], D[np.ix_(added, kept)] = lower["forward"], lower["reverse"][kept].T
    D[np.ix_(indices, added)] += upper["D"][:, new_local]
    old_local = np.flatnonzero(~np.isin(indices, added))
    D[np.ix_(added, indices[old_local])] += upper["D"][np.ix_(new_local, old_local)]
    f[added] = upper["f"][new_local]

    dependencies = [
        args.steady,
        args.steady.with_suffix(".json"),
        old_path,
        operator_path,
        parts / "inputs.json",
        *checkpoints,
        Path(report["geometry"]),
        Path(__file__),
        Path(extend_interface_currents.__code__.co_filename),
        Path(extend_cap_currents.__code__.co_filename),
    ]
    provenance = {str(p): digest(p) for p in dependencies}
    common = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=report["geometry"],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    np.savez_compressed(matrix_path, **h, D=D, f=f)
    matrix_path.with_suffix(".json").write_text(
        json.dumps(dict(common, sha256=digest(matrix_path), preconditioner_only=True), indent=2)
        + "\n"
    )
    np.savez_compressed(
        args.output,
        **action,
        forcing=f,
        upper_indices=indices,
        upper_D=upper["D"],
        upper_f=upper["f"],
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                common,
                sha256=digest(args.output),
                complete_work_action=True,
                steady_sha256=report["sha256"],
                options=dict(
                    steady=str(args.steady),
                    lower_rule=report["physical_work_rule"],
                    upper_rule=report["physical_upper_work_rule"],
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Exported verified preconditioner and final work", matrix_path, args.output, flush=True)


if __name__ == "__main__":
    main()
