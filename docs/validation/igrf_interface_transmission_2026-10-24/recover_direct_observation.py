"""Recover endpoint results after the observer's JSON-only failure.

The original process completed both Green evaluations and its immutable
input hash check, then saved arrays before JSON rejected list[Path].
Do not rerun or modify those arrays. Match every stored state and Hodge
array to the completed step-2 observation, then re-integrate its named
physical paths. Keep this recovery distinct from the original run.
"""

import json
from pathlib import Path

import numpy as np
from boundary_error_budget import edge_voltages
from lower_work_fields import digest

base = Path(__file__).parent
reference = base / "cap-current-interim-step2-20261113.json"
arrays = base / "cap-current-interim-step2-direct-20261113.npz"
output = base / "cap-current-interim-step2-direct-recovered-v2-20261114.json"
if output.exists():
    raise FileExistsError(output)
report = json.loads(reference.read_text())
paths = [Path(report["checks"][j]["path"]) for j in (1, 3)]
if [p.name for p in paths] != ["cap-v0-leg1.npz", "cap-v1-leg1.npz"]:
    raise ValueError("The saved command evaluated these two paths in this order.")
provenance = {
    str(p): digest(p)
    for p in (
        reference,
        reference.with_suffix(".npz"),
        arrays,
        Path(__file__),
        base / "observe-direct-original-20261114.tar.gz",
        Path(edge_voltages.__code__.co_filename),
    )
}
if digest(reference.with_suffix(".npz")) != report["arrays_sha256"]:
    raise ValueError("Changed reference observation.")
checks = []
with np.load(arrays) as data, np.load(reference.with_suffix(".npz")) as original:
    for name in ("states", "lower_hodge"):
        np.testing.assert_array_equal(data[name], original[name])
    # Recomputed Hodge arithmetic is not bitwise identical.
    # Compare physical columns; analytic controls must not set scale.
    a = data["upper_hodge_k128"][..., [0, 1, 4, 5]]
    b = original["upper_hodge_k128"][..., [0, 1, 4, 5]]
    hodge_relative_difference = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * abs(b).max())
    for j, path in enumerate(paths):
        if digest(path) != report["provenance"][str(path)]:
            raise ValueError("Changed physical path.")
        provenance[str(path)] = digest(path)
        with np.load(path) as saved:
            endpoint = dict(saved)
        low = edge_voltages(endpoint, data[f"direct_lower_E_{j}"])
        high = edge_voltages(endpoint, data[f"direct_upper_E_{j}"], upper=True)
        prior = next(
            row for row in report["checks"] if row["path"] == str(path) and row["intervals"] == 128
        )
        reconstructed = np.asarray(prior["reconstructed_ribbon_V"])
        checks.append(
            dict(
                path=str(path),
                source_order=32,
                lower_V=low.tolist(),
                upper_V=high.tolist(),
                ribbon_V=(high - low).tolist(),
                direct_minus_hodge_V=(high - low - reconstructed).tolist(),
                upper_loop_V=high.sum(axis=0).tolist(),
                lower_loop_V=low.sum(axis=0).tolist(),
            )
        )
if any(digest(Path(p)) != value for p, value in provenance.items()):
    raise ValueError("Changed input during recovery.")
result = dict(
    scope=__doc__,
    full_model_accepted=False,
    intermediate_only=True,
    original_json_failed=True,
    executed_source=Path(__file__).read_text(),
    upper_hodge_relative_difference=hodge_relative_difference,
    original_endpoint_elapsed_seconds=1168.3685775420163,
    snapshot=report["snapshot"],
    checks=checks,
    provenance=provenance,
    original_command_paths=[str(p) for p in paths],
)
output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps(checks, indent=2))
