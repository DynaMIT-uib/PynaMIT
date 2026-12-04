"""Check finer upper spaces against the unchanged candidate.

The earlier failed 128/160/192 study remains a separate record. This
192/256/384 study keeps the degree-192 candidate and all frozen scales.
A passing upper-only comparison does not qualify a jointly finer parent.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Include observer uncertainty for each changed trajectory."""
    root = Path("docs/validation")
    checks, sources = [], []
    for field, original_name, value_key, extra_axis in (
        ("Br", "mage_lifted_joint_Br_refined_2026-10-09.npz", "2_5120_128", False),
        ("observables", "mage_lifted_joint_observables_2026-10-09.npz", "64", True),
    ):
        path = root / f"mage_lifted_upper_finer_{field}_2026-10-09.npz"
        original_path = root / original_name
        sources += [path, original_path]
        with np.load(path) as saved, np.load(original_path) as original:
            meta = json.loads(str(saved["metadata_json"]))
            old_meta = json.loads(str(original["metadata_json"]))
            assert meta["completed"] and meta["samples"] == old_meta["samples"]
            for width in (2.0, 5.0):
                values = saved[f"{width}/{value_key}"]
                old = original[f"{width}/{value_key}"]
                uncertainty = saved[f"{width}/uncertainty"]
                scale = saved[f"{width}/frozen_scale"]
                np.testing.assert_array_equal(scale, original[f"{width}/frozen_scale"])
                if not extra_axis:
                    values, old, uncertainty, scale = (
                        v[None] for v in (values, old, uncertainty, scale)
                    )
                np.testing.assert_array_equal(values[..., 2], values[..., 1] - values[..., 0])
                denominator = scale[..., None, None, :]
                replay_fraction = float(
                    (abs(values[:, :, :, 0] - old[:, :, :, -1]) / scale[..., None, :]).max()
                )
                assert replay_fraction < 1e-9
                increments = (
                    abs(np.diff(values, axis=3))
                    + uncertainty[:, :, :, :-1]
                    + uncertainty[:, :, :, 1:]
                )
                full_change = (
                    abs(values[:, :, :, -1] - values[:, :, :, 0])
                    + uncertainty[:, :, :, -1]
                    + uncertainty[:, :, :, 0]
                )
                precise = uncertainty <= 0.0001 * denominator
                passed = increments <= 0.0025 * denominator
                total_pass = full_change <= 0.005 * scale[..., None, :]
                checks.append(
                    dict(
                        fields=meta["fields"],
                        half_width_degrees=width,
                        original_candidate_replay_fraction=replay_fraction,
                        maximum_increment_plus_uncertainty_fraction=(increments / denominator)
                        .max(axis=(0, 1, 2, 4, 5))
                        .tolist(),
                        maximum_192_to_384_change_fraction=float(
                            (full_change / scale[..., None, :]).max()
                        ),
                        maximum_uncertainty_fraction=float((uncertainty / denominator).max()),
                        failed_increments=int(np.count_nonzero(~passed)),
                        failed_uncertainties=int(np.count_nonzero(~precise)),
                        failed_192_to_384_comparisons=int(np.count_nonzero(~total_pass)),
                        all_listed_checks_pass=bool(
                            passed.all() and precise.all() and total_pass.all()
                        ),
                    )
                )
                print(checks[-1], flush=True)
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        checks=checks,
        samples=meta["samples"],
        states=["reference", "response", "correction"],
        unchanged_candidate_upper_degree=192,
        refined_upper_degrees=[192, 256, 384],
        all_listed_checks_pass=all(row["all_listed_checks_pass"] for row in checks),
        increment_fraction=0.0025,
        uncertainty_fraction=0.0001,
        candidate_comparison_fraction=0.005,
        qualification="Upper-space solution sensitivity only. The common-source/interface controls, jointly finer parent and other native sectors/loads remain separate.",
        sources=[],
    )
    for path in [*sources, Path(__file__)]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    (root / "mage_lifted_upper_finer_summary_2026-10-09.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
