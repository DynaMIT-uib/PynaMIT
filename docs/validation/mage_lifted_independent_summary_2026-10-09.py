"""Audit separate coordinate refinements with fixed measurements.

Recompute the five-field tests from saved signed observations, not just
their summary flags. Every ladder must reach the identical parent state,
rate and final observer values. This tests sensitivity inside one parent
space, not convergence beyond that parent or the volume equations.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Keep both totals, their correction and the original scales."""
    root = Path("docs/validation")
    families = ("current", "closed", "cap", "upper")
    baseline = root / "mage_lifted_joint_subspaces_2026-10-09.npz"
    joint_sheet = root / "mage_lifted_joint_observables_2026-10-09.npz"
    joint_magnetic = root / "mage_lifted_joint_Br_refined_2026-10-09.npz"
    paths = [baseline, joint_sheet, joint_magnetic]
    with np.load(baseline) as saved:
        history = json.loads(str(saved["metadata_json"]))
        parent = {key: saved["32_128_64_192/" + key] for key in ("state", "rate")}
    reference = {}
    for width in (2.0, 5.0):
        with np.load(joint_sheet) as sheet, np.load(joint_magnetic) as magnetic:
            reference[width] = dict(
                values=np.concatenate(
                    (sheet[f"{width}/64"], magnetic[f"{width}/2_5120_128"][None])
                )[:, :, :, -1],
                scale=np.concatenate(
                    (sheet[f"{width}/frozen_scale"], magnetic[f"{width}/frozen_scale"][None])
                ),
            )
    checks = []
    for family in families:
        subspaces = root / f"mage_lifted_{family}_subspaces_2026-10-09.npz"
        sheet_path = root / f"mage_lifted_{family}_observables_2026-10-09.npz"
        magnetic_path = root / f"mage_lifted_{family}_Br_2026-10-09.npz"
        paths.extend((subspaces, sheet_path, magnetic_path))
        with np.load(subspaces) as saved:
            meta = json.loads(str(saved["metadata_json"]))
            assert meta["completed"] and meta["refined_families"] == [family]
            assert meta["samples"] == history["samples"]
            for key, value in parent.items():
                np.testing.assert_array_equal(saved["32_128_64_192/" + key], value)
        for width in (2.0, 5.0):
            with np.load(sheet_path) as sheet, np.load(magnetic_path) as magnetic:
                for saved in (sheet, magnetic):
                    observation = json.loads(str(saved["metadata_json"]))
                    assert observation["completed"]
                    assert observation["samples"] == meta["samples"]
                    assert observation["levels"] == meta["levels"]
                    assert observation["states"] == ["reference", "response", "correction"]
                    assert observation["phases"] == [6, -6]
                values = np.concatenate(
                    (sheet[f"{width}/64"], magnetic[f"{width}/2_5120_128"][None])
                )
                scale = np.concatenate(
                    (sheet[f"{width}/frozen_scale"], magnetic[f"{width}/frozen_scale"][None])
                )
                uncertainty = np.concatenate(
                    (sheet[f"{width}/uncertainty"], magnetic[f"{width}/uncertainty"][None])
                )
                recorded_pass = np.concatenate(
                    (
                        sheet[f"{width}/increment_passed"],
                        magnetic[f"{width}/increment_passed"][None],
                    )
                )
                recorded_precision = np.concatenate(
                    (
                        sheet[f"{width}/quadrature_passed"],
                        magnetic[f"{width}/uncertainty_passed"][None],
                    )
                )
            np.testing.assert_array_equal(values[:, :, :, -1], reference[width]["values"])
            np.testing.assert_array_equal(scale, reference[width]["scale"])
            np.testing.assert_array_equal(values[..., 2], values[..., 1] - values[..., 0])
            assert np.all(scale > 0) and np.all(uncertainty >= 0)
            increment = abs(np.diff(values, axis=3))
            error = uncertainty[:, :, :, 1:] + uncertainty[:, :, :, :-1]
            denominator = scale[..., None, None, :]
            fractions = (increment + error) / denominator
            passed = increment + error <= 0.0025 * denominator
            precise = uncertainty <= 0.0001 * denominator
            np.testing.assert_array_equal(passed, recorded_pass)
            np.testing.assert_array_equal(precise, recorded_precision)
            checks.append(
                dict(
                    family=family,
                    levels=meta["levels"],
                    half_width_degrees=width,
                    increment_measurements=passed.size,
                    failed_increment_measurements=int(np.count_nonzero(~passed)),
                    failed_uncertainty_measurements=int(np.count_nonzero(~precise)),
                    all_listed_checks_pass=bool(passed.all() and precise.all()),
                    maximum_increment_plus_uncertainty_fraction_by_step=fractions.max(
                        axis=(0, 1, 2, 4, 5)
                    ).tolist(),
                    maximum_increment_plus_uncertainty_fraction_by_field=fractions.max(
                        axis=(1, 2, 3, 4, 5)
                    ).tolist(),
                    maximum_uncertainty_fraction=float((uncertainty / denominator).max()),
                    maximum_interface_jump_V_m=[
                        max(row["maximum_jump_amplitude_V_m"]) for row in meta["cases"]
                    ],
                )
            )
            print(family, width, checks[-1], flush=True)
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        comparison_kind="re_solved_state_space_with_fixed_history_observer_refinement",
        fields=["K_theta", "K_phi", "E_theta", "E_phi", "B_r"],
        units=["A/m", "A/m", "V/m", "V/m", "T"],
        states=["reference", "response", "correction"],
        phases=[6, -6],
        samples=history["samples"],
        increment_fraction=0.0025,
        uncertainty_fraction=0.0001,
        exact_common_parent_state_and_rate=True,
        exact_common_parent_observations=True,
        unchanged_frozen_scales=True,
        checks=checks,
        all_listed_checks_pass=all(row["all_listed_checks_pass"] for row in checks),
        increment_measurements=sum(row["increment_measurements"] for row in checks),
        qualifications=[
            "Every ladder is a new Galerkin solve, not coefficient deletion from the parent trajectory.",
            "The correction uses the larger total-field scale; relative accuracy of an arbitrarily small correction is not claimed.",
            "Not every sequence is monotone. Both final increments, including observer uncertainty, must separately meet the fixed budget.",
            "One m=6 sector, two axisymmetric loads and one fixed parent only. A separately finer parent and additional native sectors/loads remain required.",
            "These finite-area observables do not replace volume, surface or distributional interface checks.",
        ],
        sources=[],
    )
    for path in [*paths, Path(__file__)]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    (root / "mage_lifted_independent_summary_2026-10-09.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
