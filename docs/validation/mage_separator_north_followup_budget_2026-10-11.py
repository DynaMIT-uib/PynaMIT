"""Combine targeted ribbon and potential-tail controls.

Keep the failing north-cap probes, both totals, all native rate samples
and original scales. This is a fixed-state error attribution, not
acceptance of other probes, source controls or the complete model.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_separator_limits import dipole_electric_components


def main():
    """Add measured errors before testing the residual."""
    root = Path("docs/validation")
    target_path = root / "mage_separator_north_current_Q24_Q32_2026-10-11.json"
    potential_paths = [
        root / f"mage_separator_closest_potential_L{degree}_Q40_2026-10-11.json"
        for degree in (3072, 4096)
    ] + [root / "mage_separator_limits_potential_Q40_2026-10-11.json"]
    output = root / "mage_separator_north_followup_budget_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    target = json.loads(target_path.read_text())
    potentials = [json.loads(p.read_text()) for p in potential_paths]
    assert all(r["completed"] for r in [target, *potentials])
    assert target["point_indices"] == [4, 5]
    assert [r["ribbon_order"] for r in target["checks"]] == [24, 32]
    values = []
    for report, ids in zip(potentials, ([0, 1], [0, 1], [4, 5]), strict=True):
        assert report["samples"] == target["samples"]
        assert report["states"] == target["states"][:2]
        np.testing.assert_array_equal(np.asarray(report["theta_deg"])[:, ids], target["theta_deg"])
        np.testing.assert_array_equal(np.asarray(report["phi_deg"])[ids], target["phi_deg"])
        assert report["volume_reconstruction"]["ribbon_order_per_interval"] == 40
        v = np.asarray(report["ribbon_potential"]["inductive_V_m"])[:, ids]
        v = np.concatenate((v, v[..., 1:] - v[..., :1]), axis=-1)
        values.append(dipole_electric_components(v, np.asarray(target["theta_deg"])[1]))
    increments = np.diff(values, axis=0)
    row = target["checks"][-1]
    residual = np.asarray(row["residual_V_m"])
    uncertainty = np.asarray(row["uncertainty_V_m"]) + abs(increments).max(axis=0)
    scale = np.asarray(target["frozen_scale_V_m"])[:, :, None, :]
    fraction = (abs(residual[:2]) + uncertainty[:2]) / scale
    passed = (fraction <= 0.001) & (uncertainty[:2] <= 0.0001 * scale)
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        controls={
            "source_flux": [64, 96, 128],
            "potential_ribbon": [24, 32, 40],
            "current_ribbon": [16, 24, 32],
            "potential_cutoff": [3072, 4096, 5120],
        },
        states=target["states"],
        samples=target["samples"],
        components=target["components"],
        point_indices=target["point_indices"],
        axes=target["axes"],
        residual_V_m=residual.tolist(),
        uncertainty_V_m=uncertainty.tolist(),
        frozen_scale_V_m=target["frozen_scale_V_m"],
        potential_cutoff_increments_V_m=increments.tolist(),
        passed_for_listed_controls=passed.tolist(),
        all_listed_checks_pass=bool(passed.all()),
        failed_checks=int(np.count_nonzero(~passed)),
        total_checks=passed.size,
        maximum_residual_plus_uncertainty_fraction_by_component_state=fraction.max(
            axis=(1, 2)
        ).tolist(),
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in [
                target_path,
                *potential_paths,
                Path(__file__),
                Path("scripts/tools/check_separator_limits.py"),
            ]
        ],
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        {
            key: report[key]
            for key in (
                "all_listed_checks_pass",
                "failed_checks",
                "total_checks",
                "maximum_residual_plus_uncertainty_fraction_by_component_state",
            )
        }
    )


if __name__ == "__main__":
    main()
