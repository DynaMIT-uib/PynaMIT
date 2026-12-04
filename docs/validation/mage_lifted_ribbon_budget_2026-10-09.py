"""Apply frozen endpoint budgets to the lifted ribbon refinement.

The old pilot supplies scales only. The three diagnostic reports must
use the same new trajectory, physical endpoints and source versions.
This qualifies the ribbon rule, not the independent field-source errors.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Retain both totals and their separate physical-side errors."""
    root = Path("docs/validation")
    paths = [root / f"mage_lifted_mapped_Q{q}_F32_2026-10-08.json" for q in (8, 12, 16)]
    reports = [json.loads(path.read_text()) for path in paths]
    pilot_path = root / "mage_steady64_endpoints_coarse_2026-10-03.json"
    pilot = json.loads(pilot_path.read_text())
    final = reports[-1]
    for row, order in zip(reports, (8, 12, 16), strict=True):
        assert row["completed"] and row["states"] == ["reference", "response"]
        assert row["samples"] == pilot["samples"] == final["samples"]
        assert row["sources"] == final["sources"]
        for name in ("theta_deg", "phi_deg", "radii_m", "closed"):
            assert row[name] == pilot["endpoints"][name] == final[name]
        for name in ("lift_degree", "state_upper_degree", "quadratic_cusp"):
            assert row[name] == final[name]
        settings = row["volume_reconstruction"]
        assert settings["ribbon_order_per_interval"] == order
        for name in ("potential_degree", "lower_image_degree", "current_field", "theta_intervals"):
            assert settings[name] == final["volume_reconstruction"][name]
        for name in ("required_V_m", "transported_V_m"):
            np.testing.assert_array_equal(
                row["mapped_electric"][name], final["mapped_electric"][name]
            )

    pilot_sides = np.asarray(
        [pilot["endpoints"][name] for name in ("required_electric", "mapped_electric")]
    )
    scale = np.linalg.norm(pilot_sides, axis=1).max(axis=(0, 2))
    scale = np.concatenate((scale, scale.max(axis=-1, keepdims=True)), axis=-1)
    assert np.all(scale > 0)
    sides = []
    for row in reports:
        E = row["mapped_electric"]
        mapped = np.asarray(E["transported_V_m"]) + E["inductive_V_m"]
        values = np.stack((mapped, -np.asarray(E["required_V_m"])))
        np.testing.assert_array_equal(values.sum(axis=0), E["residual_V_m"])
        sides.append(np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1))
    sides = np.asarray(sides)
    increments = np.diff(sides, axis=0)
    # Estimate each physical side separately, then add their errors.
    uncertainty = np.linalg.norm(increments, axis=2).max(axis=0).sum(axis=0)
    residual = sides[-1].sum(axis=0)
    norm = np.linalg.norm(residual, axis=0)
    passed = (norm + uncertainty <= 0.001 * scale[:, None]) & (
        uncertainty <= 0.0001 * scale[:, None]
    )
    report = dict(
        completed=True,
        full_model_accepted=False,
        comparison_kind="fixed_history_diagnostic",
        scope="Same-history endpoint law, qualified for ribbon quadrature only; not G3.",
        samples=final["samples"],
        states=["reference", "response", "correction"],
        axes=["ribbon", "sample", "state"],
        residual_axes=["component", "ribbon", "sample", "state"],
        control="ribbon_order_per_interval",
        levels=[8, 12, 16],
        frozen_scale_V_m=scale.tolist(),
        residual_V_m=residual.tolist(),
        physical_side_increments_V_m=increments.tolist(),
        uncertainty_V_m=uncertainty.tolist(),
        passed_for_listed_control=passed.tolist(),
        all_listed_checks_pass=bool(passed.all()),
        measurements=passed.size,
        maximum_residual_V_m=norm.max(axis=(0, 1)).tolist(),
        maximum_uncertainty_V_m=uncertainty.max(axis=(0, 1)).tolist(),
        maximum_residual_plus_uncertainty_fraction=float(
            ((norm + uncertainty) / scale[:, None]).max()
        ),
        maximum_uncertainty_fraction=float((uncertainty / scale[:, None]).max()),
        residual_fraction=0.001,
        uncertainty_fraction=0.0001,
        qualifications=[
            "Residuals are not monotonic at this very small scale; no extrapolated exactness is claimed.",
            "The pilot fixes the measurement scales, not the trajectory. Source settings and hashes match across all three lifted-history reports.",
            "Current-source, surface/image, continuation and free-field controls remain separate; neither volume Faraday nor the full model is qualified here.",
        ],
        sources=[],
    )
    for path in [*paths, pilot_path, Path(__file__)]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    (root / "mage_lifted_ribbon_budget_2026-10-09.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        "Maximum residual / uncertainty V/m:",
        report["maximum_residual_V_m"],
        report["maximum_uncertainty_V_m"],
    )
    print("All listed checks pass:", report["all_listed_checks_pass"], report["measurements"])


if __name__ == "__main__":
    main()
