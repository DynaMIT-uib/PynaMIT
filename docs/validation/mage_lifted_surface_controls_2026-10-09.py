"""Qualify sheet integration on the unchanged lifted native history.

Use the original fixed scales and the unchanged physical-side error
estimator. This record qualifies only surface quadrature at the four
volume probes, not image, potential, interface or state-space errors.
"""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np


def main():
    """Retain both totals, their correction and every rate sample."""
    root = Path("docs/validation")
    output = root / "mage_lifted_surface_controls_2026-10-09.json"
    if output.exists():
        raise FileExistsError(output)
    paths = [
        root / name
        for name in (
            "mage_lifted_volume_faraday_Q16_F48_S80_I64_2026-10-09.json",
            "mage_lifted_volume_faraday_Q16_F48_S120_I64_2026-10-09.json",
            "mage_lifted_volume_faraday_Q16_F48_I64_optimized_2026-10-09.json",
        )
    ]
    budget_path = root / "mage_unified_volume_flux_budget_2026-10-08.json"
    sides_path = root / "mage_lifted_volume_controls_2026-10-09.py"
    physical_sides = runpy.run_path(str(sides_path))["physical_sides"]
    reports = [json.loads(path.read_text()) for path in paths]
    final = reports[-1]
    budget = json.loads(budget_path.read_text())["volume_acceptance"]
    levels = [80, 120, 160]
    for report, order in zip(reports, levels, strict=True):
        assert report["completed"] and report["volume_equations"] == "faraday"
        assert report["states"] == ["reference", "response"]
        assert report["samples"] == final["samples"] == budget["samples"]
        assert report["sources"] == final["sources"]
        for key in (
            "lift_degree",
            "state_upper_degree",
            "quadratic_cusp",
            "current_source_order",
            "newton_relative_tolerance",
            "continuation_degree",
            "upper_trace_continuation_degree",
        ):
            assert report[key] == final[key]
        evaluation = report["volume_reconstruction"]
        for key in (
            "potential_degree",
            "lower_image_degree",
            "current_coordinate_count",
            "ribbon_order_per_interval",
            "theta_intervals",
        ):
            assert evaluation[key] == final["volume_reconstruction"][key]
        assert evaluation["current_field"] == dict(
            flux_order=48, surface_order=order, image_order=64, image_degree=64
        )
        assert len(report["volume"]) == 1
        row = report["volume"][0]
        assert row["derivative_step"] == 0.0004
        for key in ("theta_deg", "phi_deg", "radii_m"):
            assert row[key] == budget[key]
        np.testing.assert_array_equal(
            row["ampere_source_T_per_s_m"], final["volume"][0]["ampere_source_T_per_s_m"]
        )
    equations = {}
    for name in ("faraday", "ampere", "divergence", "ideality"):
        terms = np.stack([physical_sides(r["volume"][0])[name] for r in reports])
        assert terms.shape[-3:] == (4, 30, 3) and np.isfinite(terms).all()
        scale = np.asarray(budget["equations"][name]["frozen_scale"])[:, None, :]
        assert scale.shape == (4, 1, 3) and np.all(scale > 0)
        residual = np.linalg.norm(terms.sum(axis=1), axis=1)
        increments = np.linalg.norm(np.diff(terms, axis=0), axis=2)
        uncertainty = increments.max(axis=0).sum(axis=0) / scale
        passed = (residual[-1] / scale + uncertainty <= 0.001) & (uncertainty <= 0.0001)
        equations[name] = dict(
            frozen_scale=scale[:, 0].tolist(),
            residual_fraction=(residual / scale).tolist(),
            physical_side_increment_fraction=(increments / scale).tolist(),
            estimated_uncertainty_fraction=uncertainty.tolist(),
            maximum_residual_fraction=float((residual[-1] / scale).max()),
            maximum_uncertainty_fraction=float(uncertainty.max()),
            maximum_residual_plus_uncertainty_fraction=float(
                (residual[-1] / scale + uncertainty).max()
            ),
            passed=passed.tolist(),
            all_measurements_pass=bool(passed.all()),
        )
    result = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        control="surface_order",
        levels=levels,
        states=["reference", "response", "correction"],
        samples=final["samples"],
        axes=["probe", "sample", "state"],
        equations=equations,
        elapsed_seconds=[r["elapsed_seconds"] for r in reports],
        final_evaluation=final["volume_reconstruction"],
        sources=[
            dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for path in (*paths, budget_path, sides_path, Path(__file__))
        ],
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {
                    k: v for k, v in row.items() if k.startswith("maximum_") or k.endswith("pass")
                }
                for name, row in equations.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
