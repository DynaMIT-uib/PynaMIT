"""Qualify ribbon and derivative controls on the same history.

Use the original fixed physical scales, both total solutions and every
two-sided rate sample. This record does not qualify untested source,
image or interface errors, and never enables the simulation workflow.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def physical_sides(row):
    """Keep equation sides before measuring their cancellation."""
    fields = {}
    for key in (
        "magnetic_rate_T_per_s",
        "curl_E_T_per_s",
        "curl_B_rate_T_per_s_m",
        "ampere_source_T_per_s_m",
        "div_B_rate_T_per_s_m",
        "parallel_electric_V_m",
    ):
        value = np.asarray(row[key])
        fields[key] = np.concatenate((value, value[..., 1:] - value[..., :1]), axis=-1)
    return dict(
        faraday=np.stack((fields["magnetic_rate_T_per_s"], fields["curl_E_T_per_s"])),
        ampere=np.stack((fields["curl_B_rate_T_per_s_m"], -fields["ampere_source_T_per_s_m"])),
        divergence=fields["div_B_rate_T_per_s_m"][None, None],
        ideality=fields["parallel_electric_V_m"][None, None],
    )


def main():
    """Record both controls and their combined uncertainty."""
    root = Path("docs/validation")
    output = root / "mage_lifted_volume_controls_2026-10-09.json"
    if output.exists():
        raise FileExistsError(output)
    paths = [
        root / name
        for name in (
            "mage_lifted_volume_faraday_Q8_F32_I64_2026-10-09.json",
            "mage_lifted_volume_faraday_Q12_F32_I64_2026-10-09.json",
            "mage_lifted_volume_faraday_Q16_F32_I64_steps_2026-10-09.json",
            "mage_unified_volume_flux_budget_2026-10-08.json",
        )
    ]
    q8, q12, q16, pilot = (json.loads(path.read_text()) for path in paths)
    budget = pilot["volume_acceptance"]
    for report in (q8, q12, q16):
        assert report["completed"] and report["samples"] == q16["samples"] == budget["samples"]
        for key in (
            "lift_degree",
            "state_upper_degree",
            "quadratic_cusp",
            "current_source_order",
            "newton_relative_tolerance",
        ):
            assert report[key] == q16[key]
        for key in ("potential_degree", "lower_image_degree", "current_field", "theta_intervals"):
            assert report["volume_reconstruction"][key] == q16["volume_reconstruction"][key]
        for row in report["volume"]:
            for key in ("theta_deg", "phi_deg", "radii_m"):
                assert row[key] == budget[key]
            np.testing.assert_array_equal(
                row["ampere_source_T_per_s_m"], q16["volume"][0]["ampere_source_T_per_s_m"]
            )
    source_maps = [
        {Path(s["path"]).name: s["sha256"] for s in r["sources"]} for r in (q8, q12, q16)
    ]
    assert source_maps[1] == source_maps[2]
    # Q8 predates the bounded-cache CLI setting; archived sources retain
    # that change. No mathematical implementation or input changed.
    assert [k for k in source_maps[0] if source_maps[0][k] != source_maps[1][k]] == [
        "check_lifted_endpoints.py"
    ]
    ribbon_rows = [
        next(row for row in r["volume"] if row["derivative_step"] == 0.0004)
        for r in (q8, q12, q16)
    ]
    assert [r["volume_reconstruction"]["ribbon_order_per_interval"] for r in (q8, q12, q16)] == [
        8,
        12,
        16,
    ]
    assert [row["derivative_step"] for row in q16["volume"]] == [0.0016, 0.0008, 0.0004]
    paths_to_compare = (
        ("ribbon_order_per_interval", [8, 12, 16], ribbon_rows),
        ("derivative_step", [0.0016, 0.0008, 0.0004], q16["volume"]),
    )
    results, uncertainties = [], {}
    for control, levels, rows in paths_to_compare:
        equations = {}
        for name in ("faraday", "ampere", "divergence", "ideality"):
            terms = np.stack([physical_sides(row)[name] for row in rows])
            scale = np.asarray(budget["equations"][name]["frozen_scale"])[:, None, :]
            residual = np.linalg.norm(terms.sum(axis=1), axis=1)
            increments = np.linalg.norm(np.diff(terms, axis=0), axis=2)
            uncertainty = increments[-2:].max(axis=0).sum(axis=0) / scale
            uncertainties[name] = uncertainties.get(name, 0) + uncertainty
            equations[name] = dict(
                frozen_scale=scale[:, 0].tolist(),
                maximum_residual_by_level=residual.max(axis=(1, 2)).tolist(),
                residual_fraction=(residual / scale).tolist(),
                physical_side_increment_fraction=(increments / scale).tolist(),
                estimated_uncertainty_fraction=uncertainty.tolist(),
                passes_this_control=bool(
                    ((residual[-1] / scale + uncertainty <= 0.001) & (uncertainty <= 0.0001)).all()
                ),
            )
        results.append(dict(control=control, levels=levels, equations=equations))
    combined = {}
    for name, uncertainty in uncertainties.items():
        residual = np.asarray(results[-1]["equations"][name]["residual_fraction"][-1])
        combined[name] = dict(
            maximum_residual_fraction=float(residual.max()),
            maximum_uncertainty_fraction=float(uncertainty.max()),
            maximum_residual_plus_uncertainty_fraction=float((residual + uncertainty).max()),
            all_measurements_pass=bool(
                ((residual + uncertainty <= 0.001) & (uncertainty <= 0.0001)).all()
            ),
        )
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        states=["reference", "response", "correction"],
        samples=q16["samples"],
        axes=["probe", "sample", "state"],
        refinements=results,
        combined=combined,
        remaining_controls=[
            "current flux quadrature",
            "sheet surface quadrature",
            "nearest image quadrature",
            "remote image degree",
            "potential integration and truncation",
        ],
        sources=[
            dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for path in (*paths, Path(__file__))
        ],
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
