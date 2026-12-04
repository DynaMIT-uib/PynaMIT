"""Consolidate controls of the same unchanged magnetic history.

Seven controls end at the identical order-48 evaluator. Source-flux
24/32/48 additionally crosses the recorded algebraically equivalent
implementation optimization; its uncertainty and same-order replay
difference are retained separately and added conservatively. The replay
is empirical implementation evidence, not a rigorous truncation bound.
This checks four fixed off-interface probes, not full-model acceptance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_lifted_volume_controls import physical_sides


def main():
    """Retain signed fields, budgets and source provenance."""
    root = Path("docs/validation")
    output = root / "mage_lifted_common_volume_budget_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    paths = []

    def read(name):
        path = root / name
        paths.append(path)
        return json.loads(path.read_text())

    reference_name = "mage_lifted_volume_faraday_Q16_F48_I64_optimized_2026-10-09.json"
    budget_name = "mage_unified_volume_flux_budget_2026-10-08.json"
    reference = read(reference_name)
    budget = read(budget_name)["volume_acceptance"]
    common = read("mage_lifted_common_volume_controls_2026-10-11.json")
    final = reference["volume"][0]
    assert reference["completed"] and common["completed"]
    assert common["samples"] == reference["samples"] == budget["samples"]
    assert common["final_evaluation"] == reference["volume_reconstruction"]
    for name in (reference_name, budget_name):
        path = root / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert dict(path=str(path.resolve()), sha256=digest) in common["sources"]
    extra = []
    for name in (
        "mage_lifted_volume_newton_controls_2026-10-09.json",
        "mage_lifted_volume_potential_degree_controls_2026-10-09.json",
    ):
        report = read(name)
        assert report["completed"] and report["samples"] == reference["samples"]
        for source in reference["sources"]:
            assert source in report["sources"]
        for filename in (reference_name, budget_name):
            path = root / filename
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert dict(path=str(path.resolve()), sha256=digest) in report["sources"]
        differences = report["differences_from_reference"]
        assert len(differences) == 3
        for difference in differences:
            difference["ampere_source_T_per_s_m"] = np.zeros_like(
                final["ampere_source_T_per_s_m"]
            ).tolist()
        assert all(np.count_nonzero(v) == 0 for v in differences[-1].values())
        extra.append((report["control"], differences, report))

    coarse = read("mage_lifted_volume_faraday_Q16_F24_I64_2026-10-09.json")
    old = read("mage_lifted_volume_faraday_Q16_F32_I64_steps_2026-10-09.json")
    medium = read("mage_lifted_volume_faraday_Q16_F32_I64_optimized_2026-10-09.json")
    old_row = next(row for row in old["volume"] if row["derivative_step"] == 0.0004)
    for report in (coarse, old, medium):
        assert report["completed"] and report["samples"] == reference["samples"]
        assert report["states"] == reference["states"] == ["reference", "response"]
        for key in (
            "lift_degree",
            "state_upper_degree",
            "quadratic_cusp",
            "current_source_order",
            "newton_relative_tolerance",
            "continuation_degree",
            "upper_trace_continuation_degree",
        ):
            assert report[key] == reference[key]
        for row in report["volume"]:
            for key in ("theta_deg", "phi_deg", "radii_m", "ampere_source_T_per_s_m"):
                assert row[key] == final[key]
        config = report["volume_reconstruction"]
        assert all(
            config[k] == reference["volume_reconstruction"][k]
            for k in (
                "potential_degree",
                "lower_image_degree",
                "ribbon_order_per_interval",
                "theta_intervals",
            )
        )
        assert config["current_field"] == dict(
            flux_order=24 if report is coarse else 32,
            surface_order=160,
            image_order=64,
            image_degree=64,
        )
    # Keep changed implementation sources visible. No legacy report or
    # hash is rewritten to impersonate the common fine evaluator.
    source_changes = {}
    reference_sources = {s["path"]: s["sha256"] for s in reference["sources"]}
    for label, report in (("flux24", coarse), ("old_flux32", old)):
        source_changes[label] = [
            s for s in report["sources"] if reference_sources.get(s["path"]) != s["sha256"]
        ]
    equations = {}
    for name in ("faraday", "ampere", "divergence", "ideality"):
        scale = np.asarray(budget["equations"][name]["frozen_scale"])[:, None, :]
        assert scale.shape == (4, 1, 3) and np.all(scale > 0)
        terms = physical_sides(final)[name]
        residual = np.linalg.norm(terms.sum(axis=0), axis=0) / scale
        np.testing.assert_allclose(residual, common["combined"][name]["final_residual_fraction"])
        controls = {
            r["control"]: r["equations"][name]["estimated_uncertainty_fraction"]
            for r in common["refinements"]
        }
        for control, differences, report in extra:
            delta = np.stack([physical_sides(row)[name] for row in differences])
            increment = np.linalg.norm(np.diff(delta, axis=0), axis=2) / scale
            uncertainty = increment.max(axis=0).sum(axis=0)
            np.testing.assert_allclose(
                uncertainty,
                report["equations"][name]["estimated_uncertainty_fraction"],
                rtol=5e-14,
                atol=0,
            )
            controls[control] = uncertainty.tolist()
        flux = np.stack(
            [
                physical_sides(row)[name]
                for row in (coarse["volume"][0], medium["volume"][0], final)
            ]
        )
        increment = np.linalg.norm(np.diff(flux, axis=0), axis=2) / scale
        controls["flux_order"] = increment.max(axis=0).sum(axis=0).tolist()
        replay = physical_sides(old_row)[name] - physical_sides(medium["volume"][0])[name]
        controls["implementation_replay_difference"] = (
            np.linalg.norm(replay, axis=1).sum(axis=0) / scale
        ).tolist()
        uncertainty = sum(np.asarray(value) for value in controls.values())
        passed = (uncertainty <= 0.0001) & (residual + uncertainty <= 0.001)
        equations[name] = dict(
            frozen_scale=scale[:, 0].tolist(),
            final_residual_fraction=residual.tolist(),
            uncertainties_by_control=controls,
            combined_uncertainty_fraction=uncertainty.tolist(),
            maximum_uncertainty_fraction=float(uncertainty.max()),
            maximum_residual_plus_uncertainty_fraction=float((residual + uncertainty).max()),
            passed=passed.tolist(),
            all_measurements_pass=bool(passed.all()),
        )
        print(name, bool(passed.all()), float((residual + uncertainty).max()), flush=True)
    paths += [Path(__file__), Path("scripts/tools/check_lifted_volume_controls.py")]
    result = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        states=["reference", "response", "correction"],
        samples=reference["samples"],
        axes=["probe", "sample", "state"],
        equations=equations,
        legacy_source_changes=source_changes,
        final_evaluation=reference["volume_reconstruction"],
        qualifications=[
            "The source-flux ladder includes reviewed, algebraically equivalent optimizations; the same-order difference is included, not assumed zero.",
            "Empirical successive increments are not rigorous continuum error bounds or control interactions.",
            "The independent uniform lower-image tail bound remains separate from these measured controls.",
            "Surface laws, the separator and its grazing circle, source-energy tails, finer states and native coverage are separate gates.",
        ],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(paths)
        ],
    )
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
