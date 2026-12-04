"""Apply the fixed Faraday budget to refined footprint tests.

This evaluates part of G3, not the whole validation contract.
The pilot supplies peak physical-side scales for each test and total
solution. The correction uses the larger total scale. Startup uses
the same rate scale times the integration-window duration, including its
exact zero window. Neither rates nor residuals renormalize each instant.
This retrospective audit is not a preregistration of the original pilot.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def footprint_acceptance(pilot, refined):
    """Compare physical terms, with two increments per diagnostic.

    Uncertainty is the sum of normal-trace and quadrature estimates.
    Each estimate retains the larger of the last two absolute increments
    of EACH physical side, before addition. Cancelling rate and curl
    errors cannot create a false pass. These are refinement estimates,
    not rigorous infinite-tail error bounds.
    """
    if not pilot["completed"] or not refined["completed"]:
        raise ValueError("Only completed diagnostics can be assessed.")
    if pilot["balance"] != "instantaneous":
        raise ValueError("Use an instantaneous pilot to freeze rate scales.")
    if refined["balance"] not in ("instantaneous", "time-integrated"):
        raise ValueError("Use an instantaneous or time-integrated Faraday balance.")
    if (
        pilot["states"] != ["reference", "response", "correction"]
        or refined["states"] != pilot["states"]
    ):
        raise ValueError("Keep reference, response and correction in their declared order.")
    widths = {item["half_width_degrees"] for item in pilot["checks"]}
    if not widths or widths != {item["half_width_degrees"] for item in refined["checks"]}:
        raise ValueError("Refinements must retain the nonempty pilot test-width set.")
    # Historical checkpoints describe the deliberate load-switch case.
    # A new equilibrium is a different experiment, not a refinement.
    if pilot["source_metadata"].get("initialization", "reference-equilibrium") != refined[
        "source_metadata"
    ].get("initialization", "reference-equilibrium"):
        raise ValueError("Refinements must preserve the initialization experiment.")
    if ("input_sha256" in pilot or "input_sha256" in refined) and pilot.get(
        "input_sha256"
    ) != refined.get("input_sha256"):
        raise ValueError("Refinements must preserve the exact inputs, including their hash.")
    if (
        pilot["source_metadata"]["settings"]["conductance_contrast"]
        != refined["source_metadata"]["settings"]["conductance_contrast"]
    ):
        raise ValueError("Refinements must preserve the physical conductance profile.")
    if pilot["source_metadata"] != refined["source_metadata"]:
        # Re-solving finer representations may change state dimensions
        # and assembly settings, but not the prescribed experiment.
        physical = (
            "native",
            "input_degree",
            "input_order",
            "input_assumptions",
            "model_assumptions",
            "sheet_conductance_S",
        )
        if (
            not pilot.get("input_sha256")
            or pilot["input_sha256"] != refined.get("input_sha256")
            or any(
                pilot["source_metadata"][key] != refined["source_metadata"][key]
                for key in physical
            )
        ):
            raise ValueError("Refinements must preserve the exact inputs and physical model.")
    integrated = refined["balance"] == "time-integrated"
    if not integrated and pilot["samples"] != refined["samples"]:
        raise ValueError("Instantaneous audits must retain the same samples and rate sides.")
    terms = (
        ("normal_change_T", "integrated_curl_T") if integrated else ("normal_rate_T_s", "curl_T_s")
    )
    duration = (
        np.array([sample["offset_seconds"] for sample in refined["samples"]])
        if integrated
        else np.ones(len(refined["samples"]))
    )
    results = []
    for width in sorted(widths):
        candidates = [item for item in pilot["checks"] if item["half_width_degrees"] == width]
        # A fixed pilot row, not the best-looking refined result.
        baseline = min(
            candidates, key=lambda item: (item["normal_degree"], item["quadrature_order"])
        )
        scale = np.maximum(
            abs(np.asarray(baseline["normal_rate_T_s"])[..., :2]).max(axis=1),
            abs(np.asarray(baseline["curl_T_s"])[..., :2]).max(axis=1),
        )
        scale = np.column_stack((scale, scale.max(axis=1)))
        if np.any(~np.isfinite(scale) | (scale <= 0)):
            raise ValueError(
                "Zero pilot channels require a declared absolute budget, not a floor."
            )
        rows = {
            (item["normal_degree"], item["quadrature_order"]): item
            for item in refined["checks"]
            if item["half_width_degrees"] == width
        }
        degrees = sorted({degree for degree, _ in rows})[-3:]
        orders = sorted({order for _, order in rows})[-3:]
        if len(degrees) != 3 or len(orders) != 3:
            raise ValueError("Need three levels and two increments for each diagnostic.")
        final = rows[degrees[-1], orders[-1]]
        if any(row["labels"] != baseline["labels"] for row in rows.values()):
            raise ValueError("The spatial test set must stay fixed.")
        final_terms = np.asarray([final[name] for name in terms])
        residual = final_terms.sum(axis=0)
        uncertainties = []
        for path in (
            [(degree, orders[-1]) for degree in degrees],
            [(degrees[-1], order) for order in orders],
        ):
            values = np.asarray([[rows[key][name] for name in terms] for key in path])
            uncertainties.append(abs(np.diff(values, axis=0)).max(axis=0).sum(axis=0))
        uncertainty = sum(uncertainties)
        dimensional_scale = scale[:, None, :] * duration[None, :, None]
        budget = 0.001 * dimensional_scale
        passed = (abs(residual) + uncertainty <= budget) & (uncertainty <= budget / 10)
        failed = abs(residual) - uncertainty > budget
        # The exact zero startup window is tested above, but has no
        # relative error. No epsilon denominator or excluded transient.
        positive = np.flatnonzero(duration > 0)
        summaries = []
        for state, name in enumerate(refined["states"]):
            scaled = abs(residual[:, positive, state]) / dimensional_scale[:, positive, state]
            worst = np.unravel_index(np.argmax(scaled), scaled.shape)
            test, sample = worst[0], positive[worst[1]]
            summaries.append(
                dict(
                    state=name,
                    maximum_scaled_residual=float(scaled[worst]),
                    worst_test=baseline["labels"][test],
                    worst_sample=refined["samples"][sample],
                    scaled_uncertainty_at_worst=float(
                        uncertainty[test, sample, state] / dimensional_scale[test, sample, state]
                    ),
                    passed_count=int(passed[..., state].sum()),
                    failed_beyond_estimated_uncertainty_count=int(failed[..., state].sum()),
                    measurement_count=int(passed[..., state].size),
                )
            )
        results.append(
            dict(
                half_width_degrees=width,
                labels=baseline["labels"],
                pilot_normal_degree=baseline["normal_degree"],
                pilot_quadrature_order=baseline["quadrature_order"],
                frozen_rate_scales_T_s=scale.tolist(),
                normal_degrees=degrees,
                quadrature_orders=orders,
                units=refined["units"],
                residual=residual.tolist(),
                uncertainty=uncertainty.tolist(),
                budget=budget.tolist(),
                passed=passed.tolist(),
                failed_beyond_estimated_uncertainty=failed.tolist(),
                summaries=summaries,
            )
        )
    return dict(
        balance=refined["balance"],
        all_measurements_pass=all(np.all(item["passed"]) for item in results),
        scope="Lower footprint weak Faraday only; not G3 or full model acceptance.",
        unassessed_refinements=[
            "normal-source projection quadrature",
            "current-generated boundary field",
            "evolution operator and state space",
        ],
        samples=refined["samples"],
        widths=results,
    )


def main():
    """Save the finite-test decision and its dimensional budgets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("refined", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_text())
    reports = [json.loads(path.read_text()) for path in args.refined]
    result = dict(
        completed=True,
        full_model_accepted=False,
        meaning=__doc__,
        sources=[
            dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for path in [args.pilot, *args.refined]
        ],
        residual_fraction=0.001,
        uncertainty_fraction_of_budget=0.1,
        measurement_axes=["test", "sample", "state"],
        states=pilot["states"],
        checks=[footprint_acceptance(pilot, report) for report in reports],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for check in result["checks"]:
        for width in check["widths"]:
            print(check["balance"], width["half_width_degrees"], width["summaries"])


if __name__ == "__main__":
    main()
