"""Compare evaluation controls on one unchanged lifted native history.

This is a diagnostic, not a solve or full-model acceptance. Retain the
original pilot scales, both total solutions, their correction and every
rate side. Each refinement must end at the same complete evaluator.
Do not combine earlier histories or silently changed numerical sources.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def physical_sides(row):
    """Keep physical sides separate before measuring cancellation."""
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
    """Refine one setting per group; sum physical-side uncertainties."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--refinement", nargs="+", action="append", required=True, metavar="CONTROL_OR_REPORT"
    )
    parser.add_argument(
        "--budget",
        type=Path,
        default=Path("docs/validation/mage_unified_volume_flux_budget_2026-10-08.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    reference = json.loads(args.reference.read_text())
    budget = json.loads(args.budget.read_text())["volume_acceptance"]
    if not reference["completed"] or len(reference["volume"]) != 1:
        raise ValueError("Use a completed, single-rule common final reference.")
    final = reference["volume"][0]
    controls, refinements = [], []
    paths = [args.reference, args.budget, Path(__file__)]
    for control, *names in args.refinement:
        if not names:
            raise ValueError("Name a control followed by its ordered refinement reports.")
        if control in controls:
            raise ValueError("Do not count the same control twice.")
        controls.append(control)
        reports = [json.loads(Path(name).read_text()) for name in names]
        paths.extend(map(Path, names))
        rows, levels = [], []
        fixed = None
        for report in reports:
            if not report["completed"] or report["volume_equations"] != "faraday":
                raise ValueError("Use completed full volume audits.")
            for key in (
                "states",
                "samples",
                "sources",
                "lift_degree",
                "state_upper_degree",
                "quadratic_cusp",
                "current_source_order",
                "newton_relative_tolerance",
                "continuation_degree",
                "upper_trace_continuation_degree",
            ):
                if report[key] != reference[key]:
                    raise ValueError(
                        f"Keep the reference's {key}; changed sources need a separate equivalence audit."
                    )
            if (
                report["states"] != ["reference", "response"]
                or report["samples"] != budget["samples"]
            ):
                raise ValueError("Retain both totals and the original two-sided clock.")
            for row in report["volume"]:
                settings = report["volume_reconstruction"]
                config = dict(
                    settings["current_field"],
                    potential_degree=settings["potential_degree"],
                    lower_image_degree=settings["lower_image_degree"],
                    current_coordinate_count=settings["current_coordinate_count"],
                    ribbon_order_per_interval=settings["ribbon_order_per_interval"],
                    theta_intervals=settings["theta_intervals"],
                    derivative_step=row["derivative_step"],
                )
                level = config.pop(control)
                if rows and config != fixed:
                    raise ValueError("Change exactly one evaluation control per group.")
                fixed = config
                levels.append(level)
                rows.append(row)
                for key in ("theta_deg", "phi_deg", "radii_m"):
                    if row[key] != budget[key]:
                        raise ValueError("Keep the frozen physical probes.")
                if row["ampere_source_T_per_s_m"] != final["ampere_source_T_per_s_m"]:
                    raise ValueError("Evaluation controls cannot change the current source.")
        # One report may contain several derivative rows. Their ordering
        # must still give exactly one three-level refinement.
        if len(rows) != 3 or not np.all(
            np.diff(levels) * (-1 if control == "derivative_step" else 1) > 0
        ):
            raise ValueError("Use three distinct, ordered evaluation levels.")
        if (
            rows[-1] != final
            or reports[-1]["volume_reconstruction"] != reference["volume_reconstruction"]
        ):
            raise ValueError("Every refinement must end at the same evaluator and signed fields.")
        equations = {}
        for name in ("faraday", "ampere", "divergence", "ideality"):
            terms = np.stack([physical_sides(row)[name] for row in rows])
            scale = np.asarray(budget["equations"][name]["frozen_scale"])[:, None, :]
            if scale.shape != (len(final["radii_m"]), 1, 3) or not np.all(
                np.isfinite(scale) & (scale > 0)
            ):
                raise ValueError("Keep positive finite original scales for every probe and state.")
            if (
                terms.shape[-3:] != (len(final["radii_m"]), len(reference["samples"]), 3)
                or not np.isfinite(terms).all()
            ):
                raise ValueError("Keep all finite probes, samples and states.")
            residual = np.linalg.norm(terms.sum(axis=1), axis=1) / scale
            increments = np.linalg.norm(np.diff(terms, axis=0), axis=2) / scale
            uncertainty = increments.max(axis=0).sum(axis=0)
            equations[name] = dict(
                frozen_scale=scale[:, 0].tolist(),
                residual_fraction=residual.tolist(),
                physical_side_increment_fraction=increments.tolist(),
                estimated_uncertainty_fraction=uncertainty.tolist(),
            )
        refinements.append(dict(control=control, levels=levels, equations=equations))
    combined = {}
    for name in refinements[0]["equations"]:
        residual = np.asarray(refinements[0]["equations"][name]["residual_fraction"][-1])
        uncertainty = sum(
            np.asarray(r["equations"][name]["estimated_uncertainty_fraction"]) for r in refinements
        )
        passed = (residual + uncertainty <= 0.001) & (uncertainty <= 0.0001)
        combined[name] = dict(
            final_residual_fraction=residual.tolist(),
            combined_uncertainty_fraction=uncertainty.tolist(),
            passed=passed.tolist(),
            all_measurements_pass=bool(passed.all()),
            maximum_uncertainty_fraction=float(uncertainty.max()),
            maximum_residual_plus_uncertainty_fraction=float((residual + uncertainty).max()),
        )
    result = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        states=["reference", "response", "correction"],
        samples=reference["samples"],
        axes=["probe", "sample", "state"],
        refinements=refinements,
        combined=combined,
        final_evaluation=reference["volume_reconstruction"],
        sources=[
            dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for path in dict.fromkeys(paths)
        ],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in combined.items():
        print(
            name,
            "all pass:",
            row["all_measurements_pass"],
            "maximum residual + uncertainty:",
            row["maximum_residual_plus_uncertainty_fraction"],
        )


if __name__ == "__main__":
    main()
