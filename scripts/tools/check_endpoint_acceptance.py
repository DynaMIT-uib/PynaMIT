"""Assess boundary Faraday or mapped E with independent refinements.

Consume check_mage_gap_history reports of the SAME trajectory.
By default every report must be complete. --endpoints-only also permits
finished endpoint arrays saved before a longer volume audit completes;
it does not qualify or mark the unfinished volume audit as complete.
Each --refinement supplies three coarse-to-fine reports, changing only
one field-evaluation setting. All refinement paths must end at the same
evaluation. This checks named endpoints only, not volume/interface laws
or the full validation contract. Missing refinements stay unqualified.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def field_evaluation_settings(report, *, ribbons=True, derivatives=True):
    """Numerical controls without measurements or prose."""
    values = {}
    for key, value in report["field_evaluation"].items():
        if key == "direct_quadrature" or key.endswith("meaning"):
            continue
        # Surface normal Faraday never integrates a field-line ribbon.
        # Unused CLI defaults must not trigger duplicate field audits.
        if not ribbons and key in ("theta_intervals", "ribbon_order_per_interval"):
            continue
        if not derivatives and key in (
            "derivative_step",
            "surface_derivative_order",
            "volume_derivative_order",
        ):
            continue
        if isinstance(value, dict):
            values.update(
                {f"{key}.{name}": item for name, item in value.items() if name != "meaning"}
            )
        else:
            values[key] = value
    return values


def endpoint_acceptance(pilot, refinements, *, equation="normal_faraday", endpoints_only=False):
    """Estimate error of each physical side before adding the sides.

    Freeze a peak-in-time scale from the pilot for each endpoint,
    ribbon and total. The correction uses the larger total scale.
    For each independent control, take the larger of two successive
    absolute increments of each physical side, then sum over sides
    and controls. Neither cancellations nor rescaling can create a pass.
    These are measured uncertainties, not rigorous infinite-tail bounds.
    For mapped E, use vector norms and compare both physical sides of
    the endpoint law. Normal Faraday uses scalar absolute values.
    Same budgets; a successful ribbon integral alone is not enough.
    Earlier reports may include additional probes. Qualify only the
    final report's explicitly named set, matching coordinates and
    retaining every sample and load at those probes.
    """
    if equation not in ("normal_faraday", "mapped_electric"):
        raise ValueError("Choose normal_faraday or mapped_electric.")
    electric = equation == "mapped_electric"
    if not refinements or any(len(path) != 3 for path in refinements):
        raise ValueError("Supply three levels for each independent refinement.")
    if pilot["states"] != ["reference", "response", "correction"]:
        raise ValueError("Retain the declared reference, response and correction order.")

    def endpoint(report):
        return (
            report.get("endpoints")
            if electric
            else report.get("endpoint_normals", report.get("endpoints"))
        )

    final = refinements[0][-1]
    target = endpoint(final)
    controls = []
    reports = [pilot, *[report for path in refinements for report in path]]
    for report in reports:
        if (not report["completed"] and not endpoints_only) or report[
            "balance"
        ] != "instantaneous":
            raise ValueError("Use completed instantaneous diagnostics.")
        if any(
            report[key] != pilot[key]
            for key in ("checkpoint", "source_metadata", "samples", "states")
        ):
            raise ValueError("Keep the same checkpoint, model, samples and rate sides.")
        if endpoint(report) is None:
            raise ValueError("Every report must include the requested endpoint terms.")
    if not target["indices"] or len(set(target["indices"])) != len(target["indices"]):
        raise ValueError("Use distinct, nonempty endpoint indices.")

    def terms(report):
        row = endpoint(report)
        if len(set(row["indices"])) != len(row["indices"]):
            raise ValueError("Endpoint indices must be unique within each report.")
        names = (
            ("mapped_electric", "required_electric")
            if electric
            else ("normal_magnetic", "normal_curl")
        )
        if any(name not in row for name in names):
            raise ValueError("Both physical endpoint terms must be finished.")
        axes = ["component" if electric else "endpoint", "ribbon", "sample", "total_state"]
        if (
            row["electric_units" if electric else "magnetic_units"]
            != ("V/m" if electric else "T/s")
            or row["electric_axes" if electric else "normal_axes"] != axes
        ):
            raise ValueError("Use the declared physical units and endpoint axes.")
        indices = [row["indices"].index(index) for index in target["indices"]]
        for key in ("theta_deg", "phi_deg", "radii_m", "closed"):
            axis = 1 if key in ("theta_deg", "radii_m") else 0
            if not np.array_equal(np.take(row[key], indices, axis=axis), target[key]):
                raise ValueError("Refinements must preserve the physical endpoint probes.")
        expected = (2, 3 if electric else 2, len(row["indices"]), len(pilot["samples"]), 2)
        sides = [np.asarray(row[key], dtype=float) for key in names]
        if any(side.shape != expected[1:] or not np.isfinite(side).all() for side in sides):
            raise ValueError("Use finite physical terms with the declared endpoint axes.")
        values = np.stack(sides)
        values = values[:, :, indices]
        if electric:
            values[1] *= -1
        else:
            values = values[:, None]  # Scalar normal components use the same norm budget.
        return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)

    initial = terms(pilot)
    scale = np.linalg.norm(initial[..., :2], axis=1).max(axis=(0, -2))
    scale = np.concatenate((scale, scale.max(axis=-1, keepdims=True)), axis=-1)
    if np.any(scale <= 0):
        raise ValueError("Zero pilot channels require a declared absolute budget, not a floor.")
    final_terms = terms(final)
    uncertainty = np.zeros_like(final_terms[0, 0])
    estimates = []
    for path in refinements:
        configurations = [
            field_evaluation_settings(report, ribbons=electric, derivatives=not electric)
            for report in path
        ]
        if any(config.keys() != configurations[0].keys() for config in configurations):
            raise ValueError("Refinement reports must declare the same evaluation settings.")
        varied = [
            key
            for key in configurations[0]
            if any(config[key] != configurations[0][key] for config in configurations[1:])
        ]
        if len(varied) != 1 or varied[0] in controls:
            raise ValueError("Vary exactly one distinct numerical control per refinement.")
        control = varied[0]
        levels = np.asarray([config[control] for config in configurations], dtype=float)
        difference = np.diff(levels)
        decreasing = control == "derivative_step" or control.endswith("tolerance")
        if not np.all(difference < 0 if decreasing else difference > 0):
            raise ValueError("Use increasing orders/degrees or decreasing steps/tolerances.")
        values = np.asarray([terms(report) for report in path])
        if configurations[-1] != field_evaluation_settings(
            final, ribbons=electric, derivatives=not electric
        ) or not np.array_equal(values[-1], final_terms):
            raise ValueError("Independent refinements must share the same final evaluation.")
        estimate = np.linalg.norm(np.diff(values, axis=0), axis=2).max(axis=0).sum(axis=0)
        uncertainty += estimate
        estimates.append(dict(control=control, levels=levels.tolist(), error=estimate.tolist()))
        controls.append(control)
    residual = final_terms.sum(axis=0)
    residual_norm = np.linalg.norm(residual, axis=0)
    if not electric:
        residual = residual[0]
    scale = np.expand_dims(scale, -2)
    budget = 0.001 * scale
    passed = (residual_norm + uncertainty <= budget) & (uncertainty <= budget / 10)
    return dict(
        comparison_kind="fixed_history_diagnostic",
        scope="Named endpoint equation, qualified only for the listed controls; not G3.",
        equation=equation,
        full_model_accepted=False,
        source_reports_complete=all(report["completed"] for report in reports),
        endpoints_only=endpoints_only,
        indices=target["indices"],
        samples=pilot["samples"],
        axes=(
            ["ribbon", "sample", "state"]
            if electric
            else ["endpoint", "ribbon", "sample", "state"]
        ),
        residual_axes=(
            ["component", "ribbon", "sample", "state"]
            if electric
            else ["endpoint", "ribbon", "sample", "state"]
        ),
        states=["reference", "response", "correction"],
        units="V/m" if electric else "T/s",
        frozen_scale=np.squeeze(scale, -2).tolist(),
        residual=residual.tolist(),
        uncertainty=uncertainty.tolist(),
        refined_controls=estimates,
        residual_fraction=0.001,
        uncertainty_fraction=0.0001,
        passed=passed.tolist(),
        all_measurements_pass=bool(passed.all()),
        maximum_residual_fraction=float((residual_norm / scale).max()),
        maximum_uncertainty_fraction=float((uncertainty / scale).max()),
        maximum_residual_plus_uncertainty_fraction=float(
            ((residual_norm + uncertainty) / scale).max()
        ),
    )


def main():
    """Save signed diagnostics, frozen budgets and source hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument(
        "--equation", choices=("normal_faraday", "mapped_electric"), default="normal_faraday"
    )
    parser.add_argument("--refinement", type=Path, nargs=3, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--endpoints-only", action="store_true", help="Use finished endpoint terms only."
    )
    args = parser.parse_args()
    source_paths = dict.fromkeys([args.pilot, *[p for group in args.refinement for p in group]])
    # Read once: a live volume audit may update its report.
    raw = {path: path.read_bytes() for path in source_paths}
    saved = {path: json.loads(value) for path, value in raw.items()}
    pilot = saved[args.pilot]
    paths = [[saved[path] for path in group] for group in args.refinement]
    result = endpoint_acceptance(
        pilot, paths, equation=args.equation, endpoints_only=args.endpoints_only
    )
    result["sources"] = []
    for path, source in saved.items():
        endpoints = (
            source["endpoints"]
            if args.equation == "mapped_electric"
            else source.get("endpoint_normals", source.get("endpoints"))
        )
        result["sources"].append(
            dict(
                path=str(path.resolve()),
                sha256=hashlib.sha256(raw[path]).hexdigest(),
                completed_at_read=source["completed"],
                endpoint_sha256=hashlib.sha256(
                    json.dumps(endpoints, sort_keys=True).encode()
                ).hexdigest(),
            )
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name in (
        "all_measurements_pass",
        "maximum_residual_fraction",
        "maximum_uncertainty_fraction",
        "maximum_residual_plus_uncertainty_fraction",
    ):
        print(name, result[name])


if __name__ == "__main__":
    main()
