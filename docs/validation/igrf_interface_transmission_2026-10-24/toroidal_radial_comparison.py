"""Compare whole-gap toroidal energy on identical current directions.

Retain the mixed form: agreement on one steady current is not an
operator error bound. Compare the observed radial changes with the
independent analytic closed-current/logarithm benchmark. Neither
comparison constitutes validation of a time-dependent trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from magnetic_fields import read_arrays
from scipy.linalg import eigh, eigvalsh


def main():
    """Keep mixed directions and signed raw refinement defects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toroidal", type=Path, nargs="+", required=True)
    parser.add_argument("--analytic", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.plot and args.output.with_suffix(".png").exists()):
        parser.error("Preserve completed evidence; use a fresh output.")
    provenance, reports, grams, amplitudes = {}, [], [], None
    for path in args.toroidal:
        arrays, report = read_arrays(path.with_suffix(".npz"), provenance)
        if reports:
            if report["state_sha256"] != reports[0]["state_sha256"]:
                raise ValueError("Compare the same physical state and current coordinates.")
            if report["probes"] != reports[0]["probes"]:
                raise ValueError("The current probes or their ordering changed.")
            np.testing.assert_array_equal(arrays["amplitudes"], amplitudes)
            for key in ("intervals", "m", "longitudes", "order"):
                if report["options"][key] != reports[0]["options"][key]:
                    raise ValueError("Hold angular approximation fixed in this radial comparison.")
        else:
            amplitudes = arrays["amplitudes"]
        reports.append(report)
        grams.append(arrays["gap_gram"])
    orders = [report["options"]["radial_order"] for report in reports]
    if len(orders) < 2 or any(a >= b for a, b in zip(orders[:-1], orders[1:], strict=True)):
        parser.error("Supply at least two controls in increasing radial order.")
    probes = reports[0]["probes"]
    selected = [
        probes.index(probe)
        for probe in (["closed", 32, 0], ["closed", 64, 0], ["logarithm", 0, 0])
    ]
    saved = probes.index(["saved-state", None, None])
    rows = []
    for i, (A, B) in enumerate(zip(grams[:-1], grams[1:], strict=True)):
        scale = np.sqrt(np.diag(B))
        metric = B / scale[:, None] / scale[None, :]
        difference = (B - A) / scale[:, None] / scale[None, :]
        eigenvalues, vectors = eigh(difference, metric)
        sub = np.ix_(selected, selected)
        closed = eigvalsh((B - A)[sub], B[sub])
        rows.append(
            dict(
                radial_orders=orders[i : i + 2],
                relative_form_extremes=eigenvalues[[0, -1]].tolist(),
                closed32_closed64_log_extremes=closed[[0, -1]].tolist(),
                diagonal_relative_changes=(np.diag(B - A) / np.diag(B)).tolist(),
                saved_state_relative_change=float(
                    (B[saved, saved] - A[saved, saved]) / B[saved, saved]
                ),
                worst_unit_diagonal_coordinates=vectors[:, np.argmax(abs(eigenvalues))].tolist(),
                scaled_metric_extreme_eigenvalues=eigvalsh(metric)[[0, -1]].tolist(),
                raw_scaled_reciprocity=float(
                    np.linalg.norm(metric - metric.T) / np.linalg.norm(metric)
                ),
            )
        )
    analytic = json.loads(args.analytic.read_text())
    reference = analytic["rows"][0]
    if reference["polynomial_degrees"] != [32, 64] or reference["logarithm_degree"] != 64:
        raise ValueError("Use the matching analytic closed-32/closed-64/log-64 mixture.")
    rules = {r["radial_order"]: np.asarray(r["gram"]) for r in reference["radial_rules"]}
    analytic_rows = []
    for low, high in zip(orders[:-1], orders[1:], strict=True):
        eigenvalues = eigvalsh(rules[high] - rules[low], rules[high])
        analytic_rows.append(
            dict(radial_orders=[low, high], relative_form_extremes=eigenvalues[[0, -1]].tolist())
        )
    for path in (args.analytic, Path(__file__)):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    latest = reports[-1]
    result = dict(
        scope=__doc__,
        state_sha256=latest["state_sha256"],
        probes=probes,
        comparisons=rows,
        analytic_mixture_comparisons=analytic_rows,
        analytic_reference_uncertainty=reference["references"],
        latest_field_work_maximum=max(
            r["field_work_unit_diagonal_maximum_difference"] for r in latest["results"]
        ),
        latest_recomputed_poisson_residual=max(
            x for r in latest["results"] for x in r["recomputed_poisson_relative_residuals"]
        ),
        eigenvalue_convention="Diagnostic eigensolves read raw lower triangles. Reciprocity is reported, not repaired; no physical operator or eigenvalue is modified.",
        interpretation="Observed refinement differences, not error bounds. The analytic benchmark isolates radial quadrature but does not certify the IGRF geometry or complete current/potential energy.",
        full_model_accepted=False,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.plot:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import NullFormatter

        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        x = orders[1:]
        ax.loglog(
            x,
            [max(abs(np.array(r["relative_form_extremes"]))) for r in rows],
            "o-",
            label="IGRF: all 18 mixed directions",
        )
        ax.loglog(
            x,
            [max(abs(np.array(r["closed32_closed64_log_extremes"]))) for r in rows],
            "s--",
            label="IGRF: closed/logarithmic mixture",
        )
        ax.loglog(
            x,
            [max(abs(np.array(r["relative_form_extremes"]))) for r in analytic_rows],
            "^:",
            label="Independent analytic dipole mixture",
        )
        ax.loglog(
            x,
            [abs(r["saved_state_relative_change"]) for r in rows],
            "d-",
            label="IGRF: saved steady state alone",
        )
        ax.set(
            xlabel="Radial quadrature order in the finer control",
            ylabel="Relative energy-form change",
            title="Why one steady-state energy is not a mass-operator check",
        )
        ax.set_xticks(x, [str(n) for n in x])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="both", alpha=0.2)
        ax.legend(fontsize=8)
        fig.suptitle("Toroidal component only; no dynamic-trajectory acceptance", fontsize=10)
        fig.savefig(args.output.with_suffix(".png"), dpi=170)
        plt.close(fig)
    print(json.dumps(dict(comparisons=rows, analytic=analytic_rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
