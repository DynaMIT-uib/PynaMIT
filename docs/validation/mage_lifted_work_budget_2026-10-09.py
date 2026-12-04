"""Reproduce the lifted m=6 history's energy/work budget.

Run from the repository root after both native energy audits finish.
The original full-pilot scales stay frozen. Sector-relative figures
describe these smaller signals; they do not redefine acceptance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def totals(values):
    """Append response minus reference; retain both totals."""
    values = np.asarray(values)
    return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)


def main():
    """Combine separate physical-side errors at their common anchor."""
    directory = Path("docs/validation")
    names = [
        "mage_steady64_history_work_2026-10-03.json",
        "mage_lifted_work_2026-10-09.json",
        "mage_lifted_work_field_cutoffs_2026-10-09.json",
    ]
    raw = [(directory / name).read_bytes() for name in names]
    pilot, work, cutoff = (json.loads(value) for value in raw)
    assert all(report["completed"] for report in (pilot, work, cutoff))
    assert pilot["samples"] == work["samples"] == cutoff["samples"]
    assert work["states"] == cutoff["states"] == ["reference", "response"]
    varied = {
        "output",
        "potential_orders",
        "lift_degrees",
        "boundary_orders",
        "current_angular_orders",
        "current_radial_orders",
        "current_field_degrees",
    }
    assert {k: v for k, v in work["settings"].items() if k not in varied} == {
        k: v for k, v in cutoff["settings"].items() if k not in varied
    }
    sources = {Path(row["path"]).name: row["sha256"] for row in work["sources"]}
    for row in cutoff["sources"]:
        name = Path(row["path"]).name
        if name != "check_lifted_work.py":  # v2 adds the cutoff experiment, not new equations.
            assert sources[name] == row["sha256"]

    def rows(report, name, **selection):
        return [r for r in report[name] if all(r[k] == v for k, v in selection.items())]

    # Every path ends at the same physical evaluation. The independent
    # runs must reproduce that anchor before their errors can be added.
    current = rows(work, "current", angular_order=256, radial_order=12)[0]
    anchor = rows(cutoff, "current", field_degree=512)[0]
    for key in ("energy_J", "rate_W"):
        np.testing.assert_array_equal(current[key], anchor[key])
        np.testing.assert_array_equal(work["potential"][-1][key], cutoff["potential"][-1][key])
    np.testing.assert_array_equal(
        work["boundary"][-1]["power_W"], cutoff["boundary"][-1]["power_W"]
    )
    paths = {
        "boundary_quadrature": (work["boundary"], "order", "power_W"),
        "regional_energy_quadrature": (
            rows(work, "potential", lift_degree=5120),
            "quadrature_order",
            "rate_W",
        ),
        "lift_energy_degree": (
            rows(work, "potential", quadrature_order=2048),
            "lift_degree",
            "rate_W",
        ),
        "current_angular_quadrature": (
            rows(work, "current", radial_order=12),
            "angular_order",
            "rate_W",
        ),
        "current_radial_quadrature": (
            rows(work, "current", angular_order=256),
            "radial_order",
            "rate_W",
        ),
        "current_field_degree": (cutoff["current"], "field_degree", "rate_W"),
    }
    rate = totals(work["balance"]["magnetic_rate_W"])
    powers = totals(work["boundary"][-1]["power_W"])
    residual = rate + powers.sum(axis=0)
    uncertainty = np.zeros_like(rate)
    controls = []
    for name, (path, level, term) in paths.items():
        path = sorted(path, key=lambda row: row[level])
        assert len(path) == 3 and np.all(np.diff([row[level] for row in path]) > 0)
        values = np.asarray([totals(row[term]) for row in path])
        increments = abs(np.diff(values, axis=0))
        error = increments.max(axis=0)
        if term == "power_W":
            error = error.sum(axis=0)  # No cancellation between physical boundary terms.
        uncertainty += error
        controls.append(
            dict(
                control=name,
                levels=[row[level] for row in path],
                increments_W=increments.tolist(),
                uncertainty_W=error.tolist(),
            )
        )
    scales = np.asarray(pilot["balance"]["frozen_scales_W"])
    scales = np.r_[scales, scales.max()]
    passed = (abs(residual) + uncertainty <= 0.001 * scales) & (uncertainty <= 0.0001 * scales)
    sector = np.maximum(abs(rate[:, :2]).max(axis=0), abs(powers.sum(axis=0)[:, :2]).max(axis=0))
    report = dict(
        completed=True,
        comparison_kind="fixed_history_diagnostic",
        full_model_accepted=False,
        scope="Physical energy/work balance of this finite lifted m=6 reconstruction; not full G4 or full-model acceptance.",
        qualifications=[
            "Current energy uses finite SH poloidal fields and a P512 Hermite table, not the direct source-layer ribbon evaluator.",
            "Current source/radial-table error, lower projection quadrature and the direct-field energy tail are not qualified by these six controls.",
            "One sector with axisymmetric loads is not the all-sector or longitude-varying native model.",
        ],
        samples=work["samples"],
        states=["reference", "response", "correction"],
        axes=["sample", "state"],
        magnetic_rate_W=rate.tolist(),
        boundary_power_W=powers.tolist(),
        boundary_terms=work["boundary"][-1]["terms"],
        residual_W=residual.tolist(),
        uncertainty_W=uncertainty.tolist(),
        controls=controls,
        frozen_scales_W=scales.tolist(),
        residual_fraction=0.001,
        uncertainty_fraction=0.0001,
        passed_for_listed_controls=passed.tolist(),
        all_listed_checks_pass=bool(passed.all()),
        maximum_abs_residual_W=abs(residual).max(axis=0).tolist(),
        maximum_uncertainty_W=uncertainty.max(axis=0).tolist(),
        sector_physical_side_peak_W=sector.tolist(),
        sector_residual_plus_uncertainty_fraction=(
            (abs(residual[:, :2]) + uncertainty[:, :2]) / sector
        )
        .max(axis=0)
        .tolist(),
        sources=[
            dict(path=str(directory / name), sha256=hashlib.sha256(value).hexdigest())
            for name, value in zip(names, raw, strict=True)
        ],
    )
    report["sources"].append(
        dict(path=__file__, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    )
    (directory / "mage_lifted_work_budget_2026-10-09.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        "Maximum residual / uncertainty (W):",
        report["maximum_abs_residual_W"],
        report["maximum_uncertainty_W"],
    )
    print("All listed checks pass:", report["all_listed_checks_pass"])


if __name__ == "__main__":
    main()
