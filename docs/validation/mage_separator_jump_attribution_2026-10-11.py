"""Attribute the separator defect at held-input knots.

Subtract left and right traces at the SAME instant, not a temporal
finite difference. With continuous magnetic state, fixed loads and
zero wind, the ionospheric E is continuous. The endpoint defect obeys
delta(residual) = ribbon(delta(B_dot)) - delta(incoming_drive).
This localizes the jump to the forcing response and its evaluation;
it does not prove convergence of that response or of the full model.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension


def main():
    """Check state continuity separately from electric mismatch."""
    root = Path("docs/validation")
    output = root / "mage_separator_jump_attribution_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    budget_path = root / "mage_separator_limits_budget_2026-10-11.json"
    endpoint_path = root / "mage_separator_limits_potential_Q40_2026-10-11.json"
    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    extension = root / "mage_lifted_quadratic_E5120_2026-10-08.npz"
    budget, endpoints = (json.loads(p.read_text()) for p in (budget_path, endpoint_path))
    _, samples, _, _, sources = lifted_history_samples(history, 5120, both_rate_limits=True)
    state, rate, extra = upper_history_extension(extension, history, samples, degree=192)
    assert budget["completed"] and endpoints["completed"]
    assert samples == budget["samples"] == endpoints["samples"]
    right = np.array([i for i, s in enumerate(samples) if i and s["rate_side"] == "right"])
    left = right - 1
    assert all(samples[i]["rate_side"] == "left" for i in left)
    assert all(
        samples[i]["time_seconds"] == samples[j]["time_seconds"]
        for i, j in zip(left, right, strict=True)
    )
    residual = np.asarray(budget["residual_V_m"]).reshape(3, 18, len(samples), 3)
    jump = residual[:, :, right, :2] - residual[:, :, left, :2]
    rate_jump = rate[:, right, :2] - rate[:, left, :2]
    field_jumps = {
        key: np.asarray(endpoints["electric_endpoints"][key])[:, :, right]
        - np.asarray(endpoints["electric_endpoints"][key])[:, :, left]
        for key in ("transported_V_m", "required_V_m")
    }
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        left_sample_indices=left.tolist(),
        right_sample_indices=right.tolist(),
        samples=[samples[i] for i in right],
        maximum_state_jump=float(np.max(abs(state[:, right] - state[:, left]))),
        maximum_extra_state_jump=float(
            np.max(abs(extra["extra_state"][:, right] - extra["extra_state"][:, left]))
        ),
        maximum_rate_jump_difference_between_totals=float(
            np.max(abs(rate_jump[..., 1] - rate_jump[..., 0]))
        ),
        maximum_transported_electric_jump_V_m=float(np.max(abs(field_jumps["transported_V_m"]))),
        maximum_required_jump_difference_between_totals_V_m=float(
            np.max(abs(field_jumps["required_V_m"][..., 1] - field_jumps["required_V_m"][..., 0]))
        ),
        maximum_residual_jump_difference_between_totals_V_m=float(
            np.max(abs(jump[..., 1] - jump[..., 0]))
        ),
        residual_jump_V_m=jump.tolist(),
        residual_jump_axes=["component", "point", "knot", "total_state"],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(
                [
                    *sources,
                    extension,
                    budget_path,
                    endpoint_path,
                    Path(__file__),
                    Path("scripts/tools/check_boundary_lifting.py"),
                ]
            )
        ],
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k.startswith("maximum_")})


if __name__ == "__main__":
    main()
