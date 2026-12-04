"""Compare full re-solved histories with improved radial Green tables.

Use the same two northern probes, both total loads, all thirty samples,
both magnetic contributions and the original frozen scales. Reuse the
geometric current-ribbon array on each history's OWN current rate.
No residual correction or acceptance-budget change is made. The new
histories still need their own complete evaluation-uncertainty budget.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_separator_limits import dipole_electric_components


def main():
    """Check each full evolution, not only its forcing jumps."""
    root = Path("docs/validation")
    output = root / "mage_separator_panel_history_review_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    operator = root / "mage_separator_upper_refinement_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    with np.load(operator) as saved:
        baseline = json.loads(str(saved["metadata_json"]))
        integral = saved["current_ribbon_array"]
        current_indices = saved["current_indices"]
    with np.load(geometry) as saved:
        U, J = saved["Pu"].shape[1], len(saved["current_indices"])
        np.testing.assert_array_equal(current_indices, saved["current_indices"])
    scale = np.asarray(baseline["frozen_scale_V_m"])[:, :, None]
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        samples=baseline["samples"],
        states=baseline["states"],
        components=baseline["components"],
        axes=["component", "point", "sample", "state"],
        frozen_scale_V_m=baseline["frozen_scale_V_m"],
        cases=[],
        sources=[],
    )
    sources = [operator, geometry, Path(__file__), Path("scripts/tools/check_separator_limits.py")]
    for panels in (64, 128, 256):
        history = root / f"mage_panel_green_P{panels}_history_2026-10-11.npz"
        endpoint = root / f"mage_panel_green_P{panels}_endpoints_2026-10-11.json"
        sources += [history, endpoint]
        with np.load(history) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            rate = saved["D192/base_rate"][U : U + J]
        fields = json.loads(endpoint.read_text())
        for data in (metadata, fields):
            assert data["completed"] and data["samples"] == baseline["samples"]
        np.testing.assert_array_equal(
            np.asarray(fields["theta_deg"])[:, :2], baseline["theta_deg"]
        )
        np.testing.assert_array_equal(np.asarray(fields["phi_deg"])[:2], baseline["phi_deg"])
        assert fields["volume_reconstruction"]["ribbon_order_per_interval"] == 64
        current = np.einsum("cpj,jsl->cpsl", integral, rate)
        potential = np.asarray(fields["ribbon_potential"]["inductive_V_m"])[:, :2]
        transported, required = (
            np.asarray(fields["electric_endpoints"][k])[:, :2]
            for k in ("transported_V_m", "required_V_m")
        )
        raw = transported + current + potential - required
        residual = dipole_electric_components(
            np.concatenate((raw, raw[..., 1:] - raw[..., :1]), axis=-1),
            np.asarray(baseline["theta_deg"])[1],
        )
        report["cases"].append(
            dict(
                panels=panels,
                interpolation_degree=5,
                residual_V_m=residual.tolist(),
                maximum_residual_fraction_by_component_state=(abs(residual[:2]) / scale)
                .max(axis=(1, 2))
                .tolist(),
                checks_exceeding_residual_only_limit=int(
                    np.sum(abs(residual[:2]) / scale > 0.001)
                ),
            )
        )
    residuals = np.array([c["residual_V_m"] for c in report["cases"]])
    report["successive_residual_increment_fraction"] = (
        (abs(np.diff(residuals[:, :2], axis=0)) / scale).max(axis=(2, 3)).tolist()
    )
    report["sources"] = [
        dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sources
    ]
    report["completed"] = True
    output.write_text(json.dumps(report, indent=2) + "\n")
    for c in report["cases"]:
        print(
            c["panels"],
            c["maximum_residual_fraction_by_component_state"],
            c["checks_exceeding_residual_only_limit"],
        )


if __name__ == "__main__":
    main()
