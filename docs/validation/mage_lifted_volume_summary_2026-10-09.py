"""Record the first enriched volume result against the frozen scales.

One completed rule does not supply a convergence uncertainty. The old
pilot supplies dimensional scales only; its equation passes are not
transferred to the new history. Keep the initial equilibrium sample,
both total solutions and their difference.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def totals(values):
    """Retain both physical totals before forming their correction."""
    values = np.asarray(values)
    return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)


def main():
    """Retain the pilot scales even at equilibrium."""
    root = Path("docs/validation")
    path = root / "mage_lifted_volume_faraday_Q8_F32_I64_2026-10-09.json"
    pilot_path = root / "mage_unified_volume_flux_budget_2026-10-08.json"
    measured, pilot = [json.loads(p.read_text()) for p in (path, pilot_path)]
    pilot = pilot["volume_acceptance"]
    assert measured["completed"] and len(measured["volume"]) == 1
    volume = measured["volume"][0]
    for key in ("theta_deg", "phi_deg", "radii_m"):
        assert volume[key] == pilot[key]
    assert measured["samples"] == pilot["samples"]
    fields = {
        name: totals(volume[name])
        for name in (
            "magnetic_rate_T_per_s",
            "electric_field_V_m",
            "curl_E_T_per_s",
            "curl_B_rate_T_per_s_m",
            "ampere_source_T_per_s_m",
            "div_B_rate_T_per_s_m",
            "parallel_electric_V_m",
        )
    }
    terms = dict(
        faraday=np.stack((fields["magnetic_rate_T_per_s"], fields["curl_E_T_per_s"])),
        ampere=np.stack((fields["curl_B_rate_T_per_s_m"], -fields["ampere_source_T_per_s_m"])),
        divergence=fields["div_B_rate_T_per_s_m"][None, None],
        ideality=fields["parallel_electric_V_m"][None, None],
    )
    equations = {}
    for name, sides in terms.items():
        scale = np.asarray(pilot["equations"][name]["frozen_scale"])
        assert np.all(scale > 0) and sides.shape[2:] == (4, 30, 3)
        residual = sides.sum(axis=0)
        norm = np.linalg.norm(residual, axis=0)
        fraction = norm / scale[:, None]
        index = np.unravel_index(fraction.argmax(), fraction.shape)
        equations[name] = dict(
            units=pilot["equations"][name]["units"],
            physical_sides=sides.tolist(),
            residual=residual.tolist(),
            frozen_scale=scale.tolist(),
            maximum_residual=norm.max(axis=(0, 1)).tolist(),
            maximum_residual_fraction=fraction.max(axis=(0, 1)).tolist(),
            initial_residual_fraction=fraction[:, 0].max(axis=0).tolist(),
            worst_probe_sample_state=list(map(int, index)),
            residual_alone_within_budget=bool((fraction <= 0.001).all()),
            diagnostic_uncertainty=None,
            qualified=False,
        )
    seed = totals(volume["transported_seed_residual_T_per_s"])
    residual = terms["faraday"].sum(axis=0)
    report = dict(
        completed=True,
        full_model_accepted=False,
        comparison_kind="single_rule_fixed_history_equations",
        scope=__doc__,
        samples=measured["samples"],
        states=["reference", "response", "correction"],
        axes=["probe", "sample", "state"],
        physical_side_axes=["side", "component", "probe", "sample", "state"],
        equations=equations,
        field_evaluation=measured["volume_reconstruction"],
        derivative_step=volume["derivative_step"],
        maximum_transported_seed_defect_T_s=np.linalg.norm(seed, axis=0).max(axis=(0, 1)).tolist(),
        maximum_propagation_defect_T_s=np.linalg.norm(residual - seed, axis=0)
        .max(axis=(0, 1))
        .tolist(),
        qualifications=[
            "Faraday uses saved ODE rates versus an independently spatially differentiated reconstructed E; no temporal differencing or residual subtraction.",
            "A supplied normal seed trace changes only the seed diagnostic, not E, curl(E) or the actual volume residual.",
            "Instantaneous relative errors become large in equilibrium because the rate is nearly zero. Acceptance keeps every sample and the original fixed physical scales, without a denominator floor.",
            "Ideality is a property of the ribbon reconstruction, not an independently closed equation.",
            "No refined diagnostic uncertainty is available yet; a small residual alone is not a volume gate pass.",
        ],
        sources=[],
    )
    for p in (path, pilot_path, Path(__file__)):
        with p.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(p), sha256=digest))
    (root / "mage_lifted_volume_summary_2026-10-09.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    for name, row in equations.items():
        print(
            name,
            "residual",
            row["maximum_residual"],
            "frozen fractions",
            row["maximum_residual_fraction"],
        )


if __name__ == "__main__":
    main()
