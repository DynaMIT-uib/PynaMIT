"""Localize the separator residual using saved independent re-solves.

Vary current, closed-potential and cap-potential spaces separately.
Apply the saved current-ribbon map to each actual rate; evaluate the
potential contribution and both boundary laws on that same history.
These fixed-quadrature comparisons do not qualify every new history's
integration errors and do not change any acceptance limit.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_separator_limits import dipole_electric_components


def main():
    """Use exact linear-map reuse, not a correction to any solution."""
    root = Path("docs/validation")
    output = root / "mage_separator_subspace_attribution_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    operator_path = root / "mage_separator_upper_refinement_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    with np.load(operator_path) as saved:
        parent = json.loads(str(saved["metadata_json"]))
        integral = saved["current_ribbon_array"]
        current_indices = saved["current_indices"]
        parent_rates = saved["current_rates"][:, 0]
    with np.load(geometry) as saved:
        U, J = saved["Pu"].shape[1], len(saved["current_indices"])
        np.testing.assert_array_equal(current_indices, saved["current_indices"])
    assert parent["completed"] and parent["current_ribbon_order"] == 24
    end = np.asarray(parent["theta_deg"])[1]
    scale = np.asarray(parent["frozen_scale_V_m"])[:, :, None, :]
    sources = [
        operator_path,
        geometry,
        Path(__file__),
        Path("scripts/tools/check_separator_limits.py"),
    ]
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        samples=parent["samples"],
        states=parent["states"],
        components=parent["components"],
        axes=["component", "point", "sample", "state"],
        current_ribbon_order=24,
        potential_ribbon_order=40,
        source_flux_order=128,
        frozen_scale_V_m=parent["frozen_scale_V_m"],
        cases=[],
    )
    for family, levels in (
        ("current", (24, 28, 32)),
        ("closed", (64, 96, 128)),
        ("cap", (32, 48, 64)),
    ):
        path = root / f"mage_lifted_{family}_subspaces_2026-10-09.npz"
        sources.append(path)
        with np.load(path) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            assert metadata["completed"] and metadata["samples"] == parent["samples"]
            assert metadata["states"] == parent["states"][:2]
            rates = [
                saved["_".join(map(str, row)) + "/rate"][U : U + J] for row in metadata["levels"]
            ]
        current_replay_error = np.einsum("cpj,jsl->cpsl", integral, rates[-1] - parent_rates)
        residuals = []
        for degree, level, rate in zip(
            levels[:-1], metadata["levels"][:-1], rates[:-1], strict=True
        ):
            endpoint_path = root / f"mage_separator_{family}_{degree}_Q40_2026-10-11.json"
            sources.append(endpoint_path)
            endpoint = json.loads(endpoint_path.read_text())
            assert endpoint["completed"] and endpoint["samples"] == parent["samples"]
            assert endpoint["subspace_level"] == level
            np.testing.assert_array_equal(
                np.asarray(endpoint["theta_deg"])[:, :2], parent["theta_deg"]
            )
            np.testing.assert_array_equal(np.asarray(endpoint["phi_deg"])[:2], parent["phi_deg"])
            assert endpoint["volume_reconstruction"]["potential_degree"] == 5120
            assert endpoint["volume_reconstruction"]["ribbon_order_per_interval"] == 40
            current = np.einsum("cpj,jsl->cpsl", integral, rate)
            potential = np.asarray(endpoint["ribbon_potential"]["inductive_V_m"])[:, :2]
            transported, required = (
                np.asarray(endpoint["electric_endpoints"][key])[:, :2]
                for key in ("transported_V_m", "required_V_m")
            )
            raw = transported + current + potential - required
            residuals.append(
                dipole_electric_components(
                    np.concatenate((raw, raw[..., 1:] - raw[..., :1]), axis=-1), end
                )
            )
        residuals.append(np.asarray(parent["residual_V_m"])[:, :, 0])
        fractions = [(abs(r[:2]) / scale).max(axis=(1, 2)).tolist() for r in residuals]
        report["cases"].append(
            dict(
                family=family,
                degrees=levels,
                residual_V_m=np.stack(residuals).tolist(),
                maximum_residual_fraction_by_degree_component_state=fractions,
                parent_current_replay_error_V_m=float(np.max(abs(current_replay_error))),
            )
        )
        print(family, fractions, flush=True)
    report["sources"] = [
        dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in dict.fromkeys(sources)
    ]
    report["completed"] = True
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
