"""Refine only image quadrature in the fixed north-cap ribbon map.

Reuse the saved order-64 map and each history's actual current rate.
Changing the current evaluator contributes (L_new-L_old)*rate to E.
No boundary field, potential contribution, state or input is changed.
Separate image orders are measurements, not completed error budgets.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_gap_impedance import _ribbon_field_values
from scripts.tools.check_gap_reconstruction import prepare_current_layer_field
from scripts.tools.check_separator_limits import dipole_electric_components

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)


def main():
    """Replay the physical field change through a fixed linear map."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-order", type=int, required=True, choices=(32, 96))
    args = parser.parse_args()
    root = Path("docs/validation")
    output = root / f"mage_separator_image_Q{args.image_order}_2026-10-11.json"
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    baseline_path = root / "mage_separator_upper_refinement_2026-10-11.npz"
    geometry_path = root / "mage_corrected_sector6_2026-10-07.npz"
    with np.load(baseline_path) as saved:
        baseline = json.loads(str(saved["metadata_json"]))
        old = saved["current_ribbon_array"]
        rates = saved["current_rates"]
        indices = saved["current_indices"]
    assert baseline["completed"] and baseline["current_ribbon_order"] == 24
    assert baseline["source_flux_order"] == 128
    with np.load(geometry_path) as saved:
        native = json.loads(str(saved["metadata_json"]))["source_metadata"]["native"]
        np.testing.assert_array_equal(indices, saved["current_indices"])
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    field = prepare_current_layer_field(
        currents,
        grazing_orders=currents.orders,
        current_indices=indices,
        flux_order=128,
        surface_order=160,
        image_order=args.image_order,
        image_degree=64,
        cache_size=1024,
    )
    start, end = np.asarray(baseline["theta_deg"])
    ribbon = dipole_ribbon_quadrature(
        M / a * ((a / R) * (1 - 0.0001)),
        baseline["phi_deg"],
        start,
        end,
        dipole_moment=M,
        quadrature_order=24,
        theta_breaks=np.linspace(0, 180, 9)[1:-1],
    )
    _, induction = ribbon_electric_field_operators(ribbon)
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        image_order=args.image_order,
        baseline_image_order=64,
        samples=baseline["samples"],
        states=baseline["states"],
        degrees=baseline["degrees"],
        axes=baseline["axes"],
        components=baseline["components"],
        theta_deg=baseline["theta_deg"],
        phi_deg=baseline["phi_deg"],
        frozen_scale_V_m=baseline["frozen_scale_V_m"],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (
                baseline_path,
                geometry_path,
                Path(__file__),
                Path("scripts/tools/check_gap_reconstruction.py"),
                Path("scripts/tools/check_gap_impedance.py"),
                Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
                Path("src/pynamit/simulation/electrodynamics/field_line_induction.py"),
            )
        ],
    )
    started = perf_counter()
    output.write_text(json.dumps(report, indent=2) + "\n")
    integral = np.asarray(
        induction(_ribbon_field_values(lambda g, r: field(g, r).to_array(), ribbon))
    )
    change = np.einsum("cpj,jdsl->cpdsl", integral - old, rates)
    change = dipole_electric_components(
        np.concatenate((change, change[..., 1:] - change[..., :1]), axis=-1), end
    )
    residual = np.asarray(baseline["residual_V_m"]) + change
    scale = np.asarray(baseline["frozen_scale_V_m"])[:, :, None, None, :]
    report["electric_change_V_m"] = change.tolist()
    report["residual_V_m"] = residual.tolist()
    report["maximum_change_fraction_by_component_degree_state"] = (
        (abs(change[:2]) / scale).max(axis=(1, 3)).tolist()
    )
    report["maximum_residual_fraction_by_component_degree_state"] = (
        (abs(residual[:2]) / scale).max(axis=(1, 3)).tolist()
    )
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    np.savez_compressed(
        output.with_suffix(".npz"), current_ribbon_array=integral, metadata_json=json.dumps(report)
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k.startswith("maximum_")}, flush=True)


if __name__ == "__main__":
    main()
