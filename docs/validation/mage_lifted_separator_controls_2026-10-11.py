"""Refine the near-separator ribbon diagnostic on one native history.

The tangential trace is E_phi: ideality removes the component along
the separator's meridional tangent B0. Use the ORIGINAL two-degree
sheet E_phi scales, geometrically transported for cap endpoints.
These fixed dimensional scales are not the residual or this run's
possibly larger driven upper field. This is a focused, strict trace
check, not all boundary laws or the limiting interface's acceptance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    """Keep phases, samples and totals before forming the correction."""
    root = Path("docs/validation")
    output = root / "mage_lifted_separator_controls_2026-10-11.json"
    if output.exists():
        raise FileExistsError(output)
    paths = [
        root / f"mage_lifted_separator_offset001_Q{q}_2026-10-11.json" for q in (8, 12, 16, 20)
    ]
    reports = [json.loads(path.read_text()) for path in paths]
    final = reports[-1]
    if not all(report["completed"] for report in reports):
        raise ValueError("Wait for every complete ribbon diagnostic.")
    for report in reports:
        assert report["states"] == ["reference", "response"]
        for key in (
            "samples",
            "theta_deg",
            "phi_deg",
            "radii_m",
            "closed",
            "separator_offsets",
            "ribbon_flux_labels",
            "electric_endpoints",
            "lift_degree",
            "state_upper_degree",
            "quadratic_cusp",
            "current_source_order",
            "newton_relative_tolerance",
            "continuation_degree",
            "upper_trace_continuation_degree",
        ):
            assert report[key] == final[key], key
        settings = report["volume_reconstruction"]
        for key in ("potential_degree", "lower_image_degree", "current_field", "theta_intervals"):
            assert settings[key] == final["volume_reconstruction"][key]
        # Only the diagnostic driver changed (separate linear parts).
        # All field kernels, histories and source arrays are identical.
        sources = {
            s["path"]: s["sha256"]
            for s in report["sources"]
            if Path(s["path"]).name != "check_lifted_endpoints.py"
        }
        reference_sources = {
            s["path"]: s["sha256"]
            for s in final["sources"]
            if Path(s["path"]).name != "check_lifted_endpoints.py"
        }
        assert sources == reference_sources
    assert final["separator_offsets"] == [0.001]
    assert final["closed"] == [False, False, False, False, True, True]
    assert final["phi_deg"] == [0, 15, 0, 15, 0, 15]

    pilot_path = root / "mage_observables_prepared_2026-10-07.json"
    pilot = json.loads(pilot_path.read_text())
    row = [r for r in pilot["checks"] if r["half_width_degrees"] == 2][-1]
    assert pilot["fields"][3] == "E_phi"
    with np.load(pilot_path.with_suffix(".npz")) as saved:
        scale = saved["2.0/phase_scale"][3, :2][:, [row["phases"].index(m) for m in (6, -6)]]
    # First two archived windows are centred on the exact footprints.
    theta = np.deg2rad(final["theta_deg"])
    radius = np.asarray(final["radii_m"])
    fc = radius[0, 0] / radius[1, 0]
    centre = np.rad2deg(np.arcsin(np.sqrt(fc)))
    np.testing.assert_allclose(row["centres_deg"][:2], [centre, 180 - centre])
    transport = (radius[0] * np.sin(theta[0])) / (radius[1] * np.sin(theta[1]))
    scale = scale[[0, 1, 1]] * transport.reshape(3, 2, 1)
    assert scale.shape == (3, 2, 3) and np.all(np.isfinite(scale) & (scale > 0))

    signed = []
    for report in reports:
        values = report["mapped_electric"]
        sides = np.stack(
            (
                np.asarray(values["transported_V_m"]) + values["inductive_V_m"],
                -np.asarray(values["required_V_m"]),
            )
        )
        np.testing.assert_allclose(sides.sum(axis=0), values["residual_V_m"], rtol=0, atol=0)
        sides = np.concatenate((sides, sides[..., 1:] - sides[..., :1]), axis=-1)
        signed.append(sides.reshape(2, 3, 3, 2, 30, 3))
    signed = np.stack(signed)  # order, equation-side, component, family, phase, sample, state
    phi = signed[:, :, 2]
    residual = phi.sum(axis=1)
    increments = abs(np.diff(phi, axis=0))
    uncertainty = increments[-2:].max(axis=0).sum(axis=0)
    passed = (abs(residual[-1]) + uncertainty <= 0.001 * scale[:, :, None]) & (
        uncertainty <= 0.0001 * scale[:, :, None]
    )
    full_vector = np.linalg.norm(signed.sum(axis=1), axis=1)
    result = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        states=["reference", "response", "correction"],
        samples=final["samples"],
        families=["north_cap", "south_cap", "closed_north_to_south"],
        phases=[6, -6],
        ribbon_orders=[8, 12, 16, 20],
        uncertainty_orders=[12, 16, 20],
        separator_offsets=[0.001],
        tangential_axes=["family", "phase", "sample", "state"],
        frozen_transported_sheet_scale_V_m=scale.tolist(),
        phi_residual_V_m=residual.tolist(),
        phi_side_increment_V_m=increments.tolist(),
        phi_uncertainty_V_m=uncertainty.tolist(),
        phi_trace_control_passed=passed.tolist(),
        all_phi_trace_control_measurements_pass=bool(passed.all()),
        maximum_phi_residual_longitude_amplitude_V_m=np.linalg.norm(residual, axis=2)
        .max(axis=2)
        .tolist(),
        maximum_vector_residual_at_sampled_phases_V_m=full_vector.max(axis=(2, 3)).tolist(),
        qualifications=[
            "This fractional offset is fixed, not a limit to the separating surface or its grazing circle.",
            "The frozen area-observer scales define a strict additional trace diagnostic; its pass does not transfer the observer's own convergence result.",
            "Only ribbon quadrature is refined here. Source, image, potential-tail and state-space controls at these new probes remain separate.",
            "The meridional vector residual is retained; passing E_phi alone does not establish either full endpoint law.",
            "The driver change only retains the separate potential/current induction, with unchanged total field integration and independently tested batch axes.",
        ],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (*paths, pilot_path, pilot_path.with_suffix(".npz"), Path(__file__))
        ],
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("Tangential trace, ribbon-rule control:", bool(passed.all()))
    print("Maximum uncertainty/scale:", float((uncertainty / scale[:, :, None]).max()))
    print(
        "Maximum residual+uncertainty/scale:",
        float(((abs(residual[-1]) + uncertainty) / scale[:, :, None]).max()),
    )


if __name__ == "__main__":
    main()
