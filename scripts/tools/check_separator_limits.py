"""Compare independent controls on all three separator connections.

Use the original frozen sheet scales, geometrically transported without
division by the endpoint's vanishing B_r. Resolve the full ideal vector
into meridional-perpendicular and azimuthal components. Record ideality
separately: do not hide a nonideal field's third component.
Shrinking offsets are different probes, NOT quadrature refinements.
This script qualifies only the controls actually supplied, not G3.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def dipole_electric_components(values, theta):
    """Resolve E into perpendicular meridional, phi, and parallel parts.

    theta is one colatitude in degrees per point. The dipole direction
    (2*cos(theta),sin(theta),0) and the perpendicular direction
    (sin(theta),-2*cos(theta),0) are normalized, including at the apex.
    Their orientation omits the signed moment; the parallel norm and
    ideality test are independent of that polarity convention.
    Retain all trailing sample axes. This is an orthogonal change of
    components, not an ideality projection or a modified field.
    """
    values = np.asarray(values)
    theta = np.deg2rad(theta).reshape((-1,) + (1,) * (values.ndim - 2))
    r, t = 2 * np.cos(theta), np.sin(theta)
    norm = np.hypot(r, t)
    return np.stack(
        ((t * values[0] - r * values[1]) / norm, values[2], (r * values[0] + t * values[1]) / norm)
    )


def main():
    """Retain physical contributions and their independent errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, nargs=3, required=True)
    parser.add_argument("--potential", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    currents = [json.loads(p.read_text()) for p in args.current]
    potentials = [json.loads(p.read_text()) for p in args.potential]
    final, geometry = currents[-1], potentials[-1]
    if not all(r["completed"] for r in (*currents, *potentials)):
        raise ValueError("Wait for all completed controls.")
    for report in currents:
        for key in (
            "samples",
            "states",
            "theta_deg",
            "phi_deg",
            "closed",
            "flux_labels",
            "separator_offsets",
            "theta_intervals",
            "sources",
            "required_V_m",
            "transported_V_m",
            "potential_inductive_V_m",
            "surface_order",
            "image_order",
            "image_degree",
        ):
            assert report[key] == final[key], key
        assert len(report["checks"]) == 1
        assert report["checks"][0]["ribbon_order"] == final["checks"][0]["ribbon_order"]
    for report in potentials:
        for key in (
            "samples",
            "states",
            "theta_deg",
            "phi_deg",
            "closed",
            "separator_offsets",
            "electric_endpoints",
            "radii_m",
            "lift_degree",
            "state_upper_degree",
            "quadratic_cusp",
            "newton_relative_tolerance",
            "sources",
        ):
            assert report[key] == geometry[key], key
        for key in ("samples", "states", "theta_deg", "phi_deg", "closed", "separator_offsets"):
            assert report[key] == final[key], key
        for key in ("required_V_m", "transported_V_m"):
            np.testing.assert_array_equal(report["electric_endpoints"][key], final[key])
    levels = [
        [r["flux_order"] for r in currents],
        [r["volume_reconstruction"]["ribbon_order_per_interval"] for r in potentials],
    ]
    assert all(np.all(np.diff(v) > 0) for v in levels)
    offsets = final["separator_offsets"]
    assert final["states"] == ["reference", "response"]
    assert final["phi_deg"] == [0, 15] * (3 * len(offsets))
    assert final["closed"] == [False] * (4 * len(offsets)) + [True] * (2 * len(offsets))
    theta = np.asarray(final["theta_deg"])

    def totals(values):
        values = np.asarray(values)
        return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)

    def components(values):
        result = dipole_electric_components(totals(values), theta[1])
        return result.reshape(3, 3, len(offsets), 2, len(final["samples"]), 3)

    current = np.stack([components(r["checks"][0]["current_inductive_V_m"]) for r in currents])
    potential = np.stack([components(r["ribbon_potential"]["inductive_V_m"]) for r in potentials])
    required, transported = (components(final[key]) for key in ("required_V_m", "transported_V_m"))
    residual = transported + current[-1] + potential[-1] - required
    increments = [np.diff(values, axis=0) for values in (current, potential)]
    uncertainty = sum(abs(delta).max(axis=0) for delta in increments)
    pilot_path = Path("docs/validation/mage_observables_prepared_2026-10-07.json")
    pilot = json.loads(pilot_path.read_text())
    row = [r for r in pilot["checks"] if r["half_width_degrees"] == 2][-1]
    assert pilot["fields"][2:4] == ["E_theta", "E_phi"]
    with np.load(pilot_path.with_suffix(".npz")) as saved:
        sheet = saved["2.0/phase_scale"][2:4, :2][:, :, [row["phases"].index(m) for m in (6, -6)]]
    radius = np.asarray(geometry["radii_m"])
    t0, t1 = np.deg2rad(theta)
    ratio = (radius[0] / radius[1]) ** 1.5
    # E_phi transports as 1/(r*sin(theta)). The magnitude of grad(psi)
    # transports the meridional ideal component. Convert the frozen
    # sheet E_theta scale at the seed, not the small endpoint E_theta.
    meridional = ratio * np.hypot(2 * np.cos(t1), np.sin(t1)) / (2 * abs(np.cos(t0)))
    factors = np.stack((meridional, ratio)).reshape(2, 3, len(offsets), 2)
    scale = sheet[:, [0, 1, 1], None] * factors[..., None]
    assert np.all(scale > 0)
    bound = scale[..., None, :]
    passed = (abs(residual[:2]) + uncertainty[:2] <= 0.001 * bound) & (
        uncertainty[:2] <= 0.0001 * bound
    )
    # The unprojected parallel component is retained, including any
    # driver contribution to E_r. Its tolerance is roundoff-sized.
    parallel = {
        name: float(np.max(abs(value[2])))
        for name, value in (
            ("required", required),
            ("transported", transported),
            ("current_induction", current[-1]),
            ("potential_induction", potential[-1]),
        )
    }
    physical_scale = max(
        float(np.max(abs(v))) for v in (required, transported, current[-1], potential[-1])
    )
    ideal_passed = max(parallel.values()) <= 1e-12 * physical_scale
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=final["samples"],
        states=["reference", "response", "difference_of_totals"],
        components=["E_meridional_perpendicular", "E_phi", "E_parallel"],
        families=["north_cap", "south_cap", "closed_north_to_south"],
        axes=["component", "family", "offset", "phase", "sample", "state"],
        separator_offsets=offsets,
        phases=[6, -6],
        source_orders=levels[0],
        potential_orders=levels[1],
        current_ribbon_order=final["checks"][0]["ribbon_order"],
        residual_V_m=residual.tolist(),
        uncertainty_V_m=uncertainty.tolist(),
        current_source_increments_V_m=increments[0].tolist(),
        potential_ribbon_increments_V_m=increments[1].tolist(),
        frozen_transported_scale_V_m=scale.tolist(),
        passed_for_listed_controls=passed.tolist(),
        all_listed_checks_pass=bool(passed.all() and ideal_passed),
        maximum_uncertainty_fraction_by_component_family_offset=(uncertainty[:2] / bound)
        .max(axis=(3, 4, 5))
        .tolist(),
        maximum_residual_plus_uncertainty_fraction_by_component_family_offset=(
            (abs(residual[:2]) + uncertainty[:2]) / bound
        )
        .max(axis=(3, 4, 5))
        .tolist(),
        maximum_parallel_component_V_m=parallel,
        ideality_assembly_passed=ideal_passed,
        qualifications=[
            "Only source-flux and potential-ribbon controls are qualified here. Current-ribbon, other kernel controls and state refinement at these new probes remain separate.",
            "Three finite distances do not prove a uniform separator or grazing limit.",
            "The orthogonal meridional component retains normal E at grazing; no 1/B_r tolerance hides it.",
            "Both totals are checked before their difference, with contribution errors added before cancellation.",
        ],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (
                *args.current,
                *args.potential,
                pilot_path,
                pilot_path.with_suffix(".npz"),
                Path(__file__),
            )
        ],
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("All listed controls pass:", report["all_listed_checks_pass"])
    print("Maximum residual+uncertainty by component/family/offset:")
    print(
        np.asarray(report["maximum_residual_plus_uncertainty_fraction_by_component_family_offset"])
    )


if __name__ == "__main__":
    main()
