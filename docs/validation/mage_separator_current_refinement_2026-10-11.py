"""Refine current ribbons at selected frozen separator probes.

Keep the same state, rates, source reconstruction and boundary laws.
Only the line-integral quadrature changes. Use both native totals and
their difference; preserve the entire electric vector at grazing.
This targeted experiment cannot qualify untested probes or controls.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_gap_impedance import _ribbon_field_values
from scripts.tools.check_gap_reconstruction import prepare_current_layer_field
from scripts.tools.check_separator_limits import dipole_electric_components

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)


def main():
    """Compare current integrals with the saved order-16 baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-indices", type=int, nargs="+", default=[4, 5])
    parser.add_argument("--ribbon-orders", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path("docs/validation")
    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    extension = root / "mage_lifted_quadratic_E5120_2026-10-08.npz"
    baseline_path = root / "mage_separator_limits_current_F128_Q16_2026-10-11.json"
    potential_path = root / "mage_separator_limits_potential_Q40_2026-10-11.json"
    budget_path = root / "mage_separator_limits_budget_2026-10-11.json"
    baseline, potential, budget = (
        json.loads(p.read_text()) for p in (baseline_path, potential_path, budget_path)
    )
    assert all(r["completed"] for r in (baseline, potential, budget))
    for key in ("samples", "states", "theta_deg", "phi_deg", "closed", "separator_offsets"):
        assert baseline[key] == potential[key], key
    for key in ("transported_V_m", "required_V_m"):
        assert baseline[key] == potential["electric_endpoints"][key], key
    points = np.asarray(args.point_indices)
    if len(np.unique(points)) != len(points) or np.any((points < 0) | (points >= 18)):
        parser.error("Select distinct points from the original 18-point audit.")
    if not np.all(np.diff([16, *args.ribbon_orders]) > 0):
        parser.error("Use increasing quadrature orders above the saved baseline of 16.")
    data, samples, _, _, sources = lifted_history_samples(history, 5120, both_rate_limits=True)
    _, rates, _ = upper_history_extension(extension, history, samples, degree=192)
    assert samples == baseline["samples"]
    native = json.loads(str(data["metadata_json"]))["source_metadata"]["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    current_rate = rates[U : U + J, :, :2]
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    field = prepare_current_layer_field(
        currents,
        grazing_orders=currents.orders,
        current_indices=data["current_indices"],
        flux_order=baseline["flux_order"],
        surface_order=baseline["surface_order"],
        image_order=baseline["image_order"],
        image_degree=baseline["image_degree"],
        cache_size=1024,
    )
    start, end = np.asarray(baseline["theta_deg"])[:, points]
    phi = np.asarray(baseline["phi_deg"])[points]
    flux = np.asarray(baseline["flux_labels"])[points]

    def components(values):
        totals = np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)
        return dipole_electric_components(totals, end)

    required, transported = (
        components(np.asarray(baseline[key])[:, points])
        for key in ("required_V_m", "transported_V_m")
    )
    p = components(np.asarray(potential["ribbon_potential"]["inductive_V_m"])[:, points])
    previous = components(np.asarray(baseline["checks"][0]["current_inductive_V_m"])[:, points])
    source_uncertainty = np.asarray(budget["uncertainty_V_m"]).reshape(3, 18, len(samples), 3)
    source_uncertainty = source_uncertainty[:, points]
    scale = np.asarray(budget["frozen_transported_scale_V_m"]).reshape(2, 18, 3)[:, points]
    np.testing.assert_allclose(
        transported + previous + p - required,
        np.asarray(budget["residual_V_m"]).reshape(3, 18, len(samples), 3)[:, points],
        rtol=1e-7,
        atol=1e-21,
    )
    sources += [
        extension,
        baseline_path,
        potential_path,
        budget_path,
        Path(__file__),
        Path("scripts/tools/check_boundary_lifting.py"),
        Path("scripts/tools/check_gap_impedance.py"),
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("scripts/tools/check_separator_limits.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
        Path("src/pynamit/simulation/electrodynamics/field_line_induction.py"),
    ]
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        point_indices=points.tolist(),
        samples=samples,
        states=budget["states"],
        components=budget["components"],
        axes=["component", "point", "sample", "state"],
        theta_deg=np.stack((start, end)).tolist(),
        phi_deg=phi.tolist(),
        flux_order=baseline["flux_order"],
        theta_intervals=baseline["theta_intervals"],
        baseline_ribbon_order=16,
        requested_ribbon_orders=args.ribbon_orders,
        frozen_scale_V_m=scale.tolist(),
        baseline_current_components_V_m=previous.tolist(),
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(sources)
        ],
        checks=[],
    )
    started = perf_counter()
    sampled = 0
    ribbon_uncertainty = np.zeros_like(previous)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def magnetic_rate(grid, radius):
        nonlocal sampled
        value = field(grid, radius)(current_rate)
        sampled += grid.size
        report["progress"] = dict(sampled_points=sampled, elapsed_seconds=perf_counter() - started)
        save()
        print(report["progress"], flush=True)
        return value

    save()
    for order in args.ribbon_orders:
        report["active_ribbon_order"] = order
        save()
        ribbon = dipole_ribbon_quadrature(
            M / a * flux,
            phi,
            start,
            end,
            dipole_moment=M,
            quadrature_order=order,
            theta_breaks=np.linspace(0, 180, baseline["theta_intervals"] + 1)[1:-1],
        )
        _, induction = ribbon_electric_field_operators(ribbon)
        raw = np.asarray(induction(_ribbon_field_values(magnetic_rate, ribbon)))
        current = components(raw)
        increment = current - previous
        ribbon_uncertainty = np.maximum(ribbon_uncertainty, abs(increment))
        uncertainty = source_uncertainty + ribbon_uncertainty
        residual = transported + current + p - required
        bound = scale[:, :, None, :]
        passed = (abs(residual[:2]) + uncertainty[:2] <= 0.001 * bound) & (
            uncertainty[:2] <= 0.0001 * bound
        )
        row = dict(
            ribbon_order=order,
            current_inductive_V_m=raw.tolist(),
            current_increment_components_V_m=increment.tolist(),
            residual_V_m=residual.tolist(),
            uncertainty_V_m=uncertainty.tolist(),
            passed_for_listed_controls=passed.tolist(),
            maximum_residual_plus_uncertainty_fraction=(
                (abs(residual[:2]) + uncertainty[:2]) / bound
            )
            .max(axis=(1, 2))
            .tolist(),
            elapsed_seconds=perf_counter() - started,
        )
        report["checks"].append(row)
        save()
        print(
            {
                "ribbon_order": order,
                "worst_fractions": row["maximum_residual_plus_uncertainty_fraction"],
            },
            flush=True,
        )
        previous = current
    report["completed"] = True
    save()


if __name__ == "__main__":
    main()
