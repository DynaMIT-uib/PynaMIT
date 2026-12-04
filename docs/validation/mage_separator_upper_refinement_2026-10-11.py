"""Compare total endpoint fields of three re-solved upper spaces.

Hold input, loads, current space and physical probes fixed. Integrate
the current-to-ribbon map once, then apply each history's actual rate.
Keep both current and potential induction, not only changed potentials.
Save the geometric map for reuse; no residual is fitted or subtracted.
This is a state-refinement probe, not full numerical acceptance.
"""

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
    """Apply one physical map to three re-solved histories."""
    root = Path("docs/validation")
    output = root / "mage_separator_upper_refinement_2026-10-11.json"
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    history = root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz"
    extensions = [root / "mage_lifted_quadratic_E5120_2026-10-08.npz"] + [
        root / "mage_lifted_upper_harmonics_with_cusp_2026-10-09.npz"
    ] * 2
    potential_paths = [root / "mage_separator_limits_potential_Q40_2026-10-11.json"] + [
        root / f"mage_separator_closest_upper_D{degree}_Q40_2026-10-11.json"
        for degree in (256, 384)
    ]
    degrees = [192, 256, 384]
    replays = [json.loads(p.read_text()) for p in potential_paths]
    assert all(p["completed"] for p in replays)
    data, samples, _, _, sources = lifted_history_samples(history, 5120, both_rate_limits=True)
    native = json.loads(str(data["metadata_json"]))["source_metadata"]["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    rates = []
    for degree, path, replay in zip(degrees, extensions, replays, strict=True):
        assert replay["samples"] == samples and replay["states"] == ["reference", "response"]
        assert replay["state_upper_degree"] == degree and replay["quadratic_cusp"]
        _, rate, _ = upper_history_extension(path, history, samples, degree=degree)
        rates.append(rate[U : U + J, :, :2])
    rates = np.stack(rates, axis=1)
    point_sets = ([4, 5], [0, 1], [0, 1])
    start, end = np.asarray(replays[0]["theta_deg"])[:, point_sets[0]]
    phi = np.asarray(replays[0]["phi_deg"])[point_sets[0]]
    for replay, ids in zip(replays, point_sets, strict=True):
        np.testing.assert_array_equal(np.asarray(replay["theta_deg"])[:, ids], [start, end])
        np.testing.assert_array_equal(np.asarray(replay["phi_deg"])[ids], phi)
        assert replay["volume_reconstruction"]["potential_degree"] == 5120
        assert replay["volume_reconstruction"]["ribbon_order_per_interval"] == 40
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    field = prepare_current_layer_field(
        currents,
        grazing_orders=currents.orders,
        current_indices=data["current_indices"],
        flux_order=128,
        surface_order=160,
        image_order=64,
        image_degree=64,
        cache_size=1024,
    )
    flux = np.asarray(replays[0]["ribbon_flux_labels"])[point_sets[0]]
    ribbon = dipole_ribbon_quadrature(
        M / a * flux,
        phi,
        start,
        end,
        dipole_moment=M,
        quadrature_order=24,
        theta_breaks=np.linspace(0, 180, 9)[1:-1],
    )
    _, induction = ribbon_electric_field_operators(ribbon)
    budget_path = root / "mage_separator_limits_budget_2026-10-11.json"
    budget = json.loads(budget_path.read_text())
    scale = np.asarray(budget["frozen_transported_scale_V_m"]).reshape(2, 18, 3)[:, [4, 5]]
    sources += [
        *extensions,
        *potential_paths,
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
        degrees=degrees,
        samples=samples,
        states=budget["states"],
        components=budget["components"],
        axes=["component", "point", "degree", "sample", "state"],
        theta_deg=np.stack((start, end)).tolist(),
        phi_deg=phi.tolist(),
        current_ribbon_order=24,
        potential_ribbon_order=40,
        source_flux_order=128,
        frozen_scale_V_m=scale.tolist(),
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(sources)
        ],
    )
    started = perf_counter()

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    def magnetic_operator(grid, radius):
        value = np.asarray(field(grid, radius).to_array())
        report["progress"] = dict(
            sampled_points=grid.size, elapsed_seconds=perf_counter() - started
        )
        save()
        print(report["progress"], flush=True)
        return value

    save()
    integral = np.asarray(induction(_ribbon_field_values(magnetic_operator, ribbon)))
    current = np.einsum("cpj,jdsl->cpdsl", integral, rates)
    baseline_path = root / "mage_separator_north_current_Q24_Q32_2026-10-11.json"
    baseline = json.loads(baseline_path.read_text())
    baseline_current = np.asarray(
        next(row for row in baseline["checks"] if row["ribbon_order"] == 24)[
            "current_inductive_V_m"
        ]
    )
    np.testing.assert_allclose(current[:, :, 0], baseline_current, rtol=2e-12, atol=5e-17)
    report["maximum_operator_reuse_difference_V_m"] = float(
        np.max(abs(current[:, :, 0] - baseline_current))
    )
    report["sources"].append(
        dict(
            path=str(baseline_path.resolve()),
            sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        )
    )
    required, transported, potential = [
        np.stack(
            [
                np.asarray(replay[section][key])[:, ids]
                for replay, ids in zip(replays, point_sets, strict=True)
            ],
            axis=2,
        )
        for section, key in (
            ("electric_endpoints", "required_V_m"),
            ("electric_endpoints", "transported_V_m"),
            ("ribbon_potential", "inductive_V_m"),
        )
    ]
    raw = transported + potential + current - required
    residual = dipole_electric_components(
        np.concatenate((raw, raw[..., 1:] - raw[..., :1]), axis=-1), end
    )
    report["residual_V_m"] = residual.tolist()
    report["maximum_residual_fraction_by_component_degree_state"] = (
        (abs(residual[:2]) / scale[:, :, None, None, :]).max(axis=(1, 3)).tolist()
    )
    report["elapsed_seconds"] = perf_counter() - started
    report["completed"] = True
    np.savez_compressed(
        output.with_suffix(".npz"),
        current_ribbon_array=integral,
        current_indices=data["current_indices"],
        current_rates=rates,
        current_inductive_V_m=current,
        metadata_json=json.dumps(report),
    )
    save()
    print(report["maximum_residual_fraction_by_component_degree_state"], flush=True)


if __name__ == "__main__":
    main()
