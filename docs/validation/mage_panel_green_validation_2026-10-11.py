"""Review validation on the improved P256 history.

Run again as the named audits finish. Pending controls remain pending;
small raw residuals are not substituted for a complete error budget.
Saved geometric image maps act on this history's own current rates.
The old histories contribute only frozen scales and geometric maps.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_lifted_volume_controls import physical_sides
from scripts.tools.check_lifted_work import energy_work_budget
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_separator_limits import dipole_electric_components

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Record dimensional results, fixed scales and missing controls."""
    root = Path("docs/validation")
    history = root / "mage_panel_green_P256_history_2026-10-11.npz"
    with np.load(history) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        states = saved["D192/base_state"]
        rates = saved["D192/base_rate"]
    assert metadata["completed"]
    history_source = dict(
        path=str(history.resolve()), sha256=hashlib.sha256(history.read_bytes()).hexdigest()
    )
    sources = [history_source]

    def read(name, *, current_history=False):
        path = root / (name + ".json")
        raw = path.read_bytes()
        report = json.loads(raw)
        sources.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest()))
        if current_history:
            assert report["samples"] == metadata["samples"]
            assert any(
                str(Path(s["path"]).resolve()) == history_source["path"]
                and s["sha256"] == history_source["sha256"]
                for s in report["sources"]
            )
        return report

    result = dict(
        review_completed=True,
        full_model_accepted=False,
        scope=__doc__,
        history=str(history),
        samples=metadata["samples"],
        states=["reference", "response", "correction"],
        residual_limit_fraction=0.001,
        uncertainty_limit_fraction=0.0001,
        checks={},
    )
    endpoint = read("mage_panel_green_P256_endpoints_2026-10-11", current_history=True)
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    with np.load(geometry) as saved:
        U, J = saved["Pu"].shape[1], len(saved["current_indices"])
        indices = saved["current_indices"]
    sources.append(
        dict(
            path=str(geometry.resolve()), sha256=hashlib.sha256(geometry.read_bytes()).hexdigest()
        )
    )
    current_rate = rates[U : U + J]
    anchor = root / "mage_separator_upper_refinement_2026-10-11.npz"
    with np.load(anchor) as saved:
        old = json.loads(str(saved["metadata_json"]))
        base = saved["current_ribbon_array"]
        np.testing.assert_array_equal(saved["current_indices"], indices)
    sources.append(
        dict(path=str(anchor.resolve()), sha256=hashlib.sha256(anchor.read_bytes()).hexdigest())
    )
    np.testing.assert_array_equal(np.asarray(endpoint["theta_deg"])[:, :2], old["theta_deg"])
    np.testing.assert_array_equal(np.asarray(endpoint["phi_deg"])[:2], old["phi_deg"])
    scale = np.asarray(old["frozen_scale_V_m"])[:, :, None]
    required, transported = (
        np.asarray(endpoint["electric_endpoints"][k])[:, :2]
        for k in ("required_V_m", "transported_V_m")
    )
    potential = np.asarray(endpoint["ribbon_potential"]["inductive_V_m"])[:, :2]

    def components(values):
        return dipole_electric_components(
            np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1),
            np.asarray(old["theta_deg"])[1],
        )

    # All three maps use the same quadrature and current-coordinate
    # contract. Reuse their geometry, not the old trajectory's errors.
    image_terms = []
    for order in (32, 64, 96):
        integral = base
        if order != 64:
            path = root / f"mage_separator_image_Q{order}_2026-10-11.npz"
            with np.load(path) as saved:
                image = json.loads(str(saved["metadata_json"]))
                assert image["completed"] and image["theta_deg"] == old["theta_deg"]
                assert image["phi_deg"] == old["phi_deg"]
                integral = saved["current_ribbon_array"]
            sources.append(
                dict(
                    path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )
            )
        image_terms.append(components(np.einsum("cpj,jsl->cpsl", integral, current_rate)))
    residual = components(transported + potential - required) + image_terms[1]
    image_error = abs(np.diff(image_terms, axis=0)).max(axis=0)
    result["checks"]["north_image_quadrature"] = dict(
        status="measured_control_only",
        image_orders=[32, 64, 96],
        current_ribbon_order=24,
        residual_V_m=residual.tolist(),
        estimated_uncertainty_V_m=image_error.tolist(),
        maximum_uncertainty_fraction=(image_error[:2] / scale).max(axis=(1, 2)).tolist(),
        maximum_residual_plus_uncertainty_fraction=((abs(residual[:2]) + image_error[:2]) / scale)
        .max(axis=(1, 2))
        .tolist(),
        qualification="Only image integration is refined; other current and potential controls remain separate.",
    )

    for name, orders in (
        ("coarse", [24, 40, 64]),
        ("fine", [64, 96, 128]),
        ("finest", [96, 128, 192]),
    ):
        potential_reports = [
            endpoint
            if order == 64
            else read(f"mage_panel_green_P256_potential_Q{order}_2026-10-11", current_history=True)
            for order in orders
        ]
        if not all(r["completed"] for r in potential_reports):
            result["checks"][f"north_image_and_potential_{name}"] = dict(status="incomplete")
            continue
        for replay in potential_reports:
            assert replay["electric_endpoints"] == endpoint["electric_endpoints"]
        potential_terms = [
            components(np.asarray(r["ribbon_potential"]["inductive_V_m"])[:, :2])
            for r in potential_reports
        ]
        potential_error = abs(np.diff(potential_terms, axis=0)).max(axis=0)
        combined_error = image_error + potential_error
        measured_residual = residual + potential_terms[-1] - components(potential)
        passed = (abs(measured_residual[:2]) + combined_error[:2] <= 0.001 * scale) & (
            combined_error[:2] <= 0.0001 * scale
        )
        result["checks"][f"north_image_and_potential_{name}"] = dict(
            status="two_measured_controls_only",
            potential_ribbon_orders=orders,
            maximum_potential_uncertainty_fraction=(potential_error[:2] / scale)
            .max(axis=(1, 2))
            .tolist(),
            maximum_combined_uncertainty_fraction=(combined_error[:2] / scale)
            .max(axis=(1, 2))
            .tolist(),
            maximum_residual_plus_uncertainty_fraction=(
                (abs(measured_residual[:2]) + combined_error[:2]) / scale
            )
            .max(axis=(1, 2))
            .tolist(),
            all_checks_pass_for_listed_controls=bool(passed.all()),
            qualification="Missing current ribbon/source, sheet and field-tail controls are not set to zero.",
        )

    separator = read(
        "mage_panel_green_P256_separator_normal_steps_2026-10-11", current_history=True
    )
    from kompe import SphericalGrid
    from scripts.tools.check_lifted_endpoints import dipole_boundary_clearance

    grid = SphericalGrid(
        theta=np.asarray(separator["theta_deg"]).ravel(), phi=np.tile(separator["phi_deg"], 2)
    )
    radii = np.asarray(separator["radii_m"])
    clearance = dipole_boundary_clearance(
        grid, radii.ravel(), inner_radius=radii.min(), outer_radius=radii.max()
    )
    assert all(np.all(4 * r["derivative_step"] < clearance) for r in separator["checks"])
    result["checks"]["separator_normal_faraday"] = dict(
        status="valid_one_sided_stencils_evaluated",
        derivative_steps=[r["derivative_step"] for r in separator["checks"]],
        maximum_residual_T_s=[r["maximum_residual_T_s"] for r in separator["checks"]],
        minimum_stencil_clearance_rad=float(clearance.min()),
        old_step_rad=endpoint["checks"][0]["derivative_step"],
        old_stencil_crosses_interface=bool(
            np.any(4 * endpoint["checks"][0]["derivative_step"] >= clearance)
        ),
        qualification="The old near-footprint normal-curl stencil crosses the interface and cannot supply a pointwise Faraday check. The separate ribbon integrals are unaffected.",
    )

    volume = read("mage_panel_green_P256_volume_Q16_2026-10-11", current_history=True)
    result["checks"]["normal_faraday"] = dict(
        status="derivative_checks_completed",
        derivative_steps=[r["derivative_step"] for r in volume["checks"]],
        maximum_residual_T_s=[r["maximum_residual_T_s"] for r in volume["checks"]],
        qualification="Nine ordinary lines, not separator/interface or a complete uncertainty budget.",
    )
    result["checks"]["interface"] = dict(
        status="analytic_jump_evaluated",
        maximum_abs_jump_V_m=volume["interface"]["maximum_abs_jump_V_m"],
        qualification="A nonzero jump remains; this is not an interface convergence pass.",
    )
    # Exact Fourier amplitudes, not a maximum over a sampled longitude
    # grid. A nonzero line source is retained even when its weak moments
    # cancel against a regular-field residual.
    jump = np.asarray(volume["interface"]["jump_V_m"])
    jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
    phi = np.deg2rad(volume["interface"]["phi_deg"])
    jump_phase = (
        2
        * np.einsum("hpst,mp->hmst", jump, np.stack((np.cos(6 * phi), np.sin(6 * phi))))
        / len(phi)
    )
    np.testing.assert_allclose(
        np.einsum("hmst,mp->hpst", jump_phase, np.stack((np.cos(6 * phi), np.sin(6 * phi)))),
        jump,
        rtol=1e-12,
        atol=1e-25,
    )
    result["checks"]["interface"].update(
        maximum_longitude_amplitude_by_hemisphere_state_V_m=np.linalg.norm(jump_phase, axis=1)
        .max(axis=1)
        .tolist(),
        requirement="The footprint jump and the closed-line endpoint defect must approach zero together; finite-offset endpoint passes do not establish this limit.",
    )
    interface = read("mage_panel_green_P256_interface_2026-10-11", current_history=True)
    assert interface["completed"]
    result["checks"]["interface"]["independent_one_sided_fields"] = {
        key: interface[key]
        for key in (
            "offsets_radians",
            "source_quadrature_orders",
            "maximum_jump_longitude_amplitude_V_m",
            "maximum_limit_error_by_offset_V_m",
            "maximum_field_quadrature_uncertainty_by_offset_V_m",
        )
    }
    grazing_path = root / "mage_panel_green_P256_grazing_limit_2026-10-11.json"
    grazing = read(grazing_path.stem, current_history=True) if grazing_path.exists() else None
    result["checks"]["driven_upper_grazing_limit"] = dict(status="incomplete")
    if grazing and grazing["completed"]:
        with np.load(grazing_path.with_suffix(".npz")) as saved:
            residual = saved["sampled_electric"][-1, :, :, -1] - saved["limits"][-1]
            uncertainty = (
                saved["source_uncertainty"][:, :, -1]
                + saved["limit_quadrature_uncertainty"]
                + saved["approach_uncertainty"]
            )
            np.testing.assert_array_equal(residual, grazing["residual_V_m"])
            np.testing.assert_array_equal(uncertainty, grazing["uncertainty_V_m"])
            np.testing.assert_array_equal(saved["limits"][-1, 2, 1], saved["limits"][-1, 2, 0])
        frozen = np.asarray(grazing["frozen_scale_V_m"])[:, :, :, None, :]
        fraction = (abs(residual[[0, 2]]) + uncertainty[[0, 2]]) / frozen
        precise = uncertainty[[0, 2]] / frozen
        passed = (fraction <= 0.001) & (precise <= 0.0001)
        assert bool(passed.all()) == grazing["all_listed_checks_pass"]
        result["checks"]["driven_upper_grazing_limit"] = dict(
            status="completed" if passed.all() else "failed",
            maximum_residual_plus_uncertainty_fraction=float(fraction.max()),
            maximum_uncertainty_fraction=float(precise.max()),
            passed_count=int(passed.sum()),
            measurement_count=passed.size,
            all_listed_checks_pass=bool(passed.all()),
            qualifications=grazing["qualifications"],
        )
        path = grazing_path.with_suffix(".npz")
        sources.append(
            dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
    weak_path = root / "mage_panel_green_P256_surface_modes_2026-10-11.json"
    weak = read(weak_path.stem, current_history=True) if weak_path.exists() else None
    result["checks"]["whole_sphere_lower_faraday"] = dict(status="incomplete")
    if weak and weak["completed"]:
        result["checks"]["whole_sphere_lower_faraday"] = dict(
            status="quadrature_measured_only",
            quadrature_orders=weak["quadrature_orders"],
            bands=weak["bands"],
            qualification=weak["qualification"],
        )
        frozen_path = root / "mage_frozen_surface_scales_2026-10-11.json"
        if frozen_path.exists():
            frozen = read(frozen_path.stem)
            assert frozen["completed"] and frozen["samples"] == weak["samples"]
            assert frozen["phases"] == weak["phases"]
            paths = [weak_path.with_suffix(".npz"), frozen_path.with_suffix(".npz")]
            with np.load(paths[0]) as measured, np.load(paths[1]) as original:
                sides = measured["physical_sides"]
                parent_sides = original["physical_sides"]
            source_path = root / "mage_panel_green_P256_surface_source_2026-10-12.json"
            source = read(source_path.stem, current_history=True) if source_path.exists() else None
            source_curl = None
            if source and source["completed"]:
                assert source["source_orders"] == [64, 128, 256]
                assert source["quadrature_order"] == weak["quadrature_orders"][-1]
                assert any(
                    Path(row["path"]).resolve() == weak_path.resolve()
                    and row["sha256"] == hashlib.sha256(weak_path.read_bytes()).hexdigest()
                    for row in source["sources"]
                )
                with np.load(source_path.with_suffix(".npz")) as saved:
                    source_curl = saved["volume_curl"]
                paths.append(source_path.with_suffix(".npz"))
            for path in paths:
                sources.append(
                    dict(
                        path=str(path.resolve()),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
            degrees = np.arange(6, 3073)
            bands = []
            for measured, original in zip(weak["bands"], frozen["bands"], strict=True):
                assert measured["degrees"] == original["degrees"]
                lo, hi = original["degrees"]
                selected = (lo <= degrees) & (degrees <= hi)

                def rms(values, selected=selected):
                    return np.sqrt(
                        np.sum(
                            values[..., selected, :, :, :] ** 2
                            / (2 * degrees[selected, None, None, None] + 1),
                            axis=-4,
                        )
                    )

                residual = rms(sides[-1].sum(axis=0))
                uncertainty = rms(np.diff(sides, axis=0)).max(axis=0).sum(axis=0)
                np.testing.assert_array_equal(residual, measured["residual_rms_T_s"])
                np.testing.assert_array_equal(uncertainty, measured["quadrature_uncertainty_T_s"])
                controls = dict(quadrature=uncertainty.tolist())
                if source_curl is not None:
                    source_error = rms(np.diff(source_curl, axis=0)).max(axis=0)
                    recorded = next(b for b in source["bands"] if b["degrees"] == [lo, hi])
                    np.testing.assert_array_equal(source_error, recorded["source_uncertainty_T_s"])
                    controls["electric_source"] = source_error.tolist()
                    uncertainty = uncertainty + source_error
                scale = rms(parent_sides[-1]).max(axis=(0, 2))
                scale = np.concatenate((scale, scale.max(axis=-1, keepdims=True)), axis=-1)
                np.testing.assert_array_equal(scale, original["frozen_scale_T_s"])
                fraction = (residual + uncertainty) / scale[:, None, :]
                precise = uncertainty / scale[:, None, :]
                passed = (fraction <= 0.001) & (precise <= 0.0001)
                bands.append(
                    dict(
                        degrees=[lo, hi],
                        frozen_scale_T_s=scale.tolist(),
                        residual_rms_T_s=residual.tolist(),
                        controls_T_s=controls,
                        combined_uncertainty_T_s=uncertainty.tolist(),
                        maximum_residual_plus_uncertainty_fraction=float(fraction.max()),
                        maximum_uncertainty_fraction=float(precise.max()),
                        passed_count=int(passed.sum()),
                        measurement_count=passed.size,
                        all_checks_pass_for_listed_controls=bool(passed.all()),
                    )
                )
            result["checks"]["whole_sphere_lower_faraday"].update(
                status="frozen_scale_measured_controls_completed",
                measured_controls=["quadrature"]
                + ([] if source_curl is None else ["electric_source"]),
                pending_controls=["magnetic_source_image"]
                + (["electric_source"] if source_curl is None else []),
                bands=bands,
                qualification="Original-pilot band scales and current-candidate physical sides; only the listed controls are combined. Normal-field source/image controls remain pending. Other Fourier sectors and the monopole vanish in this fixed m=6, axisymmetric-load experiment, not for general native inputs.",
            )
    system_path = root / "mage_panel_green_P256_system_2026-10-11.npz"
    with np.load(history) as original, np.load(system_path) as system:
        # Re-exporting the existing energy-coordinate convention must
        # not silently replace the trajectory used by all other gates.
        for key in original.files:
            if key != "metadata_json":
                np.testing.assert_array_equal(system[key], original[key])
    system_source = dict(
        path=str(system_path.resolve()),
        sha256=hashlib.sha256(system_path.read_bytes()).hexdigest(),
    )
    sources.append(system_source)
    restart_path = root / "mage_panel_green_P256_restart_2026-10-11.json"
    restart = read(restart_path.stem) if restart_path.exists() else None
    result["checks"]["checkpoint_restart"] = dict(
        status="incomplete",
        qualification="Experimental state/rate replay; not the ordinary workflow or a five-field observer budget.",
    )
    if restart and restart["completed"]:
        assert restart["samples"] == metadata["samples"]
        assert any(
            Path(s["path"]).resolve() == system_path.resolve()
            and s["sha256"] == system_source["sha256"]
            for s in restart["sources"]
        )
        fractions = np.array(
            [
                [r[key] for key in ("maximum_state_fraction", "maximum_rate_fraction")]
                for r in restart["checks"]
            ]
        )
        passed = fractions <= restart["replay_relative_tolerance"]
        assert bool(passed.all()) == restart["all_listed_checks_pass"]
        result["checks"]["checkpoint_restart"].update(
            status="state_and_rate_replay_completed",
            checkpoint_count=len(restart["checks"]),
            all_listed_checks_pass=bool(passed.all()),
            maximum_state_fraction=fractions[:, 0].max(axis=0).tolist(),
            maximum_rate_fraction=fractions[:, 1].max(axis=0).tolist(),
            exact_initial_array_roundtrip=restart["exact_initial_array_roundtrip"],
            magnetic_states_continuous_at_input_knots=restart[
                "magnetic_states_continuous_at_input_knots"
            ],
        )
    restart_fields_path = root / "mage_panel_green_P256_restart_fields_2026-10-11.json"
    if restart_fields_path.exists():
        fields = read(restart_fields_path.stem)
        assert fields["completed"] and fields["samples"] == metadata["samples"]
        assert any(
            Path(s["path"]).resolve() == system_path.resolve()
            and s["sha256"] == system_source["sha256"]
            for s in fields["sources"]
        )
        with np.load(restart_fields_path.with_suffix(".npz")) as saved:
            for row in fields["checks"]:
                width = row["half_width_degrees"]
                difference, error = (
                    saved[f"{width}/{name}"] for name in ("difference", "uncertainty")
                )
                scale = saved[f"{width}/frozen_scale"][..., None, None, :]
                passed = (abs(difference) + error <= 0.001 * scale) & (error <= 0.0001 * scale)
                np.testing.assert_array_equal(passed, saved[f"{width}/passed"])
                valid = np.broadcast_to(
                    saved["valid_samples"][None, None, None, :, :, None], passed.shape
                )
                assert int(valid.sum()) == row["measurement_count"]
                assert int(passed[valid].sum()) == row["passed_count"]
                assert bool(passed[valid].all()) == row["all_measurements_pass"]
        result["checks"]["checkpoint_restart"].update(
            status="state_rate_and_physical_observers_completed",
            physical_observers=fields["checks"],
            physical_observers_passed=fields["all_listed_checks_pass"],
            qualification="Experimental state/rate and five-field restart replay; not the ordinary curved workflow or spatial convergence.",
        )
    for family in ("joint", "current", "closed", "cap", "upper", "upper_finer", "combined"):
        suffix = "histories" if family in ("upper_finer", "combined") else "subspaces"
        subspace_path = root / f"mage_panel_green_P256_{family}_{suffix}_2026-10-11.json"
        subspaces = read(subspace_path.stem) if subspace_path.exists() else None
        result["checks"][f"{family}_state_refinement"] = dict(
            status="incomplete",
            exact_parent_system_export=True,
            qualification="A nested state re-solve, not convergence beyond the parent or full interface acceptance.",
        )
        if subspaces and subspaces["completed"]:
            assert subspaces["samples"] == metadata["samples"]
            assert any(
                Path(s["path"]).resolve() == system_path.resolve()
                and s["sha256"] == system_source["sha256"]
                for s in subspaces["sources"]
            )
            check = result["checks"][f"{family}_state_refinement"]
            check["levels"] = subspaces["levels"]
            if family == "upper_finer":
                replay = subspaces["cases"][0]["candidate_replay_fraction"]
                assert max(max(replay["state"]), max(replay["rate"])) < 1e-10
                check.update(
                    candidate_replay_energy_norm_fraction=replay,
                    qualification="Upper-only refinement beyond the unchanged P256 candidate; not the combined finer-parent or interface check.",
                )
            elif family == "combined":
                native = subspaces["source_metadata"]["native"]
                current_basis = DipoleCurrentBasis(
                    subspaces["current_degree"],
                    6,
                    inner_radius=native["inner_radius_m"],
                    outer_radius=native["outer_radius_m"],
                    dipole_moment=native["dipole_moment_T_m3"],
                )
                k, nj = current_basis.coefficient_count, len(current_basis.orders)
                jump_checks = []
                with np.load(subspace_path.with_suffix(".npz")) as saved:
                    nu, current_ids = saved["Pu"].shape[1], saved["current_indices"]
                    jump_operator = saved["jumps"][..., saved["inner_indices"]]
                    for level in subspaces["levels"]:
                        values = saved["_".join(map(str, level)) + "/state"]
                        gradient_jump = (jump_operator @ values[:nu].reshape(nu, -1)).reshape(
                            (2, nj, len(subspaces["samples"]), 2)
                        )
                        current = np.zeros((k + 2 * nj,) + values.shape[1:])
                        current[current_ids] = values[nu : nu + len(current_ids)]
                        jump = footprint_electric_jumps(
                            gradient_jump,
                            current[k : k + nj],
                            current[k + nj :],
                            phases=current_basis.orders,
                            grazing_orders=current_basis.orders,
                            radius_ratio=current_basis.inner_radius / current_basis.outer_radius,
                            dipole_moment=current_basis.dipole_moment,
                            conductances=[
                                subspaces["source_metadata"]["sheet_conductance_S"][name]
                                for name in ("reference", "response")
                            ],
                            contrast=subspaces["source_metadata"]["settings"][
                                "conductance_contrast"
                            ],
                            phi=np.array([0.0, 15.0]),
                        )
                        jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
                        amplitude = np.linalg.norm(jump, axis=1)
                        jump_checks.append(
                            dict(
                                levels=level,
                                jump_cos_sin_V_m=jump.tolist(),
                                maximum_amplitude_V_m=amplitude.max(axis=(0, 1)).tolist(),
                            )
                        )
                check.update(
                    assembly_checks=subspaces["checks"],
                    state_count=subspaces["state_count"],
                    footprint_jumps=jump_checks,
                    qualification="All four coordinate families refined beyond the unchanged candidate; not interface or full-model acceptance.",
                )
            else:
                check.update(
                    maximum_jump_amplitude_V_m=[
                        r["maximum_jump_amplitude_V_m"] for r in subspaces["cases"]
                    ],
                    parent_replay_energy_norm_fraction=subspaces[
                        "parent_replay_energy_norm_fraction"
                    ],
                    parent_rate_replay_fraction=subspaces["parent_rate_replay_fraction"],
                )
            observations, pending_observers = [], []
            for stem, key, precision_key in (
                (
                    f"mage_panel_green_P256_{family}_observables_2026-10-11",
                    "64",
                    "quadrature_passed",
                ),
                (
                    f"mage_panel_green_P256_{family}_Br_2026-10-11",
                    "2_5120_128",
                    "uncertainty_passed",
                ),
            ):
                path = root / (stem + ".json")
                if not path.exists():
                    pending_observers.append(stem)
                    continue
                report = read(stem)
                if not report["completed"]:
                    pending_observers.append(stem)
                    continue
                assert (
                    report["samples"] == subspaces["samples"]
                    and report["levels"] == subspaces["levels"]
                )
                history_path = subspace_path.with_suffix(".npz")
                digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
                assert any(
                    Path(s["path"]).resolve() == history_path.resolve() and s["sha256"] == digest
                    for s in report["sources"]
                )
                array_path = path.with_suffix(".npz")
                with np.load(array_path) as saved:
                    for width in (2.0, 5.0):
                        values = saved[f"{width}/{key}"]
                        error = saved[f"{width}/uncertainty"]
                        frozen = saved[f"{width}/frozen_scale"][..., None, None, :]
                        # Refinement is the third-last axis for both
                        # vector observables and the scalar Br observer.
                        increments = abs(np.diff(values, axis=-3))
                        pair_error = error[..., 1:, :, :] + error[..., :-1, :, :]
                        fractions = (increments + pair_error) / frozen
                        comparison_limit = 0.005 if family == "combined" else 0.0025
                        passed = fractions <= comparison_limit
                        precise = error <= 0.0001 * frozen
                        np.testing.assert_array_equal(
                            fractions <= 0.0025, saved[f"{width}/increment_passed"]
                        )
                        np.testing.assert_array_equal(precise, saved[f"{width}/{precision_key}"])
                        observations.append(
                            dict(
                                fields=report["fields"],
                                half_width_degrees=width,
                                comparison_limit_fraction=comparison_limit,
                                measurement_count=passed.size,
                                passed_count=int(passed.sum()),
                                maximum_increment_plus_uncertainty_fraction=float(fractions.max()),
                                maximum_observer_uncertainty_fraction=float(
                                    (error / frozen).max()
                                ),
                                all_listed_checks_pass=bool(passed.all() and precise.all()),
                            )
                        )
                        if family in ("upper_finer", "combined"):
                            # Keep the failed coarse ladder above. These
                            # use new histories with the current metric,
                            # not transferred old fine-space passes.
                            candidate_path = root / (stem.replace(family, "upper") + ".npz")
                            with np.load(candidate_path) as candidate:
                                np.testing.assert_array_equal(
                                    saved[f"{width}/frozen_scale"],
                                    candidate[f"{width}/frozen_scale"],
                                )
                                replay = (
                                    abs(
                                        values[..., 0, :, :]
                                        - candidate[f"{width}/{key}"][..., -1, :, :]
                                    )
                                    / frozen[..., 0, :, :]
                                )
                                assert replay.max() < 1e-9
                            change = (
                                abs(values[..., -1, :, :] - values[..., 0, :, :])
                                + error[..., -1, :, :]
                                + error[..., 0, :, :]
                            ) / frozen[..., 0, :, :]
                            observations[-1].update(
                                candidate_observer_replay_fraction=float(replay.max()),
                                maximum_candidate_to_finest_change_fraction=float(change.max()),
                                all_listed_checks_pass=bool(
                                    passed.all() and precise.all() and np.all(change <= 0.005)
                                ),
                            )
                sources.append(
                    dict(
                        path=str(array_path.resolve()),
                        sha256=hashlib.sha256(array_path.read_bytes()).hexdigest(),
                    )
                )
            result["checks"][f"{family}_state_refinement"].update(
                status="observers_incomplete" if pending_observers else "completed",
                observables=observations,
                pending_observers=pending_observers,
            )
    budget = read("mage_unified_volume_flux_budget_2026-10-08")["volume_acceptance"]
    volume_checks = {}
    for equation in ("faraday", "ampere", "divergence", "ideality"):
        if not volume["volume"]:
            break
        terms = np.stack([physical_sides(row)[equation] for row in volume["volume"]])
        frozen = np.asarray(budget["equations"][equation]["frozen_scale"])[:, None, :]
        residual = np.linalg.norm(terms.sum(axis=1), axis=1) / frozen
        volume_checks[equation] = dict(maximum_raw_residual_fraction=float(residual[-1].max()))
        if len(terms) == 3:
            error = np.linalg.norm(np.diff(terms, axis=0), axis=2).max(axis=0).sum(axis=0)
            uncertainty = error / frozen
            passed = (residual[-1] + uncertainty <= 0.001) & (uncertainty <= 0.0001)
            volume_checks[equation].update(
                frozen_scale=frozen[:, 0].tolist(),
                physical_sides=terms[-1].tolist(),
                derivative_uncertainty=error.tolist(),
                maximum_derivative_uncertainty_fraction=float(uncertainty.max()),
                maximum_residual_plus_uncertainty_fraction=float(
                    (residual[-1] + uncertainty).max()
                ),
                passed_count=int(passed.sum()),
                measurement_count=passed.size,
                all_checks_pass_for_listed_controls=bool(passed.all()),
            )
    result["checks"]["volume"] = dict(
        status="derivative_checks_completed" if volume["completed"] else "incomplete",
        completed_steps=[r["derivative_step"] for r in volume["volume"]],
        equations=volume_checks,
        qualification="Other source, image, ribbon and potential controls must be evaluated on this history.",
    )
    anchor_path = root / "mage_panel_green_P256_volume_anchor_2026-10-11.json"
    if volume["completed"] and anchor_path.exists():
        anchor = read(anchor_path.stem, current_history=True)
        assert anchor["volume"] == [volume["volume"][-1]]
        controls = {
            "derivative_step": {
                name: np.asarray(check["derivative_uncertainty"])
                for name, check in volume_checks.items()
            }
        }
        pending = []
        for name in ("potential", "newton"):
            path = root / f"mage_panel_green_P256_volume_{name}_2026-10-11.json"
            report = read(path.stem, current_history=True) if path.exists() else None
            if report is None or not report["completed"]:
                pending.append(name)
                continue
            anchor_hash = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
            assert any(
                Path(s["path"]).resolve() == anchor_path.resolve() and s["sha256"] == anchor_hash
                for s in report["sources"]
            )
            assert len(report["differences_from_reference"]) == 3
            # Work with the saved signed changes directly: tiny terms
            # must not disappear when added to a much larger reference.
            changes = [
                physical_sides(
                    dict(
                        difference,
                        ampere_source_T_per_s_m=np.zeros_like(
                            anchor["volume"][0]["ampere_source_T_per_s_m"]
                        ),
                    )
                )
                for difference in report["differences_from_reference"]
            ]
            controls[name] = {
                equation: np.linalg.norm(
                    np.diff(np.stack([row[equation] for row in changes]), axis=0), axis=2
                )
                .max(axis=0)
                .sum(axis=0)
                for equation in volume_checks
            }
        for name, key, levels in (
            ("surface", "surface_order", (80, 120)),
            ("image", "image_order", (32, 48)),
            ("remote", "image_degree", (32, 48)),
            ("ribbon", "ribbon_order_per_interval", (8, 12)),
            ("flux", "flux_order", (24, 32)),
        ):
            paths = [
                root / f"mage_panel_green_P256_volume_{name}{q}_2026-10-11.json" for q in levels
            ]
            reports = [read(p.stem, current_history=True) if p.exists() else None for p in paths]
            if any(r is None or not r["completed"] for r in reports):
                pending.append(name)
                continue
            for level, report in zip(levels, reports, strict=True):
                for fixed in (
                    "sources",
                    "states",
                    "samples",
                    "lift_degree",
                    "state_upper_degree",
                    "quadratic_cusp",
                    "current_source_order",
                    "newton_relative_tolerance",
                    "continuation_degree",
                    "upper_trace_continuation_degree",
                ):
                    assert report[fixed] == anchor[fixed], (name, fixed)
                configs = [
                    dict(r["volume_reconstruction"], **r["volume_reconstruction"]["current_field"])
                    for r in (report, anchor)
                ]
                for config in configs:
                    config.pop("current_field")
                    config.pop("maximum_free_field_quadrature_estimate_T_s")
                actual_config, expected_config = configs
                # Keep all physical/evaluation settings apart from
                # the single varied control identical.
                assert actual_config.pop(key) == level
                expected_config.pop(key)
                assert actual_config == expected_config, name
                assert len(report["volume"]) == 1
                for fixed in (
                    "derivative_step",
                    "theta_deg",
                    "phi_deg",
                    "radii_m",
                    "ampere_source_T_per_s_m",
                ):
                    assert report["volume"][0][fixed] == anchor["volume"][0][fixed]
            rows = [physical_sides(r["volume"][0]) for r in [*reports, anchor]]
            controls[name] = {
                equation: np.linalg.norm(
                    np.diff(np.stack([row[equation] for row in rows]), axis=0), axis=2
                )
                .max(axis=0)
                .sum(axis=0)
                for equation in volume_checks
            }
        combined = {}
        final_sides = physical_sides(anchor["volume"][0])
        for equation in volume_checks:
            scale = np.asarray(budget["equations"][equation]["frozen_scale"])[:, None, :]
            residual = np.linalg.norm(final_sides[equation].sum(axis=0), axis=0) / scale
            uncertainty = sum(c[equation] for c in controls.values()) / scale
            passed = (residual + uncertainty <= 0.001) & (uncertainty <= 0.0001)
            combined[equation] = dict(
                residual_fraction=residual.tolist(),
                estimated_uncertainty_fraction=uncertainty.tolist(),
                maximum_uncertainty_fraction=float(uncertainty.max()),
                maximum_residual_plus_uncertainty_fraction=float((residual + uncertainty).max()),
                passed_count=int(passed.sum()),
                measurement_count=passed.size,
                all_checks_pass_for_listed_controls=bool(passed.all()),
            )
        result["checks"]["volume"].update(
            status="measured_controls_only" if pending else "listed_controls_completed",
            measured_controls=list(controls),
            pending_controls=pending,
            combined_equations=combined,
            qualification="Only the named controls at the fixed volume probes; missing controls are not zero uncertainty, and interfaces are separate.",
        )
    work = read("mage_panel_green_P256_work_2026-10-11", current_history=True)
    result["checks"]["energy_work"] = dict(
        status="integrals_completed" if work["completed"] else "incomplete",
        completed_boundary_rules=len(work["boundary"]),
        completed_potential_rules=len(work["potential"]),
        completed_current_rules=len(work["current"]),
        qualification="Direct field integration, not just the evolution matrix's algebraic identity; final uncertainty budget still required.",
    )
    if work["completed"]:
        pilot = read("mage_steady64_history_work_2026-10-03")
        scale = np.asarray(pilot["balance"]["frozen_scales_W"])
        residual = np.asarray(work["balance"]["residual_W"])
        result["checks"]["energy_work"]["maximum_raw_residual_fraction"] = (
            abs(residual).max(axis=0) / scale
        ).tolist()
        result["checks"]["energy_work"]["six_control_budget"] = energy_work_budget(work, scale)
    current_path = root / "mage_panel_green_P256_current_Q24_Q32_2026-10-11.json"
    current = read(current_path.stem, current_history=True) if current_path.exists() else None
    result["checks"]["separator_connections"] = dict(
        status=(
            "no_checkpoint_yet"
            if current is None
            else "integrals_completed"
            if current["completed"]
            else "incomplete"
        ),
        completed_current_rules=[]
        if current is None
        else [r["ribbon_order"] for r in current["checks"]],
        families=["north_cap", "south_cap", "closed_north_to_south"],
        qualification="Two phases of each family at offset 0.0001; other offsets, independent current controls and uncertainty combination remain.",
    )
    if current and current["completed"]:
        # Refine the separate current and potential contributions on
        # this same trajectory; no old residual or uncertainty enters.
        def connection_components(values, theta):
            values = np.asarray(values)
            values = np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)
            return dipole_electric_components(values, theta)

        theta = np.asarray(current["theta_deg"])[1]
        potential_reports = [
            read(f"mage_panel_green_P256_potential_Q{order}_2026-10-11", current_history=True)
            for order in (96, 128, 192)
        ]
        for replay in potential_reports:
            assert replay["completed"]
            for key in ("samples", "theta_deg", "phi_deg", "closed", "separator_offsets"):
                assert replay[key] == current[key]
            for key in ("transported_V_m", "required_V_m"):
                assert replay["electric_endpoints"][key] == current[key]
        potential_terms = np.stack(
            [
                connection_components(r["ribbon_potential"]["inductive_V_m"], theta)
                for r in potential_reports
            ]
        )
        current_terms = np.stack(
            [connection_components(r["current_inductive_V_m"], theta) for r in current["checks"]]
        )
        measured_residual = (
            connection_components(current["transported_V_m"], theta)
            + current_terms[-1]
            + potential_terms[-1]
            - connection_components(current["required_V_m"], theta)
        )
        pilot = read("mage_observables_prepared_2026-10-07")
        row = [r for r in pilot["checks"] if r["half_width_degrees"] == 2][-1]
        path = root / "mage_observables_prepared_2026-10-07.npz"
        with np.load(path) as saved:
            sheet_scale = saved["2.0/phase_scale"][2:4, :2][
                :, :, [row["phases"].index(m) for m in (6, -6)]
            ]
        sources.append(
            dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
        theta0, theta1 = np.deg2rad(current["theta_deg"])
        radius = np.asarray(potential_reports[-1]["radii_m"])
        ratio = (radius[0] / radius[1]) ** 1.5
        factors = np.stack(
            (
                ratio * np.hypot(2 * np.cos(theta1), np.sin(theta1)) / (2 * abs(np.cos(theta0))),
                ratio,
            )
        ).reshape(2, 3, 1, 2)
        frozen = (sheet_scale[:, [0, 1, 1], None] * factors[..., None]).reshape(2, 6, 3)[
            :, :, None
        ]
        control_paths = {"potential_ribbon": (potential_terms, [96, 128, 192])}
        extra_path = root / "mage_panel_green_P256_current_Q16_2026-10-11.json"
        extra = read(extra_path.stem, current_history=True) if extra_path.exists() else None
        source_reports = []
        for order in (64, 96):
            path = root / f"mage_panel_green_P256_current_F{order}_Q32_2026-10-11.json"
            source_reports.append(read(path.stem, current_history=True) if path.exists() else None)
        for other, varied in [(extra, "ribbon"), *[(r, "flux_order") for r in source_reports]]:
            if not other or not other["completed"]:
                continue
            for key in (
                "samples",
                "states",
                "theta_deg",
                "phi_deg",
                "closed",
                "flux_labels",
                "separator_offsets",
                "theta_intervals",
                "surface_order",
                "image_order",
                "image_degree",
                "required_V_m",
                "transported_V_m",
                "potential_inductive_V_m",
            ):
                assert other[key] == current[key], key
            if varied == "ribbon":
                assert other["flux_order"] == current["flux_order"] == 128
                assert [r["ribbon_order"] for r in other["checks"]] == [16]
            else:
                assert [r["ribbon_order"] for r in other["checks"]] == [32]
        if extra and extra["completed"]:
            control_paths["current_ribbon"] = (
                np.concatenate(
                    (
                        [
                            connection_components(
                                extra["checks"][0]["current_inductive_V_m"], theta
                            )
                        ],
                        current_terms,
                    )
                ),
                [16, 24, 32],
            )
        if all(r and r["completed"] for r in source_reports):
            assert [r["flux_order"] for r in source_reports] == [64, 96]
            control_paths["current_source"] = (
                np.stack(
                    [
                        connection_components(r["checks"][0]["current_inductive_V_m"], theta)
                        for r in source_reports
                    ]
                    + [current_terms[-1]]
                ),
                [64, 96, 128],
            )
        controls, uncertainty = [], np.zeros_like(measured_residual)
        for name, (values, levels) in control_paths.items():
            error = abs(np.diff(values, axis=0)).max(axis=0)
            uncertainty += error
            controls.append(dict(control=name, levels=levels, uncertainty_V_m=error.tolist()))
        passed = (abs(measured_residual[:2]) + uncertainty[:2] <= 0.001 * frozen) & (
            uncertainty[:2] <= 0.0001 * frozen
        )
        result["checks"]["separator_connections"].update(
            status="measured_controls_only",
            controls=controls,
            pending_controls=[
                name for name in ("current_ribbon", "current_source") if name not in control_paths
            ],
            frozen_scale_V_m=frozen[:, :, 0].tolist(),
            residual_V_m=measured_residual.tolist(),
            uncertainty_V_m=uncertainty.tolist(),
            maximum_residual_plus_uncertainty_fraction_by_family=(
                ((abs(measured_residual[:2]) + uncertainty[:2]) / frozen)
                .reshape(2, 3, 2, len(metadata["samples"]), 3)
                .max(axis=(0, 2, 3, 4))
                .tolist()
            ),
            passed_count=int(passed.sum()),
            measurement_count=passed.size,
            all_checks_pass_for_listed_controls=bool(passed.all()),
            qualification="Only named completed three-level controls are combined. Surface/image controls, state refinement and the separator limit remain separate.",
        )
        # Keep the failed coarse budget above. Refine only its northern
        # probes, with matching source controls at the Q48 anchor.
        north_reports = []
        for order in (64, 96, 128):
            suffix = "Q48" if order == 128 else f"F{order}_Q48"
            path = root / f"mage_panel_green_P256_north_current_{suffix}_2026-10-11.json"
            north_reports.append(read(path.stem, current_history=True) if path.exists() else None)
        result["checks"]["north_connection_refinement"] = dict(
            status="incomplete",
            completed_source_orders=[
                order
                for order, r in zip((64, 96, 128), north_reports, strict=True)
                if r and r["completed"]
            ],
            qualification="Northern probes only; no replacement of the remaining source/image or interface checks.",
        )
        if all(r and r["completed"] for r in north_reports):
            for order, r in zip((64, 96, 128), north_reports, strict=True):
                assert r["flux_order"] == order
                assert [v["ribbon_order"] for v in r["checks"]] == [48]
                for key in (
                    "states",
                    "samples",
                    "separator_offsets",
                    "theta_intervals",
                    "surface_order",
                    "image_order",
                    "image_degree",
                ):
                    assert r[key] == current[key], key
                for key in (
                    "theta_deg",
                    "required_V_m",
                    "transported_V_m",
                    "potential_inductive_V_m",
                ):
                    np.testing.assert_array_equal(r[key], np.asarray(current[key])[:, :2])
                for key in ("phi_deg", "closed", "flux_labels"):
                    np.testing.assert_array_equal(r[key], np.asarray(current[key])[:2])
            source_terms = np.stack(
                [
                    connection_components(r["checks"][0]["current_inductive_V_m"], theta[:2])
                    for r in north_reports
                ]
            )
            paths = (
                (
                    "current_ribbon",
                    [24, 32, 48],
                    np.concatenate((current_terms[:, :, :2], source_terms[-1:])),
                ),
                ("current_source", [64, 96, 128], source_terms),
                ("potential_ribbon", [96, 128, 192], potential_terms[:, :, :2]),
            )
            north_residual = measured_residual[:, :2] + source_terms[-1] - current_terms[-1, :, :2]
            north_error = np.zeros_like(north_residual)
            north_controls = []
            for control, levels, values in paths:
                increments = np.diff(values, axis=0)
                error = abs(increments).max(axis=0)
                north_error += error
                north_controls.append(
                    dict(
                        control=control,
                        levels=levels,
                        signed_increments_V_m=increments.tolist(),
                        uncertainty_V_m=error.tolist(),
                    )
                )
            scale = frozen[:, :2]
            north_passed = (abs(north_residual[:2]) + north_error[:2] <= 0.001 * scale) & (
                north_error[:2] <= 0.0001 * scale
            )
            result["checks"]["north_connection_refinement"].update(
                status="measured_controls_only",
                current_ribbon_order=48,
                controls=north_controls,
                residual_V_m=north_residual.tolist(),
                uncertainty_V_m=north_error.tolist(),
                frozen_scale_V_m=scale[:, :, 0].tolist(),
                passed_count=int(north_passed.sum()),
                measurement_count=north_passed.size,
                all_checks_pass_for_listed_controls=bool(north_passed.all()),
                maximum_uncertainty_fraction=float((north_error[:2] / scale).max()),
                maximum_residual_plus_uncertainty_fraction=float(
                    ((abs(north_residual[:2]) + north_error[:2]) / scale).max()
                ),
            )
    lower_path = root / "mage_panel_green_P256_lower_flux_2026-10-11.json"
    lower = read(lower_path.stem, current_history=True) if lower_path.exists() else None
    lower_check = dict(
        status="no_checkpoint_yet"
        if lower is None
        else "integrals_completed"
        if lower["completed"]
        else "incomplete",
        completed_rules=0 if lower is None else len(lower["checks"]),
        budgets=[],
    )
    if lower and lower["completed"]:
        old_budgets = read("mage_lifted_quadratic_summary_2026-10-08")["lower_flux_budgets"]
        for old_budget in old_budgets:
            width = old_budget["half_width_degrees"]
            rows = [r for r in lower["checks"] if r["half_width_degrees"] == width]
            final = next(
                r for r in rows if r["normal_degree"] == 5120 and r["electric_order"] == 256
            )
            error = np.zeros((4, len(metadata["samples"]), 3))
            for path in (
                sorted(
                    [r for r in rows if r["normal_degree"] == 5120],
                    key=lambda r: r["electric_order"],
                ),
                sorted(
                    [r for r in rows if r["electric_order"] == 256],
                    key=lambda r: r["normal_degree"],
                ),
            ):
                assert len(path) == 3 and path[-1] == final
                terms = np.array([[r[k] for k in ("normal_T_s", "curl_T_s")] for r in path])
                terms = np.concatenate((terms, terms[..., 1:] - terms[..., :1]), axis=-1)
                error += abs(np.diff(terms, axis=0)).max(axis=0).sum(axis=0)
            residual = terms[-1].sum(axis=0)
            np.testing.assert_allclose(
                residual[..., :2], final["residual_T_s"], rtol=1e-6, atol=1e-25
            )
            scale = np.asarray(old_budget["frozen_scales_T_s"])[:, None]
            passed = (abs(residual) + error <= 0.001 * scale) & (error <= 0.0001 * scale)
            lower_check["budgets"].append(
                dict(
                    half_width_degrees=width,
                    controls=["electric_quadrature", "normal_field_degree"],
                    maximum_residual_plus_uncertainty_fraction=float(
                        ((abs(residual) + error) / scale).max()
                    ),
                    maximum_uncertainty_fraction=float((error / scale).max()),
                    passed_count=int(passed.sum()),
                    measurement_count=passed.size,
                    all_checks_pass_for_listed_controls=bool(passed.all()),
                    qualification="Finite-area normal Faraday only; not all sheet observables or interface acceptance.",
                )
            )
    result["checks"]["lower_flux"] = lower_check
    potential_paths = [
        root / f"mage_panel_green_P256_limits_potential_Q{order}_2026-10-11.json"
        for order in (96, 128, 192)
    ]
    limit_check = dict(
        status="incomplete",
        qualification="Closed-line endpoint approach for the southern interior separator. Potential and current contributions require independent controls; a finite-offset residual alone is not a separator-limit pass.",
    )
    if all(path.exists() for path in potential_paths):
        potential_reports = [read(path.stem, current_history=True) for path in potential_paths]
        if all(report["completed"] for report in potential_reports):
            reference = potential_reports[-1]
            for report in potential_reports[:-1]:
                for key in (
                    "theta_deg",
                    "phi_deg",
                    "ribbon_flux_labels",
                    "closed",
                    "separator_offsets",
                    "electric_endpoints",
                ):
                    assert report[key] == reference[key]
            keep = np.flatnonzero(reference["closed"])
            potential = np.stack(
                [
                    np.asarray(r["ribbon_potential"]["inductive_V_m"])[:, keep]
                    for r in potential_reports
                ]
            )
            potential = np.concatenate(
                (potential, potential[..., 1:] - potential[..., :1]), axis=-1
            )
            potential_error = abs(np.diff(potential, axis=0)).max(axis=0)
            limit_check.update(
                status="potential_control_completed",
                separator_offsets=reference["separator_offsets"],
                phi_deg=np.asarray(reference["phi_deg"])[keep].tolist(),
                theta_deg=np.asarray(reference["theta_deg"])[:, keep].tolist(),
                potential_ribbon_orders=[96, 128, 192],
                potential_uncertainty_V_m=potential_error.tolist(),
            )
            current_path = root / "mage_panel_green_P256_closed_limits_current_2026-10-11.json"
            current = (
                read(current_path.stem, current_history=True) if current_path.exists() else None
            )
            limit_check["current_ribbon_status"] = (
                "no_checkpoint_yet"
                if current is None
                else "completed"
                if current["completed"]
                else "incomplete"
            )
            if current and current["checks"]:
                assert current["theta_deg"] == limit_check["theta_deg"]
                assert current["phi_deg"] == limit_check["phi_deg"]
                assert all(current["closed"])
                assert current["separator_offsets"] == limit_check["separator_offsets"]
                for key in ("transported_V_m", "required_V_m"):
                    np.testing.assert_array_equal(
                        current[key], np.asarray(reference["electric_endpoints"][key])[:, keep]
                    )
                terms = np.array([row["current_inductive_V_m"] for row in current["checks"]])
                terms = np.concatenate((terms, terms[..., 1:] - terms[..., :1]), axis=-1)
                boundary = np.asarray(current["transported_V_m"]) - current["required_V_m"]
                boundary = np.concatenate(
                    (boundary, boundary[..., 1:] - boundary[..., :1]), axis=-1
                )
                defect = boundary + potential[-1] + terms[-1]
                limit_check.update(
                    completed_current_ribbon_orders=[
                        row["ribbon_order"] for row in current["checks"]
                    ],
                    closed_endpoint_defect_V_m=defect.tolist(),
                    maximum_phi_defect_by_offset_state_V_m=np.linalg.norm(
                        defect[2].reshape(
                            len(reference["separator_offsets"]), 2, len(metadata["samples"]), 3
                        ),
                        axis=1,
                    )
                    .max(axis=1)
                    .tolist(),
                )
                if len(current["checks"]) == 3:
                    limit_check["current_ribbon_uncertainty_V_m"] = (
                        abs(np.diff(terms, axis=0)).max(axis=0).tolist()
                    )
                limit_check["pending_controls"] = [
                    "current_source_surface_image",
                    "magnetic_potential_sources",
                    "distance_to_separator_limit",
                ]
    result["checks"]["closed_separator_limit"] = limit_check
    direct_path = root / "mage_panel_green_P256_direct_layer_energy_2026-10-11.json"
    direct = read(direct_path.stem, current_history=True) if direct_path.exists() else None
    result["checks"]["direct_source_energy"] = dict(
        status="integrals_completed" if direct and direct["completed"] else "incomplete",
        completed_rules=0 if direct is None else len(direct["checks"]),
        qualification="The untruncated source-layer field on the improved history; pending rules and source/orthogonality controls remain explicit.",
    )
    if direct and direct["checks"] and work["completed"]:
        finite = next(
            r
            for r in work["current"]
            if (r["field_degree"], r["angular_order"], r["radial_order"]) == (512, 256, 12)
        )
        scale = np.asarray(
            result["checks"]["energy_work"]["six_control_budget"]["frozen_scales_W"]
        )
        comparisons = []
        powers = {}
        with np.load(direct_path.with_suffix(".npz")) as saved:
            np.testing.assert_array_equal(saved["current_indices"], indices)
            for rule in direct["checks"]:
                key = f"A{rule['angular_order']}_R{rule['radial_order']}/energy_matrix"
                # A saved geometric Gram acts on this candidate's own
                # states/rates, not an older trajectory's power values.
                power = np.einsum(
                    "isr,ij,jsr->sr",
                    states[U : U + J],
                    saved[key],
                    rates[U : U + J],
                    optimize=True,
                )
                np.testing.assert_allclose(power, rule["rate_W"], rtol=1e-11, atol=1e-16)
                powers[rule["angular_order"], rule["radial_order"]] = np.concatenate(
                    (power, power[:, 1:] - power[:, :1]), axis=-1
                )
                difference = power - np.asarray(finite["rate_W"])
                difference = np.concatenate(
                    (difference, difference[:, 1:] - difference[:, :1]), axis=-1
                )
                comparisons.append(
                    dict(
                        angular_order=rule["angular_order"],
                        radial_order=rule["radial_order"],
                        difference_from_finite_current_power_W=difference.tolist(),
                        maximum_difference_fraction=(abs(difference).max(axis=0) / scale).tolist(),
                    )
                )
        result["checks"]["direct_source_energy"]["same_candidate_current_power_comparisons"] = (
            comparisons
        )
        controls = {}
        for name, rules in (
            ("angular", [(24, 8), (32, 8), (40, 8)]),
            ("radial", [(40, 4), (40, 6), (40, 8)]),
        ):
            if all(rule in powers for rule in rules):
                uncertainty = abs(np.diff([powers[rule] for rule in rules], axis=0)).max(axis=0)
                controls[name] = dict(
                    status="measured_control_only",
                    rules=rules,
                    uncertainty_W=uncertainty.tolist(),
                    maximum_uncertainty_fraction=(uncertainty.max(axis=0) / scale).tolist(),
                )
            else:
                controls[name] = dict(status="incomplete", rules=rules)
        result["checks"]["direct_source_energy"]["quadrature_controls"] = controls
    result["remaining"] = [
        "Complete the pending volume source, surface, image and ribbon controls; derivative, potential cutoff and Newton controls are recorded above.",
        "Complete the same-candidate whole-sphere weak-Faraday source/image budget; original-pilot band scales and the three-level quadrature budget are recorded above.",
        "Finish the interior separator qualification, including the southern closed-endpoint contribution; a decreasing footprint jump alone is not the whole interface check.",
        "Complete Green/source/projection controls and the direct-source energy comparison; the six finite-field work controls are complete.",
        "Consolidate the completed same-candidate acceptance record and full provenance; preserve failed diagnostics.",
    ]
    if result["checks"]["driven_upper_grazing_limit"]["status"] != "completed":
        result["remaining"].append("Qualify the total driven upper field's grazing limits.")
    combined = result["checks"]["combined_state_refinement"]
    if combined["status"] != "completed" or not all(
        row["all_listed_checks_pass"] for row in combined.get("observables", [])
    ):
        result["remaining"].append(
            "Qualify the combined finer history's complete Br/K/E comparison at the fixed budgets."
        )
    result["outside_this_pilot"] = [
        "Other loads/sectors, general IGRF geometry and the ordinary curved Simulation release.",
        "Physical timescale validity and a continuum reconstruction theorem through singular interfaces.",
    ]
    sources.append(
        dict(
            path=str(Path(__file__).resolve()),
            sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
    )
    result["sources"] = sources
    output = root / "mage_panel_green_validation_2026-10-11.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    for key, value in result["checks"].items():
        print(key, {k: v for k, v in value.items() if k == "status" or k.startswith("maximum")})


if __name__ == "__main__":
    main()
