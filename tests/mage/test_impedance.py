"""Synthetic inputs for the native full-impedance experiment."""

import json

import numpy as np
import pytest
import scripts.tools.check_mage_reconstruction as reconstruction
from kompe import SHBasis, SphericalGrid, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context
from scipy.integrate import quad
from scipy.linalg import expm
from scripts.tools.check_dipole_gap import boundary_quadrature
from scripts.tools.check_gap_reconstruction import main as build_green_table
from scripts.tools.check_grazing_current import grazing_volume_current_operator
from scripts.tools.check_mage_impedance import (
    field_history_report,
    fit_reference,
    input_cadence_report,
    interface_regions,
    normal_trace_attribution,
    reference_fields,
    run_case,
)
from scripts.tools.check_mage_reconstruction import main as replay_reconstruction

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.workflows.mage.gap import evolve_gap_history


@pytest.fixture(autouse=True)
def cpu_diagnostic(backend):
    """Test the CPU diagnostic once; operators have backend tests."""
    if backend != "numpy":
        pytest.skip("The native convergence diagnostic runs on the CPU.")
    with backend_context("numpy"):
        yield


def analytic_reference(grid, radius):
    """Differentiate low-degree fields independently of SH operators."""
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    s, x = np.sin(theta), np.cos(theta)
    phase = np.cos(2 * phi) + 0.4 * np.sin(2 * phi)
    potential = s**2 * x**2 * phase + 0.3 * s * x**3 * np.sin(phi)
    potential += 0.2 * s * x**2 * np.cos(phi)
    theta_derivative = 2 * s * x * (x**2 - s**2) * phase
    theta_derivative += 0.3 * (x**4 - 3 * s**2 * x**2) * np.sin(phi)
    theta_derivative += 0.2 * (x**3 - 2 * s**2 * x) * np.cos(phi)
    phi_derivative = s * x**2 * (-2 * np.sin(2 * phi) + 0.8 * np.cos(2 * phi))
    phi_derivative += 0.3 * x**3 * np.cos(phi) - 0.2 * x**2 * np.sin(phi)
    electric = -np.stack((np.zeros_like(s), theta_derivative, phi_derivative)) / radius

    # B_t = grad_Omega U + rhat x grad_Omega V, with independent
    # curl-free/divergence-free parts and both highest longitude phases.
    grad_u = np.stack(
        (
            x * np.cos(phi) - 0.3 * s + 0.4 * s * x * np.sin(2 * phi),
            -np.sin(phi) + 0.4 * s * np.cos(2 * phi),
        )
    )
    grad_v = np.stack(
        (
            0.7 * x * np.sin(phi) + 0.6 * s * x * np.cos(2 * phi),
            0.7 * np.cos(phi) - 0.6 * s * np.sin(2 * phi),
        )
    )
    tangent = grad_u + np.stack((-grad_v[1], grad_v[0]))
    magnetic = np.concatenate((np.zeros((1, grid.size)), tangent))
    amplitudes = np.array([0.8, 1.1, -0.5])
    return (
        1e3 * potential[:, None] * amplitudes,
        1e3 * electric[..., None] * amplitudes,
        1e-9 * magnetic[..., None] * amplitudes,
    )


@pytest.fixture
def fitted_reference():
    """Fit exact fields on nonorthogonal native-like quadrature."""
    theta, phi = np.meshgrid(np.linspace(7, 173, 17), 11 + np.arange(19) * 360 / 19)
    weights = np.sin(np.deg2rad(theta)) * (
        1 + 0.15 * np.sin(np.deg2rad(phi)) + 0.1 * np.cos(np.deg2rad(theta))
    )
    weights *= 4 * np.pi / np.sum(weights)
    grid = SphericalGrid(theta=theta, phi=phi, area_weights=weights)
    basis, radius = SHBasis(4, 2), 9.5e6
    potential, _, magnetic = analytic_reference(grid, radius)
    gauge = np.array([700.0, -2300.0, 800.0])
    reference = fit_reference(basis, grid, potential + gauge, {"linear": magnetic})
    return reference, grid, radius, potential, magnetic


@pytest.mark.parametrize(
    (
        "trace_space",
        "footprint_continuity",
        "current_degree",
        "grazing_current",
        "boundary_refinement",
        "spatial_conductance",
        "model_order",
    ),
    [
        ("footprint", False, None, False, False, False, 1),
        ("regional", False, None, False, False, False, 1),
        ("regional", True, 0, False, False, False, 1),
        ("regional", False, None, True, False, False, 1),
        ("regional", True, 0, True, False, False, 1),
        ("regional", True, 0, True, True, False, 1),
        ("regional", False, 0, True, True, False, 1),
        ("regional", False, 0, True, True, False, 3),
        ("regional", False, 0, True, True, True, 1),
        ("regional", False, 0, True, True, True, 3),
    ],
)
def test_continuous_reconstruction_replays_fixed_input_and_native_knots(
    fitted_reference,
    tmp_path,
    monkeypatch,
    trace_space,
    footprint_continuity,
    current_degree,
    grazing_current,
    boundary_refinement,
    spatial_conductance,
    model_order,
):
    """Exercise the saved-table workflow, not physical convergence.

    Select m<=1 or resolve through m<=3 from a stored m<=2 input,
    without refitting. Irregular input knots remain exact, and
    independent adaptive integration must reproduce the exponential
    history in physical energy norm. The m<=3 case also exercises the
    independent upper-equatorial potential tails and their energy.
    """
    reference, _, R, _, _ = fitted_reference
    a, M = 6.5e6, -8e15
    check_ribbons = reconstruction.impedance_ribbon_residuals

    def check_mixed_boundary_batch(gap, state, rate, **kwargs):
        """Physical traces must not depend on the sampling batch."""
        points = SphericalGrid(theta=[20, 37, 80, 143, 160], phi=[17, 51, 93, 141, 209])
        radii = np.array([a, R, (a + R) / 2, R, a])
        batched = gap.field_operator(points, radii).to_array()
        separate = np.concatenate(
            [
                gap.field_operator(
                    SphericalGrid(theta=points.theta[i], phi=points.phi[i]), radius
                ).to_array()
                for i, radius in enumerate(radii)
            ],
            axis=1,
        )
        np.testing.assert_allclose(batched, separate, rtol=1e-11, atol=2e-12)
        if model_order > reference["basis"].max_order:
            _, gradient, _ = reconstruction.equatorial_potential_traces(
                SHBasis(16, model_order), 4, outer_radius=R, energy_degree=96
            )
            # v=V(R)/R: its physical upper tangential B is -grad(v),
            # including the untruncated tail, not the SH continuation.
            upper = SphericalGrid(theta=points.theta[radii == R], phi=points.phi[radii == R])
            exact = gradient(upper)
            np.testing.assert_allclose(
                batched[1:, radii == R, -exact.shape[-1] :], -exact, rtol=2e-11, atol=2e-12
            )
        return check_ribbons(gap, state, rate, **kwargs)

    monkeypatch.setattr(reconstruction, "impedance_ribbon_residuals", check_mixed_boundary_batch)
    prefix, table, output = (tmp_path / name for name in ("input", "green.npz", "response"))
    native = {
        "inner_radius_m": a,
        "outer_radius_m": R,
        "dipole_moment_T_m3": M,
        "load_mass_density_kg_m3": 1e-18,
        "boris_speed_m_s": 1e6,
        "time_seconds": [0.0, 1.3, 3.0],
    }
    prefix.with_suffix(".json").write_text(
        json.dumps(
            {
                "native": native,
                "input_degree": 4,
                "input_order": 2,
                "assumptions": {
                    "source": "synthetic analytic fields",
                    "sheet": "An earlier experiment's load, not the replay load",
                    "reference_interior": "An earlier experiment's solution",
                },
            }
        )
    )
    np.savez(
        prefix.with_suffix(".npz"),
        **{
            "input/time_seconds": native["time_seconds"],
            "input/voltage_coefficients": reference["voltage"],
            "input/tangential_magnetic_coefficients/linear": reference["magnetic"]["linear"],
        },
    )
    build_green_table(
        [
            "--inner-radius",
            str(a),
            "--outer-radius",
            str(R),
            f"--dipole-moment={M}",
            "--degree",
            "8",
            "--max-order",
            str(model_order),
            "--current-degree",
            "1",
            "--panels",
            "8",
            "--green-order",
            "24",
            "--source-order",
            "24",
            "--output",
            str(table),
        ]
    )
    boundary = tmp_path / "boundary.npz"
    if boundary_refinement:
        build_green_table(
            [
                "--inner-radius",
                str(a),
                "--outer-radius",
                str(R),
                f"--dipole-moment={M}",
                "--degree",
                "16",
                "--max-order",
                str(model_order),
                "--current-degree",
                "1",
                "--green-order",
                "24",
                "--source-order",
                "32",
                "--boundary-only",
                "--output",
                str(boundary),
            ]
        )
    replay_options = (
        [
            str(prefix),
            "--table",
            str(table),
            "--output",
            str(output),
            "--continuation",
            "16",
            "--inner-degree",
            "4",
            "--trace-space",
            trace_space,
            "--trace-quadrature",
            "192",
            "--outer-degree",
            "4",
            "--energy-degree",
            "96",
            "--energy-panels",
            "4",
            "--energy-angular",
            "24",
            "--energy-radial",
            "6",
            "--boundary-order",
            "24",
            "--ribbon-order",
            "6",
            "--trace-order",
            "12",
            "--derivative-step",
            "5e-5",
        ]
        + (["--enforce-footprint-continuity"] if footprint_continuity else [])
        + (["--current-degree", str(current_degree)] if current_degree is not None else [])
        + (["--grazing-order", str(model_order)] if grazing_current else [])
        + (
            [
                "--boundary-table",
                str(boundary),
                "--boundary-singularities",
                "--cap-degree",
                "2",
                "--trace-energy-order",
                "64",
                "--ribbon-theta-intervals",
                "32",
            ]
            if boundary_refinement
            else []
        )
        + (
            ["--pedersen-scale", "1.4", "--hall-scale", "0.8"]
            if boundary_refinement and not footprint_continuity
            else []
        )
        + (
            ["--conductance-contrast", "0.4", "0.3", "--longitude-points", "24"]
            if spatial_conductance
            else []
        )
        + (
            [
                "--interior-faraday",
                "--inner-normal-tolerance",
                "1e-8",
                "--outer-trace-space",
                "equatorial",
                "--upper-faraday-tests",
                "12",
                "48",
            ]
            if model_order > reference["basis"].max_order
            else []
        )
    )
    if spatial_conductance:
        replay_options += ["--input-cadence-strides", "2"]
    report = replay_reconstruction(replay_options)
    if model_order > reference["basis"].max_order:
        # Resolution studies can save their history before expensive
        # local checks, but that checkpoint is not a completed audit.
        prepared = tmp_path / "assembled-only"
        options = replay_options.copy() + ["--assembly-only"]
        options[options.index("--output") + 1] = str(prepared)
        partial = replay_reconstruction(options)
        assert not partial["cases"]
        assert not prepared.with_suffix(".json").exists()
        assert not prepared.with_suffix(".npz").exists()
        with np.load(prepared.with_name(prepared.name + "-assembly.npz")) as checkpoint:
            assert checkpoint["4/response"].shape[1] == 5
        # Identical array shapes must not silently reinterpret an
        # older current-coordinate convention at the file boundary.
        foreign = tmp_path / "foreign-coordinates.npz"
        with np.load(table) as original:
            fields = dict(original)
        fields["current_coordinates"] = "incompatible-coordinates"
        np.savez(foreign, **fields)
        options = replay_options.copy()
        options[options.index("--table") + 1] = str(foreign)
        with pytest.raises(ValueError, match="different current coordinates"):
            replay_reconstruction(options)
    case = report["cases"]["4"]
    assert case["max_relative_energy_growth_per_s"] < 0
    assert case["ribbon"]["boundary_faraday"]["derivative_step_radians"] == 5e-5
    if model_order > reference["basis"].max_order:
        weak = case["upper_weak_faraday"]
        assert weak["state_order"] == ["reference", "response"]
        assert weak["quadrature_per_hemisphere"] == 48
        residual = np.asarray(weak["residual_coefficients_T_per_s"])
        rate = np.asarray(weak["normal_rate_coefficients_T_per_s"])
        curl = np.asarray(weak["electric_curl_coefficients_T_per_s"])
        assert residual.shape == (SHBasis(12, model_order).coefficient_count, 2)
        assert np.isfinite(residual).all()
        np.testing.assert_allclose(residual, rate + curl)
        interior = case["interior_faraday"]
        assert interior["derivative_step"] == 5e-5
        assert interior["state_order"] == ["reference", "response", "correction"]
        assert np.shape(interior["residual_T_per_s"]) == (3, 4, 3)
        assert np.all(np.isfinite(interior["residual_T_per_s"]))
        assert max(interior["propagation_relative"]) < 1e-5
        residual = np.asarray(interior["residual_T_per_s"])
        np.testing.assert_allclose(
            residual[..., 2], residual[..., 1] - residual[..., 0], atol=1e-20
        )
        rate = np.asarray(interior["magnetic_rate_T_per_s"])
        np.testing.assert_allclose(
            interior["faraday_relative"],
            np.linalg.norm(residual, axis=(0, 1)) / np.linalg.norm(rate, axis=(0, 1)),
        )
        np.testing.assert_allclose(
            interior["pointwise_faraday_relative"],
            np.linalg.norm(residual, axis=0) / np.linalg.norm(rate, axis=0),
        )
    else:
        assert case["interior_faraday"] is None
        assert case["upper_weak_faraday"] is None
    if boundary_refinement:
        np.testing.assert_array_equal(
            case["ribbon"]["ribbon_theta_breaks_deg"], np.linspace(0, 180, 33)[1:-1]
        )
    longitude = np.unique(case["volume_magnetic"]["phi_deg"])
    assert longitude.size == 2 * model_order + 1
    np.testing.assert_allclose(np.diff(longitude), 360 / longitude.size)
    jump = case["footprint_electric_jump"]
    for boundary, count in (("inner", 12), ("outer", 6)):
        totals = case["total_boundary_faraday"][boundary]
        evaluation = totals["normal_evaluation"]
        if boundary == "inner" and model_order > reference["basis"].max_order:
            assert evaluation["method"] == "Newton integral plus harmonic finite-gap image"
            assert evaluation["relative_quadrature_tolerance"] == 1e-8
            assert np.shape(evaluation["integration_error_estimates"]) == (count, 3)
            assert np.shape(evaluation["harmonic_rate_T_per_s"]) == (count, 2)
            assert np.isfinite(evaluation["integration_error_estimates"]).all()
        else:
            assert evaluation["method"] == "harmonic"
        assert np.shape(totals["theta_deg"]) == (count,)
        assert set(totals["states"]) == {"reference", "response", "correction"}
        for state in totals["states"].values():
            rate = np.asarray(state["radial_rate_T_per_s"])
            curl = np.asarray(state["radial_curl_E_T_per_s"])
            residual = np.asarray(state["radial_residual_T_per_s"])
            assert rate.shape == (count,)
            np.testing.assert_allclose(residual, rate + curl)
            np.testing.assert_allclose(
                state["residual_rms_T_per_s"], np.sqrt(np.mean(residual**2))
            )
        for quantity in ("radial_rate_T_per_s", "radial_curl_E_T_per_s"):
            states = totals["states"]
            np.testing.assert_allclose(
                states["correction"][quantity],
                np.asarray(states["response"][quantity]) - states["reference"][quantity],
            )
    orders = np.r_[np.arange(model_order + 1), -np.arange(1, model_order + 1)]
    np.testing.assert_array_equal(jump["signed_fourier_orders"], orders)
    for name, state in jump["states"].items():
        if spatial_conductance and name != "reference":
            assert state["E_phi_jump_coefficients_V_m"] is None
        else:
            assert np.shape(state["E_phi_jump_coefficients_V_m"]) == (2, orders.size)
        assert np.shape(state["E_phi_jump_samples_V_m"]) == (
            2,
            24 if spatial_conductance else orders.size,
        )
        assert np.all(np.isfinite(state["longitude_rms_V_m"]))
        np.testing.assert_allclose(
            state["longitude_rms_V_m"],
            np.sqrt(np.mean(np.asarray(state["E_phi_jump_samples_V_m"]) ** 2, axis=1)),
        )
        if footprint_continuity:
            np.testing.assert_allclose(state["E_phi_jump_coefficients_V_m"], 0, atol=1e-17)
    np.testing.assert_allclose(
        jump["states"]["correction"]["E_phi_jump_samples_V_m"],
        np.asarray(jump["states"]["response"]["E_phi_jump_samples_V_m"])
        - jump["states"]["reference"]["E_phi_jump_samples_V_m"],
    )
    saved = np.load(output.with_suffix(".npz"))
    if model_order > reference["basis"].max_order:
        upper, _, _ = reconstruction.equatorial_potential_traces(
            SHBasis(16, model_order), 4, outer_radius=R, energy_degree=96
        )
        np.testing.assert_array_equal(saved["4/Pv"], upper)
    metadata = json.loads(str(saved["assembly_metadata_json"]))
    assert metadata["initialization"] == "own-equilibrium"
    # Native replay starts in steady state for each fixed load, not
    # in a common reference state followed by an unrequested switch.
    forcing = saved["4/forcing"]
    for name in ("reference", "response"):
        np.testing.assert_allclose(
            saved[f"4/{name}_rate"][:, 0], 0, atol=1e-9 * np.linalg.norm(forcing[:, 0])
        )
        np.testing.assert_allclose(
            saved[f"4/{name}"][:, 1], saved[f"4/{name}"][:, 0], rtol=1e-9, atol=1e-20
        )
    assert metadata["boundary_source_order"] == (32 if boundary_refinement else 24)
    blocks = metadata["evolution_block_sizes"]
    assert sum(blocks) == case["state_count"]
    if trace_space == "regional" and not footprint_continuity and not spatial_conductance:
        assert len(blocks) == model_order + 1
        assert max(metadata["fourier_off_block_relative_norm"]) < 1e-10
    else:
        assert len(blocks) == 1
    assert metadata["input_degree"] == 4
    assert metadata["input_order"] == min(2, model_order)
    assert metadata["input_assumptions"] == {"source": "synthetic analytic fields"}
    assert "First reduced equilibrium" in metadata["model_assumptions"]["reference_interior"]
    assert metadata["settings"]["trace_space"] == trace_space
    assert metadata["settings"]["grazing_order"] == (model_order if grazing_current else None)
    assert metadata["current_degree"] == report["current_degree"]
    np.testing.assert_array_equal(
        metadata["sheet_conductance_S"]["response_contrast"],
        [0.4, 0.3] if spatial_conductance else [0, 0],
    )
    assert report["boundary_field_degree"] == (16 if boundary_refinement else 8)
    assert metadata["settings"]["boundary_singularities"] == boundary_refinement
    assert metadata["settings"]["cap_degree"] == (2 if boundary_refinement else None)
    assert metadata["trace_energy_evaluation"] == (
        "Surface-current integral" if boundary_refinement else "Harmonic sum"
    )
    np.testing.assert_allclose(
        metadata["sheet_conductance_S"]["response"],
        [7.0, 2.4] if boundary_refinement and not footprint_continuity else [6.25, 3.75],
    )
    assert not output.with_name(output.name + "-assembly.npz").exists()
    volume = case["volume_magnetic"]
    current_basis = DipoleCurrentBasis(
        report["current_degree"], model_order, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    delta = saved["4/response"][:, -1] - saved["4/reference"][:, -1]
    if "state_embedding" in saved:
        delta = saved["state_embedding"] @ delta
    nu = saved["4/Pu"].shape[1]
    source = MU0 * current_basis.current_operator(
        SphericalGrid(theta=volume["theta_deg"], phi=volume["phi_deg"]), volume["radii_m"]
    )(delta[nu : nu + current_basis.coefficient_count])
    if grazing_current:
        first_grazing = nu + current_basis.coefficient_count + orders.size
        source += MU0 * grazing_volume_current_operator(
            orders,
            SphericalGrid(theta=volume["theta_deg"], phi=volume["phi_deg"]),
            volume["radii_m"],
            inner_radius=a,
            outer_radius=R,
        )(delta[first_grazing : first_grazing + orders.size])
    for check in volume["checks"]:
        residual = np.asarray(check["curl_residual_T_per_m"])
        np.testing.assert_allclose(check["curl_source_T_per_m"], source)
        np.testing.assert_allclose(residual, np.asarray(check["curl_T_per_m"]) - source)
        np.testing.assert_allclose(
            check["curl_residual_relative_to_source"],
            np.linalg.norm(residual) / np.linalg.norm(source),
        )
    if footprint_continuity:
        assert saved["state_embedding"].shape == (case["state_count"] + 6, case["state_count"])
    if current_degree is not None:
        fine, coarse = (
            DipoleCurrentBasis(d, model_order, inner_radius=a, outer_radius=R, dipole_moment=M)
            for d in (1, current_degree)
        )
        points = SphericalGrid(theta=[17, 61, 91, 122, 164], phi=[3, 72, 118, 237, 312])
        mapped = fine.alpha_operator(points, a).to_matrix() @ saved["current_embedding"]
        np.testing.assert_allclose(
            mapped, coarse.alpha_operator(points, a).to_matrix(), rtol=2e-14, atol=1e-14
        )
        assert report["table_current_degree"] == 1
        assert report["current_degree"] == current_degree
    np.testing.assert_array_equal(saved["times"], [0, 0.65, 1.3, 2.15, 3])
    keep = reference["basis"].m <= model_order
    np.testing.assert_array_equal(saved["input/voltage_coefficients"], reference["voltage"][keep])
    np.testing.assert_array_equal(
        saved["input/tangential_magnetic_coefficients/linear"],
        reference["magnetic"]["linear"][:, keep],
    )
    A, H, forcing = (saved[f"4/{key}"] for key in ("A1", "H", "forcing"))
    expected = saved["4/response"]
    if spatial_conductance:
        for name in ("reference", "response"):
            cadence = report["input_cadence"][name]
            assert cadence["integration_relative_difference"] < 2e-9
            assert cadence["coarsening"][0]["retained_input_indices"] == [0, 2]
            assert cadence["coarsening"][0]["maximum_relative_difference"] > 0
            np.testing.assert_array_equal(cadence["sample_times_seconds"], saved["times"])
        # The resistance, not just the magnetic basis, sets the
        # product quadrature requirement. Compare every operator
        # direction using independently refined longitude samples.
        refined = output.with_name("refined-longitude")
        refined_options = replay_options.copy()
        refined_options[refined_options.index("--longitude-points") + 1] = "48"
        refined_options[refined_options.index("--output") + 1] = str(refined)
        replay_reconstruction(refined_options)
        A_fine = np.load(refined.with_suffix(".npz"))["4/A1"]
        L = np.linalg.cholesky(H)
        difference = np.linalg.solve(L, (L.T @ (A_fine - A)).T).T
        scale = np.linalg.solve(L, (L.T @ A_fine).T).T
        assert np.linalg.norm(difference) < 2e-11 * np.linalg.norm(scale)
    if spatial_conductance and model_order > reference["basis"].max_order:
        # Spatial loads can excite modes absent from the fixed drive.
        Pu = saved["4/Pu"]
        potential = Pu @ expected[: Pu.shape[1]]
        higher = SHBasis(16, model_order).m > reference["basis"].max_order
        assert np.linalg.norm(potential[higher]) > 1e-4 * np.linalg.norm(potential)
    actual = np.asarray(
        evolve_gap_history(
            as_linear_map(A),
            native["time_seconds"],
            forcing,
            expected[:, 0],
            saved["times"],
            method="DOP853",
            rtol=2e-11,
            atol=1e-18,
        )
    )
    difference = actual - expected
    relative = np.sqrt(
        np.max(np.einsum("it,ij,jt->t", difference, H, difference))
        / np.max(np.einsum("it,ij,jt->t", expected, H, expected))
    )
    assert relative < 2e-9
    # Saved rates use the right-held input, except at the final knot.
    held = np.array([0, 0, 1, 1, 1])
    np.testing.assert_allclose(
        saved["4/response_rate"], A @ expected + forcing[:, held], rtol=2e-12, atol=1e-18
    )


@pytest.mark.parametrize("amplitude", [0.0, 1.0, 1e8])
def test_input_cadence_report_preserves_nonuniform_clocks_and_energy_units(amplitude):
    """Coarsen the driver only; zero histories need no floor."""
    times = np.array([2.0, 2.3, 2.9, 3.7, 5.2, 6.8])
    samples = np.unique(np.r_[times, (times[:-1] + times[1:]) / 2])
    forcing = amplitude * np.array([[0.1, 0.5, -0.2, 0.3, -0.4, 999.0]])
    initial, decay = np.array([0.7 * amplitude]), 0.4
    A = as_linear_map(np.array([[-decay]]))
    report = input_cadence_report(A, times, forcing, initial, samples, strides=[2, 3])

    def exact(indices):
        knots, values = times[indices], forcing[0, indices]
        state, history = initial[0], np.empty(samples.size)
        history[0] = state
        for start, end, force in zip(knots[:-1], knots[1:], values[:-1], strict=True):
            selected = (samples > start) & (samples <= end)
            equilibrium = force / decay
            history[selected] = equilibrium + (state - equilibrium) * np.exp(
                -decay * (samples[selected] - start)
            )
            state = equilibrium + (state - equilibrium) * np.exp(-decay * (end - start))
        return history

    baseline = exact(np.arange(times.size))
    assert report["peak_reference_norm_sqrt_J"] == pytest.approx(np.max(abs(baseline)))
    assert report["integration_difference_sqrt_J"] <= 2e-11 * amplitude
    for case, indices in zip(report["coarsening"], ([0, 2, 4, 5], [0, 3, 5]), strict=True):
        assert case["retained_input_indices"] == indices
        np.testing.assert_array_equal(case["input_times_seconds"], times[indices])
        np.testing.assert_array_equal(report["sample_times_seconds"], samples)
        np.testing.assert_allclose(
            case["difference_sqrt_J"], abs(exact(indices) - baseline), atol=5e-15 * amplitude
        )
        assert case["maximum_input_interval_seconds"] == pytest.approx(
            max(np.diff(times[indices]))
        )
        if amplitude == 0:
            assert case["maximum_relative_difference"] is None
            assert report["integration_relative_difference"] is None
        else:
            assert case["maximum_relative_difference"] > 0.1
    # Keep the source fit and its final bounding sample untouched.
    assert forcing[0, -1] == amplitude * 999
    for invalid in ([], [0], [1], [1.5]):
        with pytest.raises(ValueError, match="integers of at least two"):
            input_cadence_report(A, times, forcing, initial, samples, strides=invalid)


def test_reference_fit_preserves_both_magnetic_parts_and_the_electric_gauge(fitted_reference):
    """A joint gauge fit must work on nonorthogonal quadrature."""
    reference, grid, radius, potential, magnetic = fitted_reference
    E, B = reference_fields(reference, grid, radius, "linear")
    _, expected_E, expected_B = analytic_reference(grid, radius)
    np.testing.assert_allclose(E, expected_E, rtol=2e-11, atol=3e-18)
    np.testing.assert_allclose(B, expected_B, rtol=2e-11, atol=3e-23)
    np.testing.assert_allclose(reference["diagnostics"]["potential_fit_rms_V"], 0, atol=2e-12)
    np.testing.assert_allclose(
        reference["diagnostics"]["magnetic_fit_rms_T"]["linear"], 0, atol=2e-23
    )

    # The field ignores the arbitrary potential gauge and does not
    # prescribe a magnetic normal trace from cell extrapolation.
    magnetic_with_normal = magnetic.copy()
    magnetic_with_normal[0] = np.arange(grid.size)[:, None] * 1e-9
    shifted = fit_reference(
        reference["basis"], grid, potential - 9000, {"linear": magnetic_with_normal}
    )
    shifted_E, shifted_B = reference_fields(shifted, grid, radius, "linear")
    np.testing.assert_allclose(shifted_E, E, rtol=2e-11, atol=3e-18)
    np.testing.assert_allclose(shifted_B, B, rtol=2e-11, atol=3e-23)


def test_fixed_input_fit_can_be_evaluated_without_refitting_or_losing_grazing(fitted_reference):
    """Grid refinement retains the same electric and magnetic inputs."""
    reference, _, radius, _, _ = fitted_reference
    probes = SphericalGrid(
        theta=[21.0, 58.0, 90.0, 90.0, 127.0, 163.0], phi=[13.0, 49.0, 15.0, 73.0, 139.0, 303.0]
    )
    fine = gauss_legendre_grid(11)
    combined = SphericalGrid(
        theta=np.r_[probes.theta, fine.theta], phi=np.r_[probes.phi, fine.phi]
    )
    coefficients = reference["voltage"].copy()
    for grid in (probes, fine, combined):
        actual_E, actual_B = reference_fields(reference, grid, radius, "linear")
        _, expected_E, expected_B = analytic_reference(grid, radius)
        np.testing.assert_allclose(actual_E, expected_E, rtol=2e-11, atol=3e-18)
        np.testing.assert_allclose(actual_B, expected_B, rtol=2e-11, atol=3e-23)
    E, _ = reference_fields(reference, probes, radius, "linear")
    np.testing.assert_allclose(E[1, 2:4], 0, atol=1e-19)
    np.testing.assert_array_equal(reference["voltage"], coefficients)


def test_affine_reference_drive_is_unchanged_by_a_homogeneous_impedance_correction(
    fitted_reference,
):
    """E_reference - Z*g_reference fixes the incoming affine drive."""
    reference, grid, radius, _, _ = fitted_reference
    E, B = reference_fields(reference, grid, radius, "linear")
    theta = np.deg2rad(grid.theta)
    B0 = -8e15 / radius**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    normal = np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape)
    Z = alfven_impedance_operator(B0, 1e-18, normal, boris_speed=1e6)
    g = -np.cross(normal[..., None], B, axis=0) / MU0
    delta_B = np.random.default_rng(514).normal(size=B.shape) * 1e-10
    delta_g = -np.cross(normal[..., None], delta_B, axis=0) / MU0
    drive = E - Z(g)
    corrected = E + Z(delta_g) - Z(g + delta_g)
    np.testing.assert_allclose(corrected, drive, rtol=5e-13, atol=1e-18)


@pytest.mark.parametrize(
    ("normal_subspace", "radial_grid"),
    [(None, "uniform"), ((4, 6), "cosine"), ((4, 6), "apex-cosine")],
)
def test_native_impedance_experiment_retains_history_and_discrete_energy(
    fitted_reference, monkeypatch, normal_subspace, radial_grid
):
    """A nonaxisymmetric case tests bookkeeping, not convergence."""
    reference, _, radius, _, _ = fitted_reference
    # This low-resolution case checks the saved diagnostic contracts,
    # not their convergence. Refinement is tested independently.
    native = {
        "inner_radius_m": 6.5e6,
        "outer_radius_m": radius,
        "dipole_moment_T_m3": -8e15,
        "load_mass_density_kg_m3": 1e-18,
        "boris_speed_m_s": 1e6,
        "time_seconds": [0.0, 1.3, 3.0],
    }
    c = np.sqrt(1 - native["inner_radius_m"] / radius)
    grid = boundary_quadrature([-1, -c, 0, c, 1], 6, 7)
    compile_evolution = DipoleGap.impedance_evolution_operators
    compiled = []
    saved_embedding = []
    saved_edges = []
    saved_boundary = []

    def record_evolution(gap, resistance, impedance):
        baseline = compile_evolution(gap, resistance, impedance)
        changed = compile_evolution(gap, (1 / 1.25) * resistance, impedance)
        compiled.append((baseline["state"].to_matrix(), changed["state"].to_matrix()))
        saved_edges.append(gap.shell_edges)
        saved_boundary.append((gap.outer_field, impedance))
        saved_embedding.append(
            np.concatenate(
                (
                    gap.inner_Br_operator.to_matrix(),
                    gap.volume_current_coordinates.to_matrix(),
                    gap.junction_amplitude_operator.to_matrix(),
                    gap.outer_Br_operator.to_matrix(),
                )
            )
        )
        return baseline

    monkeypatch.setattr(DipoleGap, "impedance_evolution_operators", record_evolution)
    report, histories, times = run_case(
        native,
        reference,
        (16, 1, 6, 3, 24) if normal_subspace else (4, 1, 6, 3, 6),
        grid,
        samples_per_interval=2,
        radial_quadrature_order=6,
        normal_subspace=normal_subspace,
        radial_grid=radial_grid,
        check_stability=True,
        trace_order=12,
    )
    assert len(compiled) == 1
    original_state, changed_state = compiled[0]
    embedding = saved_embedding[0]
    # Saved physical SH coefficients may outnumber evolving coordinates.
    # Invert only this explicit, full-rank coordinate map for the test.
    pullback = np.linalg.solve(embedding.T @ embedding, embedding.T)
    # Compare with two independent full compilations: the shared
    # native forcing cancels in response_rate-reference_rate.
    np.testing.assert_allclose(
        histories["linear/correction/rate"],
        embedding
        @ (
            changed_state @ pullback @ histories["linear/response/state"]
            - original_state @ pullback @ histories["linear/reference/state"]
        ),
        rtol=3e-11,
        atol=2e-22,
    )
    assert report["radial_quadrature_order"] == 6
    assert report["radial_grid"] == radial_grid
    fraction = {
        "uniform": np.linspace(0, 1, 4),
        "cosine": np.array([0, 0.25, 0.75, 1]),
        "apex-cosine": np.array([0, 7 / 16, 15 / 16, 1]),
    }[radial_grid]
    expected_edges = native["inner_radius_m"] + (radius - native["inner_radius_m"]) * fraction
    np.testing.assert_allclose(report["shell_edges_m"], expected_edges, rtol=2e-15)
    np.testing.assert_array_equal(report["shell_edges_m"], saved_edges[0])
    for name, matrix in (("reference", original_state), ("response", changed_state)):
        stability = report["energy_stability"][name]
        np.testing.assert_allclose(
            stability["max_eigenvalue_real_per_s"],
            np.linalg.eigvals(matrix).real.max(),
            rtol=2e-10,
        )
        assert np.isfinite(stability["max_relative_energy_growth_rate_per_s"])
        assert [row["time_seconds"] for row in stability["energy_amplification"]] == [1, 10]
    np.testing.assert_allclose(times, [0.0, 0.65, 1.3, 2.15, 3.0], rtol=0, atol=1e-15)
    budget = report["diagnostics"]["linear"]
    exchange_contract = report["boundary_exchange"]
    assert exchange_contract["quadrature_orders"] == [4, 8]
    np.testing.assert_array_equal(exchange_contract["interval_start_seconds"], [0, 1.3])
    np.testing.assert_array_equal(exchange_contract["interval_end_seconds"], [1.3, 3.0])
    areas = histories["boundary/areas_m2"]
    np.testing.assert_allclose(np.sum(areas), 4 * np.pi * radius**2, rtol=2e-14)
    held = np.searchsorted(np.asarray(native["time_seconds"])[1:], times, side="right").clip(max=1)
    incoming = histories["linear/input/incoming_electric"][..., held]
    for label in ("reference", "response"):
        prefix = f"linear/{label}/boundary/"
        np.testing.assert_allclose(histories[prefix + "incoming_electric"], incoming, atol=1e-16)
        E = histories[prefix + "tangential_electric"]
        b = histories[prefix + "magnetic_field"]
        power_density = np.cross(E, b, axis=0)[0] / MU0
        np.testing.assert_allclose(histories[prefix + "power_density"], power_density, atol=1e-22)
        np.testing.assert_allclose(histories[prefix + "power"], areas @ power_density, atol=1e-6)
        exchange = budget["boundary_exchange"][label]
        assert np.shape(exchange["outward_energy_J"]) == (2,)
        assert np.isfinite(exchange["quadrature_change_J"]).all()
    np.testing.assert_allclose(
        histories["linear/boundary_power_change_W"],
        histories["linear/response/boundary/power"] - histories["linear/reference/boundary/power"],
    )
    exchange = budget["boundary_exchange"]
    np.testing.assert_allclose(
        exchange["response_minus_reference"]["outward_energy_J"],
        np.asarray(exchange["response"]["outward_energy_J"])
        - exchange["reference"]["outward_energy_J"],
    )
    np.testing.assert_allclose(
        histories["linear/response/boundary/power"], budget["upper_boundary_power_W"], atol=1e-6
    )
    if normal_subspace is None:
        # Independent SciPy propagation and adaptive time quadrature.
        # Start each interval from its actual state and right-hand rate;
        # never join left/right powers by a trapezoid across the jump.
        magnetic, impedance = saved_boundary[0]
        knots = np.searchsorted(times, native["time_seconds"])
        for label, matrix in (("reference", original_state), ("response", changed_state)):
            state = pullback @ histories[f"linear/{label}/state"]
            rate = pullback @ histories[f"linear/{label}/rate"]
            expected_work = []
            for interval, duration in enumerate(np.diff(native["time_seconds"])):
                index = knots[interval]
                augmented = np.zeros((state.shape[0] + 1,) * 2)
                augmented[:-1, :-1] = matrix
                augmented[:-1, -1] = rate[:, index] - matrix @ state[:, index]
                start = np.r_[state[:, index], 1]
                drive = histories["linear/input/incoming_electric"][..., interval]

                def power(t, augmented, start, drive):
                    b = magnetic((expm(t * augmented) @ start)[:-1])
                    g = np.stack((np.zeros_like(b[0]), b[2], -b[1])) / MU0
                    E = impedance(g) + drive
                    return areas @ (np.cross(E, b, axis=0)[0] / MU0)

                work, uncertainty = quad(
                    power, 0, duration, args=(augmented, start, drive), epsabs=1e-6, epsrel=1e-11
                )
                assert uncertainty < 1e-9 * abs(work)
                expected_work.append(work)
            np.testing.assert_allclose(
                budget["boundary_exchange"][label]["outward_energy_J"],
                expected_work,
                rtol=2e-10,
                atol=1e-5,
            )
    assert budget["energy_balance_relative_error"] < 2e-11
    assert budget["induction_equation_relative_error"] < 2e-11
    footprint = budget["response_footprint_faraday"]
    assert footprint["quadrature_coordinate"] == "sqrt-distance"
    assert np.shape(footprint["residual_nT_s"]) == (10, times.size)
    np.testing.assert_allclose(
        footprint["residual_nT_s"],
        np.asarray(footprint["normal_rate_nT_s"]) + np.asarray(footprint["curl_nT_s"]),
        rtol=2e-14,
        atol=1e-18,
    )
    assert np.max(np.abs(footprint["normal_rate_nT_s"])) > 0
    for name in (
        "magnetic_energy_rate_W",
        "sheet_power_W",
        "upper_boundary_power_W",
        "volume_induction_work_W",
        "boundary_only_energy_residual_W",
        "energy_balance_residual_W",
    ):
        assert np.shape(budget[name]) == times.shape
    np.testing.assert_allclose(
        budget["energy_balance_residual_W"],
        np.asarray(budget["boundary_only_energy_residual_W"]) + budget["volume_induction_work_W"],
    )
    for quantity in ("Br", "outer_Br", "K", "state", "rate"):
        original = histories[f"linear/reference/{quantity}"]
        response = histories[f"linear/response/{quantity}"]
        correction = histories[f"linear/correction/{quantity}"]
        assert original.shape[-1] == times.size
        assert np.isfinite(response).all()
        # Independent field evaluations subtract nearly equal totals.
        # Bound roundoff by those totals, in this quantity's own units.
        scale = np.max(np.abs(response)) + np.max(np.abs(original))
        np.testing.assert_allclose(
            response - original, correction, rtol=2e-11, atol=50 * np.finfo(float).eps * scale
        )
        if quantity != "rate":
            np.testing.assert_allclose(correction[..., 0], 0, atol=1e-18)
    assert report["diagnostics"]["linear"]["final_outer_correction_rms_T"] > 1e-16
    ribbons = budget["ribbon_closure_components"]
    assert budget["ribbon_closure"] == ribbons["final"]["response"]
    assert ribbons["initial"]["time_seconds"] == times[0]
    assert ribbons["final"]["time_seconds"] == times[-1]
    for instant in ribbons.values():
        signed_vector_residuals, signed_covector_residuals = {}, {}
        for solution in ("reference", "response", "correction"):
            check = instant[solution]
            required = np.asarray(check["required_inductive_change_V_m"])
            reconstructed = np.asarray(check["reconstructed_inductive_change_V_m"])
            vector = reconstructed - required
            traces = check["normal_trace_attribution"]
            assert traces["quadrature_order"] == 12
            np.testing.assert_allclose(
                np.asarray(traces["transported_start_contribution_V_m"])
                + traces["negative_end_contribution_V_m"],
                traces["normal_trace_contribution_V_m"],
                rtol=2e-13,
                atol=2e-18,
            )
            np.testing.assert_allclose(
                np.asarray(traces["normal_trace_contribution_V_m"])
                + traces["remaining_gap_residual_V_m"],
                vector,
                rtol=2e-13,
                atol=2e-18,
            )
            signed_vector_residuals[solution] = vector
            signed_covector_residuals[solution] = np.asarray(
                check["ribbon_flux_rate"]
            ) - np.asarray(check["endpoint_covector_difference"])
            for region, selected in (("caps", slice(0, 6)), ("closed", slice(6, 9))):
                count = 6 if region == "caps" else 3
                error = np.linalg.norm(vector[:, selected])
                scale = np.linalg.norm(required[:, selected])
                np.testing.assert_allclose(
                    check[region]["electric_residual_rms_V_m"], error / np.sqrt(count)
                )
                if scale:
                    np.testing.assert_allclose(
                        check[region]["inductive_relative_rms"], error / scale
                    )
                else:
                    assert check[region]["inductive_relative_rms"] is None
        # Residuals add as signed physical vectors and as each ribbon
        # covector, not as their norms or relative-error percentages.
        np.testing.assert_allclose(
            signed_vector_residuals["response"] - signed_vector_residuals["reference"],
            signed_vector_residuals["correction"],
            rtol=2e-11,
            atol=2e-18,
        )
        np.testing.assert_allclose(
            signed_covector_residuals["response"] - signed_covector_residuals["reference"],
            signed_covector_residuals["correction"],
            rtol=2e-11,
            atol=2e-11,
        )
        for part in (
            "transported_start_contribution_V_m",
            "negative_end_contribution_V_m",
            "normal_trace_contribution_V_m",
            "remaining_gap_residual_V_m",
        ):
            np.testing.assert_allclose(
                np.asarray(instant["response"]["normal_trace_attribution"][part])
                - instant["reference"]["normal_trace_attribution"][part],
                instant["correction"]["normal_trace_attribution"][part],
                rtol=2e-11,
                atol=2e-18,
            )
    first = ribbons["initial"]
    attribution = budget["initial_reference_normal_trace"]
    assert attribution["component_order"] == [
        "inner_normal",
        "outer_normal",
        "volume_current",
        "junction",
        "total",
    ]
    assert attribution["source_quadrature_order"] == (24 if normal_subspace else 6)
    assert attribution["weak_latitude_order"] == (48 if normal_subspace else 12)
    assert attribution["weak_longitude_count"] == 5
    assert attribution["weak_node_count"] > 12 * 5
    for quantity in ("direct_curl_T_per_s", "weak_curl_T_per_s", "projection_residual_T_per_s"):
        contributions = attribution[quantity]
        np.testing.assert_allclose(
            sum(np.asarray(contributions[name]) for name in attribution["component_order"][:-1]),
            contributions["total"],
            rtol=2e-10,
            atol=1e-21,
        )
    for name, values in attribution["projection_residual_T_per_s"].items():
        np.testing.assert_allclose(
            values,
            np.asarray(attribution["direct_curl_T_per_s"][name])
            - attribution["weak_curl_T_per_s"][name],
        )
        np.testing.assert_allclose(
            attribution["projection_residual_rms_T_per_s"][name],
            np.sqrt(np.mean(np.square(values))),
        )
    np.testing.assert_allclose(
        attribution["total_radial_faraday_residual_T_per_s"],
        first["reference"]["boundary_faraday"]["radial_residual_T_per_s"][0],
        rtol=2e-9,
        atol=1e-21,
    )
    np.testing.assert_allclose(
        np.asarray(attribution["total_radial_faraday_residual_T_per_s"])
        - attribution["projected_radial_faraday_residual_T_per_s"],
        attribution["projection_residual_T_per_s"]["total"],
        rtol=2e-14,
        atol=1e-25,
    )
    correction_E = np.asarray(first["correction"]["endpoint_E_V_m"])
    reference_E = np.asarray(first["reference"]["endpoint_E_V_m"])
    np.testing.assert_allclose(correction_E[0], (1 / 1.25 - 1) * reference_E[0], atol=2e-18)
    np.testing.assert_array_equal(correction_E[1, :, :6], 0)
    assert first["correction"]["caps"]["electric_relative_rms"] is None
    assert np.linalg.norm(first["correction"]["required_inductive_change_V_m"]) > 0
    current_check = report["diagnostics"]["linear"]["current_reconstruction"]
    assert current_check["columns"] == [
        "reference_state",
        "correction_state",
        "response_rate",
        "correction_rate",
    ]
    assert current_check["coordinate_units"] == ["T", "T", "T/s", "T/s"]
    assert current_check["current_rms_units"] == ["A/m^2", "A/m^2", "A/(m^2 s)", "A/(m^2 s)"]
    assert np.shape(current_check["projection_relative_rms"]) == (3, 4)
    amplitudes = report["diagnostics"]["linear"]["correction_rms"]
    for quantity in ("Br", "outer_Br", "K"):
        values = histories[f"linear/correction/{quantity}"].reshape(-1, grid.size, times.size)
        expected = np.sqrt(
            np.sum(np.sum(values**2, axis=0) * grid.area_weights[:, None], axis=0)
            / np.sum(grid.area_weights)
        )
        np.testing.assert_allclose(amplitudes[quantity]["global"]["rms"], expected, rtol=2e-15)


def test_normal_trace_attribution_recovers_a_resolved_manufactured_curl(monkeypatch):
    """Inner Br=q*cos(theta) has analytic isotropic sheet curl."""
    a, R, eta, q = 6.5e6, 9.5e6, 0.1, 1e-9
    currents = DipoleCurrentBasis(2, 1, inner_radius=a, outer_radius=R, dipole_moment=-8e15)
    basis = SHBasis(6, 1)
    gap = DipoleGap(
        currents,
        basis,
        dipole_boundary_grid(currents, 16, 3),
        np.linspace(a, R, 5),
        current_field_basis=SHBasis(8, 1),
        current_quadrature_order=16,
        radial_quadrature_order=8,
        include_junction_current=True,
        outer_normal="dynamic",
    )
    coefficients = np.zeros(basis.coefficient_count)
    coefficients[tuple(basis.cosine_index_pairs).index((1, 0))] = q
    state = gap.inner_Br_operator.adjoint()(coefficients)
    # The potential gap field minus the below-sheet continuation gives
    # K_phi=3*q*sin(theta)/(2*mu0*(1-(a/R)^3)). Thus curl(eta*K)_r
    # equals 3*eta*q*cos(theta)/(mu0*a*(1-(a/R)^3)).
    curl_scale = 3 * eta / (MU0 * a * (1 - (a / R) ** 3))
    rate = -curl_scale * state

    def electric(points, current):
        return eta * np.concatenate((np.zeros((1, points.size, current.shape[-1])), current))

    field_operator = gap.field_operator
    sizes = []

    def bounded_field_operator(points, radii):
        sizes.append(points.size)
        assert points.size <= 512
        return field_operator(points, radii)

    monkeypatch.setattr(gap, "field_operator", bounded_field_operator)
    report = normal_trace_attribution(
        gap, state, rate, sheet_electric=electric, quadrature_order=64
    )
    assert report["weak_node_count"] > 512
    assert max(sizes) == 512
    expected = curl_scale * q * np.cos(np.deg2rad(report["theta_deg"]))
    np.testing.assert_allclose(report["direct_curl_T_per_s"]["inner_normal"], expected, rtol=2e-10)
    np.testing.assert_allclose(report["weak_curl_T_per_s"]["inner_normal"], expected, rtol=2e-12)
    scale = np.sqrt(np.mean(expected**2))
    assert report["projection_residual_rms_T_per_s"]["total"] < 2e-10 * scale
    assert report["total_radial_faraday_residual_rms_T_per_s"] < 2e-10 * scale
    assert report["projected_radial_faraday_residual_rms_T_per_s"] < 2e-12 * scale
    for name in ("outer_normal", "volume_current", "junction"):
        np.testing.assert_array_equal(report["projection_residual_T_per_s"][name], 0)


def test_normal_trace_attribution_detects_unresolved_current_curl():
    """Refine normal traces, keeping the actual current field fixed."""
    a, R = 6.5e6, 9.5e6
    currents = DipoleCurrentBasis(3, 1, inner_radius=a, outer_radius=R, dipole_moment=-8e15)
    raw = np.zeros(currents.raw_shape)
    raw[0, 1, 2] = 1e-9
    raw[1, 2, 3] = 0.4e-9
    beta = currents.embedding.adjoint()(raw.ravel())

    def electric(points, current):
        return 0.1 * np.concatenate((np.zeros((1, points.size, current.shape[-1])), current))

    reports = []
    for degree in (2, 8):
        gap = DipoleGap(
            currents,
            SHBasis(degree, 1),
            dipole_boundary_grid(currents, 24, 3),
            np.linspace(a, R, 5),
            current_field_basis=SHBasis(8, 1),
            current_quadrature_order=24,
            radial_quadrature_order=8,
            include_junction_current=True,
            outer_normal="dynamic",
        )
        state = gap.volume_current_coordinates.adjoint()(beta)
        reports.append(
            normal_trace_attribution(
                gap, state, np.zeros_like(state), sheet_electric=electric, quadrature_order=48
            )
        )
    low, resolved = reports
    np.testing.assert_allclose(
        low["direct_curl_T_per_s"]["total"],
        resolved["direct_curl_T_per_s"]["total"],
        rtol=2e-10,
        atol=1e-24,
    )
    scale = np.sqrt(np.mean(np.square(low["direct_curl_T_per_s"]["total"])))
    assert scale > 1e-15
    assert low["projection_residual_rms_T_per_s"]["volume_current"] > 0.1 * scale
    assert resolved["projection_residual_rms_T_per_s"]["volume_current"] < 1e-7 * scale
    for report in reports:
        np.testing.assert_allclose(
            report["projection_residual_T_per_s"]["volume_current"],
            report["projection_residual_T_per_s"]["total"],
            rtol=2e-10,
            atol=1e-24,
        )


def test_interface_masks_follow_each_sphere_without_changing_fields():
    """Inner footprints and the outer grazing circle are distinct."""
    grid = SphericalGrid(theta=[10, 43, 48, 60, 87, 92, 133, 145, 170], phi=0)
    regions = interface_regions(grid, 1, 2)
    np.testing.assert_array_equal(np.flatnonzero(regions["Br"]), [1, 2, 6])
    np.testing.assert_array_equal(regions["K"], regions["Br"])
    np.testing.assert_array_equal(np.flatnonzero(regions["outer_Br"]), [4, 5])


def test_history_errors_use_one_global_peak_not_initial_or_regional_signals():
    """Scalar/vector RMS retain units and comparable regional scales."""
    weights = np.array([1.0, 3.0, 2.0, 4.0])
    baseline = np.array([1.0, 2.0, 4.0, 8.0])[:, None] * np.array([0.0, 2.0, 1.0])
    difference = np.array([2.0, -1.0, 1.0, -2.0])[:, None] * np.array([0.0, 1.0, 2.0])
    reference = {"Br": baseline, "outer_Br": baseline, "K": np.stack((3 * baseline, 4 * baseline))}
    actual = {
        "Br": baseline + difference,
        "outer_Br": baseline + difference,
        "K": np.stack((3 * (baseline + difference), 4 * (baseline + difference))),
    }
    near = {
        "Br": np.array([True, False, True, False]),
        "outer_Br": np.array([True, True, False, False]),
        "K": np.array([True, False, True, False]),
    }
    report = field_history_report(actual, weights, near, reference=reference)
    for quantity, factor in (("Br", 1), ("outer_Br", 1), ("K", 5)):
        scale = factor * np.max(np.sqrt(np.sum(weights[:, None] * baseline**2, axis=0) / 10))
        assert report[quantity]["unit"] == ("A/m" if quantity == "K" else "T")
        np.testing.assert_allclose(report[quantity]["peak_global_reference_rms"], scale)
        for region, mask in (
            ("global", np.ones(4, dtype=bool)),
            ("near_interface", near[quantity]),
            ("bulk", ~near[quantity]),
        ):
            error = factor * np.sqrt(
                np.sum(weights[mask, None] * difference[mask] ** 2, axis=0) / np.sum(weights[mask])
            )
            measured = report[quantity][region]
            np.testing.assert_allclose(measured["difference_rms"], error)
            np.testing.assert_allclose(measured["relative_difference"], error / scale)
            np.testing.assert_allclose(
                measured["maximum_relative_difference"], np.max(error / scale)
            )
            assert measured["relative_difference"][0] == 0
            assert measured["area_fraction"] == np.sum(weights[mask]) / np.sum(weights)


def test_zero_reference_has_absolute_errors_without_a_relative_floor():
    """No field scale means no relative error, not infinity or zero."""
    weights = np.array([1.0, 2.0])
    fields = {quantity: np.ones((2, 3)) for quantity in ("Br", "outer_Br", "K")}
    reference = {quantity: np.zeros((2, 3)) for quantity in fields}
    masks = {quantity: np.array([True, False]) for quantity in fields}
    report = field_history_report(fields, weights, masks, reference=reference)
    for quantity in fields:
        assert report[quantity]["peak_global_reference_rms"] == 0
        for region in ("global", "near_interface", "bulk"):
            np.testing.assert_array_equal(report[quantity][region]["difference_rms"], 1)
            assert report[quantity][region]["relative_difference"] is None
            assert report[quantity][region]["maximum_relative_difference"] is None


def test_region_statistics_reject_an_unsampled_interface_band():
    """A missing comparison region cannot supply an RMS estimate."""
    weights = np.ones(2)
    fields = {quantity: np.ones((2, 3)) for quantity in ("Br", "outer_Br", "K")}
    masks = {quantity: np.zeros(2, dtype=bool) for quantity in fields}
    with pytest.raises(ValueError, match="does not resolve the Br near_interface"):
        field_history_report(fields, weights, masks)
