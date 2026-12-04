"""Independent lower Faraday identity through a saved regional audit."""

import json
import sys
from copy import deepcopy

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.check_footprint_acceptance import footprint_acceptance
from scripts.tools.check_lifted_faraday import normal_ring_trace
from scripts.tools.check_mage_footprints import history_samples, main
from scripts.tools.check_normal_trace import footprint_test_grid, footprint_weak_faraday
from scripts.tools.check_regional_traces import regional_newton_trace, regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


@pytest.mark.parametrize("order", [1, 2, 6])
def test_normal_ring_trace_matches_newton_surface_integral(order):
    """Integrate 1/(4*pi*|r-r'|) directly, independently of SH or Q."""
    centres = np.array([0.7, 2.1])
    points = SphericalGrid(theta=[18, 58, 80, 105, 160], phi=[31, 83, 174, 206, 319])
    strengths = 1e-9 * np.array([[[2.0, -3.0], [0.7, 0.1]], [[-1.0, 4.0], [-0.3, 0.9]]])
    z, w = roots_legendre(512)
    longitude, weights = np.pi * (z + 1), np.pi * w
    th, ph = np.deg2rad(points.theta), np.deg2rad(points.phi)
    target = np.stack((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)), -1)
    expected = np.zeros((points.size, 2))
    for centre, jump in zip(centres, strengths, strict=True):
        source = np.stack(
            (
                np.sin(centre) * np.cos(longitude),
                np.sin(centre) * np.sin(longitude),
                np.full(longitude.shape, np.cos(centre)),
            ),
            -1,
        )
        density = -np.sin(centre) * (
            np.stack((np.cos(order * longitude), np.sin(order * longitude)), -1) @ jump
        )
        kernel = 1 / (4 * np.pi * np.linalg.norm(target[:, None] - source[None], axis=-1))
        expected += kernel @ (weights[:, None] * density)
    np.testing.assert_allclose(
        normal_ring_trace(points, centres, strengths, order), expected, rtol=3e-11, atol=1e-22
    )


def test_normal_ring_trace_rejects_a_probe_on_the_singularity():
    """Reject a singular probe without shifting or regularizing it."""
    points = SphericalGrid(theta=60.0, phi=11.0)
    with pytest.raises(ValueError, match="exactly on its logarithmic singularity"):
        normal_ring_trace(points, np.deg2rad([60.0]), np.ones((1, 2, 1)), 1)


@pytest.mark.parametrize("closed_coordinates", ["integrated", "sine-graded"])
def test_newton_normal_and_circulation_give_same_flux_across_footprints(closed_coordinates):
    """Stokes' identity includes the kink, not just smooth patches.

    Both integrals act on the same nonsmooth magnetic-potential rate.
    The normal reconstruction uses its distributional Laplacian;
    the vector potential uses its first derivatives. Neither side
    uses an electric boundary law or an evolved ODE solution.
    """
    a, R, degree, cap, order = 6.5e6, 1e7, 1, 1, 1
    count = 3 * (2 + degree + 1 + 2 * (cap + 1)) - 1
    rates = 1e-9 * np.random.default_rng(217).normal(size=(count, 2))
    options = dict(
        inner_radius=a,
        outer_radius=R,
        cap_degree=cap,
        relative_tolerance=1e-10,
        closed_coordinates=closed_coordinates,
    )
    errors = []
    for quadrature in (12, 24):
        points = footprint_test_grid(
            inner_radius=a,
            outer_radius=R,
            longitude_order=order,
            quadrature_order=quadrature,
            band_half_width_degrees=0.2,
            coordinate="sqrt-distance",
        )
        th = np.deg2rad(points.theta)
        centre = np.arcsin(np.sqrt(a / R))
        keep = np.minimum(abs(th - centre), abs(th - (np.pi - centre))) < np.deg2rad(0.2)
        points = SphericalGrid(
            theta=points.theta[keep], phi=points.phi[keep], area_weights=points.area_weights[keep]
        )
        normal, _ = regional_newton_trace(rates, points, degree, order, **options)
        vector, _ = regional_newton_trace(
            rates, points, degree, order, quantity="vector_potential", **options
        )
        _, residual, flux, _ = footprint_weak_faraday(
            points,
            normal,
            -a * vector,
            inner_radius=a,
            outer_radius=R,
            max_order=order,
            band_half_width_degrees=0.2,
        )
        errors.append(np.max(abs(residual)) / np.max(abs(flux)))
    assert errors[1] < 0.2 * errors[0]
    assert errors[1] < 2e-6


def test_weak_footprint_test_retains_the_distributional_electric_jump():
    """A step in sin(theta)*E_phi has ONLY a delta-function curl.

    Both hemispheres, real Fourier phases and trailing histories have
    independent signs. Classical derivatives away from the interface
    would give zero; integration by parts must retain the whole jump.
    """
    a, R, width = 6.5e6, 1e7, 2.0
    grid = footprint_test_grid(
        inner_radius=a,
        outer_radius=R,
        longitude_order=2,
        quadrature_order=48,
        band_half_width_degrees=width,
    )
    th, ph = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    north = np.arcsin(np.sqrt(a / R))
    centres = np.array([north, np.pi - north])
    strengths = 1e-3 * np.array([[[2, -3], [-0.5, 0.7]], [[-1, 4], [0.3, -0.9]]])
    phases = np.stack((np.cos(2 * ph), np.sin(2 * ph)), axis=1)
    electric = np.zeros((2, grid.size, 2))
    for centre, values in zip(centres, strengths, strict=True):
        electric[1] += (th > centre)[:, None] * (phases @ values) / np.sin(th)[:, None]
    labels, residual, normal, curl = footprint_weak_faraday(
        grid,
        np.zeros((grid.size, 2)),
        electric,
        inner_radius=a,
        outer_radius=R,
        max_order=2,
        band_half_width_degrees=width,
    )
    # An independent smooth theta quadrature supplies the test norm.
    # Phase-square and absolute-phase integrals are pi and 4.
    x, weights = roots_legendre(32)
    band = np.deg2rad(width)
    expected = np.zeros_like(curl)
    for hemisphere, centre, values in zip(("north", "south"), centres, strengths, strict=True):
        latitude_norm = band * np.sum(weights * (1 - x**2) ** 3 * np.sin(centre + band * x))
        for phase, amplitude in zip(("cos", "sin"), values, strict=True):
            expected[labels.index(f"{hemisphere}_{phase}2")] = (
                np.pi * amplitude / (4 * a * latitude_norm)
            )
    np.testing.assert_array_equal(normal, 0)
    np.testing.assert_allclose(curl, expected, rtol=2e-12, atol=2e-23)
    np.testing.assert_array_equal(residual, curl)


@pytest.mark.parametrize("width", [2.0, 0.005, 0.0000125])
def test_narrow_band_curl_free_field_does_not_create_faraday_residual(width):
    """E_phi=A(phi)/sin(theta) has exactly zero curl on either band.

    A large background must not leave a spurious odd-integrand sum
    when the band becomes narrow. Both Fourier phases and batches
    exercise the cancellation-free weak identity.
    """
    a, R = 6.5e6, 1e7
    grid = footprint_test_grid(
        inner_radius=a,
        outer_radius=R,
        longitude_order=2,
        quadrature_order=64,
        band_half_width_degrees=width,
    )
    th, ph = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    electric = np.zeros((2, grid.size, 3))
    electric[1] = (
        1e-3
        * np.stack((np.ones_like(ph), np.cos(2 * ph), np.sin(2 * ph)), -1)
        / np.sin(th)[:, None]
    )
    _, residual, _, _ = footprint_weak_faraday(
        grid,
        np.zeros((grid.size, 3)),
        electric,
        inner_radius=a,
        outer_radius=R,
        max_order=2,
        band_half_width_degrees=width,
    )
    # Absolute roundoff floor, not relative error against an exact zero.
    np.testing.assert_allclose(residual, 0, atol=1e-18, rtol=0)


@pytest.mark.parametrize("shared_early_defect", [0.0, 1e-9])
@pytest.mark.parametrize("integrated", [False, True])
@pytest.mark.parametrize("separate_lower_table", [False, True])
def test_saved_footprint_audit_recovers_manufactured_faraday_balance(
    tmp_path, monkeypatch, shared_early_defect, integrated, separate_lower_table
):
    """For u=U*cos(theta), check finite-gap qdot=-curl(R K).

    With v=0 and zero volume/sheet current coordinates, the potential
    jump gives K_phi=U*sin(theta)/mu0. Hall-free sheet resistance
    gives curl(E)=2*etaP*U*cos(theta)/(mu0*a). Independently,
    q=(2+(a/R)^3)*U*cos(theta)/3. Choose Udot to balance these.
    This tests the lower Faraday audit, not a complete gap history.
    The integrated case starts both loads at the same magnetic state:
    E jumps between their laws, but Br and K remain continuous. Check
    the analytic time integral including t=0, not rate quadrature.
    """
    a, R, M = 6.5e6, 1e7, -8e15
    basis = SHBasis(8, 0)
    Pu = regional_potential_traces(
        basis,
        1,
        cap_degree=1,
        inner_radius=a,
        outer_radius=R,
        energy_degree=8,
        quadrature_order=32,
    )[0]
    Pv = np.eye(basis.coefficient_count)
    currents = DipoleCurrentBasis(2, 0, inner_radius=a, outer_radius=R, dipole_moment=M)
    k, nu, nv = currents.coefficient_count + 2, Pu.shape[1], Pv.shape[1]
    times = np.array([0.0, 0.4, 1.0])
    states = np.zeros((nu + k + nv, times.size, 2))
    rates = np.zeros_like(states)
    etaP = 1 / np.array([5.0, 6.25])
    decay = 2 * etaP / (MU0 * a * ((2 + (a / R) ** 3) / 3))
    amplitudes = np.array([3e-8, 3e-8 if integrated else -2e-8])
    U = amplitudes * np.exp(-times[:, None] * decay)
    states[0] = U  # m=0 global mu; its constant gauge is omitted.
    rates[0] = -decay * U
    rates[0, 0] += shared_early_defect
    table = tmp_path / "current-boundary.npz"
    np.savez(
        table,
        degree=16,
        tangential=np.zeros((2, 16, currents.coefficient_count)),
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        current_degree=currents.degree,
        max_order=0,
        current_coordinates=currents.coordinate_convention,
        source_order=24,
    )
    metadata = dict(
        native=dict(inner_radius_m=a, outer_radius_m=R, dipole_moment_T_m3=M),
        longitude_order=0,
        current_degree=2,
        current_source_order=16,
        settings=dict(
            trace_space="regional",
            inner_degree=1,
            cap_degree=1,
            continuation=8,
            grazing_order=0,
            conductance_contrast=[0, 0],
        ),
        sheet_conductance_S=dict(reference=[5.0, 0], response=[6.25, 0]),
        inner_boundary_refinement=dict(table=str(table)),
    )
    if not separate_lower_table:
        del metadata["inner_boundary_refinement"]
        metadata["settings"]["boundary_table"] = str(table)
        metadata["boundary_source_order"] = 24
    checkpoint = tmp_path / "manufactured.npz"
    np.savez(
        checkpoint,
        assembly_metadata_json=json.dumps(metadata),
        times=times,
        **{
            "1/Pu": Pu,
            "1/Pv": Pv,
            "input/time_seconds": times[[0, -1]] if integrated else times,
            "1/forcing": np.zeros((states.shape[0], 2 if integrated else times.size)),
            "1/reference": states[..., 0],
            "1/response": states[..., 1],
            "1/reference_rate": rates[..., 0],
            "1/response_rate": rates[..., 1],
        },
    )
    output = tmp_path / "footprints.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_footprints",
            str(checkpoint),
            "--output",
            str(output),
            "--normal-degrees",
            "8",
            "16",
            "--normal-order",
            "64",
            "--quadrature-orders",
            "32",
            "64",
        ],
    )
    if integrated:
        integrals, changes = np.zeros_like(states), np.zeros_like(states)
        changes[0] = amplitudes * np.expm1(-times[:, None] * decay)
        integrals[0] = -changes[0] / decay
        changes[0] += shared_early_defect * times[:, None]
        replay = tmp_path / "startup.npz"
        np.savez(
            replay,
            source_metadata_json=json.dumps(metadata),
            initial=states[:, 0],
            offsets=times,
            integrals=integrals,
            changes=changes,
        )
        monkeypatch.setattr(
            sys,
            "argv",
            sys.argv + ["--startup-integrals", str(replay), "--extra-colatitudes", "40", "140"],
        )
    if not separate_lower_table:
        monkeypatch.setattr(
            sys,
            "argv",
            sys.argv + ["--boundary-table", str(table), "--boundary-field-degree", "8"],
        )
    main()
    report = json.loads(output.read_text())
    assert report["completed"]
    assert report["boundary_source_order"] == (16 if separate_lower_table else 24)
    assert report["boundary_field_degree"] == (16 if separate_lower_table else 8)
    assert len(report["input_sha256"]) == 64
    assert report["states"] == ["reference", "response", "correction"]
    assert report["measurement_axes"] == ["test", "sample", "state"]
    if integrated:
        assert report["extra_colatitudes_degrees"] == [40, 140]
        assert report["units"] == "T"
        assert report["balance"] == "time-integrated"
        assert [v["offset_seconds"] for v in report["samples"]] == times.tolist()
        for check in report["checks"]:
            assert check["labels"] == ["north_cos0", "south_cos0", "theta40_cos0", "theta140_cos0"]
            change, curl = (
                np.asarray(check["normal_change_T"]),
                np.asarray(check["integrated_curl_T"]),
            )
            residual = np.asarray(check["residual_T"])
            np.testing.assert_array_equal(change[:, 0], 0)
            np.testing.assert_array_equal(curl[:, 0], 0)
            if shared_early_defect:
                assert np.min(abs(residual[:, 1:, :2])) > 1e-10
                np.testing.assert_allclose(residual[:, 1:, 0], residual[:, 1:, 1], rtol=2e-12)
                np.testing.assert_allclose(change[..., 2], -curl[..., 2], atol=1e-24, rtol=2e-12)
            else:
                np.testing.assert_allclose(change, -curl, rtol=2e-12, atol=1e-24)
        return
    assert [v["time_seconds"] for v in report["samples"]] == [0, 0.4, 0.4, 1]
    assert [v["rate_side"] for v in report["samples"]] == ["right", "left", "right", "left"]
    assert len(report["checks"]) == 8
    for check in report["checks"]:
        rate, curl = np.asarray(check["normal_rate_T_s"]), np.asarray(check["curl_T_s"])
        assert rate.shape == (2, 4, 3)
        assert rate[0, -1, 0] < 0 < rate[1, -1, 0]
        assert np.min(np.linalg.norm(rate, axis=0)) > 1e-10
        np.testing.assert_allclose(rate[:, 1:], -curl[:, 1:], rtol=2e-12, atol=1e-24)
        np.testing.assert_allclose(rate[..., 2], rate[..., 1] - rate[..., 0], rtol=1e-15)
        if shared_early_defect:
            # The final sample and the correction both pass, while the
            # earlier total fields do not: neither may hide this defect.
            residual = np.asarray(check["residual_T_s"])
            assert np.min(abs(residual[:, 0, :2])) > 1e-10
            np.testing.assert_allclose(residual[:, 0, 0], residual[:, 0, 1], rtol=1e-12)
            np.testing.assert_allclose(rate[..., 2], -curl[..., 2], rtol=2e-12, atol=1e-24)
        else:
            np.testing.assert_allclose(rate, -curl, rtol=2e-12, atol=1e-24)


def test_saved_history_retains_both_rate_limits_without_changing_states():
    """Check both rate limits against a two-interval analytic drive."""
    times = np.array([0, 0.25, 0.5, 0.75, 1.0])
    inputs = np.array([0, 0.5, 1.0])
    forcing = np.array([[2.0, 7.0, 1e6], [-3.0, 5.0, -1e6]])
    state = forcing[:, :1] * np.minimum(times, 0.5)
    state += forcing[:, 1:2] * np.maximum(times - 0.5, 0)
    rates = forcing[:, [0, 0, 1, 1, 1]]
    saved = {
        "times": times,
        "input/time_seconds": inputs,
        "test/forcing": forcing,
        "test/reference": state,
        "test/response": state + 1,
        "test/reference_rate": rates,
        "test/response_rate": rates.copy(),
    }
    samples, fields, limits = history_samples(saved, "test/")
    assert [s["time_seconds"] for s in samples] == [0, 0.25, 0.5, 0.5, 0.75, 1]
    assert [s["rate_side"] for s in samples] == [
        "right",
        "interior",
        "left",
        "right",
        "interior",
        "left",
    ]
    assert [s["input_interval_index"] for s in samples] == [0, 0, 0, 1, 1, 1]
    np.testing.assert_array_equal(fields[:, 2], fields[:, 3])
    np.testing.assert_array_equal(limits[..., 0], forcing[:, [0, 0, 0, 1, 1, 1]])
    np.testing.assert_array_equal(limits[..., 0], limits[..., 1])
    np.testing.assert_array_equal(saved["test/reference_rate"], rates)
    # Distinct inverse mass/domain maps can give the two loads
    # different state forcing for the SAME physical incoming data.
    # Each left limit must use its own exact forcing difference.
    saved["test/forcing"] = np.stack((forcing, -2 * forcing), axis=-1)
    saved["test/response"] = -2 * state + 1
    saved["test/response_rate"] = -2 * rates
    separate_samples, separate_states, separate_rates = history_samples(saved, "test/")
    assert separate_samples == samples
    np.testing.assert_array_equal(separate_states[:, 2], separate_states[:, 3])
    np.testing.assert_array_equal(separate_rates[..., 0], limits[..., 0])
    np.testing.assert_array_equal(separate_rates[..., 1], -2 * limits[..., 0])
    saved["test/forcing"] = forcing
    saved["test/response"] = state + 1
    saved["test/response_rate"] = rates.copy()
    selected, last, last_rate = history_samples(saved, "test/", [-1])
    assert selected == samples[-1:]
    np.testing.assert_array_equal(last, fields[:, -1:])
    np.testing.assert_array_equal(last_rate, limits[:, -1:])
    with pytest.raises(ValueError, match="at most once"):
        history_samples(saved, "test/", [4, -1])
    saved["times"] = times + 1
    with pytest.raises(ValueError, match="within"):
        history_samples(saved, "test/")


@pytest.mark.parametrize("integrated", [False, True])
@pytest.mark.parametrize("defect", [0.0, 0.01])
def test_footprint_budget_keeps_total_defects_and_zero_startup(integrated, defect):
    """A shared error must fail even when the correction is exact."""
    samples = [dict(time_seconds=t, offset_seconds=t) for t in (0.0, 1.0)]
    rate = np.tile([[[1e-9, 2e-9, 1e-9]]], (1, 2, 1))
    pilot = dict(
        completed=True,
        balance="instantaneous",
        source_metadata={"settings": {"conductance_contrast": [0.4, 0]}},
        samples=samples,
        states=["reference", "response", "correction"],
        units="T/s",
        checks=[
            dict(
                half_width_degrees=2,
                normal_degree=1,
                quadrature_order=1,
                labels=["north_cos0"],
                normal_rate_T_s=rate.tolist(),
                curl_T_s=(-rate).tolist(),
            )
        ],
    )
    refined = deepcopy(pilot)
    refined["checks"] = []
    refined["balance"] = "time-integrated" if integrated else "instantaneous"
    refined["units"] = "T" if integrated else "T/s"
    for degree in (1, 2, 3):
        for order in (1, 2, 3):
            row = deepcopy(pilot["checks"][0])
            row.update(normal_degree=degree, quadrature_order=order)
            curl = -rate + defect * 1e-9 * np.array([1, 1, 0])
            if integrated:
                del row["normal_rate_T_s"], row["curl_T_s"]
                row["normal_change_T"] = (rate * np.array([0, 1])[None, :, None]).tolist()
                row["integrated_curl_T"] = (curl * np.array([0, 1])[None, :, None]).tolist()
            else:
                row["curl_T_s"] = curl.tolist()
            refined["checks"].append(row)
    result = footprint_acceptance(pilot, refined)
    assert result["all_measurements_pass"] == (defect == 0)
    width = result["widths"][0]
    np.testing.assert_array_equal(width["frozen_rate_scales_T_s"], [[1e-9, 2e-9, 2e-9]])
    assert np.all(np.array(width["passed"])[..., 2])  # Shared defects cancel here only.
    if integrated:
        np.testing.assert_array_equal(np.array(width["budget"])[:, 0], 0)
        assert np.all(np.array(width["passed"])[:, 0])
    # Opposite quadrature errors in the physical terms still need
    # resolution, even when they cancel in the reported residual.
    normal, curl_name = (
        ("normal_change_T", "integrated_curl_T") if integrated else ("normal_rate_T_s", "curl_T_s")
    )
    for row in refined["checks"]:
        error = 1e-9 / row["quadrature_order"]
        row[normal] = (np.asarray(row[normal]) + error).tolist()
        row[curl_name] = (np.asarray(row[curl_name]) - error).tolist()
    assert not footprint_acceptance(pilot, refined)["all_measurements_pass"]
    refined["completed"] = False
    with pytest.raises(ValueError, match="completed"):
        footprint_acceptance(pilot, refined)
    refined["completed"] = True
    with pytest.raises(ValueError, match="nonempty pilot test-width set"):
        footprint_acceptance(pilot, dict(refined, checks=[]))
    with pytest.raises(ValueError, match="declared order"):
        footprint_acceptance(pilot, dict(refined, states=["response", "reference", "correction"]))
    with pytest.raises(ValueError, match="Faraday balance"):
        footprint_acceptance(pilot, dict(refined, balance="unknown"))
    physics = {
        key: {}
        for key in (
            "native",
            "input_degree",
            "input_order",
            "input_assumptions",
            "model_assumptions",
            "sheet_conductance_S",
        )
    }
    physics["settings"] = {"conductance_contrast": [0.4, 0]}
    pilot["source_metadata"] = physics
    refined["source_metadata"] = dict(physics, settings=dict(physics["settings"], inner_degree=2))
    pilot["input_sha256"] = refined["input_sha256"] = "unchanged-input"
    footprint_acceptance(pilot, refined)  # Resolution may change, not the experiment.
    refined["source_metadata"]["settings"]["conductance_contrast"] = [0.2, 0]
    with pytest.raises(ValueError, match="physical conductance profile"):
        footprint_acceptance(pilot, refined)
    refined["source_metadata"]["settings"]["conductance_contrast"] = [0.4, 0]
    refined["source_metadata"]["initialization"] = "own-equilibrium"
    with pytest.raises(ValueError, match="initialization"):
        footprint_acceptance(pilot, refined)
    refined["source_metadata"].pop("initialization")
    refined["input_sha256"] = "refitted-input"
    with pytest.raises(ValueError, match="exact inputs"):
        footprint_acceptance(pilot, refined)
    refined["input_sha256"] = pilot["input_sha256"]
    refined["source_metadata"]["sheet_conductance_S"] = {"different": True}
    with pytest.raises(ValueError, match="physical model"):
        footprint_acceptance(pilot, refined)
