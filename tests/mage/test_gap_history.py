"""Independent signs and histories for the saved native gap audit."""

import json
import sys

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.sparse import block_diag, eye
from scripts.tools import check_mage_endpoint_space as endpoint_refinement
from scripts.tools import check_mage_energy as energy_audit
from scripts.tools import check_mage_gap_history as audit
from scripts.tools import check_mage_resolution as refinement
from scripts.tools import check_mage_restart as restart_audit
from scripts.tools import check_mage_startup as startup_audit
from scripts.tools import check_mage_work as work_audit
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    continuous_poloidal_coefficients,
    dipole_current_log_coefficients,
    potential_trace_operators,
    spherical_vector_derivatives,
)
from scripts.tools.check_mage_footprints import startup_samples
from scripts.tools.check_mage_startup import held_startup
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    regional_closed_embedding,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def test_upper_extension_preserves_rates_and_rejects_a_mismatched_clock_or_phase(tmp_path):
    """A diagnostic must use the actual solved coordinates and rates."""
    path, history = tmp_path / "extension.npz", tmp_path / "history.npz"
    samples = [dict(time_seconds=2.0, rate_side="left", input_interval_index=0)]
    metadata = dict(
        completed=True,
        samples=samples,
        original_history=str(history),
        quadratic_cusp=True,
        quadratic_phase_convention="canonical-cosine-sine",
    )
    arrays = {
        "base_state": np.arange(6.0).reshape(3, 1, 2),
        "base_rate": -np.arange(6.0).reshape(3, 1, 2),
        "extra_state": np.ones((2, 1, 2)),
        "extra_rate": np.full((2, 1, 2), 3.0),
        "extra_degree": np.array([-1, -1]),
        "extra_order": np.array([6, -6]),
    }
    saved = {"D192/" + name: value for name, value in arrays.items()}
    np.savez(path, **saved, metadata_json=json.dumps(metadata))
    state, rate, extension = upper_history_extension(path, history, samples, degree=192)
    np.testing.assert_array_equal(state, arrays["base_state"])
    np.testing.assert_array_equal(rate, arrays["base_rate"])
    for name, value in extension.items():
        np.testing.assert_array_equal(value, arrays[name])
    with pytest.raises(ValueError, match="clock"):
        upper_history_extension(path, history, [{**samples[0], "rate_side": "right"}], degree=192)
    with pytest.raises(ValueError, match="different lifted history"):
        upper_history_extension(path, tmp_path / "another.npz", samples, degree=192)
    del metadata["quadratic_phase_convention"]
    np.savez(path, **saved, metadata_json=json.dumps(metadata))
    with pytest.raises(ValueError, match="canonical cosine/sine"):
        upper_history_extension(path, history, samples, degree=192)


def test_lifted_history_clock_recovers_constrained_and_free_forcing(tmp_path, monkeypatch):
    """Check the whitened clock against a constrained solve."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "docs" / "validation"
    root.mkdir(parents=True)
    rng = np.random.default_rng(72)
    C = rng.normal(size=(2, 4, 6))
    L = np.diag(np.arange(1, 7))
    A = rng.normal(size=(6, 6))
    H = A @ A.T + np.eye(6)
    forcing = rng.normal(size=(6, 3))
    raw = np.linalg.solve(H, L @ forcing)
    maps = [raw, raw]
    for constraint in C:
        column = np.linalg.solve(H, constraint.T)
        maps.append(raw - column @ np.linalg.solve(constraint @ column, constraint @ raw))
    maps = np.stack(maps, -1)
    times, inputs = np.arange(5.0), np.arange(0.0, 5.0, 2)
    intervals = np.minimum(np.searchsorted(inputs, times, side="right") - 1, 1)
    states = maps[:, 0, None] * np.minimum(times, 2)[None, :, None]
    states += maps[:, 1, None] * np.maximum(times - 2, 0)[None, :, None]
    rates = maps[:, intervals]
    np.savez(
        root / "mage_corrected_sector6_2026-10-07.npz",
        times=times,
        **{"input/time_seconds": inputs},
    )
    np.savez(
        root / "mage_boundary_lifting_dynamic_2026-10-08.npz", **{"Q1024/forcing_anchor": forcing}
    )
    np.savez(root / "mage_radial_energy_P512_2026-10-08.npz", **{"Q12/H": L @ L.T})
    np.savez(root / "mage_interface_domain_audit_2026-10-08.npz", jump_operator_V_m=C)
    history = root / "history.npz"
    np.savez(history, **{"L5120/state": states, "L5120/rate": rates, "L5120/H": H})
    _, samples, actual, derivative, _ = lifted_history_samples(
        history, 5120, both_rate_limits=True
    )
    indices = [sample["history_index"] for sample in samples]
    sides = [sample["input_interval_index"] for sample in samples]
    np.testing.assert_array_equal(actual, states[:, indices])
    np.testing.assert_allclose(derivative, maps[:, sides], rtol=3e-13, atol=3e-13)
    assert [(s["rate_side"], s["history_index"]) for s in samples if s["history_index"] == 2] == [
        ("left", 2),
        ("right", 2),
    ]


def test_native_restart_keeps_the_held_drive_at_knots_and_midpoints(tmp_path, monkeypatch):
    """An analytic ODE checks the clock and exact array storage."""
    native = dict(inner_radius_m=1.0, outer_radius_m=1.5, dipole_moment_T_m3=1.0)
    currents = DipoleCurrentBasis(1, 0, inner_radius=1, outer_radius=1.5, dipole_moment=1)
    labels = restart_audit.regional_state_orders(
        currents, 0, 0, SHBasis(2, 0), np.array([0]), equatorial=True
    )
    n = len(labels)
    times = 1e5 + np.arange(5) / 2
    inputs = times[::2]
    amplitude = 1e-9 * np.arange(1, n + 1)
    forcing = amplitude[:, None] * [1, -3, 100]  # Last value only bounds the interval.
    meta = dict(
        native=native,
        current_degree=1,
        longitude_order=0,
        settings=dict(
            trace_space="regional",
            conductance_contrast=[0, 0],
            inner_degree=0,
            cap_degree=0,
            outer_degree=2,
            outer_trace_space="equatorial",
            grazing_order=0,
        ),
    )
    history = []
    for decay in (2.0, 3.0):
        x = amplitude.copy()
        columns = [x.copy()]
        for interval in range(2):
            equilibrium = forcing[:, interval] / decay
            for _ in range(2):
                x = equilibrium + np.exp(-decay / 2) * (x - equilibrium)
                columns.append(x.copy())
        history.append(np.stack(columns, axis=1))
    checkpoint, output = tmp_path / "history.npz", tmp_path / "restart.json"
    np.savez(
        checkpoint,
        assembly_metadata_json=json.dumps(meta),
        times=times,
        **{
            "input/time_seconds": inputs,
            "input/test_values": np.arange(6).reshape(2, 3),
            "0/H": np.diag(np.arange(1, n + 1)),
            "0/forcing": forcing,
            "0/A0": -2 * np.eye(n),
            "0/A1": -3 * np.eye(n),
            "0/reference": history[0],
            "0/response": history[1],
        },
    )
    monkeypatch.setattr(
        sys, "argv", ["check_mage_restart", str(checkpoint), "--output", str(output)]
    )
    restart_audit.main()
    report = json.loads(output.read_text())
    assert report["exact_array_roundtrip"]
    assert not report["full_model_accepted"]
    assert [row["at_input_knot"] for row in report["checks"]] == [False, True]
    assert all(row["maximum_energy_norm_fraction"] < 1e-12 for row in report["checks"])
    with np.load(output.with_suffix(".npz")) as saved:
        np.testing.assert_array_equal(saved["input/time_seconds"], inputs)
        np.testing.assert_array_equal(saved["input/test_values"], np.arange(6).reshape(2, 3))
        np.testing.assert_array_equal(saved["forcing"], forcing)


def test_current_curl_spectrum_identifies_the_measured_angular_defect():
    """Differentiate the actual Green field, not its defining equation.

    Compare with the independently projected-source prediction at two
    cutoffs. The remaining curl defect is deliberately nonzero; this
    diagnostic must explain it, not hide it or replace it with zero.
    """
    a, R = 1.0, 1.5
    currents = DipoleCurrentBasis(2, 1, inner_radius=a, outer_radius=R, dipole_moment=1)
    coefficients = np.random.default_rng(613).normal(size=(currents.coefficient_count, 2))
    grid = SphericalGrid(theta=[26, 79, 148], phi=[17, 123, 245])
    radii = np.array([1.16, 1.24, 1.32])
    degrees = [12, 24]
    predicted = audit.regular_current_curl_spectrum(
        currents, coefficients, grid, radii, degrees, source_order=64, derivative_step=1e-4
    )
    source = MU0 * currents.current_operator(grid, radii)(coefficients)
    for degree, expected in zip(degrees, predicted, strict=True):
        basis = SHBasis(degree, 1)

        def field(points, r, basis=basis):
            br, bt = continuous_poloidal_coefficients(
                basis,
                lambda s: currents.projection_operator(
                    basis, s, component="divergence_free", quadrature_order=64
                )(coefficients),
                r,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=48,
                logarithmic_coefficients=lambda s: dipole_current_log_coefficients(
                    currents, basis, s, coefficients=coefficients
                ),
            )
            value = currents.toroidal_field_operator(points, r, quadrature_order=64)(coefficients)
            value[0] += np.einsum("pn,pnf->pf", basis.scalar_evaluation_array(points), br)
            value[1:] += np.einsum("cpn,pnf->cpf", basis.surface_gradient_array(points), bt)
            return value

        curl, divergence = spherical_vector_derivatives(field, grid, radii, derivative_step=1e-4)
        measured = curl - source
        scale = np.max(abs(source))
        np.testing.assert_allclose(measured, expected, rtol=2e-7, atol=scale * 2e-9)
        np.testing.assert_allclose(divergence, 0, atol=scale * 2e-9)
        assert np.max(abs(measured)) > scale * 1e-3


def test_regional_refinement_reassembles_and_reuses_identical_physical_forms(
    tmp_path, monkeypatch
):
    """Small axisymmetric gap: no manufactured identity current metric.

    Toroidal currents have no poloidal part here. Their independently
    integrated magnetic energy and the potential energy give a physical
    parent metric. A changing ideal P2 voltage drives both loads.
    Reusing assembly must reproduce the full re-solve exactly and must
    reject changed boundary-table contents at the same path.
    """
    a, R, M = 6.5e6, 1e7, -8e15
    basis = SHBasis(8, 0)
    currents = DipoleCurrentBasis(1, 0, inner_radius=a, outer_radius=R, dipole_moment=M)
    k = currents.coefficient_count
    Pu = regional_potential_traces(
        basis,
        1,
        cap_degree=1,
        inner_radius=a,
        outer_radius=R,
        energy_degree=8,
        quadrature_order=64,
    )[0]
    Pv, _, outer_tail = equatorial_potential_traces(basis, 2, outer_radius=R, energy_degree=64)
    nu, nv, nc = Pu.shape[1], Pv.shape[1], k + 2
    size = nu + nc + nv
    potential = np.zeros((2, basis.coefficient_count, size))
    potential[0, :, :nu], potential[1, :, -nv:] = Pu, Pv
    energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)[1]
    flat = potential.reshape(-1, size)
    H = flat.T @ energy.to_matrix() @ flat
    H[-nv:, -nv:] += outer_tail

    def poloidal(r):
        return (np.zeros((len(r), basis.coefficient_count, k)),) * 2

    H[nu:-nv, nu:-nv] = continuous_current_energy(
        currents,
        basis,
        poloidal,
        np.linspace(a, R, 4),
        source_order=32,
        angular_order=64,
        radial_order=16,
        grazing_orders=[0],
    )
    table = tmp_path / "axisymmetric.npz"
    table_metadata = dict(
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        max_order=0,
        current_degree=1,
        current_coordinates="orthonormal-jacobi-v1",
        green_quadrature="apex-log-moments",
        green_order=32,
        source_order=48,
        panels=1,
        boundary_only=False,
    )
    np.savez(
        table,
        degree=8,
        radii=[a, R],
        radial=np.zeros((2, 8, k)),
        tangential=np.zeros((2, 8, k)),
        **table_metadata,
    )
    meta = dict(
        native=dict(
            inner_radius_m=a,
            outer_radius_m=R,
            dipole_moment_T_m3=M,
            load_mass_density_kg_m3=1e-18,
            boris_speed_m_s=1e6,
        ),
        input_degree=2,
        input_order=0,
        longitude_order=0,
        longitude_quadrature_points=1,
        current_degree=1,
        current_field_degree=8,
        table=str(table),
        current_source_order=32,
        boundary_source_order=48,
        model_assumptions=dict(neutral_wind="Zero in the reference and response"),
        inner_boundary_refinement=dict(table=str(table)),
        sheet_conductance_S=dict(
            reference=[5, 3], response=[6.25, 2.25], meaning="Historical load-switch experiment"
        ),
        settings=dict(
            inner_degree=1,
            trace_space="regional",
            cap_degree=1,
            continuation=8,
            grazing_order=0,
            outer_degree=2,
            outer_energy_degree=64,
            boundary_order=64,
            boundary_table=str(table),
            trace_quadrature=64,
            energy_panels=4,
            energy_angular=64,
            energy_radial=16,
            conductance_contrast=[0.4, 0],
            enforce_footprint_continuity=False,
            outer_trace_space="equatorial",
        ),
    )
    parent = tmp_path / "parent.npz"
    times = np.array([0, 0.1, 0.2])
    np.savez(
        parent,
        assembly_metadata_json=json.dumps(meta),
        times=times,
        **{
            "1/Pu": Pu,
            "1/Pv": Pv,
            "1/H": H,
            "input/time_seconds": times,
            "input/voltage_coefficients": [[0, 0, 0], [2000, 3000, 4000]],
            "input/tangential_magnetic_coefficients/linear": np.zeros((2, 2, 3)),
        },
    )
    # Qualify the whole current operator, independently of whatever
    # current directions this particular history happens to excite.
    from scripts.tools.check_current_energy import main as check_current_energy

    energy_report = tmp_path / "current-energy.json"
    check_current_energy(
        [
            str(parent),
            "--panels",
            "6",
            "--angular-order",
            "80",
            "--radial-order",
            "24",
            "--output",
            str(energy_report),
        ]
    )
    report = json.loads(energy_report.read_text())
    assert report["current_count"] == nc
    assert len(report["relative_energy_eigenvalues"]) == nc
    np.testing.assert_allclose(report["relative_energy_eigenvalues"], 1, rtol=0, atol=2e-4)
    with np.load(energy_report.with_suffix(".npz")) as measured:
        assert measured["H"].shape == (nc, nc)
        assert json.loads(str(measured["metadata_json"])) == report
    argv = [
        "check_mage_resolution",
        str(parent),
        "--degrees",
        "2",
        "--cap-degree",
        "2",
        "--energy-order",
        "64",
        "--work-order",
        "64",
        "--prefix",
        str(tmp_path / "fresh"),
    ]
    source_orders = []
    prepare_boundary = refinement.prepare_current_boundary_field

    def record_source_order(*args, **kwargs):
        source_orders.append(kwargs["quadrature_order"])
        return prepare_boundary(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", argv)
        patch.setattr(refinement, "prepare_current_boundary_field", record_source_order)
        refinement.main()
    assert source_orders == [48, 48]
    parent_cache_argv = argv.copy()
    parent_cache_argv[1] = str(tmp_path / "fresh-D2-assembly.npz")
    parent_cache_argv[parent_cache_argv.index("--prefix") + 1] = str(tmp_path / "parent_cache")
    parent_cache_argv += ["--reuse-assembly", str(tmp_path / "fresh-matrices.npz")]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", parent_cache_argv)
        refinement.main()
    with (
        np.load(tmp_path / "fresh-D2-assembly.npz") as original,
        np.load(tmp_path / "parent_cache-D2-assembly.npz") as reused,
    ):
        for name in ("H", "reference", "response", "reference_rate", "response_rate"):
            np.testing.assert_array_equal(reused["2/" + name], original["2/" + name])
    audited_argv = argv.copy()
    audited_argv[audited_argv.index("--prefix") + 1] = str(tmp_path / "audited")
    audited_argv += [
        "--reuse-assembly",
        str(tmp_path / "fresh-matrices.npz"),
        "--current-energy-audit",
        str(energy_report.with_suffix(".npz")),
    ]

    def no_reassembly(*args, **kwargs):
        pytest.fail("Replacing audited current energy must reuse boundary work and forcing.")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", audited_argv)
        patch.setattr(refinement, "prepare_current_boundary_field", no_reassembly)
        patch.setattr(refinement, "regional_sheet_energy", no_reassembly)
        patch.setattr(refinement, "reference_fields", no_reassembly)
        refinement.main()
    with (
        np.load(tmp_path / "fresh-matrices.npz") as original,
        np.load(tmp_path / "audited-matrices.npz") as audited,
        np.load(energy_report.with_suffix(".npz")) as measured,
        np.load(tmp_path / "audited-D2-assembly.npz") as resolved,
    ):
        nuf, nvf = audited["Pu"].shape[1], audited["Pv"].shape[1]
        np.testing.assert_array_equal(audited["H"][nuf:-nvf, nuf:-nvf], measured["H"])
        for name in ("Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(audited[name], original[name])
        provenance = json.loads(str(resolved["assembly_metadata_json"]))
        assert provenance["regional_refinement"]["current_energy_reassembled"]
        assert not provenance["regional_refinement"]["boundary_work_reassembled"]
        assert not provenance["regional_refinement"]["forcing_reassembled"]
        assert provenance["current_energy_audit"]["sha256"] == report["sha256"]
    inherited_argv = parent_cache_argv.copy()
    inherited_argv[1] = str(tmp_path / "audited-D2-assembly.npz")
    inherited_argv[inherited_argv.index("--reuse-assembly") + 1] = str(
        tmp_path / "audited-matrices.npz"
    )
    inherited_argv[inherited_argv.index("--prefix") + 1] = str(tmp_path / "inherited")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", inherited_argv)
        patch.setattr(refinement, "prepare_current_boundary_field", no_reassembly)
        patch.setattr(refinement, "regional_sheet_energy", no_reassembly)
        refinement.main()
    with (
        np.load(tmp_path / "audited-D2-assembly.npz") as original,
        np.load(tmp_path / "inherited-D2-assembly.npz") as inherited,
    ):
        for name in ("H", "reference", "response", "reference_rate", "response_rate"):
            np.testing.assert_array_equal(inherited["2/" + name], original["2/" + name])
        metadata = json.loads(str(inherited["assembly_metadata_json"]))
        assert metadata["current_energy_audit"] == provenance["current_energy_audit"]
    with monkeypatch.context() as patch:
        patch.setattr(
            sys,
            "argv",
            parent_cache_argv + ["--current-energy-audit", str(energy_report.with_suffix(".npz"))],
        )
        with pytest.raises(ValueError, match="exact parent checkpoint"):
            refinement.main()
    # Reassemble, do not merely relabel the old evolution. With m=0
    # both independent reconstructions reduce to the exact toroidal
    # field, so the complete histories and energy must agree.
    layer_argv = argv.copy()
    layer_argv[layer_argv.index("--prefix") + 1] = str(tmp_path / "layers")
    layer_argv += ["--current-field", "layers", "--current-boundary", "layers"]

    def no_harmonic_boundary(*args, **kwargs):
        pytest.fail("The common layer solve must evaluate its own boundary field.")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", layer_argv)
        patch.setattr(refinement, "prepare_current_boundary_field", no_harmonic_boundary)
        refinement.main()
    with (
        np.load(tmp_path / "layers-D2-assembly.npz") as layer,
        np.load(tmp_path / "fresh-D2-assembly.npz") as harmonic,
    ):
        layer_meta = json.loads(str(layer["assembly_metadata_json"]))
        assert layer_meta["current_reconstruction"]["method"] == "layers"
        for name in ("H", "reference", "response", "reference_rate", "response_rate"):
            expected = harmonic["2/" + name]
            np.testing.assert_allclose(
                layer["2/" + name], expected, rtol=2e-8, atol=np.max(abs(expected)) * 2e-10
            )
    # A saved layer solve must select its own field in independent
    # power integration, with no silent fallback to old Green tables.
    with monkeypatch.context() as patch:
        patch.setattr(work_audit, "prepare_current_boundary_field", no_harmonic_boundary)
        patch.setattr(
            sys,
            "argv",
            [
                "check_mage_work",
                str(tmp_path / "layers-D2-assembly.npz"),
                "--potential-orders",
                "64",
                "--current-refinements",
                "1.25",
                "--boundary-orders",
                "64",
                "--outer-energy-degree",
                "64",
                "--output",
                str(tmp_path / "layer-work.json"),
            ],
        )
        work_audit.main()
    layer_work = json.loads((tmp_path / "layer-work.json").read_text())
    assert layer_work["completed"]
    rule = layer_work["current"][0]
    assert rule["factor"] == 1.25
    for actual, original in (
        ("panels", "energy_panels"),
        ("angular_order", "energy_angular"),
        ("radial_order", "energy_radial"),
    ):
        assert rule[actual] == round(1.25 * layer_work["source_metadata"]["settings"][original])
    balance = layer_work["balance"]
    assert np.max(abs(np.asarray(balance["residual_W"])) / balance["frozen_scales_W"]) < 1e-7
    with monkeypatch.context() as patch:
        patch.setattr(audit, "prepare_current_boundary_field", no_harmonic_boundary)
        patch.setattr(
            sys,
            "argv",
            [
                "check_mage_gap_history",
                str(tmp_path / "layers-D2-assembly.npz"),
                "--endpoint-normals",
                "--endpoint-indices",
                "1",
                "7",
                "--output",
                str(tmp_path / "layer-endpoints.json"),
            ],
        )
        audit.main()
    layer_endpoints = json.loads((tmp_path / "layer-endpoints.json").read_text())
    assert layer_endpoints["completed"]
    assert layer_endpoints["field_evaluation"]["current_field"] == "layers"
    assert layer_endpoints["field_evaluation"]["inner_field_degree"] is None
    assert layer_endpoints["field_evaluation"]["inner_boundary_table"] is None
    assert layer_endpoints["endpoint_normals"]["upper_boundary_table"] is None
    # Volume and boundary formulas need not be identical algorithms.
    # New layer assemblies default to the stable Neumann trace. It is
    # still the same exact m=0 field in this independent benchmark.
    trace_argv = layer_argv[:-2]
    trace_argv[trace_argv.index("--prefix") + 1] = str(tmp_path / "trace")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", trace_argv)
        refinement.main()
    with np.load(tmp_path / "layers-matrices.npz") as saved:
        cached = {name: saved[name] for name in saved.files}
    # F also depends on the upper magnetic test trace. Poison its old
    # value to ensure boundary-method changes rebuild, not retain, F.
    cached["F"] = np.full_like(cached["F"], 42.0)
    np.savez(tmp_path / "old-boundary-matrices.npz", **cached)
    trace_argv[trace_argv.index("--prefix") + 1] = str(tmp_path / "trace_reused")
    trace_argv += ["--reuse-assembly", str(tmp_path / "old-boundary-matrices.npz")]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", trace_argv)
        refinement.main()
    with (
        np.load(tmp_path / "trace-matrices.npz") as fresh,
        np.load(tmp_path / "trace_reused-matrices.npz") as reused,
    ):
        for name in ("H", "Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(fresh[name], reused[name])
    with np.load(tmp_path / "trace_reused-D2-assembly.npz") as saved:
        trace_meta = json.loads(str(saved["assembly_metadata_json"]))
        assert trace_meta["current_boundary_field"] == "harmonic"
        assert trace_meta["current_reconstruction"]["method"] == "layers"
        assert trace_meta["regional_refinement"]["forcing_reassembled"]
        assert trace_meta["regional_refinement"]["boundary_work_reassembled"]
        assert not trace_meta["regional_refinement"]["current_energy_reassembled"]
    # The direct native trace audit keeps work-node probes, both total
    # histories and both rate sides. m=0 is exactly cutoff independent.
    import scripts.tools.check_current_boundary as boundary_audit

    with monkeypatch.context() as patch:
        patch.setattr(
            sys,
            "argv",
            [
                "check_current_boundary",
                str(tmp_path / "trace-D2-assembly.npz"),
                str(table),
                "--degrees",
                "4",
                "8",
                "--work-orders",
                "8",
                "12",
                "--output",
                str(tmp_path / "traces.json"),
            ],
        )
        boundary_audit.main()
    traces = json.loads((tmp_path / "traces.json").read_text())
    assert traces["completed"]
    assert len(traces["boundaries"][0]["theta_deg"]) == 12
    assert traces["checks"][0]["boundaries"] == traces["checks"][1]["boundaries"]
    # With harmonic boundary traces, changing the volume quadrature
    # changes only energy, not work or incoming forcing.
    field_argv = trace_argv.copy()
    field_argv[field_argv.index("--prefix") + 1] = str(tmp_path / "field_only")
    field_argv[field_argv.index("--reuse-assembly") + 1] = str(tmp_path / "trace-matrices.npz")
    field_argv += ["--flux-order", "48"]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", field_argv)
        patch.setattr(refinement, "prepare_current_boundary_field", no_harmonic_boundary)
        refinement.main()
    with (
        np.load(tmp_path / "field_only-matrices.npz") as refined,
        np.load(tmp_path / "trace-matrices.npz") as original,
    ):
        for name in ("Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(refined[name], original[name])
        np.testing.assert_allclose(
            refined["H"], original["H"], rtol=2e-10, atol=np.max(abs(original["H"])) * 1e-12
        )
    with np.load(tmp_path / "field_only-D2-assembly.npz") as saved:
        field_meta = json.loads(str(saved["assembly_metadata_json"]))["regional_refinement"]
        assert field_meta["current_energy_reassembled"]
        assert not field_meta["boundary_work_reassembled"]
        assert not field_meta["forcing_reassembled"]
    # Refine current storage independently of boundary work. A fresh
    # assembly and the reused-work solve must agree exactly.
    current_fine = layer_argv + ["--current-energy-angular", "96", "--current-energy-radial", "24"]
    current_fine[current_fine.index("--prefix") + 1] = str(tmp_path / "layer_fine")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", current_fine)
        refinement.main()
    current_fine[current_fine.index("--prefix") + 1] = str(tmp_path / "layer_energy_only")
    current_fine += ["--reuse-assembly", str(tmp_path / "layers-matrices.npz")]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", current_fine)
        patch.setattr(
            refinement, "dipole_boundary_grid", lambda *a, **k: pytest.fail("unchanged work")
        )
        patch.setattr(
            refinement, "regional_sheet_energy", lambda *a, **k: pytest.fail("unchanged potential")
        )
        refinement.main()
    with (
        np.load(tmp_path / "layer_fine-matrices.npz") as fresh,
        np.load(tmp_path / "layer_energy_only-matrices.npz") as reused,
        np.load(tmp_path / "layers-matrices.npz") as coarse,
    ):
        for name in ("H", "Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(fresh[name], reused[name])
        for name in ("Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(coarse[name], reused[name])
    with (
        np.load(tmp_path / "layer_fine-D2-assembly.npz") as fresh,
        np.load(tmp_path / "layer_energy_only-D2-assembly.npz") as reused,
    ):
        for name in ("reference", "response", "reference_rate", "response_rate"):
            np.testing.assert_array_equal(fresh["2/" + name], reused["2/" + name])
        provenance = json.loads(str(reused["assembly_metadata_json"]))["regional_refinement"]
        assert provenance["current_energy_reassembled"]
        assert not provenance["lower_potential_energy_reassembled"]
        assert not provenance["boundary_work_reassembled"]
    # The time-continuity diagnostic must not quietly reconstruct the
    # same saved states with a different spatial field either.
    continuity = []
    for stem in ("fresh", "layers", "trace"):
        with monkeypatch.context() as patch:
            if stem == "layers":
                patch.setattr(
                    startup_audit, "prepare_current_boundary_field", no_harmonic_boundary
                )
            patch.setattr(
                sys,
                "argv",
                [
                    "check_mage_startup",
                    str(tmp_path / f"{stem}-D2-assembly.npz"),
                    "--offsets",
                    "0",
                    ".001",
                    ".01",
                    "--output",
                    str(tmp_path / f"{stem}-continuity.json"),
                ],
            )
            startup_audit.main()
        continuity.append(json.loads((tmp_path / f"{stem}-continuity.json").read_text()))
    for name in (
        "magnetic_change_T",
        "sheet_current_change_A_m",
        "magnetic_initial_right_rate_T_s",
        "sheet_current_initial_right_rate_A_m_s",
    ):
        expected = np.asarray(continuity[0]["continuity"][name])
        for other in continuity[1:]:
            np.testing.assert_allclose(
                other["continuity"][name], expected, rtol=2e-8, atol=np.max(abs(expected)) * 2e-10
            )
    # The input and state Fourier spaces have distinct roles. An m=1
    # voltage is orthogonal to every axisymmetric test: it must neither
    # change the m=0 forcing nor be aliased by a one-longitude rule.
    input_basis = SHBasis(2, 1)
    with np.load(parent) as saved:
        higher_input = {name: saved[name] for name in saved.files}
    higher_meta = json.loads(str(higher_input["assembly_metadata_json"]))
    higher_meta["input_order"] = 1
    higher_input["assembly_metadata_json"] = json.dumps(higher_meta)
    voltage = np.zeros((input_basis.coefficient_count, times.size))
    voltage[input_basis.m == 0] = higher_input["input/voltage_coefficients"]
    mode = list(input_basis.cosine_index_pairs).index((1, 1))
    voltage[mode] = [4000, 3000, 2000]
    higher_input["input/voltage_coefficients"] = voltage
    higher_input["input/tangential_magnetic_coefficients/linear"] = np.zeros((2,) + voltage.shape)
    np.savez(tmp_path / "higher-input.npz", **higher_input)
    higher_argv = argv.copy()
    higher_argv[1], higher_argv[-1] = str(tmp_path / "higher-input.npz"), str(tmp_path / "higher")
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", higher_argv)
        refinement.main()
    with (
        np.load(tmp_path / "fresh-matrices.npz") as baseline,
        np.load(tmp_path / "higher-matrices.npz") as higher,
    ):
        for name in ("H", "Pu", "Pv", "W0/0", "W1/0"):
            np.testing.assert_array_equal(higher[name], baseline[name])
        np.testing.assert_allclose(
            higher["F"], baseline["F"], rtol=0, atol=np.max(abs(baseline["F"])) * 5e-15
        )
    reused = argv[:-1] + [
        str(tmp_path / "reused"),
        "--reuse-assembly",
        str(tmp_path / "fresh-matrices.npz"),
    ]
    monkeypatch.setattr(sys, "argv", reused)
    refinement.main()
    with np.load(tmp_path / "fresh-matrices.npz") as cache:
        assert int(cache["boundary_source_order"]) == 48
        invalid_cache = {name: cache[name] for name in cache.files}
    invalid_cache["boundary_source_order"] = 32
    np.savez(tmp_path / "wrong-source-order.npz", **invalid_cache)
    invalid_argv = reused.copy()
    invalid_argv[invalid_argv.index("--reuse-assembly") + 1] = str(
        tmp_path / "wrong-source-order.npz"
    )
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", invalid_argv)
        with pytest.raises(ValueError, match="declared boundary source order"):
            refinement.main()
        patch.setattr(
            sys,
            "argv",
            [
                "check_mage_endpoint_space",
                str(tmp_path / "fresh-D2-assembly.npz"),
                str(tmp_path / "wrong-source-order.npz"),
                "--prefix",
                str(tmp_path / "invalid_endpoint"),
            ],
        )
        with pytest.raises(ValueError, match="declared boundary source order"):
            endpoint_refinement.main()
    invalid_cache["boundary_source_order"] = 48
    invalid_settings = json.loads(str(invalid_cache["settings"]))
    invalid_cache["settings"] = json.dumps(dict(invalid_settings, energy_array="old-override.npz"))
    np.savez(tmp_path / "wrong-source-order.npz", **invalid_cache)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", invalid_argv)
        with pytest.raises(ValueError, match="unlabelled energy override"):
            refinement.main()
        patch.setattr(
            sys,
            "argv",
            [
                "check_mage_endpoint_space",
                str(tmp_path / "fresh-D2-assembly.npz"),
                str(tmp_path / "wrong-source-order.npz"),
                "--prefix",
                str(tmp_path / "invalid_endpoint"),
            ],
        )
        with pytest.raises(ValueError, match="unlabelled energy override"):
            endpoint_refinement.main()
    with (
        np.load(tmp_path / "fresh-D2-assembly.npz") as fresh,
        np.load(tmp_path / "reused-D2-assembly.npz") as cached,
    ):
        for name in ("H", "A0", "A1", "forcing", "reference", "response"):
            np.testing.assert_array_equal(fresh["2/" + name], cached["2/" + name])
        assert np.linalg.norm(fresh["2/response"] - fresh["2/reference"]) > 0
        np.testing.assert_array_equal(fresh["2/reference"][:, 0], fresh["2/response"][:, 0])
        assert json.loads(str(fresh["assembly_metadata_json"]))["initialization"] == (
            "reference-equilibrium"
        )
    # Starting from steady state means steady under EACH load. Changing
    # only initialization reuses H,W,F; it must not introduce a ramp or
    # replace the old deliberate load-switch experiment.
    own = reused.copy()
    own[own.index("--prefix") + 1] = str(tmp_path / "own")
    own += ["--initialization", "own-equilibrium"]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", own)
        patch.setattr(
            refinement, "dipole_boundary_grid", lambda *a, **k: pytest.fail("reassembly")
        )
        patch.setattr(
            refinement, "regional_sheet_energy", lambda *a, **k: pytest.fail("reassembly")
        )
        refinement.main()
    with (
        np.load(tmp_path / "own-D2-assembly.npz") as steady,
        np.load(tmp_path / "fresh-D2-assembly.npz") as switched,
    ):
        assert json.loads(str(steady["assembly_metadata_json"]))["initialization"] == (
            "own-equilibrium"
        )
        for name in ("H", "A0", "A1", "forcing", "reference"):
            np.testing.assert_array_equal(steady["2/" + name], switched["2/" + name])
        assert not np.array_equal(steady["2/response"][:, 0], steady["2/reference"][:, 0])
        force = steady["2/forcing"]
        for load, name in enumerate(("reference", "response")):
            state, rate, A = (steady["2/" + k] for k in (name, name + "_rate", "A" + str(load)))
            np.testing.assert_allclose(
                A @ state[:, 0] + force[:, 0], 0, atol=1e-10 * np.linalg.norm(force[:, 0])
            )
            np.testing.assert_allclose(state[:, 1], state[:, 0], rtol=2e-11, atol=1e-21)
            np.testing.assert_allclose(
                rate[:, 1], force[:, 1] - force[:, 0], rtol=2e-10, atol=1e-20
            )
        # The deliberate switch is exactly the operator change acting
        # on the old equilibrium, not a mysterious initial input jump.
        jump = (switched["2/A1"] - switched["2/A0"]) @ switched["2/reference"][:, 0]
        np.testing.assert_allclose(switched["2/response_rate"][:, 0], jump, rtol=2e-10, atol=1e-20)
    # The explicit switch remains available from a steady-start parent;
    # neither inheritance nor descriptive metadata may mislabel it.
    switch = own.copy()
    switch[1] = str(tmp_path / "own-D2-assembly.npz")
    switch[switch.index("--prefix") + 1] = str(tmp_path / "switched_back")
    switch[switch.index("--initialization") + 1] = "reference-equilibrium"
    # A different parent has a different provenance checksum.
    i = switch.index("--reuse-assembly")
    del switch[i : i + 2]
    monkeypatch.setattr(sys, "argv", switch)
    refinement.main()
    with (
        np.load(tmp_path / "switched_back-D2-assembly.npz") as restored,
        np.load(tmp_path / "fresh-D2-assembly.npz") as original,
    ):
        metadata = json.loads(str(restored["assembly_metadata_json"]))
        assert metadata["initialization"] == "reference-equilibrium"
        assert "Instantaneous load change" in metadata["sheet_conductance_S"]["meaning"]
        np.testing.assert_allclose(
            restored["2/response"], original["2/response"], rtol=2e-12, atol=1e-21
        )
    own[own.index("--prefix") + 1] = str(tmp_path / "own_startup")
    monkeypatch.setattr(sys, "argv", own + ["--startup-offsets", "0", "0.05", "0.1"])
    refinement.main()
    with np.load(tmp_path / "own_startup-startup.npz") as steady:
        scale = np.linalg.norm(steady["initial"])
        np.testing.assert_allclose(steady["changes"], 0, atol=scale * 2e-12)
        np.testing.assert_allclose(steady["rates"], 0, atol=scale * 2e-11)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_energy",
            str(tmp_path / "own_startup-checkpoint.npz"),
            str(tmp_path / "own_startup-startup.npz"),
            "--orders",
            "32",
            "64",
            "96",
            "--offsets",
            "0",
            "0.05",
            "0.1",
            "--output",
            str(tmp_path / "own_energy.json"),
        ],
    )
    energy_audit.main()
    own_energy = json.loads((tmp_path / "own_energy.json").read_text())
    assert len(own_energy["fields"]) == 6
    assert all(field["quantity"] == "state" for field in own_energy["fields"])
    # A changed coordinate is a reassembled trial space, never a
    # reinterpretation of saved forms with the same array shapes.
    graded = argv.copy()
    graded[-1] = str(tmp_path / "graded")
    graded += ["--closed-coordinates", "sine-graded"]
    monkeypatch.setattr(sys, "argv", graded)
    refinement.main()
    with np.load(tmp_path / "graded-D2-assembly.npz") as result:
        report = json.loads(str(result["assembly_metadata_json"]))
        assert report["settings"]["closed_coordinates"] == "sine-graded"
        np.testing.assert_array_equal(result["2/reference"][:, 0], result["2/response"][:, 0])
    with monkeypatch.context() as patch:
        patch.setattr(
            sys, "argv", graded + ["--reuse-assembly", str(tmp_path / "fresh-matrices.npz")]
        )
        with pytest.raises(ValueError, match="state space"):
            refinement.main()
        # These forms have identical shapes and source hashes, but
        # their columns represent different physical functions.
        patch.setattr(
            sys,
            "argv",
            [
                "check_mage_endpoint_space",
                str(tmp_path / "fresh-D2-assembly.npz"),
                str(tmp_path / "graded-matrices.npz"),
                "--prefix",
                str(tmp_path / "wrong_coordinates"),
            ],
        )
        with pytest.raises(ValueError, match="same potential coordinates"):
            endpoint_refinement.main()
    # Direct compact assembly at a new cutoff must equal restricting
    # independently assembled full forms. Then exercise the compact
    # checkpoint/replay through the existing physical jump audit.
    full_argv = argv.copy()
    full_argv[full_argv.index("--degrees") + 1] = "12"
    full_argv[-1] = str(tmp_path / "full")
    full_argv += ["--startup-offsets", "0", ".001", ".01"]
    monkeypatch.setattr(sys, "argv", full_argv)
    refinement.main()
    compact_argv = full_argv.copy()
    compact_argv[compact_argv.index("--prefix") + 1] = str(tmp_path / "compact")
    compact_argv += ["--endpoint-base-degree", "1", "--profile-pairs", "2"]
    monkeypatch.setattr(sys, "argv", compact_argv)
    refinement.main()
    with (
        np.load(tmp_path / "compact-checkpoint.npz") as compact,
        np.load(tmp_path / "full-matrices.npz") as full,
        np.load(tmp_path / "compact-matrices.npz") as forms,
    ):
        injection = regional_closed_embedding(compact["closed_embedding"], 2, 0)
        T = block_diag((injection, eye(nc + nv)), format="csr").toarray()
        for name in ("H", "W0/0", "W1/0"):
            expected = T.T @ full[name] @ T
            np.testing.assert_allclose(
                forms[name], expected, rtol=2e-11, atol=np.max(abs(expected)) * 5e-15
            )
        np.testing.assert_allclose(forms["F"], T.T @ full["F"], rtol=2e-13)
        np.testing.assert_allclose(forms["Pu"], full["Pu"] @ injection, atol=5e-16)
        np.testing.assert_array_equal(compact["12/reference"], compact["12/response"])
    # Restrict either full or already compact forms to the SAME smaller
    # trial space. Both must re-solve the same physics, including the
    # startup change and time integral, after expansion to common axes.
    for parent_name in ("full", "compact"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_mage_endpoint_space",
                str(tmp_path / f"{parent_name}-checkpoint.npz"),
                str(tmp_path / f"{parent_name}-matrices.npz"),
                "--base-degree",
                "0",
                "--profile-pairs",
                "2",
                "--cap-degree",
                "1",
                "--offsets",
                "0",
                ".001",
                ".01",
                "--prefix",
                str(tmp_path / f"nested_{parent_name}"),
            ],
        )
        endpoint_refinement.main()
    with (
        np.load(tmp_path / "nested_full-startup.npz") as full,
        np.load(tmp_path / "nested_compact-startup.npz") as compact,
        np.load(tmp_path / "nested_compact-checkpoint.npz") as checkpoint,
    ):
        assert "closed_embedding" in checkpoint
        for name in ("states", "rates", "changes", "integrals"):
            value = compact[name]
            expanded = (T @ value.reshape(T.shape[1], -1)).reshape(full[name].shape)
            np.testing.assert_allclose(
                expanded, full[name], rtol=2e-8, atol=np.max(abs(full[name])) * 3e-10
            )
    not_nested = sys.argv.copy()
    not_nested[not_nested.index("--base-degree") + 1] = "2"
    monkeypatch.setattr(sys, "argv", not_nested)
    with pytest.raises(ValueError, match="must lie in the parent"):
        endpoint_refinement.main()
    invalid_cap = not_nested.copy()
    invalid_cap[invalid_cap.index("--cap-degree") + 1] = "3"
    monkeypatch.setattr(sys, "argv", invalid_cap)
    with pytest.raises(SystemExit):
        endpoint_refinement.main()
    # The same restriction of physical forms must also preserve the
    # own-equilibrium experiment, without importing a shared initial
    # state from the parent or treating the metadata wording as a load.
    steady_argv = full_argv.copy()
    steady_argv[steady_argv.index("--prefix") + 1] = str(tmp_path / "steady_full")
    steady_argv += [
        "--initialization",
        "own-equilibrium",
        "--reuse-assembly",
        str(tmp_path / "full-matrices.npz"),
    ]
    monkeypatch.setattr(sys, "argv", steady_argv)
    refinement.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_endpoint_space",
            str(tmp_path / "steady_full-checkpoint.npz"),
            str(tmp_path / "full-matrices.npz"),
            "--base-degree",
            "0",
            "--profile-pairs",
            "2",
            "--offsets",
            "0",
            ".001",
            ".01",
            "--prefix",
            str(tmp_path / "steady_nested"),
        ],
    )
    endpoint_refinement.main()
    with np.load(tmp_path / "steady_nested-startup.npz") as steady:
        scale = np.linalg.norm(steady["initial"])
        assert not np.array_equal(steady["initial"][:, 0], steady["initial"][:, 1])
        np.testing.assert_allclose(steady["changes"], 0, atol=scale * 2e-12)
        np.testing.assert_allclose(steady["rates"], 0, atol=scale * 2e-11)
    # Energy-only refinement must reuse the unchanged work and agree
    # with a fresh physical assembly at the finer quadrature order.
    fine_argv = compact_argv.copy()
    fine_argv[fine_argv.index("--prefix") + 1] = str(tmp_path / "fine")
    fine_argv[fine_argv.index("--energy-order") + 1] = "96"
    monkeypatch.setattr(sys, "argv", fine_argv)
    refinement.main()
    energy_argv = fine_argv.copy()
    energy_argv[energy_argv.index("--prefix") + 1] = str(tmp_path / "energy_only")
    energy_argv += ["--reuse-assembly", str(tmp_path / "compact-matrices.npz")]

    def no_work_grid(*args, **kwargs):
        pytest.fail("Energy-only refinement must not reassemble boundary work.")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", energy_argv)
        patch.setattr(refinement, "dipole_boundary_grid", no_work_grid)
        refinement.main()
    with (
        np.load(tmp_path / "fine-matrices.npz") as fresh,
        np.load(tmp_path / "energy_only-matrices.npz") as refined,
        np.load(tmp_path / "compact-matrices.npz") as coarse,
    ):
        for name in ("H", "Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(fresh[name], refined[name])
        for name in ("Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(coarse[name], refined[name])
        assert not np.array_equal(coarse["H"], refined["H"])
        assert json.loads(str(refined["settings"]))["energy_order"] == 96
    with (
        np.load(tmp_path / "fine-startup.npz") as fresh,
        np.load(tmp_path / "energy_only-startup.npz") as reused_energy,
    ):
        for name in ("states", "rates", "changes", "integrals"):
            np.testing.assert_array_equal(fresh[name], reused_energy[name])
    # Conversely, isolate boundary-work quadrature without changing
    # magnetic storage. Compare with an independently fresh assembly.
    work_argv = fine_argv.copy()
    work_argv[work_argv.index("--prefix") + 1] = str(tmp_path / "work_fresh")
    work_argv[work_argv.index("--work-order") + 1] = "96"
    monkeypatch.setattr(sys, "argv", work_argv)
    refinement.main()
    work_argv[work_argv.index("--prefix") + 1] = str(tmp_path / "work_only")
    work_argv += ["--reuse-assembly", str(tmp_path / "fine-matrices.npz")]

    def no_energy(*args, **kwargs):
        pytest.fail("Work-only refinement must not reassemble magnetic energy.")

    def no_input_fit(*args, **kwargs):
        pytest.fail("Lower-work refinement must reuse the unchanged upper forcing.")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", work_argv)
        patch.setattr(refinement, "regional_sheet_energy", no_energy)
        patch.setattr(refinement, "reference_fields", no_input_fit)
        refinement.main()
    with (
        np.load(tmp_path / "work_fresh-matrices.npz") as fresh,
        np.load(tmp_path / "work_only-matrices.npz") as refined,
        np.load(tmp_path / "fine-matrices.npz") as coarse,
    ):
        for name in ("H", "Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(fresh[name], refined[name])
        for name in ("H", "Pu", "Pv", "F"):
            np.testing.assert_array_equal(coarse[name], refined[name])
        assert not np.array_equal(coarse["W1/0"], refined["W1/0"])
        assert json.loads(str(refined["settings"]))["work_order"] == 96
    with (
        np.load(tmp_path / "work_fresh-startup.npz") as fresh,
        np.load(tmp_path / "work_only-startup.npz") as refined,
    ):
        for name in ("states", "rates", "changes", "integrals"):
            np.testing.assert_array_equal(fresh[name], refined[name])
    # A load-ratio control must not accidentally reuse the old work.
    # Reference work, magnetic energy and forcing remain bit-identical.
    load_argv = fine_argv.copy()
    load_argv[load_argv.index("--prefix") + 1] = str(tmp_path / "ratio_fresh")
    load_argv += ["--response-conductance", "6.25", "3.75"]
    monkeypatch.setattr(sys, "argv", load_argv)
    refinement.main()
    load_argv[load_argv.index("--prefix") + 1] = str(tmp_path / "ratio_reused")
    load_argv += ["--reuse-assembly", str(tmp_path / "fine-matrices.npz")]
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", load_argv)
        patch.setattr(refinement, "regional_sheet_energy", no_energy)
        patch.setattr(refinement, "reference_fields", no_input_fit)
        refinement.main()
    with (
        np.load(tmp_path / "ratio_fresh-matrices.npz") as fresh,
        np.load(tmp_path / "ratio_reused-matrices.npz") as reused_load,
        np.load(tmp_path / "fine-matrices.npz") as original,
    ):
        for name in ("H", "Pu", "Pv", "F", "W0/0", "W1/0"):
            np.testing.assert_array_equal(fresh[name], reused_load[name])
        for name in ("H", "Pu", "Pv", "F", "W0/0"):
            np.testing.assert_array_equal(original[name], reused_load[name])
        assert not np.array_equal(original["W1/0"], reused_load["W1/0"])
    with (
        np.load(tmp_path / "ratio_fresh-startup.npz") as fresh,
        np.load(tmp_path / "ratio_reused-startup.npz") as reused_load,
        np.load(tmp_path / "fine-startup.npz") as original,
    ):
        for name in ("states", "rates", "changes", "integrals"):
            np.testing.assert_array_equal(fresh[name], reused_load[name])
        np.testing.assert_array_equal(original["initial"], reused_load["initial"])
        assert json.loads(str(reused_load["source_metadata_json"]))["sheet_conductance_S"] == {
            "reference": [5, 3],
            "response": [6.25, 3.75],
            "meaning": "Instantaneous load change for a numerical step-response audit, not a slow-forcing assumption",
        }
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_endpoint_space",
            str(tmp_path / "fine-checkpoint.npz"),
            str(tmp_path / "ratio_reused-matrices.npz"),
            "--prefix",
            str(tmp_path / "wrong_load"),
        ],
    )
    with pytest.raises(ValueError, match="same sheet conductances"):
        endpoint_refinement.main()
    wrong_quadrature = sys.argv.copy()
    wrong_quadrature[2] = str(tmp_path / "work_fresh-matrices.npz")
    monkeypatch.setattr(sys, "argv", wrong_quadrature)
    with pytest.raises(ValueError, match="same energy and work quadratures"):
        endpoint_refinement.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_gap_history",
            str(tmp_path / "compact-checkpoint.npz"),
            "--startup-integrals",
            str(tmp_path / "compact-startup.npz"),
            "--output",
            str(tmp_path / "compact-audit.json"),
        ],
    )
    audit.main()
    report = json.loads((tmp_path / "compact-audit.json").read_text())
    assert report["completed"]
    assert report["requested_checks"] == ["footprint"]
    jump = np.asarray(report["footprint"]["E_phi_jump_V_s_m"])
    assert jump.shape == (2, 180, 3, 3)
    np.testing.assert_array_equal(jump[:, :, 0], 0)
    # A cutoff check uses the same source table and replay, not a table
    # made with different source quadrature. Axisymmetric currents have
    # zero poloidal field, so truncation must change neither side of
    # normal Faraday. These are actual spatial audits, not mocks.
    seed_argv = sys.argv + ["--seed-normal-tolerance", "1e-8"]
    monkeypatch.setattr(sys, "argv", seed_argv)
    audit.main()
    full_field = json.loads((tmp_path / "compact-audit.json").read_text())
    monkeypatch.setattr(sys, "argv", seed_argv + ["--inner-field-degree", "4"])
    audit.main()
    truncated = json.loads((tmp_path / "compact-audit.json").read_text())
    assert truncated["completed"]
    assert truncated["source_metadata"] == full_field["source_metadata"]
    assert truncated["field_evaluation"]["inner_field_degree"] == 4
    assert truncated["field_evaluation"]["inner_table_degree"] == 8
    assert truncated["seed_normal"] == full_field["seed_normal"]
    refined_table = tmp_path / "boundary12.npz"
    np.savez(refined_table, degree=12, tangential=np.zeros((2, 12, k)), **table_metadata)
    monkeypatch.setattr(sys, "argv", seed_argv + ["--inner-table", str(refined_table)])
    audit.main()
    refined = json.loads((tmp_path / "compact-audit.json").read_text())
    assert refined["source_metadata"] == full_field["source_metadata"]
    assert refined["seed_normal"] == full_field["seed_normal"]
    evaluation = refined["field_evaluation"]
    assert evaluation["inner_field_degree"] == evaluation["inner_table_degree"] == 12
    assert evaluation["saved_inner_boundary_table"] == str(table)
    assert evaluation["inner_boundary_table"] == str(refined_table)
    np.savez(
        refined_table,
        degree=12,
        tangential=np.zeros((2, 12, k)),
        **(table_metadata | dict(source_order=64)),
    )
    with pytest.raises(ValueError, match="preserve source_order"):
        audit.main()
    # Independent work integration must use the actual lower and upper
    # fields separately when only the lower table has been refined.
    np.savez(refined_table, degree=12, tangential=np.zeros((2, 12, k)), **table_metadata)
    with np.load(tmp_path / "fresh-D2-assembly.npz") as saved:
        work_data = {name: saved[name] for name in saved.files}
    work_meta = json.loads(str(work_data["assembly_metadata_json"]))
    work_meta["inner_boundary_refinement"]["table"] = str(refined_table)
    work_data["assembly_metadata_json"] = json.dumps(work_meta)
    work_checkpoint = tmp_path / "work-checkpoint.npz"
    np.savez(work_checkpoint, **work_data)
    evaluated_boundaries = set()

    def record_boundary_field(currents, basis, *args, **kwargs):
        field = prepare_boundary(currents, basis, *args, **kwargs)

        def evaluate(points, radius):
            evaluated_boundaries.add((basis.max_degree, radius))
            return field(points, radius)

        return evaluate

    with monkeypatch.context() as patch:
        patch.setattr(work_audit, "prepare_current_boundary_field", record_boundary_field)
        patch.setattr(
            sys,
            "argv",
            [
                "check_mage_work",
                str(work_checkpoint),
                "--potential-orders",
                "64",
                "--current-refinements",
                "1",
                "--boundary-orders",
                "64",
                "--outer-energy-degree",
                "64",
                "--output",
                str(tmp_path / "work-audit.json"),
            ],
        )
        work_audit.main()
        capped_power = json.loads((tmp_path / "work-audit.json").read_text())
        # On identical fixed fields, removing the optional Boris cap
        # increases outward load power but changes no sheet or energy
        # term. This is a load-law check, not a re-solved history.
        work_meta["native"]["boris_speed_m_s"] = None
        work_data["assembly_metadata_json"] = json.dumps(work_meta)
        np.savez(work_checkpoint, **work_data)
        work_audit.main()
        uncapped_power = json.loads((tmp_path / "work-audit.json").read_text())
        for sector in ("potential", "current"):
            assert uncapped_power[sector] == capped_power[sector]
        capped = np.asarray(capped_power["boundary"][0]["power_W"])
        uncapped = np.asarray(uncapped_power["boundary"][0]["power_W"])
        np.testing.assert_array_equal(uncapped[:2], capped[:2])
        assert np.all(uncapped[2] > capped[2])
        # Repeat the independent work integral with an input m=1
        # component and an m=0 state. Orthogonality must also hold in
        # the audit, not just in the assembled equations.
        work_meta["input_order"] = 1
        work_data["assembly_metadata_json"] = json.dumps(work_meta)
        for name in (
            "input/voltage_coefficients",
            "input/tangential_magnetic_coefficients/linear",
        ):
            work_data[name] = higher_input[name]
        np.savez(work_checkpoint, **work_data)
        work_audit.main()
        higher_power = json.loads((tmp_path / "work-audit.json").read_text())
        assert higher_power["longitude_quadrature_points"] == 2
        np.testing.assert_allclose(
            higher_power["boundary"][0]["power_W"], uncapped, rtol=1e-13, atol=1e-9
        )
    assert evaluated_boundaries == {(12, a), (8, R)}
    assert json.loads((tmp_path / "work-audit.json").read_text())["completed"]
    for invalid in (0, 9):
        monkeypatch.setattr(sys, "argv", seed_argv + ["--inner-field-degree", str(invalid)])
        with pytest.raises(SystemExit):
            audit.main()
    monkeypatch.setattr(sys, "argv", reused)
    np.savez(table, degree=8, tangential=np.ones((2, 8, k)))
    with pytest.raises(ValueError, match="both boundary tables"):
        refinement.main()


@pytest.mark.parametrize("polarity", [-1, 1])
def test_footprint_jump_matches_the_full_vector_sheet_law(polarity):
    """Check hemispheres, phases, histories and a variable load."""
    phases, grazing = np.array([0, 1, 2, -1, -2]), np.array([0, 1, -1])
    rng = np.random.default_rng(62)
    grad = rng.normal(size=(2, 5, 3, 2)) * 1e-8
    paired, half = rng.normal(size=(5, 3, 2)) * 1e-8, rng.normal(size=(3, 3, 2)) * 1e-8
    ratio, phi = 0.65, np.array([17, 83, 147, 284])
    conductances, contrast = [[5, 3], [6.25, 2.25]], [0.4, 0.2]
    got = audit.footprint_electric_jumps(
        grad,
        paired,
        half,
        phases=phases,
        grazing_orders=grazing,
        radius_ratio=ratio,
        dipole_moment=polarity,
        conductances=conductances,
        contrast=contrast,
        phi=phi,
    )
    factors = np.array(
        [
            np.sin(abs(m) * np.deg2rad(phi)) if m < 0 else np.cos(m * np.deg2rad(phi))
            for m in phases
        ]
    )
    mu = np.sqrt(1 - ratio) * np.array([1, -1])
    for h in range(2):
        # Independent vector jump: K=rhat cross (b+ - b-)/mu0.
        bphi = (1 if h == 0 else -1) * np.einsum("msl,mp->psl", paired, factors)
        bphi -= np.einsum("msl,mp->psl", half, factors[[0, 1, 3]])
        bphi /= np.sqrt(ratio)
        btheta = -np.einsum("msl,mp->psl", grad[h], factors)
        dK = np.stack((np.zeros_like(bphi), -bphi, btheta)) / MU0
        direction = polarity * np.array([2 * mu[h], np.sqrt(ratio), 0])
        direction /= np.linalg.norm(direction)
        for load in range(2):
            eta = conductance_to_resistance(*conductances[load])
            tensor = perpendicular_resistance_tensor(*eta, direction)
            expected = np.einsum("cd,dps->cps", tensor, dK[..., load])
            if load:
                expected /= (
                    1
                    + contrast[0] * mu[h]
                    + contrast[1] * np.sqrt(ratio) * np.cos(np.deg2rad(phi))
                )[None, :, None]
            np.testing.assert_allclose(got[h, ..., load], expected[2], rtol=3e-14, atol=2e-18)


@pytest.mark.parametrize("hall_ratio", [0.6, 0.36])
def test_load_switch_retains_or_breaks_initial_interface_compatibility(hall_ratio):
    """Changing Hall/Pedersen ratio breaks an old compatible trace.

    If g=[grad_theta(u)] and b=[B_phi], the old compatibility is
    g=(etaH0/etaP0)*h_r*b. Substitution into the new law leaves
    [E_phi]_1=(etaH1-etaP1*etaH0/etaP0)*h_r*b/mu0.
    A common conductance scale preserves compatibility, a changed
    ratio does not. No spatial discretization appears in this fact.
    """
    ratio, moment = 0.65, -1
    paired = np.full((1, 1, 2), 3e-8)
    half = np.zeros_like(paired)
    mu = np.sqrt(1 - ratio) * np.array([1, -1])
    hr = -2 * mu / np.sqrt(1 + 3 * mu**2)
    b = np.array([1, -1]) * paired[0, 0, 0] / np.sqrt(ratio)
    g = np.broadcast_to((0.6 * hr * b)[:, None, None, None], (2, 1, 1, 2))
    conductances = [[5, 3], [6.25, 6.25 * hall_ratio]]
    got = audit.footprint_electric_jumps(
        g,
        paired,
        half,
        phases=[0],
        grazing_orders=[0],
        radius_ratio=ratio,
        dipole_moment=moment,
        conductances=conductances,
        contrast=[0, 0],
        phi=[0],
    )
    np.testing.assert_allclose(got[..., 0], 0, atol=1e-18)
    etaP1, etaH1 = conductance_to_resistance(*conductances[1])
    expected = (etaH1 - 0.6 * etaP1) * hr * b / MU0
    np.testing.assert_allclose(got[:, 0, 0, 1], expected, atol=1e-18)
    if hall_ratio != 0.6:
        assert np.all(abs(expected) > 1e-4)


def test_startup_replay_preserves_affine_forcing_and_exactly_coupled_blocks():
    """A nilpotent block has a finite polynomial exponential.

    Retain a tiny nonzero coupling and a completely disconnected zero
    block; changing metric only changes exponential coordinates.
    The affine change is t*r0+t²*A*r0/2 here, with r0=A*x0+f.
    A nonzero stationary coordinate must still contribute t*x0
    to the time integral.
    """
    operators = np.zeros((2, 4, 4))
    operators[:, 0, 1] = [2, -0.7]
    operators[:, 1, 2] = [1e-20, 0]
    metric = np.array([[3, 0.2, 0, 0], [0.2, 2, 0, 0], [0, 0, 4, 0], [0, 0, 0, 5]])
    initial = np.array([[1, 2], [3, 4], [1e20, -2e20], [4, -3]], dtype=float)
    forcing = np.array([5, 6, 0, 0], dtype=float)
    times = np.array([0, 1e-6, 0.01, 0.7])
    state, rate, change, integral = held_startup(operators, metric, forcing, initial, times)
    np.testing.assert_array_equal(state[:, 0], initial)
    for load, A in enumerate(operators):
        expected = initial[:, load, None] + (A @ initial[:, load] + forcing)[:, None] * times
        expected += (A @ A @ initial[:, load] + A @ forcing)[:, None] * times**2 / 2
        np.testing.assert_allclose(state[..., load], expected, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(
            rate[..., load], A @ expected + forcing[:, None], rtol=2e-14, atol=2e-14
        )
        r0 = A @ initial[:, load] + forcing
        exact_change = r0[:, None] * times + (A @ r0)[:, None] * times**2 / 2
        exact_integral = (
            initial[:, load, None] * times
            + r0[:, None] * times**2 / 2
            + (A @ r0)[:, None] * times**3 / 6
        )
        np.testing.assert_allclose(change[..., load], exact_change, rtol=3e-14, atol=1e-25)
        np.testing.assert_allclose(integral[..., load], exact_integral, rtol=3e-14, atol=1e-25)
        np.testing.assert_allclose(
            change[..., load],
            A @ integral[..., load] + forcing[:, None] * times,
            rtol=3e-14,
            atol=1e-25,
        )


def test_startup_replay_keeps_an_exact_equilibrium_under_metric_coordinates():
    """Retain exact cancellation before changing metric coordinates."""
    A = np.array([[-2.0, 1], [0.5, -1]])
    x0 = np.array([1.0, 2])
    initial = np.column_stack((x0, x0))
    times = np.array([0, 1e-8, 0.01, 2])
    state, rate, change, integral = held_startup(
        np.stack((A, A)), np.array([[1e6, 10], [10, 1]]), -A @ x0, initial, times
    )
    np.testing.assert_array_equal(state, np.broadcast_to(initial[:, None], state.shape))
    np.testing.assert_array_equal(rate, 0)
    np.testing.assert_array_equal(change, 0)
    np.testing.assert_array_equal(integral, initial[:, None] * times[None, :, None])


def test_interval_replay_keeps_the_selected_input_knot_and_initial_state():
    """A later driven interval is not equilibrium startup."""
    times = np.array([10.0, 11.0, 12.0, 14.0])
    state = np.arange(8.0).reshape(2, 4)
    saved = {
        "times": times,
        "input/time_seconds": np.array([10.0, 12.0, 14.0, 16.0]),
        "assembly_metadata_json": "{}",
        "1/reference": state,
        "1/response": 2 * state,
    }
    replay = dict(
        source_metadata_json="{}",
        input_interval_index=1,
        initial=np.stack((state[:, 2], 2 * state[:, 2]), axis=-1),
        offsets=np.array([0.0, 0.1, 2.0]),
        states=np.ones((2, 3, 2)),
        rates=np.full((2, 3, 2), 7.0),
        integrals=np.full((2, 3, 2), 3.0),
        changes=np.full((2, 3, 2), 4.0),
    )
    samples, electric, magnetic = startup_samples(saved, "1/", replay, integrated=False)
    assert [s["time_seconds"] for s in samples] == [12.0, 12.1, 14.0]
    assert [s["rate_side"] for s in samples] == ["right", "interior", "left"]
    assert all(s["input_interval_index"] == 1 for s in samples)
    np.testing.assert_array_equal(electric, replay["states"])
    np.testing.assert_array_equal(magnetic, replay["rates"])
    _, electric, magnetic = startup_samples(saved, "1/", replay)
    np.testing.assert_array_equal(electric, replay["integrals"])
    np.testing.assert_array_equal(magnetic, replay["changes"])
    replay["input_interval_index"] = 0
    with pytest.raises(ValueError, match="unchanged checkpoint"):
        startup_samples(saved, "1/", replay)


@pytest.mark.parametrize("sample_kind", ["history", "startup", "integrated"])
@pytest.mark.parametrize("direct_potential", [False, True])
def test_saved_volume_callbacks_match_analytic_potential_and_ideal_sheet(
    tmp_path, monkeypatch, sample_kind, direct_potential
):
    """Use u=U*cos(theta), v=0 and no current-source coordinates.

    In the gap V=a^3 U (r^-2-r/R^3)*cos(theta)/3. Below it,
    continuity of Br fixes the regular potential. Their jump gives
    K_phi=U*sin(theta)/mu0, so E_phi=etaP*K_phi and the Hall
    field is etaH*K_phi*(h_r*theta_hat-h_theta*rhat).
    The analytic fields test the audit's state ordering, sheet signs,
    radial electric component and all time-sided rate columns.
    """
    integrated = sample_kind == "integrated"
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
    Pv = np.eye(8)
    currents = DipoleCurrentBasis(2, 0, inner_radius=a, outer_radius=R, dipole_moment=M)
    nu, nv, k = Pu.shape[1], Pv.shape[1], currents.coefficient_count
    times = np.array([0, 0.4, 1.0])
    states = np.zeros((nu + k + 2 + nv, 3, 2))
    rates = np.zeros_like(states)
    states[0] = np.array([[3, 5], [4, 7], [6, 8]]) * 1e-8
    rates[0] = np.array([[2, 3], [7, 11], [17, 19]]) * 1e-9
    forcing = np.zeros((states.shape[0], 3))
    forcing[0] = [1e-9, 4e-9, 0]
    selected = [0, 1, 1, 2]
    U = states[0, selected]
    Udot = rates[0, selected].copy()
    Udot[1] -= 3e-9  # Left rate at the interior held-input knot.
    boundary = tmp_path / "boundary.npz"
    np.savez(boundary, degree=16, tangential=np.zeros((2, 16, k)))
    volume = tmp_path / "volume.npz"
    np.savez(volume, radii=[a, 8e6, R], radial=np.zeros((3, 8, k)), tangential=np.zeros((3, 8, k)))
    meta = dict(
        native=dict(
            inner_radius_m=a,
            outer_radius_m=R,
            dipole_moment_T_m3=M,
            load_mass_density_kg_m3=1e-18,
            boris_speed_m_s=1e6,
        ),
        input_degree=2,
        input_order=0,
        current_degree=2,
        current_source_order=16,
        longitude_order=0,
        current_field_degree=8,
        table=str(volume),
        model_assumptions=dict(neutral_wind="Zero in the reference and response"),
        settings=dict(
            trace_space="regional",
            inner_degree=1,
            cap_degree=1,
            continuation=8,
            trace_quadrature=32,
            grazing_order=0,
            conductance_contrast=[0.4, 0.2],
            boundary_table=str(boundary),
            outer_trace_space="harmonic",
            outer_degree=8,
        ),
        sheet_conductance_S=dict(reference=[5, 3], response=[6.25, 2.25]),
        inner_boundary_refinement=dict(table=str(boundary)),
    )
    if sample_kind == "history":
        # An ordinary assembly uses its common boundary table;
        # only a separately refined lower trace has this extra key.
        del meta["inner_boundary_refinement"]
        meta["boundary_source_order"] = 32
    checkpoint = tmp_path / "saved.npz"
    potential = np.zeros((2, basis.coefficient_count, states.shape[0]))
    potential[0, :, :nu], potential[1, :, -nv:] = Pu, Pv
    energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)[1]
    flat = potential.reshape(-1, states.shape[0])
    np.savez(
        checkpoint,
        assembly_metadata_json=json.dumps(meta),
        times=times,
        **{
            "1/Pu": Pu,
            "1/Pv": Pv,
            "1/H": flat.T @ energy(potential).reshape(flat.shape),
            "1/forcing": forcing,
            "input/time_seconds": times,
            "input/voltage_coefficients": np.array([[0, 0, 0], [2e3, 3e3, 7e3]]),
            "input/tangential_magnetic_coefficients/linear": np.zeros((2, 2, 3)),
            "1/reference": states[..., 0],
            "1/response": states[..., 1],
            "1/reference_rate": rates[..., 0],
            "1/response_rate": rates[..., 1],
        },
    )
    if sample_kind != "history":
        offsets = np.array([0, 1e-8, 0.2, 0.4])
        integrals = np.zeros((states.shape[0], offsets.size, 2))
        changes = np.zeros_like(integrals)
        changes[0] = offsets[:, None] * rates[0, 0]
        integrals[0] = offsets[:, None] * states[0, 0] + offsets[:, None] ** 2 * rates[0, 0] / 2
        startup_states = states[:, :1] + changes
        startup_rates = np.broadcast_to(rates[:, :1], changes.shape)
        U, Udot = (
            (integrals[0], changes[0]) if integrated else (startup_states[0], startup_rates[0])
        )
        replay = tmp_path / "startup.npz"
        np.savez(
            replay,
            source_metadata_json=json.dumps(meta),
            initial=states[:, 0],
            offsets=offsets,
            integrals=integrals,
            changes=changes,
            states=startup_states,
            rates=startup_rates,
        )

    def check_fields(rate, sheet, grid, radii, **kwargs):
        t, p = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
        factor = a**3 / 3
        expected = factor * np.stack(
            (
                (1 / R**3 + 2 / radii**3) * np.cos(t),
                (1 / radii**3 - 1 / R**3) * np.sin(t),
                np.zeros_like(t),
            )
        )
        np.testing.assert_allclose(
            rate(grid, radii), expected[..., None, None] * Udot, rtol=1e-12, atol=1e-23
        )
        direction = -np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
        direction /= np.linalg.norm(direction, axis=0)
        E = sheet(grid)
        np.testing.assert_allclose(np.einsum("cp,cpsl->psl", direction, E), 0, atol=1e-18)
        for load, name in enumerate(("reference", "response")):
            etaP, etaH = conductance_to_resistance(*meta["sheet_conductance_S"][name])
            Kphi = np.sin(t)[:, None] * U[:, load] / MU0
            expected = np.stack((-etaH * direction[1], etaH * direction[0], np.full(t.size, etaP)))
            expected = expected[..., None] * Kphi
            if load:
                expected /= (1 + 0.4 * np.cos(t) + 0.2 * np.sin(t) * np.cos(p))[None, :, None]
            np.testing.assert_allclose(E[..., load], expected, rtol=2e-14, atol=1e-18)
        seeds = SphericalGrid(theta=[32, 59, 126, 151], phi=grid.phi)
        expected = (2 + (a / R) ** 3) / 3 * np.cos(np.deg2rad(seeds.theta))
        np.testing.assert_allclose(rate(seeds, a)[0], expected[:, None, None] * Udot, rtol=1e-12)
        return {
            "tested_callback_fields": True,
            "curl_B_rate_T_per_s_m": np.zeros((3, grid.size) + Udot.shape),
            # Checked callback values also exercise report serialization
            # and the distinction between E and its time integral.
            "electric_field_V_m": E,
            "parallel_electric_V_m": np.einsum("cp,cpsl->psl", direction, E),
        }

    monkeypatch.setattr(audit, "dipole_faraday_residuals", check_fields)
    output = tmp_path / "audit.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mage_gap_history",
            str(checkpoint),
            "--output",
            str(output),
            "--volume",
            "--loop-orders",
            "4",
            "--seed-loop-orders",
            "4",
            "--endpoints",
            "--boundary-traces",
            "--seed-normal-tolerance",
            "1e-8",
        ],
    )
    if sample_kind != "history":
        option = "--startup-integrals" if integrated else "--startup-rates"
        monkeypatch.setattr(sys, "argv", sys.argv + [option, str(replay), "--source-order", "24"])
    else:
        monkeypatch.setattr(sys, "argv", sys.argv + ["--seed-offsets", "-0.05", "0", "0.05"])
    if direct_potential:
        monkeypatch.setattr(
            sys,
            "argv",
            sys.argv
            + ["--direct-potential-tolerance", "1e-9", "--potential-heights", "0", "100", "10000"],
        )
    original_quadrature = audit.dipole_ribbon_quadrature

    def check_saved_normals(*args, **kwargs):
        partial = json.loads(output.read_text())
        assert not partial["completed"]
        assert "normal_residual" in partial["endpoints"]
        assert "mapped_electric" not in partial["endpoints"]
        return original_quadrature(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(audit, "dipole_ribbon_quadrature", check_saved_normals)
        audit.main()
    report = json.loads(output.read_text())
    assert report["completed"]
    assert all(name in report for name in report["requested_checks"])
    if sample_kind == "history" and direct_potential:
        # The magnetic-only route must really differentiate each
        # physical field, independently of the mocked Faraday callback.
        magnetic_output = tmp_path / "magnetic.json"
        previous_argv = sys.argv
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_mage_gap_history",
                str(checkpoint),
                "--output",
                str(magnetic_output),
                "--magnetic-only",
                "--direct-current-order",
                "8",
                "--current-field-degree",
                "10",
                "--direct-potential-tolerance",
                "1e-9",
            ],
        )
        audit.main()
        magnetic_report = json.loads(magnetic_output.read_text())
        assert magnetic_report["completed"]
        assert magnetic_report["requested_checks"] == ["footprint", "magnetic_only"]
        assert "volume" not in magnetic_report
        magnetic = magnetic_report["magnetic_only"]
        assert magnetic["field_parts"] == [
            "potential",
            "regular_current",
            "paired_sheet",
            "grazing_sheet",
        ]
        np.testing.assert_array_equal(np.asarray(magnetic["field_T_per_s"])[:, :, 1:], 0)
        np.testing.assert_array_equal(magnetic["source_T_per_s_m"], 0)
        np.testing.assert_allclose(magnetic["residual_T_per_s_m"], 0, atol=1e-24)
        np.testing.assert_allclose(magnetic["divergence_T_per_s_m"], 0, atol=1e-24)
        assert magnetic_report["field_evaluation"]["current_field_degree"] == 10
        assert magnetic_report["source_metadata"]["current_field_degree"] == 8
        layers_argv = list(sys.argv)
        i = layers_argv.index("--direct-current-order")
        del layers_argv[i : i + 4]
        layers_argv += ["--current-field", "layers"]
        monkeypatch.setattr(sys, "argv", layers_argv)
        audit.main()
        layers = json.loads(magnetic_output.read_text())
        assert layers["field_evaluation"]["current_field_degree"] is None
        assert "regular_current_curl_spectrum" not in layers["magnetic_only"]
        for name in ("field_T_per_s", "curl_T_per_s_m", "divergence_T_per_s_m"):
            np.testing.assert_array_equal(layers["magnetic_only"][name], magnetic[name])
        boundary_argv = layers_argv.copy()
        boundary_argv[boundary_argv.index("--magnetic-only")] = "--boundary-traces"
        monkeypatch.setattr(
            sys,
            "argv",
            boundary_argv
            + [
                "--kelvin-images",
                "--image-order",
                "48",
                "--boundary-probe",
                "42",
                "37",
                "--boundary-probe",
                "122",
                "71",
            ],
        )
        audit.main()
        boundary = json.loads(magnetic_output.read_text())
        assert boundary["completed"]
        assert boundary["requested_checks"] == ["footprint", "boundary_traces"]
        assert boundary["field_evaluation"]["current_layers"]["image_degree"] is None
        assert boundary["field_evaluation"]["current_layers"]["image_order"] == 48
        assert boundary["boundary_traces"]["theta_deg"] == [23, 61, 119, 157, 42, 122]
        assert boundary["boundary_traces"]["phi_deg"] == [17, 73, 153, 291, 37, 71]
        for actual, expected in zip(
            boundary["boundary_traces"]["boundaries"],
            report["boundary_traces"]["boundaries"],
            strict=True,
        ):
            np.testing.assert_array_equal(actual["current_normal"], 0)
            np.testing.assert_array_equal(actual["current_difference"], 0)
            # Extra points change adaptive batching, not the field;
            # compare on its scale, not relative to roundoff residuals.
            np.testing.assert_allclose(
                np.asarray(actual["total_difference"])[:, :4],
                expected["total_difference"],
                rtol=0,
                atol=8 * np.finfo(float).eps * np.max(abs(Udot)),
            )

        # Direct boundary laws must not load or report a harmonic trace
        # that they never use. Shared-evaluator agreement is explicitly
        # labelled as a construction check, not independent convergence.
        def no_harmonic_boundary(*args, **kwargs):
            pytest.fail("Direct boundary laws must use the direct trace in this comparison.")

        with monkeypatch.context() as patch:
            patch.setattr(audit, "prepare_current_boundary_field", no_harmonic_boundary)
            patch.setattr(sys, "argv", boundary_argv + ["--current-boundary", "layers"])
            audit.main()
        shared = json.loads(magnetic_output.read_text())
        assert shared["boundary_traces"]["shared_current_evaluator"]
        assert shared["boundary_traces"]["current_boundary"] == "layers"
        assert shared["field_evaluation"]["inner_boundary_table"] is None
        for trace in shared["boundary_traces"]["boundaries"]:
            np.testing.assert_array_equal(trace["current_normal"], 0)
            np.testing.assert_array_equal(trace["current_difference"], 0)
        monkeypatch.setattr(sys, "argv", previous_argv)
    normal = report["seed_normal"]
    angular_offsets = [-0.05, 0, 0.05] if sample_kind == "history" else [0]
    assert normal["colatitude_offsets_deg"] == angular_offsets
    assert len(normal["theta_deg"]) == 4 * len(angular_offsets)
    assert report["volume"]["tested_callback_fields"]
    electric_key = "electric_integral_V_s_m" if integrated else "electric_field_V_m"
    parallel_key = "parallel_electric_integral_V_s_m" if integrated else "parallel_electric_V_m"
    electric = np.asarray(report["volume"][electric_key])
    assert electric.shape == (3, 4) + U.shape
    np.testing.assert_allclose(report["volume"][parallel_key], 0, atol=1e-18)
    if integrated:
        assert "electric_field_V_m" not in report["volume"]
        np.testing.assert_array_equal(electric[:, :, 0], 0)
    unit = "T_m" if integrated else "T_per_s_m"
    np.testing.assert_array_equal(report["volume"][f"ampere_source_{unit}"], 0)
    np.testing.assert_array_equal(report["volume"][f"ampere_residual_{unit}"], 0)
    if direct_potential:
        for check in report["potential_probes"]["checks"]:
            np.testing.assert_allclose(check["difference"], 0, atol=1e-12 * np.max(abs(Udot)))
        assert report["field_evaluation"]["direct_quadrature"]["calls"] > 0
    assert report["field_evaluation"]["source_order"] == (16 if sample_kind == "history" else 24)
    assert report["field_evaluation"]["boundary_source_order"] == (
        32 if sample_kind == "history" else 24
    )
    assert report["field_evaluation"]["source_order_origin"] == (
        "checkpoint" if sample_kind == "history" else "explicit override"
    )
    loops = report["gap_loops"]
    assert loops["units"] == ("Wb" if integrated else "Wb/s")
    assert loops["axes"] == ["patch", "sample", "total_state"]
    theta, radius = np.deg2rad(loops["theta_deg"]), np.asarray(loops["radii_m"])
    width = np.deg2rad(loops["half_width_degrees"])
    # Integrate the analytic l=1 radial field exactly over each patch.
    angular_integral = width * (np.sin(theta + width) ** 2 - np.sin(theta - width) ** 2)
    expected_flux = a**3 / 3 * (radius**2 / R**3 + 2 / radius) * angular_integral
    loop = loops["checks"][0]
    flux, circulation = np.asarray(loop["magnetic_flux"]), np.asarray(loop["electric_circulation"])
    np.testing.assert_allclose(flux, expected_flux[:, None, None] * Udot, rtol=2e-13, atol=1e-16)
    np.testing.assert_array_equal(loop["residual"], flux + circulation)
    # These prescribed state/rate pairs do not obey induction. Keep
    # that defect; circulation must not vanish by construction.
    assert abs(flux + circulation).max() > 1e-3
    if integrated:
        np.testing.assert_array_equal(flux[:, 0], 0)
        np.testing.assert_array_equal(circulation[:, 0], 0)
    seed_loops = report["seed_loops"]
    assert seed_loops["orientation"] == [1, 1, -1, 1]
    assert seed_loops["units"] == loops["units"]
    # Independently integrated gap circulation must carry the seed
    # defect, with reversed orientation on the southern closed patch.
    np.testing.assert_allclose(
        seed_loops["checks"][0]["transported_residual"], loop["residual"], rtol=2e-9, atol=1e-12
    )
    np.testing.assert_allclose(
        seed_loops["checks"][0]["newton_magnetic_flux"],
        seed_loops["checks"][0]["magnetic_flux"],
        rtol=2e-9,
        atol=1e-12,
    )
    for boundary in report["boundary_traces"]["boundaries"]:
        assert boundary["potential_jump_enforced"] == (
            direct_potential and boundary["radius_m"] == a
        )
        for name in ("potential_difference", "current_difference", "total_difference"):
            np.testing.assert_allclose(boundary[name], 0, atol=2e-13 * np.max(abs(Udot)))
    energy = report["potential_energy_reconstruction"]
    np.testing.assert_allclose(
        energy["physical_metric"], energy["volume_continuation"], rtol=1e-12
    )
    if integrated:
        energy_output = tmp_path / "energy.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_mage_energy",
                str(checkpoint),
                str(replay),
                "--offsets",
                "0",
                "0.2",
                "--orders",
                "32",
                "64",
                "--output",
                str(energy_output),
            ],
        )
        energy_audit.main()
        energy_report = json.loads(energy_output.read_text())
        # Every chosen field is a positive multiple of u=cos(theta).
        # Its harmonic energy is independent of the Newton quadrature.
        np.testing.assert_allclose(energy_report["saved_normalized_gram"], 1, atol=2e-14)
        coarse, fine = energy_report["checks"]
        assert fine["max_absolute_difference"] < coarse["max_absolute_difference"]
        assert fine["max_absolute_difference"] < 1e-4
        assert {field["load"] for field in energy_report["fields"]} == {"reference", "response"}
    seed = report["seed_normal"]
    expected_seed = (2 + (a / R) ** 3) / 3 * np.cos(np.deg2rad(seed["theta_deg"]))
    np.testing.assert_allclose(
        seed["direct_normal"], expected_seed[:, None, None] * Udot, rtol=2e-12, atol=1e-23
    )
    np.testing.assert_allclose(
        seed["direct_normal"], seed["harmonic_normal"], rtol=2e-12, atol=1e-23
    )
    endpoints = report["endpoints"]
    assert endpoints["indices"] == list(range(9))
    t = np.deg2rad(np.asarray(endpoints["theta_deg"])[1, :6])
    voltage = np.array([2e3, 2e3, 3e3, 3e3])
    if sample_kind != "history":
        voltage = 2e3 * (offsets if integrated else np.ones_like(offsets))
    expected = np.stack((-1.5 * np.sin(t) ** 2, 3 * np.sin(t) * np.cos(t), np.zeros_like(t))) / R
    required = np.asarray(endpoints["required_electric"])
    np.testing.assert_allclose(
        required[:, :6],
        np.broadcast_to(
            expected[..., None, None] * voltage[None, None, :, None], required[:, :6].shape
        ),
        rtol=2e-13,
        atol=1e-18,
    )
    radial = np.asarray(endpoints["normal_magnetic"])
    np.testing.assert_allclose(
        radial[1, :6], (a / R) ** 3 * np.cos(t)[:, None, None] * Udot, rtol=2e-12, atol=1e-23
    )
    # A prescribed gradient E has zero surface curl. It still must
    # match the gap's endpoint mapping; normal Faraday alone is not
    # a complete upper-boundary test for this manufactured history.
    np.testing.assert_allclose(np.asarray(endpoints["normal_curl"])[1, :6], 0, atol=1e-19)
    assert abs(np.asarray(endpoints["electric_residual"])).max() > 1e-5
    if sample_kind == "startup" and direct_potential:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_mage_gap_history",
                str(checkpoint),
                "--output",
                str(output),
                "--startup-rates",
                str(replay),
                "--endpoints",
                "--endpoint-indices",
                "1",
                "7",
                "--direct-potential-tolerance",
                "1e-9",
                "--source-order",
                "24",
            ],
        )
        audit.main()
        subset = json.loads(output.read_text())["endpoints"]
        assert subset["indices"] == [1, 7]
        for name in (
            "required_electric",
            "mapped_electric",
            "electric_residual",
            "normal_magnetic",
            "normal_curl",
            "normal_residual",
        ):
            np.testing.assert_allclose(
                subset[name], np.asarray(endpoints[name])[:, [1, 7]], rtol=3e-10, atol=1e-18
            )
        # The common reconstruction is also usable by the entire E
        # mapping, not only by a separate magnetic-only diagnostic.
        harmonic_argv = sys.argv.copy()
        monkeypatch.setattr(sys, "argv", harmonic_argv + ["--current-field", "layers"])
        audit.main()
        layer_subset = json.loads(output.read_text())["endpoints"]
        for name in ("required_electric", "mapped_electric", "normal_magnetic", "normal_curl"):
            np.testing.assert_allclose(layer_subset[name], subset[name], rtol=3e-10, atol=1e-18)
        # Refine boundary and volume quadratures independently. Using
        # a direct boundary must not silently replace the volume table.
        monkeypatch.setattr(sys, "argv", harmonic_argv + ["--current-boundary", "layers"])
        audit.main()
        mixed = json.loads(output.read_text())
        assert mixed["field_evaluation"]["current_field"] == "harmonic"
        assert mixed["field_evaluation"]["current_boundary"] == "layers"
        assert mixed["field_evaluation"]["current_field_degree"] == 8
        for name in ("required_electric", "mapped_electric", "normal_magnetic", "normal_curl"):
            np.testing.assert_allclose(
                mixed["endpoints"][name], subset[name], rtol=3e-10, atol=1e-18
            )
        monkeypatch.setattr(sys, "argv", harmonic_argv)
        # Normal Faraday is an independent boundary equation. Its
        # focused check must not construct or sample a gap ribbon.
        normal_argv = sys.argv.copy()
        normal_argv[normal_argv.index("--endpoints")] = "--endpoint-normals"

        def no_ribbon(*args, **kwargs):
            pytest.fail("The endpoint-normal check must not integrate a ribbon.")

        boundary_point_counts = {a: 0, R: 0}
        prepare_boundary = audit.prepare_current_boundary_field

        def counted_boundary(*args, **kwargs):
            field = prepare_boundary(*args, **kwargs)

            def evaluate(points, radius):
                boundary_point_counts[radius] += points.size
                return field(points, radius)

            return evaluate

        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", normal_argv)
            patch.setattr(audit, "dipole_ribbon_quadrature", no_ribbon)
            patch.setattr(audit, "prepare_current_boundary_field", counted_boundary)
            audit.main()
        # Ribbons 1 and 7 have three sheet endpoints and one upper
        # endpoint. Each law is evaluated at the endpoint itself and
        # the sixteen points of the eighth-order surface-curl stencil.
        assert boundary_point_counts == {a: 51, R: 17}
        focused = json.loads(output.read_text())
        assert focused["completed"]
        assert focused["requested_checks"] == ["footprint", "endpoint_normals"]
        assert "endpoints" not in focused
        np.testing.assert_array_equal(
            focused["endpoint_normals"]["boundary_electric"][1], subset["required_electric"]
        )
        for name in ("normal_magnetic", "normal_curl", "normal_residual"):
            np.testing.assert_array_equal(focused["endpoint_normals"][name], subset[name])

        # Surface flux is known analytically. The prescribed rates do
        # not solve Faraday: an independent loop test must retain that
        # defect, not infer magnetic flux from the electric circulation.
        def no_derivative(*args, **kwargs):
            pytest.fail("The patch test must not differentiate E.")

        loop_argv = [v for v in normal_argv if v != "--endpoint-normals"]
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", loop_argv + ["--endpoint-loop-orders", "8", "12"])
            patch.setattr(audit, "dipole_ribbon_quadrature", no_ribbon)
            patch.setattr(audit, "surface_electric_curl", no_derivative)
            audit.main()
        loop_report = json.loads(output.read_text())
        assert "endpoint_normals" not in loop_report
        loop = loop_report["endpoint_loops"]
        t, radii = np.deg2rad(loop["theta_deg"]), np.asarray(loop["radii_m"])
        w = np.deg2rad(loop["half_width_degrees"])
        expected = a**3 / 3 * (1 / R**3 + 2 / radii**3) * radii**2 * w
        expected *= np.sin(t + w) ** 2 - np.sin(t - w) ** 2
        for check in loop["checks"]:
            flux = np.asarray(check["magnetic_flux"])
            circulation = np.asarray(check["electric_circulation"])
            np.testing.assert_allclose(flux, expected[..., None, None] * Udot, rtol=2e-10)
            np.testing.assert_array_equal(check["residual"], flux + circulation)
            assert abs(flux + circulation).max() > 1e-3
    if integrated:
        assert report["balance"] == "time-integrated"
        assert report["field_evaluation"]["units"] == "T"
        assert [v["offset_seconds"] for v in report["samples"]] == offsets.tolist()
        np.testing.assert_array_equal(report["footprint"]["E_phi_jump_V_s_m"], 0)
    else:
        expected_sides = (
            ["right", "interior", "interior", "left"]
            if sample_kind == "startup"
            else ["right", "left", "right", "left"]
        )
        assert [v["rate_side"] for v in report["samples"]] == expected_sides
        np.testing.assert_array_equal(report["footprint"]["E_phi_jump_V_m"], 0)
    if integrated:

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(audit, "dipole_faraday_residuals", interrupt)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "check_mage_gap_history",
                str(checkpoint),
                "--output",
                str(output),
                "--startup-integrals",
                str(replay),
                "--volume",
            ],
        )
        with pytest.raises(KeyboardInterrupt):
            audit.main()
        partial = json.loads(output.read_text())
        assert not partial["completed"]
        assert partial["requested_checks"] == ["footprint", "volume"]
        assert "footprint" in partial and "volume" not in partial
