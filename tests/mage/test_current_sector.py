"""Selected sectors must reproduce the full physical assembly."""

import json
import sys

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import MU0
from scripts.tools import check_mage_current_sector as sector
from scripts.tools import check_mage_footprints as footprints
from scripts.tools.check_gap_reconstruction import main as prepare_green_table
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_reconstruction import main as reconstruct
from scripts.tools.check_regional_traces import regional_potential_traces, regional_sheet_energy

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


@pytest.mark.parametrize("closed_degree,cap_degree", [(2, 2), (4, 2), (2, 4), (4, 4)])
def test_sector_driver_reproduces_the_full_physical_problem(
    tmp_path, monkeypatch, closed_degree, cap_degree
):
    """Retain Hall coupling, both spheres and input timing."""
    a, R, M = 1.3, 2.4, -1e-6
    reference = tmp_path / "reference"
    times = np.array([0, 0.001, 0.003])
    native = dict(
        inner_radius_m=a,
        outer_radius_m=R,
        dipole_moment_T_m3=M,
        load_mass_density_kg_m3=1e-12,
        boris_speed_m_s=1000,
        time_seconds=times.tolist(),
    )
    reference.with_suffix(".json").write_text(
        json.dumps(dict(native=native, input_degree=3, input_order=1, assumptions={}))
    )
    basis = SHBasis(3, 1)
    voltage = np.zeros((basis.coefficient_count, times.size))
    voltage[basis.n == 1] = np.array([[0.02, -0.01, 0], [0.01, 0.03, 0], [-0.01, 0.02, 0]])
    np.savez(
        reference.with_suffix(".npz"),
        **{
            "input/time_seconds": times,
            "input/voltage_coefficients": voltage,
            "input/tangential_magnetic_coefficients/linear": np.zeros((2,) + voltage.shape),
        },
    )
    common = [
        "--inner-radius",
        str(a),
        "--outer-radius",
        str(R),
        f"--dipole-moment={M}",
        "--degree",
        "8",
        "--max-order",
        "1",
        "--panels",
        "4",
        "--green-order",
        "16",
        "--source-order",
        "24",
    ]
    full, pair = tmp_path / "full.npz", tmp_path / "pair.npz"
    prepare_green_table([*common, "--current-degree", "1", "--output", str(full)])
    prepare_green_table(
        [*common, "--current-degree", "3", "--fourier-order", "1", "--output", str(pair)]
    )
    full_boundary, pair_boundary = tmp_path / "full-boundary.npz", tmp_path / "pair-boundary.npz"
    prepare_green_table(
        [*common, "--current-degree", "1", "--boundary-only", "--output", str(full_boundary)]
    )
    prepare_green_table(
        [
            *common,
            "--current-degree",
            "3",
            "--fourier-order",
            "1",
            "--boundary-only",
            "--output",
            str(pair_boundary),
        ]
    )
    prefix = tmp_path / "parent"
    reconstruct(
        [
            str(reference),
            "--table",
            str(full),
            "--boundary-table",
            str(full_boundary),
            "--boundary-singularities",
            "--continuation",
            "16",
            "--outer-degree",
            "4",
            "--outer-trace-space",
            "equatorial",
            "--boundary-order",
            "32",
            "--trace-space",
            "regional",
            "--inner-degree",
            "2",
            "--cap-degree",
            "2",
            "--cap-coordinates",
            "polar-weighted",
            "--closed-coordinates",
            "sine-graded",
            "--trace-quadrature",
            "48",
            "--trace-energy-order",
            "64",
            "--grazing-order",
            "1",
            "--energy-degree",
            "32",
            "--energy-panels",
            "4",
            "--energy-angular",
            "24",
            "--energy-radial",
            "4",
            "--conductance-contrast",
            "0.4",
            "0",
            "--pedersen-scale",
            "1.25",
            "--hall-scale",
            "0.75",
            "--assembly-only",
            "--output",
            str(prefix),
        ]
    )
    checkpoint = tmp_path / "parent-assembly.npz"
    with np.load(checkpoint) as saved:
        arrays = {name: saved[name] for name in saved.files}
    meta = json.loads(str(arrays["assembly_metadata_json"]))
    meta["inner_boundary_refinement"] = dict(table=str(full_boundary), boundary_order=32)
    arrays["assembly_metadata_json"] = json.dumps(meta)
    np.savez(checkpoint, **arrays)
    # This test checks independent physical assembly, not the observer.
    measure = sector.measure_sector
    monkeypatch.setattr(sector, "measure_sector", lambda *args, **kwargs: {})
    output = tmp_path / "sector.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "check_mage_current_sector",
            str(checkpoint),
            str(pair),
            str(pair_boundary),
            str(pair_boundary),
            "--degrees",
            "1",
            "2",
            "3",
            "--output",
            str(output),
            "--pilot",
            str(tmp_path / "unused.json"),
        ],
    )
    for option, degree in (("closed", closed_degree), ("cap", cap_degree)):
        if degree == 4:
            monkeypatch.setattr(sys, "argv", sys.argv + [f"--{option}-degrees", "2", "3", "4"])
    sector.main()
    report = json.loads(output.read_text())
    assert report["completed"] and not report["full_model_accepted"]
    assert report["baseline_energy_norm_difference_fraction"] < 5e-11
    with np.load(output.with_suffix(".npz")) as result:
        measured_arrays = dict(result)
        np.testing.assert_array_equal(result["input/voltage_coefficients"], voltage)
        np.testing.assert_array_equal(result["input/time_seconds"], times)
        assert np.linalg.norm(result["energy_work"][0] - result["energy_work"][0].T) > 0
        for degree in (1, 2, 3):
            ids = result[f"{degree}/indices"]
            H = result["H"][np.ix_(ids, ids)]
            P = result["energy_factor"].T[:, ids]
            W = np.stack([P.T @ w @ P for w in result["energy_work"]])
            F = P.T @ result["energy_forcing"]
            for load in range(2):
                # Work has O(1e12) entries in this small-metre fixture.
                # Roundoff in exact zero entries needs a matrix norm,
                # not an arbitrary dimensional absolute tolerance.
                defect = H @ result[f"{degree}/A"][load] - W[load]
                assert np.linalg.norm(defect) < 3e-13 * np.linalg.norm(W[load])
                state = result[f"{degree}/state"][..., load]
                residual = W[load] @ state[:, 0] + F[:, 0]
                assert np.linalg.norm(residual) < 1e-11 * np.linalg.norm(F[:, 0])
        if max(closed_degree, cap_degree) > 2:
            # Independently assemble ALL Fourier sectors of the fine
            # potential space, then select m=1. The targeted energy
            # integral must give the identical physical Gram.
            P, gradient, _, _, _ = regional_potential_traces(
                SHBasis(16, 1),
                closed_degree,
                cap_degree=cap_degree,
                inner_radius=a,
                outer_radius=R,
                energy_degree=16,
                quadrature_order=48,
                cap_coordinates="polar-weighted",
                closed_coordinates="sine-graded",
            )
            expected = regional_sheet_energy(
                gradient,
                closed_degree,
                1,
                cap_degree=cap_degree,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=64,
                closed_coordinates="sine-graded",
            )
            n = np.asarray(SHBasis(16, 1).n)
            image = a**3 / MU0 * 4 * np.pi * n**2 / (2 * n + 1) ** 2 * (a / R) ** (2 * n + 1)
            expected += P.T @ (image[:, None] * P)
            ids = result["inner_indices"]
            np.testing.assert_allclose(
                result["H"][: len(ids), : len(ids)],
                expected[np.ix_(ids, ids)],
                rtol=2e-12,
                atol=2e-9,
            )
    # Exercise the full observer (including the joint state's larger
    # potential map), without assigning a pass to this artificial scale.
    embedded = sector.sector_field_history(
        report,
        measured_arrays,
        measured_arrays["3/state"],
        measured_arrays["3/A"],
        measured_arrays["3/forcing"],
    )
    key = str(closed_degree) + "/"
    ids = measured_arrays["selected"]
    samples, states, rates = history_samples(embedded, key)
    for i, sample in enumerate(samples):
        j, interval = sample["history_index"], sample["input_interval_index"]
        np.testing.assert_array_equal(states[ids, i], measured_arrays["3/state"][:, j])
        for load in range(2):
            expected = (
                measured_arrays["3/A"][load] @ measured_arrays["3/state"][:, j, load]
                + measured_arrays["3/forcing"][:, interval]
            )
            np.testing.assert_allclose(rates[ids, i, load], expected, rtol=1e-11, atol=1e-15)
    other = np.ones(states.shape[0], dtype=bool)
    other[ids] = False
    np.testing.assert_array_equal(states[other], 0)
    np.testing.assert_array_equal(rates[other], 0)
    projected_input = embedded["input/voltage_coefficients"]
    np.testing.assert_array_equal(projected_input[basis.m == 1], voltage[basis.m == 1])
    np.testing.assert_array_equal(projected_input[basis.m == 0], 0)
    np.testing.assert_array_equal(measured_arrays["input/voltage_coefficients"], voltage)
    for name, selected_values, full_values in (
        (
            "Pu",
            measured_arrays["3/state"][: measured_arrays["Pu"].shape[1]],
            states[: embedded[key + "Pu"].shape[1]],
        ),
        (
            "Pv",
            measured_arrays["3/state"][-measured_arrays["Pv"].shape[1] :],
            states[-embedded[key + "Pv"].shape[1] :],
        ),
    ):
        expected = np.einsum("ij,jtl->itl", measured_arrays[name], selected_values)
        actual = np.einsum("ij,jtl->itl", embedded[key + name], full_values)
        np.testing.assert_allclose(
            actual, expected[:, [s["history_index"] for s in samples]], rtol=1e-13, atol=1e-18
        )
    assert key + "H" not in embedded and key + "A0" not in embedded
    assert json.loads(embedded["assembly_metadata_json"])["evaluation_only"]
    # A sector-only Green table must evaluate the SAME history as a
    # full table with zero omitted columns, not invent their field.
    if (closed_degree, cap_degree) == (2, 2):
        field_history = tmp_path / "field-history.npz"
        history_meta = json.loads(embedded["assembly_metadata_json"])
        history_meta["inner_boundary_refinement"]["table"] = str(pair_boundary)
        embedded["assembly_metadata_json"] = json.dumps(history_meta)
        np.savez(field_history, **embedded)
        with np.load(pair_boundary) as saved:
            boundary = dict(saved)
        current_count = sector.DipoleCurrentBasis(
            3, 1, inner_radius=a, outer_radius=R, dipole_moment=M
        ).coefficient_count
        indices = boundary["current_indices"]
        expanded = np.zeros(boundary["tangential"].shape[:2] + (current_count,))
        expanded[..., indices] = boundary["tangential"]
        expanded_path = tmp_path / "expanded-boundary.npz"
        np.savez(
            expanded_path,
            **{
                k: expanded if k == "tangential" else v
                for k, v in boundary.items()
                if k != "current_indices"
            },
        )
        results = []
        for table in (pair_boundary, expanded_path):
            path = tmp_path / (table.stem + "-footprints.json")
            argv = [
                "check_mage_footprints",
                str(field_history),
                "--output",
                str(path),
                "--boundary-table",
                str(table),
                "--normal-degrees",
                "16",
                "24",
                "--normal-order",
                "48",
                "--quadrature-orders",
                "8",
                "12",
            ]
            with monkeypatch.context() as patch:
                patch.setattr(sys, "argv", argv)
                footprints.main()
            results.append(json.loads(path.read_text()))
        for compact, full in zip(results[0]["checks"], results[1]["checks"], strict=True):
            for name in ("normal_rate_T_s", "curl_T_s", "residual_T_s"):
                np.testing.assert_array_equal(compact[name], full[name])
        missing = np.setdiff1d(np.arange(current_count), indices)
        embedded[key + "response"][embedded[key + "Pu"].shape[1] + missing[0]] = 1e-9
        np.savez(field_history, **embedded)
        argv[argv.index("--boundary-table") + 1] = str(pair_boundary)
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", argv)
            with pytest.raises(ValueError, match="omits nonzero history currents"):
                footprints.main()
    pilot = tmp_path / "observer.json"
    theta = np.rad2deg(np.arcsin(np.sqrt(a / R)))
    output_times = measured_arrays["times"]
    fields = ["K_theta", "K_phi", "E_theta", "E_phi", "B_r"]
    pilot.write_text(
        json.dumps(
            dict(
                completed=True,
                sources=report["sources"][:1],
                times_seconds=output_times.tolist(),
                fields=fields,
                units=["A/m", "A/m", "V/m", "V/m", "T"],
                checks=[
                    dict(
                        half_width_degrees=width,
                        centres_deg=[theta, 180 - theta],
                        phases=[0, 1, -1],
                        quadrature_order=16,
                    )
                    for width in (2.0, 5.0)
                ],
            )
        )
    )
    np.savez(
        pilot.with_suffix(".npz"),
        **{
            f"{width}/{name}": values
            for width in (2.0, 5.0)
            for name, values in (
                ("phase_scale", np.ones((5, 2, 3, 3))),
                ("16", np.zeros((5, 2, 3, 1, output_times.size, 3))),
            )
        },
    )
    measured = measure(report, measured_arrays, pilot, orders=(8, 12, 16))
    histories = np.zeros((len(measured_arrays["H"]), 3, output_times.size, 2))
    for i, degree in enumerate((1, 2, 3)):
        histories[measured_arrays[f"{degree}/indices"], i] = measured_arrays[f"{degree}/state"]
    explicit = measure(report, measured_arrays, pilot, orders=(8, 12, 16), histories=histories)
    for name in measured:
        np.testing.assert_array_equal(explicit[name], measured[name])
    with pytest.raises(ValueError, match="histories"):
        measure(report, measured_arrays, pilot, histories=histories[..., 0])
    jumps = measured["footprint_jump_coefficients_V_m"]
    assert jumps.shape == (2, 2, 3, output_times.size, 3)
    np.testing.assert_array_equal(jumps[..., 2], jumps[..., 1] - jumps[..., 0])
    np.testing.assert_allclose(
        report["footprint_jumps"]["maximum_absolute_jump_V_m"],
        np.linalg.norm(jumps, axis=1).max(axis=(0, 2)),
    )
    # A current-space refinement cannot silently change quadrature.
    # Check both boundary roles before energy assembly or evolution.
    with np.load(pair_boundary) as saved:
        boundary = {name: saved[name] for name in saved.files}
    bad = tmp_path / "different-quadrature.npz"
    for name, value in (("green_order", 8), ("source_order", 12), ("degree", 6)):
        np.savez(bad, **(boundary | {name: value}))
        for position in (3, 4):
            argv = list(sys.argv)
            argv[position] = str(bad)
            with monkeypatch.context() as patch:
                patch.setattr("sys.argv", argv)
                with pytest.raises(ValueError, match=f"parent boundary {name}"):
                    sector.main()
