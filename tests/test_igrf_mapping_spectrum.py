"""Geometry and spectral normalization of endpoint diagnostics."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_currents import INNER, OUTER

from tests import test_igrf_interface_transmission

endpoint_geometry = test_igrf_interface_transmission.endpoint_geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def mapping_spectrum():
    """Load the diagnostic without running its command line."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    sys.path.insert(0, str(directory))
    return runpy.run_path(str(directory / "steady_mapping_spectrum.py"))


def test_mapping_spectrum_has_parseval_power_and_no_spurious_sampling_error(mapping_spectrum):
    """Resolved modes have exact energy and nested agreement."""
    v = 2 * np.pi * np.arange(128) / 128
    values = np.column_stack((3 * np.cos(7 * v), 2 * np.sin(23 * v)))
    records, change = mapping_spectrum["fourier_summary"](values, 20)
    assert change < 4e-15
    for row in records:
        np.testing.assert_allclose(row["covector_rms"], [3 / np.sqrt(2), np.sqrt(2)])
        np.testing.assert_allclose(np.sum(row["mode_power"], axis=0), [4.5, 2])
        np.testing.assert_allclose(row["fraction_above_current_cutoff"], [0, 1], atol=1e-28)
    records, change = mapping_spectrum["fourier_summary"](np.zeros((128, 2)), 20)
    assert change == 0
    assert records[-1]["fraction_above_current_cutoff"] == [0, 0]


def test_mapping_spectrum_exposes_aliasing_and_counts_nyquist_once(mapping_spectrum):
    """Equal RMS values need not mean the coarse modes are resolved."""
    v = 2 * np.pi * np.arange(128) / 128
    values = np.column_stack((3 * np.cos(7 * v) + 2 * np.sin(41 * v), np.cos(64 * v)))
    records, change = mapping_spectrum["fourier_summary"](values, 28)
    coarse, fine = (np.asarray(row["mode_power"]) for row in records)
    np.testing.assert_allclose(coarse.sum(axis=0), [6.5, 1])
    np.testing.assert_allclose(fine.sum(axis=0), [6.5, 1])
    # The 64-point rule folds mode 41 into 23 and mode 64 into the mean.
    np.testing.assert_allclose([coarse[23, 0], fine[41, 0]], [2, 2])
    np.testing.assert_allclose([coarse[0, 1], fine[64, 1]], [1, 1])
    np.testing.assert_allclose(change, np.sqrt(2) / 1.5)


@pytest.mark.parametrize("batched", [False, True])
def test_mapping_driver_preserves_state_and_component_axes(
    mapping_spectrum, monkeypatch, tmp_path, batched
):
    """Batch states without mixing electric components or drives."""
    main = mapping_spectrum["main"]
    g = main.__globals__
    steady, geometry, output = (
        tmp_path / s for s in ("steady.npz", "geometry.npz", "spectrum.json")
    )
    np.savez(steady, marker=1)
    np.savez(geometry, marker=2)
    parent = dict(sha256=hashlib.sha256(steady.read_bytes()).hexdigest(), geometry=str(geometry))
    steady.with_suffix(".json").write_text(json.dumps(parent))
    h = dict(
        steady=np.ones(3),
        current_longitude_degree=1,
        cap_longitude_degree=1,
        trial_lower_interface_longitude_degree=1,
    )
    states = np.array([[1.0, 3.0], [2.0, 4.0], [5.0, 6.0]])
    spatial = tmp_path / "spatial.json"
    np.savez(spatial.with_suffix(".npz"), states=states)
    spatial.write_text(
        json.dumps(
            dict(
                reference_sha256=parent["sha256"],
                cases=["a", "b"],
                solves=[],
                states_sha256=hashlib.sha256(spatial.with_suffix(".npz").read_bytes()).hexdigest(),
            )
        )
    )
    monkeypatch.setitem(g, "read_steady", lambda p: (h, {}, parent))
    monkeypatch.setitem(g, "igrf_snapshot", lambda: None)

    def endpoints(geo, u, v, **kw):
        du, dv = np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])
        return tuple(
            (dict(points=np.column_stack((v, v * 0, v * 0)), end=i), du, dv) for i in (0, 1)
        )

    def boundary(h, geo, field, table, *, amplitudes, **kw):
        v = table["points"][:, 0]
        E = (1 - table["end"]) * np.column_stack((np.cos(v), 2 * np.sin(v), v * 0))
        if batched:
            np.testing.assert_array_equal(amplitudes, states)
            E = E[..., None] * amplitudes[0]
        else:
            assert amplitudes is None
        return None, E, None

    monkeypatch.setitem(g, "endpoint_tables", endpoints)
    monkeypatch.setitem(g, "boundary_values", boundary)
    argv = [
        "spectrum",
        "--steady",
        str(steady),
        "--apex-offset",
        "-0.1",
        "--samples",
        "16",
        "--output",
        str(output),
    ]
    if batched:
        argv += ["--spatial-report", str(spatial)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(output.read_text())
    with np.load(output.with_suffix(".npz")) as saved:
        delta = saved["voltage_covector_difference"]
    assert delta.shape == ((16, 2, 2) if batched else (16, 2))
    unit = g["MAGNETIC_SCALE_T"] * g["REFERENCE_RADIUS_M"] ** 2
    rows = report["case_records"] if batched else [report]
    for i, row in enumerate(rows):
        np.testing.assert_allclose(
            row["records"][-1]["covector_rms"],
            unit * np.array([1.0, 2.0]) * (states[0, i] if batched else 1) / np.sqrt(2),
        )
        assert row["relative_low_mode_sampling_change"] < 1e-15
    if batched:
        assert [r["case"] for r in rows] == ["a", "b"]
        np.testing.assert_allclose(delta[..., 1], 3 * delta[..., 0], atol=1e-12)
        # A mismatched reference must fail before any field evaluation.
        data = json.loads(spatial.read_text())
        data["reference_sha256"] = "wrong reference"
        spatial.write_text(json.dumps(data))
        argv[argv.index("--output") + 1] = str(tmp_path / "bad.json")
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            main()


@pytest.mark.parametrize("offset", [-0.0125, 0.025])
def test_endpoint_covectors_use_the_same_physical_coordinates(
    mapping_spectrum, endpoint_geometry, offset
):
    """Check both endpoint metrics against independent derivatives."""
    evaluate = mapping_spectrum["endpoint_tables"]
    geometry = endpoint_geometry[2]
    u, v, step = OUTER + offset, np.array([0.7, 4.6]), 1e-6
    endpoints = evaluate(geometry, u, v, cap_leg=1)
    shifted = [
        evaluate(geometry, u + step, v, cap_leg=1),
        evaluate(geometry, u - step, v, cap_leg=1),
        evaluate(geometry, u, v + step, cap_leg=1),
        evaluate(geometry, u, v - step, cap_leg=1),
    ]
    for i, (table, du, dv) in enumerate(endpoints):
        radius = OUTER if offset > 0 and i == 0 else INNER
        np.testing.assert_allclose(np.linalg.norm(table["points"], axis=1), radius, rtol=2e-8)
        for tangent, plus, minus in ((du, shifted[0], shifted[1]), (dv, shifted[2], shifted[3])):
            expected = (plus[i][0]["points"] - minus[i][0]["points"]) / (2 * step)
            np.testing.assert_allclose(tangent, expected, rtol=3e-6, atol=1e-8)

    # A common electrostatic voltage V(u,v) gives identical covectors
    # despite unequal endpoint lengths/metrics and opposite hemispheres.
    expected = np.column_stack((np.cos(v), -u * np.sin(v)))
    for _, du, dv in endpoints:
        J = np.stack((du, dv), axis=1)
        metric = np.einsum("pac,pbc->pab", J, J)
        electric = np.einsum("pac,pa->pc", J, np.linalg.solve(metric, expected[..., None])[..., 0])
        np.testing.assert_allclose(np.einsum("pc,pac->pa", electric, J), expected, atol=1e-14)
