"""Interior electric observations versus independent dipole fields."""

import numpy as np
import pytest
from kompe import SHBasis
from scripts.tools import observe_coupled_electric as observer

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators
from tests.test_igrf_field_line_geometry import AXIS, exact_dipole_map, tilted_dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def ideal_fields(points):
    """E=-z grad(psi), -z grad(phi), -grad(psi); Bdot=-curl E."""
    x = np.asarray(points)
    r = np.linalg.norm(x, axis=-1)
    z = x @ AXIS
    rho2 = r**2 - z**2
    psi = 2 * (x - z[:, None] * AXIS) / r[:, None] ** 3 - 3 * rho2[:, None] * x / r[:, None] ** 5
    phi = np.cross(AXIS, x) / rho2[:, None]
    electric = np.stack((-z[:, None] * psi, -z[:, None] * phi, -psi), axis=-1)
    rate = np.stack((np.cross(AXIS, psi), np.cross(AXIS, phi), np.zeros_like(x)), axis=-1)
    return electric, rate


@pytest.mark.parametrize("region", ["closed", "cap"])
@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_traced_leg_mapping_recovers_independent_ideal_fields(monkeypatch, region, leg, reverse):
    """Check both transverse directions, steady terms and endpoints."""
    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    geometry = {region: dict(region=region)}
    angle, longitude = np.array([0.3, 0.7, 1.1, 0.45]), np.array([0.2, 0.7, 4.6, 2.1])
    start, end = np.ones(4), np.array([0.0, 0.2, 0.6, 0.9])
    if reverse:
        start, end = end, start
    ribbon, endpoints, points, radii = observer.leg_ribbon(
        geometry, region, leg, angle, longitude, start, end, order=32
    )
    E0, _ = ideal_fields(endpoints["points"][0])
    expected, _ = ideal_fields(endpoints["points"][1])
    _, rate = ideal_fields(points)
    transport, induction = ribbon_electric_field_operators(ribbon)
    actual = np.asarray(transport(E0.swapaxes(0, 1)) + induction(rate.swapaxes(0, 1))).swapaxes(
        0, 1
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-13)
    np.testing.assert_allclose(radii, np.linalg.norm(points, axis=1), atol=1e-14)
    B = tilted_dipole(endpoints["points"][1])[0]
    np.testing.assert_allclose(np.einsum("pc,pcf->pf", B, actual), 0, atol=3e-13)
    gradients = ribbon["endpoint_gradients"].transpose(0, 3, 1, 2)
    duality = np.einsum("epac,epbc->epab", gradients, endpoints["jacobian"])
    np.testing.assert_allclose(duality, np.broadcast_to(np.eye(3)[:2], duality.shape), atol=2e-14)


def test_zero_length_leg_changes_neither_field_nor_flux(monkeypatch):
    """Coincident endpoints require no induction."""
    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    ribbon, ends, points, _ = observer.leg_ribbon(
        {"cap": dict(region="cap")}, "cap", 0, [0.3, 0.9], [0.2, 1.2], 0.4, 0.4, order=8
    )
    np.testing.assert_array_equal(ribbon["area_weights"], 0)
    E, _ = ideal_fields(ends["points"][0])
    transport, induction = ribbon_electric_field_operators(ribbon)
    _, rate = ideal_fields(points)
    np.testing.assert_allclose(
        np.asarray(transport(E.swapaxes(0, 1)) + induction(rate.swapaxes(0, 1))).swapaxes(0, 1),
        E,
        rtol=2e-14,
        atol=2e-14,
    )


@pytest.mark.parametrize("region", ["closed", "cap"])
@pytest.mark.parametrize("leg", [0, 1])
def test_ribbon_mapping_does_not_remove_a_seed_faraday_defect(monkeypatch, region, leg):
    """A solenoidal Bdot parallel to B0 is invisible to ribbon flux.

    E=0 and Bdot=B0 deliberately violate Faraday. Their field-line
    ribbons still have zero flux, so endpoint agreement and ideality
    cannot replace the independent surface-Faraday check.
    """
    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    ribbon, ends, points, _ = observer.leg_ribbon(
        {region: dict(region=region)}, region, leg, [0.4, 0.8], [0.7, 2.1], 1, 0.3, order=24
    )
    rate = tilted_dipole(points)[0]
    transport, induction = ribbon_electric_field_operators(ribbon)
    mapped = transport(np.zeros((3, 2))) + induction(rate.T)
    np.testing.assert_allclose(mapped, 0, atol=2e-14)

    # The seed magnetic flux rate is not zero. It persists at the
    # other cross-section, despite the perfectly matching zero E.
    normal_area = np.cross(ends["jacobian"][:, :, 0], ends["jacobian"][:, :, 1])
    normal_rate = np.einsum("epc,epc->ep", tilted_dipole(ends["points"])[0], normal_area)
    assert np.min(abs(normal_rate)) > 0.01
    np.testing.assert_allclose(normal_rate[1], normal_rate[0], rtol=2e-14, atol=2e-14)


def test_cartesian_magnetic_synthesis_keeps_poloidal_toroidal_and_batches(monkeypatch):
    """Check uniform vertical and azimuthal Cartesian fields."""
    basis = SHBasis(1, 1, legendre_method="scipy")
    index = list(basis.cosine_index_pairs).index((1, 0))

    def modes(currents, traces, radii, *, green_order):
        values = np.zeros((len(radii), 3, len(basis.n), 2))
        values[:, :2, index, 0] = 1
        values[:, 2, index, 1] = 1
        return values

    monkeypatch.setattr(observer, "total_modes", modes)
    theta = np.linspace(0.2, 2.7, 75)
    phi = np.linspace(-0.3, 3.6, 75)
    n = np.column_stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)))
    radii = np.linspace(1.02, 1.49, len(n))
    actual = observer.magnetic_values(
        dict(basis=basis),
        np.zeros((2, 3, len(basis.n), 2)),
        radii[:, None] * n,
        radii,
        green_order=8,
    )
    expected = np.stack((np.broadcast_to([0, 0, 1], n.shape), np.cross(n, [0, 0, 1])), axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


def test_electric_observer_records_same_history_and_independent_endpoints(tmp_path, monkeypatch):
    """Run the observer on analytic fields, not a loaded ODE solve."""
    import hashlib
    import json
    import sys

    geometry_path = tmp_path / "geometry.npz"
    np.savez(geometry_path, marker=0)
    provenance = {str(geometry_path): hashlib.sha256(geometry_path.read_bytes()).hexdigest()}
    trajectory, magnetic, output = (
        tmp_path / (n + ".npz") for n in ("trajectory", "magnetic", "electric")
    )
    times = np.array([0.0, 0.5, 5.0])
    np.savez(trajectory, times=times)
    state_hash = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    trajectory.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=state_hash,
                geometry=str(geometry_path),
                provenance=provenance,
                options={},
                controls=dict(drive_scale=1.2),
            )
        )
    )
    np.savez(
        magnetic, times=times, coefficients=np.zeros((4, 3, 3, 6)), traces=np.zeros((2, 3, 3, 6))
    )
    magnetic.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(magnetic.read_bytes()).hexdigest(),
                trajectory_sha256=state_hash,
                provenance=provenance,
                options=dict(degree=1),
            )
        )
    )
    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(
        observer, "load_tube_geometry", lambda p: {k: dict(region=k) for k in ("closed", "cap")}
    )
    monkeypatch.setattr(observer, "igrf_snapshot", lambda: tilted_dipole)

    def boundary(saved, options, table, **kwargs):
        electric, _ = ideal_fields(table["points"])
        return None, np.concatenate((electric, np.zeros_like(electric)), axis=-1), None

    def rates(currents, traces, points, radii, **kwargs):
        np.testing.assert_allclose(radii, np.linalg.norm(points, axis=1), atol=2e-14)
        return ideal_fields(points)[1]

    monkeypatch.setattr(observer, "boundary_fields", boundary)
    monkeypatch.setattr(observer, "magnetic_values", rates)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "electric",
            "--trajectory",
            str(trajectory),
            "--magnetic",
            str(magnetic),
            "--orders",
            "8",
            "16",
            "--green-order",
            "8",
            "--radii",
            "1.2",
            "--offsets",
            "0.05",
            "0.025",
            "--output",
            str(output.with_suffix(".json")),
        ],
    )
    observer.main()
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["trajectory_sha256"] == state_hash
    assert not report["full_model_accepted"]
    assert len(report["rows"]) == 16
    assert len(report["closed_apex_joins"]) == 2
    assert len(report["finite_offset_interfaces"]) == 4
    for row in report["rows"]:
        if row["order"] != 16:
            continue
        np.testing.assert_allclose(row["parallel_V_per_m"], 0, atol=3e-11)
        if "endpoint_mismatch_V_per_m" in row:
            np.testing.assert_allclose(row["endpoint_mismatch_V_per_m"], 0, atol=2e-10)
    np.testing.assert_allclose(
        report["closed_apex_joins"][-1]["endpoint_mismatch_V_per_m"], 0, atol=2e-10
    )
