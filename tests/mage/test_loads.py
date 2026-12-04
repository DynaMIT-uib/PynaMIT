"""Independent longitude quadrature for native load extensions."""

import json

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.linalg import expm
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_mage_loads import (
    longitude_components,
    lower_work_change,
    reciprocal_longitude_products,
)
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def test_reciprocal_fourier_products_match_independent_longitude_quadrature():
    """Include zero contrast, both signs, and nonmatching orders."""
    phi = 2 * np.pi * np.arange(2048) / 2048
    A, B = np.array([1.4, 0.62, 1]), np.array([0.1, -0.2, 0])
    f = A[:, None] + B[:, None] * np.cos(phi)
    for m in range(7):
        for n in range(7):
            cc, ss = reciprocal_longitude_products(m, n, A, B)
            np.testing.assert_allclose(
                cc, np.mean(np.cos(m * phi) * np.cos(n * phi) / f, axis=1), atol=5e-16
            )
            np.testing.assert_allclose(
                ss, np.mean(np.sin(m * phi) * np.sin(n * phi) / f, axis=1), atol=5e-16
            )
    with pytest.raises(ValueError, match="strictly positive"):
        reciprocal_longitude_products(0, 1, 1, 1)


@pytest.mark.parametrize("polarity", [-1, 1])
def test_sheet_work_retains_real_vector_phases_hall_and_cross_order_coupling(polarity):
    """Compare moments with the full field at every longitude."""
    a, R, m, D, C = 1.3, 2.4, 2, 2, 1
    currents = DipoleCurrentBasis(2, m, inner_radius=a, outer_radius=R, dipole_moment=polarity)
    basis, outer = SHBasis(8, m), SHBasis(3, m)
    # A physical axisymmetric current reconstruction preserves |m| and
    # phase. A zero poloidal volume contribution suffices here; the
    # paired/grazing field is independent and nonzero in both phases.
    volume = np.zeros((2, basis.coefficient_count, currents.coefficient_count))
    field = prepare_current_boundary_field(
        currents,
        basis,
        volume,
        quadrature_order=32,
        grazing_orders=currents.orders,
        singularities=True,
    )
    Pu, grad, _, _, _ = regional_potential_traces(
        basis,
        D,
        inner_radius=a,
        outer_radius=R,
        energy_degree=8,
        quadrature_order=16,
        cap_degree=C,
        cap_coordinates="polar-weighted",
        closed_coordinates="sine-graded",
    )
    nu = Pu.shape[1]
    size = nu + currents.coefficient_count + 2 * len(currents.orders)
    signed = regional_state_orders(
        currents, D, C, outer, currents.orders, equatorial=True, signed=True
    )[:size]
    np.testing.assert_array_equal(
        abs(signed),
        regional_state_orders(currents, D, C, outer, currents.orders, equatorial=True)[:size],
    )

    def current(points):
        B, G = field(points, a).to_array(), grad(points)
        return np.concatenate((np.stack((G[1], -G[0])), np.stack((-B[2], B[1]))), axis=-1) / MU0

    theta = np.array([20, 69, 102, 164])
    points = SphericalGrid(theta=theta, phi=0)
    K = current(points)
    groups, cosine, sine = longitude_components(K, signed)
    t = np.deg2rad(theta)
    direction = np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
    direction *= polarity / np.linalg.norm(direction, axis=0)
    tensor = perpendicular_resistance_tensor(0.12, 0.07, direction)[1:, 1:]
    weights = np.array([0.3, 0.7, 0.6, 0.4])
    actual, drive = lower_work_change(K, tensor, signed, t, weights)
    old, new, measured_drive = np.zeros_like(actual), np.zeros_like(actual), np.zeros_like(drive)
    for phi in 2 * np.pi * np.arange(48) / 48:
        values = current(SphericalGrid(theta=theta, phi=np.rad2deg(phi)))
        expected = np.zeros_like(values)
        for order, ids in enumerate(groups):
            expected[..., ids] = cosine[order] * np.cos(order * phi) + sine[order] * np.sin(
                order * phi
            )
        np.testing.assert_allclose(values, expected, rtol=2e-12, atol=2e-8)
        E = np.einsum("cdp,dpj->cpj", tensor, values)
        base = 1 + 0.4 * np.cos(t)
        for W, profile in ((old, base), (new, base + 0.2 * np.sin(t) * np.cos(phi))):
            W -= np.einsum("cpi,cpj,p->ij", values, E, weights / profile) / 48
        measured_drive -= np.einsum("pi,p->i", values[1], weights * np.sin(t)) / 48
    np.testing.assert_allclose(actual, new - old, rtol=4e-11, atol=0.002)
    np.testing.assert_allclose(drive, measured_drive, rtol=2e-12, atol=2e-9)
    assert np.linalg.norm(new - new.T) > 0.01 * np.linalg.norm(new)
    assert np.linalg.norm(new[abs(signed)[:, None] != abs(signed)]) > 0.01 * np.linalg.norm(new)
    state = np.random.default_rng(143).normal(size=(size, 7))
    assert np.all(np.sum(state * (new @ state), axis=0) < 0)


def test_native_load_driver_preserves_incoming_data_and_both_rate_sides(tmp_path, monkeypatch):
    """Check replay/storage against an independent matrix exponential.

    The small diagonal metric is manufactured, not a magnetic-energy
    claim. Spatial maps and both additional loads are the real ones.
    """
    from scripts.tools.check_mage_loads import main

    a, R, m, D, C = 1.3, 2.4, 1, 1, 1
    currents = DipoleCurrentBasis(1, m, inner_radius=a, outer_radius=R, dipole_moment=-1)
    basis, outer = SHBasis(4, m), SHBasis(2, m)
    Pu, _, _, _, _ = regional_potential_traces(
        basis,
        D,
        inner_radius=a,
        outer_radius=R,
        energy_degree=4,
        quadrature_order=12,
        cap_degree=C,
        cap_coordinates="polar-weighted",
        closed_coordinates="sine-graded",
    )
    nv = outer.coefficient_count + 2 * len(currents.orders)
    n = len(regional_state_orders(currents, D, C, outer, currents.orders, equatorial=True))
    table, checkpoint, output = (
        tmp_path / name for name in ("boundary.npz", "parent.npz", "loads.json")
    )
    np.savez(
        table,
        degree=4,
        tangential=np.zeros((2, basis.coefficient_count, currents.coefficient_count)),
    )
    meta = dict(
        settings=dict(
            conductance_contrast=[0.4, 0],
            trace_space="regional",
            outer_trace_space="equatorial",
            inner_degree=D,
            cap_degree=C,
            outer_degree=2,
            grazing_order=m,
            cap_coordinates="polar-weighted",
            closed_coordinates="sine-graded",
        ),
        native=dict(inner_radius_m=a, outer_radius_m=R, dipole_moment_T_m3=-1),
        initialization="own-equilibrium",
        longitude_order=m,
        current_degree=1,
        inner_boundary_refinement=dict(table=str(table)),
        boundary_source_order=24,
        sheet_conductance_S=dict(reference=[5, 3], response=[6.25, 2.25]),
    )
    H, A = 1e13 * np.eye(n), -0.5 * np.eye(n)
    inputs, times = np.array([0.0, 0.4, 0.8]), np.linspace(0, 0.8, 5)
    forcing = 1e-8 * np.random.default_rng(159).normal(size=(n, inputs.size))

    def exact(generator, drive, initial):
        state, history = initial.copy(), [initial.copy()]
        for start, end in zip(times[:-1], times[1:], strict=True):
            index = np.searchsorted(inputs, start, side="right") - 1
            augmented = np.zeros((n + 1, n + 1))
            augmented[:n, :n], augmented[:n, -1] = generator, drive[:, index]
            state = (expm((end - start) * augmented) @ np.r_[state, 1])[:n]
            history.append(state)
        return np.stack(history, axis=-1)

    parent = exact(A, forcing, np.linalg.solve(A, -forcing[:, 0]))
    intervals = np.minimum(np.searchsorted(inputs, times, side="right") - 1, 1)
    rate = A @ parent + forcing[:, intervals]
    saved = {
        "assembly_metadata_json": json.dumps(meta),
        "times": times,
        "input/time_seconds": inputs,
        "1/H": H,
        "1/A1": A,
        "1/forcing": forcing,
        "1/Pu": Pu,
        "1/Pv": np.zeros((basis.coefficient_count, nv)),
        "1/reference": parent,
        "1/response": parent,
        "1/reference_rate": rate,
        "1/response_rate": rate,
    }
    np.savez(checkpoint, **saved)
    monkeypatch.setattr(
        "sys.argv",
        ["check_mage_loads", str(checkpoint), "--work-order", "16", "--output", str(output)],
    )
    main()
    report = json.loads(output.read_text())
    assert report["completed"] and not report["full_model_accepted"]
    assert report["conductance_contrast"] == [0.4, 0.2]
    samples = report["rate_samples"]
    assert [sample["rate_side"] for sample in samples] == [
        "right",
        "interior",
        "left",
        "right",
        "interior",
        "left",
    ]
    with np.load(output.with_suffix(".npz")) as result:
        work = H @ A
        work[:-nv, :-nv] += result["lower_work_change"]
        generator = np.linalg.solve(H, work)
        additional = np.linalg.solve(H, result["unit_sheet_drive_work"])
        np.testing.assert_array_equal(result["reference"], parent)
        for name in ("longitude", "sheet_drive"):
            drive = forcing.copy()
            if name == "sheet_drive":
                drive += additional[:, None] * result["sheet_drive_amplitude_V_m"]
            expected = exact(generator, drive, np.linalg.solve(generator, -drive[:, 0]))
            np.testing.assert_allclose(result[name], expected, rtol=3e-12, atol=3e-22)
            np.testing.assert_allclose(
                result[name + "_rate"][:, 3] - result[name + "_rate"][:, 2],
                drive[:, 1] - drive[:, 0],
                rtol=3e-12,
                atol=3e-22,
            )
            assert report["cases"][name]["projected_equation_relative_residual"] < 1e-12
