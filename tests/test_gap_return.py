"""Physical checks on the magnetic return and its voltage dual."""

import shutil

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_alfven import gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_return import gap_return_integrals, gap_return_moments
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    evolve_gap,
    gap_interface_forcing,
    gap_interface_state,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RM = 6481.2e3, 9556.8e3


def test_dipole_return_integrals():
    """For l=1 the arc contributes p q, the tangent ray contributes q^2.

    Here p=|cos(theta)| and q=sin(theta). This also tests the sign of
    the one-sided derivative at grazing and both outgoing directions.
    """
    field = MainField(kind="dipole", epoch=2020, B0=30e-6)
    items = gap_current_items(2, 4, 4, current_basis="local", cap_profile="flux")
    top = gap_upper_boundary(field, items, RI, RM, cap_count=20, longitude_count=12)
    basis = SHBasis(8, 8)
    bulk, edge = gap_return_integrals(field, top, basis)
    p = top["tau"]
    q = np.sqrt(1 - p**2)
    for current, grid, sign, factor in (
        (bulk, top["grid"], top["branch"], q * (q + p)),
        (edge, top["sheet_grid"], top["sheet_branch"], np.ones(len(edge))),
    ):
        equator = SphericalGrid(theta=90 * np.ones(len(sign)), phi=grid.phi)
        east = np.asarray(basis.scalar_evaluation_array(equator, gradient_component="phi"))
        first = basis.n == 1
        np.testing.assert_allclose(
            current[:, first], (factor * sign)[:, None] * east[:, first], atol=2e-13
        )
        np.testing.assert_allclose(current[:, basis.m == 0], 0, atol=2e-13)
    moments = gap_return_moments(top, bulk, edge)
    passing = [item[0] == "sheet_closed" for item in items]
    assert any(passing)
    np.testing.assert_array_equal(moments[passing], 0)
    assert np.linalg.norm(moments[~np.array(passing)]) > 0


def test_lobe_moment_and_ordering():
    """Dipole paths preserve flux order and exact l=1 moments."""
    from pynamit.simulation.electrodynamics.gap_return import _arc_coordinates, _return_geometry

    field = MainField(kind="dipole", epoch=2020, B0=30e-6)
    items = gap_current_items(2, 4, 4, current_basis="local", cap_profile="flux")
    top = gap_upper_boundary(field, items, RI, RM, cap_count=20, longitude_count=12)
    basis = SHBasis(8, 8)
    bulk, edge = gap_return_integrals(field, top, basis, separate_lobes=True)
    np.testing.assert_array_equal(edge, 0)
    np.testing.assert_allclose(bulk[:, basis.m == 0], 0, atol=2e-13)
    p = top["tau"]
    q = np.sqrt(1 - p**2)
    # Integrate R/r=(1-p^4/sin^2(v))/q^2 in unsigned latitude
    # from the limiting angle asin(p^2) to the crossing asin(p).
    factor = (np.arcsin(p) - np.arcsin(p**2) + p**3 * q - p**2 * np.sqrt(1 - p**4)) / q**2
    equator = SphericalGrid(theta=np.full(len(p), 90), phi=top["grid"].phi)
    east = np.asarray(basis.scalar_evaluation_array(equator, gradient_component="phi"))
    first = basis.n == 1
    np.testing.assert_allclose(
        bulk[:, first], (factor * top["branch"])[:, None] * east[:, first], atol=2e-13
    )
    geometry, _, _ = _return_geometry(field, top)
    s = np.linspace(0, 1, 25)
    u = 1 - p[:, None] / np.sqrt(p[:, None] ** 2 + s)
    d, _ = _arc_coordinates(*geometry, u)
    mu = d[:, :, 2] / np.linalg.norm(d, axis=2)
    exact = (
        top["branch"][:, None] * p[:, None] ** 2 / np.sqrt(p[:, None] ** 2 + q[:, None] ** 2 * s)
    )
    np.testing.assert_allclose(mu, exact, atol=3e-15)
    order = np.argsort(mu[::12, 0])
    assert np.all(np.diff(mu[::12][order], axis=0) > 0)


def _driven_dipole():
    from pynamit import InputPreparation

    inputs = InputPreparation(main_field_B0=30e-6, Nmax=6, Mmax=1, RI=RI, RM=RM, Ncs=6)
    grid = inputs.model_grid
    inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 8.0), grid=grid
    )
    basis = inputs.geometry.poloidal_basis
    g = np.zeros((2, basis.n.size))
    g[:, (basis.n == 1) & (basis.m == 1)] = 500
    external = np.zeros_like(g)
    # Include both parities. The n=2, m=1 driver by itself has
    # identical conjugate voltages on the two edges by symmetry.
    external[1, (basis.n <= 2) & (basis.m == 1)] = 3e-9
    inputs.set_coefficients(
        "gap_boundary", {"external_Br": external, "incoming_potential": g}, time=[0.0, 1.0]
    )
    return inputs


@pytest.mark.parametrize("closure", ["continued", "lobes", "shear"])
def test_return_changes_linkage_preserves_work_and_steady_state(closure):
    """Compare two passive closures of exactly the same cap currents."""
    inputs = _driven_dipole()
    options = dict(
        alfven_speed=1e6,
        max_order=1,
        cap_degree=4,
        closed_count=4,
        load_degree=8,
        current_basis="local",
    )
    t = np.array([0.0, 1.0])
    # Hold the trial current space fixed across all three comparisons.
    options["cap_profile"] = "flux"
    old = assemble_gap(inputs, t, **options, upper_closure="hemispheric")
    model = assemble_gap(inputs, t, **options, upper_closure=closure, reconstruct=True)
    np.testing.assert_array_equal(model["upper_loss"], old["upper_loss"])
    if closure == "continued":
        for key in ("Q", "D", "forcing"):
            np.testing.assert_allclose(model[key], old[key], rtol=1e-12, atol=1e-15)
        for key in ("H", "F"):
            assert np.linalg.norm(model[key] - old[key]) > 1e-6 * np.linalg.norm(old[key])
    else:
        # Two m=1 rim variations have no magnetic state. Recover
        # their currents from the voltage equation and compare all
        # raw currents with the independent static sheet solution.
        assert len(model["H"]) == len(old["H"]) - 2
        current = model["Q"] @ np.linalg.solve(model["D"], model["forcing"])
        # Use the orthonormal local-sheet coordinates and the loss
        # norm. Raw amplitudes mix A and A/Wb, including zeros.
        reference = np.linalg.solve(old["D"], old["forcing"])
        diff = old["Q"].T @ current - reference
        loss = np.linalg.cholesky((old["D"] + old["D"].T) / 2).T
        assert np.linalg.norm(loss @ diff) < 1e-11 * np.linalg.norm(loss @ reference)
        interface = model["interface"]
        jump = (interface["edge_branch"] > 0) * np.cos(interface["edge_longitude"])
        with pytest.raises(ValueError, match="generator"):
            gap_interface_forcing(model, np.zeros_like(interface["area"]), jump)
    assert np.linalg.norm(model["P_outer"] - old["P_outer"]) > 1e-6 * np.linalg.norm(
        old["P_outer"]
    )
    H = model["H"]
    np.linalg.cholesky(H)
    # For a generator in the load space, incoming minus outgoing
    # shear power equals the work delivered into the gap. Sample
    # both edges in addition to the cap interiors.
    y_static = np.linalg.solve(model["D"], model["forcing"][:, 0])
    port = model["interface"]
    steady = gap_interface_state(model, y_static, knot=0)
    samples = np.hstack((port["values"], port["edge_values"])).T
    incoming = np.r_[port["reference_potential"][:, 0], port["edge_reference_potential"][:, 0]] / 2
    voltage = np.r_[steady["potential"], steady["edge_potential"]]
    current = np.r_[steady["current"] * port["area"], steady["edge_current"] * port["edge_weight"]]
    traces = np.column_stack((incoming, voltage - incoming))
    waves = np.linalg.lstsq(samples, traces, rcond=None)[0]
    np.testing.assert_allclose(samples @ waves, traces, atol=1e-9)
    incident, outgoing = np.diag(waves.T @ port["K"] @ waves)
    assert incident > outgoing
    np.testing.assert_allclose(incident - outgoing, -voltage @ current, rtol=1e-11)
    rng = np.random.default_rng(612)
    # Isolate the voltage induced by the given flux rate. Random unit
    # coefficients mix A with A/Wb and can give GV-scale load voltages.
    y = np.zeros((len(H), 2))
    n = inputs.geometry.poloidal_basis.n
    rate = rng.normal(size=(len(n), 2)) * 1e-9
    state = gap_interface_state(model, y, upper_Br_rate=rate)
    # The work of the rotational electric field cancels the scalar
    # correction exactly, including the two independent edge measures.
    shift = [state[k + "scalar_potential"] - state[k + "potential"] for k in ("", "edge_")]
    power = -gap_interface_forcing(model, *shift)
    moments = model["load"]["sheet_moments"]
    expected = RM**3 * moments @ (rate / (n * (n + 1))[:, None])
    # Compare per ampere of absolute current. Axisymmetric currents
    # cancel exactly in the continuum for this rotational test.
    Q = model["Q"][: len(moments)]
    top = model["upper"]
    amps = (
        abs(Q.T @ top["jr"]) @ top["area"] + abs(Q.T @ top["edge_current"]) @ top["sheet_weight"]
    )
    scale = np.max(abs(rate)) * RM**2
    error = abs(power - Q.T @ expected)
    assert np.all(error <= 2e-13 * np.maximum(amps, 1)[:, None] * scale)
    with pytest.raises(ValueError, match="harmonic"):
        gap_interface_state(model, y, upper_Br_rate=rate[:, 0])
    # Linkage derivative includes the prescribed and induced fields.
    result = evolve_gap(inputs, t, **options, upper_closure=closure)
    d_ext = model["external"][:, 1] - model["external"][:, 0]
    dy = np.linalg.solve(H, model["forcing"][:, 0] - model["F"] @ d_ext)
    total = d_ext + n * (n + 1) / RM * (model["P_outer"].T @ (model["Q"] @ dy))
    np.testing.assert_allclose(result.upper_Br_rate[0], total, atol=1e-19)
    initial = gap_interface_state(model, np.zeros(len(H)), knot=0, upper_Br_rate=total)
    # The passing line closes the two edge legs. Their difference
    # tests the scalar trace in the retained nonconstant modes.
    edge = result.edge_scalar_potential.values
    south, north = np.split(edge, 2, axis=1)
    np.testing.assert_allclose(north - south, 0, atol=1e-7)
    vs, vn = np.split(result.edge_potential.values, 2, axis=1)
    if closure in ("lobes", "shear"):
        np.testing.assert_allclose(vn, vs, atol=1e-7)
    else:
        assert np.max(abs(vn - vs)) > 1e-4
    for name in ("upper_scalar_potential", "edge_scalar_potential"):
        np.testing.assert_allclose(
            result[name][0], initial[name.removeprefix("upper_")], atol=1e-10
        )


@pytest.mark.skipif(shutil.which("cc") is None, reason="The fixed IGRF experiment uses cc.")
def test_traced_return_at_grazing():
    """The l=1 field of a tangent ray is n cross h at either rim."""
    from experiments.gap_native.igrf_pairing import fields

    field, _ = fields(fixed_igrf=True)
    items = gap_current_items(1, 4, 4, current_basis="local", cap_profile="flux")
    top = gap_upper_boundary(
        field, items, RI, RM, cap_count=12, longitude_count=16, flux_weighted_sheets=True
    )
    basis = SHBasis(5, 5)
    bulk, edge = gap_return_integrals(field, top, basis)
    other, rim = gap_return_integrals(field, top, basis, nodes=40)
    np.testing.assert_allclose(bulk, other, atol=1e-12)
    np.testing.assert_allclose(edge, rim, atol=1e-12)
    first = basis.n == 1
    grid = top["sheet_grid"]
    _, bt, bp = np.asarray(field.evaluate(grid, RM))
    polarity = np.sign(top["field"][0, 0]) * top["branch"][0] * top["sheet_branch"]
    south = basis.scalar_evaluation_array(grid, gradient_component="theta")
    east = basis.scalar_evaluation_array(grid, gradient_component="phi")
    expected = (polarity / np.hypot(bt, bp))[:, None] * (bt[:, None] * east - bp[:, None] * south)
    np.testing.assert_allclose(edge[:, first], expected[:, first], atol=1e-10)
    assert np.max(abs(bulk[:, basis.m == 0])) > 0.01
    lobes, edge = gap_return_integrals(field, top, basis, separate_lobes=True)
    other, _ = gap_return_integrals(field, top, basis, nodes=96, separate_lobes=True)
    np.testing.assert_array_equal(edge, 0)
    np.testing.assert_allclose(lobes, other, atol=2e-13)
    assert np.max(abs(lobes[:, basis.m == 0])) > 1e-3


@pytest.mark.skipif(shutil.which("cc") is None, reason="The fixed IGRF experiment uses cc.")
@pytest.mark.parametrize("order", [0, 1])
def test_matching_every_load_phase_at_traced_rim(order):
    """Trace matching, cap neutrality and power for all currents."""
    from experiments.gap_native.igrf_pairing import fields
    from kompe.constants import MU0

    from pynamit.simulation.electrodynamics.gap_alfven import (
        complete_lobe_rim,
        gap_hemispheric_load,
    )
    from pynamit.simulation.electrodynamics.gap_evolution import gap_circuit_basis

    field, _ = fields(fixed_igrf=True)
    items = gap_current_items(order, 4, 4, current_basis="local", cap_profile="flux")
    top = gap_upper_boundary(
        field, items, RI, RM, cap_count=16, longitude_count=24, flux_weighted_sheets=True
    )
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    load = gap_hemispheric_load(top, density, load_degree=8, max_order=3)
    initial = top["edge_current"].copy()
    complete_lobe_rim(top, load, items, 3)
    Q = gap_circuit_basis(
        field, items, RI, RM, 0, upper=top, hemispheric=True, lobe_loss=load["D"]
    )
    # In IGRF even a zonal current excites higher voltage modes.
    diff = Q.T @ (top["edge_current"] - initial)
    assert np.linalg.norm(diff) > 0
    south, north = np.split(diff, 2, axis=1)
    delivery = Q.T @ top["jr"] * top["area"]
    edge = Q.T @ top["edge_current"] * top["sheet_weight"]
    # Compare each column per ampere of delivered unsigned current.
    scale = np.maximum(1, abs(delivery).sum(axis=1) + abs(edge).sum(axis=1))
    np.testing.assert_allclose((south + north) / scale[:, None], 0, atol=1e-13)
    for side in [-1, 1]:
        net = delivery[:, top["branch"] == side].sum(axis=1) + edge[
            :, top["sheet_branch"] == side
        ].sum(axis=1)
        np.testing.assert_allclose(net / scale, 0, atol=1e-13)
    rhs = load["cap_values"] @ delivery.T + load["sheet_values"] @ edge.T
    phi = np.linalg.solve(load["K"], rhs)
    vs, vn = np.split(load["sheet_values"].T @ phi, 2, axis=0)
    jump = (vn - vs) / scale
    np.testing.assert_allclose(jump - jump.mean(axis=0), 0, atol=1e-12)
    loss = Q.T @ load["D"] @ Q
    np.testing.assert_allclose((loss - phi.T @ rhs) / np.outer(scale, scale), 0, atol=2e-13)


def test_spherical_shear_normalization():
    """Test both radius factors against the exact dipole work."""
    inputs = _driven_dipole()
    model = assemble_gap(
        inputs,
        [0.0, 1.0],
        alfven_speed=1e6,
        max_order=1,
        cap_degree=4,
        closed_count=4,
        load_degree=10,
        reconstruct=True,
    )
    assert model["attrs"]["upper_closure"] == "shear"
    top = model["upper"]
    port = model["interface"]
    # u=sin(theta)cos(phi), Y=sin(theta)cos(theta)sin(phi).
    angle, phi = np.deg2rad(top["grid"].theta), np.deg2rad(top["grid"].phi)
    x, s = np.cos(angle), np.sin(angle)
    basis = inputs.geometry.poloidal_basis
    Y = np.asarray(basis.scalar_evaluation_array(top["grid"], persist=False))
    test = np.linalg.lstsq(Y, s * x * np.sin(phi), rcond=None)[0]
    bdot = test * basis.n * (basis.n + 1) / RM**2
    j = 3 * abs(x) * s * np.cos(phi) / np.sqrt(1 + 3 * x**2)
    edge = 0.5 * np.cos(top["sheet_longitude"])
    bulk = (j * top["area"] / RM**2) @ (port["inductive_voltage"] @ bdot)
    rim = (edge * top["sheet_weight"]) @ (port["edge_inductive_voltage"] @ bdot)
    assert bulk + rim == pytest.approx(np.pi / 9, abs=1e-8)
