"""Test physical reconstruction from live and saved gap states."""

import numpy as np
import pytest
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit import InputPreparation, Simulation, SimulationResults

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI, RM = 6500e3, 9567.15e3


def example(
    *,
    order=1,
    degree=4,
    hall=8,
    driven=True,
    wind=True,
    tilted=False,
    load_degree=16,
    cap_degree=3,
    closed_count=3,
    times=(0, 0.5, 1, 8),
    **options,
):
    """Combine a field ramp, cap voltage and neutral wind."""
    inputs = InputPreparation(
        Nmax=degree, Mmax=order, Ncs=max(4, degree // 2), RI=RI, RM=RM, main_field_B0=3e-5
    )
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=hall * one, grid=grid)
    if wind:
        u = 50 * np.sin(np.deg2rad(grid.theta))
        inputs.set_neutral_wind(0 * u, u, grid=grid)
    basis = inputs.geometry.poloidal_basis
    e = np.zeros((3, len(basis.n)))
    e[1:, (basis.n == 1) & (basis.m == 0)] = 1e-8
    g = np.zeros_like(e)
    if tilted:
        e[1:, np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]] = 3e-9
    if driven:
        g[1:, np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]] = 1000
    inputs.set_coefficients(
        "gap_boundary", {"external_Br": e, "incoming_potential": g}, time=[0, 1, 8]
    )
    sim = Simulation.from_inputs(inputs)
    sim.evolve_inductive_gap(
        times,
        upper_closure="common",
        alfven_speed=1e6,
        cap_degree=cap_degree,
        closed_count=closed_count,
        load_degree=load_degree,
        **options,
    )
    return sim


@pytest.mark.parametrize("stream", [None, 7])
def test_saved_sheets(tmp_path, stream):
    """Recover sheet work, magnetic jumps and Faraday circulation."""
    sim = example(stream_degree=stream)
    sim.save(tmp_path / "run", artifact_storage="netcdf")
    result = SimulationResults.from_directory(tmp_path / "run")
    run = result.reconstruct_gap()
    snapshot = run.at(0.5)
    saved = result.inductive_gap.isel(time=1)
    assert abs(snapshot.power.residual) < 1e-3
    top = snapshot.upper
    ion = snapshot.ionosphere
    np.testing.assert_allclose(top.area @ top.load_loss, saved.alfven_power, rtol=1e-9)
    np.testing.assert_allclose(ion.area @ ion.joule_heating, saved.joule_power, rtol=1e-10)
    for surface in (ion, top):
        assert np.max(abs(surface.faraday_residual.values)) < 2e-17
        assert np.max(abs(surface.current_residual.values)) < 1e-4
        # Cross the sheet from smaller to larger r.
        sign = -1 if surface is ion else 1
        jump = sign * (surface.B_other.values - surface.B.values)
        np.testing.assert_array_equal(jump[0], 0.0)
        np.testing.assert_allclose(np.stack((-jump[2], jump[1])) / MU0, surface.K, atol=1e-16)
        assert abs((surface.E * surface.B0).sum("component")).max() < 1e-18
    live = sim.results.reconstruct_gap().at(3)
    middle = run.at(3)
    np.testing.assert_allclose(middle.ionosphere.E, live.ionosphere.E)
    np.testing.assert_allclose(middle.upper.B, live.upper.B)


def test_dipole_ramp():
    """Recover the analytic conducting sphere in a uniform ramp.

    As Hall conductance tends to zero, the degree-one sheet
    moment obeys tau h' + h = -tau e', without parallel current.
    """
    run = example(
        degree=1, order=0, hall=1e-8, wind=False, driven=False, times=[1.0, 8.0]
    ).results.reconstruct_gap()
    t, r = 0.5, 7e6
    tau = MU0 * 5 * RI / 3
    rate = 1e-8
    h = tau * rate * np.expm1(-t / tau)
    dh = -rate * np.exp(-t / tau)
    d, dd = h * (RI / r) ** 3, dh * (RI / r) ** 3
    grid = SphericalGrid(theta=[30.0, 75.0, 120.0], phi=[5.0, 60.0, 305.0])
    z = run.at(t).volume(r, grid, node_count=4)
    theta = np.deg2rad(grid.theta)
    c, s = np.cos(theta), np.sin(theta)
    np.testing.assert_allclose(z.B[0], (rate * t + d) * c, atol=1e-18)
    np.testing.assert_allclose(z.B[1], (-rate * t + d / 2) * s, atol=1e-18)
    np.testing.assert_allclose(z.dB_dt[0], (rate + dd) * c, atol=1e-18)
    np.testing.assert_allclose(z.dB_dt[1], (-rate + dd / 2) * s, atol=1e-18)
    np.testing.assert_allclose(z.A[2], r * (rate * t + d) * s / 2, atol=1e-11)
    np.testing.assert_allclose(z.E[2], -r * (rate + dd) * s / 2, atol=1e-11)
    np.testing.assert_allclose(z.E[:2], 0, atol=1e-10)
    np.testing.assert_allclose(z.j, 0, atol=1e-18)
    np.testing.assert_allclose(z.poynting_flux[0], -z.E[2] * z.B[1] / MU0, atol=1e-16)
    np.testing.assert_allclose(z.magnetic_energy_density, (z.B**2).sum("component") / (2 * MU0))
    left, right = run.at(1.0, side="left"), run.at(1.0)
    np.testing.assert_allclose(left.upper.B, right.upper.B)
    np.testing.assert_allclose(left.incident[:, 1], rate)
    np.testing.assert_allclose(right.incident[:, 1], 0)
    assert np.linalg.norm(left.upper.dB_dt - right.upper.dB_dt) > 1e-9


def test_separatrix_and_regular_points():
    """Keep sheets and regular currents distinct on every shell."""
    f = example().results.reconstruct_gap().at(0.5)
    lower, middle, upper = [f.separatrix(r) for r in (RI, 7e6, RM)]
    for z in (lower, middle, upper):
        n = len(z.point) // 2
        assert np.linalg.norm(z.line_current) > 1
        np.testing.assert_allclose(
            np.cross(z.normal.values.T, z.B_jump.values.T).T / MU0, z.K, atol=1e-16
        )
        np.testing.assert_allclose((z.K * z.normal).sum("component"), 0, atol=1e-16)
        # The same line measure, in A per label radian, reaches
        # all three shells including the pair of upper endpoints.
        step = n // (len(middle.point) // 2)
        np.testing.assert_allclose(z.line_current[::step], middle.line_current, atol=1e-9)
    assert np.linalg.norm(lower.current_residual) < 1e-3 * np.linalg.norm(lower.line_current)
    assert np.linalg.norm(upper.current_residual) < 1e-3 * np.linalg.norm(upper.line_current)
    # Probe the jump independently from the two volume fields.
    errors = []
    for distance in (100.0, 1.0):
        pair = f.across_separatrix(
            7e6,
            np.arange(middle.sizes["point"]),
            distance_m=distance,
            step_m=distance / 5,
            electric=False,
        )
        cap, belt = pair.B.sel(side="cap").values, pair.B.sel(side="belt").values
        np.testing.assert_allclose(
            pair.theta.sel(side="cap"), middle.theta - middle.leg * np.rad2deg(distance / 7e6)
        )
        errors.append(np.linalg.norm(cap - belt - middle.B_jump) / np.linalg.norm(middle.B_jump))
    assert errors[1] < 0.2 * errors[0] and errors[1] < 2e-3
    grid = SphericalGrid(theta=middle.theta.values, phi=middle.phi.values)
    with pytest.raises(ValueError, match="separatrix"):
        f.volume(7e6, grid)
    with pytest.raises(ValueError, match="inside"):
        f.volume(RI, grid)
    with pytest.raises(ValueError, match="regular"):
        f.line_balance([0.0], [20.0])
    with pytest.raises(ValueError, match="side"):
        f.run.at(100.0)


def test_checkpoints_and_both_legs():
    """Discriminate a reversed northern leg and mismatched inputs."""
    sim = example(times=[0.0, 0.25, 0.75, 1.0, 2.0, 8.0])
    saved = sim.results.inductive_gap
    run = example(times=[0.0, 0.25, 8.0]).results.reconstruct_gap()
    np.testing.assert_allclose(run.at(2.0).ionosphere.E[1], saved.E_theta[4], atol=2e-15)
    a = run.at(0.5).volume(
        7e6, SphericalGrid(theta=[30.0, 75.0, 120.0], phi=[35.0, 45.0, 55.0]), node_count=6
    )
    assert np.linalg.norm(a.j) > 1e-11
    np.testing.assert_allclose(a.parallel_E, 0, atol=2e-10)
    saved["Br"].values[1, 0] += 1e-9
    with pytest.raises(ValueError, match="Saved Br"):
        sim.results.reconstruct_gap().at(0.25)


def test_independent_curls_and_time_derivative():
    """Differentiate in space and time on independent stencils."""
    run = example(degree=8).results.reconstruct_gap()
    grid = SphericalGrid(theta=[30.0], phi=[35.0])
    sample = run.at(0.5).check_volume(7e6, grid, node_count=6)
    norm = np.linalg.norm
    assert norm(sample.curl_A_residual) < 2e-6 * norm(sample.B)
    assert norm(sample.faraday_residual) < 2e-6 * norm(sample.dB_dt)
    assert norm(sample.ampere_residual) < 5e-4 * norm(sample.j)
    assert 7e6 * norm(sample.div_B) < 1e-5 * norm(sample.B)
    assert 7e6 * norm(sample.div_j) < 1e-5 * norm(sample.j)
    dt = 1.0e-4
    before, after = [run.at(t).volume(7e6, grid, electric=False) for t in (0.5 - dt, 0.5 + dt)]
    np.testing.assert_allclose(
        (after.B - before.B) / (2 * dt), sample.dB_dt, atol=1e-16, rtol=1e-6
    )


def test_closed_dipole_energy():
    """Integrate the zonal toroidal field in apex coordinates."""
    # For a tube with apex L and x = cos(theta), r=L(1-x²).
    # Ampere gives B_phi = mu0 I(L)/(r sin(theta)), where I
    # is the enclosed current per radian. At fixed L the factor
    # 1-x² from dr cancels the denominator in the energy.
    z, w = np.polynomial.legendre.leggauss(48)
    z, w = (z + 1) / 2, w / 2
    height = RM - RI
    apex = RI + height * z**2
    u = z[:, None] ** 2 + (1 - z[:, None] ** 2) * z
    profiles = np.polynomial.legendre.legvander(2 * u - 1, 5)
    dipole = 3e-5 * EARTH_RADIUS_M**3
    flux = dipole * (RM - apex[:, None]) * w / (RI + height * u) ** 2
    current = np.einsum("ij,ijk->ik", flux, profiles)
    weight = 2 * height * z * w * np.sqrt(1 - RI / apex)
    expected = 4 * np.pi * MU0 * (current.T * weight) @ current

    saved = example(order=0, driven=False, closed_count=6, load_degree=8).results
    run = saved.reconstruct_gap()
    # Closed tubes come first. These zonal currents give no
    # poloidal field or current on the upper boundary.
    H = run.system["H"][:6, :6]
    scale = np.sqrt(expected.diagonal())
    assert np.max(abs(H - expected) / np.outer(scale, scale)) < 1e-6


def test_saved_radial_quadrature():
    """Rebuild old and explicitly refined magnetic quadratures."""
    for count in (8, 16):
        result = example(radial_nodes_per_piece=count).results
        if count == 8:
            del result.inductive_gap.attrs["radial_nodes_per_piece"]
        run = result.reconstruct_gap()
        assert run.system["magnetic"]["radial_rule"]["nodes_per_piece"] == count
        run.at(0.5)  # Check against the stored state.
    with pytest.raises(ValueError, match="radial_nodes_per_piece"):
        example(radial_nodes_per_piece=2.5)


def test_ideal_line_voltages():
    """Compare nonzero closed-line and cap voltages with both sheets."""
    labels = ([12.0, 22.0, 55.0, -48.0, 72.0], [10.0, 60.0, 27.0, 35.0, 190.0])
    residuals = []
    for degree in (4, 16):
        saved = example(degree=degree, tilted=True).results
        f = saved.reconstruct_gap(potential_degree=None).at(0.5)
        lines = f.line_balance(*labels, node_count=12)
        if degree == 16:
            refined = f.line_balance(*labels, node_count=24)
            np.testing.assert_allclose(lines.loop_residual, refined.loop_residual, atol=2e-3)
        regional = saved.reconstruct_gap().at(0.5).line_balance(*labels, node_count=12)
        np.testing.assert_allclose(regional.inductive_voltage, lines.inductive_voltage)
        assert abs(regional.loop_residual).max() < (7.0 if degree == 4 else 1.1)
        assert np.min(abs(lines.inductive_voltage)) > 50.0
        residuals.append(np.max(abs(lines.loop_residual.values[[0, 1, 3, 4]])))
    assert residuals[1] < 0.01 * residuals[0]
    assert residuals[1] < 4.0


def test_regional_voltage_in_saved_solution(tmp_path):
    """Use the same potential for loops and the volume field."""
    sim = example(degree=4, tilted=True)
    sim.save(tmp_path / "tilted", artifact_storage="netcdf")
    saved = SimulationResults.from_directory(tmp_path / "tilted")
    with pytest.raises(ValueError, match="potential_degree"):
        saved.reconstruct_gap(potential_degree=100)
    old = saved.reconstruct_gap(potential_degree=None).at(0.5)
    run = saved.reconstruct_gap()
    assert run.potential_degree == 24
    f = run.at(0.5)
    finer = saved.reconstruct_gap(potential_degree=32).at(0.5)
    for a, b in ((f.ionosphere, finer.ionosphere), (f.upper, finer.upper)):
        np.testing.assert_allclose(a.Phi, b.Phi, atol=1e-6)
    for a, b in ((old.ionosphere, f.ionosphere), (old.upper, f.upper)):
        for key in ("B", "E", "K", "faraday_residual", "current_residual"):
            np.testing.assert_allclose(a[key], b[key])
        assert abs(np.average(b.Phi, weights=b.area)) < 1e-9
    labels = ([12.0, 22.0, 55.0, -48.0, 72.0], [10.0, 60.0, 27.0, 35.0, 190.0])
    check = f.line_balance(*labels, node_count=12)
    assert np.max(abs(check.loop_residual)) < 7.0
    grid = SphericalGrid(theta=[30.0, 75.0, 120.0], phi=[35.0, 45.0, 55.0])
    z = f.volume(7e6, grid, node_count=6)
    np.testing.assert_allclose(z.parallel_E, 0.0, atol=2e-10)
