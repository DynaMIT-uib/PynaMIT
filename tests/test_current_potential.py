"""Independent checks of smooth and sheet-current reconstruction."""

from types import SimpleNamespace

import numpy as np
import pytest
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context, get_array_module, get_backend
from scipy.integrate import quad
from scipy.linalg import eigvalsh
from scipy.special import gammaln, lpmv, roots_legendre
from scripts.tools import check_gap_reconstruction as field_audit
from scripts.tools.check_current_potential import (
    _weak_balance_report,
    current_potential_field_operator,
    current_potential_source,
    regional_weak_faraday_residual,
    smooth_current_operator,
    weak_faraday_residual,
)
from scripts.tools.check_dipole_gap import boundary_quadrature
from scripts.tools.check_gap_reconstruction import (
    current_field_energy,
    prepare_current_layer_field,
)
from scripts.tools.check_grazing_current import (
    grazing_toroidal_field,
    grazing_volume_current_coordinates,
)

from pynamit.simulation.electrodynamics import dipole_junction
from pynamit.simulation.electrodynamics.alfven import (
    alfven_reference_operators,
    dipole_boundary_voltage_embedding,
)
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import (
    _closed_band_legendre_integrals,
    _coulomb_fourier_integrals,
    _shell_neumann_green,
    dipole_current_layer_field_operator,
    junction_current_field_operator,
    junction_double_layer_field_operator,
)
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)
from pynamit.simulation.electrodynamics.gap_field import (
    gap_current_projection_operators,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)


@pytest.fixture
def smooth_gap():
    """Smooth currents passed through the actual SH reconstruction."""
    a, R = 6.5e6, 13e6
    basis, grid = SHBasis(13, 2, schmidt_quasi_normalized=False), gauss_legendre_grid(16)
    edges = np.linspace(a, R, 7)
    modes = [(0, 1), (2, 0), (-2, 5)]
    radial, horizontal = gap_current_projection_operators(
        lambda r: smooth_current_operator(modes, grid, r, inner_radius=a),
        SphericalTransform(basis, grid, area_weighted=True),
        shell_edges=edges,
    )
    xp = get_array_module()
    return SimpleNamespace(
        inner_radius=a,
        outer_radius=R,
        current_field_basis=basis,
        shell_edges=edges,
        grid=grid,
        radial_current=radial,
        horizontal_current=horizontal,
        volume_current_coordinates=as_linear_map(xp.eye(len(modes))),
        junction_orders=np.empty(0, dtype=int),
        voltage_basis=basis,
        voltage_embedding=dipole_boundary_voltage_embedding(basis),
    )


def test_weak_faraday_electrostatic_mapping_has_no_net_work(smooth_gap):
    """Phi=V*f*cos(2phi) is ideal and curl-free throughout the gap."""
    gap, xp = smooth_gap, get_array_module()
    a, R, V = gap.inner_radius, gap.outer_radius, 320.0
    theta, phi = (xp.deg2rad(xp.asarray(v)) for v in (gap.grid.theta, gap.grid.phi))
    E = (
        2
        * V
        / a
        * xp.stack(
            (-xp.sin(theta) * xp.cos(theta) * xp.cos(2 * phi), xp.sin(theta) * xp.sin(2 * phi))
        )
    )
    potential = V * a / R * xp.sin(theta) ** 2 * xp.cos(2 * phi)
    Y, area = (
        gap.voltage_basis.scalar_evaluation_array(gap.grid),
        xp.asarray(gap.grid.area_weights),
    )
    coefficient = (Y.T @ (area * potential)) / xp.einsum("pi,p,pi->i", Y, area, Y)
    voltage = gap.voltage_embedding.adjoint()(coefficient)
    np.testing.assert_allclose(Y @ gap.voltage_embedding(voltage), potential, atol=3e-12)
    result = weak_faraday_residual(gap, xp.zeros(3), E, voltage, test_degree=2)
    work = result["energy_dual_norms"]
    # Equal conjugate voltages with shared alpha give cancelling
    # hemispheric work on EACH sphere, not only between the spheres.
    assert float(xp.max(xp.abs(E))) > 1e-5
    assert work["sheet"] < 1e-10
    assert work["upper"] < 1e-10
    assert work["residual"] < 1e-10
    assert result["rate_relative_residual"] is None


def test_weak_balance_reports_cancellation_and_zero_rate_without_a_floor():
    """A small power-balance residual need not be a small rate error."""
    import json

    xp = get_array_module()
    gram = xp.asarray([[4.0]])
    volume = xp.asarray([[1.0, 0.0, 0.0, 1e-20]])
    sheet = xp.asarray([[1000.0, 1.0, 0.0, 0.0]])
    upper = xp.asarray([[-998.9, -1.0, 0.0, 0.0]])
    report = _weak_balance_report(gram, volume, sheet, upper, {"one": [0]})
    np.testing.assert_allclose(report["balance_relative_residual"], [0.1 / 1999.9, 0, 0, 1])
    np.testing.assert_allclose(report["rate_relative_residual"][0], 0.1)
    assert report["rate_relative_residual"][1:3] == [None, None]
    assert report["rate_relative_residual"][3] == 1.0
    assert report["groups"]["one"]["rate_relative_residual"] == report["rate_relative_residual"]
    json.dumps(report, allow_nan=False)


def test_weak_faraday_inductive_history_retains_nonzero_volume_work(smooth_gap):
    """b_phi=beta*(a/r)^3*sin(theta)^3/2 with an analytic ideal E."""
    gap, xp = smooth_gap, get_array_module()
    a, R = gap.inner_radius, gap.outer_radius
    rate = xp.asarray([[3e-11, -2e-11], [0, 0], [0, 0]])
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    E = (
        xp.stack((a * xp.sin(theta) * xp.cos(theta) ** 2, xp.zeros_like(theta)))[..., None]
        * rate[0]
    )
    potential = a**3 / (3 * R) * xp.cos(theta)[:, None] ** 3 * rate[0]
    Y, area = (
        gap.voltage_basis.scalar_evaluation_array(gap.grid),
        xp.asarray(gap.grid.area_weights),
    )
    coefficient = (Y.T @ (area[:, None] * potential)) / xp.einsum("pi,p,pi->i", Y, area, Y)[
        :, None
    ]
    voltage = gap.voltage_embedding.adjoint()(coefficient)
    result = weak_faraday_residual(gap, rate, E, voltage, test_degree=2, radial_order=6)
    np.testing.assert_allclose(result["balance_relative_residual"], 0, atol=2e-11)
    np.testing.assert_allclose(result["rate_relative_residual"], 0, atol=4e-11)
    # P1(2f-1)=2f-1: recover the self-pairing of the raw f current.
    volume = np.asarray(result["moments_W_per_T"]["volume"])
    expected = 16 * np.pi / 105 * a**3 / MU0 * (1 - (a / R) ** 3) * rate[0]
    np.testing.assert_allclose((volume[0] + volume[1]) / 2, expected, rtol=2e-11)
    # Reversing the Faraday sign must be detected, not normalized away.
    reversed_result = weak_faraday_residual(gap, -rate, E, voltage, test_degree=2, radial_order=6)
    assert np.min(reversed_result["balance_relative_residual"]) > 0.1


@pytest.mark.parametrize("inductive", [False, True])
def test_independent_cap_tests_obey_electrostatic_and_inductive_faraday(smooth_gap, inductive):
    """Check nonzero work on each cap, not conjugate cancellation."""
    gap, xp = smooth_gap, get_array_module()
    a, R = gap.inner_radius, gap.outer_radius
    c = np.sqrt(1 - a / R)
    gap.grid = boundary_quadrature([-1, -c, 0, c, 1], 28, 5)
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    sine, mu = xp.sin(theta), xp.cos(theta)
    if inductive:
        # Same analytic torsional history as the global weak test.
        rate = xp.asarray([3e-11, 0, 0])
        E = xp.stack((a * sine * mu**2 * rate[0], xp.zeros_like(theta)))
        potential = a**3 / (3 * R) * mu**3 * rate[0]
    else:
        # Ideal, curl-free Phi=V*(1-f/fc)^2 in the caps, zero in
        # the closed region; Phi and its gradient join continuously.
        rate, V = xp.zeros(3), 340.0
        x = R / a * sine**2
        E = xp.stack((4 * V * R / a**2 * sine * mu * (1 - x) * (x < 1), xp.zeros_like(theta)))
        potential = V * (mu**4 - 1 / 5)  # Explicit voltage gauge.
    Y, area = (
        gap.voltage_basis.scalar_evaluation_array(gap.grid),
        xp.asarray(gap.grid.area_weights),
    )
    coefficient = (Y.T @ (area * potential)) / xp.einsum("pi,p,pi->i", Y, area, Y)
    voltage = gap.voltage_embedding.adjoint()(coefficient)
    result = regional_weak_faraday_residual(gap, rate, E, voltage, test_degree=3, radial_order=12)
    for region in ("north", "south", "closed") if inductive else ("north", "south"):
        cap = result["by_region"][region]
        assert cap["energy_dual_norms"]["sheet"] > 1
        assert cap["balance_relative_residual"] < 2e-10
    # Omitting the upper boundary would break either exact history.
    wrong = regional_weak_faraday_residual(
        gap, rate, E, 0 * voltage, test_degree=3, radial_order=12
    )
    for region in ("north", "south"):
        assert wrong["by_region"][region]["balance_relative_residual"] > 0.05
    assert result["by_region"]["closed"]["energy_dual_norms"]["upper"] == 0


def test_regional_weak_faraday_retains_the_inductive_junction_field(smooth_gap):
    """Exact torsional induction with a separating current sheet.

    b_phi=a*beta/(r*sin(theta)) on closed lines, zero on caps.
    Omega=-a*beta_dot*(r/sin(theta)^2)^2*cos(theta)/M gives
    E=-Omega*grad(psi), hence curl(E)=-b_dot, including the jump:
    E's jump is normal to the separator and creates no delta curl.
    """
    gap, xp = smooth_gap, get_array_module()
    a, R = gap.inner_radius, gap.outer_radius
    c = np.sqrt(1 - a / R)
    gap.grid = boundary_quadrature([-1, -c, 0, c, 1], 32, 5)
    gap.volume_current_coordinates = as_linear_map(xp.zeros((3, 1)))
    gap.junction_orders = np.array([0])
    gap.junction_amplitude_operator = as_linear_map(xp.ones((1, 1)))
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    sine, mu = xp.sin(theta), xp.cos(theta)
    rate = xp.asarray([2e-11])
    E = xp.stack((2 * a * rate[0] * mu**2 / sine**3 * (sine**2 > a / R), xp.zeros_like(theta)))
    result = regional_weak_faraday_residual(
        gap, rate, E, xp.zeros(gap.voltage_embedding.input_shape), test_degree=3, radial_order=12
    )
    assert result["by_region"]["closed"]["balance_relative_residual"] < 2e-10
    assert result["by_region"]["closed"]["energy_dual_norms"]["volume"] > 1
    for region in ("north", "south"):
        assert result["by_region"][region]["energy_dual_norms"]["residual"] == 0


def test_weak_volume_pairing_matches_full_field_and_continuous_junction(smooth_gap):
    """Full angular quadrature, without selecting low modes."""
    gap, xp = smooth_gap, get_array_module()
    a, R, basis = gap.inner_radius, gap.outer_radius, gap.current_field_basis
    gap.junction_orders = np.array([0, 1, -2])
    gap.junction_amplitude_operator = as_linear_map(xp.eye(3))
    rate = xp.asarray([3e-11, -2e-11, 7e-11])
    result = weak_faraday_residual(
        gap,
        rate,
        xp.zeros((2, gap.grid.size)),
        xp.zeros(gap.voltage_embedding.input_shape),
        test_degree=1,
        radial_order=12,
    )
    orders = [0, 1, 2, -1, -2]
    modes = [(m, k) for m in orders for k in range(2)]
    test_basis = SHBasis(5, 2)
    source = current_potential_source(test_basis, modes)
    coordinates = xp.asarray(np.kron(np.eye(len(orders)), [[1, -1], [0, 2]]))
    jr, jdf = gap.radial_current(rate), gap.horizontal_current(rate)
    solid = SolidHarmonicOperators(basis)
    nodes, weights = roots_legendre(12)
    expected = xp.zeros(len(modes))
    for lower, upper in zip(gap.shell_edges[:-1], gap.shell_edges[1:], strict=True):
        c0, c1 = np.sqrt(1 - np.array([upper, lower]) / R)
        for c, dc in zip((c0 + c1 + (c1 - c0) * nodes) / 2, (c1 - c0) * weights / 2, strict=True):
            r, dr = R * (1 - c**2), 2 * R * c * dc
            grid = boundary_quadrature([-1, -c, c, 1], 24, 7)
            v = (
                current_potential_field_operator(
                    test_basis, modes, source, grid, r, inner_radius=a, outer_radius=R
                ).to_array()
                @ coordinates
            )
            B = gap_radial_current_field_operator(solid, grid, r, gap.shell_edges)(jr)
            B += gap_shell_current_field_operator(solid, grid, r, gap.shell_edges)(jdf)
            B += junction_current_field_operator(
                basis,
                gap.junction_orders,
                grid,
                r,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=32,
            )(rate)
            expected += (
                r**2 * dr / MU0 * xp.einsum("cpk,p,cp->k", v, xp.asarray(grid.area_weights), B)
            )
    np.testing.assert_allclose(result["moments_W_per_T"]["volume"], expected, rtol=2e-10, atol=2e3)


@pytest.fixture
def connected_gap():
    """Direct toroidal reconstruction, without any radial SH samples."""
    xp = get_array_module()
    a, R = 6.5e6, 13e6
    currents = DipoleCurrentBasis(3, 2, inner_radius=a, outer_radius=R, dipole_moment=-1)
    basis, edges = SHBasis(5, 2), np.linspace(a, R, 4)
    return SimpleNamespace(
        inner_radius=a,
        outer_radius=R,
        current_basis=currents,
        current_field_basis=basis,
        current_quadrature_order=24,
        shell_edges=edges,
        grid=gauss_legendre_grid(8),
        radial_current=None,
        horizontal_current=as_linear_map(
            xp.zeros((edges.size - 1, basis.coefficient_count, currents.coefficient_count)),
            input_shape=(currents.coefficient_count,),
        ),
        volume_current_coordinates=as_linear_map(xp.eye(currents.coefficient_count)),
        junction_orders=np.empty(0, dtype=int),
        voltage_basis=basis,
        voltage_embedding=dipole_boundary_voltage_embedding(basis),
    )


@pytest.mark.parametrize("regional", [False, True])
def test_direct_current_weak_faraday_retains_exact_inductive_history(connected_gap, regional):
    """Alpha proportional to f has an exact Faraday history."""
    gap, xp = connected_gap, get_array_module()
    a, R, currents = gap.inner_radius, gap.outer_radius, gap.current_basis
    raw = np.zeros(currents.raw_shape)
    raw[0, 0, :2] = [0.75, 0.25 / np.sqrt(3)]  # f on closed lines.
    raw[1:, 0] = np.array([1 / 4, 1 / 20, -1 / 4, -1 / 20]) / (
        2 * np.sqrt(2 * np.arange(4) + 1)
    )  # u*f on caps, in normalized Legendre coordinates.
    beta_dot = xp.asarray([3e-11, -2e-11])
    rate = currents.embedding.adjoint()(xp.asarray(raw.ravel()))[:, None] * beta_dot
    c = np.sqrt(1 - a / R)
    gap.grid = boundary_quadrature([-1, -c, c, 1], 20, 5)
    theta = xp.deg2rad(xp.asarray(gap.grid.theta))
    E = xp.stack((a * xp.sin(theta) * xp.cos(theta) ** 2, xp.zeros_like(theta)))
    E = E[..., None] * beta_dot
    potential = a**3 / (3 * R) * xp.cos(theta)[:, None] ** 3 * beta_dot
    Y, area = (
        gap.voltage_basis.scalar_evaluation_array(gap.grid),
        xp.asarray(gap.grid.area_weights),
    )
    coefficient = Y.T @ (area[:, None] * potential)
    coefficient /= xp.einsum("pi,p,pi->i", Y, area, Y)[:, None]
    voltage = gap.voltage_embedding.adjoint()(coefficient)
    diagnostic = regional_weak_faraday_residual if regional else weak_faraday_residual
    result = diagnostic(gap, rate, E, voltage, test_degree=1, radial_order=10, angular_order=24)
    np.testing.assert_allclose(result["balance_relative_residual"], 0, atol=2e-8)
    assert np.all(np.asarray(result["energy_dual_norms"]["volume"]) > 1)
    if regional:
        for region in ("north", "south", "closed"):
            np.testing.assert_allclose(
                result["by_region"][region]["balance_relative_residual"], 0, atol=2e-8
            )


def test_direct_toroidal_weak_pairing_keeps_both_fourier_phases(connected_gap):
    """The current f*cos/sin(2phi) has a degree-three toroidal field."""
    gap, xp = connected_gap, get_array_module()
    currents, a, R = gap.current_basis, gap.inner_radius, gap.outer_radius
    raw = np.zeros(currents.raw_shape + (2,))
    for column, m in enumerate((2, -2)):
        index = list(currents.orders).index(m)
        raw[0, index, 0, column] = 1
        order = abs(m)
        raw[1:, index, :2, column] = np.array([1 / np.sqrt(order + 1), 1 / np.sqrt(order + 3)]) / (
            order + 2
        )  # u in each cap cancels 1/u.
    rate = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, 2)))
    result = weak_faraday_residual(
        gap,
        rate,
        xp.zeros((2, gap.grid.size, 2)),
        xp.zeros(gap.voltage_embedding.input_shape + (2,)),
        test_degree=0,
        radial_order=10,
        angular_order=24,
    )
    # T=-a^3/(6*r^3)*cos(theta)*sin(theta)^2*phase. Use
    # integral |grad_Omega Y_32|² = 12*integral Y_32² and integrate
    # r^-4 analytically. Poloidal fields are exactly orthogonal.
    energy = 16 * np.pi * a**3 / (945 * MU0) * (1 - (a / R) ** 3)
    expected = np.zeros((5, 2))
    expected[2, 0], expected[4, 1] = energy, energy
    np.testing.assert_allclose(result["moments_W_per_T"]["volume"], expected, atol=energy * 2e-8)


@pytest.mark.parametrize("regional", [False, True])
def test_direct_singular_cap_weak_pairing_matches_independent_integral(connected_gap, regional):
    """Cap-current magnetic work needs no SH truncation."""
    gap, xp = connected_gap, get_array_module()
    currents, a, R = gap.current_basis, gap.inner_radius, gap.outer_radius
    raw = np.zeros(currents.raw_shape)
    raw[1:, 0, 0] = 1
    # These nonaxisymmetric fields must not contaminate an m=0 test.
    raw[0, 1, 1], raw[1, 2, 0], raw[2, -1, 2] = 3, -5, 2
    rate = currents.embedding.adjoint()(xp.asarray(raw.ravel()))
    diagnostic = regional_weak_faraday_residual if regional else weak_faraday_residual
    result = diagnostic(
        gap,
        rate,
        xp.zeros((2, gap.grid.size)),
        xp.zeros(gap.voltage_embedding.input_shape),
        test_degree=0,
        radial_order=12,
        angular_order=28,
    )
    # Ampere circulation gives Bphi=2*a²/(r*R*sin(theta))*(1-u)
    # in a cap and the same expression with u=0 on closed lines.
    # Integrate in rho=r/R and u, independently of the field operator.
    fc = a / R
    if regional:
        north = quad(
            lambda rho: quad(
                lambda u: u**5 * (1 - u) / np.sqrt(1 - rho + rho * u**2), 0, 1, epsabs=1e-12
            )[0],
            fc,
            1,
            epsabs=1e-12,
        )[0]
        closed = quad(
            lambda rho: 16 / 15 * (fc / (rho * (1 - fc))) ** 2 * (1 - rho) ** 2.5 / rho,
            fc,
            1,
            epsabs=1e-12,
        )[0]
        expected = np.array([north, north, closed])
        actual = np.asarray(result["moments_W_per_T"]["volume"])
    else:
        expected = quad(
            lambda rho: (1 + (1 - rho) / np.sqrt(rho) * np.arccosh(1 / np.sqrt(1 - rho))) / rho,
            fc,
            1,
            epsabs=1e-12,
        )[0]
        actual = result["moments_W_per_T"]["volume"][0]
    expected = 4 * np.pi * a**4 / (MU0 * R) * expected
    np.testing.assert_allclose(actual, expected, rtol=2e-7)


@pytest.mark.parametrize("diagnostic", [weak_faraday_residual, regional_weak_faraday_residual])
def test_weak_faraday_rejects_unsupported_patch_reconstruction(connected_gap, diagnostic):
    """A missing radial SH map need not mean a connected basis."""
    gap = connected_gap
    gap.current_basis = None
    with pytest.raises(NotImplementedError, match="SH or connected-basis"):
        diagnostic(gap, None, None, None)


def _spherical_curl_and_divergence(evaluate, r, theta, phi, step):
    """Differentiate physical fields with fourth-order differences."""
    values = evaluate(r, theta, phi)
    dr, dt, dp = (np.zeros_like(values) for _ in range(3))
    radial_div = np.zeros_like(dr[0])
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        shifted_r = r * (1 + offset * step)
        field = evaluate(shifted_r, theta, phi)
        dr += weight * shifted_r[:, None] * field
        radial_div += weight * shifted_r[:, None] ** 2 * field[0]
        t = theta + offset * step
        field = evaluate(r, t, phi)
        dt += weight * np.stack(
            (field[0], np.sin(t)[:, None] * field[1], np.sin(t)[:, None] * field[2])
        )
        dp += weight * evaluate(r, theta, phi + offset * step)
    dr /= 12 * step * r[:, None]
    dt /= 12 * step
    dp /= 12 * step
    curl = np.stack(
        (
            (dt[2] - dp[1]) / (r * np.sin(theta))[:, None],
            (dp[0] / np.sin(theta)[:, None] - dr[2]) / r[:, None],
            (dr[1] - dt[0]) / r[:, None],
        )
    )
    divergence = (
        radial_div / (12 * step * r[:, None] ** 3) + (dt[1] + dp[2]) / (r * np.sin(theta))[:, None]
    )
    return curl, divergence


def test_current_potential_field_obeys_ampere_divergence_and_both_traces():
    """Include both longitude phases and the resonant log solution."""
    xp = get_array_module()
    modes = [(0, 0), (1, 0), (-1, 0), (2, 1), (-2, 3)]
    basis = SHBasis(9, 2)
    source = current_potential_source(basis, modes)
    a, R = 6.5e6, 13e6
    r = a * np.array([1.15, 1.31, 1.47, 1.73, 1.93])
    theta = np.array([0.25, 0.71, 1.23, 1.95, 2.83])
    phi = np.array([0.31, 0.92, 1.35, 2.48, 4.37])

    def evaluate(r, t, p):
        grid = SphericalGrid(theta=np.rad2deg(t), phi=np.rad2deg(p))
        return np.asarray(
            current_potential_field_operator(
                basis, modes, source, grid, r, inner_radius=a, outer_radius=R
            ).to_array()
        )

    curl, divergence = _spherical_curl_and_divergence(evaluate, r, theta, phi, 2e-4)
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    expected = MU0 * np.asarray(
        smooth_current_operator(modes, grid, xp.asarray(r), inner_radius=a).to_array()
    )
    np.testing.assert_allclose(curl, expected, rtol=2e-8, atol=2e-17)
    np.testing.assert_allclose(divergence, 0, atol=2e-17)
    for radius in (a, R):
        np.testing.assert_allclose(evaluate(radius, theta, phi)[0], 0, atol=3e-15)


def test_current_potential_maps_batch_adjoint_and_jax_compilation():
    """The experimental field retains ordinary map operations."""
    xp = get_array_module()
    modes, basis = [(1, 0), (-2, 1)], SHBasis(5, 2)
    grid = SphericalGrid(theta=[30, 65, 120], phi=[42, 90, 211])
    operator = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        grid,
        1.5,
        inner_radius=1,
        outer_radius=2,
    )
    rng = np.random.default_rng(720)
    values = xp.asarray(rng.normal(size=(2, 2, 4)))
    dual = xp.asarray(rng.normal(size=(3, 3, 2, 4)))
    expected = operator(values)
    np.testing.assert_allclose(
        xp.vdot(expected, dual), xp.vdot(values, operator.adjoint()(dual)), rtol=2e-13
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(operator)(values), expected, rtol=2e-13, atol=1e-15)


def test_neumann_green_recovers_polynomial_potential_and_derivative():
    """Solve a polynomial source with known Neumann data."""
    xp = get_array_module()
    U = 3.0
    degrees = xp.asarray([1, 2, 7, 31])
    r = xp.asarray([1.0, 1.01, 1.5, 2.5, U])[:, None, None]
    nodes, weights = (xp.asarray(v) for v in roots_legendre(80))
    lower = xp.concatenate((xp.ones_like(r), r), axis=1)
    upper = xp.concatenate((r, xp.full_like(r, U)), axis=1)
    t = (lower + upper) / 2 + (upper - lower) / 2 * nodes
    dt = (upper - lower) / 2 * weights
    # h=(r-1)^2(r-U)^2, h'=0 at both boundaries; no fitted answer.
    h = (t - 1) ** 2 * (t - U) ** 2
    dh = 2 * (t - 1) * (t - U) * (2 * t - 1 - U)
    ddh = 2 * ((2 * t - 1 - U) ** 2 + 2 * (t - 1) * (t - U))
    source = (t**2 * ddh + 2 * t * dh)[..., None] - degrees * (degrees + 1) * h[..., None]
    G, dG = _shell_neumann_green(degrees, r[..., None], t[..., None], U)
    expected = np.broadcast_to((r[:, 0] - 1) ** 2 * (r[:, 0] - U) ** 2, (r.size, degrees.size))
    expected_d = np.broadcast_to(
        2 * (r[:, 0] - 1) * (r[:, 0] - U) * (2 * r[:, 0] - 1 - U), expected.shape
    )
    np.testing.assert_allclose(xp.einsum("rsqk,rsqk,rsq->rk", G, source, dt), expected, atol=2e-13)
    np.testing.assert_allclose(
        xp.einsum("rsqk,rsqk,rsq->rk", dG, source, dt), expected_d, atol=2e-13
    )


@pytest.mark.parametrize("outer_radius", [1.0000001, 1.8])
def test_neumann_green_has_exact_boundary_traces_and_the_unit_source_jump(outer_radius):
    """Reciprocity and r²[G_r]=1, including thin shells/high degree."""
    xp = get_array_module()
    degree = xp.asarray([1, 2, 31, 512, 2048])
    source = xp.asarray(1 + (outer_radius - 1) * np.array([0.17, 0.51, 0.83]))[:, None]
    for radius in (1.0, outer_radius):
        G, derivative = _shell_neumann_green(degree, radius, source, outer_radius)
        np.testing.assert_array_equal(derivative, xp.zeros_like(derivative))
        reverse, _ = _shell_neumann_green(degree, source, radius, outer_radius)
        np.testing.assert_array_equal(G, reverse)
        assert np.all(np.isfinite(G))
    left = xp.nextafter(source, xp.full_like(source, 1.0))
    right = xp.nextafter(source, xp.full_like(source, outer_radius))
    Gleft, dleft = _shell_neumann_green(degree, left, source, outer_radius)
    Gright, dright = _shell_neumann_green(degree, right, source, outer_radius)
    # Integrate (r²G')'-l(l+1)G=delta across the two floating-point
    # neighbours. In a thin shell even this tiny finite interval has
    # a resolvable volume term; it is not the zero-width limit.
    volume = degree * (degree + 1) * (right - left) * (Gleft + Gright) / 2
    np.testing.assert_allclose(right**2 * dright - left**2 * dleft - volume, 1, rtol=3e-12, atol=0)
    np.testing.assert_allclose(Gleft, Gright, rtol=3e-12, atol=0)


@pytest.mark.parametrize("normalized", [True, False])
def test_closed_band_moments_match_independent_high_degree_quadrature(normalized):
    """Resolve tiny bands and high degrees in both SH normalizations.

    Rescale Langel outputs to Schmidt before comparison, and compare
    band averages. Tiny unnormalized high-degree moments must not pass
    merely because they fall below an absolute integral tolerance.
    """
    xp = get_array_module()
    basis = SHBasis(128, 6, schmidt_quasi_normalized=normalized)
    degrees, orders = np.array(
        [(degree, order) for order in range(1, 7) for degree in range(order, 129, 2)]
    ).T
    cosines = np.array([[0, 1e-8, 0.01], [0.5, 0.9, 0.99]])
    actual = np.asarray(
        _closed_band_legendre_integrals(basis, degrees, orders, xp.asarray(cosines))
    )
    np.testing.assert_array_equal(actual[0, 0], 0)
    log_schmidt = (np.log(2) + gammaln(degrees - orders + 1) - gammaln(degrees + orders + 1)) / 2
    if not normalized:
        log_langel = (
            gammaln(degrees - orders + 1)
            + degrees * np.log(2)
            + gammaln(degrees + 1)
            - gammaln(2 * degrees + 1)
        )
        actual = actual * np.exp(log_schmidt - log_langel)
    nodes, weights = roots_legendre(384)
    mu = cosines[..., None, None] * nodes[:, None]
    standard_legendre = lpmv(orders, degrees, mu)
    schmidt_legendre = standard_legendre * ((-1.0) ** orders * np.exp(log_schmidt))
    expected_average = np.einsum("...pk,p->...k", schmidt_legendre / (1 - mu**2), weights / 2)
    nonzero = cosines > 0
    actual_average = actual[nonzero] / (2 * cosines[nonzero, None])
    np.testing.assert_allclose(actual_average, expected_average[nonzero], rtol=2e-10, atol=2e-12)


def test_junction_field_is_solenoidal_with_the_predicted_unresolved_current():
    """The omitted poloidal tail changes only tangential toroidal curl.

    Independently project d(r*psi)/dr using associated Legendre
    functions. Its unresolved surface gradient predicts the complete
    off-sheet curl; neither the implementation's source coefficients
    nor a comparison with a previous magnetic field is used.
    """
    degree, a, R = 24, 6.5e6, 13e6
    basis, orders = SHBasis(degree, 2), [0, 1, -1, 2, -2]
    r = np.full(6, 1.4 * a)
    theta = np.array([0.3, 0.65, 1.25, 1.6, 2.23, 2.8])
    phi = np.array([0.1, 0.9, 1.7, 2.2, 3.7, 4.2])

    def evaluate(r, t, p):
        grid = SphericalGrid(theta=np.rad2deg(t), phi=np.rad2deg(p))
        return np.asarray(
            junction_current_field_operator(
                basis, orders, grid, r, inner_radius=a, outer_radius=R, quadrature_order=48
            ).to_array()
        )

    curl, divergence = _spherical_curl_and_divergence(evaluate, r, theta, phi, 2e-5)
    np.testing.assert_allclose(a * divergence, 0, atol=3e-9)
    np.testing.assert_allclose(a * curl[0], 0, atol=3e-9)
    nodes, weights = roots_legendre(100)
    cap = np.sqrt(1 - r[0] / R)
    mu = np.cos(theta)
    T, t = np.arctanh(cap), -np.arctanh(mu)
    edges = [-1, -cap, cap, 1]
    integration_mu = np.concatenate(
        [
            (lower + upper + (upper - lower) * nodes) / 2
            for lower, upper in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    integration_weights = np.concatenate(
        [(upper - lower) * weights / 2 for lower, upper in zip(edges[:-1], edges[1:], strict=True)]
    )
    integration_t = -np.arctanh(integration_mu)
    for column, order in enumerate(orders):
        if order == 0:
            np.testing.assert_allclose(a * curl[..., column], 0, atol=3e-9)
            continue
        m = abs(order)
        n = np.arange(m, degree + 1)[:, None]
        norms = 2 / (2 * n[:, 0] + 1) * np.exp(gammaln(n[:, 0] + m + 1) - gammaln(n[:, 0] - m + 1))
        radial_factor = -a / (2 * r[0] * cap)
        source = radial_factor * np.where(
            abs(integration_t) < T,
            np.exp(-m * T) * np.cosh(m * integration_t),
            np.exp(-m * abs(integration_t)) * np.cosh(m * T),
        )
        coefficient = lpmv(m, n, integration_mu) @ (integration_weights * source) / norms
        legendre = lpmv(m, n, mu)
        angular_derivative = (n * mu * legendre - (n + m) * lpmv(m, n - 1, mu)) / np.sin(theta)
        exact = radial_factor * np.where(
            abs(t) < T, np.exp(-m * T) * np.cosh(m * t), np.exp(-m * abs(t)) * np.cosh(m * T)
        )
        exact_derivative = (
            radial_factor
            * m
            / np.sin(theta)
            * np.where(
                abs(t) < T,
                np.exp(-m * T) * np.sinh(m * t),
                -np.sign(t) * np.exp(-m * abs(t)) * np.cosh(m * T),
            )
        )
        phase = np.sin(m * phi) if order > 0 else -np.cos(m * phi)
        phase_derivative = m * (np.cos(m * phi) if order > 0 else np.sin(m * phi))
        expected = np.stack(
            (
                phase_derivative * (exact - coefficient @ legendre) / (r * np.sin(theta)),
                -phase * (exact_derivative - coefficient @ angular_derivative) / r,
            )
        )
        np.testing.assert_allclose(a * curl[1:, :, column], a * expected, atol=2e-7)
    assert np.max(abs(a * curl[1:])) > 1e-3  # Finite degree is not exact Ampere everywhere.
    for radius in (a, R):
        np.testing.assert_allclose(evaluate(radius, theta, phi)[0], 0, atol=5e-15)


@pytest.mark.parametrize("northern", [True, False])
def test_junction_jump_is_field_aligned_without_smoothing(northern):
    """The scalar correction leaves longitude-dependent jumps intact."""
    r, R, a = 1.4, 2.0, 1.0
    theta = np.arcsin(np.sqrt(r / R))
    if not northern:
        theta = np.pi - theta
    phi, offset = 0.31, (1 if northern else -1) * 1e-7
    grid = SphericalGrid(theta=np.rad2deg([theta - offset, theta + offset]), phi=np.rad2deg(phi))
    orders = np.array([0, 1, -1, 2, -2])
    field = np.asarray(
        junction_current_field_operator(
            SHBasis(24, 2), orders, grid, r, inner_radius=a, outer_radius=R
        ).to_array()
    )
    jump = field[:, 1] - field[:, 0]
    phase = np.where(orders < 0, np.sin(abs(orders) * phi), np.cos(abs(orders) * phi))
    np.testing.assert_allclose(jump[:2], 0, atol=2e-6)
    np.testing.assert_allclose(jump[2], phase / (r * np.sin(theta)), atol=2e-6)
    # Surface normal is grad f/|grad f|, pointing cap -> closed;
    # curl b contains n x [b] delta_surface, not a radial current sheet.
    normal = np.array([-np.sin(theta), 2 * np.cos(theta), 0])
    normal /= np.linalg.norm(normal)
    B0 = np.array([2 * np.cos(theta), np.sin(theta), 0])
    sheet_current = np.cross(normal, jump.T).T
    np.testing.assert_allclose(np.cross(sheet_current.T, B0), 0, atol=3e-6)


@pytest.mark.parametrize("normalized", [True, False])
def test_junction_field_maps_batch_adjoint_jit_and_nonzero_upper_trace(normalized):
    """Keep ordinary map operations and the actual upper field."""
    xp = get_array_module()
    orders, basis = [0, 1, -2], SHBasis(20, 2, schmidt_quasi_normalized=normalized)
    grid = SphericalGrid(theta=[0, 35, 90, 115, 180], phi=[0, 80, 123, 290, 0])
    operator = junction_current_field_operator(
        basis, orders, grid, 2.0, inner_radius=1, outer_radius=2, quadrature_order=40
    )
    field = np.asarray(operator.to_array())
    np.testing.assert_allclose(field[..., 0], 0, atol=0)
    np.testing.assert_allclose(field[0], 0, atol=5e-15)
    assert np.max(abs(field[1:, :, 1:])) > 0.1
    rng = np.random.default_rng(191)
    values = xp.asarray(rng.normal(size=(3, 2, 4)))
    dual = xp.asarray(rng.normal(size=(3, grid.size, 2, 4)))
    expected = operator(values)
    np.testing.assert_allclose(
        xp.vdot(expected, dual), xp.vdot(values, operator.adjoint()(dual)), rtol=2e-13
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(operator)(values), expected, rtol=2e-13, atol=1e-15)


def test_junction_upper_gradient_field_does_not_drive_the_shear_load():
    """Nonzero upper B need not supply FAC or boundary work."""
    xp = get_array_module()
    grid, R = gauss_legendre_grid(25), 2.0
    theta = xp.deg2rad(xp.asarray(grid.theta))
    field = junction_current_field_operator(
        SHBasis(20, 2), [1, -1, 2, -2], grid, R, inner_radius=1, outer_radius=R
    )
    voltage_basis = SHBasis(5, 2)
    gradient = (
        voltage_basis.surface_gradient_operator(grid)
        @ dipole_boundary_voltage_embedding(voltage_basis)
    ).to_array() / R
    gradient = xp.concatenate((xp.zeros_like(gradient[:1]), gradient))
    G = as_linear_map(gradient, input_shape=(gradient.shape[-1],), output_shape=(3, grid.size))
    B0 = xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    boundary = alfven_reference_operators(
        G, B0, 1 / MU0, normal, R**2 * xp.asarray(grid.area_weights)
    )
    # At R, b_t=-grad_S(chi), so curl_S b_t=0. Integration by parts
    # makes every scalar current moment zero, despite nonzero b_t.
    assert float(xp.max(xp.abs(field.to_array()[1:]))) > 0.1
    np.testing.assert_allclose(
        MU0 * (boundary["current_moments"] @ field).to_matrix(), 0, atol=2e-14
    )


def test_junction_axisymmetric_limit_and_radial_quadrature_convergence():
    """Check the exact m=0 limit and quadrature refinement."""
    xp = get_array_module()
    grid = SphericalGrid(theta=[0, 60, 90, 120, 180], phi=[0, 70, 120, 260, 0])
    r = xp.asarray([1, 1.4, 2, 1.4, 1])
    expected = np.zeros((3, grid.size, 1))
    expected[2, [1, 3], 0] = 1 / (1.4 * np.sin(np.deg2rad(60)))
    axisymmetric = junction_current_field_operator(
        SHBasis(1, 0), [0], grid, r, inner_radius=1, outer_radius=2
    )
    np.testing.assert_allclose(axisymmetric.to_array(), expected, rtol=2e-15)
    fields = [
        np.asarray(
            junction_current_field_operator(
                SHBasis(24, 2),
                [1, -2],
                grid,
                r,
                inner_radius=1,
                outer_radius=2,
                quadrature_order=order,
            ).to_array()
        )
        for order in [24, 48]
    ]
    np.testing.assert_allclose(fields[0], fields[1], atol=2e-12, rtol=2e-12)


def test_junction_field_converges_to_the_independent_double_layer():
    """Compare boundary traces and interior values off the sheet."""
    if get_backend() != "numpy":
        pytest.skip("CPU refinement audit complements backend-neutral magnetic identities.")
    grid = SphericalGrid(theta=[25, 70, 25, 90, 35, 60], phi=[17, 39, 70, 125, 215, 289])
    radii = np.array([1, 1, 1.4, 1.4, 2, 2])
    options = dict(inner_radius=1, outer_radius=2)
    reference = np.asarray(
        junction_double_layer_field_operator(
            [1, -2], grid, radii, surface_order=128, image_order=64, reflections=12, **options
        ).to_array()
    )
    errors = []
    for degree in (8, 16, 32):
        field = junction_current_field_operator(
            SHBasis(degree, 2), [1, -2], grid, radii, quadrature_order=48, **options
        ).to_array()
        errors.append(np.linalg.norm(field - reference))
    assert errors[1] < 0.7 * errors[0]
    assert errors[2] < 0.7 * errors[1]
    assert errors[-1] / np.linalg.norm(reference) < 2e-3


@pytest.mark.parametrize("max_order", [4, 32])
def test_coulomb_fourier_integrals_match_independent_quadrature(max_order):
    """Check differentiated kernels near a ring and on the axis."""
    xp = get_array_module()
    rho = np.array([0.4, 0.7001, 0.0])
    source_rho, dz = 0.7, np.array([0.6, 0.01, 0.2])
    integrals = _coulomb_fourier_integrals(xp.asarray(rho), source_rho, xp.asarray(dz), max_order)
    for power, actual in zip((1, 3, 5), integrals, strict=True):
        expected = np.array(
            [
                [
                    quad(
                        lambda phi, m=m, r=r, z=z, power=power: (
                            np.cos(m * phi)
                            / (
                                (r - source_rho) ** 2
                                + z**2
                                + 4 * r * source_rho * np.sin(phi / 2) ** 2
                            )
                            ** (power / 2)
                        ),
                        0,
                        np.pi,
                        epsabs=1e-9,
                        epsrel=2e-12,
                    )[0]
                    / np.pi
                    for m in range(max_order + 1)
                ]
                for r, z in zip(rho, dz, strict=True)
            ]
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("distance", [1e-8, 1e-12])
def test_coulomb_kernel_retains_sub_roundoff_ring_separations(distance):
    """Independent near-ring asymptotics, with no geometric offset.

    For unit radii and axial separation d, the azimuthal averages are
    I1,m=[log(8/d)-2*sum(1/(2*k-1),k=1..m)]/pi + O(d² log d),
    I3,m=1/(pi*d²)+O(log d), and I5,m=2/(3*pi*d^4)+O(d^-2).
    Here chi=1+d²/2 rounds to one, but the field is finite.
    """
    xp = get_array_module()
    I1, I3, I5 = _coulomb_fourier_integrals(
        xp.asarray(1.0), xp.asarray(1.0), xp.asarray(distance), 6
    )
    offset = np.r_[0, np.cumsum(2 / (2 * np.arange(1, 7) - 1))]
    np.testing.assert_allclose(I1, (np.log(8 / distance) - offset) / np.pi, rtol=2e-12)
    np.testing.assert_allclose(I3 * (np.pi * distance**2), 1, rtol=2e-12)
    np.testing.assert_allclose(I5 * (3 * np.pi * distance**4 / 2), 1, rtol=2e-12)


def test_selected_coulomb_orders_preserve_near_far_and_axis_kernels():
    """Selecting columns must not change the near-source branch."""
    xp = get_array_module()
    rho = xp.asarray([[0.4, 0.7001, 0.0, 0.7]])
    dz = xp.asarray([[0.6, 0.01, 0.2, 1e-12]])
    orders = np.array([6, 0, 32, 6, 1])
    full = _coulomb_fourier_integrals(rho, 0.7, dz, 32)
    selected = _coulomb_fourier_integrals(rho, 0.7, dz, 32, orders=orders)
    for value, expected in zip(selected, full, strict=True):
        assert get_backend(value) == get_backend()
        np.testing.assert_allclose(value, expected[..., orders], rtol=2e-14, atol=0)


def test_double_layer_obeys_both_local_magnetic_identities():
    """Coarse quadrature preserves off-sheet curl and divergence."""
    a = 6.5e6
    r = np.full(4, 1.4 * a)
    theta, phi = np.array([0.4, 0.75, 1.45, 2.45]), np.array([0.31, 1.2, 2.3, 4.1])

    def evaluate(r, t, p):
        grid = SphericalGrid(theta=np.rad2deg(t), phi=np.rad2deg(p))
        return np.asarray(
            junction_double_layer_field_operator(
                [1, -2],
                grid,
                r,
                inner_radius=a,
                outer_radius=2 * a,
                surface_order=24,
                image_order=12,
                reflections=5,
            ).to_array()
        )

    curl, divergence = _spherical_curl_and_divergence(evaluate, r, theta, phi, 1e-4)
    np.testing.assert_allclose(a * curl, 0, atol=2e-8)
    np.testing.assert_allclose(a * divergence, 0, atol=2e-8)


def test_double_layer_normal_boundaries_converge_without_angular_projection():
    """Reflections control boundary error, not a magnetic cutoff."""
    xp = get_array_module()
    grid = SphericalGrid(theta=[0, 35, 60, 120, 145], phi=[0, 20, 140, 90, 150])
    radii = xp.asarray([1.0, 1.0, 2.0, 2.0, 1.0])
    errors = []
    for reflections in (4, 8, 12):
        field = junction_double_layer_field_operator(
            [1, -2],
            grid,
            radii,
            inner_radius=1,
            outer_radius=2,
            surface_order=48,
            image_order=32,
            reflections=reflections,
        ).to_array()
        errors.append(float(xp.max(xp.abs(field[0]))))
    assert errors[1] < 1e-3 * errors[0]
    assert errors[2] < 1e-3 * errors[1]
    assert errors[2] < 1e-11


@pytest.mark.parametrize(("apex", "hemisphere"), [(1.7, None), (3.0, 1), (3.0, -1)])
def test_flux_sheet_field_preserves_local_identities_and_boundary_normals(apex, hemisphere):
    """Move the physical sheet, not the two Neumann boundary spheres."""
    if get_backend() != "numpy":
        pytest.skip("Independent CPU derivative audit; maps have separate backend checks.")
    options = dict(
        inner_radius=1,
        outer_radius=2,
        apex_radius=apex,
        hemisphere=hemisphere,
        surface_order=64,
        image_order=32,
        reflections=12,
    )
    r = np.array([1.2, 1.35, 1.6])
    theta, phi = np.deg2rad([22, 90, 155]), np.deg2rad([17, 123, 245])

    def evaluate(r, theta, phi):
        grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
        return junction_double_layer_field_operator([1, -2], grid, r, **options).to_array()

    curl, divergence = _spherical_curl_and_divergence(evaluate, r, theta, phi, 1e-4)
    np.testing.assert_allclose(curl, 0, atol=2e-8)
    np.testing.assert_allclose(divergence, 0, atol=2e-8)
    boundary = SphericalGrid(theta=[20, 80, 125, 160], phi=[17, 76, 168, 245])
    for radius in (1, 2):
        value = junction_double_layer_field_operator(
            [1, -2], boundary, radius, **(options | dict(surface_order=256, image_order=192))
        ).to_array()
        np.testing.assert_allclose(value[0], 0, atol=2e-9)


def test_open_flux_sheet_is_the_sum_of_its_independent_segments():
    """No hidden connection or shared state couples the two caps."""
    grid = SphericalGrid(theta=[28, 76, 138], phi=[17, 125, 230])
    options = dict(
        inner_radius=1,
        outer_radius=2,
        apex_radius=3,
        surface_order=32,
        image_order=16,
        reflections=6,
    )
    both = junction_double_layer_field_operator([1, -2], grid, 1.3, **options).to_array()
    parts = [
        junction_double_layer_field_operator(
            [1, -2], grid, 1.3, hemisphere=h, **options
        ).to_array()
        for h in (-1, 1)
    ]
    np.testing.assert_allclose(both, parts[0] + parts[1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("apex,hemisphere", [(2.0, None), (1.7, None), (3.0, 1), (3.0, -1)])
def test_smooth_image_harmonics_match_independent_kelvin_images(apex, hemisphere):
    """The remote-image split holds inside AND on both boundaries."""
    grid = SphericalGrid(theta=[25, 75, 125, 25, 125], phi=[17, 123, 235, 17, 235])
    radius = get_array_module().asarray([1.2, 1.3, 1.45, 1, 2])
    settings = dict(
        inner_radius=1.0,
        outer_radius=2.0,
        apex_radius=apex,
        hemisphere=hemisphere,
        surface_order=96,
        image_order=64,
        reflections=16,
    )
    reference = junction_double_layer_field_operator([1, -1, 2], grid, radius, **settings)
    actual = junction_double_layer_field_operator(
        [1, -1, 2], grid, radius, image_degree=128, **settings
    )
    np.testing.assert_allclose(actual.to_array(), reference.to_array(), atol=3e-10, rtol=2e-9)


def test_volume_layer_map_is_backend_portable_and_retains_its_adjoint():
    """Check full assembly, not just the individual layer kernels."""

    def assemble():
        currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
        return dipole_current_layer_field_operator(
            currents,
            SphericalGrid(theta=[75], phi=[17]),
            1.3,
            flux_order=12,
            surface_order=64,
            image_degree=64,
        )

    actual = assemble()
    with backend_context("numpy"):
        expected = assemble().to_array()
    np.testing.assert_allclose(actual.to_array(), expected, rtol=1e-8, atol=2e-9)
    xp = get_array_module()
    coefficients = xp.asarray(np.random.default_rng(616).normal(size=(actual.input_shape[0], 2)))
    dual = xp.asarray(np.random.default_rng(617).normal(size=actual.output_shape + (2,)))
    np.testing.assert_allclose(
        xp.vdot(actual(coefficients), dual),
        xp.vdot(coefficients, actual.adjoint()(dual)),
        rtol=2e-13,
        atol=2e-13,
    )


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_volume_layer_integral_recovers_independent_smooth_current_fields():
    """The flux integral has the correct source, signs and amplitude.

    Combine the independent cap/closed coordinates into beta=f^(m/2).
    An analytic Poisson solution supplies B, independently of flux-sheet
    quadrature. Include the axisymmetric path and both real phases.
    """
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = np.zeros(currents.raw_shape + (3,))
    for column, phase in enumerate((0, 1, 2)):
        raw[0, phase, 0, column] = 1
        if phase == 0:
            raw[1:, phase, :, column] = [0.5, 1 / (2 * np.sqrt(3))]
        else:
            raw[1:, phase, :, column] = [1 / (3 * np.sqrt(2)), 1 / 6]
    coefficients = currents.embedding.adjoint()(raw.reshape(-1, 3))
    grid = SphericalGrid(theta=[25, 75], phi=[17, 123])
    r = np.array([1.2, 1.3])
    modes, basis = [(0, 0), (1, 0), (-1, 0)], SHBasis(4, 1)
    expected = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        grid,
        r,
        inner_radius=1,
        outer_radius=2,
    ).to_array()
    actual = dipole_current_layer_field_operator(
        currents, grid, r, flux_order=24, surface_order=160, image_order=64
    )
    np.testing.assert_allclose(actual(coefficients), expected, rtol=2e-6, atol=2e-7)
    dual = np.random.default_rng(615).normal(size=expected.shape)
    np.testing.assert_allclose(
        np.vdot(actual(coefficients), dual),
        np.vdot(coefficients, actual.adjoint()(dual)),
        rtol=2e-13,
    )

    # Differentiate the actual reconstructed field independently.
    # Source quadrature moves with the point, so solenoidality must
    # be measured, not inferred from each individual sheet kernel.
    def evaluate(r, t, p):
        points = SphericalGrid(theta=np.rad2deg(t), phi=np.rad2deg(p))
        return dipole_current_layer_field_operator(
            currents, points, r, flux_order=24, surface_order=192, image_degree=192
        )(coefficients)

    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    curl, divergence = _spherical_curl_and_divergence(evaluate, r, theta, phi, 5e-4)
    source = MU0 * smooth_current_operator(modes, grid, r, inner_radius=1).to_array()
    np.testing.assert_allclose(curl, source, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(divergence, 0, atol=2e-6)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
@pytest.mark.parametrize("image_degree", [None, 32])
def test_volume_layer_integral_recovers_both_boundary_traces(image_degree):
    """Check actual surface limits, without zeroing the normal field.

    Use the independent analytic Poisson solution for beta=sqrt(f).
    Check both full Kelvin images and the separated harmonic remainder
    against the analytic field, on both phases and both spheres.
    """
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = np.zeros(currents.raw_shape + (2,))
    for column, phase in enumerate((1, 2)):
        raw[0, phase, 0, column] = 1
        raw[1:, phase, :, column] = [1 / (3 * np.sqrt(2)), 1 / 6]
    coefficients = currents.embedding.adjoint()(raw.reshape(-1, 2))
    grid = SphericalGrid(theta=[25, 75], phi=[17, 123])
    radii = np.array([1.0, 2.0])
    modes, basis = [(1, 0), (-1, 0)], SHBasis(4, 1)
    expected = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        grid,
        radii,
        inner_radius=1,
        outer_radius=2,
    ).to_array()
    normal_errors = []
    for order in (24, 48):
        actual = dipole_current_layer_field_operator(
            currents,
            grid,
            radii,
            flux_order=16,
            surface_order=128,
            image_degree=image_degree,
            image_order=order,
            reflections=12,
        )(coefficients)
        normal_errors.append(np.max(abs(actual[0])))
    assert normal_errors[-1] < 0.01 * normal_errors[0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=4e-7)
    np.testing.assert_allclose(actual[0], 0, rtol=0, atol=4e-9)


def test_common_layer_field_preserves_phases_currents_and_batch_application(monkeypatch):
    """Fourier reuse preserves every physical current contribution."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    grid = SphericalGrid(theta=[25, 25, 125, 125], phi=[0, 73, 17, 291])
    r = np.array([1, 1, 1.4, 1.4])
    settings = dict(flux_order=8, surface_order=32, image_order=16, image_degree=24)
    built = []
    build = field_audit.dipole_current_layer_field_operator

    def count_build(currents, points, radii, **kwargs):
        built.extend(zip(points.theta, np.broadcast_to(radii, (points.size,)), strict=True))
        return build(currents, points, radii, **kwargs)

    monkeypatch.setattr(field_audit, "dipole_current_layer_field_operator", count_build)
    field = prepare_current_layer_field(currents, grazing_orders=[0, 1, -1], **settings)
    operator = field(grid, r)
    assert built == [(25, 1), (125, 1.4)]
    volume = dipole_current_layer_field_operator(currents, grid, r, **settings)
    sheet = dict(
        inner_radius=1,
        outer_radius=2,
        split_at_points=True,
        **{k: v for k, v in settings.items() if k != "flux_order"},
    )
    paired = junction_double_layer_field_operator([1, -1], grid, r, **sheet).to_array()
    terminating = volume(grazing_volume_current_coordinates(currents, [1, -1]))
    for hemisphere in (1, -1):
        terminating -= (
            hemisphere
            * junction_double_layer_field_operator(
                [1, -1], grid, r, hemisphere=hemisphere, **sheet
            ).to_array()
        )
    axis = junction_current_field_operator(
        SHBasis(1, 0), [0], grid, r, inner_radius=1, outer_radius=2
    ).to_array()
    grazing_axis = grazing_toroidal_field(
        np.array([0]),
        xp.deg2rad(xp.asarray(grid.theta)),
        xp.deg2rad(xp.asarray(grid.phi)),
        xp.asarray(r),
        2,
    )
    expected = xp.concatenate(
        (volume.to_array(), axis, paired, grazing_axis, terminating), axis=-1
    )
    np.testing.assert_allclose(operator.to_array(), expected, rtol=3e-12, atol=3e-12)
    values = xp.asarray(np.random.default_rng(720).normal(size=(operator.shape[1], 2, 3)))
    np.testing.assert_allclose(
        operator(values), xp.einsum("cpi,ijk->cpjk", expected, values), rtol=3e-12, atol=3e-12
    )
    dual = xp.ones(operator.output_shape + (2, 3))
    np.testing.assert_allclose(
        xp.vdot(operator(values), dual), xp.vdot(values, operator.adjoint()(dual)), rtol=3e-13
    )
    # A different batch and longitude order still reuse the same maps.
    selected = [3, 0, 1]
    reordered = SphericalGrid(theta=grid.theta[selected], phi=grid.phi[selected])
    repeated = field(reordered, r[selected])
    np.testing.assert_allclose(repeated.to_array(), expected[:, selected], rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(repeated(values), operator(values)[:, selected], atol=3e-12)
    assert built == [(25, 1), (125, 1.4)]
    # A returned NumPy array cannot mutate the zero-longitude cache.
    if get_backend() == "numpy":
        repeated.to_array()[...] = 0
        np.testing.assert_allclose(field(grid, r).to_array(), expected, rtol=3e-12, atol=3e-12)


def test_current_field_cache_is_bounded_exact_and_local(monkeypatch):
    """Do not merge derivative probes or independent reconstructions."""
    currents = DipoleCurrentBasis(1, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    built = []
    build = field_audit.dipole_current_layer_field_operator

    def count_build(currents, points, radii, **kwargs):
        built.append((np.array(points.theta), np.array(radii), kwargs["flux_order"]))
        return build(currents, points, radii, **kwargs)

    monkeypatch.setattr(field_audit, "dipole_current_layer_field_operator", count_build)
    field = prepare_current_layer_field(currents, cache_size=1)
    points = SphericalGrid(theta=[75], phi=17)
    expected = field(points, 1.2).to_array().copy()
    field(SphericalGrid(theta=[75], phi=193), 1.2)
    assert len(built) == 1
    for changed in (
        (SphericalGrid(theta=[np.nextafter(75.0, 76.0)], phi=17), 1.2),
        (points, np.nextafter(1.2, 2.0)),
        (points, 1.2),  # The one-entry cache must have evicted this.
    ):
        field(*changed)
    assert len(built) == 4
    np.testing.assert_array_equal(field(points, 1.2).to_array(), expected)
    assert len(built) == 4
    prepare_current_layer_field(currents, flux_order=48)(points, 1.2)
    assert len(built) == 5 and built[-1][-1] == 48
    cold = prepare_current_layer_field(currents, cache_size=0)
    for _ in range(2):
        np.testing.assert_array_equal(cold(points, 1.2).to_array(), expected)
    assert len(built) == 7


def test_flux_sheets_share_one_remote_image_basis_per_observer(monkeypatch):
    """Changing a flux sheet must not rebuild fixed angular geometry."""
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    grid = SphericalGrid(theta=[25, 75], phi=[17, 73])
    constructed = []
    build = dipole_junction.SHBasis

    def count_basis(*args, **kwargs):
        constructed.append(args)
        return build(*args, **kwargs)

    monkeypatch.setattr(dipole_junction, "SHBasis", count_basis)
    value = dipole_current_layer_field_operator(
        currents, grid, 1.4, flux_order=4, surface_order=16, image_order=8, image_degree=12
    ).to_array()
    assert np.isfinite(value).all()
    assert constructed == [(12, 1), (12, 1)]


def test_selected_current_fields_preserve_coordinates_and_only_build_required_phases(monkeypatch):
    """A sector request includes phase partners, not unrelated modes."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 2, inner_radius=1, outer_radius=2, dipole_moment=-1)
    grid = SphericalGrid(theta=[25, 25, 125], phi=[17, 73, 291])
    radii = np.array([1.2, 1.2, 1.4])
    settings = dict(flux_order=4, surface_order=16, image_order=8, image_degree=12)
    k, nj = currents.coefficient_count, len(currents.orders)
    embedding = np.asarray(currents.embedding.to_matrix())
    raw_phase = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
    phases = raw_phase[np.argmax(abs(embedding), axis=0)]
    full = prepare_current_layer_field(currents, grazing_orders=currents.orders, **settings)(
        grid, radii
    ).to_array()
    built = []
    build = junction_double_layer_field_operator

    def count_build(orders, *args, **kwargs):
        built.extend(orders)
        return build(orders, *args, **kwargs)

    monkeypatch.setattr(field_audit, "junction_double_layer_field_operator", count_build)
    monkeypatch.setattr(dipole_junction, "junction_double_layer_field_operator", count_build)
    sector = np.flatnonzero(phases == 2)
    all_phases = np.r_[phases, currents.orders, currents.orders]
    for indices in (
        sector[::-1],  # Only one phase requested: rotation still needs its mate.
        np.array([k + 2]),  # Paired sheet only: no volume reconstruction.
        np.array([k + 1]),  # A lower order in a larger ambient space.
        np.array([k + nj + 4, k + nj + 2]),  # Grazing-only still includes its volume current.
        np.r_[k + nj + 2, sector, k + 4, sector[0]],  # Arbitrary order and repeated columns.
        np.array([k + nj, 0, k]),  # Axisymmetric analytic fields.
    ):
        built.clear()
        field = prepare_current_layer_field(
            currents, grazing_orders=currents.orders, current_indices=indices, **settings
        )
        actual = field(grid, radii)
        assert actual.input_shape == (indices.size,)
        np.testing.assert_allclose(actual.to_array(), full[..., indices], rtol=3e-12, atol=3e-12)
        assert set(abs(np.asarray(built))) <= set(abs(all_phases[indices]))
        values = xp.asarray(np.random.default_rng(62).normal(size=(indices.size, 2, 3)))
        np.testing.assert_allclose(
            actual(values), xp.einsum("cpi,ijk->cpjk", full[..., indices], values), atol=3e-12
        )
        dual = xp.ones(actual.output_shape + (2, 3))
        np.testing.assert_allclose(
            xp.vdot(actual(values), dual), xp.vdot(values, actual.adjoint()(dual)), atol=3e-12
        )
        calls = len(built)
        np.testing.assert_array_equal(field(grid, radii).to_array(), actual.to_array())
        assert len(built) == calls

    # The primitive also permits an unpaired, reordered subset.
    indices = np.r_[sector[::-1], 0, sector[0]]
    actual = dipole_current_layer_field_operator(
        currents, grid, radii, current_indices=indices, **settings
    )
    np.testing.assert_allclose(actual.to_array(), full[..., indices], rtol=3e-12, atol=3e-12)


def test_current_energy_matrix_replays_independent_states_and_rates():
    """Reuse the geometry Gram for independent states and rates."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    vectors = xp.asarray([[1.0, 0.3, -0.2, 0.1], [0.2, 1.0, 0.1, 0.5], [0.3, 0.4, 1.0, -0.2]])

    def field(grid, radius):
        # Constant spherical components give exactly constant B.B.
        return as_linear_map(xp.broadcast_to(vectors[:, None], (3, grid.size, 4)))

    coordinates = xp.asarray(np.random.default_rng(573).normal(size=(4, 6)))
    # Latitude is mapped separately in cap/closed regions. Resolve
    # that non-polynomial Jacobian before comparing the exact volume.
    settings = dict(angular_order=64, radial_order=4)
    H = current_field_energy(field, currents, [1, 1.5, 2], **settings)
    direct = current_field_energy(
        field, currents, [1, 1.5, 2], coefficients=coordinates, **settings
    )
    volume = 4 * np.pi * (2**3 - 1) / 3
    np.testing.assert_allclose(H, volume / MU0 * vectors.T @ vectors, rtol=3e-14)
    replay = coordinates.T @ H @ coordinates
    np.testing.assert_allclose(replay, direct, rtol=3e-14, atol=1e-7)
    state, rate = coordinates[:, :3], coordinates[:, 3:]
    np.testing.assert_allclose(
        xp.diag(replay[:3, 3:]),
        volume / MU0 * xp.sum((vectors @ state) * (vectors @ rate), axis=0),
        rtol=3e-14,
    )


def test_common_layer_energy_has_the_exact_axisymmetric_grazing_normalization():
    """The volume Gram includes volume/half-sheet cross terms."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 0, inner_radius=1, outer_radius=2, dipole_moment=-1)
    field = prepare_current_layer_field(currents, grazing_orders=[0])
    count = currents.coefficient_count + 2
    coefficients = xp.eye(count)[:, -1:]
    energy = current_field_energy(
        field, currents, [1, 1.5, 2], angular_order=96, radial_order=12, coefficients=coefficients
    )
    c = np.sqrt(0.5)
    exact = 8 * np.pi * 2 / (3 * MU0) * c**2 / (1 + c)
    np.testing.assert_allclose(energy, [[exact]], rtol=2e-11)
    H = current_field_energy(field, currents, [1, 1.5, 2], angular_order=96, radial_order=12)
    np.testing.assert_allclose(coefficients.T @ H @ coefficients, energy, rtol=3e-14)
    np.testing.assert_allclose(H, H.T, rtol=0, atol=0)
    assert np.linalg.eigvalsh(H).min() > 0


def test_flux_layer_quadrature_resolves_nearly_radial_polar_sheets():
    """Matching latitude alone misses the polar near-field kernel."""
    xp = get_array_module()
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = np.zeros(currents.raw_shape + (2,))
    for column, phase in enumerate((1, 2)):
        raw[0, phase, 0, column] = 1
        raw[1:, phase, :, column] = [1 / (3 * np.sqrt(2)), 1 / 6]
    coefficients = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, 2)))
    points = SphericalGrid(theta=[8.21034055, 10.72790181], phi=37)
    radii = xp.asarray([1.03, 1.75])
    basis, modes = SHBasis(4, 1), [(1, 0), (-1, 0)]
    expected = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        points,
        radii,
        inner_radius=1,
        outer_radius=2,
    ).to_array()
    actual = dipole_current_layer_field_operator(
        currents, points, radii, flux_order=16, surface_order=80, image_order=32, image_degree=32
    )(coefficients)
    error = xp.linalg.norm(actual - expected, axis=(0, 2)) / xp.linalg.norm(expected, axis=(0, 2))
    assert bool(xp.all(error < 2e-6))


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_common_layer_energy_matches_independent_nonaxisymmetric_poisson_field():
    """Check energy against analytic B and independent quadrature."""
    currents = DipoleCurrentBasis(1, 1, inner_radius=1, outer_radius=2, dipole_moment=-1)
    raw = np.zeros(currents.raw_shape + (2,))
    for column, phase in enumerate((1, 2)):
        raw[0, phase, 0, column] = 1
        raw[1:, phase, :, column] = [1 / (3 * np.sqrt(2)), 1 / 6]
    coefficients = np.concatenate(
        (currents.embedding.adjoint()(raw.reshape(-1, 2)), np.zeros((6, 2)))
    )
    field = prepare_current_layer_field(
        currents,
        grazing_orders=[0, 1, -1],
        flux_order=16,
        surface_order=80,
        image_order=32,
        image_degree=32,
    )

    def with_potentials(points, radius):
        current = field(points, radius)(coefficients)
        t, p = np.deg2rad(points.theta), np.deg2rad(points.phi)
        # Constant Cartesian x/y fields are gradients of harmonic
        # potentials. Their energy pairing with a solenoidal,
        # zero-normal-trace current field must vanish.
        potential = np.stack(
            (
                np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)), axis=-1),
                np.stack((np.cos(t) * np.cos(p), np.cos(t) * np.sin(p)), axis=-1),
                np.stack((-np.sin(p), np.cos(p)), axis=-1),
            )
        )
        return as_linear_map(np.concatenate((current, potential), axis=-1), input_shape=(4,))

    gram = current_field_energy(with_potentials, currents, [1, 2], angular_order=8, radial_order=8)
    actual = gram[:2, :2]
    scale = np.sqrt(np.diag(gram)[:2, None] * np.diag(gram)[None, 2:])
    assert np.max(abs(gram[:2, 2:]) / scale) < 2e-5
    basis, modes = SHBasis(4, 1), [(1, 0), (-1, 0)]
    source = current_potential_source(basis, modes)
    grid = gauss_legendre_grid(12)
    nodes, weights = roots_legendre(24)
    expected = np.zeros((2, 2))
    for r, dr in zip((3 + nodes) / 2, weights / 2, strict=True):
        B = current_potential_field_operator(
            basis, modes, source, grid, r, inner_radius=1, outer_radius=2
        ).to_array()
        expected += r**2 * dr / MU0 * np.einsum("cpi,p,cpj->ij", B, grid.area_weights, B)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=np.max(abs(expected)) * 1e-10)


@pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
def test_native_degree_axisymmetric_energy_matches_flux_integral():
    """Validate the whole current space, not only low-degree examples.

    For Bphi=F(f)/(r*sin(theta)), f=a*sin(theta)^2/r, integration
    along each field line gives
    H=(2*pi*a^3/mu0)*integral(Bphi(a)^T Bphi(a)*Delta_mu/f df).
    Delta_mu is the endpoint cosine difference. No volume sampling
    or radial field table enters this independent magnetic metric.
    """
    a, R = 6.5e6, 9567149.797516344
    fc = a / R
    currents = DipoleCurrentBasis(24, 0, inner_radius=a, outer_radius=R, dipole_moment=-1)
    field = prepare_current_layer_field(currents, grazing_orders=[0], flux_order=64)
    exact = []
    for order in (64, 128):
        nodes, weights = roots_legendre(order)
        u, weights = (nodes + 1) / 2, weights / 2
        closed = 1 - (1 - fc) * u**2
        cap = fc * (1 - u**2)
        mu = np.sqrt(1 - cap)
        theta = np.rad2deg(np.arcsin(np.sqrt(np.r_[closed, cap, cap])))
        theta[2 * order :] = 180 - theta[2 * order :]
        # Rationalizing Delta_mu cancels the polar f=0 zero exactly;
        # no epsilon, point shift, or discarded polar cell is needed.
        cap_weight = 2 * (1 - fc) * u / (mu + u)
        weight = np.r_[4 * (1 - fc) ** 1.5 * u**2 / closed, cap_weight, cap_weight]
        weight *= np.tile(weights, 3)
        B = field(SphericalGrid(theta=theta, phi=0), a).to_array()[2]
        H = 2 * np.pi * a**3 / MU0 * B.T @ (weight[:, None] * B)
        exact.append((H + H.T) / 2)
    np.testing.assert_allclose(eigvalsh(exact[0], exact[1]), 1, rtol=0, atol=3e-9)
    edges = [a, (a + R) / 2, R]
    resolved = current_field_energy(field, currents, edges, angular_order=192, radial_order=48)
    np.testing.assert_allclose(eigvalsh(resolved, exact[-1]), 1, rtol=0, atol=2e-5)
    # A positive Gram can still miss physical directions. Keep the
    # failed native quadrature as an explicit negative control.
    coarse = current_field_energy(field, currents, edges, angular_order=32, radial_order=4)
    assert eigvalsh(coarse, exact[-1])[0] < 1e-8


def test_double_layer_maps_batches_adjoint_and_jit():
    """Construction integrates sources; application is a linear map."""
    xp = get_array_module()
    grid = SphericalGrid(theta=[35, 75, 130], phi=[29, 50, 81])
    options = dict(inner_radius=1, outer_radius=2, surface_order=24, image_order=12, reflections=5)
    operator = junction_double_layer_field_operator([1, -1, 2, -2], grid, 1.3, **options)
    rng = np.random.default_rng(175)
    values = xp.asarray(rng.normal(size=(4, 2, 3)))
    dual = xp.asarray(rng.normal(size=(3, grid.size, 2, 3)))
    expected = operator(values)
    np.testing.assert_allclose(
        xp.vdot(expected, dual), xp.vdot(values, operator.adjoint()(dual)), rtol=2e-13
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(operator)(values), expected, rtol=2e-13, atol=1e-15)
        with backend_context("numpy"):
            reference = junction_double_layer_field_operator([1, -1, 2, -2], grid, 1.3, **options)
        np.testing.assert_allclose(
            operator.to_array(), reference.to_array(), rtol=2e-12, atol=2e-12
        )


def test_double_layer_rejects_unimplemented_singular_traces():
    """Do not move an on-sheet request to a nearby convenient point."""
    with pytest.raises(ValueError, match="one-sided singular trace"):
        junction_double_layer_field_operator(
            [1], SphericalGrid(theta=[90.0], phi=[30.0]), 2.0, inner_radius=1, outer_radius=2
        )


def test_double_layer_recovers_the_field_aligned_sheet_jump():
    """Refine the surface integral as one-sided probes approach it."""
    if get_backend() != "numpy":
        pytest.skip("High-resolution quadrature audit; backend equivalence is tested separately.")
    r, phi = 1.4, 0.31
    theta = np.arcsin(np.sqrt(r / 2))
    jumps, errors = [], []
    expected = np.zeros((3, 2))
    expected[2] = np.array([np.cos(phi), np.sin(2 * phi)]) / (r * np.sin(theta))
    for separation, order in [(0.04, 256), (0.02, 512), (0.01, 1024)]:
        grid = SphericalGrid(
            theta=np.rad2deg([theta - separation, theta + separation]), phi=np.rad2deg(phi)
        )
        field = np.asarray(
            junction_double_layer_field_operator(
                [1, -2],
                grid,
                r,
                inner_radius=1,
                outer_radius=2,
                surface_order=order,
                image_order=32,
                reflections=10,
            ).to_array()
        )
        jumps.append(field[:, 1] - field[:, 0])
        errors.append(np.max(abs(jumps[-1] - expected)))
    assert np.all(np.array(errors[1:]) < 0.55 * np.array(errors[:-1]))
    # Extrapolate the diagnostic to the interface, not the field map.
    # No sheet width or shifted trace enters the reconstruction.
    extrapolated = [2 * right - left for left, right in zip(jumps[:-1], jumps[1:], strict=True)]
    first, second = [np.max(abs(jump - expected)) for jump in extrapolated]
    assert second < 0.3 * first
    assert second < 3e-4
    normal = np.array([-np.sin(theta), 2 * np.cos(theta), 0])
    normal /= np.linalg.norm(normal)
    B0 = np.array([2 * np.cos(theta), np.sin(theta), 0])
    current = np.cross(normal, extrapolated[-1].T)
    np.testing.assert_allclose(np.cross(current, B0), 0, atol=4e-4)


@pytest.mark.parametrize("representation", ["canonical", "double_layer", "hybrid_images"])
def test_junction_ribbon_field_satisfies_full_faraday(representation):
    """The third Faraday equation follows without a divergence repair.

    Start with E=0 at a northern footpoint, consistent with fixed Br.
    This verifies local induction on a cap and a closed line at its
    apex, not simultaneous satisfaction of the other endpoint's law.
    """
    if get_backend() != "numpy":
        pytest.skip("Independent volume audit; backend equivalence is tested separately.")
    xp = get_array_module()
    r, theta, phi = np.array([1.2, 1.4]), np.deg2rad([40.0, 90.0]), np.array([0.31, 1.2])

    def magnetic_field(grid, radii):
        if representation == "canonical":
            return junction_current_field_operator(
                SHBasis(8, 2),
                [1, -2],
                grid,
                radii,
                inner_radius=1,
                outer_radius=2,
                quadrature_order=32,
            )
        return junction_double_layer_field_operator(
            [1, -2],
            grid,
            radii,
            inner_radius=1,
            outer_radius=2,
            surface_order=48,
            image_order=24,
            reflections=10,
            image_degree=32 if representation == "hybrid_images" else None,
        )

    def electric(r, t, p):
        f = xp.sin(xp.asarray(t)) ** 2 / xp.asarray(r)
        start = xp.rad2deg(xp.arcsin(xp.sqrt(f)))
        ribbon = dipole_ribbon_quadrature(
            f, np.rad2deg(p), start, np.rad2deg(t), dipole_moment=1, quadrature_order=16
        )
        grid = SphericalGrid(theta=ribbon["theta"].ravel(), phi=ribbon["phi"].ravel())
        _, induction = ribbon_electric_field_operators(ribbon)
        magnetic = magnetic_field(grid, ribbon["r"].ravel())
        return np.asarray((induction @ magnetic).to_array())

    curl, _ = _spherical_curl_and_divergence(electric, r, theta, phi, 1e-4)
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    magnetic = magnetic_field(grid, r).to_array()
    np.testing.assert_allclose(curl + magnetic, 0, atol=3e-8)
    direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    np.testing.assert_allclose(
        np.einsum("cp,cpm->pm", direction, electric(r, theta, phi)), 0, atol=2e-15
    )
