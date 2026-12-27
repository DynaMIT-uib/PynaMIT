"""Independent checks of the effective upper current and total field."""

import numpy as np
import pytest
from experiments.gap_native import common_dipole as D
from experiments.gap_native import common_surface as S
from experiments.gap_native import common_trace as T
from experiments.gap_native.grazing_fields import passive_field
from experiments.gap_native.igrf_heating import OMEGA
from experiments.gap_native.igrf_pairing import RI, RM
from kompe import SHBasis
from kompe.constants import MU0
from scipy.integrate import quad

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.alfven import (
    cold_plasma_half_space_admittance,
    quasistatic_half_space_response_operators,
    radial_cold_plasma_admittance,
)
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_passive_projection():
    """Compare to constrained minimization on a nonuniform surface."""
    rng = np.random.default_rng(41)
    G = rng.normal(size=(34, 10))
    S = np.zeros((34, 34))
    for j in range(17):
        c = 0.02 + (0.97 * j) / 16
        t = np.sqrt(1 - c * c) * np.array([np.cos(j), np.sin(j)])
        S[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = c * np.eye(2) + np.outer(t, t) / c
    E = rng.normal(size=34) + 1j * rng.normal(size=34)
    j = G.T @ S @ E
    D = G.T @ S @ G
    p = np.linalg.solve(D, j)
    K = S @ G @ p
    Y = S @ G @ np.linalg.solve(D, G.T @ S)
    K2 = np.linalg.solve(
        np.block([[np.linalg.inv(S), -G], [G.T, np.zeros_like(D)]]), np.r_[np.zeros(34), j]
    )[:34]
    np.testing.assert_allclose(K, K2, rtol=1e-11)
    np.testing.assert_allclose(Y @ G, S @ G, atol=2e-13)
    np.testing.assert_allclose(G.T @ Y, G.T @ S, atol=2e-13)
    np.testing.assert_allclose(np.vdot(E, K), np.vdot(j, p), atol=2e-12)
    assert min(np.linalg.eigvalsh(S - Y)) > -1e-12


def test_planar():
    """Compare the projected and slow cold plasma laws."""
    v = 1e6
    B = 3e-5
    for sign in [-1, 1]:
        for mag in [1.0, 0.7, 0.1, 0.01, 0.001]:
            c = mag * sign
            t = np.sqrt(1 - c**2) * np.array([np.cos(np.deg2rad(7)), np.sin(np.deg2rad(7))])
            _, electric = quasistatic_half_space_response_operators(
                B * np.r_[t, c], (B / v) ** 2 / MU0, np.array([2e-6, 0.0])
            )
            slow = MU0 * v * np.asarray(electric(np.eye(2)))
            S = mag * np.eye(2) + np.outer(t, t) / mag
            a, b = S[0]
            star = np.outer(S[0], S[0]) / a
            np.testing.assert_allclose(slow[0, 0], a, rtol=2e-13)
            np.testing.assert_allclose(slow[0, 1] - star[0, 1], -1j * sign * t[1], atol=2e-13)
            if mag == 1:
                np.testing.assert_allclose(star, slow, atol=2e-14)
                continue
            e = np.array([-b / (2 * a), 1.0])
            assert e @ (np.diag([1, 0]) @ S) @ e < 0
            assert e @ star @ e > 0
            err = abs(t[1] - b * t[0] / a)
            np.testing.assert_allclose(err, abs(t[1]) * mag**2 / (mag**2 + t[0] ** 2), atol=2e-16)


def test_plasma_limit_and_quadrature():
    """Separate storage and exhibit the missing transverse loss."""
    speed = 1e6
    a = MU0 * speed
    k = 2e-6
    c = 0.2
    t = np.sqrt(1 - c**2)
    B = 3e-5 * np.array([0.0, t, c])
    density = (3e-5 / speed) ** 2 / MU0
    wave = np.array([k, 0.0])
    _, electric = quasistatic_half_space_response_operators(B, density, wave)
    exact_slow = a * electric(np.eye(2))
    for ratio in (1e-3, 1e-5):
        p = k * speed * ratio
        plasma = cold_plasma_half_space_admittance(B, density, wave, p)
        storage = np.diag([0.0, 1 / ratio])
        assert np.linalg.norm(a * plasma(np.eye(2)) - storage - exact_slow) < 4 * ratio
    np.testing.assert_allclose(exact_slow[1, 1], t**2 / c)
    # With k perpendicular to t, Y_* has zero transverse response.
    # S instead retains even the fast mode for a radial field.
    ell = np.array([1, 2, 8])
    p = 1e-5 * speed / RM
    shell = radial_cold_plasma_admittance(ell, RM, speed, p)
    shear, fast = a * shell(np.ones((2, 3)))
    np.testing.assert_allclose(shear, 1.0)
    assert np.max(abs(fast - ell / 1e-5)) < 1.1e-5


def test_axisymmetric_total_field():
    """Use smooth j and B_r giving an exact two-sided jump."""
    top = gap_upper_boundary(
        MainField(kind="dipole", epoch=2020),
        [("north", 0, 0, "cos")],
        RI,
        RM,
        cap_count=48,
        longitude_count=8,
    )
    B = top["field"]
    unit = B / np.linalg.norm(B, axis=0)
    load = gap_alfven_load(top, (np.linalg.norm(B, axis=0) / 1e6) ** 2 / MU0, load_degree=28)
    mu = top["branch"] * top["tau"]
    sine = np.sqrt(1 - mu**2)
    a = T.IMPEDANCE
    amplitude = 1e-9
    current = amplitude * mu
    rhs = load["cap_values"] @ (top["area"] * current)
    phi = np.linalg.solve(load["K"], rhs)
    basis = SHBasis(2, 0)
    P = np.zeros((len(basis.n), 1), complex)
    P[basis.n == 1] = 1j * a * amplitude * RM / (2 * OMEGA)
    flux, monopole = T.magnetic_moments(top, basis, P, 0, 28)
    np.testing.assert_allclose(-1j * OMEGA * flux[:, 0], a * rhs, atol=1e-9)
    assert monopole[0] < 1e-13
    psi = np.linalg.solve(load["K"], -1j * OMEGA * flux[:, 0] / a**2)
    E, radial, sheet, loop = T.total_field(
        unit, passive_field(top, phi, 0, 28), passive_field(top, psi, 0, 28)
    )
    south = RM * amplitude * sine / 2
    C = 2 * abs(mu) / np.sqrt(1 + 3 * mu**2)
    np.testing.assert_allclose(sheet[0], south, atol=1e-10)
    np.testing.assert_allclose(loop[1], C * south, atol=1e-10)
    np.testing.assert_allclose(E, [a * C * south, a * south], atol=1e-10)
    exact = -np.sign(mu) * a * RM * amplitude * sine**2 / (2 * np.sqrt(1 + 3 * mu**2))
    np.testing.assert_allclose(radial, exact, atol=1e-10)
    np.testing.assert_allclose(unit[0] * radial + (unit[1:] * E).sum(axis=0), 0.0, atol=1e-15)


def test_dipole_sheet_moment():
    """Integrate a dipole load against the sine quadrupole."""
    top = gap_upper_boundary(
        MainField(kind="dipole", epoch=2020),
        [("north", 0, 1, "cos")],
        RI,
        RM,
        cap_count=32,
        longitude_count=12,
    )
    basis = SHBasis(4, 1)
    moments, _ = S.surface_moments(top, basis, 1, 4)

    # Phi = sin(theta) cos(phi), Y = sqrt(3) sin(theta) mu sin(phi).
    # The closed form for K separates both longitude integrals.
    def integrand(x):
        strength = np.sqrt(1 + 3 * x * x)
        return x * strength / 2 + 2 * x * (2 * x * x - 1) / strength

    angular = -2 * np.pi * np.sqrt(3) * quad(integrand, 0, 1)[0] / (T.IMPEDANCE * RM)
    pair = (basis.n == 2) & (basis.m == 1)
    np.testing.assert_allclose(moments[6, pair], [0.0, angular], atol=1e-19)


def test_shell_work_and_reciprocity():
    """Check self and mutual work against two concentric sheets."""
    n = np.arange(1, 7)
    norm = 4 * np.pi / (2 * n + 1)
    weight = norm * n * (n + 1)
    # Unit coefficients of -n x grad_Omega Y on the two shells.
    outer = MU0 * RI * (RI / RM) ** (n + 1) / (2 * n + 1)
    old = np.vstack((np.diag(outer), np.zeros((len(n), len(n)))))
    moment = np.vstack((np.zeros((len(n), len(n))), np.diag(weight)))
    work, delta = S.sheet_work_change(n, old, moment)
    expected = MU0 * RM / (2 * n + 1)
    np.testing.assert_allclose(delta[len(n) :], np.diag(expected))
    np.testing.assert_allclose(work[len(n) :, len(n) :], np.diag(RM**2 * weight * expected))
    inward = expected * (RI / RM) ** n
    np.testing.assert_allclose(work[: len(n), len(n) :], np.diag(RI**2 * weight * inward))
    np.testing.assert_allclose(work, work.T)


def test_oblique_wave_and_magnetic_return():
    """Check Ampère, rim closure and direct Biot–Savart on a dipole."""
    from experiments.gap_native.upper_geometry import audit

    result = audit("dipole", 40, 32, endpoints=True)
    for side in ("north", "south"):
        assert result[side + "_current_l1"] < 1e-12
    assert result["wave_work_error"] < 1e-11
    for region in ("inside", "outside"):
        error = result["biot_savart"]
        assert error[region + "_20"] < 1e-8 < error[region + "_12"] < error[region + "_6"]
    coarse, fine = result["ampere"]
    assert fine["charge"] < 1e-9 < coarse["charge"]
    assert fine["rotational"] < 1e-9
    assert fine["omit_line"] > 0.1
    assert fine["rim_error_A_per_rad"] < 1e-3
    assert fine["radial_step_mV_per_m"] > 1


def test_upper_sheet_line_voltage():
    """Compare a rotational sheet with its interior potential field.

    A unit -rhat x grad_Omega Y_n current has radial field
    mu0 n(n+1)/(2n+1) at the upper sphere. Its vector potential
    below that sphere is the regular external-field harmonic.
    Check closed, grazing and open paths in both hemispheres.
    """
    from pynamit.simulation.electrodynamics import gap_inductance as G
    from pynamit.simulation.electrodynamics.gap_voltage import gap_line_integrals

    field = MainField(kind="dipole", epoch=2020)
    items = [("north", 0, 1, "cos"), ("south", 0, 1, "sin")]
    basis = SHBasis(5, 1)
    rule = G.gap_radial_rule(RI, RM, 5, nodes_per_piece=8)
    kwargs = dict(equivalent_degree=5, radial_rule=rule, cap_count=18, closed_count=12)
    original = G.gap_inductance(field, items, RI, RM, basis, **kwargs)
    modes = np.array([np.flatnonzero((basis.n == k) & (basis.m == 1))[-1] for k in (1, 4)])
    degree = basis.n[modes]
    moments = np.zeros((len(items), len(basis.n)))
    moments[np.arange(len(items)), modes] = original["norms"][modes] * degree * (degree + 1)
    modified = G.gap_inductance(
        field,
        items,
        RI,
        RM,
        basis,
        **kwargs,
        toroidal=original["toroidal"],
        sources=original["sources"],
        upper_moments=moments,
    )
    sep = G.separatrix_magnetic_latitude(field, RI, RM)
    labels = [sep - 1, sep, sep + 2, -sep, -sep - 5]
    lines = np.column_stack((labels, np.full(len(labels), 31.0)))

    def integrate(model):
        return gap_line_integrals(
            field, items, RI, RM, basis, lines, model, node_count=10, cap_count=18, closed_count=12
        )

    old, applied = integrate(original)
    new, external = integrate(modified)
    expected = applied[:, modes] * (MU0 * degree * (degree + 1) / (2 * degree + 1))
    np.testing.assert_allclose(new[:, :2] - old[:, :2], expected, rtol=1e-8, atol=1e-5)
    np.testing.assert_array_equal(external, applied)
    np.testing.assert_array_equal(new[:, 2:], old[:, 2:])


def test_small_dipole_winds(tmp_path):
    """Check matched DC, corrected external linkage and both winds."""
    path = tmp_path / "dipole"
    D.compare(path, 10, 5, 5, 14, 32)
    with np.load(path.with_suffix(".npz")) as d:
        expected = 4 * np.pi * RM**2 / MU0 * d["P"]
        np.testing.assert_allclose(
            d["external"], expected, rtol=1e-10, atol=1e-12 * abs(expected).max()
        )
    result = T.dipole(path, 40)
    for side in result.values():
        assert side["load_work_error"] < 1e-9
        assert side["faraday_work_error"] < 1e-9


@pytest.mark.parametrize("driven", [False, True])
@pytest.mark.parametrize("radial_nodes", [8, 16])
def test_public_common_current(tmp_path, driven, radial_nodes):
    """Check wind, voltage and incident flux against a step solution."""
    import xarray as xr
    from experiments.gap_native import operators as O
    from scipy.linalg import expm

    from pynamit import InputPreparation, Simulation, SimulationResults

    degree = 6
    model = O.build(
        degree=degree,
        inner_radius=RI,
        outer_radius=RM,
        closed_count=3,
        cap_degree=3,
        load_degree=10,
        cap_count=28,
        radial_rule=O.gap_radial_rule(RI, RM, degree, nodes_per_piece=radial_nodes),
    )
    basis, Q = model["basis"], model["Q"]
    n = basis.n
    ion = O.ionospheric_load(model, (5, 8), (5, 8))
    load = O.alfven_load(model, 1e6)
    H, F, outer, _, _ = D.magnetic(model, load["load"])
    inner = Q.T @ model["inductance"]["P_inner"]
    inner += (outer - Q.T @ model["inductance"]["P_outer"]) * (RI / RM) ** n
    _, wind = O.neutral_wind(model, 100)
    loss = ion["D"] + load["D"]
    forcing = wind.real.copy()
    incident = np.zeros((2, len(n)))
    if driven:
        # A constant sectoral voltage has zero slope at the
        # dipole rim. Include the work of both rim measures.
        g = O.external_field(model, 2e4, travelling=False)
        top = model["upper"]
        potential = 2e4 / np.sqrt(4 * np.pi / 3)
        cap = potential * np.sqrt(1 - top["tau"] ** 2) * np.cos(top["longitude"])
        line = potential * np.cos(top["sheet_longitude"])
        current = top["jr"] @ (top["area"] * cap)
        current += top["sheet_current"] @ (top["sheet_weight"] * line)
        forcing -= Q[: len(current)].T @ current
        # Start at a nonzero static field and ramp it linearly.
        rate_B = O.external_field(model, 0.4e-9, degree=2, travelling=False)
        incident = np.outer([5.0, 35.0], rate_B)
        forcing -= F @ rate_B
    # Exact step response in scaled current coordinates.
    scale = np.sqrt(H.diagonal())
    static = np.linalg.solve(loss / scale[:, None] / scale, forcing / scale)
    rate = np.linalg.solve(H / scale[:, None] / scale, loss / scale[:, None] / scale)
    y = (static - expm(-30 * rate) @ static) / scale
    inputs = InputPreparation(Nmax=degree, Mmax=1, Ncs=6, RI=RI, RM=RM, main_field_B0=O.BE)
    one = np.ones(inputs.model_grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=inputs.model_grid)
    u = -O.external_field(model, 100 / np.sqrt(2), degree=2)
    inputs.set_coefficients("u", np.stack((u.real, np.zeros_like(u.real))))
    if driven:
        inputs.set_coefficients(
            "gap_boundary",
            dict(external_Br=incident, incoming_potential=np.stack((g, g))),
            time=[0, 30],
        )
    sim = Simulation.from_inputs(inputs)
    result = sim.evolve_inductive_gap(
        [0, 30],
        upper_closure="common",
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=3,
        load_degree=10,
        radial_nodes_per_piece=None if radial_nodes == 16 else radial_nodes,
    )
    assert result.radial_nodes_per_piece == radial_nodes
    assert result.upper_closure == "common"
    assert result.grazing_treatment == "common_current"
    np.testing.assert_allclose(result.magnetic_energy[-1], 0.5 * y @ H @ y, rtol=2e-8)
    np.testing.assert_allclose(result.alfven_power[-1], y @ load["D"] @ y, rtol=2e-8)
    np.testing.assert_allclose(result.joule_power[-1], y @ ion["D"] @ y, rtol=2e-8)
    np.testing.assert_allclose(
        result.upper_Br[-1], incident[1] + n * (n + 1) / RM * (outer.T @ y), rtol=2e-8, atol=1e-18
    )
    np.testing.assert_allclose(
        result.Br[-1],
        incident[1] * (RI / RM) ** (n - 1) + n * (n + 1) / RI * (inner.T @ y),
        rtol=2e-8,
        atol=1e-18,
    )
    np.testing.assert_allclose(result.upper_Br[0], incident[0], atol=1e-21)
    np.testing.assert_allclose(result.Br[0], incident[0] * (RI / RM) ** (n - 1), atol=1e-21)
    np.testing.assert_allclose(F, outer * 4 * np.pi * RM**2 / MU0, atol=1e-12 * abs(F).max())
    sim.save(tmp_path / "run", artifact_storage="netcdf")
    xr.testing.assert_identical(
        SimulationResults.from_directory(tmp_path / "run").inductive_gap, result
    )


def test_ribbon_arcs():
    """Recover polar parity and a one-sided footprint polynomial."""
    from experiments.gap_native.common_ribbons import CAP, footprint_arc, upper_arc

    longitude = np.arange(8) * np.pi / 4

    def analytic(tau):
        x = tau[:, None]
        even = np.polynomial.legendre.Legendre.basis(40)(2 * x - 1)
        odd = np.polynomial.legendre.Legendre.basis(44)(2 * x - 1) * np.sqrt(1 - x**2)
        return even * np.cos(2 * longitude) + 1j * odd * np.sin(longitude)

    for rows, width, degree in ((56, 0.12, 4), (72, 0.16, 5)):
        x = (np.polynomial.legendre.leggauss(rows)[0] + 1) / 2
        for tau in (x, x[::-1]):
            np.testing.assert_allclose(upper_arc(analytic(tau), tau), analytic(CAP), atol=1e-12)
            samples = (1 + 2j * tau[:, None] / width) ** degree
            expected = (1 + 2j * CAP[:2, None] / width) ** degree
            np.testing.assert_allclose(
                footprint_arc(samples, tau, width, degree), expected, atol=1e-11
            )


def test_ribbon_shell_modes():
    """Compare the compressed ribbon field with separate line probes."""
    from experiments.gap_native import common_ribbons as V

    from pynamit.simulation.electrodynamics import gap_inductance as G
    from pynamit.simulation.electrodynamics.gap_voltage import _line_potential

    field = V.R.FIELD
    columns = 10
    radius = 0.84 * RM
    longitude = np.arange(columns) * 360 / columns
    tau = np.array([0.0, 0.25])
    x = np.sqrt(1 - radius / RM * (1 - tau**2))
    items = [("north", 1, 1, "cos"), ("south", 2, 2, "sin"), ("sheet_south", 0, 1, "sin")]
    caps = G.gap_cap_footprints(field, items, RI, RM, 20, columns)
    parts, lines = G.gap_shell_quadrature(field, items, RI, RM, radius, caps, 16)
    state = np.array([[1.0, 2.0j], [2.0j, 1.0], [3e8, 4e8j]])
    expected = np.empty((2, 2, 2, columns), complex)
    for side, region in enumerate((0, 3)):
        for i, t in enumerate(tau):
            latitude = np.full(columns, (2 * side - 1) * x[i])
            line = _line_potential(
                parts, lines, radius, [region] * columns, t, latitude, longitude
            )
            expected[:, side, i] = (line @ state).T * MU0 * radius**2
    actual = V.project_toroidal(
        (parts, lines),
        None,
        radius,
        np.column_stack((state.real, state.imag)),
        1.0,
        tau,
        x,
        False,
        None,
        columns,
    )
    assert np.max(abs(expected)) > 1
    np.testing.assert_allclose(actual, expected, atol=np.max(abs(expected)) * 1e-12)


def test_radial_fields_on_both_caps():
    """Check the signed radial limits with a nonzero line source.

    A single line source gives equal radial fields on both sides.
    A smooth magnetic rate gives opposite radial fields. Superpose
    them with a cap current on just the northern side.
    """
    from experiments.gap_native import rim_dipole as R

    items = [("north", 2, 1, "cos"), ("sheet_south", 0, 1, "cos")]
    top = gap_upper_boundary(R.FIELD, items, RI, RM, cap_count=64, longitude_count=8)
    size = 32
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    load = gap_alfven_load(top, density, load_degree=size)
    basis = SHBasis(4, 1)
    fac = np.array([[0.0, 1e-3], [2e4, 0.0]])
    outer = np.zeros((len(basis.n), 2))
    outer[-2] = (0.1, -0.1)
    flux, _ = T.magnetic_moments(top, basis, outer, 1, size)
    phi = np.linalg.solve(load["K"], load["J"] @ fac)
    psi = np.linalg.solve(load["K"], -1j * R.OMEGA * flux) / T.IMPEDANCE**2
    terms = R.rim_fields(phi, psi, size)
    other = R.green_fields(top, basis, fac, outer)
    np.testing.assert_allclose(terms, other, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(terms[0, :, 0], 1e3 * T.IMPEDANCE * 2e4 / (2 * RM))
    np.testing.assert_allclose(terms[1, 0, 0], -terms[1, 1, 0], rtol=1e-8)
    np.testing.assert_allclose(terms[:, 0, 1], -terms[:, 1, 1])
    assert np.min(abs(terms)) > 1e-4


def test_coupled_radial_jump():
    """Check an exact dipole solution driven by a smooth zonal wind."""
    from experiments.gap_native import operators as O

    model = O.build(
        order=0,
        degree=4,
        inner_radius=RI,
        outer_radius=RM,
        field=MainField(kind="dipole", epoch=2020, B0=O.BE),
        closed_count=16,
        cap_degree=12,
        load_degree=22,
        cap_count=56,
        radial_rule=O.gap_radial_rule(RI, RM, 4, nodes_per_piece=28),
    )
    grid = model["currents"]
    x = np.sin(np.deg2rad(model["latitude"]))
    sine = np.sqrt(1 - x**2)
    speed = 100.0
    a = MU0 * 1e6
    eta = 1 / 5
    B_I = O.BE * (O.RE / RI) ** 3

    def amplitude(q):
        """Return r sin(theta) B_phi / mu_0 for each flux tube."""
        m_I = np.sqrt(1 - RI * q)
        m_M = np.sqrt(np.maximum(1 - RM * q, 0.0))
        wind = speed * B_I * RI**2 * m_I
        lower = 2 * eta * m_I / (q * (1 + 3 * m_I**2))
        upper = np.where(q <= 1 / RM, a / (q * np.sqrt(1 + 3 * m_M**2)), 0.0)
        magnetic = MU0 * (m_I - m_M) / q**2
        return wind / (lower + upper + 1j * OMEGA * magnetic)

    # Axisymmetry and zero Hall leave only meridional currents.
    # The minimizing sheet is then itself curl-free.
    w = -grid["field"][0] * speed * sine * x
    drive = O.gap_ionospheric_forcing(grid, np.stack((w, np.zeros_like(w))))
    ion = O.ionospheric_load(model, (5, 0), (5, 0))
    boundary = O.alfven_load(model, 1e6)
    voltage = ion["D"] + boundary["D"] + 1j * OMEGA * model["H"]
    y = np.linalg.solve(voltage, model["Q"].T @ drive)
    currents = model["Q"] @ y
    K = grid["current"].transpose(0, 2, 1) @ currents
    target = amplitude(sine**2 / RI)
    assert np.max(abs(-RI * sine * K[0] - target)) < 2e-6 * np.max(abs(target))

    top = model["upper"]
    load = boundary["load"]
    phi = np.linalg.solve(load["K"], load["J"] @ currents)
    E = passive_field(top, phi, 0, 22)
    Er = -(top["field"][1:] * E).sum(axis=0) / top["field"][0]
    rim = top["tau"] == top["tau"].min()
    assert set(top["branch"][rim]) == {-1, 1}
    limit = -top["branch"][rim] * a * amplitude(1 / RM) / RM
    np.testing.assert_allclose(Er[rim], limit, rtol=2e-4)


def test_common_load_constraints():
    """Reject invisible patterns and incompatible slopes."""
    from pynamit import InputPreparation, Simulation

    inputs = InputPreparation(Nmax=3, Mmax=1, Ncs=4, RI=RI, RM=RM)
    one = np.ones(inputs.model_grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=inputs.model_grid)
    for message, kwargs in (
        ("load_order", dict(load_order=0)),
        ("load_degree", dict(load_degree=7)),
    ):
        with pytest.raises(ValueError, match=message):
            Simulation.from_inputs(inputs).evolve_inductive_gap([0, 1], alfven_speed=1e6, **kwargs)
    zero = np.zeros(inputs.geometry.poloidal_basis.n.size)
    basis = inputs.geometry.poloidal_basis
    voltage = np.asarray((basis.n == 1) & (basis.m == 0), float)
    inputs.set_coefficients("gap_boundary", dict(external_Br=zero, incoming_potential=voltage))
    with pytest.raises(ValueError, match="zero slope"):
        Simulation.from_inputs(inputs).evolve_inductive_gap([0, 1], alfven_speed=1e6)
