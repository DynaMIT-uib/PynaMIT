"""Inductive gap, step 5: the Alfven boundary.

Centered dipole. The load D_A = J^T K^-1 J is assembled with the
existing ``alfven_surface_admittance_operator`` on glued, rim-regular
load potentials over the cap footprints. The standalone reference is an
independent implementation of the same load; passivity, the gauge and
the calibrated reproduction are exact properties.
"""

import functools

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_alfven import (
    _crossing_gradient_map,
    _load_profiles,
    gap_alfven_load,
    gap_grazing_gradient,
    gap_load_moments,
    gap_reference_load_forcing,
    gap_upper_boundary,
    gap_upper_potential_forcing,
    load_spline,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import gap_circuit_basis
from pynamit.simulation.electrodynamics.gap_inductance import gap_inductance
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_forcing,
    gap_ionospheric_load,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    wind_to_vector_E_tensor,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RM, BE, RE = 6500e3, 9567.15e3, 3.0e-5, 6371.2e3


def _field(kind="dipole"):
    return MainField(kind=kind, epoch=2020, B0=BE)


def _uniform_speed_density(upper, speed):
    """Return the density of a uniform Alfven speed on the caps."""
    return np.sum(upper["field"] ** 2, axis=0) / (MU0 * speed**2)


def _jacobi_difference(native, expected):
    d = np.sqrt(np.abs(np.diag(expected)))
    return np.max(np.abs(native - expected) / np.outer(d, d))


def _drive(x, longitude):
    """Return the reference's compatible drive (m = 1, 1 kV) on R_M."""
    theta = np.arccos(x)
    return 1e3 * np.cos(theta) ** 2 * (1 + np.cos(theta)) * np.sin(theta) * np.cos(longitude)


def test_alfven_load_matches_the_standalone_reference():
    """D_A of all circuits against the reference (m = 1, 1000 km/s).

    Same load space (degree 24 per branch); closed circuits carry no
    upper current and no load.
    """
    from experiments.gap import dipole_reference_hp as HP
    from experiments.gap import trajectory as TR

    field = _field()
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    upper = gap_upper_boundary(field, items, RI, RM)
    load = gap_alfven_load(upper, _uniform_speed_density(upper, 1e6), load_degree=24)
    reference_basis = HP.HPBasis(1, 6, np.array([0.0, 1.0]), 6, l_eq=4)
    reference = TR.alfven(reference_basis, 1e6)
    sheet = RM**2 / (BE * RE**3)
    factor = {"closed": -1.0, "north": -1.0, "south": -1.0}
    factor.update({"sheet_north": sheet, "sheet_south": -sheet})
    columns, rows, values = [], [], []
    for parity, phase in (("cos", 1.0), ("sin", -1j)):
        native = [i for i, item in enumerate(items) if item[2] == 1 and item[3] == parity]
        for row, i in enumerate(native):
            columns.append(i)
            rows.append(row)
            values.append(factor[items[i][0]] * phase)
    T = np.zeros((len(reference_basis.items), len(columns)), dtype=complex)
    T[rows, np.arange(len(columns))] = values
    expected = 0.5 * np.real(T.conj().T @ reference @ T)
    native = load["D"][np.ix_(columns, columns)]
    closed = np.array([items[i][0] == "closed" for i in columns])
    assert np.all(native[closed] == 0.0)
    active = ~closed
    assert _jacobi_difference(native[np.ix_(active, active)], expected[np.ix_(active, active)]) < (
        1e-9
    )


@pytest.mark.parametrize("local", [False, True])
def test_load_space_at_the_rim(local):
    """Check the common value, both slopes and the single gauge."""
    for degree in (1, 12, 24):
        spline = load_spline(degree) if local else None
        for order in (0, 1, 10):
            values, slopes = _load_profiles(
                order, degree, np.zeros(2), np.array([1, -1]), spline=spline
            )
            assert len(values) == 2 * (degree - 1) + (order > 0)
            np.testing.assert_array_equal(values[:, 0], values[:, 1])
            assert np.count_nonzero(values[:, 0]) == (order > 0)
            assert np.all(slopes == 0)


def test_load_spline():
    """Reproduce a cubic with a common value and opposite curvatures."""
    degree = 24
    tau = np.linspace(0, 1, 101)
    branch = np.repeat([1, -1], len(tau))
    z = np.tile(tau, 2)
    values, slopes = _load_profiles(1, degree, z, branch, spline=load_spline(degree))
    voltage = 2 + branch * z**2 - 3 * z**3
    coefficients = np.linalg.lstsq(values.T, voltage, rcond=None)[0]
    np.testing.assert_allclose(coefficients @ values, voltage, atol=2e-13)
    np.testing.assert_allclose(coefficients @ slopes, 2 * branch * z - 9 * z**2, atol=2e-11)


def test_single_interval_voltage_work():
    """Check work and magnetic moments in two voltage bases."""
    items = gap_current_items(2, 2, 3)
    upper = gap_upper_boundary(_field(), items, RI, RM, cap_count=24, longitude_count=16)
    density = _uniform_speed_density(upper, 1e6)
    sheet = SHBasis(4, 4)
    reference = gap_alfven_load(upper, density, load_degree=8, sheet_basis=sheet)
    local = gap_alfven_load(upper, density, load_degree=8, sheet_basis=sheet, local_profiles=True)
    active = reference["D"].diagonal() > 0
    index = np.ix_(active, active)
    assert _jacobi_difference(local["D"][index], reference["D"][index]) < 2e-10
    for key in ("cap_values", "sheet_values"):
        v = local[key].T @ np.linalg.solve(local["K"], local["J"])
        expected = reference[key].T @ np.linalg.solve(reference["K"], reference["J"])
        np.testing.assert_allclose(v, expected, atol=1e-10 * np.max(abs(expected)))
    delta = local["sheet_moments"] - reference["sheet_moments"]
    assert np.linalg.norm(delta) < 2e-11 * np.linalg.norm(reference["sheet_moments"])


@pytest.mark.parametrize("local", [True, False])
def test_block_moments(local):
    """Check block moments with one gauge for both caps and lines."""
    items = gap_current_items(2, 4, 4)
    upper = gap_upper_boundary(_field(), items, RI, RM, cap_count=64, longitude_count=24)
    density = _uniform_speed_density(upper, 1e6)
    options = dict(load_degree=24, local_profiles=local, sheet_basis=SHBasis(3, 3))
    sampled = gap_alfven_load(upper, density, **options)
    blocked = gap_alfven_load(upper, density, retain_values=False, **options)
    assert "cap_values" not in blocked and "sheet_values" not in blocked
    for key in ("K", "J", "D", "sheet_moments"):
        # Compare each input in its own units.
        delta = np.linalg.norm(sampled[key] - blocked[key], axis=0)
        scale = np.linalg.norm(sampled[key], axis=0)
        np.testing.assert_array_less(delta, 2e-9 * scale + 1e-25)


def test_load_polynomial_and_derivative():
    """Recover opposite cubic voltages and differentiate at high m."""
    order, degree = 10, 32
    t, w = np.polynomial.legendre.leggauss(48)
    tau = (1 + t) / 2
    branches = np.repeat([1, -1], len(tau))
    values, slopes = _load_profiles(order, degree, np.tile(tau, 2), branches)
    # Project onto tau^2 P_j with weight (1-tau)^m / tau^2.
    basis = values[1:]
    weighted = basis * np.tile((1 - tau) ** order * w / (2 * tau**2), 2)
    norm = weighted @ basis.T
    np.testing.assert_allclose(norm, np.diag(np.diag(norm)), atol=1e-14)
    tau = np.tile(tau, 2)
    c = (weighted @ (branches * tau**3)) / np.diag(norm)
    s = np.sqrt(1 - tau**2)
    np.testing.assert_allclose(s**order * (c @ basis), branches * s**order * tau**3, atol=1e-13)
    derivative = s**order * (c @ slopes[1:]) - order * tau * s ** (order - 2) * (c @ basis)
    exact = branches * tau**2 * s ** (order - 2) * (3 - (3 + order) * tau**2)
    np.testing.assert_allclose(derivative, exact, atol=1e-12)


def test_high_order_dipole_stiffness():
    """Integrate both branches of the m=10 stiffness independently."""
    order, degree = 10, 32
    t, w = np.polynomial.legendre.leggauss(64)
    branch = np.repeat([1, -1], len(t))
    tau, w = np.tile([(1 + t) / 2, w / 2], 2)
    s = np.sqrt(1 - tau**2)
    inclination = 2 * tau / np.sqrt(1 + 3 * tau**2)
    values, slopes = _load_profiles(order, degree, tau, branch)
    south = s ** (order + 1) * slopes - order * tau * s ** (order - 1) * values
    east = order * s ** (order - 1) * values
    K = (south * (w / inclination)) @ south.T + (east * (w * inclination)) @ east.T
    scale = np.sqrt(np.diag(K))
    spectrum = np.linalg.eigvalsh(K / np.outer(scale, scale))
    assert spectrum[0] > 0
    assert spectrum[-1] / spectrum[0] < 1e4


def test_alfven_load_is_passive():
    """K is positive definite; D_A is symmetric positive semidefinite.

    Nonuniform density with azimuthal structure and Boris inertia; the
    scaled conditioning of K stays moderate without any cutoff.
    """
    field = _field()
    items = gap_current_items(max_order=2, closed_count=4, cap_degree=4)
    upper = gap_upper_boundary(field, items, RI, RM, longitude_count=14)
    density = _uniform_speed_density(upper, 8e5) * (
        1.0 + 0.5 * upper["tau"] ** 2 + 0.3 * np.cos(upper["longitude"])
    )
    load = gap_alfven_load(upper, density, load_degree=16, boris_speed=2e6, equivalent_count=5)
    K, D = load["K"], load["D"]
    mean = load["cap_values"] @ (upper["area"] / upper["area"].sum())
    np.testing.assert_allclose(mean, 0, atol=2e-15)
    d = np.sqrt(np.diag(K))
    eigenvalues = np.linalg.eigvalsh(K / np.outer(d, d))
    assert eigenvalues[0] > 0
    assert eigenvalues[-1] / eigenvalues[0] < 1e8
    np.testing.assert_allclose(D, D.T, rtol=0, atol=1e-13 * np.max(np.abs(D)))
    assert np.min(np.linalg.eigvalsh(D)) > -1e-12 * np.max(np.abs(D))
    closed = [i for i, item in enumerate(items) if item[0] == "closed"]
    assert np.all(D[closed] == 0.0)
    assert np.all(D[len(items) :] == 0.0)  # equivalent currents


def test_alfven_load_converges_spectrally_in_tau():
    """Polynomials in tau with the rim condition converge spectrally."""
    field = _field()
    items = gap_current_items(max_order=1, closed_count=4, cap_degree=6)
    upper = gap_upper_boundary(field, items, RI, RM)
    density = _uniform_speed_density(upper, 1e6)
    loads = {n: gap_alfven_load(upper, density, load_degree=n)["D"] for n in (12, 24, 36)}
    active = np.diag(loads[36]) > 0
    finest = loads[36][np.ix_(active, active)]
    coarse = _jacobi_difference(loads[12][np.ix_(active, active)], finest)
    fine = _jacobi_difference(loads[24][np.ix_(active, active)], finest)
    assert coarse < 1e-5
    assert fine < 1e-8


def test_alfven_load_does_not_depend_on_the_dipole_frame():
    """Kaiju's GEO-frame dipole gives the MAG-frame load."""
    items = gap_current_items(max_order=2, closed_count=3, cap_degree=3)
    loads = []
    for kind in ("dipole", "kaiju_dipole"):
        upper = gap_upper_boundary(_field(kind), items, RI, RM)
        loads.append(gap_alfven_load(upper, _uniform_speed_density(upper, 1e6), load_degree=12))
    active = np.diag(loads[0]["D"]) > 0
    D = [load["D"][np.ix_(active, active)] for load in loads]
    assert _jacobi_difference(D[1], D[0]) < 1e-9


@functools.cache
def _system():
    """Reduced H, D_ion and wind forcing; the upper boundary."""
    field = _field()
    items = gap_current_items(max_order=1, closed_count=4, cap_degree=3)
    basis = SHBasis(10, 1)
    inductance = gap_inductance(field, items, RI, RM, basis, equivalent_degree=10)
    count = inductance["equivalent_index"].size
    currents = gap_ionosphere_currents(field, items, RI, RM, basis, equivalent_degree=10)
    Q = gap_circuit_basis(field, items, RI, RM, count)
    etaP, etaH = conductance_to_resistance(5.0, 10.0)
    latitude = np.deg2rad(90.0 - currents["grid"].theta)
    longitude = np.deg2rad(currents["grid"].phi)
    wind = 100.0 * np.stack(
        (np.sin(latitude) * np.cos(longitude), np.cos(latitude) * (1.0 + 0.5 * np.sin(longitude)))
    )
    E = np.einsum("abp,bp->ap", np.asarray(wind_to_vector_E_tensor(currents["field"])), wind)
    return {
        "items": items,
        "count": count,
        "Q": Q,
        "H": Q.T @ inductance["H"] @ Q,
        "D_ion": Q.T @ gap_ionospheric_load(currents, etaP, etaH) @ Q,
        "s_wind": Q.T @ gap_ionospheric_forcing(currents, E),
        "upper": gap_upper_boundary(field, items, RI, RM),
    }


@pytest.mark.parametrize("period", [np.inf, 6000.0, 600.0, 60.0])
def test_calibrated_boundary_is_independent_of_the_alfven_speed(period):
    """g_M = Phi_ref - R_A j_ref reproduces a reference for any v_A.

    The reference has 1000 km/s and an incoming potential g' (the
    compatible m = 1 drive) with winds; periodic responses at the given
    period (inf: steady). From it, Phi_ref is the R_M potential
    R_A' j_ref + g' at the crossings and J_ref the load moments of its
    upper current. Models with 500, 1000 and 2000 km/s, driven by
    -<j, Phi_ref> + J^T K^-1 J_ref, reproduce the reference;
    g_M = Phi_ref alone does not.
    """
    system = _system()
    upper, Q, H, count = system["upper"], system["Q"], system["H"], system["count"]
    item_count = len(system["items"])
    omega = 0.0 if np.isinf(period) else 2.0 * np.pi / period

    def load_for(speed):
        density = _uniform_speed_density(upper, speed)
        return gap_alfven_load(upper, density, load_degree=16, equivalent_count=count)

    def potential_forcing(caps, sheets):
        return Q.T @ gap_upper_potential_forcing(upper, caps, sheets, equivalent_count=count)

    g_caps = _drive(upper["branch"] * upper["tau"], upper["longitude"])
    g_sheets = _drive(np.zeros(upper["sheet_longitude"].size), upper["sheet_longitude"])
    truth = load_for(1e6)
    operator = 1j * omega * H + system["D_ion"]
    y_ref = np.linalg.solve(
        operator + Q.T @ truth["D"] @ Q, system["s_wind"] + potential_forcing(g_caps, g_sheets)
    )
    amplitudes = (Q @ y_ref)[:item_count]
    j_caps, j_sheets = upper["jr"].T @ amplitudes, upper["sheet_current"].T @ amplitudes
    load_potential = np.linalg.solve(truth["K"], truth["J"] @ (Q @ y_ref))
    Phi_caps = load_potential @ truth["cap_values"] + g_caps
    Phi_sheets = load_potential @ truth["sheet_values"] + g_sheets
    for speed in (5e5, 1e6, 2e6):
        load = load_for(speed)
        model = operator + Q.T @ load["D"] @ Q
        moments = gap_load_moments(load, upper, j_caps, j_sheets)
        forcing = system["s_wind"] + potential_forcing(Phi_caps, Phi_sheets)
        reference_load = Q.T @ gap_reference_load_forcing(load, moments)
        calibrated = np.linalg.solve(model, forcing + reference_load)
        assert np.max(np.abs(calibrated - y_ref)) < 1e-8 * np.max(np.abs(y_ref))
        prescribed = np.linalg.solve(model, forcing)
        assert np.max(np.abs(prescribed - y_ref)) > 0.1 * np.max(np.abs(y_ref))


def test_joined_geometry():
    """Recover J^(-T) of a shear from positions on the signed chart."""
    t = (1 + np.polynomial.legendre.leggauss(56)[0]) / 2
    columns = 16
    x = np.repeat(np.r_[-t[::-1], t], columns)
    phi = np.tile(np.arange(columns) * 2 * np.pi / columns, 2 * len(t))
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(x)), phi=np.rad2deg(phi + 0.2 * x) % 360)
    exact = np.repeat(np.eye(2)[:, :, None], len(x), axis=2)
    exact[0, 1] = 0.2 * (1 - x**2)
    biased = exact.copy()
    biased[0, 1, abs(x) < 0.04] += 1.5e-5
    top = dict(grid=grid, tau=abs(x), branch=np.sign(x), gradient_map=biased.copy())
    for width, degree in ((0.14, 8), (0.18, 10), (0.22, 12)):
        g = gap_grazing_gradient(top, columns, width, degree)
        np.testing.assert_allclose(g, exact, atol=1e-8, rtol=0)
        outside = abs(x) >= width / 2
        np.testing.assert_array_equal(g[..., outside], biased[..., outside])
    np.testing.assert_array_equal(top["gradient_map"], biased)
    with pytest.raises(ValueError, match="both sides"):
        gap_grazing_gradient(dict(top, branch=np.ones_like(x)), columns)


def test_crossing_metric_for_a_longitude_shear():
    """Transform a covector on phi_model = phi_label + a sin(lambda)."""
    a = 0.3
    nodes, weights = np.polynomial.legendre.leggauss(16)
    tau = (nodes + 1.0) / 2.0
    longitude = np.arange(12) * (2.0 * np.pi / 12)
    for x in (-tau[::-1], tau):
        latitude, phi = np.broadcast_arrays(np.arcsin(x[:, None]), longitude)
        grid = SphericalGrid(
            lat=np.rad2deg(latitude.ravel()), lon=np.rad2deg((phi + a * x[:, None]).ravel())
        )
        part = {
            "grid": grid,
            "solid_angle": np.broadcast_to(weights[:, None] * np.pi / 12, phi.shape),
            "rule": {"weights": weights / 2.0},
        }
        gradient = _crossing_gradient_map(part, x)
        expected = np.broadcast_to(np.eye(2)[:, :, None], gradient.shape).copy()
        expected[0, 1] = a * np.cos(latitude.ravel()) ** 2
        np.testing.assert_allclose(gradient, expected, atol=1e-10, rtol=0.0)


def test_traced_crossing_metric_preserves_dipole_load():
    """Check both branch orientations and the gauge at traced points."""
    from pynamit.geomagnetism.field_lines import TracedMainField

    field = _field()
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=3)
    loads = []
    for geometry in (field, TracedMainField(field, RI, step=0.01)):
        upper = gap_upper_boundary(geometry, items, RI, RM, cap_count=20, longitude_count=12)
        load = gap_alfven_load(upper, _uniform_speed_density(upper, 1e6), load_degree=8)
        means = load["cap_values"] @ (upper["area"] / upper["area"].sum())
        np.testing.assert_allclose(means, 0.0, atol=1e-13)
        assert np.linalg.eigvalsh(load["K"])[0] > 0
        loads.append(load)
    assert _jacobi_difference(loads[1]["K"], loads[0]["K"]) < 1e-5
    active = np.diag(loads[0]["D"]) > 0
    expected, traced = [load["D"][np.ix_(active, active)] for load in loads]
    assert _jacobi_difference(traced, expected) < 1e-5
