"""Test independent lower slopes and magnetic moment reduction."""

import numpy as np
import pytest
import xarray as xr
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.linalg import block_diag

from pynamit import InputPreparation, Simulation, SimulationResults
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import (
    gap_cap_footprints,
    gap_shell_quadrature,
)
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_load,
)
from pynamit.simulation.electrodynamics.gap_stream import (
    closure_currents,
    eliminate_stream,
    stream_profiles,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI, RM = 6500e3, 9567.15e3


@pytest.mark.parametrize("columns", [9, 10])
def test_meridian_current_at_both_poles(columns):
    """Follow odd and even modes from each pole across the belt."""
    field = MainField(kind="dipole", B0=3e-5, epoch=2020)
    items = gap_current_items(0, 2, 2)[:1]
    edge = np.sqrt(1 - RI / RM)
    caps = gap_cap_footprints(field, items, RI, RM, 12, columns)
    labels, lines = gap_shell_quadrature(field, items, RI, RM, RI, caps, 12)
    phi = labels[0]["rule"]["longitude"]
    odd, even = np.cos(phi), np.sin(2 * phi)
    for part in labels:
        part["jr"].fill(0.0)
    for line in lines:
        line["current"].fill(0.0)
    expected = []
    for i, part in enumerate(labels):
        x = part["rule"]["x"][:, None]
        s = np.sqrt(1 - x**2)
        if i in (0, 3):
            t = np.sqrt((x**2 - edge**2) / (1 - edge**2))
            # Prescribe R j_r dx/dt, with t increasing polewards.
            density = np.sqrt(1 - t) * (1 + t) * odd + (1 - t) * even
            part["jr"][0] = density / (RI * part["rule"]["dx"][:, None])
            tail = (4 / 3 - 2 / 5 * (1 - t)) * (1 - t) ** 1.5 * odd + (1 - t) ** 2 / 2 * even
            south = (1 if i == 0 else -1) * tail / s
            east = np.zeros_like(south)
        else:
            t = (1 + x / edge) / 2
            h = t**2 * (3 - 2 * t)
            dh = 3 * t * (1 - t) / edge
            south = (1 - 2 * h) * (14 / 15 * odd + even / 2) / s
            east = -2 * s * dh * (14 / 15 * np.sin(phi) - np.cos(2 * phi) / 4)
        expected.append(np.stack((south, east)).reshape(2, 1, -1))
    actual = closure_currents(labels, lines, RI, edge)
    for current, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(current, reference, atol=5e-14, rtol=0)


def test_independent_slopes():
    """Allow two independent current jumps at shared stream values."""
    edge = np.sqrt(1 - RI / RM)
    belt, db = stream_profiles(np.array([-edge, edge]), edge, 4, 0)
    cap, dc = zip(
        *(stream_profiles(np.array([i * edge]), edge, 4, i) for i in (-1, 1)), strict=True
    )
    np.testing.assert_allclose(np.vstack(cap), belt, atol=1e-14)
    assert np.linalg.matrix_rank(np.vstack(dc) - db) == 2


@pytest.mark.parametrize("order", [0, 1, 2])
def test_lower_moments(order):
    """Recover every smooth quadrupole and its magnetic moments."""
    field = MainField(kind="dipole", B0=3e-5, epoch=2020)
    basis = SHBasis(2, order)
    items = gap_current_items(order, 2, 2)
    args = field, items, RI, RM, basis
    a = gap_ionosphere_currents(*args, equivalent_degree=2, stream_degree=6)
    b = gap_ionosphere_currents(*args, equivalent_degree=2)
    K = a["current"][:, len(items) :].transpose(0, 2, 1)
    smooth = b["current"][:, len(items) :].transpose(0, 2, 1)
    # cos(theta) is non-polynomial in the cap variable tau.
    # Test only the sectoral modes and the zonal quadrupole.
    selected = (basis.n == basis.m) | ((basis.n == 2) & (basis.m == 0))
    target = smooth[:, :, selected].reshape(-1, np.count_nonzero(selected))
    design = K.reshape(-1, K.shape[-1])
    expansion = np.linalg.lstsq(design, target, rcond=None)[0]
    np.testing.assert_allclose(design @ expansion, target, atol=5e-13)
    np.testing.assert_allclose(
        a["stream_projection"] @ expansion, np.eye(len(basis.n))[:, selected], atol=3e-11
    )


def test_traced_stream():
    """Recover the analytic dipole sheet through the traced chart."""
    field = MainField(kind="dipole", B0=3e-5, epoch=2020)
    items = gap_current_items(1, 5, 4, current_basis="local")
    args = items, RI, RM, SHBasis(3, 2)
    options = dict(
        equivalent_degree=3, stream_degree=8, cap_count=40, closed_count=40, longitude_count=10
    )
    analytic = gap_ionosphere_currents(field, *args, **options)
    traced = gap_ionosphere_currents(
        TracedMainField(field, RI), *args, **options, reference_field=field
    )
    for result in ("current", "stream_projection"):
        a, b = analytic[result], traced[result]
        if result == "current":
            a, b = a[:, len(items) :], b[:, len(items) :]
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("complex_source", [True, False])
@pytest.mark.parametrize("stream_order", [None, 3])
def test_mixed_hall_reduction(complex_source, stream_order):
    """Compare to direct Lagrange multipliers with nonsymmetric work."""
    rng = np.random.default_rng(45)
    P = rng.normal(size=(5, 13))
    C = block_diag(np.eye(3), P)
    C[3:, :3] = rng.normal(size=(5, 3))
    A = rng.normal(size=(16, 16))
    D = np.diag(np.linspace(1, 3, 16)) + A - A.T
    D += A.T @ A / 10
    f = rng.normal(size=(16, 4))
    if complex_source:
        f = f + 1j * rng.normal(size=f.shape)
    x = rng.normal(size=(8, 4))
    lift, offset, reduced, source = eliminate_stream(
        P, D, f, closure_projection=C[3:, :3], stream_order=stream_order
    )
    system = np.block([[D, -C.T], [C, np.zeros((8, 8))]])
    y = np.linalg.solve(system, np.vstack((f, x)))
    np.testing.assert_allclose(lift @ x + offset, y[:16], atol=1e-12)
    np.testing.assert_allclose(reduced @ x - source, y[16:], atol=1e-12)
    with pytest.raises(ValueError, match="span"):
        eliminate_stream(np.vstack((P, P[2])), D, f)


def test_regional_history(tmp_path):
    """Keep the state size fixed and reconstruct the lower wind work."""
    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=4, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    east = 80 * np.sin(np.deg2rad(grid.theta)) * np.cos(np.deg2rad(grid.phi))
    wind = np.array([0, 1, -1])[:, None] * east
    inputs.set_neutral_wind(0 * wind, wind, grid=grid, time=[0, 4, 12])
    kwargs = dict(alfven_speed=1e6, cap_degree=3, closed_count=3, load_degree=9)
    sim = Simulation.from_inputs(inputs)
    data = sim.evolve_inductive_gap([0, 2, 4, 9, 12], stream_degree=8, stream_order=2, **kwargs)
    smooth = Simulation.from_inputs(inputs).evolve_inductive_gap([0, 12], **kwargs)
    assert data.sizes["circuit"] == smooth.sizes["circuit"]
    assert data.sizes["stream"] == 124
    assert data.stream_order == 2
    np.testing.assert_allclose(data.joule_power[0], 0, atol=1e-15)
    assert np.all(data.joule_power[1:] > 0)
    np.testing.assert_allclose((data.joule_heating * data.area).sum("point"), data.joule_power)
    sim.save(tmp_path / "run", artifact_storage="netcdf")
    xr.testing.assert_identical(
        SimulationResults.from_directory(tmp_path / "run").inductive_gap, data
    )


def footprint_error(stream_degree, current_basis="legendre"):
    """Extrapolate Ephi separately from both sides of each footprint."""
    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=4, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    # A degree-two wind drives both a sheet and its Hall return.
    basis = inputs.geometry.horizontal_basis
    wind = np.zeros((2, basis.coefficient_count))
    wind[0, np.flatnonzero((basis.n == 2) & (basis.m == 1))[0]] = 100
    inputs.set_coefficients("u", wind)
    data = Simulation.from_inputs(inputs).evolve_inductive_gap(
        [0.5, 5, 30, 3000],
        alfven_speed=1e6,
        cap_degree=5,
        closed_count=4,
        load_degree=12,
        stream_degree=stream_degree,
        current_basis=current_basis,
    )
    x = np.cos(np.deg2rad(data.theta.values[:: data.longitudes]))
    field = data.E_phi.values.reshape(len(data.time), -1, data.longitudes)
    traces = []
    for edge in (-1, 1):
        distance = edge * x - np.sqrt(1 - RI / RM)
        limits = []
        for side in (-1, 1):
            i = np.flatnonzero((side * distance > 0) & (edge * x > 0))
            rows = i[np.argsort(abs(distance[i]))[:8]]
            u = np.sqrt(abs(distance[rows])) if side > 0 else distance[rows]
            fit = np.polynomial.polynomial.polyvander(u / u[-1], 5)
            limits.append(np.linalg.pinv(fit)[0] @ field[:, rows])
        traces.append(limits[1] - limits[0])
    return np.sqrt(np.mean(np.array(traces) ** 2, axis=(0, 2)))


def test_hall_return():
    """Check the tangential field during relaxation and at rest."""
    smooth = footprint_error(None)
    regional = footprint_error(12)
    assert np.all(smooth > 1e-6)
    assert np.all(regional < 0.01 * smooth)
    assert np.all(footprint_error(12, "local") < 0.01 * smooth)


def test_same_polynomial_space():
    """Compare coordinates spanning the same polynomial space."""
    inputs = InputPreparation(Nmax=4, Mmax=1, Ncs=4, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    wind = 80 * np.sin(np.deg2rad(grid.theta)) * np.cos(np.deg2rad(grid.phi))
    inputs.set_neutral_wind(0 * wind, wind, grid=grid)
    kwargs = dict(alfven_speed=1e6, cap_degree=2, closed_count=3, load_degree=9, stream_degree=8)
    times = [0, 1, 90]
    a = Simulation.from_inputs(inputs).evolve_inductive_gap(times, **kwargs)
    b = Simulation.from_inputs(inputs).evolve_inductive_gap(times, current_basis="local", **kwargs)
    for name in ("ground_Br", "upper_Br", "joule_heating", "magnetic_energy", "jr", "E_phi"):
        scale = float(abs(a[name]).max())
        assert scale > 0
        np.testing.assert_allclose(a[name], b[name], atol=1e-8 * scale)


def test_local_profiles():
    """Preserve constant closed density and cap flux per tau."""
    from pynamit.simulation.electrodynamics.gap_currents import fac_rule_matrix

    items = gap_current_items(1, 12, 13, current_basis="local")
    t = np.linspace(1e-5, 1 - 1e-5, 101)
    rule = dict(longitude=np.array([0.0]), tau=t, latitude=np.rad2deg(np.arctan(np.sqrt(t))))
    for kind in ("closed", "south", "north"):
        selected = [item for item in items if item[0] == kind and item[2] == 0]
        A = fac_rule_matrix(selected, rule, kind, 45)
        if kind != "closed":
            A *= t[:, None]
        np.testing.assert_allclose(A.sum(axis=1), 1, atol=1e-13)
        assert np.max(np.count_nonzero(A, axis=1)) == 4
        assert np.min(np.sum(A**2, axis=0)) > 0


def test_apex_shells():
    """Integrate each local closed profile over its support in r."""
    from pynamit.simulation.electrodynamics.gap_inductance import gap_radial_rule

    items = gap_current_items(0, 16, 8, current_basis="local")
    rule = gap_radial_rule(RI, RM, 12, nodes_per_piece=8, items=items)
    u = (rule["radius"] - RI) / (RM - RI)
    for region, profile, _, _ in items:
        if region == "closed":
            actual = rule["weight"] @ profile(u) / (RM - RI)
            assert actual == pytest.approx(profile.integrate(0.0, 1.0), abs=1e-14)


@pytest.mark.parametrize("height", [0.0, 0.31, 0.98])
def test_closed_shell_moments(height):
    """Integrate each profile against independent shell polynomials."""
    from scipy.integrate import quad_vec

    from pynamit.simulation.electrodynamics.gap_inductance import closed_profile_moments

    count, rows = 11, 20
    items = gap_current_items(0, count, 3, current_basis="local")
    profiles = [p for kind, p, _, _ in items if kind == "closed"]
    radius = RI + height * (RM - RI)
    edge = np.sqrt(1 - RI / RM)
    width = np.sqrt(1 - radius / RM)
    weights = closed_profile_moments(profiles[0], rows, width, edge)
    z, w = np.polynomial.legendre.leggauss(rows)
    powers = np.arange(7)
    actual = (((1 + z[:, None]) / 2) ** powers).T @ (w[:, None] * weights / 2)

    def moment(t):
        apex = radius / (1 - (width * t) ** 2)
        u = (apex - RI) / (RM - RI)
        return np.outer(t**powers, [p(u) for p in profiles])

    apices = RI + (RM - RI) * np.unique(profiles[0].t)
    cuts = np.sqrt(1 - radius / apices[apices > radius]) / width
    expected, _ = quad_vec(moment, 0, 1, points=cuts, epsabs=1e-13, epsrel=1e-13)
    np.testing.assert_allclose(actual, expected, atol=5e-14, rtol=0)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-12, rtol=0)


def test_closed_shell_at_grazing():
    """Keep the last profile when the apex height rounds to one."""
    from pynamit.simulation.electrodynamics.gap_inductance import closed_profile_moments

    p = gap_current_items(0, 7, 4, current_basis="local")[0][1]
    weights = closed_profile_moments(p, 16, 1e-11, 0.56)
    np.testing.assert_allclose(weights[:, -1], 1, rtol=1e-12)
    np.testing.assert_allclose(weights[:, :-1], 0, atol=1e-12)


def test_narrow_closed_tube():
    """Recover flux and work of a cubic supported near the last apex.

    Write L=RI+u (RM-RI), x=sin(latitude), r=L (1-x²).
    The accumulated radial current F(u) in A/rad gives both
    b_phi=mu0 F/(r cos(lat)) and K_theta=F/(RI cos(lat)).
    """
    from pynamit.simulation.electrodynamics.gap_inductance import (
        gap_radial_rule,
        gap_toroidal_inductance,
    )

    B0 = 3e-5
    field = MainField(kind="dipole", B0=B0, epoch=2020)
    count = 7
    items = gap_current_items(0, count, 2, current_basis="local")
    d = RM - RI
    y = np.zeros(len(items))
    y[count - 1] = RI**2 / (d * B0 * EARTH_RADIUS_M**3)
    options = dict(cap_count=12, closed_count=36, longitude_count=2)
    bottom = gap_ionosphere_currents(
        field, items, RI, RM, SHBasis(1, 0), equivalent_degree=1, stream_degree=3, **options
    )
    nx = len(items)
    K = np.einsum("aip,i->ap", bottom["current"][:, :nx], y)
    x = np.cos(np.deg2rad(bottom["grid"].theta))
    flux = RI * np.sqrt(1 - x * x) * K[0]
    D = gap_ionospheric_load(bottom, 5 / 89, 8 / 89)
    rule = gap_radial_rule(RI, RM, 4, items=items, nodes_per_piece=12)
    H = gap_toroidal_inductance(field, items, RI, RM, rule, **options)
    # Direct flux integral from the crossing apex to RM.
    knot = np.cos(np.pi / (2 * (count - 3))) ** 2
    z, w = np.polynomial.legendre.leggauss(32)
    z, w = (1 + z) / 2, w / 2

    def F(u):
        lower = np.clip(u, knot, 1)[:, None]
        v = lower + (1 - lower) * z
        return ((1 - lower) * ((v - knot) / (1 - knot)) ** 3 * (RI / (RI + d * v)) ** 2) @ w

    # A displacement of the surface r=L(1-x²) has
    # dr=(1-x²)dL. Integrate in sqrt(u) to include the equator.
    s = np.sqrt(knot)
    a = np.r_[s * z, s + (1 - s) * z]
    da = np.r_[s * w, (1 - s) * w]
    L = RI + d * a * a
    xi = a * np.sqrt(d / L)
    dx = RI * np.sqrt(d) / L**1.5 * da
    measure = 4 * np.pi * F(a * a) ** 2
    energy = MU0 * d * (measure @ (xi * a * da))
    heat = measure @ (20 / 89 * xi**2 / (1 + 3 * xi**2) * dx / (1 - xi**2))
    u = RI * x * x / (d * (1 - x * x))
    expected = F(u)
    # Only the integrals use spline moments. Point observations
    # need the original density, including its compact support.
    profile = np.where(bottom["closed"], np.maximum(0, (u - knot) / (1 - knot)) ** 3, 0)
    np.testing.assert_allclose(bottom["jr"][count - 1], bottom["field"][0] * profile, atol=1e-17)
    assert np.max(abs(flux - expected)) < 2e-5
    np.testing.assert_allclose([y @ H @ y / 2, y @ D[:nx, :nx] @ y], [energy, heat], rtol=2e-5)


def test_line_closure():
    """Close opposite line injections with a constant belt flux."""
    field = MainField(kind="dipole", B0=3e-5, epoch=2020)
    items = gap_current_items(0, 4, 4, current_basis="local")
    out = gap_ionosphere_currents(
        field,
        items,
        RI,
        RM,
        SHBasis(3, 0),
        equivalent_degree=3,
        stream_degree=6,
        cap_count=24,
        closed_count=24,
        longitude_count=8,
    )
    y = np.zeros(len(items))
    y[-2:] = [-1, 1]
    kt, kp = np.einsum("aip,i->ap", out["current"][:, : len(items)], y)
    normal = RI * np.sin(np.deg2rad(out["grid"].theta)) * kt
    np.testing.assert_allclose(normal, out["closed"].astype(float), atol=1e-12)
    np.testing.assert_allclose(kp, 0, atol=1e-15)


@pytest.mark.parametrize("count", [5, 7])
def test_narrow_tube_work(count):
    """Recover magnetic and surface work for a known rim current.

    In the northern leg set F=(1-z/w)^4 for 0<=z<=w, with
    z the upper crossing cosine. The toroidal field is
    mu0 F/(r sin(theta)). The cap returns exactly 1 A/rad
    through a line of opposite sign at its equatorward edge.
    """
    from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary
    from pynamit.simulation.electrodynamics.gap_inductance import (
        gap_radial_rule,
        gap_toroidal_inductance,
    )

    B0 = 3e-5
    field = MainField(kind="dipole", B0=B0, epoch=2020)
    items = gap_current_items(0, 2, count - 1, current_basis="local")
    w = np.sin(np.pi / (2 * (count - 3))) ** 2
    y = np.zeros(len(items))
    y[2] = -2 * RM / (w * B0 * EARTH_RADIUS_M**3)
    top = gap_upper_boundary(field, items, RI, RM, cap_count=96, longitude_count=2)
    y[-2] = -(y @ top["jr"]) @ top["area"] / (2 * np.pi)
    assert y[-2] == pytest.approx(-1.0, abs=3e-6)
    options = dict(cap_count=96, closed_count=16, longitude_count=2)
    bottom = gap_ionosphere_currents(
        field, items, RI, RM, SHBasis(1, 0), equivalent_degree=1, stream_degree=3, **options
    )
    lift = np.pad(y, (0, bottom["current"].shape[1] - len(y)))
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    DA = gap_alfven_load(top, density, load_degree=48)["D"]
    DI = gap_ionospheric_load(bottom, 5 / 89, 8 / 89)
    radial = gap_radial_rule(RI, RM, 4, nodes_per_piece=16)
    H = gap_toroidal_inductance(field, items, RI, RM, radial, **options)
    t, weight = np.polynomial.legendre.leggauss(20)
    z = w * (1 + t) / 2
    x = np.sqrt(1 - RI / RM * (1 - z**2))
    measure = np.pi * w * weight * z * (1 - z / w) ** 8 / (1 - z**2)
    energy = measure @ (MU0 * (RM - RI) / (x + z))
    pedersen = measure @ (20 * x / (89 * (1 + 3 * x * x)))
    upper = measure @ (2 * MU0 * 1e6 / np.sqrt(1 + 3 * z * z))
    np.testing.assert_allclose(
        [y @ H @ y / 2, lift @ DI @ lift, y @ DA @ y], [energy, pedersen, upper], rtol=1e-5
    )
