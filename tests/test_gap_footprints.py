"""Inductive gap, step 1: footprints, connectivity and current basis.

Every test runs on the centered dipoles and on IGRF, which differ only
through MainField. Dipole values are analytic, and the standalone
reference in experiments/gap checks the basis functions independently.
IGRF tolerances reflect ApexPy's single-precision apex coordinates
(one unit in the last place is 4e-6 degrees). ``igrf_traced`` is IGRF
with field lines traced in ppigrf's own field (``TracedMainField``);
it is slow (minutes) and marked ``performance``.
"""

import functools

import numpy as np
import pytest
from apexpy.apex import ApexHeightError
from kompe import SphericalGrid
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import (
    TracedMainField,
    crossing_cosine,
    footprint_connectivity,
    separatrix_magnetic_latitude,
)
from pynamit.simulation.config import dipole_coupling_latitude
from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    fac_amplitude_matrix,
    gap_current_items,
    gap_footprint_grids,
    net_radial_current,
    radial_current_matrix,
    separatrix_footprints,
    sheet_current_matrix,
)
from pynamit.simulation.electrodynamics.interhemispheric import constraint_grids

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

HEIGHT_KM = 110.0
RI = EARTH_RADIUS_M + 1e3 * HEIGHT_KM
RM = 1.5 * EARTH_RADIUS_M
POINT_COUNT = 2000
KINDS = ["dipole", "kaiju_dipole", "igrf"]
DIPOLES = ["dipole", "kaiju_dipole"]
# Dipoles are exact up to frame rotations and quadrature roundoff.
# Traced IGRF at 400 points: R_I tiles to about 1e-4 (quadrature error,
# 1e-6 at 1600 points), R_M to 1e-6; tracing steps of 2 % of the radius
# limit labels to about 3e-7 degrees.
COVERAGE_RTOL = {"dipole": 1e-10, "kaiju_dipole": 1e-10, "igrf": 1e-3, "igrf_traced": 3e-4}
CONSERVATION_RTOL = {"dipole": 1e-13, "kaiju_dipole": 1e-12, "igrf": 1e-5, "igrf_traced": 1e-7}
LATITUDE_ATOL = {"dipole": 1e-9, "kaiju_dipole": 1e-9, "igrf": 3e-5, "igrf_traced": 1e-5}
# Mapping a crossing back down to R_I: the latitude round trip grows
# like 1/tau at the separatrix (one ApexPy ulp gives 3e-4 there).
TRANSFER_RTOL = {"dipole": 1e-10, "kaiju_dipole": 1e-10, "igrf": 1e-3, "igrf_traced": 1e-6}
TRACED = pytest.param("igrf_traced", marks=pytest.mark.performance)
TRACED_POINT_COUNT = 400
IGRF_TILING = pytest.param(
    "igrf",
    marks=pytest.mark.xfail(
        strict=True,
        reason="MainField's ApexPy mapping is not flux-consistent with its ppigrf "
        "field: conjugate flux weights differ from the QD weights by 2-5% at mid "
        "latitudes and up to 160% beside the dip equator, so they tile R_I to "
        "+4e-3 and R_M to -6e-3 (native run, 2026-12-09). Field lines traced "
        "in the ppigrf field (igrf_traced) tile both spheres.",
    ),
)


@functools.cache
def _geometry(kind):
    if kind == "igrf_traced":
        base = MainField(kind="igrf", epoch=2020, ionosphere_height_km=HEIGHT_KM)
        field = TracedMainField(base, RI)
        return field, gap_footprint_grids(field, RI, RM, TRACED_POINT_COUNT)
    field = MainField(kind=kind, epoch=2020, ionosphere_height_km=HEIGHT_KM)
    return field, gap_footprint_grids(field, RI, RM, POINT_COUNT)


def _items():
    return gap_current_items(max_order=3, closed_count=4, cap_degree=3)


def _columns(items, *kinds):
    return [column for column, item in enumerate(items) if item[0] in kinds]


def _reaches_outer_sphere(field, theta, phi):
    """Map one footprint with MainField; above its apex it fails.

    ApexPy then raises ApexHeightError. A dipole line gives NaN, which
    a frame rotation may also reject with a ValueError.
    """
    try:
        with np.errstate(invalid="ignore"):
            mapped = field.map_along_field_lines(RM, RI, theta, phi)
    except (ApexHeightError, ValueError):
        return False
    return bool(np.all(np.isfinite(mapped)))


@pytest.mark.parametrize("kind", [*KINDS, TRACED])
def test_separatrix_bounds_the_footprints_that_reach_the_outer_sphere(kind):
    """Connectivity changes at lat_sep under MainField's own mapping."""
    field, grids = _geometry(kind)
    separatrix = grids["separatrix_latitude"]
    assert separatrix == separatrix_magnetic_latitude(field, RI, RM)
    if kind in DIPOLES:
        assert separatrix == pytest.approx(dipole_coupling_latitude(RI, RM), abs=1e-12)
    longitude = np.array([0.0, 90.0, 180.0, 270.0])
    for sign, hemisphere in ((1.0, "north"), (-1.0, "south")):
        for offset, reaches in ((1e-4, True), (-1e-4, False)):
            grid = field.grid_from_magnetic_coordinates(
                np.full(4, sign * (separatrix + offset)), longitude, area_weights=np.ones(4)
            )
            labels = footprint_connectivity(field, grid, RI, RM)
            assert np.all(labels == (hemisphere if reaches else "closed"))
            for theta, phi in zip(grid.theta, grid.phi, strict=True):
                assert _reaches_outer_sphere(field, theta, phi) == reaches


@pytest.mark.parametrize("kind", [*DIPOLES, IGRF_TILING, TRACED])
def test_footprint_quadratures_tile_both_spheres(kind):
    """The caps and bands tile R_I; their crossings tile R_M once."""
    field, grids = _geometry(kind)
    caps = grids["caps"]
    half = caps.size // 2
    labels = footprint_connectivity(field, caps, RI, RM)
    assert np.all(labels[:half] == "north") and np.all(labels[half:] == "south")
    for name in ("north_band", "south_band"):
        assert np.all(footprint_connectivity(field, grids[name], RI, RM) == "closed")
    regions = ("caps", "north_band", "south_band")
    inner_area = sum(np.sum(grids[name].area_weights) for name in regions)
    assert inner_area == pytest.approx(4 * np.pi, rel=COVERAGE_RTOL[kind])
    outer_area = np.sum(grids["crossings"].area_weights)
    assert outer_area == pytest.approx(4 * np.pi, rel=COVERAGE_RTOL[kind])


@pytest.mark.parametrize("kind", [*KINDS, TRACED])
def test_cap_footprints_cross_the_outer_sphere_on_their_field_lines(kind):
    """Dipole tau is |sin| of crossing latitude; apex lat is kept."""
    field, grids = _geometry(kind)
    caps, crossings = grids["caps"], grids["crossings"]
    footprint = field.magnetic_latitude(RI, caps.theta, caps.phi)
    crossing = field.magnetic_latitude(RM, crossings.theta, crossings.phi)
    assert np.all(np.sign(crossing) == np.sign(footprint))
    if kind in ("igrf", "igrf_traced"):
        np.testing.assert_allclose(crossing, footprint, rtol=0, atol=LATITUDE_ATOL[kind])
    else:
        tau = crossing_cosine(footprint, grids["separatrix_latitude"])
        np.testing.assert_allclose(np.abs(np.sin(np.deg2rad(crossing))), tau, rtol=1e-11)


@pytest.mark.parametrize("kind", [*KINDS, TRACED])
def test_closed_band_current_is_conserved_between_hemispheres(kind):
    """A shared alpha gives opposite currents at conjugate points."""
    field, grids = _geometry(kind)
    north, south = grids["north_band"], grids["south_band"]
    items = _items()
    closed = _columns(items, "closed")
    jr_north = radial_current_matrix(items, field, north, RI, RM)[:, closed]
    jr_south = radial_current_matrix(items, field, south, RI, RM)[:, closed]
    current_north = north.area_weights[:, None] * jr_north
    current_south = south.area_weights[:, None] * jr_south
    atol = CONSERVATION_RTOL[kind] * np.max(np.abs(current_north))
    np.testing.assert_allclose(current_south, -current_north, rtol=0, atol=atol)
    if kind in DIPOLES:
        # Flux conservation reproduces the existing conjugate weights.
        _, _, existing = constraint_grids(field, grids["separatrix_latitude"], POINT_COUNT)
        np.testing.assert_allclose(south.area_weights, existing.area_weights, rtol=1e-12)


@pytest.mark.parametrize("kind", [*KINDS, TRACED])
def test_cap_currents_reach_the_outer_sphere_unchanged(kind):
    """R_I**2 jr_I dOmega_I = R_M**2 jr_M dOmega_M on every cap tube.

    Here jr_M = alpha Br(R_M), with alpha evaluated where the crossing
    maps back down to R_I. Weights are solid angles; with the tiling of
    R_M this checks the radius factors and the radial orientation.
    """
    field, grids = _geometry(kind)
    caps, crossings = grids["caps"], grids["crossings"]
    items = _items()
    theta, phi = field.map_along_field_lines(RI, RM, crossings.theta, crossings.phi)
    alpha = fac_amplitude_matrix(items, field, SphericalGrid(theta=theta, phi=phi), RI, RM)
    jr_outer = np.asarray(field.evaluate(crossings, RM))[0][:, None] * alpha
    jr_inner = radial_current_matrix(items, field, caps, RI, RM)
    current_outer = RM**2 * crossings.area_weights[:, None] * jr_outer
    current_inner = RI**2 * caps.area_weights[:, None] * jr_inner
    atol = TRANSFER_RTOL[kind] * np.max(np.abs(current_inner))
    np.testing.assert_allclose(current_outer, current_inner, rtol=0, atol=atol)
    ratio = grids["crossing_ratio"][:, None]
    atol = TRANSFER_RTOL[kind] * np.max(np.abs(jr_outer))
    np.testing.assert_allclose(ratio * jr_inner, jr_outer, rtol=0, atol=atol)


@pytest.mark.parametrize("kind", DIPOLES)
def test_net_current_through_the_outer_sphere_matches_the_ionosphere(kind):
    """Net current through R_M on its own quadrature equals that at R_I.

    A Gauss rule in sin(latitude) on each hemisphere of R_M (dipole
    coordinates and solid angles do not depend on radius) samples
    jr_M = alpha Br(R_M), with alpha at the footprint below each node.
    R_M**2 sum(w jr_M) must equal the net current that
    net_radial_current finds through R_I, for every field-aligned
    function, without using the crossing weights.
    """
    field, grids = _geometry(kind)
    items = _items()
    nodes, weights = np.polynomial.legendre.leggauss(12)
    latitude = np.rad2deg(np.arcsin((nodes + 1) / 2))
    latitude, longitude = np.broadcast_arrays(latitude[:, None], np.arange(16) * 22.5)
    area = np.broadcast_to((weights / 2 * 2 * np.pi / 16)[:, None], latitude.shape)
    upper = field.grid_from_magnetic_coordinates(
        np.concatenate((latitude.ravel(), -latitude.ravel())),
        np.tile(longitude.ravel(), 2),
        area_weights=np.tile(area.ravel(), 2),
    )
    assert np.sum(upper.area_weights) == pytest.approx(4 * np.pi, rel=1e-13)
    theta, phi = field.map_along_field_lines(RI, RM, upper.theta, upper.phi)
    alpha = fac_amplitude_matrix(items, field, SphericalGrid(theta=theta, phi=phi), RI, RM)
    jr_outer = np.asarray(field.evaluate(upper, RM))[0][:, None] * alpha
    outer_net = RM**2 * (upper.area_weights @ jr_outer)
    inner_net = net_radial_current(items, field, grids, RI, RM)
    fac = _columns(items, "closed", "north", "south")
    scale = np.max(np.abs(inner_net[fac]))
    np.testing.assert_allclose(outer_net[fac], inner_net[fac], rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize("kind", DIPOLES)
def test_high_degree_net_flux(kind):
    """Keep high cap modes orthogonal to the constant flux."""
    field, grids = _geometry(kind)
    items = gap_current_items(max_order=0, closed_count=1, cap_degree=40)
    with pytest.raises(ValueError, match="cap flux"):
        net_radial_current(items, field, grids, RI, RM)
    refined = gap_footprint_grids(field, RI, RM, POINT_COUNT, items=items)
    net = net_radial_current(items, field, refined, RI, RM)
    high = [i for i, (name, j, _, _) in enumerate(items) if name in ("north", "south") and j]
    assert np.max(abs(net[high])) < 2e-10 * np.max(abs(net))


@pytest.mark.parametrize("kind", DIPOLES)
def test_dipole_net_currents_match_the_analytic_values(kind):
    """Net currents through R_I against closed forms.

    The order-0 cap function sqrt(2j + 1) P_j(2 tau - 1) / tau carries
    sign(Br) 4 pi B_E R_E**3 / R_M if j = 0 and nothing otherwise,
    with B_E R_E**3 = |B| r**3 at the magnetic equator. Order-0 sheets
    carry 2 pi. Closed-band functions and orders m >= 1 carry none.
    """
    field, grids = _geometry(kind)
    items = _items()
    net = net_radial_current(items, field, grids, RI, RM)
    equator = field.grid_from_magnetic_coordinates([0.0], [0.0], area_weights=[1.0])
    moment = np.linalg.norm(np.asarray(field.evaluate(equator, RI))[:, 0]) * RI**3
    north_sign = np.sign(np.asarray(field.evaluate(grids["caps"], RI))[0][0])
    expected = np.zeros(len(items))
    for column, (name, index, order, _) in enumerate(items):
        if name in ("north", "south") and index == 0 and order == 0:
            sign = north_sign if name == "north" else -north_sign
            expected[column] = sign * 4 * np.pi * moment / RM
        elif name in ("sheet_north", "sheet_south") and order == 0:
            expected[column] = 2 * np.pi
    fac = _columns(items, "closed", "north", "south")
    sheets = _columns(items, "sheet_north", "sheet_south")
    scale = 4 * np.pi * moment / RM
    np.testing.assert_allclose(net[fac], expected[fac], rtol=0, atol=1e-11 * scale)
    np.testing.assert_allclose(net[sheets], expected[sheets], rtol=0, atol=1e-15)


@pytest.mark.parametrize("kind", KINDS)
def test_current_free_combinations_carry_no_net_current(kind):
    """The null space of the net-current row admits closure sheets."""
    field, grids = _geometry(kind)
    items = _items()
    net = net_radial_current(items, field, grids, RI, RM)
    cap_scale = np.max(np.abs(net[_columns(items, "north", "south")]))
    closed_net = np.max(np.abs(net[_columns(items, "closed")]))
    assert closed_net <= CONSERVATION_RTOL[kind] * cap_scale
    basis = current_free_basis(net)
    assert basis.shape == (len(items), len(items) - 1)
    np.testing.assert_allclose(basis.T @ basis, np.eye(len(items) - 1), atol=1e-13)
    assert np.max(np.abs(net @ basis)) <= 1e-13 * np.linalg.norm(net)


@pytest.mark.parametrize("kind", KINDS)
def test_basis_functions_live_on_their_domains(kind):
    """Each amplitude vanishes off its domain; sheets follow lat_sep."""
    field, grids = _geometry(kind)
    items = _items()
    kinds = np.array([item[0] for item in items])
    orders = np.array([item[2] for item in items])
    caps = fac_amplitude_matrix(items, field, grids["caps"], RI, RM)
    half = grids["caps"].size // 2
    assert np.all(np.isfinite(caps))
    assert np.all(caps[:, (kinds != "north") & (kinds != "south")] == 0.0)
    assert np.all(caps[:half, kinds == "south"] == 0.0)
    assert np.all(caps[half:, kinds == "north"] == 0.0)
    assert np.all(np.any(caps[:half, kinds == "north"] != 0.0, axis=0))
    for name in ("north_band", "south_band"):
        band = fac_amplitude_matrix(items, field, grids[name], RI, RM)
        assert np.all(band[:, kinds != "closed"] == 0.0)
        assert np.all(np.any(band[:, kinds == "closed"] != 0.0, axis=0))
    longitude, footprints = separatrix_footprints(field, RI, RM, count=16)
    for name, sign in (("sheet_north", 1.0), ("sheet_south", -1.0)):
        latitude = field.magnetic_latitude(RI, *footprints[name])
        separatrix = sign * grids["separatrix_latitude"]
        np.testing.assert_allclose(latitude, separatrix, rtol=0, atol=LATITUDE_ATOL[kind])
        sheet = sheet_current_matrix(items, longitude, name)
        assert np.all(sheet[:, kinds != name] == 0.0)
        mean = sheet.mean(axis=0)[kinds == name]
        np.testing.assert_allclose(mean, (orders[kinds == name] == 0).astype(float), atol=1e-15)


def test_dipole_amplitudes_match_the_standalone_reference():
    """One cap interval on a centered dipole gives the reference alpha.

    The reference computes u and t = tau**2 from the apex radius
    L = R_I / cos(lat)**2, independently of MainField's coordinates.
    """
    from experiments.gap import dipole_reference as reference
    from experiments.gap.dipole_reference_hp import HPBasis

    field = MainField(kind="dipole")
    inner, outer = reference.R_I, reference.R_M
    latitude = np.array([3.0, 20.0, 33.0, -15.0, 40.0, 60.0, 85.0, -45.0, -70.0])
    grid = field.grid_from_magnetic_coordinates(
        latitude, np.zeros_like(latitude), area_weights=np.ones(latitude.size)
    )
    apex = inner / np.cos(np.deg2rad(latitude)) ** 2
    for order in (0, 1, 2):
        items = gap_current_items(max_order=order, closed_count=4, cap_degree=3)
        native = fac_amplitude_matrix(items, field, grid, inner, outer)
        basis = HPBasis(order, 4, [0.0, 1.0], 3)
        for point, (lat, L) in enumerate(zip(latitude, apex, strict=True)):
            if L < outer:
                values = basis.alpha("C", np.array([(L - inner) / (outer - inner)]))[:, 0]
            else:
                region = "N" if lat > 0 else "S"
                values = basis.alpha(region, np.array([1.0 - outer / L]), tau_mid=0.5)[:, 0]
            expected = dict(zip(basis.items, values, strict=True))
            for column, (name, index, item_order, parity) in enumerate(items):
                if item_order != order or parity != "cos" or name.startswith("sheet"):
                    continue
                key = (name, index) if name == "closed" else (name, (0, index))
                assert native[point, column] == pytest.approx(expected[key], rel=1e-11, abs=1e-14)
