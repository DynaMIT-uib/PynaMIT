"""Field lines traced in the field of the electromagnetic equations."""

from types import SimpleNamespace

import numpy as np
import pytest
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import (
    descend_from_apex,
    near_apex_crossings,
    trace_field_lines,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RM = 6500e3, 1.5 * EARTH_RADIUS_M


def _angle(a, b):
    """Return angular distances (degrees) of (theta, phi) points."""

    def unit(theta, phi):
        t, p = np.deg2rad(np.asarray(theta, dtype=float)), np.deg2rad(np.asarray(phi, dtype=float))
        return np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1)

    u, v = unit(*a), unit(*b)
    cross = np.linalg.norm(np.cross(u, v), axis=-1)
    return np.rad2deg(np.arctan2(cross, np.sum(u * v, axis=-1)))


def test_short_descent_asymmetric_legs():
    """Trace both legs of the curve r = RM (1 - b² - b³).

    Latitude b is in radians. Give the exact radial drop as
    input, including separations smaller than one ulp of RM.
    """

    def field_components(radius, theta, phi):
        b = np.deg2rad(90.0 - theta)
        return -RM * (2 * b + 3 * b**2) / radius, -np.ones_like(b), np.zeros_like(b)

    field = SimpleNamespace(field_components=field_components)
    b = np.array([-0.001, -0.0003, -1e-9, 0.0, 1e-9, 0.0003, 0.001])
    apex = np.zeros((len(b), 3))
    apex[:, 0] = RM
    drop = RM * b**2 * (1 + b)
    points = descend_from_apex(field, apex, np.sign(b), drop)
    exact = (RM - drop)[:, None] * np.column_stack((np.cos(b), np.zeros_like(b), np.sin(b)))
    np.testing.assert_allclose(points, exact, rtol=0, atol=2e-7)


def test_near_apex_dipole_crossings():
    """Recover the analytic crossing latitude from the apex drop."""
    field = MainField(kind="dipole", epoch=2020, B0=3e-5)
    apex = RM + np.array([9.0, 1.0, 1e-5, 0.0, 1e-5, 1.0, 9.0])
    sign = np.array([-1, -1, -1, 1, 1, 1, 1])
    theta = 90 - sign * np.rad2deg(np.arccos(np.sqrt(RI / apex)))
    phi = np.linspace(12.0, 300.0, apex.size)
    out = near_apex_crossings(field, RI, RM, theta, phi, apex)
    latitude = sign * np.rad2deg(np.arcsin(np.sqrt((apex - RM) / apex)))
    assert np.max(_angle(out, (90 - latitude, phi))) < 1e-10


def test_traced_dipole_lines_match_the_analytic_mapping():
    """Map up to R_M, down again and to the conjugate point (dipole)."""
    field = MainField(kind="dipole", epoch=2020, B0=3.0e-5)
    latitude = np.array([36.0, 45.0, 60.0, 75.0, -40.0, -70.0])
    theta, phi = 90.0 - latitude, np.array([10.0, 100.0, 200.0, 300.0, 45.0, 270.0])
    up = trace_field_lines(field, RM, RI, theta, phi)
    expected = field.map_along_field_lines(RM, RI, theta, phi)
    assert np.max(_angle(up, expected)) < 1e-6
    down = trace_field_lines(field, RI, RM, *up)
    assert np.max(_angle(down, (theta, phi))) < 1e-6
    closed = np.array([10.0, 25.0, -20.0])
    conjugate = trace_field_lines(field, RI, RI, 90.0 - closed, np.zeros(3))
    assert np.max(_angle(conjugate, (90.0 + closed, np.zeros(3)))) < 1e-6


def test_lines_that_turn_back_below_the_sphere_give_nan():
    """A line whose apex lies below the destination never reaches it."""
    field = MainField(kind="dipole", epoch=2020, B0=3.0e-5)
    theta, phi = trace_field_lines(field, RM, RI, np.array([80.0, 30.0]), np.zeros(2))
    assert np.isnan(theta[0]) and np.isnan(phi[0])
    assert np.isfinite(theta[1])


def test_traced_lines_conserve_flux_in_the_traced_field():
    """Conserve flux through a small patch along traced lines."""
    field = MainField(kind="dipole", epoch=2020, B0=3.0e-5)
    theta0, phi0, half = 40.0, 30.0, 0.05
    corners_theta = theta0 + half * np.array([-1.0, 1.0, 1.0, -1.0])
    corners_phi = phi0 + half * np.array([-1.0, -1.0, 1.0, 1.0])
    mapped = trace_field_lines(field, RM, RI, corners_theta, corners_phi)

    def flux(radius, theta, phi):
        t, p = np.deg2rad(theta), np.deg2rad(phi)
        # Area of the small quadrilateral by the shoelace formula in
        # (cos theta, phi), exact for an area element on the sphere.
        x, y = np.cos(t), p
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        centre_theta, centre_phi = np.mean(theta), np.mean(phi)
        Br = field.field_components(radius, centre_theta, centre_phi)[0]
        return float(Br) * radius**2 * area

    inner = flux(RI, corners_theta, corners_phi)
    outer = flux(RM, *mapped)
    assert abs(outer / inner - 1.0) < 1e-4


def test_traced_tilted_dipole_lines_match_its_analytic_mapping():
    """A tilted centered dipole (kaiju_dipole): geographic coordinates.

    Footprints within 25 degrees of the geographic poles reach R_M.
    """
    field = MainField(kind="kaiju_dipole", epoch=2020, B0=3.0e-5)
    theta = np.array([10.0, 20.0, 25.0, 160.0, 170.0])
    phi = np.array([0.0, 80.0, 160.0, 240.0, 320.0])
    up = trace_field_lines(field, RM, RI, theta, phi)
    expected = field.map_along_field_lines(RM, RI, theta, phi)
    assert np.max(_angle(up, expected)) < 1e-6


def test_traced_apex_gives_the_dipole_labels():
    """Apex radii and labels of traced lines match the dipole's."""
    from pynamit.geomagnetism.field_lines import apex_latitude, trace_apex

    field = MainField(kind="dipole", epoch=2020, B0=3.0e-5)
    latitude = np.array([5.0, 20.0, 34.0, 50.0, -40.0, -70.0])
    theta, phi = 90.0 - latitude, np.array([0.0, 50.0, 100.0, 150.0, 200.0, 250.0])
    radius, apex_theta, apex_phi = trace_apex(field, RI, theta, phi)
    expected = RI / np.cos(np.deg2rad(latitude)) ** 2
    np.testing.assert_allclose(radius, expected, rtol=1e-8)
    np.testing.assert_allclose(apex_theta, 90.0, atol=1e-6)
    assert np.max(_angle((apex_theta, apex_phi), (np.full(6, 90.0), phi))) < 1e-6
    labels = apex_latitude(field, radius, RI)
    np.testing.assert_allclose(labels, np.abs(latitude), atol=1e-6)
    # From a point between footprint and apex the same line is found.
    halfway = trace_field_lines(field, 0.5 * (RI + expected[3]), RI, theta[3], phi[3])
    again = trace_apex(field, 0.5 * (RI + expected[3]), *halfway)[0]
    np.testing.assert_allclose(again, expected[3], rtol=1e-8)


def test_traced_main_field_reproduces_the_dipole_geometry():
    """Traced labels, their inverse, areas and mappings on a dipole."""
    from pynamit.geomagnetism.field_lines import TracedMainField

    field = MainField(kind="dipole", epoch=2020, B0=3.0e-5)
    traced = TracedMainField(field, RI)
    assert traced.kind == field.kind
    latitude = np.array([10.0, 30.0, 45.0, 70.0, -25.0, -60.0])
    longitude = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    labels = traced.geographic_to_magnetic_coordinates(latitude, longitude)
    expected = field.geographic_to_magnetic_coordinates(latitude, longitude)
    np.testing.assert_allclose(labels[0], expected[0], atol=1e-6)
    assert np.max(np.abs((labels[1] - expected[1] + 180.0) % 360.0 - 180.0)) < 1e-6
    back = traced.magnetic_to_geographic_coordinates(*labels)
    assert np.max(_angle((90.0 - back[0], back[1]), (90.0 - latitude, longitude))) < 1e-6
    grid = traced.grid_from_magnetic_coordinates(*labels, area_weights=np.ones(6))
    np.testing.assert_allclose(grid.area_weights, 1.0, rtol=1e-5)
    model = field.geo_to_model_coordinates(latitude, longitude)
    assert np.max(_angle((grid.theta, grid.phi), (90.0 - model[0], model[1]))) < 1e-6
    theta, phi = grid.theta[2:4], grid.phi[2:4]
    mapped = traced.map_along_field_lines(RM, RI, theta, phi)
    assert np.max(_angle(mapped, field.map_along_field_lines(RM, RI, theta, phi))) < 1e-6


def test_traced_main_field_follows_a_tilted_dipole():
    """Follow a tilted dipole: latitudes, longitudes up to a shift."""
    from pynamit.geomagnetism.field_lines import TracedMainField

    field = MainField(kind="kaiju_dipole", epoch=2020, B0=3.0e-5)
    traced = TracedMainField(field, RI)
    latitude = np.array([15.0, 40.0, 65.0, -35.0, -75.0])
    longitude = np.array([20.0, 110.0, 200.0, 290.0, 330.0])
    labels = traced.geographic_to_magnetic_coordinates(latitude, longitude)
    expected = field.geographic_to_magnetic_coordinates(latitude, longitude)
    np.testing.assert_allclose(labels[0], expected[0], atol=1e-6)
    shift = (labels[1] - np.asarray(expected[1]) + 180.0) % 360.0 - 180.0
    assert np.ptp(shift) < 1e-6
    grid = traced.grid_from_magnetic_coordinates(labels[0], labels[1], area_weights=np.ones(5))
    np.testing.assert_allclose(grid.area_weights, 1.0, rtol=1e-5)
    model = field.geo_to_model_coordinates(latitude, longitude)
    assert np.max(_angle((grid.theta, grid.phi), (90.0 - model[0], model[1]))) < 1e-6
