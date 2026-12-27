"""Footprint currents, polarization, fast transients and edge signs."""

import numpy as np
import pytest
from experiments.gap_native.fac_map import (
    current_integrals,
    exposure,
    field_aligned_current,
    footprint_grid,
)
from experiments.gap_native.fac_pulse import history, reduce_maps
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RE, RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.global_pulse import response

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
SETTINGS = dict(
    rows=16, degree=2, radial=3, cap_modes=1, vacuum_degree=12, order=6, cells=14, travel_time=True
)
S = (1 + 2j * np.pi) / 10


@pytest.fixture(scope="module")
def dipole():
    """Use a closed band and two independently loaded polar patches."""
    return background("dipole", columns=16)


@pytest.fixture(scope="module")
def model(dipole):
    """Both wind and wave drive the sheet in this test."""
    return assemble(dipole, **SETTINGS, incoming=cap_signal)


def test_analytic_dipole_flux(model):
    """Kθ = sin θ gives −2 cos θ / RI above the ionosphere."""
    grid = footprint_grid(model, latitude_bins=31, longitude_bins=16)
    sheets = []
    for g in model["legs"]:
        theta = np.radians(g["foot"]["theta"])
        sheets.append(np.column_stack((np.sin(theta), np.zeros_like(theta))))
    radial, _ = current_integrals(grid, sheets)
    u = np.sin(np.radians(grid["latitude"]))
    dp = np.diff(np.radians(grid["longitude"]))
    expected = -RI * np.outer(np.diff(u**2), dp)
    np.testing.assert_allclose(grid["area"], RI**2 * np.outer(np.diff(u), dp), rtol=2e-4)
    np.testing.assert_allclose(radial, expected, atol=2e-4 * np.max(abs(expected)))
    assert abs(radial.sum()) < 1e-14 * np.sum(abs(radial))


@pytest.mark.parametrize("n", [13, 37, 73])
def test_rim_current_in_bin(model, n):
    """A constant closed divergence returns in a line at each rim."""
    grid = footprint_grid(model, n, 12)
    sheets = []
    for g in model["legs"]:
        q = g["q"] if g["terminal"] is None else np.zeros_like(g["q"])
        sheets.append(g["foot"]["jump"][:, :, 0] * q[:, None] / RI)
    flux, _ = current_integrals(grid, sheets)
    u = np.sin(np.radians(grid["latitude"]))
    rim = np.sqrt(1 - RI / model["space"]["rm"])
    # In the closed band the northward contravariant flux
    # is sin(latitude)/rim. It drops to zero on both caps.
    north = np.where(abs(u) < rim, u / rim, 0.0)
    expected = -np.outer(np.diff(north), np.diff(np.radians(grid["longitude"])))
    np.testing.assert_allclose(flux, expected, atol=3e-14)
    assert (flux[:, 0] > 0).sum() == 2


@pytest.mark.parametrize("order", [1, 6, 7])
def test_longitude_divergence_and_stream(model, order):
    """Apply the other pair of edges and a curl with zero divergence."""
    grid = footprint_grid(model, 19, 13)
    phi = 2 * np.pi * np.arange(16) / 16
    azimuthal = []
    curl = []
    for g in model["legs"]:
        q = g["q"]
        p = order * np.tile(phi, len(q) // len(phi))
        weight = np.zeros_like(q) if g["terminal"] is None else np.ones_like(q)
        for dest, pair in [
            (azimuthal, np.column_stack((0 * q, np.sin(p)))),
            (curl, np.column_stack((order * q * (1 - q) * np.cos(p), -(1 - 2 * q) * np.sin(p)))),
        ]:
            dest.append((g["foot"]["jump"] @ pair[..., None])[..., 0] * weight[:, None] / RI)
    flux, _ = current_integrals(grid, azimuthal)
    np.testing.assert_allclose(
        flux.sum(axis=0), -2 * np.diff(np.sin(order * np.radians(grid["longitude"]))), atol=1e-12
    )
    zero, _ = current_integrals(grid, curl)
    assert np.max(abs(zero)) < 1e-13


def test_ideal_polarization_and_recut(dipole, model):
    """The Hall and wind signs give a perpendicular electric field."""
    grid = footprint_grid(model, 19, 12)
    x = solve(model, S)
    sheets = diagnose(model, x, S)["sheet"]
    for K, leg in zip(sheets, model["legs"], strict=True):
        f = leg["foot"]
        Et = (f["R"] @ K[..., None])[..., 0] - f["emf"] / RI
        Er = np.sum(K * f["radial"], axis=-1) + f["wind_radial"]
        E = np.column_stack((Er, Et))
        np.testing.assert_allclose(np.sum(E * f["field"], axis=1), 0.0, atol=2e-21)
    radial, polar = current_integrals(grid, sheets)
    assert np.linalg.norm(S * polar) > 1.0e-3 * np.linalg.norm(radial)
    fac = (radial - S * polar) / grid["normal_area"]
    other = assemble(dipole, cut=1.5 * RE, **SETTINGS, incoming=cap_signal)
    other_grid = footprint_grid(other, 19, 12)
    actual = field_aligned_current(other, other_grid, solve(other, S), S)
    np.testing.assert_allclose(actual, fac, atol=1.0e-10 * np.max(abs(fac)))


def test_reduced_map_time_derivative(model):
    """Preserve polarization, including the direct wind derivative."""
    grid = footprint_grid(model, 19, 12)
    rom = reduce_maps(model, grid, [S, 2 * S, 3 * S, 4 * S, 5 * S, 6 * S])
    a = response(rom, S)
    projected = (
        np.tensordot(a, rom["radial"] - S * rom["polar"], axes=1) - S * rom["wind_radial"]
    ) / rom["area"]
    fac = field_aligned_current(model, grid, solve(model, S), S)
    np.testing.assert_allclose(projected, fac, atol=1.0e-8 * np.max(abs(fac)))
    time = np.linspace(-1, 20, 169)
    v = history(rom, time)
    assert np.max(np.abs(v["radial"].sum(axis=(1, 2)))) < 1e-12 * np.max(abs(v["radial"]))
    assert np.all(np.isfinite(v["fac"]))
    assert np.max(abs(v["fac"][time < 0])) < 1e-5 * np.max(abs(v["fac"]))


def test_map_limits(model):
    """Keep the equator inside a cell and resolve output longitudes."""
    for bins in [(18, 12), (19, 17)]:
        with pytest.raises(ValueError, match="latitude"):
            footprint_grid(model, *bins)


def test_finite_exposure():
    """A linear ramp averages to its value at the mid-exposure time."""
    t = np.arange(-3, 10, 0.125)
    area = np.array([[1.0], [2.0], [4.0]])
    fac = (t[:, None, None] + 2) / area
    mean, width, end = exposure(fac, area, t)
    np.testing.assert_allclose(width[:, 0], [3, 7, 6])
    np.testing.assert_allclose(mean[:, :, 0], (end[:, None] + 1) * [2 / 3, 3 / 7, 2 / 6])
    with pytest.raises(ValueError, match="integer"):
        exposure(fac, area, t, duration=0.2)


def test_travel_coordinate_full_space(dipole):
    """Retaining every cell makes reparametrization immaterial."""
    settings = dict(rows=5, degree=2, radial=3, cells=7, order=7, incoming=cap_signal)
    before = assemble(dipole, **settings)
    after = assemble(dipole, travel_time=True, **settings)
    for a, b in zip(before["legs"], after["legs"], strict=True):
        np.testing.assert_array_equal(a["A"], b["A"])
        np.testing.assert_array_equal(a["L"], b["L"])
    np.testing.assert_array_equal(solve(before, S)["z"], solve(after, S)["z"])
