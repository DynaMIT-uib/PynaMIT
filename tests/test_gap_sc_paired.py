"""Checks for a fixed incident wave and a common ground operator."""

import numpy as np
import pytest
from experiments.gap_native.sc_earth import PROFILES, RI, SPHERE, reflection
from experiments.gap_native.sc_ground import ground_rows
from experiments.gap_native.sc_load import static_return
from experiments.gap_native.sc_paired import (
    axial_primary,
    paired_sources,
    regular_field,
    station_response,
)
from experiments.gap_native.sc_return import radial_return
from kompe.constants import MU0


def test_exclude_shield():
    """Keep the external field when the total normal flux is zero."""
    d = 3 + 4j
    for irregular in (0, -d, 2j):
        np.testing.assert_allclose(regular_field(d + irregular, d - irregular / 2), d)


def test_same_incident_normalization():
    """Check both directions against an independent propagation."""
    s = 0.01 + 1j * np.linspace(0, 0.8, 37)
    r = np.linspace(9.6e6, 25e6, 40)
    c = np.geomspace(1e6, 6.0e5, len(r))
    g = reflection(s, 1, PROFILES["BC"])[:, 0]
    load = static_return(s, r[0], c[0], earth=g, conductance=5.0)
    out = paired_sources(s, r, c, load)
    _, down = radial_return(s, r, c, 1, load)
    np.testing.assert_allclose(out.coupled / out.unit, down[:, 0], rtol=1.0e-12)
    incident = np.cos(s)
    response = np.stack((load, 1 + load), axis=1)
    ground = out.ground(incident, response)
    np.testing.assert_allclose(ground["coupled"], response * (incident * down[:, 0])[:, None])
    _, wall = radial_return(s, r, c, 1, 1.0)
    np.testing.assert_allclose(out.locked, 4 * wall[:, 0] / 3, rtol=1.0e-12)
    # Re-express the same physical load with another wave impedance.
    ref = 2.7e6
    new = static_return(s, r[0], ref, earth=g, conductance=5.0)
    change = paired_sources(s, r, c, new, inner_speed=ref)
    np.testing.assert_allclose(change.coupled, out.coupled, rtol=1.0e-12)
    np.testing.assert_array_equal(change.locked, out.locked)
    # Re-reference the outer incident amplitude with B and E continuous.
    up, _ = radial_return(s, r, c, 1, load)
    at_top = up[:, -1]
    ext = paired_sources(s, r, c, load, outer_speed=ref)
    factor = (1 + at_top + (1 - at_top) * c[-1] / ref) / 2
    np.testing.assert_allclose(ext.coupled * factor, out.coupled, rtol=1.0e-12)


def test_null_intervention():
    """Identical loads must give identical ground forcing."""
    s = np.array([0.01, 0.01 + 0.2j])
    for value, name in [(1.0, "locked"), (0.0, "matched")]:
        src = paired_sources(s, [1.0, 2.0], [1.0, 2.0], np.full_like(s, value))
        np.testing.assert_allclose(src.coupled, getattr(src, name))


def test_earth_once():
    """Recover the applied dipole and include the induced field once."""
    coords = np.array([[10, 60], [50, 100], [500, 20]])
    regular, n = ground_rows(coords, degree=1, vertical=True)
    image, _ = ground_rows(coords, SPHERE, degree=1, vertical=True)
    g = np.array([0.0, 0.7 + 0.03j, 1.0])[:, None]
    applied = np.array([2.0, 1.0, -4.0])[None, :]
    total = -RI * 1e-9 / MU0 * applied * (1 + g * (SPHERE / RI) ** 3 / 2)
    primary = axial_primary(total, g)
    expected = (regular @ applied.T)[:, :, 0]
    actual = station_response(primary, g * np.ones_like(n), regular, image)
    for i, ratio in enumerate(g[:, 0]):
        np.testing.assert_allclose(
            actual[i], expected + ratio * ((image - regular) @ applied[0]), atol=1e-14
        )


@pytest.mark.parametrize("bad", [1.01, np.nan])
def test_bad_load(bad):
    """Reject active or undefined reflections."""
    with pytest.raises(ValueError):
        paired_sources([0.01], [1.0, 2.0], [1.0, 1.0], [bad])
