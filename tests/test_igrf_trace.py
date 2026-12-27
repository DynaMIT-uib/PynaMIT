"""Parity of streamed geocentric IGRF synthesis and ppigrf."""

import numpy as np
import pytest
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.geomagnetism.main_field import MainField

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("epoch", [1965.0, 1997.4, 2020.0, 2022.7])
def test_fixed_epoch_synthesis(epoch):
    """Check every component across multiple radii and table epochs."""
    field = MainField(kind="igrf", epoch=epoch, ionosphere_height_km=110)
    ri = EARTH_RADIUS_M + 110e3
    traced = IGRFTraceField(field, ri)
    # Include both near-pole limits and distant apex positions.
    r = np.geomspace(ri, 1000 * ri, 61)
    theta = np.linspace(0.001, 179.999, 39)[:, None]
    phi = np.linspace(-174.51, 188, 61)
    reference = np.array(field.field_components(r, theta, phi))
    actual = np.array(traced.field_components(r, theta, phi))
    error = np.linalg.norm(actual - reference, axis=0) / np.linalg.norm(reference, axis=0)
    assert error.max() < 1e-13
    # Evaluate the finite east limit where 1/sin(theta) is singular.
    for pole in (0.0, 180.0):
        at_pole = traced.field_components(ri, pole, 90.0)
        nearby = traced.field_components(ri, pole + (1e-10 if pole == 0 else -1e-10), 90.0)
        np.testing.assert_allclose(at_pole, nearby, atol=1e-15, rtol=0)
