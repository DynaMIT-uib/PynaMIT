"""Area, flux and transit time of paired patches on a spherical cut."""

import numpy as np
import pytest
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import apex_surface
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.geomagnetism.open_flux import _apex_rim, _descend, open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_connector import dipole_arc_length
from pynamit.simulation.electrodynamics.gap_crossing_chart import (
    crossing_chart,
    crossing_edge,
    crossing_patch,
)
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

RI, RC, RM = 6500e3, 9750e3, 19500e3
SPEED = 1e6
PHI = np.arange(48) * 7.5
RIM = RM * (1 + 0.05 * np.cos(2 * np.radians(PHI)))


def _rim(field):
    flux = open_flux_per_longitude(field, RIM, PHI)
    return _apex_rim(field, RI, flux)


def test_nonuniform_last_apex_on_a_dipole():
    """Check each patch area and the tilt of the outer band edge."""
    field = MainField(B0=3e-5)
    chart = crossing_chart(field, RI, RC, _rim(field), 5.0, SPEED)
    np.testing.assert_allclose(dipole_arc_length(RC, chart["physical_tie"]), 5 * SPEED)
    t, w = _unit_gauss(28)
    for rho in (1.0, 1.3, RC / RI):
        limits = dict(
            closed=np.sqrt(1 - rho * RI / RC),
            tied=np.sqrt(1 - rho / chart["tie"]),
            band=np.sqrt(1 - rho * RI / RIM),
            cap=1.0,
        )
        lower = 0
        for region, upper in limits.items():
            if region == "closed" and rho == RC / RI:
                continue
            for side in (-1, 1):
                p = crossing_patch(chart, rho, side, region, t, w)
                area = p["area"].reshape(len(t), -1).sum(axis=0)
                expected = (upper - lower) * rho**2 * 2 * np.pi / len(PHI)
                np.testing.assert_allclose(area, expected, rtol=1e-12)
                # A gradient of a field-line label is perpendicular
                # to B everywhere, including at the footprint.
                g = p["grid"]
                B = np.array(field.field_components(rho * RI, g.theta, g.phi))
                B /= np.linalg.norm(B, axis=0)
                for label in (p["gp"], p["gq"]):
                    gradient = label / np.linalg.norm(label, axis=0)
                    np.testing.assert_allclose(np.sum(gradient * B, axis=0), 0, atol=2e-14)
                if region == "band":
                    # At fixed L the q-coordinate shifts in longitude.
                    a, b = chart["physical_tie"], chart["physical_o"]
                    slope = -0.1 * RM * np.sin(2 * np.radians(PHI)) * RC / (2 * b * RIM**2)
                    expected = -t[:, None] * slope / (b - a)
                    actual = p["gq"][2] / p["gp"][2]
                    np.testing.assert_allclose(actual, expected.ravel(), atol=1e-13, rtol=0)
            lower = upper


def test_transit_topology():
    """The last untied patch must disappear at all longitudes."""
    field = MainField(B0=3e-5)
    rim = _rim(field)
    bare = crossing_chart(field, RI, RC, rim, 0.0, None)
    np.testing.assert_array_equal(bare["tie"], RC / RI)
    for side in (-1, 1):
        np.testing.assert_allclose(crossing_edge(bare, side, "tie").theta, 90.0)
    last = dipole_arc_length(RC, bare["physical_o"]) / SPEED
    with pytest.raises(NotImplementedError, match="some apex longitudes"):
        crossing_chart(field, RI, RC, rim, last.mean(), SPEED, chart=bare)
    tied = crossing_chart(field, RI, RC, rim, 2 * last.max(), SPEED, chart=bare)
    assert tied["tau_o"] == tied["tau_tie"]
    np.testing.assert_allclose(tied["tie"], RIM / RI, rtol=1e-13)
    with pytest.raises(ValueError, match="below every"):
        crossing_chart(field, RI, RM, rim, 0.0, None)


def test_igrf_contour_and_flux():
    """Check the chart against direct tracing in the 2020 field."""
    model = MainField(kind="igrf", epoch=2020, ionosphere_height_km=(RI - EARTH_RADIUS_M) / 1e3)
    field = IGRFTraceField(model, RI)
    chart = crossing_chart(field, RI, RC, _rim(field), 5.0, SPEED)
    assert np.ptp(chart["physical_tie"]) > 0.01
    # The interpolated legs have a shared endpoint on every
    # spherical layer and meet exactly on B_r=0 at the cut.
    rho = np.broadcast_to(np.array([1.0, 1.3, RC / RI])[:, None], (3, len(PHI)))
    fold = [_direction(chart, s, rho, np.zeros_like(rho))[0] for s in (-1, 1)]
    np.testing.assert_allclose(*fold, atol=2e-15, rtol=0)
    exact, _ = apex_surface(field, np.full_like(PHI, RC), PHI)
    np.testing.assert_allclose(fold[0][-1], exact / RC, atol=2e-15, rtol=0)
    apex, _ = apex_surface(field, RI * chart["tie"], PHI)
    length = 0.0
    for side in (-1, 1):
        point, ds = _descend(
            field, apex, np.full_like(PHI, RC), np.full_like(PHI, side), return_length=True
        )
        length += ds
        edge = crossing_edge(chart, side, "tie")
        a, b = np.radians(edge.theta), np.radians(edge.phi)
        position = RC * np.column_stack((np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)))
        assert np.max(np.linalg.norm(point - position, axis=1)) / RC < 2e-7
    np.testing.assert_allclose(length / SPEED, 5.0, atol=2e-9, rtol=0)

    # Integrate the actual Br on both traced legs independently.
    # The magnetic flux through every tube must cancel.
    t, w = _unit_gauss(28)
    for rho in (1.0, RC / RI):
        area = 0.0
        for region in ("closed", "tied", "band", "cap"):
            if rho == RC / RI and region == "closed":
                continue
            flux = []
            for side in (-1, 1):
                p = crossing_patch(chart, rho, side, region, t, w)
                grid = p["grid"]
                Br = field.field_components(rho * RI, grid.theta, grid.phi)[0]
                flux.append((Br * p["area"]).reshape(len(t), -1).sum(axis=0))
                area += p["area"].sum()
            mismatch = np.max(abs(flux[0] + flux[1])) / np.max(abs(flux[0]))
            assert mismatch < (1e-4 if rho == 1.0 else 1e-6)
        assert area == pytest.approx(4 * np.pi * rho**2, rel=1e-6 if rho == 1.0 else 1e-8)
