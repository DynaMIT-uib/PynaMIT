"""Independent closed-tube current and spectral selection identities."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_boundary_field import (
    endpoint_sheet_current,
    prepare_endpoint_geometry,
)
from scripts.tools.check_igrf_closed_space import added_closed_indices
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("longitude_degree", [1, 3, 4, 8])
def test_matched_selection_keeps_caps_sheets_and_liftings(longitude_degree):
    """Every retained current mode has its matching potential column."""
    driver = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py"
    )
    select = runpy.run_path(str(driver))["source_indices"]
    v = np.array([0.12, 2.53, 5.39])
    regions = [("closed", [1.08, 1.21, 1.47])] + [
        (region, [1.51, 1.71, 2.43]) for region in ("cap", "cap", "sheet", "sheet")
    ]
    profiles = [
        np.concatenate(
            [source_profile(r, np.array(u), v, 3, m, cap_profile="grazing") for r, u in regions],
            axis=-1,
        )
        for m in (longitude_degree, 8)
    ]
    raw, potential = select(3, 3, longitude_degree=longitude_degree, maximum_longitude=8)
    np.testing.assert_array_equal(profiles[1][:, raw], profiles[0])
    np.testing.assert_array_equal(
        profiles[1][:, 4 * 17 :][:, potential], profiles[0][:, 4 * (2 * longitude_degree + 1) :]
    )


@pytest.mark.parametrize("order", [3, 4, 6, 8])
@pytest.mark.parametrize("radial_degree", [3, 6])
def test_longitude_enrichment_retains_exactly_the_missing_modes(order, radial_degree):
    """Enrichment must be disjoint from and complete beside the base."""
    u, v = np.array([1.08, 1.21, 1.47]), np.array([0.12, 2.53, 5.39])
    full = source_profile("closed", u, v, radial_degree, 8)
    reference = source_profile("closed", u, v, radial_degree, order)
    selected = added_closed_indices(radial_degree, order, 8, above_order=3)
    reference_indices = added_closed_indices(radial_degree, order, order, above_order=3)
    np.testing.assert_array_equal(full[:, selected], reference[:, reference_indices])
    base_indices = np.concatenate([p * 17 + np.arange(7) for p in range(4)])
    assert len(np.intersect1d(selected, base_indices)) == 0
    assert len(np.union1d(selected, base_indices)) == (radial_degree + 1) * (2 * order + 1)


def test_closed_endpoint_current_matches_analytic_dipole_load():
    """Constant alpha gives Ktheta=(mu^2-mub^2)/(a^2 sin(theta)).

    This follows by integrating div_S K=-2 cos(theta)/a^3 over
    the closed band. K is zero on the caps; no magnetic inverse or
    ribbon mapping enters this independent reference.
    """
    geometry = prepare_endpoint_geometry(dipole, INNER, "closed", degree=20, longitudes=4)
    mub = np.sqrt(1 - INNER / OUTER)
    for mu in (0.17, 0.41, 0.73):
        st, v = np.sqrt(1 - mu**2), 0.73
        point = INNER * np.array([st * np.cos(v), st * np.sin(v), mu])
        theta_direction = np.array([mu * np.cos(v), mu * np.sin(v), -st])
        u = INNER / st**2
        angle = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER))) if u < OUTER else np.pi / 2
        K = endpoint_sheet_current(
            geometry,
            point,
            angle=angle,
            longitude=v,
            order=24,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="bounded",
        ).sum(axis=1)[:, 0]
        expected = (mu**2 - mub**2) / (INNER**2 * st) if mu < mub else 0
        np.testing.assert_allclose(K, expected * theta_direction, atol=2e-8, rtol=2e-7)
