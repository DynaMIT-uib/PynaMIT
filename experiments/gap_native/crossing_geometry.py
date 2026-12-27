"""Trace the two ends of exterior arcs on a spherical IGRF cut.

Run with python -m experiments.gap_native.crossing_geometry.
Use the 2020 internal field only. A constant apex radius defines the
OCB. The uniform speed is a test assumption. All physical latitudes
here refer to the centered-dipole frame, not apex labels.
"""

import numpy as np
from kompe.constants import EARTH_RADIUS_M

from experiments.gap_native.apex_shells import _grid
from experiments.gap_native.fixed_igrf import FixedIGRF
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField, apex_latitude, apex_surface
from pynamit.geomagnetism.open_flux import _descend
from pynamit.simulation.electrodynamics.gap_connector import connector_limit
from pynamit.simulation.electrodynamics.gap_grazing import oblique_grazing_curve

RI = 6500e3
RC = 1.5 * EARTH_RADIUS_M
RM = RI / np.cos(np.deg2rad(70.0)) ** 2
SPEED = 1e6
TAU_O = np.sqrt(1 - RC / RM)


def crossings(field, longitude, tau):
    """Get south and north positions (m) and total flight times (s).

    Here tau = sqrt(1 - r_c / L) labels the physical apex radius L.
    It need not equal the crossing latitude sine in IGRF.
    """
    apex, _ = apex_surface(field, RC / (1 - tau**2), longitude)
    side = np.repeat([-1.0, 1.0], len(longitude))
    positions, lengths = _descend(
        field, np.tile(apex, (2, 1)), np.full_like(side, RC), side, return_length=True
    )
    return positions.reshape(2, -1, 3), lengths.reshape(2, -1).sum(axis=0) / SPEED


def tie_boundary(field, longitude, interval):
    """Solve T(tau, longitude) = interval along each paired arc."""
    initial = connector_limit(RC, TAU_O, interval, SPEED)
    tau = np.full(len(longitude), initial)
    _, trial = crossings(field, longitude, tau)
    # Start with dT/dtau from the analytic dipole, then use secants.
    slope = 2 * (RC / SPEED * np.sqrt(1 + 3 * tau**2) + tau * interval) / (1 - tau**2)
    error = trial - interval
    for _ in range(12):
        step = -error / slope
        tau += step
        if not np.all((0 < tau) & (tau < TAU_O)):
            raise ValueError("The tie boundary must lie inside the band.")
        position, travel = crossings(field, longitude, tau)
        residual = travel - interval
        if np.max(abs(residual)) < 1e-9:
            return tau, position, trial
        np.divide(residual - error, step, out=slope, where=abs(residual) >= 1e-9)
        error = residual
    raise ArithmeticError("Failed to resolve the transit-time contour.")


def contour(field, position):
    """Give dipole latitude and angular departure from a fitted circle.

    Fit the small circle's plane by least squares in 3D. A tilted
    circle has zero residual, even if its latitude varies.
    """
    unit = position @ field.frame.T / RC
    center = unit.mean(axis=0)
    normal = np.linalg.svd(unit - center, full_matrices=False)[2][-1]
    if normal[2] < 0:
        normal = -normal
    residual = np.arcsin(unit @ normal) - np.arcsin(center @ normal)
    return np.degrees(np.arcsin(unit[:, 2])), np.degrees(residual)


def measure(field, count):
    """Resolve the OCB, fold and two fixed transit-time contours."""
    longitude = np.arange(count) * (360.0 / count)
    fold, _ = apex_surface(field, RC, longitude)
    curve = oblique_grazing_curve(field, dict(radius=RC, sheet_grid=_grid(np.tile(fold, (2, 1)))))
    ocb, time = crossings(field, longitude, TAU_O)
    result = {"fold_obliquity_deg": curve["angle"], "ocb_flight_s": time}
    local = ocb @ field.frame.T
    south, north = np.degrees(np.arctan2(local[..., 1], local[..., 0]))
    result["ocb_longitude_n_minus_s_deg"] = (north - south + 180) % 360 - 180
    contours = {"fold": fold, "ocb_s": ocb[0], "ocb_n": ocb[1]}
    for seconds in (5, 10):
        tau, position, trial = tie_boundary(field, longitude, seconds)
        radius = RC / (1 - tau**2)
        result[f"{seconds}s_at_dipole_limit_s"] = trial
        result[f"{seconds}s_tau"] = tau
        result[f"{seconds}s_apex_km"] = radius / 1e3
        result[f"{seconds}s_apex_label_deg"] = apex_latitude(field, radius, RI)
        contours[f"{seconds}s_s"], contours[f"{seconds}s_n"] = position
    for name, xyz in contours.items():
        latitude, residual = contour(field, xyz)
        result[name + "_latitude_deg"] = latitude
        result[name + "_circle_residual_deg"] = residual
    return result


def main():
    """Compare traced geometry with a dipole and repeat at half step."""
    print("RI, rc, RM [km]", np.array([RI, RC, RM]) / 1e3)
    dipole = TracedMainField(MainField(kind="dipole", epoch=2020), RI, step=0.01)
    for seconds in (5, 10):
        tau = connector_limit(RC, TAU_O, seconds, SPEED)
        points, time = crossings(dipole, np.arange(8) * 45.0, tau)
        np.testing.assert_allclose(time, seconds, rtol=0, atol=1e-6)
        np.testing.assert_allclose(points[1, :, 2] / RC, tau, rtol=0, atol=1e-7)
        print(f"{seconds}s dipole tau {tau:.8f}, apex {RC / (1 - tau**2) / 1e3:.4f} km")
    height = (RI - EARTH_RADIUS_M) / 1e3
    field = FixedIGRF(height)
    reference = MainField(kind="igrf", epoch=2020, ionosphere_height_km=height)
    sample = np.arange(24)
    args = np.geomspace(RC, RM, 24), 15 + sample * 6, sample * 75 % 360
    np.testing.assert_allclose(
        field.field_components(*args), reference.field_components(*args), rtol=1e-11, atol=1e-19
    )
    coarse = measure(TracedMainField(field, RI, step=0.02), 180)
    fine = measure(TracedMainField(field, RI, step=0.01), 360)
    print("2020 IGRF, 360 apex longitudes. Min, max, max change at common longitudes")
    for key, values in fine.items():
        change = np.max(abs(values[::2] - coarse[key]))
        print(f"{key:30s} {values.min():14.8f} {values.max():14.8f} {change:10.2e}")


if __name__ == "__main__":
    main()
