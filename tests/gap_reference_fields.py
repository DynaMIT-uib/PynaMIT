"""Test traced currents in dipole and octupole fields."""

import numpy as np
from kompe.constants import EARTH_RADIUS_M

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField, _dipole_frame

RI, BE = 6500e3, 3.0e-5  # ionospheric radius (m) and equatorial field (T)
TILT = 30.0  # degrees about the model x axis
OCTUPOLE = 0.10  # octupole relative to the dipole at the surface


class Octupole:
    """Add an axial octupole to a centered dipole."""

    def __init__(self, ratio=OCTUPOLE):
        self.base = MainField(kind="dipole", epoch=2020, B0=BE)
        self.ratio = ratio

    def __getattr__(self, name):
        """Delegate to the dipole."""
        return getattr(self.__dict__["base"], name)

    def _extra(self, radius, theta):
        """Return the octupole's (B_r, B_theta) in tesla.

        From the internal potential a (a/r)^4 g P_3(cos theta):
        B_r = 4 (a/r)^5 g P_3 and B_theta = -(a/r)^5 g dP_3/dtheta.
        """
        t = np.deg2rad(np.asarray(theta, dtype=float))
        c, s = np.cos(t), np.sin(t)
        scale = BE * self.ratio * (EARTH_RADIUS_M / np.asarray(radius, dtype=float)) ** 5
        return 2.0 * scale * (5 * c**3 - 3 * c), 1.5 * scale * (5 * c**2 - 1) * s

    def field_components(self, r, theta, phi):
        """Return the dipole's components plus the octupole's."""
        Br, Bt, Bp = self.base.field_components(r, theta, phi)
        extra = self._extra(r, theta)
        return Br + extra[0], Bt + extra[1], Bp

    def evaluate(self, grid, radius):
        """Return the field on a grid, dipole plus octupole."""
        B = np.array(self.base.evaluate(grid, radius), dtype=float)
        extra = self._extra(radius, grid.theta)
        return np.stack((B[0] + extra[0], B[1] + extra[1], B[2]))


def _rotation(tilt):
    """Return the rotation about x by ``tilt`` degrees (3, 3)."""
    c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _unit(theta, phi):
    """Return unit vectors (3, ...) at colatitudes, longitudes (deg)."""
    t, p = np.deg2rad(np.asarray(theta, dtype=float)), np.deg2rad(np.asarray(phi, dtype=float))
    return np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)))


class TiltedOctupole:
    """The deformed dipole rotated by ``_rotation(tilt)`` (model frame).

    ``labels`` is the frame (rows x, y, z) in which the traced field
    takes its longitude labels; it only sets the first guess of the
    footprints of given labels (``magnetic_to_geographic_coordinates``).
    None means the field's own centered-dipole (tilted) frame.
    """

    def __init__(self, tilt=TILT, labels=None):
        self.symmetric = Octupole()
        self.rotation = _rotation(tilt)
        self.axis = self.rotation[:, 2]
        self.labels = _dipole_frame(self) if labels is None else np.asarray(labels)

    def __getattr__(self, name):
        """Delegate to the untilted dipole (kind, frame conversions)."""
        return getattr(self.__dict__["symmetric"], name)

    def field_components(self, r, theta, phi):
        """Return (B_r, B_theta, B_phi) at model coordinates (deg)."""
        n = _unit(theta, phi)
        local = np.einsum("ji,j...->i...", self.rotation, n)
        t = np.arccos(np.clip(local[2], -1.0, 1.0))
        p = np.arctan2(local[1], local[0])
        Br, Bt, Bp = self.symmetric.field_components(r, np.rad2deg(t), np.rad2deg(p))
        st, ct, sp, cp = np.sin(t), np.cos(t), np.sin(p), np.cos(p)
        field = (
            np.asarray(Br) * local
            + np.asarray(Bt) * np.stack((ct * cp, ct * sp, -st))
            + np.asarray(Bp) * np.stack((-sp, cp, np.zeros_like(p)))
        )
        field = np.einsum("ij,j...->i...", self.rotation, field)
        t0 = np.deg2rad(np.asarray(theta, dtype=float))
        p0 = np.deg2rad(np.asarray(phi, dtype=float))
        theta_hat = np.stack((np.cos(t0) * np.cos(p0), np.cos(t0) * np.sin(p0), -np.sin(t0)))
        phi_hat = np.stack((-np.sin(p0), np.cos(p0), np.zeros_like(p0)))
        return (
            np.sum(field * n, axis=0),
            np.sum(field * theta_hat, axis=0),
            np.sum(field * phi_hat, axis=0),
        )

    def evaluate(self, grid, radius):
        """Return the field on a grid (3, points)."""
        return np.stack(self.field_components(radius, grid.theta, grid.phi))

    def apex_direction(self, longitude):
        """Return apex directions (3, n) of label longitudes (degrees).

        Apexes lie on the symmetric equator; the label longitude is
        their longitude in the label frame.
        """
        x, y, z = self.labels
        c, s = np.cos(np.deg2rad(longitude)), np.sin(np.deg2rad(longitude))
        w = -(c * (x @ self.axis) + s * (y @ self.axis)) / (z @ self.axis)
        v = c * x[:, None] + s * y[:, None] + w * z[:, None]
        return v / np.linalg.norm(v, axis=0)

    def magnetic_to_geographic_coordinates(self, latitude, longitude):
        """Return a first guess of GEO footprints of labels (deg)."""
        latitude = np.asarray(latitude, dtype=float)
        shape = np.broadcast(latitude, np.asarray(longitude)).shape
        latitude = np.broadcast_to(latitude, shape).ravel()
        longitude = np.broadcast_to(np.asarray(longitude, dtype=float), shape).ravel()
        e = self.apex_direction(longitude)
        lat = np.deg2rad(latitude)
        point = np.cos(lat) * e + np.sin(lat) * self.axis[:, None]
        mlat = np.rad2deg(np.arcsin(np.clip(point[2], -1.0, 1.0)))
        mlon = np.rad2deg(np.arctan2(point[1], point[0]))
        glat, glon = self.symmetric.model_to_geo_coordinates(mlat, mlon)
        return np.asarray(glat).reshape(shape), np.asarray(glon).reshape(shape)


def tilted_fields(tilt=TILT):
    """Return the traced field with untilted labels, and aligned."""
    untilted = _dipole_frame(MainField(kind="dipole", epoch=2020, B0=BE))
    misaligned = TracedMainField(TiltedOctupole(tilt, labels=untilted), RI, step=1e-2)
    misaligned.frame = untilted
    aligned = TracedMainField(TiltedOctupole(tilt), RI, step=1e-2)
    return misaligned, aligned
