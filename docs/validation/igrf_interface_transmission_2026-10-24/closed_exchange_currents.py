"""Bounded conjugate FAC pairs on a full circle of closed tubes.

A longitude return I^v=A(u)G(v) carries FAC A(u)G'(v) on one leg and
its negative on the other. Choose centres on the full longitude circle
without using any electric field. A=w transfers current in longitude;
A=U_i-w only redistributes it in apex height. Their sum is a compact
current pair U_i G' on the actual closed IGRF tubes. None meets the
upper boundary or introduces a separating sheet.
"""

import numpy as np
from experiments.igrf.closed_tube_currents import (
    _longitude_density,
    _meridian_source_integrals,
    closed_shell_source_moments,
)
from localized_cap_currents import cell_fourier_moments
from regular_cap_weak_faraday import closed_meridian_rule
from scipy.interpolate import BSpline
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import _density


class ClosedExchangeCurrents:
    """Four apex profiles for each bounded longitude return."""

    def __init__(self, sectors=16):
        self.half_width = np.pi / sectors
        self.centres = 2 * self.half_width * np.arange(sectors)
        self.radial_knots = np.linspace(INNER, OUTER, 9)
        self.apex_centres = np.array([2, 4, 6])
        self.spline = BSpline.basis_element(np.arange(-2, 3), extrapolate=False)
        self.labels = np.array([(i, j) for i in (0, *self.apex_centres) for j in range(sectors)])

    def apex_profiles(self, apex):
        """Unit-integral w and three exactly zero-integral U_i-w."""
        du = self.radial_knots[1] - INNER
        t = (np.asarray(apex)[..., None] - INNER) / du - self.apex_centres
        U = np.zeros_like(t)
        inside = abs(t) < 2
        U[inside] = self.spline(t[inside]) / du
        w = _longitude_density(np.asarray(apex))[..., None]
        return np.concatenate((w, U - w), axis=-1)

    @staticmethod
    def _slope(y):
        return -(105 / 16) * y * np.maximum(1 - y**2, 0) ** 2

    def transport(self, apex, longitude):
        """Evaluate the longitude sheet return and its FAC per du dv."""
        u, v = np.broadcast_arrays(apex, longitude)
        y = ((v[..., None] - self.centres + np.pi) % (2 * np.pi) - np.pi) / self.half_width
        a = self.apex_profiles(u)[..., :, None]
        return tuple(
            (a * f[..., None, :]).reshape(*u.shape, -1)
            for f in (_density(y), self._slope(y) / self.half_width)
        )

    def shell_load(self, form, radius, order):
        """Project the FAC onto shell tests, exactly in longitude."""
        m = np.arange(1, (form.shape[1] - 1) // 2 + 1)
        G = self.half_width * cell_fourier_moments(self.centres, self.half_width, m[-1], 0)[..., 0]
        # By parts, <cos(mv),G'>=m <sin(mv),G>; sine has a minus sign.
        angular = np.column_stack((G[:, 0] * 0, m * G[:, 1 + len(m) :], -m * G[:, 1 : 1 + len(m)]))
        radial = _meridian_source_integrals(
            form, radius, self.apex_profiles, order, self.radial_knots
        )
        return (radial[:, None, :, None] * angular.T[None, :, None, :]).reshape(*form.shape, -1)

    def sector_rule(self, radius, meridian_order, sector_order, *, turn_panels=1):
        """Return both angles, weights and signed FAC density."""
        beta, bw = closed_meridian_rule(radius, meridian_order, turn_panels=turn_panels)
        y, yw = roots_legendre(sector_order)
        b = np.repeat(beta, len(y))
        dv = np.tile(self.half_width * y, len(beta))
        weight = (bw[:, None] * (self.half_width * yw)).ravel()
        slope = np.tile(self._slope(y) / self.half_width, len(beta))
        d = np.sqrt(OUTER - radius)
        # Only this cell's four profiles carry current at its nodes.
        density = self.apex_profiles(radius + (d * np.sin(b)) ** 2) * slope[:, None]
        return b, dv, weight, density

    def shell_moments(
        self, geo, h, radius, meridian_order, sector_order, components, *, turn_panels=1
    ):
        """Integrate geographic SH sources over both tilted legs."""
        b, dv, weight, density = self.sector_rule(
            radius, meridian_order, sector_order, turn_panels=turn_panels
        )
        d = np.sqrt(OUTER - radius)
        jr, df = [], []
        for centre in self.centres:
            a, c = closed_shell_source_moments(
                geo,
                h,
                lambda u, v: (None, density),
                d,
                b,
                centre + dv,
                weight,
                components=components,
            )
            if a is not None:
                jr.append(a)
            if c is not None:
                df.append(c)
        # Profile first, then longitude, as in the native shell load.
        return tuple(
            np.stack(s, axis=-1).reshape(h.coefficient_count, -1) if s else None for s in (jr, df)
        )

    def flux_work(self, geo, h, radius, T, P, meridian_order, sector_order, *, turn_panels=1):
        """Integrate the geographic flux tests on both current legs.

        T and P multiply j_r and j_DF, not sqrt(R-r) times j_DF.
        Synthesize each test once, then integrate every apex profile.
        Omit T or P for a single-component flux measurement.
        """
        b, dv, weight, density = self.sector_rule(
            radius, meridian_order, sector_order, turn_panels=turn_panels
        )
        v = (self.centres[:, None] + dv).ravel()
        field = closed_test_density(geo, h, radius, np.tile(b, len(self.centres)), v, T, P)
        fields = field.shape[-1]
        work = field.reshape(len(self.centres), len(b), fields)
        return np.einsum("cbf,ba->fac", work, weight[:, None] * density, optimize=True).reshape(
            fields, -1
        )


def closed_test_density(geo, h, radius, b, longitude, T, P):
    """Pair geographic test fields with unit FAC per turning angle."""
    d = np.sqrt(OUTER - radius)
    apex = radius + (d * np.sin(b)) ** 2
    angle = np.arctan2(np.sqrt(apex - INNER), d * np.cos(b))
    fraction = d * np.sin(b) / np.sqrt(apex - INNER)
    x, jac = tube_jacobian(geo["closed"], np.column_stack((angle, longitude, fraction)))
    ell = np.asarray(h.n)
    area = radius**2 * 4 * np.pi / (2 * ell + 1)
    # du/d(beta) for radial flux; divide by dr/d(fraction) to
    # pair the horizontal current with its Cartesian line tangent.
    du = 2 * d**2 * np.sin(b) * np.cos(b)
    line = -d * np.cos(b) / np.sqrt(apex - INNER)
    work = np.zeros((len(b), T.shape[-1] if T is not None else P.shape[-1]))
    for leg, sign in ((0, 1), (1, -1)):
        if T is not None:
            test = source_synthesis(x[:, leg], h, T / area[:, None], method="ducc")
            work += sign * du[:, None] * test
        if P is not None:
            df = P / (area * ell * (ell + 1))[:, None]
            tangent = source_synthesis(
                x[:, leg], h, np.stack((np.zeros_like(df), df)), vector=True, method="ducc"
            )
            work += sign * line[:, None] * np.einsum("pc,pcf->pf", jac[:, 2, leg], tangent)
    return work
