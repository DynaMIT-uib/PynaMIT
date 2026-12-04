"""Magnetic flux through finite-width bundles of closed IGRF ribbons.

Average equal oriented circuits over apex radius u and apex longitude v.
Each circuit spans a fixed longitude interval. Both electric arcs lie
on the ionosphere. Width changes the observation, not the field.
Lengths are in units of the benchmark Earth radius.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from experiments.igrf.surface_scalar import fourier
from scipy.special import betainc, roots_legendre
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_faraday import INNER, OUTER, surface_coordinates, tube_jacobian


def _gauss(lo, hi, order):
    x, w = roots_legendre(order)
    return (lo + hi + (hi - lo) * x) / 2, (hi - lo) * w / 2


def _density(t):
    """Unit-integral profile with two zero derivatives at each end."""
    return 35 / 32 * np.maximum(1 - t**2, 0) ** 3


def _arc_fraction(t0, t1):
    """Fraction of translated arcs covering a specified longitude."""
    return betainc(4, 4, np.clip((t0 + 1) / 2, 0, 1)) - betainc(4, 4, np.clip((t1 + 1) / 2, 0, 1))


@dataclass(frozen=True)
class ClosedRibbonBundle:
    """Closed loops averaged in apex radius and longitude."""

    apex: float
    longitude: float
    span: float
    du: float  # compact support half-width in apex radius
    dv: float  # compact support half-width in apex longitude, radians

    @classmethod
    def at_footprint(cls, geometry, apex, longitude, span, *, fwhm_km, earth_radius_km):
        """Set across-arc and along-arc FWHM at the leg-zero footprint.

        The weights follow field lines. The conjugate footprint can
        have different widths.
        Never truncate a requested closed bundle against the separator.
        """
        _, xu, xv = surface_coordinates(geometry, 0, apex, longitude)
        along = np.linalg.norm(xv)
        across = np.linalg.norm(np.cross(xu, xv)) / along
        halfmax = np.sqrt(1 - 2 ** (-1 / 3))
        scale = fwhm_km / (2 * halfmax * earth_radius_km)
        du, dv = scale / across, scale / along
        if fwhm_km < 0 or span <= 0 or not INNER < apex - du <= apex + du < OUTER:
            raise ValueError("The complete observation must fit on closed field lines.")
        return cls(apex, longitude, span, du, dv)

    def longitude_rule(self, order):
        """Integrate averaged arcs and their oriented endpoints.

        An arc covers v if its center is within half a span of v.
        Its weight is a difference of cumulative densities; its
        derivative gives the signed density of the two field-line legs.
        This integrates the center longitude analytically.
        """
        lo, hi = self.longitude + np.array([-0.5, 0.5]) * self.span
        if self.dv == 0:
            v, w = _gauss(lo, hi, order)
            return (v, w, None), (np.array([lo, hi]), np.array([1.0, -1.0]), None)
        edges = np.unique([lo - self.dv, lo + self.dv, hi - self.dv, hi + self.dv])
        panels = [_gauss(a, b, order) for a, b in pairwise(edges)]
        v, w = map(np.concatenate, zip(*panels, strict=True))
        t0, t1 = (v - lo) / self.dv, (v - hi) / self.dv
        arc = _arc_fraction(t0, t1)
        ends = (_density(t0) - _density(t1)) / self.dv
        return (v, w * arc, w), (v, w * ends, w)

    def boundary_arcs(self, geometry, order, *, apex_breaks=()):
        """Lower-sphere points, oriented dl and solid-angle weights.

        Split at the supplied field's apex-coordinate knots when
        integrating a piecewise-polynomial trace.
        """
        (v, wv, dv), _ = self.longitude_rule(order)
        if self.du:
            lo, hi = self.apex - self.du, self.apex + self.du
            knots = np.asarray(apex_breaks)
            edges = np.unique(np.r_[lo, knots[(lo < knots) & (knots < hi)], hi])
            u, du = map(
                np.concatenate,
                zip(*(_gauss(a, b, order) for a, b in pairwise(edges)), strict=True),
            )
            wu = du * _density((u - self.apex) / self.du) / self.du
        else:
            u, wu = np.array([self.apex]), np.ones(1)
        weights = np.outer(wu, wv).ravel()
        for leg, sign in ((0, -1), (1, 1)):
            tab, xu, xv = surface_coordinates(geometry, leg, u[:, None], v[None, :])
            omega = None
            if self.du and self.dv:
                omega = (
                    np.outer(du, dv).ravel() * np.linalg.norm(np.cross(xu, xv), axis=1) / INNER**2
                )
            yield tab, sign * weights[:, None] * xv, omega

    def _arc_weight(self, longitude):
        """Fraction of translated arcs crossing a periodic longitude."""
        if min(self.du, self.dv) <= 0 or self.span / 2 + self.dv >= np.pi:
            raise ValueError("A footprint density needs a compact finite-width arc.")
        delta = (np.asarray(longitude) - self.longitude + np.pi) % (2 * np.pi) - np.pi
        return _arc_fraction((delta + self.span / 2) / self.dv, (delta - self.span / 2) / self.dv)

    def lower_radial_current(self, apex_bounds, longitude_bounds, *, leg):
        """Outward FAC through a footprint rectangle, per unit current.

        The signed field-line ends have density equal to the longitude
        derivative of the arc weight. Integrate it in label space; no
        surface-edge current or sampled divergence enters this check.
        """
        h0, h1 = self._arc_weight(longitude_bounds)
        t0, t1 = (np.asarray(apex_bounds) - self.apex) / self.du
        return (1 - 2 * leg) * _arc_fraction(t1, t0) * (h1 - h0)

    def shell_source_load(self, form, radius, *, meridian_order, longitude_order):
        """Pair the two signed FAC crossings with a shell scalar.

        This is both the radial-current source of the shell Poisson
        problem and the circulation functional for its toroidal flux.
        Use the actual spline knots. A thin test circuit samples its
        apex directly; a finite-width current integrates its density.
        """
        load = np.zeros(form.shape)
        lo, hi = max(self.apex - self.du, radius), self.apex + self.du
        if hi <= radius:  # This circuit does not reach the sphere.
            return load
        _, (v, weights, _) = self.longitude_rule(longitude_order)
        longitude = weights @ fourier(v, (form.shape[1] - 1) // 2)[0]
        u = np.array([lo, hi])
        q0, q1 = np.sqrt(OUTER * (u - radius) / (u * (OUTER - radius)))
        for leg, sign in enumerate((1, -1)):
            k = form.charts.index(("closed", leg))
            spline = form.bases[k]
            if self.du:
                edges = np.unique(np.r_[q0, spline.t[(spline.t > q0) & (spline.t < q1)], q1])
                q, w = map(
                    np.concatenate,
                    zip(*(_gauss(a, b, meridian_order) for a, b in pairwise(edges)), strict=True),
                )
                denominator = OUTER - (OUTER - radius) * q**2
                apex = radius * OUTER / denominator
                du = 2 * radius * OUTER * (OUTER - radius) * q / denominator**2
                meridian = (w * du * _density((apex - self.apex) / self.du) / self.du) @ spline(q)
            else:
                meridian = spline(q1)
            i = np.arange(form.local_count)
            indices = k * (len(i) - 1) + (i[::-1] if k < len(form.charts) // 2 else i)
            load[indices] += sign * np.outer(meridian, longitude)
        return load

    def lower_current(self, table):
        """Physical return current per unit length, not a line weight.

        K dS equals the oriented arc measure on each closed leg. The
        surface metric turns the transported label density into K.
        This compact single-turn representation is for finite widths.
        """
        current = np.zeros_like(table["points"])
        closed = table["region"] == 0
        angle, lon = table["labels"][closed, :2].T
        u = INNER + (OUTER - INNER) * np.sin(angle) ** 2
        ja, jv = np.moveaxis(table["surface_jacobian"][closed], 1, 0)
        du_da = (OUTER - INNER) * np.sin(2 * angle)
        density = _density((u - self.apex) / self.du) * self._arc_weight(lon) / self.du
        keep = density != 0
        area = np.linalg.norm(np.cross(ja[keep], jv[keep]), axis=1)
        sign = 2 * table["leg"][closed][keep] - 1
        current[np.flatnonzero(closed)[keep]] = (sign * du_da[keep] * density[keep] / area)[
            :, None
        ] * jv[keep]
        return current

    def shell_crossings(self, geometry, radius, order):
        """Oriented dx/dr weights along the curved lines on a shell.

        At a turning line u=r use s=sqrt(u-r). Its Jacobian cancels the
        inverse square root in dx/dr. No point is moved and no part of a
        ribbon outside its apex is included.
        """
        if radius >= self.apex + self.du:
            return
        _, (v, wv, dv) = self.longitude_rule(order)
        if self.du:
            lo = np.sqrt(max(self.apex - self.du - radius, 0))
            hi = np.sqrt(self.apex + self.du - radius)
            s, ds = _gauss(lo, hi, order)
            u, du = radius + s * s, 2 * s * ds
            wu = du * _density((u - self.apex) / self.du) / self.du
        else:
            u = np.array([self.apex])
            wu, s = np.ones(1), np.sqrt(u - radius)
        frac = s / np.sqrt(u - INNER)
        angle = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
        labels = np.stack(
            np.broadcast_arrays(angle[:, None], v[None, :], frac[:, None]), axis=-1
        ).reshape(-1, 3)
        x, jac = tube_jacobian(geometry["closed"], labels)
        drdf = np.repeat(-2 * s * np.sqrt(u - INNER), len(v))
        weights = np.outer(wu, wv).ravel()
        for leg, sign in ((0, 1), (1, -1)):
            xr = jac[:, 2, leg] / drdf[:, None]
            omega = None
            if self.du and self.dv:
                da_du = 1 / (2 * np.sqrt((u - INNER) * (OUTER - u)))
                df_du = (radius - INNER) / (2 * frac * (u - INNER) ** 2)
                xu = (
                    jac[:, 0, leg] * np.repeat(da_du, len(v))[:, None]
                    + jac[:, 2, leg] * np.repeat(df_du, len(v))[:, None]
                )
                omega = (
                    np.outer(du, dv).ravel()
                    * np.linalg.norm(np.cross(xu, jac[:, 1, leg]), axis=1)
                    / radius**2
                )
            yield x[:, leg], sign * weights[:, None] * xr, omega


def bundle_radii(bundles, order):
    """Split the shell rule at each support edge and sharp apex."""
    edges = np.unique([INNER, *(u for b in bundles for u in (b.apex - b.du, b.apex + b.du))])
    blocks = []
    for lo, hi in pairwise(edges):
        s, w = _gauss(0, np.sqrt(hi - lo), order)
        blocks.append((hi - s * s, 2 * s * w))
    return tuple(map(np.concatenate, zip(*blocks, strict=True)))


def perimeter_harmonics(points, line, solid_angle, basis):
    """Pair physical dl with Y*n, grad Y and n x grad Y.

    For an angularly distributed circuit also measure the squared L2
    norm of its radial and tangential densities per unit solid angle,
    independently of the harmonic projection. A sharp wire has no such
    L2 density; its angular tail must not be bounded this way.
    """
    normal = points / np.linalg.norm(points, axis=1)[:, None]
    radial = np.einsum("pc,pc->p", normal, line)
    tangential = line - radial[:, None] * normal
    Y = source_pairings(points, basis, radial[:, None], method="ducc")[:, 0]
    G = source_pairings(points, basis, tangential[..., None], vector=True, method="ducc")[..., 0]
    power = (
        None
        if solid_angle is None
        else np.array(
            [np.sum(radial**2 / solid_angle), np.sum(tangential**2 / solid_angle[:, None])]
        )
    )
    return np.vstack((Y, G)), power
