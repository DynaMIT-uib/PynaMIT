"""Finite-width observations of flux through closed IGRF field-line ribbons.

Average equal oriented circuits over apex radius u and apex longitude v.
Each circuit spans a fixed longitude interval and both transverse electric
arcs lie on the ionosphere. Width changes what is measured, not the field.
Lengths in the traced geometry are in units of the benchmark Earth radius.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import betainc, roots_legendre

from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_faraday import INNER, OUTER, surface_coordinates, tube_jacobian


def _gauss(lo, hi, order):
    x, w = roots_legendre(order)
    return (lo + hi + (hi - lo) * x) / 2, (hi - lo) * w / 2


def _density(t):
    """Unit-integral compact profile; value, slope and curvature vanish at its ends."""
    return 35 / 32 * np.maximum(1 - t**2, 0) ** 3


@dataclass(frozen=True)
class ClosedRibbonBundle:
    apex: float
    longitude: float
    span: float
    du: float  # compact support half-width in apex radius
    dv: float  # compact support half-width in apex longitude, radians

    @classmethod
    def at_footprint(cls, geometry, apex, longitude, span, *, fwhm_km, earth_radius_km):
        """Specify the local cross-arc and along-arc FWHM on lower leg zero.

        This defines an observation in transported labels, not an isotropic
        kernel on both spheres. Other footprints can have different widths.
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
        """Quadrature for averaged arcs and their oriented endpoint densities.

        An arc contributes wherever its center is within half a span of v.
        Its weight is a difference of two cumulative densities. Its derivative
        is the signed density of the two field-line legs. Integrating the
        center analytically leaves one longitude, not two nested quadratures.
        """
        lo, hi = self.longitude + np.array([-0.5, 0.5]) * self.span
        if self.dv == 0:
            v, w = _gauss(lo, hi, order)
            return (v, w, None), (np.array([lo, hi]), np.array([1.0, -1.0]), None)
        edges = np.unique([lo - self.dv, lo + self.dv, hi - self.dv, hi + self.dv])
        v, w = map(np.concatenate, zip(*[_gauss(a, b, order) for a, b in zip(edges[:-1], edges[1:])], strict=True))
        t0, t1 = (v - lo) / self.dv, (v - hi) / self.dv
        arc = betainc(4, 4, np.clip((t0 + 1) / 2, 0, 1)) - betainc(4, 4, np.clip((t1 + 1) / 2, 0, 1))
        ends = (_density(t0) - _density(t1)) / self.dv
        return (v, w * arc, w), (v, w * ends, w)

    def boundary_arcs(self, geometry, order):
        """Lower-sphere locations, oriented dl weights, and solid-angle weights."""
        (v, wv, dv), _ = self.longitude_rule(order)
        if self.du:
            u, du = _gauss(self.apex - self.du, self.apex + self.du, order)
            wu = du * _density((u - self.apex) / self.du) / self.du
        else:
            u, wu = np.array([self.apex]), np.ones(1)
        weights = np.outer(wu, wv).ravel()
        for leg, sign in ((0, -1), (1, 1)):
            tab, xu, xv = surface_coordinates(geometry, leg, u[:, None], v[None, :])
            omega = None
            if self.du and self.dv:
                omega = np.outer(du, dv).ravel() * np.linalg.norm(np.cross(xu, xv), axis=1) / INNER**2
            yield tab, sign * weights[:, None] * xv, omega

    def shell_crossings(self, geometry, radius, order):
        """Oriented dx/dr weights on a shell; the actual current follows B0.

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
            u, du = radius + s*s, 2*s*ds
            wu = du * _density((u - self.apex) / self.du) / self.du
        else:
            u = np.array([self.apex])
            wu, s = np.ones(1), np.sqrt(u - radius)
        frac = s / np.sqrt(u - INNER)
        angle = np.arcsin(np.sqrt((u - INNER) / (OUTER - INNER)))
        labels = np.stack(np.broadcast_arrays(angle[:, None], v[None, :], frac[:, None]), axis=-1).reshape(-1, 3)
        x, jac = tube_jacobian(geometry["closed"], labels)
        drdf = np.repeat(-2 * s * np.sqrt(u - INNER), len(v))
        weights = np.outer(wu, wv).ravel()
        for leg, sign in ((0, 1), (1, -1)):
            xr = jac[:, 2, leg] / drdf[:, None]
            omega = None
            if self.du and self.dv:
                da_du = 1 / (2 * np.sqrt((u - INNER) * (OUTER - u)))
                df_du = (radius - INNER) / (2 * frac * (u - INNER)**2)
                xu = jac[:, 0, leg] * np.repeat(da_du, len(v))[:, None] + jac[:, 2, leg] * np.repeat(df_du, len(v))[:, None]
                omega = np.outer(du, dv).ravel() * np.linalg.norm(np.cross(xu, jac[:, 1, leg]), axis=1) / radius**2
            yield x[:, leg], sign * weights[:, None] * xr, omega


def bundle_radii(bundles, order):
    """One shell rule for all bundles, split at every support edge and sharp apex."""
    edges = np.unique([INNER, *(u for b in bundles for u in (b.apex - b.du, b.apex + b.du))])
    blocks = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s, w = _gauss(0, np.sqrt(hi - lo), order)
        blocks.append((hi - s*s, 2*s*w))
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
    power = None if solid_angle is None else np.array([
        np.sum(radial**2 / solid_angle),
        np.sum(tangential**2 / solid_angle[:, None]),
    ])
    return np.vstack((Y, G)), power
