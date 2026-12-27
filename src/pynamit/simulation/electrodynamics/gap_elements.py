"""Local current and voltage elements on the swept part of a cap.

Keep the field-line chart and magnetic circuits stationary. In each
interval of u = tau**2, use one regular current per unit magnetic
flux, together with the independent integrable slope at grazing.
Continuous quadratic voltage tests resolve the work of these currents.
The unswept polar patch retains smooth, pole-regular Jacobi modes.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.special import eval_jacobi

from pynamit.geomagnetism.open_flux import last_returning_apex


@dataclass(frozen=True)
class CapElements:
    """Stationary intervals covering 0 <= u <= extent < 1.

    Count is the number of current cells. They are uniform unless
    all count-1 interior current knots are supplied. Extra voltage
    breaks in u split the voltage and local sheet stream without
    adding magnetic states. Supply distinct interior coordinates
    between current edges. With a fixed contour, specify knots in
    the reference coordinate v. The midpoint maps to contour(phi)
    in physical u. All edges stay fixed during evolution.
    The composite Gauss rule uses order nodes per interval and assigns
    the remaining rows to the polar patch. Angles are dimensionless.
    """

    extent: float
    count: int
    order: int = 3
    current_knots: tuple[float, ...] = field(default=(), kw_only=True)
    voltage_breaks: tuple[float, ...] = field(default=(), kw_only=True)
    contour: tuple[float, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        """Check the cap partition and quadrature."""
        if not 0 < self.extent < 1 or not isinstance(self.count, int) or self.count < 1:
            raise ValueError("Resolve a nonempty swept interval strictly inside the cap.")
        if not isinstance(self.order, int) or self.order < 2:
            raise ValueError("Use at least two Gauss points per element.")
        knots = np.asarray(self.current_knots, dtype=float)
        if knots.ndim != 1 or knots.size not in (0, self.count - 1):
            raise ValueError("Supply count-1 current knots or use a uniform grid.")
        object.__setattr__(self, "current_knots", tuple(knots.tolist()))
        if knots.size and not np.all(np.diff(self.current_edges) > 32 * np.finfo(float).eps):
            raise ValueError("Supply increasing interior current knots in u.")
        points = np.asarray(self.voltage_breaks, dtype=float)
        if points.ndim != 1 or not np.all((points > 0) & (points < self.extent)):
            raise ValueError("Supply interior voltage breaks in u.")
        object.__setattr__(self, "voltage_breaks", tuple(sorted(points.tolist())))
        if points.size and np.min(np.diff(self.voltage_edges)) <= 32 * np.finfo(float).eps:
            raise ValueError("Separate voltage breaks from one another and current edges.")
        a = np.asarray(self.contour, dtype=float)
        if a.ndim != 1 or (a.size and (a.size < 3 or not np.all((0 < a) & (a < self.extent)))):
            raise ValueError("Supply one strictly interior contour label per longitude.")
        if a.size and np.min(abs(self.current_edges - self.extent / 2)) > 1e-14:
            raise ValueError("Place a current edge at the midpoint of the fitted band.")
        object.__setattr__(self, "contour", tuple(a.tolist()))

    @classmethod
    def from_flux(
        cls,
        chart,
        limit,
        minimum,
        count,
        *,
        order=3,
        current_knots=(),
        voltage_breaks=(),
        contour_flux=None,
    ):
        """Cover the motion between two bounds in Wb per apex radian.

        Use fixed bounds on the chart longitudes. In a dipole this
        gives max(1-minimum/limit). Use actual apex radii for IGRF.
        Optional contour_flux in Wb/rad fixes an interior edge
        independently of the prescribed enclosure and later motion.
        """
        phi = chart["phi"]
        limit, minimum = np.asarray(limit), np.asarray(minimum)
        if limit.shape != phi.shape or minimum.shape != phi.shape or np.any(minimum > limit):
            raise ValueError("Order both open flux bounds on the chart longitudes.")
        rim, poleward = last_returning_apex(
            chart["field"], chart["ri"], np.stack([limit, minimum]), phi
        )
        d = chart["offset"]
        extent = float(np.max(1 - (rim + d) / (poleward + d)))
        contour = ()
        if contour_flux is not None:
            if np.shape(contour_flux) != phi.shape:
                raise ValueError("Supply the contour flux on the chart longitudes.")
            L = last_returning_apex(chart["field"], chart["ri"], contour_flux, phi)
            contour = 1 - (rim + d) / (L + d)
        return cls(
            extent,
            count,
            order,
            current_knots=current_knots,
            voltage_breaks=voltage_breaks,
            contour=contour,
        )

    def physical_u(self, v, column=slice(None)):
        """Map v to u and return du/dv and du/dphi at fixed v.

        Affine on either side of the contour, identity beyond U.
        Longitude is in radians. The polar patch stays unchanged.
        """
        if not self.contour:
            return v, np.ones_like(v), np.zeros_like(v)
        a = np.asarray(self.contour)
        freq = np.fft.rfftfreq(len(a), 1 / len(a))
        slope = np.fft.irfft(1j * freq * np.fft.rfft(a), n=len(a))
        h = self.extent / 2
        delta = a[column] - h
        b = np.maximum(0, 1 - abs(v - h) / h)
        db = np.where(v < h, 1 / h, np.where(v < self.extent, -1 / h, 0.0))
        return v + b * delta, 1 + db * delta, b * slope[column]

    def reference_u(self, u, column=slice(None)):
        """Locate a physical u in the fitted band at fixed longitude."""
        if not self.contour:
            return u
        a = np.asarray(self.contour)[column]
        U = self.extent
        return np.where(
            u < a, u * (U / 2) / a, np.where(u < U, U - (U - u) * (U / 2) / (U - a), u)
        )

    @lru_cache(maxsize=32)  # noqa: B019 - immutable mesh
    def physical_rule(self, rows):
        """Physical angle nodes, weights and longitudinal drift.

        Both angles are normalized by pi/2. The drift is the
        derivative of physical angle at fixed reference angle.
        """
        t, w = self.rule(rows)
        v = np.sin(t[:, None] * np.pi / 2) ** 2
        u, stretch, tilt = self.physical_u(v)
        factor = np.sqrt(u * (1 - u))
        nodes = 2 / np.pi * np.arcsin(np.sqrt(u))
        weights = w[:, None] * stretch * np.sqrt(v * (1 - v)) / factor
        return nodes, weights, tilt / (np.pi * factor)

    @property
    def current_edges(self):
        """Fixed cell boundaries for the integrated current."""
        if self.current_knots:
            return np.r_[0.0, self.current_knots, self.extent]
        return np.linspace(0, self.extent, self.count + 1)

    @property
    def voltage_count(self):
        """Number of quadratic voltage cells, excluding the pole."""
        return self.count + len(self.voltage_breaks)

    @property
    def voltage_edges(self):
        """Voltage and local stream cell boundaries in u."""
        grid = self.current_edges
        return np.sort(np.r_[grid, self.voltage_breaks]) if self.voltage_breaks else grid

    @property
    def band_rows(self):
        """Gauss nodes on the band including six extra at grazing."""
        return self.voltage_count * self.order + 6

    @property
    def edges(self):
        """Breakpoints in normalized angle t, including the pole."""
        return np.r_[2 / np.pi * np.arcsin(np.sqrt(self.voltage_edges)), 1.0]

    @lru_cache(maxsize=32)  # noqa: B019 - bounded, immutable scalar keys
    def rule(self, rows):
        """Return nodes and weights in t = 2 asin(tau) / pi."""
        polar = rows - self.band_rows
        if polar < 4:
            raise ValueError("Reserve Gauss nodes beyond the swept interval.")
        z, w = leg.leggauss(self.order)
        x, v = leg.leggauss(polar)
        edge = self.edges
        a = edge[:-2, None]
        width = np.diff(edge[:-1])[:, None]
        t = np.r_[(a + width * ((1 + z) / 2)).ravel(), edge[-2] + (1 - edge[-2]) * (1 + x) / 2]
        weight = np.r_[(width * w / 2).ravel(), (1 - edge[-2]) * v / 2]
        # The first cell spans O(sqrt(du)) in magnetic latitude.
        # Integrate the smooth magnetic harmonics across that fold.
        z0, w0 = leg.leggauss(self.order + 6)
        return np.r_[edge[1] * (1 + z0) / 2, t[self.order :]], np.r_[
            edge[1] * w0 / 2, weight[self.order :]
        ]

    def geometry(self, rows):
        """Fit and differentiate the smooth geometry only."""
        if self.contour:
            t, w, _ = self.physical_rule(rows)
            t, w = t.T, w.T
        else:
            t, w = self.rule(rows)
        degree = min(22, rows - 2)
        V = leg.legvander(2 * t - 1, degree)
        A = np.linalg.pinv(V * np.sqrt(w[..., None])) * np.sqrt(w[..., None, :])
        D = V[..., :-1] @ leg.legder(np.eye(degree + 1)) @ A
        return D, (-1.0) ** np.arange(degree + 1) @ A

    def voltage(self, tau, order, degree):
        """Return voltage and the two label-gradient factors.

        The first factor is the northern meridional derivative.
        The second multiplies the longitude derivative of the phase.
        """
        u = tau**2
        n = self.voltage_count
        polar = degree - 2 * n
        if polar < 2:
            raise ValueError("Reserve polar voltage modes beyond the quadratic elements.")
        val = np.zeros((degree, len(u)))
        der = np.zeros_like(val)
        edges = self.voltage_edges
        p = np.flatnonzero(u < self.extent)
        j = np.searchsorted(edges[1:], u[p], side="right")
        du = edges[j + 1] - edges[j]
        x = (u[p] - edges[j]) / du
        # Interpolate neighbouring vertex values plus a cell bubble.
        val[j, p] = 1 - x
        der[j, p] = -1 / du
        val[n + j, p] = 4 * x * (1 - x)
        der[n + j, p] = 4 * (1 - 2 * x) / du
        inner = j < n - 1
        val[j[inner] + 1, p[inner]] = x[inner]
        der[j[inner] + 1, p[inner]] = 1 / du[inner]
        # Each polar Jacobi mode takes value one at the join.
        val[2 * n :, p[~inner]] = x[~inner]
        der[2 * n :, p[~inner]] = 1 / du[~inner]
        k = np.arange(polar)[:, None]
        cold = u >= self.extent
        s = (1 - u[cold]) / (1 - self.extent)
        Q = eval_jacobi(k, 0, order, 2 * s - 1)
        dQ = np.where(
            k > 0,
            (k + order + 1) * eval_jacobi(np.maximum(k - 1, 0), 1, order + 1, 2 * s - 1),
            0.0,
        )
        val[2 * n :, cold] = s ** (order / 2) * Q
        # Differentiate the cap functions in angle. At the pole
        # d/du alone would be singular for m=1 even though both
        # physical gradient components have finite limits.
        c = np.sqrt(1 - u)
        der *= -2 * tau * c
        zonal = np.zeros_like(val)
        if order:
            zonal[:, p] = val[:, p] / c[p]
            factor = s ** ((order - 1) / 2) / np.sqrt(1 - self.extent)
            zonal[2 * n :, cold] = factor * Q
            der[2 * n :, cold] = tau[cold] * factor * (2 * s * dQ + order * Q)
        else:
            der[2 * n :, cold] = 2 * tau[cold] * c[cold] * dQ / (1 - self.extent)
            # Fix the constant on the polar patch, leaving every
            # interior nodal value and every cell bubble independent.
            val, der, zonal = (np.delete(a, 2 * n, axis=0) for a in (val, der, zonal))
        return val, der, zonal


@dataclass(frozen=True)
class ElementCurrent:
    """Regular current per unit flux on a band cell or polar patch."""

    mesh: CapElements
    index: int
    order: int

    def __call__(self, tau):
        """Return alpha before applying the longitude phase."""
        u = tau**2
        n = self.mesh.count
        if self.index < n:
            left, right = self.mesh.current_edges[self.index : self.index + 2]
            on = (u >= left) & (u < right)
            return on.astype(float)
        s = (1 - u) / (1 - self.mesh.extent)
        k = self.index - n
        return np.where(
            u >= self.mesh.extent,
            s ** (self.order / 2) * eval_jacobi(k, 0, self.order, 2 * s - 1),
            0.0,
        )


class PiecewisePrimitive:
    """Antiderivative of the transported FAC with a shared trace."""

    def __init__(self, mesh, nodes, density):
        self.edges = mesh.edges
        self.series = []
        start = 0.0
        for left, right in zip(self.edges[:-1], self.edges[1:], strict=True):
            use = (nodes > left) & (nodes < right)
            x = 2 * (nodes[use] - left) / (right - left) - 1
            V = leg.legvander(x, len(x) - 1)
            coeff = np.linalg.solve(V, density[use].reshape(len(x), -1))
            F = leg.legint(coeff * (right - left) / 2, lbnd=-1)
            F[0] += start
            start = F.sum(axis=0)
            self.series.append(F.reshape(len(F), *density.shape[1:]))

    def values(self, t):
        """Evaluate h at shared or longitude-dependent labels."""
        t = np.asarray(t)
        nphi, m = self.series[0].shape[1:]
        out = np.empty((*t.shape, m) if t.ndim == 2 else (len(t), nphi, m))
        cells = np.searchsorted(self.edges[1:-1], t)
        for i in np.unique(cells):
            F = self.series[i]
            use = cells == i
            a, b = self.edges[i : i + 2]
            V = leg.legvander(2 * (t[use] - a) / (b - a) - 1, len(F) - 1)
            if t.ndim == 1:
                out[use] = (V @ F.reshape(len(F), -1)).reshape(-1, nphi, m)
            else:
                out[use] = np.einsum("ij,jik->ik", V, F[:, np.where(use)[1]])
        return out
