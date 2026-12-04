"""Bounded pairs of field-aligned currents on the upper-connected caps.

A signed current element dI is carried unchanged down its IGRF line.
On a radial shell its current moment is (dx/dr) dI, not a current in
the radial direction. Surface Poisson loads need only the flux dI.
"""

import numpy as np
from scipy.special import comb, eval_jacobi, roots_legendre, spherical_jn
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import tube_curve, tube_radius
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_fields import INNER, OUTER
from shell_current import cap_angle, cap_coordinate
from surface_form import fourier


def cell_modes(degree):
    """Two bipoles, net flux and curvature, then nested tensor modes."""
    # J_1(z)=z and J_2(z)=(9z²-1)/8 for the normalized Jacobi(3,3)
    # polynomials. Preserve the old six shapes and their units exactly.
    base = [(1, 0, 256 / 35), (0, 1, 256 / 35), (0, 0, 1), (2, 0, 8), (1, 1, 9), (0, 2, 8)]
    return base + [
        (i, j, 1)
        for p in range(2, degree + 1)
        for i in range(p + 1)
        for j in range(p + 1)
        if max(i, j) == p and i + j > 2
    ]


def cell_polynomials(z, degree):
    """Polynomials orthogonal in flux density, with J_p(1)=1."""
    p = np.arange(degree + 1)
    return eval_jacobi(p, 3, 3, z[:, None]) / comb(p + 3, p)


def meridional_flux(z, weights, powers, *, grazing=False):
    """Integrate each interior or grazing-edge profile at the nodes."""
    if not grazing:
        return (weights * _density(z))[:, None] * cell_polynomials(z, max(powers))[:, powers]
    # The first band touches B_r=0: bounded alpha permits flux
    # proportional to s or s², not just s³. Both added profiles
    # return their unit integral through the SAME interior profile.
    s = (1 + z) / 2
    edge = np.column_stack((10 * s, 30 * s**2)) * (1 - s[:, None]) ** 3
    return weights[:, None] * (edge[:, powers - 1] - _density(z)[:, None])


def ring_pairs(
    longitudes, order, modes, bounds, half_longitude, *, grazing=False, longitude_order=None
):
    """Integrate the same compact cap lobes on two Gaussian axes."""
    z, w = roots_legendre(order)
    v, wv = (
        (z, w)
        if longitude_order is None or longitude_order == order
        else roots_legendre(longitude_order)
    )
    x, y = (p.ravel() for p in np.meshgrid(z, v, indexing="ij"))
    ix, iy, scale = np.array(modes).T
    ix, iy = ix.astype(int), iy.astype(int)
    wa = meridional_flux(z, w, ix, grazing=grazing)
    angular = (wv * _density(v))[:, None] * cell_polynomials(v, max(iy))[:, iy]
    weights = wa[:, None] * angular[None, :]
    weights = weights.reshape(len(x), len(modes)) * scale
    a = bounds[0] + (1 + x) * (bounds[1] - bounds[0]) / 2
    return [
        (leg, a, 2 * np.pi * k / longitudes + y * half_longitude, weights)
        for k in range(longitudes)
        for leg in (0, 1)
    ]


def cell_fourier_moments(centres, half_width, max_order, degree=2):
    """Exact Fourier integrals of the longitude profiles D(y)J_p(y)."""
    # D(y)J_p(y) has degree 6+p. Its finite Legendre expansion
    # gives ∫ P_n(y) exp(i t y) dy = 2 i^n j_n(t) on [-1,1].
    n = np.arange(7 + degree)
    y, w = roots_legendre(len(n))
    legendre = np.polynomial.legendre.legvander(y, n[-1])
    profiles = (w * _density(y))[:, None] * cell_polynomials(y, degree)
    c = ((2 * n + 1) / 2)[:, None] * (legendre.T @ profiles)
    m = np.arange(max_order + 1)
    waves = spherical_jn(n[None], half_width * m[:, None]) * (2 * 1j**n)
    coeff = np.exp(1j * centres[:, None] * m)[..., None] * (waves @ c)
    return np.concatenate((coeff.real, coeff[:, 1:].imag), axis=1)


class CapFootprints:
    """Flux elements for trial currents or measurement circuits."""

    def __init__(self, geometry, patches, *, transfers=(), bands=()):
        self.geometry = geometry["cap"]
        self.bands = bands
        self.patches = [(leg, a, v, np.reshape(w, (len(a), -1))) for leg, a, v, w in patches]
        self.transfers = np.asarray(transfers, dtype=int)
        self.charge = self.balanced(np.concatenate([w.sum(axis=0) for _, _, _, w in self.patches]))
        self.count = len(self.charge)

    @classmethod
    def ring(
        cls, geo, longitudes, order, *, quadratic=False, held=(), whole=False, refinement=None
    ):
        """Attach measurements after the independent trial currents."""
        if whole and (not quadratic or longitudes % 4):
            raise ValueError(
                "The full cover needs quadratic cells and a multiple of four longitudes."
            )
        train, parts, bands = [], [], []
        layout = []
        modes = cell_modes(2)[: 6 if quadratic else 2]
        for band in range(4 if whole else 1):
            # Preserve the entire first trial. Three overlapping
            # quarter-cap bands continue to the pole; fewer longitudes
            # there keep the cells from becoming needlessly narrow.
            width = np.pi / 8
            if band == 0:
                count, bounds = longitudes, (0, width)
            else:
                count = longitudes // (4 if band == 3 else 2)
                bounds = ((band - 0.25) * width, min((band + 1.25) * width, np.pi / 2))
            half_width = np.pi / 6 * (longitudes / count)
            layout.append((band, count, bounds, half_width, modes, 0))
        if refinement is not None:
            band, degree = refinement
            if not whole or not (0 <= band < len(layout)) or degree < 2:
                raise ValueError(
                    "Refine a band of the whole cover to tensor degree two or higher."
                )
            _, count, bounds, half_width, _, _ = layout[band]
            layout.append((band, count, bounds, half_width, cell_modes(degree)[6:], 6))
        for band, count, bounds, half_width, modes, first in layout:
            bands.append((count, bounds, half_width, modes, False))
            train.extend(ring_pairs(count, order, modes, bounds, half_width))
            lab = np.indices((count, 2, len(modes))).reshape(3, -1).T
            lab[:, 2] += first
            lab[:, 0] *= longitudes // count
            parts.append(np.column_stack((lab, np.full(len(lab), band))) if whole else lab)
        labels = np.vstack(parts)
        transfer = np.flatnonzero(labels[:, 2] == 2)
        cap = cls(geo, train + list(held), transfers=transfer, bands=bands)
        if quadratic:
            labels = np.delete(labels, transfer[0], axis=0)
        return cap, labels

    def balanced(self, values):
        """Return each patch's unit flux through the reference patch."""
        if len(self.transfers):
            ref, other = self.transfers[0], self.transfers[1:]
            result = np.delete(values, ref, axis=-1)
            result[..., other - (other > ref)] -= values[..., ref, None]
            return result
        return values

    def shell_load(self, form, radius, *, panel_order=14):
        """Pair conserved flux with the scalar chart on this sphere.

        The physical boundary forms use q=1-cos(a) at the ionosphere
        and q=2a/pi at the upper sphere. The strictly interior Poisson
        forms use their shell-dependent colatitude coordinate. The
        transported flux dI itself is unchanged on all three.
        """

        def coordinate(a):
            if radius == INNER:
                return 2 * np.sin(a / 2) ** 2
            if radius == OUTER:
                return 2 * a / np.pi
            return cap_coordinate(a, radius)[0]

        def knot_angles(q):
            if radius == INNER:
                return 2 * np.arcsin(np.sqrt(q / 2))
            if radius == OUTER:
                return q * np.pi / 2
            return cap_angle(q, radius)

        blocks = []
        if panel_order is not None:
            # Native tests are piecewise in the meridian and Fourier
            # in longitude. Integrate each factor of the compact cell
            # against those actual tests, including their knot breaks.
            z, wz = roots_legendre(panel_order)
            for count, (lo, hi), half_width, modes, grazing in self.bands:
                centres = 2 * np.pi * np.arange(count) / count
                ix, iy, scale = np.array(modes).T
                ix, iy = ix.astype(int), iy.astype(int)
                U = cell_fourier_moments(centres, half_width, (form.width - 1) // 2, iy.max())
                meridian = []
                for leg in (0, 1):
                    patch = form.charts.index(("cap", leg))
                    knots = knot_angles(np.unique(form.bases[patch].t))
                    inner = knots[(lo < knots) & (knots < hi)]
                    edge = np.r_[-1, 2 * (inner - lo) / (hi - lo) - 1, 1]
                    x = ((edge[:-1] + edge[1:])[:, None] + np.diff(edge)[:, None] * z) / 2
                    w = (np.diff(edge)[:, None] * wz / 2).ravel()
                    x = x.ravel()
                    q = coordinate(lo + (hi - lo) * (1 + x) / 2)
                    M = form.meridional_values(np.full(len(q), patch), q)
                    powers, inverse = np.unique(ix, return_inverse=True)
                    integrated = M.T @ meridional_flux(x, w, powers, grazing=grazing)
                    meridian.append(integrated[:, inverse])
                for u in U:
                    for m in meridian:
                        blocks.append(m[:, None, :] * u[:, iy][None, :, :] * scale)
        # The held-out flux elements are independent of the trial
        # cells. The sampled path is also the direct quadrature control.
        for leg, a, v, w in self.patches[len(blocks) :]:
            patch = form.charts.index(("cap", leg))
            q = coordinate(a)
            M = form.meridional_values(np.full(len(q), patch), q)
            U = fourier(v, (form.width - 1) // 2)[0]
            block = M.T @ (U[:, :, None] * w[:, None, :]).reshape(len(q), -1)
            blocks.append(block.reshape(*form.shape, w.shape[1]))
        return self.balanced(np.concatenate(blocks, axis=-1))

    def shell_elements(self, r):
        """Locate flux elements on a sphere with their actual dx/dr."""
        for leg, a, v, w in self.patches:
            linear = -tube_radius("cap", a, 0)[1]
            quadratic = OUTER - INNER - linear
            f = 2 * (OUTER - r) / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - r)))
            X, tangent = tube_curve(self.geometry, np.column_stack((a, v, f)))
            drdf = tube_radius("cap", a, f)[1]
            yield X[:, leg], tangent[:, leg] / drdf[:, None], w

    def shell_harmonics(self, h, r, *, radial=True):
        """Harmonic j_r and j_DF from the traced and tilted currents."""
        ell = np.asarray(h.n)
        area = r**2 * 4 * np.pi / (2 * ell + 1)
        jr, df = [], []
        for x, dxdr, w in self.shell_elements(r):
            if radial:
                jr.append(source_pairings(x, h, w, method="ducc") / area[:, None])
            pair = source_pairings(x, h, dxdr[:, :, None] * w[:, None], vector=True, method="ducc")
            df.append(pair[1] / (area * ell * (ell + 1))[:, None])
        return (
            self.balanced(np.column_stack(jr)) if radial else None,
            self.balanced(np.column_stack(df)),
        )

    def harmonic_work(self, h, r, T, P):
        """Pair test fields with all currents by source adjunction."""
        elements = list(self.shell_elements(r))
        x = np.concatenate([e[0] for e in elements])
        dxdr = np.concatenate([e[1] for e in elements])
        ell = np.asarray(h.n)
        area = r * r * 4 * np.pi / (2 * ell + 1)
        if P is not None:
            df = P / (area * ell * (ell + 1))[:, None]
            tangent = source_synthesis(
                x, h, np.stack((np.zeros_like(df), df)), vector=True, method="ducc"
            )
            work = np.einsum("pi,pit->pt", dxdr, tangent)
        if T is not None:
            scalar = source_synthesis(x, h, T / area[:, None], method="ducc")
            work = scalar if P is None else scalar + work
        stops = np.cumsum([len(w) for _, _, w in elements])[:-1]
        return self.balanced(
            np.column_stack(
                [v.T @ w for (_, _, w), v in zip(elements, np.split(work, stops), strict=True)]
            )
        )

    def voltage_work(self, seed):
        """Upper electric work -∫Phi dI for Phi = Br² Y_seed."""
        main, c = igrf_coefficients()
        br = ((main.n + 1) * OUTER ** (-main.n - 2) * c)[:, None]
        work = []
        for leg, a, v, w in self.patches:
            x = tube_curve(self.geometry, np.column_stack((a, v, np.zeros_like(a))))[0][:, leg]
            Br = source_synthesis(x, main, br, method="ducc")
            work.append(-w.T @ (Br**2 * spherical_arrays(x, seed, include_gradient=False)[2]))
        return self.balanced(np.vstack(work).T).T
