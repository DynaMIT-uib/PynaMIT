"""Boundary-normal magnetic field of a directed separating sheet.

Integrate physical sheet sources along the two traced legs. The
spherical Green factors give the free radial field plus the image
needed to retain the prescribed *total upper potential*, not a
prescribed upper normal field. A supplied harmonic band selects a
magnetic contribution, not new current degrees of freedom.
"""

import numpy as np
from kompe.math import LinearMap
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import tube_curve, tube_sheet_geometry


def sheet_normal_operator(geometry, basis, m, *, along_order, longitudes, method):
    """Map (leg, Fourier) sheet amplitudes to (sphere, harmonic) Br.

    Br points radially outward on both spheres. The transpose pairs
    these same coefficients, without a quadrature change. For magnetic
    work on a boundary, multiply a scalar test by its oriented area
    and Schmidt norm before applying the transpose. This map alone
    is not the sheet's magnetic self energy or the full mass.
    """
    ell = np.asarray(basis.n)
    if np.any(ell < 1) or along_order < 1 or longitudes <= 2 * m:
        raise ValueError("Resolve the sheet modes and use positive magnetic degrees.")
    chart = geometry["cap"]
    origin = tube_sheet_geometry(chart)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    flux = (np.exp(1j * v[:, None] * origin["orders"]) @ origin["flux"]).real
    phase = source_profile("sheet", np.full_like(v, OUTER), v, 0, m)
    z, w = roots_legendre(along_order)
    degrees, by_degree = np.unique(ell, return_inverse=True)
    panels = []
    for f, weight in zip((z + 1) / 2, w / 2, strict=True):
        x, t = tube_curve(chart, np.column_stack((np.zeros_like(v), v, np.full_like(v, f))))
        # J dV = (-,+) F(v) I(v) dx/df df dv on the actual two legs.
        tangent = (
            t
            * (flux * weight * 2 * np.pi / longitudes)[:, None, None]
            * np.array([-1, 1])[None, :, None]
        )
        r = OUTER - (OUTER - INNER) * f * f
        top = (r / OUTER) ** (degrees + 2)
        image = degrees / (degrees + 1) * top
        green = -np.stack(
            ((INNER / r) ** (degrees - 1) + (INNER / OUTER) ** (degrees - 1) * image, top + image)
        ) / (4 * np.pi * r * r)
        panels.append((x.reshape(-1, 3), tangent, green))
    width = 2 * m + 1

    def action(amplitudes):
        a = np.asarray(amplitudes).reshape(2, width, -1)
        density = np.einsum("vm,lmf->vlf", phase, a)
        result = np.zeros((2, len(ell), a.shape[-1]))
        for x, t, g in panels:
            j = (t[..., None] * density[:, :, None, :]).reshape(len(x), 3, -1)
            moments = source_pairings(x, basis, j, vector=True, method=method)[1]
            result += g[:, by_degree, None] * moments
        return result.reshape(2 * len(ell), -1)

    def adjoint(test):
        h = np.asarray(test).reshape(2, len(ell), -1)
        density = np.zeros((len(v), 2, h.shape[-1]))
        for x, t, g in panels:
            toroidal = np.einsum("sk,skf->kf", g[:, by_degree], h)
            field = source_synthesis(
                x, basis, np.stack((np.zeros_like(toroidal), toroidal)), vector=True, method=method
            )
            density += np.einsum("vlc,vlcf->vlf", t, field.reshape(len(v), 2, 3, -1))
        return np.einsum("vm,vlf->lmf", phase, density).reshape(2 * width, -1)

    return LinearMap(
        (2 * len(ell), 2 * width),
        np.dtype(float),
        lambda x: action(x)[:, 0],
        lambda x: adjoint(x)[:, 0],
        action,
        adjoint,
        input_shape=(2, width),
        output_shape=(2, len(ell)),
    )
