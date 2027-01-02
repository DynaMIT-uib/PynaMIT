"""All orders at one station from the magnetic addition theorem.

Use dimensionless geometry in RI units. The result at degree n is
primary + g_n(s) * image, in nT, for the positive reflection factor
in sc_earth. This evaluates currents after the solve. It does not
change the work operator or the magnetic state.
"""

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.global_fields import RI
from experiments.gap_native.sc_earth import SPHERE
from experiments.gap_native.sc_ground import _positions


def receiver(coords, declination):
    """Return WGS84 position in m and unit horizontal H direction."""
    lat, lon, rho, z = _positions(np.asarray(coords))
    c, s = np.cos(lon), np.sin(lon)
    point = np.array([rho * c, rho * s, z])
    north = np.array([-np.sin(lat) * c, -np.sin(lat) * s, np.cos(lat)])
    east = np.array([-s, c, 0.0])
    d = np.radians(declination)
    return point, north * np.cos(d) + east * np.sin(d)


def _legendre(z, degree):
    """Yield P_n, P'_n, P''_n, including aligned source and station."""
    p, dp, ddp = 1.0, 0.0, 0.0
    old, d, dd = 0.0, 0.0, 0.0
    for n in range(1, degree + 1):
        k = 2 * n - 1
        old, p = p, (k * z * p - (n - 1) * old) / n
        dd, ddp = ddp, k * dp + dd
        d, dp = dp, k * old + d
        yield n, p, dp, ddp


def station_rows(point, direction, degree, unit, *, line=None):
    """Yield primary and unit-reflection rows summed over all m.

    For a sheet, contract each row with χ dΩ in A at the source
    directions unit[...,3]. For stiff legs use unit[ray,cell,3]
    and line=(r,h). Supply r in RI units and the Cartesian field
    h[ray,cell,3,2] = RI H_p times dimensionless cell volume per
    current component, with quadrature weights. Rows integrate over
    cells and act on the two unweighted currents of each ray.

    The Schmidt addition theorem replaces the sum of the products
    of the source and station harmonics by P_n(z). Differentiating
    at the station gives the field. A second derivative at the
    source tests H_p against the gradient of the decaying harmonic.
    """
    radius = np.linalg.norm(point)
    if not (0 < degree and SPHERE < radius < RI):
        raise ValueError("Use positive degree and a station between the Earth and RI.")
    x = point / radius
    radial = direction @ x
    tangent = direction - radial * x
    z = unit @ x
    b = unit @ tangent
    if line is not None:
        r, h = line
        hr = np.einsum("...i,...ij->...j", unit, h)
        hx = x @ h - z[..., None] * hr
        hd = tangent @ h - b[..., None] * hr
        decay = r**-2.0
    for n, p, dp, ddp in _legendre(z, degree):
        if line is None:
            normal = (n + 1) * p
            along = (n + 1) * b * dp
        else:
            decay = decay / r
            # Radial derivative -(n+1) and tangential derivatives
            # with respect to the source unit vector.
            normal = np.einsum("ij,ijk->ik", -(n + 1) * decay * p, hr)
            normal += np.einsum("ij,ijk->ik", decay * dp, hx)
            along = np.einsum("ij,ijk->ik", -(n + 1) * decay * b * dp, hr)
            along += np.einsum("ij,ijk->ik", decay * dp, hd)
            along += np.einsum("ij,ijk->ik", decay * b * ddp, hx)
        scale = -1e9 * MU0 / (4 * np.pi * RI) * (radius / RI) ** (n - 1)
        primary = scale * (n * radial * normal + along)
        image = scale * (SPHERE / radius) ** (2 * n + 1)
        yield primary, image * n * (along / (n + 1) - radial * normal)
