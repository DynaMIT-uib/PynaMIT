"""Magnetic work of smooth closed current circuits in the IGRF gap.

The volume current follows the traced field lines. Its two signed
surface returns lie on the lower sphere; it has no upper load current.
Unlike an ideal wire, a finite-width bundle has a magnetic self-energy
and can serve as a trial field, not just as a flux observation.
"""

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import poloidal_green_array
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import (
    INNER,
    OUTER,
    _density,
    bundle_radii,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_fields import magnetic_field_coefficients, potential_modes


def circuit_sources(geometry, bundles, basis, radial_order, path_order):
    """Return (chi, U) and the two current profiles for each circuit.

    The profiles are j_r and sqrt(R-r) j_DF, in the same radial
    Chebyshev coordinate as the volume FAC reconstruction. Only the
    rotated-gradient part of horizontal current sources the poloidal
    field. Its gradient part is determined by current continuity.
    """
    if any(b.du <= 0 or b.dv <= 0 for b in bundles):
        raise ValueError("A magnetic trial needs finite current width.")
    ell = np.asarray(basis.n)
    N = ell * (ell + 1)
    norm = 4 * np.pi / (2 * ell + 1)
    traces = np.zeros((2, len(ell), len(bundles)))
    t = (
        np.sqrt(OUTER - INNER)
        * (1 + np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order))
        / 2
    )
    sources = np.zeros((radial_order, 2, len(ell), len(bundles)))
    for j, bundle in enumerate(bundles):
        for tab, dl, _ in bundle.boundary_arcs(geometry, path_order):
            arc, _ = perimeter_harmonics(tab["points"], dl, None, basis)
            traces[0, :, j] += arc[2] / (INNER * N * norm)
        for k, (s, r) in enumerate(zip(t, OUTER - t**2, strict=True)):
            for x, dxdr, _ in bundle.shell_crossings(geometry, r, path_order):
                leg, _ = perimeter_harmonics(x, dxdr, None, basis)
                sources[k, 0, :, j] += leg[0] / (r**2 * norm)
                sources[k, 1, :, j] += s * leg[2] / (r**2 * N * norm)
    coefficients = dct(sources, type=2, axis=0, overwrite_x=True) / radial_order
    coefficients[0] /= 2
    return traces, coefficients


def magnetic_work_weights(basis, traces, current, *, source_order, green_order, energy_order):
    """Integrate b_test dot b over the gap and regular lower ball.

    The returned weights pair with the *other* field's (chi, U) and
    (j_r, sqrt(R-r) j_DF) radial coefficients. The two fields need not
    use equal radial orders. Include the upper magnetic image of each
    source, even when the upper scalar of a test circuit is zero.
    No electric field or target flux is used to construct these rows.
    """
    ell = np.asarray(basis.n)
    degrees, norm = np.unique(ell), 4 * np.pi / (2 * ell + 1)
    N = ell * (ell + 1)
    z, w = roots_legendre(energy_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radii, dr = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    r = np.r_[INNER, radii, OUTER]
    coefficients = np.zeros((len(current), 3, *current.shape[2:]))
    coefficients[:, 0], coefficients[:, 2] = current[:, 0], current[:, 1]
    sources = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    B = magnetic_field_coefficients(sources, r, quadrature_order=green_order)
    upper_free = traces[1] - OUTER * B[-1, 1]
    for i, rad in enumerate(r):
        B[i] += potential_modes(ell, rad, traces[0], upper_free)
    lower_normal, upper_normal = B[0, 0], B[-1, 0]
    # Green's identity for the two scalar traces. Normal components use
    # the outward *radial* direction on both spheres.
    scalar = np.stack((-(INNER**2) * lower_normal, OUTER**2 * upper_normal)) * norm[None, :, None]
    weights = np.empty((source_order, 2, *current.shape[2:]))
    G = poloidal_green_array(
        degrees,
        source_order,
        r,
        source="independent-segments",
        current_field="free",
        quadrature_order=green_order,
    )
    radial = chebvander(z, source_order - 1)
    for j, degree in enumerate(degrees):
        at = np.flatnonzero(ell == degree)
        nh, nb = len(at), current.shape[-1]
        b = np.take(B[1:-1], at, axis=2)
        measure = (dr * radii**2 * norm[at[0]])[:, None]
        tor = -(measure * radii[:, None]) * b[:, 2].reshape(len(z), -1)
        weights[:, 0, at] = (radial.T @ tor).reshape(source_order, nh, nb)
        pol = G[1:-1, 0, j].T @ (measure * b[:, 0].reshape(len(z), -1))
        pol += G[1:-1, 1, j].T @ (measure * N[at[0]] * b[:, 1].reshape(len(z), -1))
        ball = INNER**3 * norm[at[0]] / degree * lower_normal[at]
        pol += G[0, 0, j, :, None] * ball.reshape(1, -1)
        pol -= OUTER * G[-1, 1, j, :, None] * scalar[1, at].reshape(1, -1)
        weights[:, 1, at] = pol.reshape(source_order, nh, nb)
    return scalar, weights


def flux_weights(geometry, bundle, basis, *, source_order, green_order, shell_order, path_order):
    """Pair another field's vector potential with a fixed perimeter.

    Integrate A.dl directly on the two lower arcs and traced legs.
    This measurement never uses the circuit's magnetic field, energy
    or dynamical equation. Its coefficient axes match magnetic work.
    """
    r, moments = finite_perimeter_moments(geometry, bundle, basis, shell_order, path_order)
    return perimeter_flux_weights(
        basis, r, moments, source_order=source_order, green_order=green_order
    )


def finite_perimeter_moments(geometry, bundle, basis, shell_order, path_order):
    """Integrate the lower arcs and both IGRF legs with orientation."""
    radii, dr = bundle_radii([bundle], shell_order)
    r = np.r_[INNER, radii]
    moments = np.zeros((len(r), 2, len(basis.n)))
    for table, dl, _ in bundle.boundary_arcs(geometry, path_order):
        arc, _ = perimeter_harmonics(table["points"], dl, None, basis)
        moments[0] += arc[[0, 2]]
    for i, (rad, w) in enumerate(zip(radii, dr, strict=True), 1):
        for x, dxdr, _ in bundle.shell_crossings(geometry, rad, path_order):
            leg, _ = perimeter_harmonics(x, dxdr, None, basis)
            moments[i] += w * leg[[0, 2]]
    return r, moments


def footprint_legs(geometry, radius, footprint, order):
    """Oriented line elements per dr from leg zero to leg one.

    A footprint is (apex radius, apex longitude, du, dv), with unit
    current in a product of compact densities of half-widths du, dv.
    Subtract two bundles for a ribbon in *either* coordinate. Only at a
    zero-normal-rate switch can their lower magnetic arcs be omitted.
    """
    apex, longitude, du, dv = footprint
    if min(du, dv) <= 0 or not INNER < apex - du < apex + du < OUTER:
        raise ValueError("The whole finite footprint must be on closed field lines.")
    if radius >= apex + du:
        return
    z, w = roots_legendre(order)
    lo, hi = np.sqrt(np.maximum(np.array([apex - du, apex + du]) - radius, 0.0))
    s, ds = (lo + hi + (hi - lo) * z) / 2, (hi - lo) * w / 2
    u = radius + s**2
    angle = np.arctan2(np.sqrt(u - INNER), np.sqrt(OUTER - u))
    v = longitude + dv * z
    f = s / np.sqrt(u - INNER)
    a, v, f = np.broadcast_arrays(angle[:, None], v[None, :], f[:, None])
    xyz, jac = tube_jacobian(
        geometry["closed"], np.column_stack((a.ravel(), v.ravel(), f.ravel()))
    )
    # (du/ds)/(dr/df) = -1/sqrt(u-a_I), including at the turn.
    line = -ds * _density((u - apex) / du) / (du * np.sqrt(u - INNER))
    weight = np.outer(line, w * _density(z)).reshape(-1, 1)
    for leg, sign in ((0, 1), (1, -1)):
        yield xyz[:, leg], sign * weight * jac[:, 2, leg]


def sampled_perimeter_moments(basis, points, radius, dl):
    """Integrate radial and rotated-gradient modes on a perimeter.

    Boundary arcs share their sphere's radius. Interior points carry the
    known chart radius; do not bin nearby points by distance.
    """
    radii, index = np.unique(radius, return_inverse=True)
    moments = np.zeros((len(radii), 2, len(basis.n)))
    for boundary in (INNER, OUTER):
        at = radius == boundary
        if np.any(at):
            arc, _ = perimeter_harmonics(points[at], dl[at], None, basis)
            moments[index[at][0]] = arc[[0, 2]]
    interior = np.flatnonzero((radius != INNER) & (radius != OUTER))
    for start in range(0, len(interior), 12):
        at = interior[start : start + 12]
        _, normal, y, grad = spherical_arrays(points[at], basis)
        radial = np.einsum("pc,pc->p", dl[at], normal)[:, None] * y
        rotated = np.einsum("pc,pch->ph", np.cross(dl[at], normal), grad)
        np.add.at(moments[:, 0], index[at], radial)
        np.add.at(moments[:, 1], index[at], rotated)
    return radii, moments


def perimeter_flux_weights(basis, r, moments, *, source_order, green_order):
    """Flux from oriented radial-Y and rotated-gradient dl moments.

    Each row is at its actual radius and includes its integration
    weight. Both boundary arcs and every curved gap leg enter. This
    contraction is shared by thin circuits and finite-width bundles.
    """
    ell = np.asarray(basis.n)
    degrees, N = np.unique(ell), ell * (ell + 1)
    # A = -r Br (n cross grad_Omega Y)/N - r B_DF Y n.
    # Ampere gives B_DF = -r j_r/N.
    br = -r[:, None] * moments[:, 1] / N
    jr = r[:, None] ** 2 * moments[:, 0] / N
    scalar = np.zeros((2, len(ell)))
    zero, one = np.zeros((len(ell), 1)), np.ones((len(ell), 1))
    for i, rad in enumerate(r):
        scalar[0] += br[i] * potential_modes(ell, rad, one, zero)[0, :, 0]
        scalar[1] += br[i] * potential_modes(ell, rad, zero, one)[0, :, 0]
    z = 2 * np.sqrt((OUTER - r) / (OUTER - INNER)) - 1
    weights = np.empty((source_order, 2, len(ell)))
    weights[:, 0] = chebvander(z, source_order - 1).T @ jr
    G = poloidal_green_array(
        degrees,
        source_order,
        np.r_[r, OUTER],
        source="independent-segments",
        current_field="free",
        quadrature_order=green_order,
    )
    for j, degree in enumerate(degrees):
        at = np.flatnonzero(ell == degree)
        weights[:, 1, at] = G[:-1, 0, j].T @ br[:, at]
        weights[:, 1, at] -= OUTER * G[-1, 1, j, :, None] * scalar[1, at]
    return scalar, weights
