"""Magnetic work of localized exterior arcs above a spherical cut.

Each arc closes on the cut along the curve of constant apex
longitude phi. This is a meridian on a dipole. On a traced field it
is the same path as in the current primitive below the cut. There is
no current outside the last tied tube in this auxiliary problem.

In units of RI, H_p = h(L,phi) grad phi has the prescribed curl.
Removing its gradient projection in all space enforces div B = 0.
Stokes gives int A_test . curl H_p = int B_test . H_p on the compact
support. Thus even very short arcs have direct flux integrals.
"""

import numpy as np
from kompe.constants import MU0
from numpy.polynomial import legendre as leg
from scipy.linalg import solve_triangular

from pynamit.simulation.electrodynamics.gap_crossing_chart import _grid, crossing_patch
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _direction
from pynamit.simulation.electrodynamics.gap_volume import _basis_values


def _radial_basis(edges, order, height):
    """Continuous test potentials and their derivatives in r/RI.

    Integrate each panel's Legendre slopes and include one global
    constant. On thin ribbons this avoids finding a small angular
    energy by cancellation of two large radial stiffnesses.
    """
    width = np.diff(edges)
    t = (height[:, None] - edges[:-1]) / width
    x = 2 * np.clip(t, 0, 1) - 1
    slopes = leg.legvander(x, order - 1)
    slopes *= (((0 < t) & (t < 1)) / width)[..., None]
    value = leg.legvander(x, order) @ (leg.legint(np.eye(order), lbnd=-1) / 2)
    # Only the constant slope has a nonzero panel integral.
    value[..., 1:] *= ((0 < t) & (t < 1))[..., None]
    return (
        np.column_stack((np.ones(len(t)), value.reshape(len(t), -1))),
        np.column_stack((np.zeros(len(t)), slopes.reshape(len(t), -1))),
    )


def _gradient_gram(r0, edges, order, degree, rhs):
    """Gram of the gradient part, including both continuations."""
    t, w = _unit_gauss(order + 1)
    width = np.diff(edges)
    height = (edges[:-1, None] + width[:, None] * t).ravel()
    weights = (width[:, None] * w).ravel()
    value, slope = _radial_basis(edges, order, height)
    radial = (slope.T * (weights * (r0 + height) ** 2)) @ slope
    angular = (value.T * weights) @ value
    lo, hi = _radial_basis(edges, order, edges[[0, -1]])[0]
    # Modes of equal degree share the same positive radial form.
    # At degree zero, the constant sets the outer potential to zero.
    count = rhs.shape[-1]
    gram = np.zeros((count, count))
    for n in np.unique(degree):
        K = radial + n * (n + 1) * angular
        K += r0 * n * np.outer(lo, lo) + (r0 + edges[-1]) * (n + 1) * np.outer(hi, hi)
        K *= 4 * np.pi / (2 * n + 1)
        scale = np.sqrt(K.diagonal())
        R = np.linalg.cholesky(K / np.outer(scale, scale))
        moments = rhs[:, degree == n].reshape(len(K), -1)
        tests = solve_triangular(R, moments / scale[:, None], lower=True)
        tests = tests.reshape(-1, count)
        gram += tests.T @ tests
    return gram


def crossing_arcs(chart, items, basis, load_order, *, rows, intervals, order):
    """Return H, C, F and cut path moments for the tied ribbons.

    H is the inductance in henries, C gives trace flux in Wb and F
    pairs with incident regular flux in Wb. A trace c has radial
    field n(n+1)c/r_c². The dimensionless path moments integrate
    W = -rhat x grad_Omega Y north to south, including the sign
    of each current. edge_path tests every nonconstant load phase.
    """
    r0, ri = chart["r0"], chart["ri"]
    a = chart["physical_tie"]
    if not np.all((0 < a) & (a < 1)):
        raise ValueError("Use a nonempty tied belt at every apex longitude.")
    phi = np.radians(chart["phi"])
    active = [i for i, item in enumerate(items) if item[0] in ("tied", "sheet_tied")]
    count = len(active)
    n = np.asarray(basis.n)
    # h vanishes outside the last tied sheet. A sheet_tied ampere
    # goes north to south, regular tied current follows B instead.
    profiles = [items[i] for i in active]
    max_index = max(p.index for kind, p, _, _ in profiles if kind == "tied")
    amplitude = np.empty((len(phi), count))
    coeff = np.zeros((max_index + 2, count))
    for j, (kind, p, m, phase) in enumerate(profiles):
        amplitude[:, j] = (np.cos if phase == "cos" else np.sin)(m * phi)
        if kind == "sheet_tied":
            coeff[0, j] = 1
        else:
            coeff[:, j] = leg.legint(np.eye(max_index + 1)[p.index], lbnd=1) / 2

    def circulation(q):
        h = leg.legvander(2 * q - 1, len(coeff) - 1) @ coeff
        return h * amplitude

    # Integrating grad phi . grad Y on r_c gives the W moment
    # of a unit southward strip. Use the same rule below and above.
    u, w = _unit_gauss(rows)
    curve = np.zeros((len(phi), len(n)))
    path = np.zeros((len(items), len(n)))
    for side in (-1, 1):
        cut = crossing_patch(chart, r0, side, "tied", u, w)
        _, gradient = _basis_values(basis, cut["grid"])
        moment = np.einsum("ij,ijk->jk", cut["gp"][1:], gradient)
        moment *= (cut["area"] / r0)[:, None]
        curve += moment.reshape(rows, len(phi), -1).sum(axis=0)
        path[active] += circulation(u[:, None] ** 2).reshape(-1, count).T @ moment
    phase = np.arange(1, load_order + 1)[:, None] * phi
    tests = np.stack((np.cos(phase), np.sin(phase)), axis=1).reshape(-1, len(phi))
    edge_path = tests @ curve

    # Dimensionless height above r_c. Resolve small heights without
    # subtracting nearby apex radii. Spherical elements extend to the
    # highest arc, each longitude contributes only up to its own apex.
    top = r0 * a**2 / (1 - a**2)
    edges = r0 * np.expm1(np.linspace(0, np.log1p(top.max() / r0), intervals + 1))
    gram = np.zeros((count, count))
    rhs = np.zeros((intervals * order + 1, len(n) + 1, count))
    incident = np.zeros((count, len(n)))
    decaying = np.zeros_like(incident)
    v, weights = _unit_gauss(max(order + 2, 2 * max_index + 4, 9))
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        # The latitude range vanishes as sqrt(L_tie - r).
        # Integrate in this variable at each longitude, also
        # when its apex lies just beyond a panel boundary.
        start = np.sqrt(np.maximum(top - low, 0))
        width = start - np.sqrt(np.maximum(top - high, 0))
        for z, weight in zip(v, weights, strict=True):
            x = start - z * width
            height = np.minimum(top, low) + z * width * (start + x)
            dr = 2 * x * width * weight
            R = r0 + height
            limit = np.arcsin(x / np.sqrt(r0 + top))
            angle = u[:, None] * limit
            r = np.broadcast_to(R, angle.shape)
            q = (height + r0 * np.sin(angle) ** 2) / (R * a**2)
            h = circulation(q).reshape(-1, count)
            measure = w[:, None] * limit * dr * (2 * np.pi / len(phi))
            f, df = _radial_basis(edges, order, height)
            for side in (-1, 1):
                e, er, ea, ep = _direction(chart, side, r, angle)
                normal = np.cross(e + r[..., None] * er, r[..., None] * ea)
                jac = np.sum(normal * ep, axis=-1) * r
                if np.any(-side * jac <= 0):
                    raise ValueError("Exterior tube chart changed orientation.")
                gp = (normal / jac[..., None]).reshape(-1, 3)
                volume = (measure * abs(jac)).ravel()
                current = h * volume[:, None]
                gram += (current.T * np.sum(gp**2, axis=1)) @ h

                unit = e.reshape(-1, 3)
                grid = _grid(unit)
                lon = np.radians(grid.phi)
                east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
                Y, gradient = _basis_values(basis, grid)
                radial = np.sum(gp * unit, axis=1)
                angular = np.sum(gp * np.cross(east, unit), axis=1)[:, None] * gradient[0]
                angular += np.sum(gp * east, axis=1)[:, None] * gradient[1]
                normal = radial[:, None] * Y
                # Test B_r and B_t of regular and decaying harmonics.
                ratio = r.reshape(-1, 1) / r0
                incident += current.T @ ((n * normal + angular) * ratio ** (n - 1))
                decaying += current.T @ (((n + 1) * normal - angular) * ratio ** (-n - 2))

                # Test d_r psi Y + psi grad_Omega Y / r. The angular
                # constant is required for the mean radial field.
                for j in np.flatnonzero(np.any(f, axis=0) | np.any(df, axis=0)):
                    d = np.tile(df[:, j], rows)
                    value = np.tile(f[:, j] / R, rows)
                    rhs[j, 0] += (d * radial) @ current
                    rhs[j, 1:] += (normal * d[:, None] + angular * value[:, None]).T @ current

    projected = _gradient_gram(r0, edges, order, np.r_[0, n], rhs)
    H = np.zeros((len(items), len(items)))
    H[np.ix_(active, active)] = MU0 * ri * ((gram + gram.T) / 2 - projected)
    F = np.zeros_like(path)
    C = np.zeros_like(path.T)
    F[active] = incident * ((n + 1) / r0**2)
    # A decaying test links this regular trace through the full
    # spherical field energy G = 4 pi n(n+1) / (mu0 r_c).
    C[:, active] = (decaying * (MU0 * ri / (4 * np.pi * r0 * (n + 1)))).T
    return dict(H=H, C=C, F=F, path=path, edge_path=edge_path)
