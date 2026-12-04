"""Bound the IGRF magnetic switch from its electric boundary data alone.

Every E = v × B0 with the prescribed tangential traces gives an upper
bound ||curl E||² on the force-free switch norm. Vary v in the interior
to tighten the bound; no circuit, magnetic rate or FAC enters this fit.
v is an electric-field parametrization, not an exterior fluid state.
Use the nondimensional units of the magnetic solve.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from ideal_gradient_lift import upper_voltage
from kompe import SHBasis, gauss_legendre_grid
from numpy.polynomial import legendre
from scipy.linalg import solve
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def angular_fields(points, weights, drives):
    """Schmidt coefficients of B0 and the prescribed outer v = n × g."""
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    # The rotation derivative n × grad_Omega preserves harmonic degree.
    degree = main.max_degree + seed.max_degree
    modes = SHBasis(degree, degree, min_degree=0, legendre_method="scipy")
    _, _, y, _ = spherical_arrays(points, modes, include_gradient=False)
    analysis = (2 * modes.n[:, None] + 1) / (4 * np.pi) * (y.T * weights)
    _, g = upper_voltage(points, main, c, seed, drives)
    velocity = np.cross(points[..., None], g, axis=1)
    # Differentiating a degree-l exterior solid harmonic gives degree
    # l+1; each Cartesian field component then scales as r^(-l-2).
    b_modes = (modes.n >= 2) & (modes.n <= main.max_degree + 1)
    b = analysis[b_modes] @ igrf_snapshot()(points)[0]
    v = (analysis @ velocity.reshape(len(points), -1)).reshape(-1, 3, drives.shape[1])
    return modes, b_modes, b, v


def background(radius, n, y, gradient, degree, coeff):
    """B0 and its Cartesian Jacobian J_ij = d_j B_i at one radius."""
    c = radius ** (-degree - 1.0)[:, None] * coeff
    radial = y @ ((-degree - 1)[:, None] * c)
    return y @ c, ((gradient @ c).swapaxes(1, 2) + radial[:, :, None] * n[:, None, :]) / radius


def envelopes(radius, count):
    """Zero-trace polynomials (1-x²) P_k(x) and radial derivatives."""
    x = 2 * (np.asarray(radius) - INNER) / (OUTER - INNER) - 1
    p = legendre.legvander(x, count - 1).reshape((*x.shape, count))
    dp = np.moveaxis(legendre.legval(x, legendre.legder(np.eye(count))), 0, -1)
    x = x[..., None]
    return (1 - x**2) * p, ((1 - x**2) * dp - 2 * x * p) * 2 / (OUTER - INNER)


def curl_ideal(B, J, v, dv):
    """curl(v × B) = (B·grad)v - B div(v) - (v·grad)B, since div B=0."""
    return (
        np.einsum("pj,pijd->pid", B, dv)
        - B[..., None] * np.einsum("piid->pd", dv)[:, None]
        - J @ v
    )


def volume_rule(angular, radial):
    """Separate solid-angle and r² dr measures on the spherical gap."""
    grid = gauss_legendre_grid(angular)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    n = np.column_stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)))
    x, w = legendre.leggauss(radial)
    r = INNER + (x + 1) * (OUTER - INNER) / 2
    return n, grid.area_weights, r, w * r**2 * (OUTER - INNER) / 2


def velocity_on_sphere(y, gradient, coeff):
    """Cartesian v and its unit-sphere gradient on each drive."""
    v = y @ coeff.reshape(len(coeff), -1)
    dv = (gradient @ coeff.reshape(len(coeff), -1)).reshape(len(y), 3, 3, -1)
    return v.reshape(len(y), 3, -1), dv.swapaxes(1, 2)


def switch_work(spectra, rule, degree, radial_count, *, witness=None):
    """Assemble the curl work or measure curls of fixed witnesses."""
    modes, b_modes, bc, vc = spectra
    n, weight, radii, wr = volume_rule(*rule)
    _, _, y, gradient = spherical_arrays(n, modes)
    yb, gb = y[:, b_modes], gradient[:, :, b_modes]
    v0, dv0 = velocity_on_sphere(y, gradient, vc)
    sel = modes.n <= degree
    y, gradient = y[:, sel], gradient[:, :, sel]
    nd = vc.shape[-1]
    count = 3 * y.shape[1]
    if witness is None:
        work = np.zeros((nd + radial_count * count,) * 2)
    else:
        # Measure each combined field independently of the fitted Gram.
        additions = [[velocity_on_sphere(y, gradient, ck) for ck in coef] for coef in witness]
        work = np.zeros((len(witness), nd, nd))
    for r, weight_r in zip(radii, wr, strict=True):
        B, J = background(r, n, yb, gb, modes.n[b_modes], bc)
        h, dh = (r - INNER) / (OUTER - INNER), 1 / (OUTER - INNER)
        f, df = envelopes(r, radial_count)
        v = h * v0
        dv = h / r * dv0 + dh * v0[:, :, None, :] * n[:, None, :, None]
        if witness is not None:
            for i, shapes in enumerate(additions):
                vi, dvi = v.copy(), dv.copy()
                for fk, dk, (u, du) in zip(f, df, shapes, strict=True):
                    vi += fk * u
                    dvi += fk / r * du + dk * u[:, :, None, :] * n[:, None, :, None]
                curl = curl_ideal(B, J, vi, dvi)
                work[i] += weight_r * np.einsum("p,pci,pcj->ij", weight, curl, curl)
            continue

        # For v = f(r) Y e_j the two curls multiply f and f'.
        eye = np.eye(3)[None, :, None, :]
        gt = gradient.swapaxes(1, 2) / r
        a = eye * (gt @ B[:, :, None])[:, None, :, :] - B[:, :, None, None] * gt[:, None]
        a -= J[:, :, None, :] * y[:, None, :, None]
        b = eye * (n * B).sum(1)[:, None, None, None] - B[:, :, None, None] * n[:, None, None, :]
        b = b * y[:, None, :, None]
        local = np.concatenate(
            (curl_ideal(B, J, v, dv), a.reshape(len(n), 3, -1), b.reshape(len(n), 3, -1)), axis=2
        )
        local = (local * np.sqrt(weight)[:, None, None]).reshape(3 * len(n), -1)
        g = weight_r * (local.T @ local)
        i, j = slice(nd, nd + count), slice(nd + count, None)
        work[:nd, :nd] += g[:nd, :nd]
        cross = np.kron(f, g[:nd, i]) + np.kron(df, g[:nd, j])
        work[:nd, nd:] += cross
        work[nd:, :nd] += cross.T
        mixed = np.kron(np.outer(f, df), g[i, j])
        work[nd:, nd:] += (
            np.kron(np.outer(f, f), g[i, i]) + mixed + mixed.T + np.kron(np.outer(df, df), g[j, j])
        )
    return work


def measure(step, limits, output):
    """Compare electric and magnetic work on identical drives."""
    pr = {}
    s, sm = read_arrays(step, pr, keys=["drives", "magnetic_work", "sizes"])
    o, om = read_arrays(limits, pr, keys=["drives", "sizes", "fixed_drive", "required_rate_gram"])
    assert om["step_sha256"] == sm["sha256"]
    np.testing.assert_array_equal(s["drives"], o["drives"])
    np.testing.assert_array_equal(s["sizes"], o["sizes"])
    levels = [(2, 1), (4, 2), (6, 3), (8, 4), (8, 6), (10, 4), (12, 4), (12, 6)]
    degree, radial = levels[-1]
    fit_rule, check_rule = (36, 16), (40, 24)
    n, w, _, _ = volume_rule(*check_rule)
    spectra = angular_fields(n, w, s["drives"])
    ells = spectra[0].n
    ell = ells[ells <= degree]
    nd = s["drives"].shape[1]
    work = switch_work(spectra, fit_rule, degree, radial)
    coeff = np.zeros((len(levels) + 1, radial, len(ell), 3, nd))
    fitted = [work[:nd, :nd]]
    for i, (lmax, kmax) in enumerate(levels, 1):
        keep = np.broadcast_to(ell[None, :, None] <= lmax, (kmax, len(ell), 3)).ravel()
        idx = np.flatnonzero(keep)
        block = work[np.ix_(nd + idx, nd + idx)]
        rhs = work[nd + idx, :nd]
        scale = np.sqrt(np.diag(block))
        # Rescale coordinates, without an energy penalty or cutoff.
        x = (
            solve(block / np.outer(scale, scale), -rhs / scale[:, None], assume_a="pos")
            / scale[:, None]
        )
        coeff[i].reshape(-1, nd)[idx] = x
        fitted.append(work[:nd, :nd] + rhs.T @ x)
    measured = switch_work(spectra, check_rule, degree, radial, witness=coeff)
    write_packet(
        output,
        dict(
            levels=[(0, 0), *levels],
            velocity_coefficients=coeff,
            degree=ell,
            order=spectra[0].m[ells <= degree],
            drives=s["drives"],
            fixed_drive=o["fixed_drive"],
            sizes=s["sizes"],
            fitted_gram=fitted,
            measured_gram=measured,
            magnetic_gram=s["magnetic_work"],
            required_extra_gram=o["required_rate_gram"],
        ),
        dict(
            scope=__doc__,
            step_sha256=sm["sha256"],
            fit_rule=fit_rule,
            check_rule=check_rule,
            geometry_sha256=sm["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("step", "limits", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    measure(args.step, args.limits, args.output)
