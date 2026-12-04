"""Test the smooth upper gradient independently of the magnetic solve.

Construct an ideal gap electric field with exactly the two prescribed
tangential traces. Its curl need not be force-free: it supplies an upper
bound on the switch-rate magnetic norm, not an alternative rate.
Coordinates and fields use the switch problem's nondimensional units.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from kompe import SHBasis, gauss_legendre_grid
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def upper_voltage(points, main, coeff, seed, drives):
    """Evaluate Phi=beta² psi and g such that grad_S Phi=beta g."""
    _, _, yb, gb = spherical_arrays(points, main)
    _, _, y, grad = spherical_arrays(points, seed)
    br = (main.n + 1) * OUTER ** (-main.n - 2) * coeff
    beta, psi = yb @ br, y @ drives
    g = (2 * (gb @ br)[..., None] * psi[:, None] + beta[:, None, None] * (grad @ drives)) / OUTER
    return beta[:, None] ** 2 * psi, g


def lift_spectra(main, coeff, seed, drives, grid_degree):
    """Separate the IGRF radial powers in the three harmonics of E."""
    grid = gauss_legendre_grid(grid_degree)
    a, v = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    n = np.column_stack((np.sin(a) * np.cos(v), np.sin(a) * np.sin(v), np.cos(a)))
    _, g = upper_voltage(n, main, coeff, seed, drives)
    _, _, y, grad = spherical_arrays(n, main)
    # Products have angular degree at most 2*13+8. A constant normal E
    # has zero curl; it does not enter the field norm below.
    degree = 2 * main.max_degree + seed.max_degree
    modes = SHBasis(degree, degree, legendre_method="scipy")
    ell = modes.n
    N, omega = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    wg = grid.area_weights[:, None, None] * g
    radial, tangent = [], []
    for p in range(1, main.max_degree + 1):
        c = np.where(main.n == p, coeff, 0)
        # B_r=(p+1)Yc r^(-p-2); B_t=-grad(Y)c r^(-p-2).
        normal = np.einsum("pci,pc->pi", wg, grad @ c)
        radial.append(source_pairings(n, modes, normal, method="ducc") / omega[:, None])
        et = ((p + 1) * (y @ c))[:, None, None] * wg
        tangent.append(
            source_pairings(n, modes, et, vector=True, method="ducc") / (N * omega)[:, None]
        )
    return modes, np.array(radial), np.array(tangent)


def curl_coefficients(r, modes, radial, tangent):
    """Curl of h(r)[A Y n + P grad Y + T n×grad Y], for linear h."""
    h = (r - INNER) / (OUTER - INNER)
    p = np.arange(1, len(radial) + 1)
    power = r ** (-p - 2)
    # Derivative of r h r^(-p-2), including the spherical metric.
    derivative = power * (r / (OUTER - INNER) - (p + 1) * h)
    Br = (
        -modes.n[:, None]
        * (modes.n + 1)[:, None]
        * np.einsum("p,pli->li", h * power, tangent[:, 1])
        / r
    )
    cf, df = np.einsum("p,pcli->cli", derivative, tangent) / r
    return Br, -df, cf - np.einsum("p,pli->li", h * power, radial) / r


def measure(solution, output):
    """Check both traces, ideality, curl and the magnetic bound."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["drives", "magnetic_work"])
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    drives = s["drives"]
    field = igrf_snapshot()

    def electric(x):
        r = np.linalg.norm(x, axis=1)
        n = x / r[:, None]
        _, g = upper_voltage(x, main, c, seed, drives)
        B = field(x)[0]
        return (
            (r - INNER)[:, None, None]
            / (OUTER - INNER)
            * np.cross(np.cross(n[..., None], g, axis=1), B[..., None], axis=1)
        )

    # Locate the grazing curve on the actual upper sphere.
    def direction(theta, phi):
        return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])

    def br(theta, phi):
        n = direction(theta, phi)
        return field(OUTER * n)[0] @ n

    roots = np.array(
        [
            direction(brentq(br, 0.2, np.pi - 0.2, args=(phi,)), phi)
            for phi in 2 * np.pi * np.arange(12) / 12
        ]
    )
    radii = np.linspace(INNER, OUTER, len(roots))
    x = radii[:, None] * roots
    B, E = field(x)[0], electric(x)
    ideality = np.max(abs(np.einsum("pc,pci->pi", B, E))) / (
        np.linalg.norm(B, axis=1).max() * abs(E).max()
    )
    tip = electric(OUTER * roots)
    tip_normal = np.einsum("pc,pci->pi", roots, tip)
    grazing_ratio = abs(tip - roots[..., None] * tip_normal[:, None]).max() / abs(tip).max()
    # Off the grazing curve, check the prescribed trace with ordinary
    # Cartesian differences of Phi on rays from the centre.
    n = roots + [0, 0, 0.35]
    n /= np.linalg.norm(n, axis=1)[:, None]
    upper = electric(OUTER * n)
    upper -= n[..., None] * np.einsum("pc,pci->pi", n, upper)[:, None]
    volts = []
    step = 2e-5
    for u in np.eye(3):
        vp, _ = upper_voltage(OUTER * n + step * u, main, c, seed, drives)
        vm, _ = upper_voltage(OUTER * n - step * u, main, c, seed, drives)
        volts.append((vp - vm) / (2 * step))
    upper_error = np.linalg.norm(upper - np.stack(volts, axis=1)) / np.linalg.norm(upper)

    grams = []
    for grid_degree in (36, 40):
        modes, radial, tangent = lift_spectra(main, c, seed, drives, grid_degree)
        N, omega = modes.n * (modes.n + 1), 4 * np.pi / (2 * modes.n + 1)
        for radial_order in (8, 16):
            q, w = leggauss(radial_order)
            gram = np.zeros((len(drives.T), len(drives.T)))
            for r, weight in zip((OUTER + INNER + (OUTER - INNER) * q) / 2, w, strict=True):
                D = curl_coefficients(r, modes, radial, tangent)
                for f, norm in zip(D, (omega, omega * N, omega * N), strict=True):
                    gram += weight * r**2 * (OUTER - INNER) / 2 * (f.T @ (norm[:, None] * f))
            grams.append(gram)

    # Check signs and normalization off-grid by differentiating physical
    # Cartesian E independently of the harmonic curl.
    _, n, y, grad = spherical_arrays(x, modes)
    exact = []
    for r, ni, yi, gi in zip(radii, n, y, grad, strict=True):
        normal, cf, df = curl_coefficients(r, modes, radial, tangent)
        exact.append(
            ni[:, None] * (yi @ normal) + gi @ cf + np.cross(ni[:, None], gi @ df, axis=0)
        )
    errors = []
    for delta in (1e-3, 2.5e-4, 6.25e-5):
        dx, dy, dz = [
            (electric(x + delta * u) - electric(x - delta * u)) / (2 * delta) for u in np.eye(3)
        ]
        curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
        errors.append(np.linalg.norm(curl - exact) / np.linalg.norm(exact))
    end_curl = [abs(curl_coefficients(r, modes, radial, tangent)[0]).max() for r in (INNER, OUTER)]
    ratios = eigvalsh(s["magnetic_work"][-1], grams[-1])
    write_packet(
        output,
        dict(
            curl_gram=grams,
            switch_gram=s["magnetic_work"][-1],
            switch_to_lift_energy=ratios,
            grazing_direction=roots,
            grazing_normal_E=tip_normal,
            cartesian_curl_relative_error=errors,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            envelope="linear between the two spheres",
            angular_radial_orders=[[k, j] for k in (36, 40) for j in (8, 16)],
            ideality_relative=float(ideality),
            grazing_tangent_relative=float(grazing_ratio),
            upper_gradient_relative=float(upper_error),
            lower_electric_max=float(abs(electric(INNER * n)).max()),
            boundary_normal_curl_max=[float(v) for v in end_curl],
            cartesian_curl_steps=[1e-3, 2.5e-4, 6.25e-5],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solution", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.solution, args.output)
