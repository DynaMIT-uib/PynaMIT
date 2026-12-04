"""Resolve cap-current energy against an independent dipole primitive.

For axisymmetric alpha(psi), b_phi=F(psi)/(r*sin(theta)), where
dF/dpsi=alpha and F(0)=0. On a dipole cap psi=cos(a)^2/R and
beta(a)=sin(a)*alpha, so F(a)=2/R*integral_a^(pi/2) beta(u)*cos(u) du.
No surface Poisson solve or fitted magnetic coefficients enter this
reference. Paired cap currents continue with constant F through the
closed belt. This isolates the shell scalar trial at fixed geometry,
source and current coordinates; it is not a new coupled solution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from current_basis import CapPolynomials
from scipy.linalg import eigvalsh
from scipy.sparse import csc_array
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_tube_field import prepare_tube_geometry
from shell_current import shell_toroidal_form
from toroidal_coordinate_check import dipole


def cap_energy(radius, cap, selected, order):
    """Integrate the exact field, including its closed belt."""
    z, w = roots_legendre(order)

    def primitive(a):
        half = (np.pi / 2 - np.asarray(a)) / 2
        u = np.pi / 2 - half[:, None] * (1 - z)
        beta = cap.values(u.ravel(), phases=[0])[:, selected, 0]
        beta = beta.reshape(*u.shape, len(selected))
        return 2 / OUTER * half[:, None] * np.einsum("q,iq,iqf->if", w, np.cos(u), beta)

    # Split the independent field integral, not the physical source.
    edges = np.pi / 2 * np.sin(np.linspace(0, np.pi / 2, 33)) ** 2
    half = np.diff(edges) / 2
    a = (edges[:-1, None] + half[:, None] * (1 + z)).ravel()
    weight = (half[:, None] * w).ravel()
    c = np.sqrt(1 - radius / OUTER)
    F = primitive(a)
    weight *= 4 * np.pi * np.tan(a) / np.sqrt(c**2 + radius / OUTER * np.sin(a) ** 2)
    result = F.T @ (weight[:, None] * F)
    F0 = primitive(np.array([0.0]))[0]
    return result + 4 * np.pi * np.arctanh(c) * np.outer(F0, F0)


def cap_fourier_energy(radius, cap, selected, m, order):
    """One northern cap and sheet, from the sphere Green function.

    With t=log(tan(theta/2)), the Fourier-m Poisson equation becomes
    (-d_t^2+m^2) psi = r^2*j_r*sin(theta)^2. Its pole-regular Green
    function is exp(-m*abs(t-t'))/(2*m). Integrate each source at the
    observation angle so that no quadrature cell straddles its kink.
    The cosine phase contributes integral cos(m*phi)^2 dphi = pi.
    """
    z, w = roots_legendre(order)
    c, s = np.sqrt(1 - radius / OUTER), np.sqrt(radius / OUTER)

    def conformal(a):
        return np.log(s * np.cos(a) / (1 + np.sqrt(c**2 + s**2 * np.sin(a) ** 2)))

    def current(a):
        beta = cap.values(np.asarray(a).ravel(), phases=[2 * m - 1])[:, selected, 0]
        return 2 / OUTER * np.cos(np.asarray(a).ravel())[:, None] * beta

    def potential(a):
        a = np.asarray(a)
        t = conformal(a)
        result = np.zeros((len(a), len(selected) + 1))
        for start, end in ((np.zeros_like(a), a), (a, np.full_like(a, np.pi / 2))):
            half = (end - start) / 2
            u = start[:, None] + half[:, None] * (1 + z)
            source = current(u).reshape(*u.shape, len(selected))
            kernel = np.exp(-m * abs(t[:, None] - conformal(u))) / (2 * m)
            result[:, :-1] += np.einsum("iq,iqf,iq->if", kernel, source, half[:, None] * w)
        result[:, -1] = np.exp(-m * abs(t - conformal(0))) / (2 * m * OUTER**2)
        return result

    edges = np.pi / 2 * np.sin(np.linspace(0, np.pi / 2, 33)) ** 2
    half = np.diff(edges) / 2
    a = (edges[:-1, None] + half[:, None] * (1 + z)).ravel()
    weight = (half[:, None] * w).ravel()
    result = np.zeros((len(selected) + 1, len(selected) + 1))
    result[:-1] = np.pi * current(a).T @ (weight[:, None] * potential(a))
    result[-1] = np.pi / OUTER**2 * potential(np.array([0.0]))[0]
    return result


def main():
    """Hold cap profiles fixed while refining their field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=56)
    parser.add_argument("--m", type=int, default=0)
    parser.add_argument("--reference-orders", nargs=2, type=int, default=[80, 120])
    parser.add_argument("--intervals", nargs="+", type=int, default=[64, 128, 192, 256])
    parser.add_argument(
        "--radii", nargs="+", type=float, default=[1.020299984161477, 1.377103703015004]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing evidence; use a fresh output.")
    geometry = {
        region: prepare_tube_geometry(dipole, region, degree=20, along_degree=16, longitudes=4)
        for region in ("closed", "cap")
    }
    cap = CapPolynomials(args.degree, args.m, coordinate="angle")
    selected = [0, args.degree // 2, args.degree]
    width = 2 * args.m + 1
    size = (args.degree + 1) * width
    fields = len(selected) + bool(args.m)
    regular = np.zeros((3 * size + 2 * width, fields))
    phase = 2 * args.m - 1 if args.m else 0
    for field, index in enumerate(selected):
        regular[size + index * width + phase, field] = 1
        if not args.m:
            regular[2 * size + index, field] = 1
    if args.m:
        regular[3 * size + phase, -1] = 1
    coordinates = dict(
        degree=args.degree,
        m=args.m,
        regular=csc_array(regular),
        logarithmic=csc_array((1, fields)),
        cap_basis=cap,
    )
    rows = []
    for radius in args.radii:
        coarse, exact = (
            cap_fourier_energy(radius, cap, selected, args.m, order)
            if args.m
            else cap_energy(radius, cap, selected, order)
            for order in args.reference_orders
        )
        scale = np.sqrt(np.diag(exact))
        metric = exact / scale[:, None] / scale[None, :]
        quadrature = eigvalsh((exact - coarse) / scale[:, None] / scale[None, :], metric)
        for intervals in args.intervals:
            H, source = shell_toroidal_form(
                geometry,
                coordinates,
                radius,
                (intervals, args.m, max(8, 2 * args.m + 8), 16),
                poisson_rtol=1e-12,
            )
            observed = H(np.eye(fields))
            difference = (observed - exact) / scale[:, None] / scale[None, :]
            row = dict(
                radius=radius,
                intervals=intervals,
                analytic_quadrature_change=quadrature[[0, -1]].tolist(),
                relative_mixed_energy_error=eigvalsh(difference, metric)[[0, -1]].tolist(),
                relative_diagonal_error=(np.diag(observed) / np.diag(exact) - 1).tolist(),
                observed_gram=observed.tolist(),
                analytic_gram=exact.tolist(),
                net_current=source.net_source.tolist(),
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    sources = [
        Path(__file__),
        *(
            Path(__file__).parent / name
            for name in (
                "shell_current.py",
                "surface_form.py",
                "boundary_current.py",
                "current_basis.py",
            )
        ),
        Path("scripts/tools/check_igrf_tube_field.py"),
    ]
    report = dict(
        scope=__doc__,
        selected_cap_indices=selected,
        degree=args.degree,
        m=args.m,
        reference_orders=args.reference_orders,
        results=rows,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
