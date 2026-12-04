"""Test magnetic surface energy as a function of the sphere Laplacian.

For A=-Delta_Omega, the two self-energy symbols are
  lower: a*A/sqrt(1+4*A), upper: 2*R*A/(sqrt(1+4*A)+1).
This is the same continuum solid-harmonic energy, not a changed load.
Fractional powers of a finite Galerkin operator introduce a spatial
approximation: they are not the exact projection of its continuum
fractional power. Check that approximation and resolvent quadrature
separately against independent analytic Legendre energy sums.

The isolated axisymmetric test keeps a continuous joined scalar at
mu=0, with a cusp or logarithmic slope. The auxiliary Laplacian retains
its constant mode; imposing the existing point gauge as a Dirichlet
boundary would change its fractional power. Mean-zero coordinates are
used only to remove that known gauge before the dense spectral oracle.
No spectrum is clipped, shifted or truncated. This is not an IGRF mass.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.surface_scalar import splines
from scalar_energy_check import legendre_reference
from scipy.linalg import eigh, solve
from scipy.special import roots_legendre, xlogy
from scripts.tools.check_igrf_currents import INNER, OUTER


def meridional_forms(intervals, *, degree=7, order=20):
    """Unit-sphere mass/stiffness in a complete joined m=0 space."""
    basis = splines(intervals, degree)
    edges = np.unique(basis.t)
    z, w = roots_legendre(order)
    q = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    weights = np.tile((np.diff(edges)[:, None] * w).ravel() * np.pi, 2)
    local = len(basis.c)
    B, D = np.zeros((2, 2 * len(q), 2 * local - 1))
    B[: len(q), :local] = basis(q)[:, ::-1]
    D[: len(q), :local] = -basis(q, nu=1)[:, ::-1]
    B[len(q) :, local - 1 :] = basis(q)
    D[len(q) :, local - 1 :] = basis(q, nu=1)
    mu = np.r_[-q, q]
    mass = B.T @ (weights[:, None] * B)
    stiffness = D.T @ ((weights * (1 - mu**2))[:, None] * D)
    fields = np.column_stack((abs(mu), xlogy(abs(mu), abs(mu)), mu**2, np.ones_like(mu)))
    coefficients = solve(mass, B.T @ (weights[:, None] * fields), assume_a="pos")
    coefficients[:, -1] = 1  # represent the known constant exactly
    projection = np.sqrt(np.sum(weights[:, None] * (B @ coefficients - fields) ** 2, axis=0))
    constant = np.ones(len(mass))
    # These coordinates shift an arbitrary pole-gauged scalar by its
    # spherical mean. Unlike point Dirichlet conditions, they retain
    # the true nonconstant spectrum of the closed sphere.
    mean = constant @ mass
    mean_free = np.eye(len(mass))[:, 1:] - constant[:, None] * (mean[1:] / mean.sum())
    values = coefficients[1:] - coefficients[0]
    return (
        mean_free.T @ mass @ mean_free,
        mean_free.T @ stiffness @ mean_free,
        values,
        projection,
        float(np.linalg.norm(stiffness @ constant) / np.linalg.norm(stiffness)),
    )


def spectral_gram(mass, stiffness, values):
    """Dense generalized eigensystem, used only as a small oracle."""
    eigenvalues, vectors = eigh(stiffness, mass)
    if eigenvalues[0] <= 0:
        raise ArithmeticError("The exact mean-zero sphere form must be positive.")
    modes = vectors.T @ mass @ values
    root = np.sqrt(1 + 4 * eigenvalues)
    symbols = np.array((INNER * eigenvalues / root, 2 * OUTER * eigenvalues / (root + 1)))
    return np.einsum("if,ig,ki->kfg", modes, modes, symbols), eigenvalues


def resolvent_gram(mass, stiffness, values, *, order, limits=(-24.0, 36.0)):
    """Positive shifted-Poisson integrals for both self energies.

    With s=exp(x), both forms use K*((1+s^2)*M+4*K)^-1*M.
    Their weights are respectively 2*a*ds/pi and
    4*R*s^2/(1+s^2)*ds/pi. Constants have zero work through K;
    no subtraction of large square-root terms is required.
    """
    z, w = roots_legendre(order)
    x = (limits[1] + limits[0]) / 2 + (limits[1] - limits[0]) * z / 2
    s, weights = np.exp(x), (limits[1] - limits[0]) * w / 2 * np.exp(x)
    gram = np.zeros((2, values.shape[1], values.shape[1]))
    rhs, test = mass @ values, values.T @ stiffness
    for scale, weight in zip(s, weights, strict=True):
        solved = solve((1 + scale**2) * mass + 4 * stiffness, rhs, assume_a="pos")
        work = test @ solved
        gram += (weight / np.pi * np.array((2 * INNER, 4 * OUTER * scale**2 / (1 + scale**2))))[
            :, None, None
        ] * work
    return gram


def main():
    """Separate spatial, source-integration and resolvent errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--integration-orders", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--resolvent-orders", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing evidence; use a new output.")
    reference, tail = legendre_reference(1048576)
    rows = []
    for intervals in args.intervals:
        for integration in args.integration_orders:
            before = perf_counter()
            M, K, values, projection, gauge = meridional_forms(intervals, order=integration)
            gram, spectrum = spectral_gram(M, K, values)
            scale = np.sqrt(np.diagonal(reference, axis1=1, axis2=2)[:, :3])
            difference = (gram - reference)[:, :3, :3] / scale[:, :, None] / scale[:, None, :]
            rules = []
            for order in args.resolvent_orders:
                observed = resolvent_gram(M, K, values, order=order)
                defect = (observed - gram)[:, :3, :3] / scale[:, :, None] / scale[:, None, :]
                rules.append(
                    dict(
                        order=order,
                        gram=observed.tolist(),
                        maximum_unit_diagonal_difference=np.max(abs(defect), axis=(1, 2)).tolist(),
                        raw_asymmetry=np.max(
                            abs(observed - observed.swapaxes(-1, -2)), axis=(1, 2)
                        ).tolist(),
                    )
                )
            row = dict(
                intervals=intervals,
                integration_order=integration,
                unknowns=len(M),
                gram=gram.tolist(),
                projection_L2_error=projection.tolist(),
                spectrum_extremes=spectrum[[0, -1]].tolist(),
                gauge_relative_defect=gauge,
                maximum_unit_diagonal_reference_difference=np.max(
                    abs(difference), axis=(1, 2)
                ).tolist(),
                resolvent_quadrature=rules,
                elapsed_seconds=perf_counter() - before,
            )
            rows.append(row)
            print(
                "completed",
                intervals,
                integration,
                "reference error",
                row["maximum_unit_diagonal_reference_difference"],
                "resolvent",
                rules[-1]["maximum_unit_diagonal_difference"],
                flush=True,
            )
    report = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        fields=["abs(mu)", "abs(mu)*log(abs(mu))", "mu^2", "1"],
        reference=reference.tolist(),
        reference_tail_bound=tail.tolist(),
        rows=rows,
        executed_source=Path(__file__).read_text(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        method_reference="https://arxiv.org/abs/1307.0888",
        full_model_accepted=False,
        adopted=False,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
