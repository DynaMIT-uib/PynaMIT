"""Independent radial-energy benchmark for closed polynomial FACs.

For a unit dipole, psi=sin(theta)^2/r and alpha=P_p((2/psi-a-R)/(R-a)).
Inside the closed belt, b_phi=F(psi)/(r*sin(theta)), F'=alpha and
F(1/R)=0. Elsewhere b=0. This solves curl(b)=alpha*B0 directly and
has no separating sheet. The squared field is integrated without a
surface Green kernel, current projection or saved interpolation.
It diagnoses the radial rule, not an IGRF or boundary-loaded trajectory.
The optional logarithmic remainder uses the same analytic primitive
and removed Legendre moments as the conditioned physical current basis.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legval
from scipy.integrate import quad, quad_vec
from scipy.linalg import eigvalsh
from scipy.special import eval_legendre, roots_legendre, xlogy
from scripts.tools.check_igrf_currents import INNER, OUTER


def closed_flux(psi, degree, *, order, log_remainder=False):
    """Primitive F'=alpha, with F(1/R)=0 and an analytic logarithm."""
    z, w = roots_legendre(order)
    # Integrate F'=alpha from psi0 without subtracting large closed
    # polynomial antiderivatives near psi=psi0.
    width = psi - 1 / OUTER
    flux = 1 / OUTER + width[:, None] * (z + 1) / 2
    coordinate = (2 / flux - INNER - OUTER) / (OUTER - INNER)
    if log_remainder:
        ell = np.arange(1, degree + 1)
        projection = np.r_[1.0, (2 * ell + 1) / (ell * (ell + 1))]
        alpha = legval(coordinate, projection)
    else:
        alpha = eval_legendre(degree, coordinate)
    F = width / 2 * (alpha @ w)
    if log_remainder:
        # Retain the logarithm with its first degree+1 Legendre moments
        # removed, as in CurrentBasis. Its primitive is analytic; no
        # pointwise quadrature of the logarithmic endpoint is needed.
        F += xlogy(width, OUTER**2 * width / (OUTER - INNER)) - psi * np.log1p(OUTER * width)
        F *= (degree + 1) / np.sqrt(2)
    return F


def shell_energy(radius, degree, *, order, log_remainder=False):
    """Integrate the analytic b_phi field over a radial sphere."""
    z, w = roots_legendre(order)
    c = np.sqrt(1 - radius / OUTER)
    if log_remainder:
        # The even field is integrated in squared distance from its
        # logarithmic interface, without shifting the endpoint.
        s = (z + 1) / 2
        mu, measure = c * (1 - s**2), 2 * c * s * w
    else:
        mu, measure = c * z, c * w
    F = closed_flux((1 - mu**2) / radius, degree, order=order, log_remainder=log_remainder)
    return 2 * np.pi * np.sum(measure * F**2 / (1 - mu**2))


def shell_gram(radius, degrees, *, order, logarithm):
    """All mixed polynomial/logarithm energies in the same dipole."""
    z, w = roots_legendre(order)
    c, s = np.sqrt(1 - radius / OUTER), (z + 1) / 2
    mu, measure = c * (1 - s**2), 2 * c * s * w
    psi = (1 - mu**2) / radius
    fields = [
        np.sqrt((2 * degree + 1) / 2) * closed_flux(psi, degree, order=order) for degree in degrees
    ]
    if logarithm:
        fields.append(closed_flux(psi, max(degrees), order=order, log_remainder=True))
    fields = np.array(fields)
    return (fields * (2 * np.pi * measure / (1 - mu**2))) @ fields.T


def main():
    """Compare radial rules against independent adaptive integration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, nargs="+", default=[0, 3, 5])
    parser.add_argument("--angular-orders", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--radial-orders", type=int, nargs="+", default=[8, 12, 20, 28])
    parser.add_argument(
        "--log-remainder",
        action="store_true",
        help="Test the actual orthogonalized logarithmic current, not a plain logarithm.",
    )
    parser.add_argument(
        "--mixed", action="store_true", help="Keep all polynomial/log cross terms."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    if min(args.degrees) < 0 or min(*args.angular_orders, *args.radial_orders) < 1:
        parser.error("Use nonnegative degrees and positive quadrature orders.")
    rows = []
    if args.mixed:
        references = []
        for order in args.angular_orders:
            gram, error = quad_vec(
                lambda t, order=order: (
                    2
                    * t
                    * shell_gram(
                        OUTER - t**2, args.degrees, order=order, logarithm=args.log_remainder
                    )
                ),
                0,
                np.sqrt(OUTER - INNER),
                epsabs=0,
                epsrel=1e-11,
            )
            references.append(
                dict(angular_order=order, gram=gram.tolist(), quadrature_estimate=error)
            )
        reference = np.array(max(references, key=lambda row: row["angular_order"])["gram"])
        rules = []
        for order in args.radial_orders:
            z, w = roots_legendre(order)
            t = np.sqrt(OUTER - INNER) * (z + 1) / 2
            grams = [
                shell_gram(
                    OUTER - x**2,
                    args.degrees,
                    order=max(args.angular_orders),
                    logarithm=args.log_remainder,
                )
                for x in t
            ]
            gram = np.einsum("r,rij->ij", np.sqrt(OUTER - INNER) * t * w, grams)
            relative = eigvalsh(gram - reference, reference)
            rules.append(
                dict(
                    radial_order=order,
                    gram=gram.tolist(),
                    relative_form_extremes=relative[[0, -1]].tolist(),
                )
            )
            print(
                "Completed mixed radial order",
                order,
                "relative form",
                relative[[0, -1]],
                flush=True,
            )
        rows.append(
            dict(
                polynomial_degrees=args.degrees,
                logarithm_degree=max(args.degrees) if args.log_remainder else None,
                references=references,
                radial_rules=rules,
            )
        )
    for degree in [] if args.mixed else args.degrees:
        references = []
        for order in args.angular_orders:
            value, error = quad(
                lambda t, degree=degree, order=order: (
                    2
                    * t
                    * shell_energy(
                        OUTER - t**2, degree, order=order, log_remainder=args.log_remainder
                    )
                ),
                0,
                np.sqrt(OUTER - INNER),
                epsabs=0,
                epsrel=1e-10,
            )
            references.append(dict(angular_order=order, energy=value, quadrature_estimate=error))
        reference = max(references, key=lambda row: row["angular_order"])["energy"]
        rules = []
        for order in args.radial_orders:
            z, w = roots_legendre(order)
            t = np.sqrt(OUTER - INNER) * (z + 1) / 2
            energy = np.sqrt(OUTER - INNER) * np.sum(
                t
                * w
                * [
                    shell_energy(
                        OUTER - x**2,
                        degree,
                        order=max(args.angular_orders),
                        log_remainder=args.log_remainder,
                    )
                    for x in t
                ]
            )
            rules.append(
                dict(
                    radial_order=order,
                    energy=float(energy),
                    relative_error=float((energy - reference) / reference),
                )
            )
        rows.append(
            dict(closed_polynomial_degree=degree, references=references, radial_rules=rules)
        )
        print("Completed analytic closed-current degree", degree, flush=True)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=rows,
        executed_source=Path(__file__).read_text(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
