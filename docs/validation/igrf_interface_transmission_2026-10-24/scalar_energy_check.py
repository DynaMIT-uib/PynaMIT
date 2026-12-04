"""Independent full scalar-energy control across a slope interface.

The manufactured traces |cos(theta)| and |cos(theta)|*log|cos(theta)|
are continuous at the equator, with a slope jump or logarithmically
singular slope. Compare physical pair integrals with analytic Legendre
coefficients, mixed with cos(theta)^2 and a constant gauge. Neither
quadrature nor the trace contains a fitted harmonic kernel. This is
a scalar-form check, not IGRF acceptance.
"""

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import potential_surface_gram
from scipy.special import digamma, roots_legendre, xlogy
from scripts.tools.check_igrf_currents import INNER, OUTER


def interface_energy(order, *, split, graded=False):
    """Integrate full traces, resolving their actual source interface.

    Axisymmetry and reflection give dOmega_x=4*pi*dmu, mu in (0,1).
    At each target, d is the source chord and beta its tangent azimuth.
    Two exact chord breakpoints are where a source circle first/last
    crosses the equator. Within it, split beta at the exact crossing.
    Splits are quadrature only: the trace and energy law never change.
    Optional sine substitutions resolve the square-root edge where a
    source circle becomes tangent to the interface. They are exact
    coordinate changes with their Jacobians, not smoothed fields.
    """
    z, w = roots_legendre(order)
    if graded:
        theta = (z + 1) * np.pi / 4
        sine, cosine = np.sin(theta), np.cos(theta)
        mu, transverse_target = sine**2, cosine * np.sqrt(1 + sine**2)
        mu_weights = w * np.pi / 2 * sine * cosine
        nodes, weights = np.sin(z * np.pi / 2), w * np.pi / 2 * np.cos(z * np.pi / 2)
    else:
        mu, mu_weights = (z + 1) / 2, w / 2
        transverse_target = np.sqrt(1 - mu**2)
        nodes, weights = z, w
    result = np.zeros((2, 4, 4))
    pairs = 0
    for u, wu, tangent in zip(mu, mu_weights, transverse_target, strict=True):
        if split:
            # Rationalize the near breakpoint instead of subtracting
            # nearly equal numbers when the target approaches the join.
            edges = np.array(
                (0, np.sqrt(2) * u / np.sqrt(1 + tangent), np.sqrt(2 * (1 + tangent)), 2)
            )
        else:
            edges = np.array((0, 2))
        d = ((edges[:-1] + edges[1:])[:, None] + np.diff(edges)[:, None] * nodes).ravel() / 2
        wd = (np.diff(edges)[:, None] * weights).ravel() / 2
        normal = u * (1 - d**2 / 2)
        transverse = tangent * d * np.sqrt(1 - d**2 / 4)
        if split:
            crossing = abs(normal) < transverse
            beta = np.empty(len(d))
            beta[~crossing] = np.pi / 2
            beta[crossing] = np.arccos(-normal[crossing] / transverse[crossing])
            beta_edges = np.column_stack((np.zeros(len(d)), beta, np.full(len(d), np.pi)))
        else:
            beta_edges = np.broadcast_to((0, np.pi), (len(d), 2))
        phi = (
            (beta_edges[:, :-1] + beta_edges[:, 1:])[..., None]
            + np.diff(beta_edges, axis=1)[..., None] * nodes
        ) / 2
        wphi = np.diff(beta_edges, axis=1)[..., None] * weights / 2
        source = normal[:, None, None] + transverse[:, None, None] * np.cos(phi)
        difference = np.stack(
            (
                u - abs(source),
                xlogy(u, u) - xlogy(abs(source), abs(source)),
                u**2 - source**2,
                np.zeros_like(source),
            ),
            axis=-1,
        )
        chord = np.broadcast_to(d[:, None, None], source.shape).ravel()
        # The other half of the azimuth contributes identically.
        measure = (4 * np.pi * wu * wd[:, None, None] * 2 * wphi).ravel()
        result += potential_surface_gram(chord, measure, difference.reshape(-1, 4))
        pairs += len(chord)
    return result, pairs


def legendre_reference(degree):
    """Analytic trace coefficients; rigorous omitted-energy bounds.

    Integral_0^1 x*P_l(x) dx = -P_l(0)/((l-1)*(l+2)), even l>=2.
    Differentiate integral_0^1 x^p*P_l(x) dx in p at p=1 for the log
    trace. Wallis' bound P_l(0)^2 <= 2/(pi*l) and the digamma bound
    |dlog(I_l)/dp| <= log(l)+|psi(2)-log(2)| give analytic omitted
    energy bounds. Cauchy--Schwarz bounds the mixed tail. No numerical
    quadrature result is extrapolated to construct the reference.
    """
    if degree < 4 or degree % 2:
        raise ValueError("Use an even reference degree at least four.")
    ell = np.arange(2, degree + 1, 2)
    p0 = (-1.0) ** (ell // 2) * np.cumprod((ell - 1) / ell)
    coefficients = np.zeros((len(ell), 4))
    coefficients[:, 0] = -(2 * ell + 1) * p0 / ((ell - 1) * (ell + 2))
    log_factor = digamma(2) - np.log(2) - (digamma(ell / 2 - 0.5) + digamma(ell / 2 + 2)) / 2
    coefficients[:, 1] = coefficients[:, 0] * log_factor
    coefficients[0, 2] = 2 / 3
    norm = 4 * np.pi / (2 * ell + 1)
    symbol = np.array((INNER * ell * (ell + 1) / (2 * ell + 1), OUTER * ell))
    # A million-degree reference must not lose its small positive tail
    # by accumulating terms into the already large leading energy.
    gram = np.zeros((2, 4, 4))
    for form in range(2):
        for i in range(3):
            for j in range(i + 1):
                gram[form, i, j] = gram[form, j, i] = fsum(
                    norm * symbol[form] * coefficients[:, i] * coefficients[:, j]
                )
    tail = np.zeros((2, 4))
    tail[:, 0] = np.array((3 * INNER, 5 * OUTER)) / degree**2
    logarithm = np.log(degree) + abs(digamma(2) - np.log(2))
    tail[:, 1] = tail[:, 0] * (logarithm**2 + logarithm + 0.5)
    return gram, np.sqrt(tail[:, :, None] * tail[:, None, :])


def main():
    """Save signed quadrature errors and the independent tail bound."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", nargs="+", type=int, default=(8, 16, 32, 64))
    parser.add_argument("--reference-degree", type=int, default=1048576)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; choose a new output.")
    expected, tail = legendre_reference(args.reference_degree)
    rows = []
    for split, graded in ((False, False), (True, False), (True, True)):
        for order in args.orders:
            start = perf_counter()
            actual, pairs = interface_energy(order, split=split, graded=graded)
            row = dict(
                order=order,
                split_interface=split,
                graded_coordinates=graded,
                pairs=pairs,
                seconds=perf_counter() - start,
                gram=actual.tolist(),
                signed_difference=(actual - expected).tolist(),
                self_relative_difference=(
                    (
                        np.diagonal(actual, axis1=1, axis2=2)[:, :2]
                        - np.diagonal(expected, axis1=1, axis2=2)[:, :2]
                    )
                    / np.diagonal(expected, axis1=1, axis2=2)[:, :2]
                ).tolist(),
            )
            rows.append(row)
            print(
                "Interface split",
                split,
                "order",
                order,
                "graded",
                graded,
                "self relative",
                row["self_relative_difference"],
                flush=True,
            )
    sources = (Path(__file__), Path(potential_surface_gram.__code__.co_filename))
    record = dict(
        scope=__doc__,
        fields=(
            "abs(cos(theta))",
            "abs(cos(theta))*log(abs(cos(theta)))",
            "cos(theta)^2",
            "constant",
        ),
        forms=("lower_jump_all_space", "upper_trace_regular_ball"),
        reference_degree=args.reference_degree,
        reference_summation="math.fsum; analytic tail bounds exclude floating-point rounding",
        reference_gram=expected.tolist(),
        reference_absolute_gram_tail_upper_bound=tail.tolist(),
        observations=rows,
        truncated_harmonics={
            str(ell): legendre_reference(ell)[0].tolist() for ell in (24, 48, 96, 192)
        },
        sources={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        executed_source=Path(__file__).read_text(),
        energy_source=Path(potential_surface_gram.__code__.co_filename).read_text(),
        full_model_accepted=False,
        dynamic_mass_implemented=False,
    )
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
