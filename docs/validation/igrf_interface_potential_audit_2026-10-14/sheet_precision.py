"""High-precision reference for the failing small sheet component."""

import argparse
import json
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import minimize_scalar
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_sheet_field import sheet_curve


def main():
    """Integrate the Cartesian kernel in high precision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a precision check.")
    data = dict(
        np.load("docs/validation/igrf_interface_potential_audit_2026-10-14/sheet-failure.npz")
    )
    point, c, ct = (data[k] for k in ("points", "coefficients", "derivatives"))
    point = point[0]
    tmax = np.sqrt(OUTER - INNER)
    closest = minimize_scalar(
        lambda t: np.linalg.norm(sheet_curve(c, ct, t)[0][0] - point) ** 2,
        bounds=(0, tmax),
        method="bounded",
        options={"xatol": 1e-15},
    ).x
    x, xt = sheet_curve(c, ct, closest)
    width = np.linalg.norm(x[0] - point) / np.linalg.norm(xt[0])
    splits = sorted(
        {
            0.0,
            tmax,
            closest,
            *[
                closest + sign * factor * width
                for factor in (1, 10, 100)
                for sign in (-1, 1)
                if 0 < closest + sign * factor * width < tmax
            ],
        }
    )
    results = []
    for digits in (40, 60):
        mp.mp.dps = digits
        # Convert the actual float geometry to exact high-precision
        # values; this tests evaluation, not a different geometry fit.
        coefficients = [[mp.mpf(float(v)) for v in row] for row in c[:, 0]]
        derivatives = [[mp.mpf(float(v)) for v in row] for row in ct[:, 0]]
        p = [mp.mpf(float(v)) for v in point]
        a, R = mp.mpf(INNER), mp.mpf(OUTER)

        def evaluate(rows, z):
            terms = [mp.mpf(1), z]
            for _ in range(2, len(rows)):
                terms.append(2 * z * terms[-1] - terms[-2])
            return [
                mp.fsum(row[i] * term for row, term in zip(rows, terms, strict=True))
                for i in range(3)
            ]

        def kernel(t, coefficients=coefficients, derivatives=derivatives, p=p, a=a, R=R):
            direction = evaluate(coefficients, 2 * t / mp.sqrt(R - a) - 1)
            derivative = evaluate(derivatives, 2 * t / mp.sqrt(R - a) - 1)
            norm = mp.sqrt(mp.fsum(v * v for v in direction))
            n = [v / norm for v in direction]
            dot = mp.fsum(x * y for x, y in zip(n, derivative, strict=True))
            X = [(R - t * t) * v for v in n]
            Xt = [
                -2 * t * n[i] + (R - t * t) * (derivative[i] - n[i] * dot) / norm for i in range(3)
            ]
            delta = [p[i] - X[i] for i in range(3)]
            return (Xt[0] * delta[1] - Xt[1] * delta[0]) / mp.fsum(v * v for v in delta) ** mp.mpf(
                "1.5"
            )

        value = mp.quad(kernel, [mp.mpf(v) for v in splits])
        row = dict(
            digits=digits,
            component=[0, 0, 2],
            value=mp.nstr(value, digits),
            closest_parameter=closest,
            peak_width=width,
        )
        results.append(row)
        print(row, flush=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
