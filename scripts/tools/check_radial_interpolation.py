"""Isolate Green integration, radial interpolation and magnetic energy.

Manufacture S=d²[x(1-x)² log(1-x)+c*x(1-x)], x=(r-a)/d.
Its original current is j_df=(S''-l(l+1)S/r²)/(mu0*r).
Compare exact samples and Green-integrated samples at identical nodes.
The two independent energy expressions, with S(a)=S(R)=0, are

    integral(S'² + l(l+1)S²/r²) dr = -mu0*integral(r*j_df*S) dr.

Their physical magnetic Gram has the common factor
l(l+1)*integral(Y²)dOmega/mu0; magnetic energy is half that Gram.
Always use the ORIGINAL current on the right, never a current inferred
from the interpolant. This is a radial reconstruction benchmark, not
a force-free dipole history or acceptance of the MAGE model.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import backend_context, get_array_module
from scipy.integrate import quad
from scipy.special import roots_legendre
from scripts.tools.check_gap_reconstruction import (
    continuous_poloidal_coefficients,
    poloidal_field_interpolator,
)


def logarithmic_flux(radii, *, inner_radius, outer_radius, smooth_amplitude=0):
    """Return S and dS/dr, including their true endpoint limits."""
    xp = get_array_module()
    d = outer_radius - inner_radius
    r = xp.asarray(radii)
    x, y = (r - inner_radius) / d, (outer_radius - r) / d
    # y² log(y) and y log(y) have zero limits, not shifted arguments.
    log_y = xp.log(xp.where(y == 0, 1, y))
    S = d**2 * (x * y**2 * log_y + smooth_amplitude * x * y)
    D = d * ((y**2 - 2 * x * y) * log_y - x * y + smooth_amplitude * (y - x))
    return S, D


def interpolation_audit(*, panels=(16, 32, 64, 128), harmonic_degree=8, green_order=64):
    """Refine tables with fixed probes and energy quadratures.

    NumPy/SciPy are the explicit measurement boundary. Green integration
    and Hermite evaluation exercise the configured NumPy/JAX backend.
    The finest table is built once; coarser tables use its exact nodes.
    Three energy quadratures are separate from table refinement.
    """
    panels = np.asarray(panels, dtype=int)
    if (
        panels.ndim != 1
        or panels.size < 3
        or np.any(panels < 2)
        or np.any(np.diff(panels) <= 0)
        or np.any(panels[-1] % panels)
        or min(harmonic_degree, green_order) < 1
    ):
        raise ValueError("Use three increasing nested panel counts and positive degree/order.")
    a, R = 1.0, 2.0
    d, N = R - a, harmonic_degree * (harmonic_degree + 1)
    basis = SHBasis(harmonic_degree, 0, min_degree=harmonic_degree)
    nodes = a + d * (1 - np.cos(np.pi * np.linspace(0, 1, panels[-1] + 1))) / 2
    probes = np.unique(np.r_[np.linspace(a, R, 101), R - d * np.geomspace(1e-8, 0.5, 100)])
    cases = []
    for smooth in (0, 1):

        def flux(radii, smooth=smooth):
            return logarithmic_flux(radii, inner_radius=a, outer_radius=R, smooth_amplitude=smooth)

        def exact(radii):
            xp = get_array_module()
            r = xp.asarray(radii)[:, None, None]
            S, D = flux(r)
            return N * S / r**2, D / r

        def source(radii, smooth=smooth):
            xp = get_array_module()
            r = xp.asarray(radii)[:, None, None]
            x, y = (r - a) / d, (R - r) / d
            second = (6 * x - 4) * xp.log(y) + 5 * x - 2 - 2 * smooth
            return (second - N * flux(r)[0] / r**2) / (MU0 * r)

        def logarithm(radii):
            xp = get_array_module()
            r = xp.asarray(radii)[:, None, None]
            x, y = (r - a) / d, (R - r) / d
            return 2 * (6 * x - 4 - N * d**2 * x * y**2 / r**2) / (MU0 * r)

        # Adaptive integration of the analytic functions, not the table.
        with backend_context("numpy"):
            energy, energy_error = quad(
                lambda r: flux(r)[1] ** 2 + N * flux(r)[0] ** 2 / r**2,
                a,
                R,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            work, work_error = quad(
                lambda r: -MU0 * r * float(source(np.array([r]))[0, 0, 0]) * flux(r)[0],
                a,
                R,
                epsabs=1e-12,
                epsrel=1e-12,
            )
        direct = exact(nodes)
        integrated = continuous_poloidal_coefficients(
            basis,
            source,
            nodes,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=green_order,
            logarithmic_coefficients=logarithm,
        )
        probe_reference = np.stack([np.asarray(v)[:, 0, 0] for v in exact(probes)])
        scale = abs(probe_reference).max(axis=1)
        # Same partition for all tables, split at every table knot.
        quadratures = []
        for order in (12, 24, 48):
            z, w = roots_legendre(order)
            r = (nodes[:-1, None] + np.diff(nodes)[:, None] * (z + 1) / 2).ravel()
            weights = (np.diff(nodes)[:, None] * w / 2).ravel()
            current = np.asarray(source(r))[:, 0, 0]
            quadratures.append((order, r, weights, current))
        rows = []
        for label, table in (("exact_samples", direct), ("green_samples", integrated)):
            for degree in (3, 5):
                for count in panels:
                    stride = int(panels[-1] // count)
                    field = poloidal_field_interpolator(
                        basis, nodes[::stride], *(v[::stride] for v in table), degree=degree
                    )
                    values = np.stack([np.asarray(v)[:, 0, 0] for v in field(probes)])
                    signed = values - probe_reference
                    measurements = []
                    for order, r, weights, current in quadratures:
                        br, bt = (np.asarray(v)[:, 0, 0] for v in field(r))
                        S = r**2 * br / N
                        gram = np.sum(weights * r**2 * (br**2 + N * bt**2)) / N
                        source_work = -MU0 * np.sum(weights * r * current * S)
                        measurements.append(
                            dict(
                                quadrature_order=order,
                                magnetic_energy=gram,
                                original_source_work=source_work,
                                signed_identity_defect=gram - source_work,
                                signed_energy_error=gram - energy,
                            )
                        )
                    rows.append(
                        dict(
                            table=label,
                            interpolation_degree=degree,
                            panels=int(count),
                            maximum_field_error_fraction=(
                                abs(signed).max(axis=1) / scale
                            ).tolist(),
                            worst_probe_radius_m=probes[abs(signed).argmax(axis=1)].tolist(),
                            signed_field_error_T=signed.tolist(),
                            energy=measurements,
                        )
                    )
        cases.append(
            dict(
                smooth_amplitude=smooth,
                reference_energy=energy,
                reference_source_work=work,
                reference_quadrature_errors=[energy_error, work_error],
                field_scale_T=scale.tolist(),
                rows=rows,
                maximum_green_node_error_T=max(
                    float(np.max(abs(np.asarray(u - v))))
                    for u, v in zip(integrated, direct, strict=True)
                ),
            )
        )
    return dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        inner_radius_m=a,
        outer_radius_m=R,
        harmonic_degree=harmonic_degree,
        green_order=green_order,
        panels=panels.tolist(),
        probes_m=probes.tolist(),
        field_components=["radial", "surface_gradient_coefficient"],
        cases=cases,
    )


def main():
    """Save one reproducible comparison without native MAGE inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--harmonic-degree", type=int, default=8)
    parser.add_argument("--green-order", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with backend_context("numpy"):
        report = interpolation_audit(
            panels=args.panels, harmonic_degree=args.harmonic_degree, green_order=args.green_order
        )
    paths = [Path(__file__), Path(__file__).with_name("check_gap_reconstruction.py")]
    report["sources"] = [
        dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in paths
    ]
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    for case in report["cases"]:
        for row in case["rows"]:
            value = row["energy"][-1]
            print(
                case["smooth_amplitude"],
                row["table"],
                row["interpolation_degree"],
                row["panels"],
                row["maximum_field_error_fraction"],
                value["signed_energy_error"] / case["reference_energy"],
                value["signed_identity_defect"] / case["reference_energy"],
            )


if __name__ == "__main__":
    main()
