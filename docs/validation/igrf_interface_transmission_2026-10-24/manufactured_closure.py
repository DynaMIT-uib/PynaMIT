"""Independent manufactured lower closure on the saved IGRF geometry.

Prescribe three scalar jumps analytically, hence K*=n cross grad(chi*).
The manufactured wind drive is -R K*, so E*=0 is an exact steady
solution of the lower equation, including ideality at the equator.
This is an explicit synthetic input, not a change to the real solve.
The first current is globally smooth; the other two have C1 scalar
traces and different second derivatives across regional interfaces.
Their currents are divergence-free; no FAC or separating sheet is
manufactured here. This isolates the potential equation, not the full
FAC/gap reconstruction or its energy.

Also test integral K_i dot grad(Phi)=0 on the CLOSED lower sphere,
for three independent Cartesian polynomials Phi. This identity tests
geometry, gradient conventions, integration and interface conformity.
It does not require an ideal extension of these test gradients.
No Green quadrature, saved current forcing or assembled matrix is
used to generate the manufactured data.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import (
    lower_surface_jacobian,
    potential_boundary_modes,
    potential_work_moments,
)
from kompe.constants import MU0
from scipy.linalg import solve
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from steady_check import (
    INNER,
    OUTER,
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    read_steady,
    tube_jacobian,
)


def manufactured_fields(table):
    """Analytic currents and three surface-gradient test fields."""
    n = table["points"] / INNER
    d = np.array([0.3, -0.4, 0.7])
    smooth = d - (n @ d)[:, None] * n
    a, v = table["labels"][:, :2].T
    s, c = np.sin(a), np.cos(a)
    u = INNER + (OUTER - INNER) * s**2
    mu = s * np.sqrt(OUTER / u)
    mu_a = INNER * np.sqrt(OUTER) * c / u**1.5
    closed = (table["region"] == 0) & (table["leg"] == 0)
    cap = (table["region"] == 1) & (table["leg"] == 1)
    radial = np.column_stack((16 * mu**2 * (1 - mu) ** 2, 32 * s**4 * (1 - s) * c))
    radial_a = np.column_stack(
        (
            32 * mu * (1 - mu) * (1 - 2 * mu) * mu_a,
            32 * ((4 * s**3 - 5 * s**4) * c**2 - s**5 * (1 - s)),
        )
    )
    active = np.column_stack((closed, cap))
    da = INNER * radial_a * np.cos(v)[:, None] * active
    dv = -INNER * radial * np.sin(v)[:, None] * active
    ja, jv = table["surface_jacobian"].transpose(1, 0, 2)
    signed_area = np.einsum("pc,pc->p", n, np.cross(ja, jv))
    # Reciprocal tangents, independently of the basis's Gram inverse.
    gradient = (
        np.cross(jv, n)[..., None] * da[:, None] + np.cross(n, ja)[..., None] * dv[:, None]
    ) / signed_area[:, None, None]
    gradient = np.concatenate((smooth[..., None], gradient), axis=-1)
    current = np.cross(n[..., None], gradient, axis=1)
    # Phi = n_x, n_x*n_y, n_z^2, differentiated in Cartesian space.
    euclidean = np.zeros((len(n), 3, 3))
    euclidean[:, 0, 0] = 1
    euclidean[:, 0, 1], euclidean[:, 1, 1] = n[:, 1], n[:, 0]
    euclidean[:, 2, 2] = 2 * n[:, 2]
    test_gradient = (
        euclidean - n[..., None] * np.einsum("pc,pck->pk", n, euclidean)[:, None]
    ) / INNER
    return current, test_gradient


def resistance(field, points):
    """Independent Cartesian tensor for the benchmark's sheet law."""
    n = points / INNER
    B = field(points)[0]
    b = B / np.linalg.norm(B, axis=1)[:, None]
    P, H = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
    R = P[:, None, None] * (np.eye(3) - b[:, :, None] * b[:, None, :])
    right_cross = np.zeros_like(R)
    right_cross[:, 0, 1], right_cross[:, 0, 2] = b[:, 2], -b[:, 1]
    right_cross[:, 1, 0], right_cross[:, 1, 2] = -b[:, 2], b[:, 0]
    right_cross[:, 2, 0], right_cross[:, 2, 1] = b[:, 1], -b[:, 0]
    return (R + H[:, None, None] * right_cross) / (
        (P**2 + H**2)[:, None, None] * MU0 * REFERENCE_RADIUS_M
    )


def assemble(trial, geometry, *, order, longitudes):
    """Assemble D and analytic forcing, retaining Hall work."""
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints={
            region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
        },
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    count = int(trial["upper_interface_start"])
    D, rhs, gradient_work = np.zeros((count, count)), np.zeros((count, 3)), np.zeros((count, 3))
    current_norm, gradient_norm = np.zeros(count), np.zeros(3)
    field = igrf_snapshot()
    tensor_error, adjoint_error = 0.0, 0.0
    for index in range(longitudes):
        table = {k: value[membership == index] for k, value in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        exact, gradients = manufactured_fields(table)
        source = np.einsum("pcd,pdk->pck", resistance(field, table["points"]), exact)
        direct = boundary_electric(field, table["points"], exact, sheet_current=exact)[1]
        tensor_error = max(tensor_error, float(np.max(abs(source - direct))))
        w = table["weights"]
        D += np.einsum("pci,pcj,p->ij", K, E, w, optimize=True)
        rhs += np.einsum("pci,pck,p->ik", K, source, w, optimize=True)
        moments = np.einsum("pci,pck,p->ik", K, gradients, w, optimize=True)
        gradient_work += moments
        current_norm += np.einsum("pci,pci,p->i", K, K, w, optimize=True)
        gradient_norm += np.einsum("pck,pck,p->k", gradients, gradients, w, optimize=True)
        if index == 0:
            adjoint = potential_work_moments(
                trial, geometry, table, trial["projection"], gradients[..., 0], lower=True
            )
            adjoint_error = float(
                np.linalg.norm(adjoint - moments[:, 0]) / np.linalg.norm(moments[:, 0])
            )
        if (index + 1) % 16 == 0:
            print("Manufactured assembly", order, longitudes, index + 1, flush=True)
    return (
        D,
        rhs,
        dict(
            maximum_normalized_gradient_work=np.max(
                abs(gradient_work) / np.sqrt(current_norm[:, None] * gradient_norm), axis=0
            ).tolist(),
            resistance_tensor_maximum_error=tensor_error,
            first_meridian_adjoint_relative_error=adjoint_error,
        ),
    )


def check_solution(trial, geometry, coefficients):
    """Check currents and zero E independently, including the seam."""
    field = igrf_snapshot()
    rule = chart_quadrature(
        geometry,
        "inner",
        order=19,
        longitudes=97,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints={
            region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
        },
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    error, norm, electric_error, electric_norm = (np.zeros(3) for _ in range(4))
    for index in range(97):
        table = {k: value[membership == index] for k, value in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        exact = manufactured_fields(table)[0]
        actual = potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=True, amplitudes=coefficients
        )
        R = resistance(field, table["points"])
        E = np.einsum("pcd,pdk->pck", R, actual - exact)
        E_scale = np.einsum("pcd,pdk->pck", R, exact)
        for target, values in (
            (error, actual - exact),
            (norm, exact),
            (electric_error, E),
            (electric_norm, E_scale),
        ):
            target += np.einsum("pck,pck,p->k", values, values, table["weights"])
    probes = []
    for region, angle in (
        ("closed", 0.8),
        ("closed", np.pi / 2 - 0.00375),
        ("cap", 0.00375),
        ("cap", 0.8),
    ):
        for leg in (0, 1):
            step = 5e-5
            offsets = np.vstack(
                (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
            )
            labels = [angle, 2.7, 1] + offsets
            x, J = tube_jacobian(geometry[region], labels)
            table = dict(
                points=x[:, leg],
                labels=labels,
                region=np.full(len(labels), int(region == "cap")),
                leg=np.full(len(labels), leg),
                surface_jacobian=J[:, :2, leg],
            )
            exact = manufactured_fields(table)[0]
            actual = potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=True, amplitudes=coefficients
            )
            E = np.einsum("pcd,pdk->pck", resistance(field, table["points"]), actual - exact)
            curl = surface_curl_at_probe(x[:, leg], J[:, :, leg], E, step)
            # E*=0: use the GLOBAL manufactured Ohmic field scale,
            # not division by the vanishing local residual or load.
            scale = np.sqrt(electric_norm / (4 * np.pi * INNER**2)) / INNER
            probes.append(
                dict(
                    region=region,
                    angle=angle,
                    leg=leg,
                    normalized_curl=(abs(curl) / scale).tolist(),
                )
            )
    return dict(
        relative_current_L2=np.sqrt(error / norm).tolist(),
        relative_electric_L2=np.sqrt(electric_error / electric_norm).tolist(),
        probes=probes,
    )


def main():
    """Save independent equation checks and their inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--rules", nargs="+", default=["12:96", "24:128"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    h, geometry, parent = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    rows, paths = [], []
    for specification in args.rules:
        order, longitudes = map(int, specification.split(":"))
        path = args.output.with_name(f"{args.output.stem}-q{order}-n{longitudes}.npz")
        if path.exists():
            parser.error(f"Evidence already exists: {path}")
        started = perf_counter()
        D, rhs, identities = assemble(trial, geometry, order=order, longitudes=longitudes)
        scale = np.sqrt(np.diag(D))
        coefficients = (
            solve(D / scale[:, None] / scale[None], rhs / scale[:, None]) / scale[:, None]
        )
        row = dict(
            order=order,
            longitudes=longitudes,
            identities=identities,
            relative_algebraic_residual=float(
                np.linalg.norm(D @ coefficients - rhs) / np.linalg.norm(rhs)
            ),
            **check_solution(trial, geometry, coefficients),
        )
        row["seconds"] = perf_counter() - started
        np.savez_compressed(path, matrix=D, forcing=rhs, coefficients=coefficients)
        paths.append(path)
        rows.append(row)
        print("Manufactured result", json.dumps(row, allow_nan=False), flush=True)
    paths += [
        Path(__file__),
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__).with_name("steady_check.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                steady_sha256=parent["sha256"],
                cases=["smooth harmonic", "closed C1 bubble", "cap C1 bubble"],
                rows=rows,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
