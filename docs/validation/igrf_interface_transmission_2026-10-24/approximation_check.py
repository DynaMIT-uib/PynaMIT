"""Test approximation, not just exact reproduction, in the lower space.

Prescribe three C1 scalar jumps outside the regular trial span: a smooth
closed-leg exponential, a closed x^3 log(x) interface remainder, and a
cap x^(5/2) remainder with a nonconstant envelope. Physical transverse
distance scales as 1-mu on the closed side and sin(angle)^2 on the cap.
These are representative post-leading-order shapes, not a derived exact
IGRF asymptotic expansion. Their manufactured input is -R K*, giving
E*=0. FACs are absent in these separate synthetic lower problems.

Use the actual IGRF geometry, sheet tensor, and old/refined potential
spaces. Integrate the complete tensor and analytic forcing consistently;
verify on a separate rule and at the original near-footprint probes.
Do not change the physical benchmark or its running preparation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from manufactured_closure import resistance
from scipy.linalg import solve
from steady_check import (
    INNER,
    OUTER,
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    read_steady,
    tube_jacobian,
)


def exact_fields(table):
    """Analytic scalar jumps and currents, with no basis fit."""
    a, v = table["labels"][:, :2].T
    s, c = np.sin(a), np.cos(a)
    u = INNER + (OUTER - INNER) * s**2
    mu = s * np.sqrt(OUTER / u)
    d = INNER * c**2 / (u * (1 + mu))
    mu_a = INNER * np.sqrt(OUTER) * c / u**1.5
    log = np.log(d)
    exponential = np.exp(3 * (mu - 0.5))
    profile = np.column_stack(
        (16 * mu**2 * d**2 * exponential, -32 * mu**2 * d**3 * log, 32 * s**5 * (1 - s) * c)
    )
    derivative = np.column_stack(
        (
            16 * exponential * (2 * mu * d**2 - 2 * mu**2 * d + 3 * mu**2 * d**2) * mu_a,
            -32 * (2 * mu * d**3 * log - mu**2 * d**2 * (3 * log + 1)) * mu_a,
            32 * ((5 * s**4 - 6 * s**5) * c**2 - s**6 * (1 - s)),
        )
    )
    closed = (table["region"] == 0) & (table["leg"] == 0)
    cap = (table["region"] == 1) & (table["leg"] == 1)
    active = np.column_stack((closed, closed, cap))
    modes = np.array([3, 1, 1])
    F, Fv = np.cos(v[:, None] * modes), -modes * np.sin(v[:, None] * modes)
    scalar = INNER * profile * F * active
    da, dv = INNER * derivative * F * active, INNER * profile * Fv * active
    n = table["points"] / INNER
    ja, jv = table["surface_jacobian"].transpose(1, 0, 2)
    area = np.einsum("pc,pc->p", n, np.cross(ja, jv))
    gradient = (
        np.cross(jv, n)[..., None] * da[:, None] + np.cross(n, ja)[..., None] * dv[:, None]
    ) / area[:, None, None]
    return scalar, np.cross(n[..., None], gradient, axis=1)


def meridians(trial, geometry, *, order, longitudes):
    """Yield chart measures without materializing field arrays."""
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
    )
    _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)
    for index in range(longitudes):
        table = {k: v[membership == index] for k, v in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        yield table


def check(trial, geometry, coefficients):
    """Measure off-rule current error and near-footprint curl."""
    field = igrf_snapshot()
    error, norm, electric_error, electric_norm = (np.zeros(3) for _ in range(4))
    for table in meridians(trial, geometry, order=19, longitudes=97):
        target = exact_fields(table)[1]
        actual = potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=True, amplitudes=coefficients
        )
        R = resistance(field, table["points"])
        E = np.einsum("pcd,pdk->pck", R, actual - target)
        target_E = np.einsum("pcd,pdk->pck", R, target)
        for total, values in (
            (error, actual - target),
            (norm, target),
            (electric_error, E),
            (electric_norm, target_E),
        ):
            total += np.einsum("pck,pck,p->k", values, values, table["weights"])
    probes = []
    for region, angle in (("closed", np.pi / 2 - 0.00375), ("cap", 0.00375)):
        for leg in (0, 1):
            step = 5e-5
            offsets = np.vstack(
                (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
            )
            labels = np.array([angle, 2.7, 1]) + offsets
            x, J = tube_jacobian(geometry[region], labels)
            table = dict(
                points=x[:, leg],
                labels=labels,
                region=np.full(9, int(region == "cap")),
                leg=np.full(9, leg),
                surface_jacobian=J[:, :2, leg],
            )
            actual = potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=True, amplitudes=coefficients
            )
            E = np.einsum(
                "pcd,pdk->pck", resistance(field, table["points"]), actual - exact_fields(table)[1]
            )
            curl = surface_curl_at_probe(x[:, leg], J[:, :, leg], E, step)
            scale = np.sqrt(electric_norm / (4 * np.pi * INNER**2)) / INNER
            probes.append(
                dict(region=region, leg=leg, normalized_curl=(abs(curl) / scale).tolist())
            )
    return dict(
        relative_current_L2=np.sqrt(error / norm).tolist(),
        relative_electric_L2=np.sqrt(electric_error / electric_norm).tolist(),
        probes=probes,
    )


def main():
    """Run two frozen approximation spaces and save their evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    rows, paths = [], []
    for state in args.states:
        started = perf_counter()
        h, geometry, report = read_steady(state)
        trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
        count = int(trial["upper_interface_start"])
        D, rhs = np.zeros((count, count)), np.zeros((count, 3))
        field = igrf_snapshot()
        for index, table in enumerate(meridians(trial, geometry, order=24, longitudes=128)):
            K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
            E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
            target = np.einsum(
                "pcd,pdk->pck", resistance(field, table["points"]), exact_fields(table)[1]
            )
            D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
            rhs += np.einsum("pci,pck,p->ik", K, target, table["weights"], optimize=True)
            if (index + 1) % 16 == 0:
                print("Approximation assembly", state.name, index + 1, flush=True)
        scale = np.sqrt(np.diag(D))
        coefficients = (
            solve(D / scale[:, None] / scale[None], rhs / scale[:, None]) / scale[:, None]
        )
        row = dict(
            state=str(state),
            intervals=int(trial["lower_interface_intervals"]),
            relative_algebraic_residual=float(
                np.linalg.norm(D @ coefficients - rhs) / np.linalg.norm(rhs)
            ),
            **check(trial, geometry, coefficients),
        )
        row["seconds"] = perf_counter() - started
        result = args.output.with_name(f"{args.output.stem}-n{row['intervals']}.npz")
        if result.exists():
            raise FileExistsError(result)
        np.savez_compressed(result, matrix=D, forcing=rhs, coefficients=coefficients)
        paths += [state, state.with_suffix(".json"), Path(report["geometry"]), result]
        rows.append(row)
        print("Approximation result", json.dumps(row, allow_nan=False), flush=True)
    paths += [
        Path(__file__),
        Path(__file__).with_name("manufactured_closure.py"),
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
                cases=[
                    "closed smooth exponential",
                    "closed x^3 log(x) remainder",
                    "cap x^(5/2) remainder",
                ],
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
