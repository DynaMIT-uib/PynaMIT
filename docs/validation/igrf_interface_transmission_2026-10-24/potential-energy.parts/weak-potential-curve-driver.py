"""All-space lower-potential energy from first derivatives of the trial.

The auxiliary source rho=-Delta_S chi is defined weakly, including
interface fluxes. It is NOT a new FAC or an evolved state. Shared
endpoint quadrature nodes retain the flux from both adjacent panels.
The bounded source kernel then includes the lower ball, the exterior,
and every cross term. No harmonic cutoff defines this energy.

This is a quadrature check, not a solved or accepted trajectory.
Source moments are compared independently with scalar integrals;
radial and longitude refinement must also check the energy itself.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian

from potential_source_energy import source_curve_energy, source_energy, weak_poisson_charges

AUDIT = Path(__file__).parents[1] / "igrf_interface_potential_audit_2026-10-14"
sys.path.insert(0, str(AUDIT))
from steady_geometry import lower_potential_coefficients, lower_potential_traces  # noqa: E402


def potential_sources(trial, geometry, amplitudes, *, order, longitudes, degree):
    """Weak sources of the actual scalar and independent scalar moments.

    Split at the physical spline knots. Lobatto nodes hold the weak
    sources; open Gauss nodes integrate the physical gradients. Pole
    and interface gradient limits are consequently never guessed.
    Retain coincident endpoint nodes: the exact finite kernel adds
    their charges without a tolerance-based coordinate merge.
    """
    coefficients = lower_potential_coefficients(trial, trial["projection"], amplitudes)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    scalar_moments = np.zeros((len(basis.n), amplitudes.shape[1]))
    knots = np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1)
    z, w = roots_legendre(2 * order)
    nodes = -np.cos(np.pi * np.arange(order) / (order - 1))
    interpolation = BarycentricInterpolator(nodes, np.eye(order))
    values, derivatives = interpolation(z), interpolation.derivative(z)
    longitude = np.arange(longitudes) * 2 * np.pi / longitudes
    positions, tangents, sources = [], [], []
    for region, name in enumerate(("closed", "cap")):
        angles = (
            np.arcsin(knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2)))
            if name == "closed"
            else np.arcsin(knots)
        )
        for left, right in zip(angles[:-1], angles[1:], strict=True):
            angle, v = np.broadcast_arrays(
                ((left + right) / 2 + (right - left) / 2 * z)[:, None], longitude
            )
            labels = np.column_stack((angle.ravel(), v.ravel(), np.ones(angle.size)))
            points, J = tube_jacobian(geometry[name], labels)
            for leg in (0, 1):
                jacobian = J[:, :2, leg]
                table = dict(
                    points=points[:, leg],
                    labels=labels,
                    region=np.full(len(labels), region),
                    leg=np.full(len(labels), leg),
                    surface_jacobian=jacobian,
                )
                scalar, gradient = lower_potential_traces(
                    trial, geometry, table, trial["projection"], coefficients=coefficients
                )
                charges = weak_poisson_charges(
                    gradient.reshape(2 * order, longitudes, 3, -1),
                    jacobian.reshape(2 * order, longitudes, 2, 3),
                    w * (right - left) / 2,
                    values,
                    derivatives * 2 / (right - left),
                )
                sources.append(charges.reshape(-1, amplitudes.shape[1]))
                Y = spherical_arrays(table["points"], basis, include_gradient=False)[2]
                area = np.linalg.norm(np.cross(jacobian[:, 0], jacobian[:, 1]), axis=-1)
                weights = np.repeat(w * (right - left) / 2, longitudes) * 2 * np.pi / longitudes
                scalar_moments += Y.T @ ((weights * area)[:, None] * scalar)
            angle, v = np.broadcast_arrays(
                ((left + right) / 2 + (right - left) / 2 * nodes)[:, None], longitude
            )
            labels = np.column_stack((angle.ravel(), v.ravel(), np.ones(angle.size)))
            points, J = tube_jacobian(geometry[name], labels)
            positions.extend((points[:, 0], points[:, 1]))
            tangents.extend((J[:, 1, 0], J[:, 1, 1]))
    return (
        np.concatenate(positions),
        np.concatenate(tangents),
        np.concatenate(sources),
        scalar_moments,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument(
        "--kernel-order", type=int, help="Integrate periodic curves instead of point sources"
    )
    parser.add_argument(
        "--degree", type=int, default=32, help="Moment check only, not energy cutoff"
    )
    parser.add_argument("--columns", type=int, nargs="*", default=[])
    parser.add_argument("--all-potentials", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence path.")
    if args.order < 3 or args.longitudes < 2 or (args.all_potentials and args.columns):
        parser.error("Choose a valid quadrature and either all potentials or selected columns.")
    parent = json.loads(args.reference.with_suffix(".json").read_text())
    geometry_path = Path(parent["geometry"])
    for path, digest in (
        (args.reference, parent["sha256"]),
        (geometry_path, parent["provenance"][str(geometry_path)]),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                parser.error(f"Changed input: {path}")
    with np.load(args.reference) as saved:
        trial = {k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")}
        count = int(trial["upper_interface_start"])
        amplitudes = (
            np.eye(count)
            if args.all_potentials
            else np.column_stack(
                (saved["reference_state"][:count], np.eye(count)[:, args.columns])
            )
        )
    geometry = load_tube_geometry(geometry_path)
    started = perf_counter()
    points, tangents, charges, scalar_moments = potential_sources(
        trial,
        geometry,
        amplitudes,
        order=args.order,
        longitudes=args.longitudes,
        degree=args.degree,
    )
    print("Weak potential sources", len(points), "fields", amplitudes.shape[1], flush=True)
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    source_moments = np.zeros_like(scalar_moments)
    for start in range(0, len(points), 256):
        Y = spherical_arrays(points[start : start + 256], basis, include_gradient=False)[2]
        source_moments += Y.T @ charges[start : start + 256]
    ell = np.asarray(basis.n)
    expected = (ell * (ell + 1) / INNER**2)[:, None] * scalar_moments
    moment_error = np.linalg.norm(source_moments - expected, axis=0) / np.linalg.norm(
        expected, axis=0
    )
    if args.kernel_order is None:
        gram = source_energy(points, charges, radius=INNER)
    else:
        gram = source_curve_energy(
            points.reshape(-1, args.longitudes, 3),
            tangents.reshape(-1, args.longitudes, 3),
            charges.reshape(-1, args.longitudes, amplitudes.shape[1]),
            radius=INNER,
            order=args.kernel_order,
        )
    np.savez_compressed(
        args.output,
        gram=gram,
        potential_amplitudes=amplitudes,
        source_moments=source_moments,
        scalar_moments=scalar_moments,
    )
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("potential_source_energy.py"),
        AUDIT / "steady_geometry.py",
        AUDIT / "lower_enrichment.py",
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
    ]
    provenance = {}
    for path in paths + [args.output]:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_count=len(points),
        relative_moment_error=moment_error.tolist(),
        total_charge=charges.sum(axis=0).tolist(),
        relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=provenance[str(args.output)],
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Completed weak potential check", result["elapsed_seconds"], moment_error, flush=True)


if __name__ == "__main__":
    main()
