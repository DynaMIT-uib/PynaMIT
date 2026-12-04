"""Upper free-potential energy without a spherical-harmonic cutoff.

Use rho=-Delta_S psi only as an auxiliary integration source. It is
not a FAC or a new evolved field. The bounded regular-ball kernel
includes the entire harmonic continuation, including all cross terms
between the native harmonics and C1 grazing-curve functions.
Potential/current and current/current terms remain separate checks;
this is not a total energy or a solved trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from potential_source_energy import (
    poisson_source_quadrature,
    regular_ball_source_kernel,
    source_curve_energy,
)
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian


def main():
    """Integrate physical gradients and retain endpoint fluxes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True, help="Half the open Gauss count.")
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--kernel-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence filename.")
    started = perf_counter()
    parent = json.loads(args.reference.with_suffix(".json").read_text())
    with args.reference.open("rb") as stream:
        reference_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    geometry_path = Path(parent["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if (
        reference_hash != parent["sha256"]
        or geometry_hash != parent["provenance"][str(geometry_path)]
    ):
        parser.error("Changed physical trial or geometry.")
    with np.load(args.reference) as h:
        coordinates = h["trial_upper_potential_coordinates"]
        interface_order = int(h["trial_upper_interface_radial_degree"])
    geometry = load_tube_geometry(geometry_path)
    basis = SHBasis(16, 16, legendre_method="scipy")
    z, w = roots_legendre(2 * args.order)
    interpolation = BarycentricInterpolator(z, np.eye(len(z)), rng=0)
    derivative = interpolation.derivative(z) * 4 / np.pi
    endpoints = interpolation([-1, 1])
    longitude = np.arange(args.longitudes) * 2 * np.pi / args.longitudes
    angle, v = np.broadcast_arrays((z[:, None] + 1) * np.pi / 4, longitude)
    labels = np.column_stack((angle.ravel(), v.ravel(), np.zeros(angle.size)))
    points, jacobian = tube_jacobian(geometry["cap"], labels)
    charges, expected = [], np.zeros((basis.coefficient_count, coordinates.shape[1]))
    for leg in (0, 1):
        jac = jacobian[:, :2, leg]
        _, gradient = enriched_potential_traces(
            points[:, leg],
            labels,
            np.full(len(labels), leg),
            jacobian[:, :, leg],
            basis,
            interface_order=interface_order,
            longitude_degree=12,
        )
        gradient = gradient @ coordinates
        source = poisson_source_quadrature(
            gradient.reshape(len(z), args.longitudes, 3, -1),
            jac.reshape(len(z), args.longitudes, 2, 3),
            w * np.pi / 4,
            derivative,
            endpoints,
        )
        charges.append(source.reshape(len(z) + 2, args.longitudes, -1))
        G = spherical_arrays(points[:, leg], basis)[3] / OUTER
        area = np.linalg.norm(np.cross(jac[:, 0], jac[:, 1]), axis=-1)
        weight = np.repeat(w * np.pi / 4, args.longitudes) * 2 * np.pi / args.longitudes
        expected += np.einsum("pck,pcj,p->kj", G, gradient, weight * area, optimize=True)
    angle, v = np.broadcast_arrays((np.r_[z, -1, 1][:, None] + 1) * np.pi / 4, longitude)
    labels = np.column_stack((angle.ravel(), v.ravel(), np.zeros(angle.size)))
    points, jacobian = tube_jacobian(geometry["cap"], labels)
    curves = np.concatenate([points[:, leg].reshape(-1, args.longitudes, 3) for leg in (0, 1)])
    tangents = np.concatenate(
        [jacobian[:, 1, leg].reshape(-1, args.longitudes, 3) for leg in (0, 1)]
    )
    charges = np.concatenate(charges)
    moments = np.zeros_like(expected)
    for start in range(0, curves.size // 3, 256):
        Y = spherical_arrays(
            curves.reshape(-1, 3)[start : start + 256], basis, include_gradient=False
        )[2]
        moments += Y.T @ charges.reshape(-1, coordinates.shape[1])[start : start + 256]
    moment_error = np.linalg.norm(moments - expected, axis=0) / np.linalg.norm(expected, axis=0)
    print(
        "Upper auxiliary sources ready",
        len(curves),
        "curves",
        float(moment_error.max()),
        flush=True,
    )
    gram = source_curve_energy(
        curves,
        tangents,
        charges,
        radius=OUTER,
        order=args.kernel_order,
        kernel=regular_ball_source_kernel,
    )
    native = np.flatnonzero(np.all(coordinates[basis.coefficient_count :] == 0, axis=0))
    C, ell = coordinates[: basis.coefficient_count, native], np.asarray(basis.n)
    exact = C.T @ ((OUTER * 4 * np.pi * ell / (2 * ell + 1))[:, None] * C)
    error = (gram[np.ix_(native, native)] - exact) / np.sqrt(
        np.diag(exact)[:, None] * np.diag(exact)
    )
    np.savez_compressed(
        args.output,
        gram=gram,
        upper_coordinates=coordinates,
        source_moments=moments,
        gradient_moments=expected,
    )
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("potential_source_energy.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        reference_sha256=reference_hash,
        geometry_sha256=geometry_hash,
        relative_moment_error=moment_error.tolist(),
        native_field_count=len(native),
        maximum_scaled_native_energy_error=float(abs(error).max()),
        relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Upper regular-ball energy complete",
        result["elapsed_seconds"],
        result["maximum_scaled_native_energy_error"],
        flush=True,
    )


if __name__ == "__main__":
    main()
