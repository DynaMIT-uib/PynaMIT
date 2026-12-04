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
from experiments.igrf.boundary_geometry import potential_boundary_modes, upper_potential_parameters
from experiments.igrf.surface_scalar import splines
from kompe import SHBasis
from potential_source_energy import (
    poisson_source_quadrature,
    regular_ball_source_kernel,
    source_curve_energy,
)
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import read_steady


def upper_potential_sources(trial, geometry, basis, *, order, longitudes, amplitudes=None):
    """Weak surface sources of the actual scalar, split at every knot.

    Each panel retains its two flux traces. Interior traces cancel
    when continuous; the joined-cap derivative jump remains a physical
    line source. This source is -Delta_S U for energy integration only,
    not an additional current or state. Optional amplitudes integrate
    selected physical fields without constructing every unit source.
    """
    edges = (
        np.unique(
            splines(int(trial["upper_spline_intervals"]), int(trial["upper_spline_degree"])).t
        )
        if "upper_spline_intervals" in trial
        else np.array([0.0, 1.0])
    ) * (np.pi / 2)
    count = (
        trial["upper_potential_coordinates"].shape[-1]
        if amplitudes is None
        else amplitudes.shape[1]
    )
    z, w = roots_legendre(2 * order)
    interpolation = BarycentricInterpolator(z, np.eye(len(z)), rng=0)
    derivative, endpoints = interpolation.derivative(z), interpolation([-1, 1])
    longitude = np.arange(longitudes) * 2 * np.pi / longitudes
    curves, tangents, charges = [], [], []
    expected = np.zeros((basis.coefficient_count, count))
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        half, mid = (hi - lo) / 2, (hi + lo) / 2
        angle, v = np.broadcast_arrays((mid + half * z[:, None]), longitude)
        labels = np.column_stack((angle.ravel(), v.ravel(), np.zeros(angle.size)))
        points, jacobian = tube_jacobian(geometry["cap"], labels)
        for leg in (0, 1):
            jac = jacobian[:, :2, leg]
            table = dict(points=points[:, leg], labels=labels, leg=np.full(len(labels), leg))
            gradient = potential_boundary_modes(
                trial, geometry, table, None, lower=False, amplitudes=amplitudes
            )
            source = poisson_source_quadrature(
                gradient.reshape(len(z), longitudes, 3, count),
                jac.reshape(len(z), longitudes, 2, 3),
                w * half,
                derivative / half,
                endpoints,
            )
            charges.append(source)
            G = spherical_arrays(points[:, leg], basis)[3] / OUTER
            area = np.linalg.norm(np.cross(jac[:, 0], jac[:, 1]), axis=-1)
            weight = np.repeat(w * half, longitudes) * 2 * np.pi / longitudes
            expected += np.einsum("pck,pcj,p->kj", G, gradient, weight * area, optimize=True)
        angle, v = np.broadcast_arrays(mid + half * np.r_[z, -1, 1][:, None], longitude)
        labels = np.column_stack((angle.ravel(), v.ravel(), np.zeros(angle.size)))
        points, jacobian = tube_jacobian(geometry["cap"], labels)
        for leg in (0, 1):
            curves.append(points[:, leg].reshape(-1, longitudes, 3))
            tangents.append(jacobian[:, 1, leg].reshape(-1, longitudes, 3))
    curves, tangents, charges = map(np.concatenate, (curves, tangents, charges))
    moments = np.zeros_like(expected)
    for start in range(0, curves.size // 3, 256):
        Y = spherical_arrays(
            curves.reshape(-1, 3)[start : start + 256], basis, include_gradient=False
        )[2]
        moments += Y.T @ charges.reshape(-1, count)[start : start + 256]
    return curves, tangents, charges, moments, expected


def main():
    """Integrate physical gradients and retain endpoint fluxes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True, help="Half the open Gauss count.")
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--kernel-order", type=int, required=True)
    parser.add_argument(
        "--moment-degree",
        type=int,
        help="Independent harmonic source-moment check; not an energy cutoff.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence filename.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.reference)
    reference_hash = parent["sha256"]
    geometry_path = Path(parent["geometry"])
    geometry_hash = parent["provenance"][str(geometry_path)]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    coordinates = trial["upper_potential_coordinates"]
    joined = "upper_spline_intervals" in trial
    native_degree = None if joined else upper_potential_parameters(trial)[0]
    degree = args.moment_degree or (24 if joined else native_degree)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    curves, tangents, charges, moments, expected = upper_potential_sources(
        trial, geometry, basis, order=args.order, longitudes=args.longitudes
    )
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
    native, native_error = [], None
    if not joined:
        native_basis = SHBasis(native_degree, native_degree, legendre_method="scipy")
        native = np.flatnonzero(np.all(coordinates[native_basis.coefficient_count :] == 0, axis=0))
        C, ell = coordinates[: native_basis.coefficient_count, native], np.asarray(native_basis.n)
        exact = C.T @ ((OUTER * 4 * np.pi * ell / (2 * ell + 1))[:, None] * C)
        error = (gram[np.ix_(native, native)] - exact) / np.sqrt(
            np.diag(exact)[:, None] * np.diag(exact)
        )
        native_error = float(abs(error).max()) if len(native) else None
    np.savez_compressed(
        args.output,
        gram=gram,
        upper_coordinates=coordinates,
        **{
            k: v
            for k, v in trial.items()
            if k.startswith("upper_") and k != "upper_interface_start"
        },
        source_moments=moments,
        gradient_moments=expected,
    )
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(potential_boundary_modes.__code__.co_filename),
        Path(__file__).with_name("potential_source_energy.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
        Path("experiments/igrf/surface_scalar.py"),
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
        maximum_scaled_native_energy_error=native_error,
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
