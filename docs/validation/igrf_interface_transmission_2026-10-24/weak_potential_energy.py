"""All-space lower-potential energy from first derivatives of the trial.

The auxiliary source rho=-Delta_S chi is defined weakly, including
interface fluxes. It is NOT a new FAC or an evolved state. Shared
endpoint quadrature nodes retain the flux from both adjacent panels.
The bounded source kernel then includes the lower ball, the exterior,
and every cross term. No harmonic cutoff defines this energy.
With --tied-source-order also include the current-tied potentials and
both directed cross terms. Exact harmonic/source pairings provide an
independent check on the cross terms for purely harmonic free fields.

This is a quadrature check, not a solved or accepted trajectory.
Source moments are compared independently with scalar integrals;
radial and longitude refinement must also check the energy itself.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from kompe import SHBasis
from magnetic_fields import read_fields
from potential_source_energy import (
    harmonic_source_pairing,
    lifting_sources,
    poisson_source_quadrature,
    source_energy,
    weak_poisson_charges,
)
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse import csr_array, hstack, issparse, vstack
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from source_pairing import curve_pairing


def potential_sources(
    trial,
    geometry,
    amplitudes,
    *,
    order,
    longitudes,
    degree,
    radial_source,
    sparse=False,
    progress=False,
):
    """Weak sources of the actual scalar and independent scalar moments.

    Split at the physical spline knots and sample gradients at open
    Gauss nodes. The continuous rule retains polynomial flux
    divergence and endpoint traces; the nodal control places the
    weak-source action at Lobatto nodes. Pole and interface gradient
    limits are consequently never guessed.
    Retain coincident endpoint nodes: the exact finite kernel adds
    their charges without a tolerance-based coordinate merge.
    Sparse output preserves exact zero support panel by panel, avoiding
    the full dense point/field table for a whole-trial preparation.
    degree=None omits the independent scalar harmonic moments when
    only the weak sources are needed, as in current coupling.
    progress reports completed source blocks to the caller's log;
    these messages are not numerical restart checkpoints.
    """
    started = perf_counter()
    if progress:
        print("Preparing potential sources for", amplitudes.shape[1], "fields", flush=True)
    coefficients = lower_potential_coefficients(trial, trial["projection"], amplitudes)
    basis = None if degree is None else SHBasis(degree, degree, legendre_method="scipy")
    scalar_moments = None if basis is None else np.zeros((len(basis.n), amplitudes.shape[1]))
    knots = np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1)
    chart_knots = (
        np.union1d(knots, trial.get("lower_closed_knots", [])),
        np.union1d(knots, trial.get("lower_cap_knots", ())),
    )
    block_count = sum(2 * (len(edges) - 1) for edges in chart_knots)
    z, w = roots_legendre(2 * order)
    nodes = -np.cos(np.pi * np.arange(order) / (order - 1))
    interpolation = BarycentricInterpolator(nodes, np.eye(order), rng=0)
    values, derivatives = interpolation(z), interpolation.derivative(z)
    flux_polynomial = BarycentricInterpolator(z, np.eye(len(z)), rng=0)
    flux_derivative, endpoints = flux_polynomial.derivative(z), flux_polynomial([-1, 1])
    source_nodes = np.r_[z, -1, 1] if radial_source == "continuous" else nodes
    longitude = np.arange(longitudes) * 2 * np.pi / longitudes
    positions, tangents, sources = [], [], []
    for region, name in enumerate(("closed", "cap")):
        knots = chart_knots[region]
        angles = (
            np.arcsin(knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2)))
            if name == "closed"
            else np.arcsin(knots)
        )
        for panel, (left, right) in enumerate(zip(angles[:-1], angles[1:], strict=True)):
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
                count = amplitudes.shape[1]
                dtype = np.result_type(amplitudes, float)
                gradient = np.empty((len(labels), 3, count), dtype=dtype)
                scalar = None if basis is None else np.empty((len(labels), count), dtype=dtype)
                # Regional basis evaluation has large temporary arrays.
                # Bound points without repeating the geometry traversal.
                for first in range(0, len(labels), 1024):
                    part = slice(first, first + 1024)
                    value, derivative = lower_potential_traces(
                        trial,
                        geometry,
                        {key: data[part] for key, data in table.items()},
                        trial["projection"],
                        coefficients=coefficients,
                        include_scalar=basis is not None,
                    )
                    gradient[part] = derivative
                    if scalar is not None:
                        scalar[part] = value
                    del value, derivative
                # Flux differentiation is independent for each field.
                # Its Fourier workspace need not contain every column.
                blocks = []
                gradient = gradient.reshape(2 * order, longitudes, 3, count)
                for first in range(0, count, 256):
                    args = (
                        gradient[..., first : first + 256],
                        jacobian.reshape(2 * order, longitudes, 2, 3),
                        w * (right - left) / 2,
                    )
                    charges = (
                        poisson_source_quadrature(
                            *args, flux_derivative * 2 / (right - left), endpoints
                        )
                        if radial_source == "continuous"
                        else weak_poisson_charges(*args, values, derivatives * 2 / (right - left))
                    )
                    charges = charges.reshape(-1, charges.shape[-1])
                    blocks.append(csr_array(charges) if sparse else charges)
                    del args, charges
                sources.append(hstack(blocks, format="csr") if sparse else np.hstack(blocks))
                del gradient, blocks
                if basis is not None:
                    area = np.linalg.norm(np.cross(jacobian[:, 0], jacobian[:, 1]), axis=-1)
                    weights = (
                        np.repeat(w * (right - left) / 2, longitudes) * 2 * np.pi / longitudes
                    )
                    weighted = (weights * area)[:, None] * scalar
                    if sparse:
                        weighted = csr_array(weighted)
                    for start in range(0, len(scalar), 256):
                        part = slice(start, start + 256)
                        Y = spherical_arrays(table["points"][part], basis, include_gradient=False)[
                            2
                        ]
                        scalar_moments += Y.T @ weighted[part]
                del scalar
                if progress:
                    print(
                        "Prepared potential-source block",
                        len(sources),
                        "/",
                        block_count,
                        name,
                        "panel",
                        panel + 1,
                        "leg",
                        leg,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
            angle, v = np.broadcast_arrays(
                ((left + right) / 2 + (right - left) / 2 * source_nodes)[:, None], longitude
            )
            labels = np.column_stack((angle.ravel(), v.ravel(), np.ones(angle.size)))
            points, J = tube_jacobian(geometry[name], labels)
            positions.extend((points[:, 0], points[:, 1]))
            tangents.extend((J[:, 1, 0], J[:, 1, 1]))
    if progress:
        print("Combining potential-source blocks", flush=True)
    return (
        np.concatenate(positions),
        np.concatenate(tangents),
        vstack(sources, format="csr") if sparse else np.concatenate(sources),
        scalar_moments,
    )


def main():
    """Check source moments independently of energy quadrature."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--fields", type=Path, help="Independent field definitions for full assembly."
    )
    inputs.add_argument("--reference", type=Path, help="Historical solution-based diagnostic.")
    parser.add_argument(
        "--state-key",
        choices=("reference_state", "steady"),
        default="reference_state",
        help="Saved state for contracted checks; not needed with --all-potentials.",
    )
    parser.add_argument(
        "--order",
        type=int,
        required=True,
        help="Half the open Gauss-node count per panel; also the Lobatto count in the nodal control.",
    )
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--radial-source", choices=("continuous", "nodal"), default="continuous")
    periodic = parser.add_mutually_exclusive_group()
    periodic.add_argument(
        "--kernel-order", type=int, help="Integrate periodic curves instead of point sources"
    )
    periodic.add_argument(
        "--relative-order",
        type=int,
        help="Direct Gauss order per half-period of relative longitude.",
    )
    parser.add_argument(
        "--degree", type=int, default=32, help="Moment check only, not energy cutoff"
    )
    parser.add_argument("--columns", type=int, nargs="*", default=[])
    parser.add_argument("--all-potentials", action="store_true")
    parser.add_argument(
        "--tied-source-order",
        type=int,
        help="Also integrate FAC-tied potentials and BOTH free/tied cross directions.",
    )
    parser.add_argument(
        "--current-indices",
        type=int,
        nargs="*",
        default=[],
        help="Tied-potential unit directions, appended to separate regular/log reference fields.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence path.")
    if args.order < 3 or args.longitudes < 2 or (args.all_potentials and args.columns):
        parser.error("Choose a valid quadrature and either all potentials or selected columns.")
    if args.current_indices and args.tied_source_order is None:
        parser.error("Current directions require --tied-source-order.")
    if args.tied_source_order is not None and (
        args.tied_source_order < 1
        or (args.kernel_order is None and args.relative_order is None)
        or (args.all_potentials and args.current_indices)
    ):
        parser.error("Tied sources require a positive order, periodic kernel, and one selection.")
    provenance = {}
    if args.fields is not None:
        if not args.all_potentials:
            parser.error("Field definitions contain no state; use --all-potentials for assembly.")
        saved, parent = read_fields(args.fields, provenance)
        reference_hash, geometry_hash = parent["reference_sha256"], parent["geometry_sha256"]
        input_path = args.fields
    else:
        parent = json.loads(args.reference.with_suffix(".json").read_text())
        reference_hash, geometry_hash = parent["sha256"], parent["provenance"][parent["geometry"]]
        for path, digest in (
            (args.reference, reference_hash),
            (Path(parent["geometry"]), geometry_hash),
        ):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    parser.error(f"Changed input: {path}")
        with np.load(args.reference) as data:
            saved = dict(data)
        input_path = args.reference
    geometry_path = Path(parent["geometry"])
    current_trial = saved if args.tied_source_order is not None else None
    trial = {k.removeprefix("trial_"): v for k, v in saved.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    amplitudes = (
        np.eye(count)
        if args.all_potentials
        else np.column_stack((saved[args.state_key][:count], np.eye(count)[:, args.columns]))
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
        radial_source=args.radial_source,
        sparse=args.all_potentials
        and (args.kernel_order is not None or args.relative_order is not None),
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
    free_curves = (
        points.reshape(-1, args.longitudes, 3),
        tangents.reshape(-1, args.longitudes, 3),
        charges
        if issparse(charges)
        else charges.reshape(-1, args.longitudes, amplitudes.shape[1]),
    )
    directory = args.output.with_suffix(".parts")
    options = dict(
        radius=INNER,
        order=args.kernel_order if args.relative_order is None else args.relative_order,
        method="chord" if args.relative_order is None else "relative",
    )
    if options["order"] is None:
        gram = source_energy(points, charges, radius=INNER)
    else:
        gram = curve_pairing(
            free_curves, free_curves, checkpoint=directory / "free.npz", **options
        )
    free_count = amplitudes.shape[1]
    print("Completed free potential energy", round(perf_counter() - started, 1), flush=True)
    current_amplitudes = None
    harmonic_cross_check, extra_arrays = None, {}
    if args.tied_source_order is not None:
        regular_count = current_trial["current_amplitudes"].shape[1]
        log_count = current_trial["closed_log_amplitudes"].shape[1]
        current_count = regular_count + log_count
        if args.all_potentials:
            # The remaining regular FAC coordinates have exactly zero
            # tied potential, not zero current or zero total energy.
            active = np.r_[
                np.arange(current_trial["coordinates"].shape[1]),
                regular_count + np.arange(log_count),
            ]
            current_amplitudes = np.eye(current_count)[:, active]
        else:
            if args.current_indices and (
                min(args.current_indices) < 0 or max(args.current_indices) >= current_count
            ):
                parser.error("Current index outside the saved trial.")
            reference = current_trial[args.state_key][-current_count:]
            current_amplitudes = np.zeros((current_count, 2))
            current_amplitudes[:regular_count, 0] = reference[:regular_count]
            current_amplitudes[regular_count:, 1] = reference[regular_count:]
            current_amplitudes = np.column_stack(
                (current_amplitudes, np.eye(current_count)[:, args.current_indices])
            )
        tied_curves = lifting_sources(
            current_trial,
            geometry,
            igrf_snapshot(),
            current_amplitudes,
            order=args.tied_source_order,
            longitudes=args.longitudes,
        )
        tied = curve_pairing(
            tied_curves, tied_curves, checkpoint=directory / "tied.npz", **options
        )
        cross = curve_pairing(
            free_curves, tied_curves, checkpoint=directory / "free-tied.npz", **options
        )
        reverse = curve_pairing(
            tied_curves, free_curves, checkpoint=directory / "tied-free.npz", **options
        )
        # Green's identity gives an independent cross-energy formula
        # whenever the free field contains only native harmonics.
        # This test does not truncate either source's self energy.
        tied_points = tied_curves[0].reshape(-1, 3)
        tied_charges = tied_curves[2].reshape(-1, tied.shape[0])
        # The energy assembler needs tied and free traces at the same
        # requested degree, even when the free basis is purely regional.
        # Native harmonic checks may need additional test moments;
        # neither set of moments truncates the source-integrated Gram.
        native_degree = int(trial["lower_potential_degree"])
        moment_degree = max(args.degree, native_degree)
        moment_basis = SHBasis(moment_degree, moment_degree, legendre_method="scipy")
        moment_degrees = np.asarray(moment_basis.n)
        tied_moments = np.zeros((len(moment_degrees), tied.shape[0]))
        for start in range(0, len(tied_points), 256):
            Y = spherical_arrays(
                tied_points[start : start + 256], moment_basis, include_gradient=False
            )[2]
            tied_moments += Y.T @ tied_charges[start : start + 256]
        harmonics, regional = lower_potential_coefficients(trial, trial["projection"], amplitudes)
        native = (
            np.arange(free_count)
            if regional is None
            else np.flatnonzero(np.all(regional == 0, axis=0))
        )
        if len(native):
            native_rows = moment_degrees <= native_degree
            expected_cross = harmonic_source_pairing(
                harmonics[:, native],
                moment_degrees[native_rows],
                tied_moments[native_rows],
                radius=INNER,
            )
            scale = np.sqrt(np.diag(gram)[native, None] * np.diag(tied)[None, :])
            errors = np.stack(
                (cross[native] - expected_cross, reverse[:, native].T - expected_cross)
            )
            if np.any(errors[:, scale == 0] != 0):
                raise ValueError("Nonzero cross term for a zero-energy potential.")
            errors = np.divide(errors, scale, out=np.zeros_like(errors), where=scale != 0)
            harmonic_cross_check = dict(
                free_field_indices=native.tolist(),
                maximum_self_energy_scaled_error_by_direction=np.max(
                    abs(errors), axis=(1, 2)
                ).tolist(),
                note="Exact harmonic/source identity at the same tied-source rule; not a bound on its source quadrature.",
            )
            extra_arrays.update(
                harmonic_cross_expected=expected_cross, harmonic_cross_free_indices=native
            )
        retained = moment_degrees <= args.degree
        extra_arrays["tied_source_moments"] = tied_moments[retained]
        extra_arrays["tied_moment_degrees"] = moment_degrees[retained]
        gram = np.block([[gram, cross], [reverse, tied]])
        amplitudes = np.pad(amplitudes, ((0, 0), (0, current_amplitudes.shape[1])))
        current_amplitudes = np.pad(current_amplitudes, ((0, 0), (free_count, 0)))
        print("Completed free/tied cross terms", gram.shape, flush=True)
    np.savez_compressed(
        args.output,
        gram=gram,
        potential_amplitudes=amplitudes,
        source_moments=source_moments,
        scalar_moments=scalar_moments,
        **({"current_amplitudes": current_amplitudes} if current_amplitudes is not None else {}),
        **extra_arrays,
    )
    paths = [
        input_path,
        input_path.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("potential_source_energy.py"),
        Path(__file__).with_name("source_pairing.py"),
        Path(__file__).with_name("magnetic_fields.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
    ]
    for path in paths + [args.output]:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        reference_sha256=reference_hash,
        geometry_sha256=geometry_hash,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_count=len(points),
        free_field_count=free_count,
        tied_field_count=len(gram) - free_count,
        field_order="free potentials, then tied potentials; saved coefficient maps define every field",
        moment_scope="free potentials only; moments do not include appended tied fields",
        harmonic_cross_check=harmonic_cross_check,
        relative_moment_error=moment_error.tolist(),
        total_charge=charges.sum(axis=0).tolist(),
        relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=provenance[str(args.output)],
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Completed weak potential check", result["elapsed_seconds"], moment_error, flush=True)


if __name__ == "__main__":
    main()
