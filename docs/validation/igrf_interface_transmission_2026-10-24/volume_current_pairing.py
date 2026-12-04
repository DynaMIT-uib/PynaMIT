"""Observation-relative longitude integration of volume FAC flux.

The normal magnetic pairing uses the unchanged, bounded Poisson kernel.
At fixed field-line fraction, source longitude is target longitude plus
an integrated offset. This resolves close approaches without a global
source lattice, a source displacement or a new physical mode. Angle and
field-line fraction quadrature must still be independently refined.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from numpy.polynomial import chebyshev as cheb
from potential_current_energy import (
    poisson_current_kernel,
    poisson_source_tests,
    source_current_pairing,
)
from scipy.integrate import quad_vec
from scipy.sparse import issparse
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_tube_field import tube_radius


def _longitude_values(coefficients, orders, longitude, offset):
    """Evaluate the same finite series, using FFT on a uniform circle.

    Move the Fourier-mode axis to a leading longitude-value axis.
    Fold frequencies only AFTER applying their exact offset phases;
    this evaluates all modes at the requested nodes, without truncation.
    Irregular diagnostic points use the direct finite sum.
    """
    count = len(longitude)
    if np.array_equal(longitude, longitude[0] + np.arange(count) * (2 * np.pi / count)):
        coefficients = np.moveaxis(coefficients, 1, 0)
        shifted = coefficients * np.exp(1j * orders * (longitude[0] + offset))[:, None, None, None]
        folded = np.zeros((count, *coefficients.shape[1:]), dtype=complex)
        np.add.at(folded, orders.astype(int) % count, shifted)
        return np.fft.ifft(folded, axis=0).real * count
    phase = np.exp(1j * (longitude[:, None] + offset) * orders)
    return np.einsum("vo,aolc->valc", phase, coefficients, optimize=True).real


def volume_flux_pairing(
    geometry,
    points,
    charges,
    longitude,
    regular,
    logarithmic,
    *,
    degree,
    longitude_degree,
    fraction,
    order,
    radius,
    rtol=None,
    atol=0.0,
    source_longitudes=None,
    relative_order=None,
    longitude_shift=0.0,
    progress=False,
    workers=1,
):
    """One volume slice, before its along-line quadrature weight.

    regular contains the same full current coordinates as the fixed
    source rule; select this geometry's region and both leg orientations
    explicitly. charges(point,test) already includes surface weights.
    Contract saved current fields before calling for small diagnostics.
    The Fourier product used for the conserved flux is exact: its grid
    resolves the sum of the geometry and current bandwidths. Normalized
    positions are evaluated continuously, not Fourier-interpolated anew.
    rtol controls the whole pairing's maximum norm, not each equation's
    relative error; small moments need independent refinement checks.
    Alternatively, source_longitudes uses a fixed periodic source rule
    on the identical curves. Its origin/refinement controls can then
    be compared with the adaptive result before full-matrix assembly.
    relative_order uses Gauss quadrature in delta=+/-pi*t^4, resolving
    near contact without a global fine grid. Fourier kernel moments
    act on current coefficients only after integration, so full-matrix
    assembly and contracted diagnostics share the same calculation.
    Longitude workers own separate accumulators. Start Python with
    single-threaded native BLAS when workers > 1 (see the local BLAS
    concurrency regression); workers change execution, not quadrature.
    """
    if sum(x is not None for x in (rtol, source_longitudes, relative_order)) != 1:
        raise ValueError("Choose adaptive, periodic or relative Gauss longitude quadrature.")
    if relative_order is not None and relative_order < 1:
        raise ValueError("Relative Gauss order must be positive.")
    if workers < 1 or (workers != 1 and relative_order is None):
        raise ValueError("Positive longitude workers require relative Gauss quadrature.")
    region = geometry["region"]
    z, w = roots_legendre(order)
    s, ws = (z + 1) / 2, w / 2
    angle, measure = np.pi / 2 * s, np.pi / 2 * ws
    if region == "closed" and logarithmic is not None:
        angle, measure = np.pi / 2 * s * (2 - s), np.pi * (1 - s) * ws

    # Restrict the traced position and fraction derivative to these
    # angles. Only longitude remains inside the adaptive integration.
    restricted = []
    for c in (geometry["coefficients"], geometry["derivatives"]):
        along = cheb.chebvander(2 * fraction - 1, c.shape[1] - 1).ravel()
        c = np.tensordot(along, c, axes=(0, 1))
        angular = cheb.chebvander(4 * angle / np.pi - 1, len(c) - 1)
        restricted.append((angular @ c.reshape(len(c), -1)).reshape(order, *c.shape[1:]))
    geometry_coefficients = np.concatenate(restricted, axis=-1)
    source_radius = tube_radius(region, angle, fraction)[0]

    boundary = geometry["boundaries"][INNER]
    bandwidth = int(np.max(abs(boundary["orders"]))) + max(
        longitude_degree, 0 if logarithmic is None else (len(logarithmic) - 1) // 2
    )
    count = 2 * bandwidth + 1
    source_longitude = 2 * np.pi * np.arange(count) / count
    a, v = np.broadcast_arrays(angle[:, None], source_longitude)
    flux = current_flux_density(
        boundary,
        a,
        v,
        radial_degree=degree,
        longitude_degree=longitude_degree,
        cap_profile="grazing",
    )
    size = (degree + 1) * (2 * longitude_degree + 1)
    coefficients = (
        np.broadcast_to(regular[:size], (2, size, regular.shape[1]))
        if region == "closed"
        else regular[size : 3 * size].reshape(2, size, -1)
    )
    density = np.einsum("pi,lif->plf", flux, coefficients, optimize=True)
    if region == "closed" and logarithmic is not None:
        extra = (
            current_flux_density(
                boundary,
                a,
                v,
                radial_degree=0,
                longitude_degree=(len(logarithmic) - 1) // 2,
                cap_profile="grazing",
                closed_profile="logarithmic",
            )
            @ logarithmic
        )
        density += extra[:, None]
    density = density.reshape(order, count, 2, -1)
    density *= measure[:, None, None, None] * np.array([-1, 1])[None, None, :, None]
    density_coefficients = np.fft.fft(density, axis=1) / count
    density_orders = np.fft.fftfreq(count, d=1 / count)

    def source_geometry(v, offset):
        """Evaluate the same curves for fixed and adaptive rules."""
        vectors = _longitude_values(geometry_coefficients, geometry["orders"], v, offset)
        direction, derivative = vectors[..., :3], vectors[..., 3:]
        norm = np.linalg.norm(direction, axis=-1)[..., None]
        n = direction / norm
        positions = source_radius[None, :, None, None] * n
        # A radial source element has exactly zero normal magnetic
        # flux through a sphere. Retain the transverse part of X_f.
        tangent = (
            source_radius[None, :, None, None]
            * (derivative - n * np.sum(n * derivative, axis=-1)[..., None])
            / norm
        )
        return positions, tangent

    if source_longitudes is not None:
        v = np.arange(source_longitudes) * (2 * np.pi / source_longitudes)
        positions, tangent = source_geometry(v, longitude_shift)
        if regular.shape[1] > min(256, len(points), charges.shape[1]):
            # Integrate the scalar tests, then project the source
            # longitude by FFT BEFORE expanding current coordinates.
            # This is the exact periodic sum, including folded modes;
            # no physical Fourier coefficient is truncated.
            pairing = np.zeros((charges.shape[1], regular.shape[1]))
            phase = np.exp(1j * density_orders * longitude_shift)
            modes = (-density_orders.astype(int)) % source_longitudes
            for start in range(0, order, 4):
                stop = min(start + 4, order)
                values = poisson_source_tests(
                    points,
                    charges,
                    positions[:, start:stop].reshape(-1, 3),
                    tangent[:, start:stop].reshape(-1, 3),
                    radius=radius,
                ).reshape(charges.shape[1], source_longitudes, stop - start, 2)
                moments = np.fft.fft(values, axis=1)[:, modes] / source_longitudes
                moments *= phase[None, :, None, None]
                pairing += (
                    2
                    * np.pi
                    * np.einsum(
                        "pkal,aklf->pf", moments, density_coefficients[start:stop], optimize=True
                    ).real
                )
        else:
            density = _longitude_values(density_coefficients, density_orders, v, longitude_shift)
            pairing = source_current_pairing(
                points,
                charges,
                positions.reshape(-1, 3),
                tangent.reshape(-1, 3),
                density.reshape(-1, regular.shape[1]) * (2 * np.pi / source_longitudes),
                radius=radius,
            )
        return pairing, dict(
            rule="periodic",
            source_longitudes=source_longitudes,
            longitude_shift=longitude_shift,
            estimated_absolute_error=None,
        )

    v, inverse = np.unique(longitude, return_inverse=True)
    if relative_order is not None:
        started = perf_counter()
        # The same change of variable as the potential-source form.
        # It changes integration density, never the source geometry.
        z, w = roots_legendre(relative_order)
        t, w = (z + 1) / 2, w / 2
        delta = np.r_[-np.pi * t**4, np.pi * t**4]
        weight = np.tile(4 * np.pi * t**3 * w, 2)
        # Real currents need one constant and cosine/sine pairs,
        # not separate positive/negative complex Fourier coordinates.
        modes = np.arange(bandwidth + 1)
        phase = (v[:, None, None] + delta[None, :, None]) * modes
        analysis = weight[None, :, None] * np.concatenate(
            (np.cos(phase), np.sin(phase[..., 1:])), axis=-1
        )
        positions, tangent = source_geometry((v[:, None] + delta).ravel(), 0.0)
        shape = (len(v), len(delta), order, 2, 3)
        positions, tangent = positions.reshape(shape), tangent.reshape(shape)
        charges = charges.tocsr() if issparse(charges) else charges
        current_columns = np.flatnonzero(np.any(density_coefficients != 0, axis=(0, 1, 2)))
        positive = density_coefficients[:, : bandwidth + 1, :, current_columns]
        density_coefficients = np.concatenate((positive.real, -positive[:, 1:].imag), axis=1)
        density_coefficients[:, 1:] *= 2
        groups = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
        pairing = np.zeros((charges.shape[1], regular.shape[1]))

        def integrate_longitudes(indices):
            # Keep moments for every angle, not every source point.
            # Each fixed scalar block is prepared once, then reused
            # across the angle quadrature. Workers never share writes.
            tested = np.zeros((charges.shape[1], order, 2, count))
            for i in indices:
                rows = groups[i]
                source_blocks = [
                    (
                        start,
                        min(start + 4, order),
                        positions[i, :, start : start + 4].reshape(-1, 3),
                        tangent[i, :, start : start + 4].reshape(-1, 3),
                    )
                    for start in range(0, order, 4)
                ]
                for first in range(0, len(rows), 64):
                    part = rows[first : first + 64]
                    block = charges[part]
                    columns = (
                        np.unique(block.indices)
                        if issparse(block)
                        else np.flatnonzero(np.any(block != 0, axis=0))
                    )
                    if not len(columns):
                        continue
                    block = block[:, columns]
                    # Keep the global table sparse and use BLAS on
                    # its small supported point/column blocks.
                    block = block.toarray() if issparse(block) else block
                    target = points[part]
                    # Sorted support is usually a few contiguous runs.
                    # Slice views avoid the gather/copy/scatter of
                    # tested[columns] += value without filling gaps.
                    edges = np.r_[0, np.flatnonzero(np.diff(columns) != 1) + 1, len(columns)]
                    runs = [
                        (slice(columns[a], columns[b - 1] + 1), slice(a, b))
                        for a, b in zip(edges[:-1], edges[1:], strict=True)
                    ]
                    for start, stop, source, direction in source_blocks:
                        kernel = poisson_current_kernel(
                            target, source, direction, radius=radius
                        ).reshape(len(part), len(delta), stop - start, 2)
                        moments = np.einsum("pdal,dk->palk", kernel, analysis[i], optimize=True)
                        value = (block.T @ moments.reshape(len(part), -1)).reshape(
                            len(columns), stop - start, 2, count
                        )
                        for destination, local in runs:
                            tested[destination, start:stop] += value[local]
                if progress and (i + 1) % 16 == 0:
                    print(
                        "Integrated volume longitude group",
                        region,
                        i + 1,
                        "/",
                        len(groups),
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
            return tested

        if workers == 1:
            tested = integrate_longitudes(range(len(groups)))
        else:
            # Fixed partition/reduction order makes repeated runs
            # reproducible, with only one accumulator per worker.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = pool.map(
                    integrate_longitudes, np.array_split(np.arange(len(groups)), workers)
                )
                tested = next(results)
                for value in results:
                    tested += value
        for start in range(0, order, 4):
            stop = min(start + 4, order)
            # Apply the current map once per angle block, not once
            # per target-point block. This matters for the full basis.
            currents = density_coefficients[start:stop].transpose(0, 2, 1, 3)
            pairing[:, current_columns] += tested[:, start:stop].reshape(
                charges.shape[1], -1
            ) @ currents.reshape((stop - start) * 2 * count, len(current_columns))
            if progress:
                print(
                    "Integrated volume source angles",
                    region,
                    stop,
                    "/",
                    order,
                    "fraction",
                    fraction,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
        return pairing, dict(
            rule="relative-gauss",
            relative_order=relative_order,
            evaluations=len(delta),
            estimated_absolute_error=None,
        )

    if issparse(charges):
        charges = charges.toarray()

    def integrand(offset):
        positions, tangent = source_geometry(v, offset)
        density = _longitude_values(density_coefficients, density_orders, v, offset)
        kernel = poisson_current_kernel(
            points,
            positions[inverse].reshape(len(points), -1, 3),
            tangent[inverse].reshape(len(points), -1, 3),
            radius=radius,
            paired=True,
        ).reshape(len(points), order, 2)
        field = np.einsum("pal,palf->pf", kernel, density[inverse], optimize=True)
        return charges.T @ field

    pairing, error, info = quad_vec(
        integrand,
        -np.pi,
        np.pi,
        points=[0],
        epsrel=rtol,
        epsabs=atol,
        norm="max",
        full_output=True,
    )
    if not info.success:
        raise RuntimeError(f"Volume flux quadrature failed: {info.message}")
    return pairing, dict(
        estimated_absolute_error=float(error), evaluations=int(info.neval), rtol=rtol, atol=atol
    )


def main():
    """Compare slices of an existing fixed-field diagnostic.

    Fraction indices refer to its original along-line Gauss rule.
    Reuse exactly its scalar tests and current amplitudes; optional
    order/count overrides change integration, never the saved fields.
    """
    from steady_check import read_steady
    from volume_sources import saved_current_coordinates
    from weak_potential_energy import potential_sources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-pairing", type=Path, required=True)
    parser.add_argument("--region", choices=("closed", "cap"), required=True)
    parser.add_argument("--fractions", type=int, nargs="+", required=True)
    parser.add_argument("--potential-longitudes", type=int)
    parser.add_argument("--source-order", type=int)
    parser.add_argument("--longitude-origin", type=float, default=0.0)
    rule = parser.add_mutually_exclusive_group(required=True)
    rule.add_argument("--rtol", type=float)
    rule.add_argument("--source-longitudes", type=int)
    rule.add_argument("--relative-order", type=int)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Relative-quadrature longitude workers; launch with single-threaded native BLAS.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or (args.workers != 1 and args.relative_order is None):
        parser.error("Positive longitude workers require relative Gauss quadrature.")
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    thread_environment = verify_worker_environment(args.workers)
    report_path = args.fixed_pairing.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with args.fixed_pairing.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"] or report["full_trial"]:
        parser.error("Require an unchanged contracted diagnostic, not the full trial form.")
    fixed = report["options"]
    h, geometry, parent = read_steady(Path(fixed["reference"]))
    if (
        parent["sha256"] != report["reference_sha256"]
        or parent["provenance"][parent["geometry"]] != report["geometry_sha256"]
    ):
        parser.error("Changed source trial or geometry.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower_count = int(trial["upper_interface_start"])
    with np.load(args.fixed_pairing) as saved:
        tests, current_map = saved["potential_amplitudes"], saved["current_amplitudes"]
    if np.any(tests[lower_count:]):
        parser.error("This check requires free lower scalar tests, without tied or upper fields.")
    f, wf = roots_legendre(fixed["along_order"])
    f, wf = (f + 1) / 2, wf / 2
    if any(i < 0 or i >= len(f) for i in args.fractions):
        parser.error("Fraction index outside the original along-line rule.")
    n = (
        fixed["potential_longitudes"]
        if args.potential_longitudes is None
        else args.potential_longitudes
    )
    order = fixed["source_order"] if args.source_order is None else args.source_order
    started = perf_counter()
    positions, _, charges, _ = potential_sources(
        trial,
        geometry,
        tests[:lower_count],
        order=fixed["potential_order"],
        longitudes=n,
        degree=1,
        radial_source="continuous",
    )
    rows = np.flatnonzero(np.any(charges != 0, axis=1))
    positions, charges = positions[rows], charges[rows]
    longitude = rows % n * (2 * np.pi / n) + args.longitude_origin
    regular, logarithmic = saved_current_coordinates(h)
    regular = regular @ current_map
    logarithmic = None if logarithmic is None else logarithmic @ current_map
    paths = [
        args.fixed_pairing,
        report_path,
        Path(fixed["reference"]),
        Path(fixed["reference"]).with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(__file__).with_name(name)
            for name in (
                "potential_current_energy.py",
                "weak_potential_energy.py",
                "potential_source_energy.py",
                "volume_sources.py",
            )
        ],
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    output = dict(
        scope=__doc__,
        thread_environment=thread_environment,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        slices=[],
        executed_source=Path(__file__).read_text(),
    )
    print("Prepared", len(positions), "scalar-source points", flush=True)
    for index in args.fractions:
        before = perf_counter()
        value, rule = volume_flux_pairing(
            geometry[args.region],
            positions,
            charges,
            longitude,
            regular,
            logarithmic,
            degree=int(h["current_degree"]),
            longitude_degree=int(h["current_longitude_degree"]),
            fraction=f[index],
            order=order,
            radius=INNER,
            rtol=args.rtol,
            atol=args.atol,
            source_longitudes=args.source_longitudes,
            relative_order=args.relative_order,
            longitude_shift=args.longitude_origin,
            workers=args.workers,
        )
        output["slices"].append(
            dict(
                index=index,
                fraction=float(f[index]),
                weight=float(wf[index]),
                pairing=(wf[index] * value).tolist(),
                rule=rule,
                elapsed_seconds=perf_counter() - before,
            )
        )
        output["elapsed_seconds"] = perf_counter() - started
        output["complete"] = len(output["slices"]) == len(args.fractions)
        pending = args.output.with_suffix(".pending.json")
        pending.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        pending.replace(args.output)
        print(
            "Integrated",
            args.region,
            index,
            "seconds",
            round(perf_counter() - before, 1),
            rule,
            flush=True,
        )


if __name__ == "__main__":
    main()
