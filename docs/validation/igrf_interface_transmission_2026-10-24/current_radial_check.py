"""Check interpolation and Ampere continuity at independent radii.

For each retained harmonic, div(j)=0 requires
    r*djr/dr + 2*jr = l*(l+1)*jcf.
The right side is integrated from the transported physical currents,
not differentiated from the saved radial interpolant. It therefore
tests more than interpolation at its own source nodes. All bounded,
logarithmic and sheet directions, and their saved-state combination,
are retained. Neither boundary potentials nor forcing are changed.

Errors refer to specified finite harmonic bands. Distributional sheet
currents do not have a full pointwise or L2 current norm. These checks
are not, by themselves, energy, Faraday or trajectory validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from kompe import SHBasis
from lower_work_fields import digest
from numpy.polynomial import chebyshev as cheb
from scipy.sparse import csc_array
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def radial_moments(coefficients, degrees, radius):
    """Return interpolated factors and t*jcf inferred from radial flux.

    t=sqrt(R-r), z=2*t/sqrt(R-a)-1. Input coefficients represent
    (jr,t*jcf,t*jdf). Multiplying the continuity identity by t avoids
    dividing a finite derivative by a vanishing grazing coordinate.
    This evaluates a derivative; it does not enforce the identity.
    """
    span, t = np.sqrt(OUTER - INNER), np.sqrt(OUTER - radius)
    z = 2 * t / span - 1
    values = (
        cheb.chebvander(z, len(coefficients) - 1) @ coefficients.reshape(len(coefficients), -1)
    ).reshape(coefficients.shape[1:])
    derivative = cheb.chebder(coefficients[:, 0], axis=0)
    jr_z = (
        cheb.chebvander(z, len(derivative) - 1) @ derivative.reshape(len(derivative), -1)
    ).reshape(coefficients.shape[2:])
    N = np.asarray(degrees) * (np.asarray(degrees) + 1)
    return values, (2 * t * values[0] - radius * jr_z / span) / N[:, None]


def main():
    """Hold physical probes fixed while varying radial interpolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansions", type=Path, nargs="+", required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[24, 48, 96, 192])
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.17, 0.51, 0.89, 0.997])
    parser.add_argument("--source-order", type=int, default=384)
    parser.add_argument("--longitudes", type=int, default=640)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve evidence; choose a fresh output.")
    if min(args.degrees) < 1 or min(args.fractions) <= 0 or max(args.fractions) >= 1:
        parser.error("Use positive harmonic degrees and strictly interior radii.")
    reports = [json.loads(path.read_text()) for path in args.expansions]
    reference = reports[0]
    state_path = Path(reference["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    if digest(geometry_path) != state["provenance"][str(geometry_path)]:
        parser.error("Changed geometry.")
    for report in reports:
        for key in ("state_sha256", "probes", "current_basis"):
            if report[key] != reference[key]:
                parser.error("Compare the same physical state and independent current probes.")
        if max(args.degrees) > max(report["options"]["degrees"]):
            parser.error("Every expansion must contain each requested harmonic band.")
    first = args.expansions[0].with_suffix(".parts") / "shell-00.npz"
    if digest(first) != reference["checkpoints"][str(first)]:
        parser.error("Changed current probes.")
    with np.load(first) as saved:
        amplitudes = saved["amplitudes"]
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **reference["current_basis"])
    if args.longitudes <= 2 * (max(args.degrees) + max(current.closed[1], current.cap[1])):
        parser.error("Resolve both current and observer longitude bandwidths.")
    coordinates = current.coordinates()
    coordinates = dict(
        coordinates,
        **{
            key: csc_array(coordinates[key] @ amplitudes)
            for key in ("regular", "logarithmic", "lifting")
        },
    )
    basis = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    source_paths = [
        Path(__file__),
        Path(shell_current_operator.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
    ]
    provenance = {
        str(p): digest(p)
        for p in [*source_paths, *args.expansions, state_path, geometry_path, first]
    }
    parts.mkdir()
    started, direct, checkpoints = perf_counter(), [], {}
    radii = INNER + (OUTER - INNER) * np.asarray(args.fractions)
    for i, radius in enumerate(radii):
        operator, _ = shell_current_operator(
            geometry,
            basis,
            radius,
            coordinates,
            order=args.source_order,
            longitudes=args.longitudes,
            method="ducc",
        )
        factors = np.array([1, np.sqrt(OUTER - radius), np.sqrt(OUTER - radius)])
        values = operator(np.eye(amplitudes.shape[1])) * factors[:, None, None]
        direct.append(values)
        path = parts / f"source-{i:02d}.npz"
        np.savez_compressed(path, current_factors=values, degrees=ell)
        checkpoints[str(path)] = digest(path)
        print("Independent current radius", radius, perf_counter() - started, flush=True)
        del operator
    rows = []
    metric = norm[None, :] * np.stack((np.ones_like(N), N, N))
    for path, report in zip(args.expansions, reports, strict=True):
        expansion = path.with_suffix(".parts") / "poloidal.npz"
        provenance[str(expansion)] = digest(expansion)
        if provenance[str(expansion)] != report["checkpoints"][str(expansion)]:
            raise ValueError("Changed current expansion: " + str(expansion))
        with np.load(expansion) as saved:
            selected = saved["degrees"] <= max(args.degrees)
            np.testing.assert_array_equal(saved["degrees"][selected], ell)
            coefficients = saved["coefficients"][:, :, selected]
        for radius, source in zip(radii, direct, strict=True):
            represented, cf = radial_moments(coefficients, ell, radius)
            for degree in args.degrees:
                keep = ell <= degree
                error = np.sqrt(
                    np.einsum(
                        "ckf,ck,ckf->cf",
                        (represented - source)[:, keep],
                        metric[:, keep],
                        (represented - source)[:, keep],
                    )
                )
                reference_norm = np.sqrt(
                    np.einsum("ckf,ck,ckf->cf", source[:, keep], metric[:, keep], source[:, keep])
                )
                cf_error = np.sqrt(
                    np.einsum(
                        "kf,k,kf->f",
                        (cf - source[1])[keep],
                        (norm * N)[keep],
                        (cf - source[1])[keep],
                    )
                )
                # A zero reference has no relative error. Keep its
                # absolute error instead of inventing a denominator.
                relative = [
                    [None if r == 0 else float(e / r) for e, r in zip(a, b, strict=True)]
                    for a, b in zip(error, reference_norm, strict=True)
                ]
                continuity = [
                    None if r == 0 else float(e / r)
                    for e, r in zip(cf_error, reference_norm[1], strict=True)
                ]
                rows.append(
                    dict(
                        radial_order=len(coefficients),
                        radius=radius,
                        degree=degree,
                        factored_moment_error_norm=error.tolist(),
                        factored_moment_reference_norm=reference_norm.tolist(),
                        relative_factored_moment_error=relative,
                        flux_continuity_error_norm=cf_error.tolist(),
                        relative_flux_continuity_error=continuity,
                    )
                )
        print("Checked radial expansion", len(coefficients), perf_counter() - started, flush=True)
        del coefficients
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed audit input: " + path)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                options={
                    k: [str(x) for x in v]
                    if k == "expansions"
                    else str(v)
                    if isinstance(v, Path)
                    else v
                    for k, v in vars(args).items()
                },
                state_sha256=reference["state_sha256"],
                probes=reference["probes"],
                provenance=provenance,
                checkpoints=checkpoints,
                rows=rows,
                elapsed_seconds=perf_counter() - started,
                full_model_accepted=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
