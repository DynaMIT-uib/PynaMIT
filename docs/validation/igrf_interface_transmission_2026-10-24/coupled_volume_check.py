"""Check transported volume currents of one coupled boundary solution.

Use the saved stable current basis directly, including its independent
separating sheets and closed logarithm. The harmonic degree selects
smooth observation tests; it does not truncate the physical currents.
Independent radial samples check r*djr/dr+2*jr=l*(l+1)*jcf. This is
current continuity, not a dynamic Faraday or energy acceptance test.

Contract the actual state before integration. No full unit-current or
magnetic-energy matrix is built. Separate source-rule changes from
finite-difference uncertainty, and preserve the sampled coefficients.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import boundary_flux_moments, shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Observe saved currents at independently sampled radii."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--source-orders", type=int, nargs="+", required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--radii", type=float, nargs="+", required=True)
    parser.add_argument("--steps", type=float, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    if (
        args.degree < 1
        or min(args.source_orders) < 2
        or args.longitudes <= 2 * args.degree
        or any(h <= 0 for h in args.steps)
        or any(
            r - 2 * max(args.steps, default=0) <= INNER
            or r + 2 * max(args.steps, default=0) >= OUTER
            for r in args.radii
        )
    ):
        parser.error("Use resolved positive rules and strictly interior radial stencils.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    if report.get("coordinate_system") != "orthogonal-fac-v1":
        parser.error("This observer requires the explicit stable current basis.")
    geometry_path = Path(report["geometry"])
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if digest != report["provenance"][str(geometry_path)]:
        parser.error("Changed current geometry.")
    provenance[str(geometry_path)] = digest
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    if args.longitudes <= 2 * max(current.closed[1], current.cap[1]):
        parser.error("Resolve the saved current longitude modes too.")
    maps = current.coordinates()
    coordinates = maps["regular"] @ saved["amplitudes"][:, None]
    logarithm = maps["logarithmic"] @ saved["amplitudes"][:, None]
    options = dict(
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        longitudes=args.longitudes,
        coordinates=coordinates,
        closed_log_coordinates=logarithm,
        cap_basis=current.cap_polynomials,
    )
    paths = [
        Path(__file__),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path(shell_current_moments.__code__.co_filename),
        Path(load_tube_geometry.__code__.co_filename),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    metric = norm * np.array([np.ones_like(N), N, N])
    moments, boundaries, residuals, rows, timings = [], [], [], [], []
    for order in args.source_orders:
        fields, defects = [], []
        for radius in args.radii:
            begin = perf_counter()
            field = shell_current_moments(geometry, basis, radius, order=order, **options)[..., 0]
            timings.append(perf_counter() - begin)
            fields.append(field)
            checks = []
            scale = np.sqrt(np.sum(norm * (2 * field[0]) ** 2)) + np.sqrt(
                np.sum(norm * (N * field[1]) ** 2)
            )
            for step in args.steps:
                samples = np.array(
                    [
                        shell_current_moments(
                            geometry, basis, radius + k * step, order=order, **options
                        )[0, :, 0]
                        for k in (-2, -1, 1, 2)
                    ]
                )
                derivative = np.array([1, -8, 8, -1]) @ samples / (12 * step)
                defect = radius * derivative + 2 * field[0] - N * field[1]
                defects.append(defect)
                checks.append(
                    dict(
                        radial_step=step,
                        absolute_spherical_norm=float(np.sqrt(np.sum(norm * defect**2))),
                        relative_spherical_norm=float(np.sqrt(np.sum(norm * defect**2)) / scale),
                    )
                )
            rows.append(dict(source_order=order, radius=radius, continuity=checks))
            print(
                "Observed transported current",
                dict(order=order, radius=radius, seconds=perf_counter() - begin, checks=checks),
                flush=True,
            )
        moments.append(fields)
        residuals.append(defects)
        boundaries.append(
            [
                boundary_flux_moments(geometry, basis, radius, order=order, **options)[..., 0]
                for radius in (INNER, OUTER)
            ]
        )
    moments, boundaries = np.asarray(moments), np.asarray(boundaries)
    changes = []
    for i in range(1, len(moments)):
        delta = moments[i] - moments[i - 1]
        changes.append(
            dict(
                source_orders=args.source_orders[i - 1 : i + 1],
                relative_current_change=np.sqrt(
                    np.sum(metric * delta**2, axis=(1, 2))
                    / np.sum(metric * moments[i] ** 2, axis=(1, 2))
                ).tolist(),
                relative_boundary_flux_change=np.sqrt(
                    np.sum((boundaries[i] - boundaries[i - 1]) ** 2 / norm, axis=1)
                    / np.sum(boundaries[i] ** 2 / norm, axis=1)
                ).tolist(),
            )
        )
    for name, expected in provenance.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("An observation input changed: " + name)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        moments=moments,
        boundary_flux_moments=boundaries,
        continuity_residuals=np.asarray(residuals),
        degrees=ell,
        radii=args.radii,
        steps=args.steps,
        source_orders=args.source_orders,
    )
    result = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        state_sha256=report["sha256"],
        provenance=provenance,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        source_rule_changes=changes,
        checks=rows,
        current_component_order=["jr", "jcf", "jdf"],
        units="Dimensionless audit units; harmonics observe the unchanged full FAC/sheet state.",
        full_model_accepted=False,
        single_shell_seconds=timings,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Completed same-state volume-current observations",
        result["source_rule_changes"],
        flush=True,
    )


if __name__ == "__main__":
    main()
