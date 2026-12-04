"""Fresh volume-current moments on a saved boundary-loaded history.

Compare independent source integrals at new radii with the radial
interpolant used by magnetic reconstruction. Also compare its Ampere
CF current, obtained from the derivative of radial flux, with direct
CF moments. Potential fields have zero curl. These finite harmonic
moment tests include sheet sources but do not certify a pointwise
sheet trace, the complete distributional interface, or volume Faraday.
The interpolated CF samples are derivative data, not the magnetic
field's CF curl. Report raw interpolation separately from the complete
reconstructed current, which uses the differentiated radial flux.
Pointwise curl of a partial harmonic sum containing a delta sheet is
not a convergent physical current observable in general. Alignment
probes expose the finite representation; acceptance requires smooth
weak tests or finite-area currents with explicit sheet contributions.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import (
    contracted_current_sources,
    refined_current_coordinates,
)
from kompe import SHBasis
from numpy.polynomial import chebyshev as cheb
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_coordinates
from scripts.tools.check_igrf_current_reconstruction import factored_current
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Check current moments and their flux derivative without a fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[80, 96])
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.45, 0.97])
    parser.add_argument("--bands", type=int, nargs="+", default=[12, 24, 48, 64])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alignment-only", action="store_true")
    parser.add_argument(
        "--continuity-radial",
        action="store_true",
        help="Test Hermite radial reconstruction on the unchanged history; this is not a re-solve.",
    )
    args = parser.parse_args()
    code_paths = [
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    source_provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths}
    if args.output.exists():
        parser.error("Refusing to overwrite current evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    h = dict(np.load(args.history))
    if "times" not in h or not report["energy_resolution"]["numerically_resolved"]:
        parser.error("A resolved dynamic trajectory is required.")
    steady_path, source_path = (Path(report["options"][key]) for key in ("steady", "sources"))
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    geometry_path = Path(options["geometry"])
    paths = [steady_path, source_path, geometry_path]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed current input: {path}")
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    S, p, m = refined_current_coordinates(
        h["coordinates"],
        options["closed_degree"],
        options["closed_longitude_degree"],
        h["cap_coordinates"],
        options["cap_longitude_degree"],
    )
    degree = int(h["energy_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell, nt = np.asarray(basis.n), len(h["times"])
    if max(args.bands) > degree:
        parser.error("Moment bands must lie within the actual magnetic reconstruction.")
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))[-S.shape[1] :]
    current_report = report
    if args.continuity_radial:
        if report.get("radial_current_interpolation"):
            parser.error("History already uses the continuity refinement.")
        current_report = dict(report, radial_current_interpolation="continuity-hermite")
    current = contracted_current_sources(current_report, amplitudes, degree)
    np.testing.assert_array_equal(S, current["current_coordinates"])
    paths += [Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])]
    derivative = dict(current, coefficients=cheb.chebder(current["coefficients"][:, 0], axis=0))
    raw, rows = S @ amplitudes, []
    for fraction in () if args.alignment_only else args.fractions:
        if not 0 < fraction < 1:
            parser.error("Current probes must be strictly inside the gap.")
        r = INNER + fraction * (OUTER - INNER)
        t = np.sqrt(OUTER - r)
        represented = factored_current(current, r) / np.array([1, t, t])[:, None, None]
        jr_derivative = -factored_current(derivative, r) / (np.sqrt(OUTER - INNER) * t)
        cf = (2 * represented[0] + r * jr_derivative) / (ell * (ell + 1))[:, None]
        previous = None
        for order in args.orders:
            fresh = shell_current_moments(
                geometry,
                basis,
                r,
                radial_degree=p,
                longitude_degree=m,
                order=order,
                longitudes=args.longitudes,
                coordinates=raw,
            )
            norm = r**2 * 4 * np.pi / (2 * ell + 1)
            metric = norm * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
            for band in args.bands:
                keep = ell <= band
                for name, columns in (("state", slice(0, nt)), ("rate", slice(nt + 1, None))):
                    value = fresh[:, keep, columns]
                    scale = np.sqrt(np.sum(metric[:, keep, None] * value**2))
                    interpolation = represented[:, keep, columns] - value
                    ampere = cf[keep, columns] - value[1]
                    row = dict(
                        radius=r,
                        fraction=fraction,
                        order=order,
                        band=band,
                        quantity=name,
                        relative_radial_interpolation=float(
                            np.sqrt(np.sum(metric[:, keep, None] * interpolation**2)) / scale
                        ),
                        relative_cf_ampere_defect=float(
                            np.sqrt(np.sum(metric[1, keep, None] * ampere**2)) / scale
                        ),
                        relative_jr_interpolation=float(
                            np.sqrt(np.sum(metric[0, keep, None] * interpolation[0] ** 2)) / scale
                        ),
                        relative_jdf_interpolation=float(
                            np.sqrt(np.sum(metric[2, keep, None] * interpolation[2] ** 2)) / scale
                        ),
                    )
                    row["relative_reconstructed_current_defect"] = float(
                        np.sqrt(
                            row["relative_jr_interpolation"] ** 2
                            + row["relative_cf_ampere_defect"] ** 2
                            + row["relative_jdf_interpolation"] ** 2
                        )
                    )
                    if previous is not None:
                        difference = value - previous[:, keep, columns]
                        row["relative_source_quadrature_change"] = float(
                            np.sqrt(np.sum(metric[:, keep, None] * difference**2)) / scale
                        )
                    rows.append(row)
            previous = fresh
            print("Integrated fresh current moments", fraction, order, flush=True)
    # Moment accuracy alone does not establish force-free current.
    # Check the retained vector field against the original alpha B0
    # at off-interface points. Do not compare projected fields only
    # with their own projected sources, which would hide this error.
    alignment, field = [], igrf_snapshot()
    for region, angle, longitude in (
        ("closed", 0.8, 1.3),
        ("closed", 1.3, 2.4),
        ("cap", 0.15, 1.7),
        ("cap", 0.4, 0.7),
    ):
        for fraction in (0.25, 0.6, 0.9):
            points, jacobian = tube_jacobian(
                geometry[region], np.array([[angle, longitude, fraction]])
            )
            points, jacobian = points[0], jacobian[0]
            flux = current_flux_density(
                geometry[region]["boundaries"][INNER],
                np.array([angle]),
                np.array([longitude]),
                radial_degree=p,
                longitude_degree=m,
                cap_profile="grazing",
            )[0]
            for leg, point in enumerate(points):
                radius, normal, Y, G = spherical_arrays(point[None], basis)
                r = radius[0]
                factor = np.sqrt(OUTER - r)
                moments = (
                    factored_current(current, r) / np.array([1, factor, factor])[:, None, None]
                )
                derivative_r = -factored_current(derivative, r) / (np.sqrt(OUTER - INNER) * factor)
                cf = (2 * moments[0] + r * derivative_r) / (ell * (ell + 1))[:, None]
                represented = (
                    normal[0, :, None] * (Y[0] @ moments[0])
                    + G[0] @ cf
                    + np.cross(normal[0], G[0].T).T @ moments[2]
                )
                width = (p + 1) * (2 * m + 1)
                start = 0 if region == "closed" else (1 + leg) * width
                alpha = (
                    source_profile(
                        region,
                        np.array([endpoint_coordinates(region, angle)[0]]),
                        np.array([longitude]),
                        p,
                        m,
                        cap_profile="grazing",
                    )[0]
                    @ raw[start : start + width]
                )
                B = field(point[None])[0][0]
                exact = B[:, None] * alpha
                # The source integrals use conserved flux on the
                # interpolated geometry. Measure its error separately
                # from harmonic truncation of that current.
                jac = jacobian[:, leg]
                volume = abs(jac[0] @ np.cross(jac[1], jac[2]))
                transported = (
                    (-1 if leg == 0 else 1)
                    * jac[2, :, None]
                    * (flux @ raw[start : start + width])[None]
                    / volume
                )
                unit = B / np.linalg.norm(B)
                perpendicular = represented - unit[:, None] * (unit @ represented)[None]
                for name, columns in (("state", slice(0, nt)), ("rate", slice(nt + 1, None))):
                    alignment.append(
                        dict(
                            region=region,
                            angle=angle,
                            longitude=longitude,
                            leg=leg,
                            along_line_fraction=fraction,
                            radius=float(r),
                            quantity=name,
                            current_norm=float(np.linalg.norm(represented[:, columns])),
                            source_norm=float(np.linalg.norm(exact[:, columns])),
                            error_norm=float(np.linalg.norm((represented - exact)[:, columns])),
                            relative_source_geometry_error=float(
                                np.linalg.norm((transported - exact)[:, columns])
                                / np.linalg.norm(exact[:, columns])
                            ),
                            relative_current_error=float(
                                np.linalg.norm((represented - exact)[:, columns])
                                / np.linalg.norm(exact[:, columns])
                            ),
                            relative_perpendicular_current=float(
                                np.linalg.norm(perpendicular[:, columns])
                                / np.linalg.norm(represented[:, columns])
                            ),
                        )
                    )
    paths += [
        args.history,
        args.history.with_suffix(".json"),
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=report["sha256"],
                times=h["times"].tolist(),
                results=rows,
                off_interface_current_alignment=alignment,
                current_norm_units="B*/(mu0 L), Euclidean norm across Cartesian components and sampled times; these are unweighted probes, not a volume norm",
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance={
                    **{str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                    **source_provenance,
                },
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
