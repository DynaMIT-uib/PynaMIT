"""Compare both sides of surface Faraday at a specified spatial scale.

At both spheres reconstruct the magnetic rate from the *rate* of the
distributed FACs, separating sheets and two magnetic potential traces.
Separately integrate the physical electric loads of the saved *states*.
Apply the same geographic harmonic cutoff to both sides. These are
resolved fields, not the unfiltered voltage on a sharp aperture.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import (
    INNER,
    OUTER,
    CurrentBasis,
    SHBasis,
    boundary_fields,
    boundary_quadrature,
    igrf_snapshot,
    load_tube_geometry,
    potential_modes,
    read_arrays,
    shell_current_operator,
    source_pairings,
)


def boundary_normal_field(degrees, traces, shell_jdf, *, radial_order):
    """Integrate endpoint Green moments without radial interpolation.

    Only the toroidal angular component of the volume current produces
    poloidal B. At degree l the two free radial moments have kernels
    (a/r)^(l-1) and (r/R)^(l+2). The exterior free multipole has
    B_cf(R)=-B_r(R)/(l+1); subtract its potential from the *total*
    upper trace before continuing the two potentials. B_r points outward
    on both spheres. Columns may be fields or their time derivatives.
    """
    ell = np.asarray(degrees)[:, None]
    free = np.zeros_like(traces, dtype=float)
    nodes, weights = roots_legendre(radial_order)
    for f, w in zip((1 + nodes) / 2, weights, strict=True):
        r = OUTER - (OUTER - INNER) * f**2
        # |dr| = 2 (R-a) f df; the grazing singularity is integrable.
        jdr = (OUTER - INNER) * f * w * shell_jdf(r)
        free[0] += (INNER / r) ** (ell - 1) * jdr
        free[1] += (r / OUTER) ** (ell + 2) * jdr
    free *= -ell * (ell + 1) / (2 * ell + 1)
    upper = traces[1] + OUTER * free[1] / (ell + 1)
    return free + np.stack(
        [potential_modes(degrees, r, traces[0], upper)[0] for r in (INNER, OUTER)]
    )


def boundary_observations(saved, options, geometry, basis, *, field, drives, order, longitudes):
    """Project the potential rates and signed curl of the physical E.

    Integrating -(n cross grad_Omega Y).E on each sphere includes
    interface curl without differentiating discontinuous fields.
    The potential rates come from magnetic traces, not from this curl.
    """
    norm = 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    count = len(drives)
    traces = np.zeros((2, len(norm), count))
    curl = np.zeros_like(traces)
    for side, radius in enumerate((INNER, OUTER)):
        for table, area in boundary_quadrature(
            options,
            geometry,
            upper=bool(side),
            order=order,
            longitudes=longitudes,
            harmonic_degree=basis.max_degree,
        ):
            _, electric, potential = boundary_fields(
                saved, options, table, upper=bool(side), field=field, drive_scale=drives
            )
            solid_angle = area / radius**2
            traces[side] += source_pairings(
                table["points"], basis, solid_angle[:, None] * potential[:, count:], method="ducc"
            )
            curl[side] -= (
                source_pairings(
                    table["points"],
                    basis,
                    solid_angle[:, None, None] * electric[..., :count],
                    vector=True,
                    method="ducc",
                )[1]
                / radius
            )
    return traces / norm[:, None], curl / norm[:, None]


def main():
    """Compare independent fields on the same saved states."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--times", type=float, nargs="+", required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--boundary-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = args.output.with_suffix(".npz")
    if args.output.suffix != ".json" or args.output.exists() or payload.exists():
        parser.error("Choose a new JSON output and companion NPZ.")
    if min(args.degree, args.radial_order, args.source_order, args.boundary_order) < 1:
        parser.error("Degrees and quadrature orders must be positive.")
    reports, columns, amplitudes, boundary, provenance = [], [], [], {}, {}
    for path in args.trajectories:
        saved, tr = read_arrays(path, provenance)
        if reports and any(
            tr[k] != reports[0][k] for k in ("geometry", "current_basis", "options", "units")
        ):
            raise ValueError("Batch only trajectories in the same physical coordinates and units.")
        times = saved["times"].tolist()
        ids = [times.index(t) for t in args.times]
        for side in ("lower", "upper"):
            for suffix in ("source", "scalar", "scalar_rate"):
                name = f"{side}_{suffix}"
                boundary.setdefault(name, []).append(saved[name][..., ids])
        amplitudes.append(saved["amplitude_rates"][:, ids])
        columns.extend(
            dict(
                trajectory=str(path),
                sha256=tr["sha256"],
                directions=tr["dimension"],
                mass_degree=tr["controls"]["energy"]["poloidal"]["degree"],
                time_s=t,
                drive=tr["controls"]["drive_scale"],
            )
            for t in args.times
        )
        reports.append(tr)
    gp = Path(tr["geometry"])
    provenance[str(gp)] = hashlib.sha256(gp.read_bytes()).hexdigest()
    if any(r["provenance"][str(gp)] != provenance[str(gp)] for r in reports):
        raise ValueError("The traced geometry differs from the solved geometry.")
    geometry = load_tube_geometry(gp)
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    raw = CurrentBasis(geometry, **tr["current_basis"]).coordinates()
    if args.longitudes <= 2 * max(args.degree, raw["m"]):
        parser.error("Resolve both the magnetic and current longitude orders.")
    boundary = {name: np.concatenate(parts, axis=-1) for name, parts in boundary.items()}
    amplitudes = np.column_stack(amplitudes)
    traces, curl = boundary_observations(
        boundary,
        tr["options"],
        geometry,
        basis,
        field=igrf_snapshot(),
        drives=np.array([c["drive"] for c in columns]),
        order=args.boundary_order,
        longitudes=args.longitudes,
    )
    print("Projected both physical boundary loads and magnetic potential rates.", flush=True)

    def shell_jdf(radius):
        current, _ = shell_current_operator(
            geometry,
            basis,
            radius,
            raw,
            order=args.source_order,
            longitudes=args.longitudes,
            method="ducc",
        )
        return current(amplitudes)[2]

    ell = np.asarray(basis.n)
    normal = boundary_normal_field(ell, traces, shell_jdf, radial_order=args.radial_order)
    scale = tr["units"]["magnetic_scale_T"]
    rate, curl = scale * normal, scale * curl
    norm = 1 / (2 * ell + 1)
    bands = []
    for degree in sorted({min(args.degree, n) for n in (12, 24, 48, 80, args.degree)}):
        take = ell <= degree
        terms = np.stack((rate[:, take], curl[:, take], (rate + curl)[:, take]))
        rms = np.sqrt(np.einsum("k,fskc,fskc->fsc", norm[take], terms, terms))
        bands.append(
            dict(
                degree=degree,
                normal_rate_rms=rms[0].tolist(),
                curl_rms=rms[1].tolist(),
                defect_rms=rms[2].tolist(),
            )
        )
    np.savez_compressed(
        payload, degrees=ell, orders=np.asarray(basis.m), normal_rate=rate, curl=curl
    )
    for func in (
        boundary_normal_field,
        boundary_fields,
        boundary_quadrature,
        shell_current_operator,
        potential_modes,
        source_pairings,
        load_tube_geometry,
    ):
        path = Path(func.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        units="T/s; outward radial components on lower and upper spheres",
        options={k: v for k, v in vars(args).items() if k not in ("trajectories", "output")},
        sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),
        provenance=provenance,
        columns=columns,
        bands=bands,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print("Saved resolved magnetic rates and electric curls:", args.output, flush=True)


if __name__ == "__main__":
    main()
