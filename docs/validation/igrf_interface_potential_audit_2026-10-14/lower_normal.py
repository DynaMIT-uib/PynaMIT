"""Separate lower Faraday error from harmonic continuation error.

The saved state, ODE rate and constitutive electric curl are unchanged.
Only the lower regional potential's normal magnetic field is evaluated
by a direct source-conforming Biot--Savart integral. Its smooth regular
upper-boundary correction stays harmonic. No residual is fitted away.
This is an evaluation control, not another time solve or acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_field import endpoint_rule
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    lower_interface_traces,
    spherical_sheet_normal_field,
)
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Integrate the same scalar jump and verify the complete sphere."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed control.")
    geometry_path = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
    h, geometry = dict(np.load(args.history)), dict(np.load(geometry_path))
    boundary = json.loads(args.boundaries.read_text())
    recorded = {Path(p).resolve(): digest for p, digest in boundary["provenance"].items()}
    for p in (args.history, geometry_path):
        if recorded[p.resolve()] != hashlib.sha256(p.read_bytes()).hexdigest():
            parser.error("The boundary report refers to a different history or geometry.")
    rows = [
        r
        for r in boundary["results"]
        if Path(r["history"]).resolve() == args.history.resolve()
        and r["lower"]
        and r["continuation_degree"] == 64
        and r["step"] == 2e-4
    ]
    if len(rows) != 3:
        parser.error("Expected the cap and two closed-region lower probes.")
    charts = {
        region: dict(
            region=region,
            **{
                key: geometry[f"{region}_{key}"]
                for key in ("coefficients", "derivatives", "orders")
            },
        )
        for region in ("closed", "cap")
    }
    lower = SHBasis(
        int(h["lower_potential_degree"]), int(h["lower_potential_degree"]), legendre_method="scipy"
    )
    full = SHBasis(
        int(h["lower_interface_degree"]), int(h["lower_interface_degree"]), legendre_method="scipy"
    )
    check = SHBasis(3, 3, legendre_method="scipy")
    regional = slice(lower.coefficient_count, int(h["upper_interface_start"]))
    nt = len(h["times"])
    amplitudes = np.concatenate((h["state"][:, regional].T, h["rate"][:, regional].T), axis=1)
    coefficients = h["lower_interface_coordinates"] @ amplitudes
    projection = h["lower_interface_projection"] @ amplitudes
    jump = h["lower_interface_coefficients"] @ amplitudes
    options = dict(
        radial_degree=int(h["lower_interface_order"]),
        longitude_degree=12,
        logarithmic=bool(h["lower_interface_logarithmic"]),
        shared_footprints=bool(h["lower_interface_shared_footprints"]),
        radial_intervals=h.get("lower_interface_intervals"),
    )
    results = []
    for row in rows:
        region, leg = row["region"], row["leg"]
        labels = np.array(row["probe_labels"])[None]
        x, jac = tube_jacobian(charts[region], labels)
        point, jac = x[0, leg], jac[:, :, leg]
        _, G = lower_interface_traces(
            labels, np.array([int(region == "cap")]), np.array([leg]), jac, **options
        )
        _, _, Ycheck, Gcheck = spherical_arrays(point[None], check)
        g0 = np.concatenate(((G @ coefficients)[0], Gcheck[0] / INNER), axis=1)
        ell = np.asarray(full.n)
        eigenvalue = -ell * (ell + 1) / (INNER * (2 * ell + 1))
        Y = spherical_arrays(point[None], full)[2][0]
        original = (
            Y * eigenvalue * (1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1))
        ) @ jump
        regular = (Y * eigenvalue * ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1)) @ jump
        low = ell <= int(h["lower_potential_degree"])
        projected = (Y[low] * eigenvalue[low]) @ projection
        exact_check = (
            -np.asarray(check.n)
            * (np.asarray(check.n) + 1)
            / (INNER * (2 * np.asarray(check.n) + 1))
            * Ycheck[0]
        )
        for order in args.orders:
            integral = np.zeros(2 * nt + check.coefficient_count)
            area = 0.0
            for source_region, chart in charts.items():
                split = (
                    labels[0, 0]
                    if source_region == region
                    else (0.0 if source_region == "cap" else np.pi / 2)
                )
                q, weights = endpoint_rule(
                    split,
                    labels[0, 1],
                    order=order,
                    normal_coordinate="cos" if source_region == "cap" else "sin",
                )
                q = np.column_stack((q, np.ones(len(q))))
                for begin in range(0, len(q), 128):
                    part = slice(begin, begin + 128)
                    positions, jac = tube_jacobian(chart, q[part])
                    for source_leg in (0, 1):
                        points, J = positions[:, source_leg], jac[:, :, source_leg]
                        _, G = lower_interface_traces(
                            q[part],
                            np.full(len(points), int(source_region == "cap")),
                            np.full(len(points), source_leg),
                            J,
                            **options,
                        )
                        gradient = np.concatenate(
                            (G @ coefficients, spherical_arrays(points, check)[3] / INNER), axis=-1
                        )
                        measure = weights[part] * np.linalg.norm(
                            np.cross(J[:, 0], J[:, 1]), axis=-1
                        )
                        integral += spherical_sheet_normal_field(
                            point, points, gradient, g0, measure
                        )
                        area += np.sum(measure)
            direct = integral[: 2 * nt] - projected + regular
            rate = np.asarray(row["normal_rate"]) + direct[nt:] - original[nt:]
            curl = np.asarray(row["electric_curl"])
            defect = rate + curl
            result = dict(
                region=region,
                leg=leg,
                order=order,
                direct_regional_state=direct[:nt].tolist(),
                direct_regional_rate=direct[nt:].tolist(),
                harmonic_regional_rate=original[nt:].tolist(),
                corrected_total_rate=rate.tolist(),
                electric_curl=curl.tolist(),
                defect=defect.tolist(),
                relative_rate_time_norm=float(
                    np.linalg.norm(defect[1:]) / np.linalg.norm(rate[1:])
                ),
                evolving_defect_time_norm=float(
                    np.linalg.norm((defect - drive_amplitude(h["times"]) * defect[0])[1:])
                    / np.linalg.norm(rate[1:])
                ),
                rate_change_time_norm=float(
                    np.linalg.norm(rate[1:] - np.asarray(row["normal_rate"])[1:])
                    / np.linalg.norm(rate[1:])
                ),
                sphere_area_relative_error=float(abs(area / (4 * np.pi * INNER**2) - 1)),
                manufactured_harmonic_max_error=float(
                    np.max(abs(integral[2 * nt :] - exact_check))
                ),
                manufactured_harmonic_relative_error=float(
                    np.linalg.norm(integral[2 * nt :] - exact_check) / np.linalg.norm(exact_check)
                ),
            )
            results.append(result)
            print(
                region,
                leg,
                order,
                "Faraday",
                result["relative_rate_time_norm"],
                "harmonic control",
                result["manufactured_harmonic_relative_error"],
                flush=True,
            )
    paths = [
        Path(__file__),
        args.history,
        args.boundaries,
        geometry_path,
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                results=results,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
