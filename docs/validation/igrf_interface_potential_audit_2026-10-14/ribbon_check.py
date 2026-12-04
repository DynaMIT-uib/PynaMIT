"""Check both endpoint laws against induction through the complete gap.

Use the saved boundary-coordinate history, direct current-source ribbon
maps and the independent regional potential traces. Integrate added
potential fields on a separately refined along-line rule. The prepared
volume-current rule remains an explicit, separate uncertainty; this
does not claim that refining a potential also refines a current source.
At the initial steady state the flux rate vanishes, so endpoint mapping
can be tested without any volume magnetic quadrature.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import upper_boundary_source_field
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    harmonic_potential_field,
    interface_potential_traces,
    lower_boundary_potential_field,
    lower_interface_traces,
)
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields, ribbon_flux
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def potential_correction(history, points, degree):
    """Continue the new lower/upper traces and the source correction.

    These columns supplement the original source representation mapped
    by reference_embedding. They contain no new volume currents. The
    history records the removed lower SH projection and the complete
    regular correction that makes the upper scalar trace independent.
    """
    h = history
    basis = SHBasis(degree, degree, legendre_method="scipy")
    lower = SHBasis(
        int(h["lower_potential_degree"]), int(h["lower_potential_degree"]), legendre_method="scipy"
    )
    upper_start = int(h["upper_interface_start"])
    upper_stop = upper_start + h["upper_interface_coefficients"].shape[1]
    new = slice(168, upper_stop)
    np.testing.assert_array_equal(h["reference_embedding"][:, new], 0)
    result = np.zeros((len(points), 3, len(h["H"])))
    added = np.asarray(lower.n) > 12
    result[..., 168 : lower.coefficient_count] = lower_boundary_potential_field(points, lower)[
        ..., added
    ]
    full = SHBasis(
        int(h["lower_interface_degree"]), int(h["lower_interface_degree"]), legendre_method="scipy"
    )
    jump = h["lower_interface_coefficients"][np.asarray(full.n) <= degree]
    ell = np.asarray(basis.n)
    radial = -ell[:, None] * (ell[:, None] + 1) / (INNER * (2 * ell[:, None] + 1)) * jump
    result[..., lower.coefficient_count : upper_start] = (
        lower_boundary_potential_field(points, basis) @ radial
    )
    full = SHBasis(
        int(h["upper_interface_degree"]), int(h["upper_interface_degree"]), legendre_method="scipy"
    )
    result[..., upper_start:upper_stop] = harmonic_potential_field(
        points, basis, h["upper_interface_coefficients"][np.asarray(full.n) <= degree]
    )
    cutoff = min(degree, int(h["boundary_correction_degree"]))
    full = SHBasis(
        int(h["boundary_correction_degree"]),
        int(h["boundary_correction_degree"]),
        legendre_method="scipy",
    )
    result += harmonic_potential_field(
        points,
        SHBasis(cutoff, cutoff, legendre_method="scipy"),
        h["boundary_correction_coefficients"][np.asarray(full.n) <= cutoff],
    )
    return result


def main():
    """Check endpoint laws and full ribbon on one saved history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[32, 48, 64])
    parser.add_argument("--potential-orders", type=int, nargs="+", default=[8, 16, 24])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed check.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    reference_path = previous / "dynamic-fine-l48.npz"
    reference = dict(np.load(reference_path))
    geometry = dict(np.load(geometry_path))
    cf_path = root / "boundary-current-probe-0.npz"
    cf = dict(np.load(cf_path))
    field, basis = igrf_snapshot(), SHBasis(12, 12, legendre_method="scipy")
    paths = [Path(__file__), reference_path, geometry_path, cf_path, *args.history]
    results = []
    for region in ("closed", "cap"):
        maps_path = previous / f"{region}-ribbon-m12.maps.npz"
        paths.append(maps_path)
        maps = dict(np.load(maps_path))
        _, cap_leg, angle, longitude, ribbon_order, source_order, segments = maps["options"]
        cap_leg, ribbon_order = int(cap_leg), int(ribbon_order)
        chart = dict(
            region=region,
            **{
                key: geometry[f"{region}_{key}"]
                for key in ("coefficients", "derivatives", "orders")
            },
        )
        source_weights = roots_legendre(ribbon_order)[1] / 2
        volume = (
            [("volume0", 0, -1), ("volume1", 1, 1)]
            if region == "closed"
            else [("volume", cap_leg, 1)]
        )
        for path in args.history:
            h = dict(np.load(path))
            np.testing.assert_array_equal(
                maps["source_degrees"], [h["radial_degree"], h["longitude_degree"]]
            )
            source_flux = np.zeros((2, len(h["H"])))
            for key, _, sign in volume:
                table = {
                    k.removeprefix(key + "_"): v
                    for k, v in maps.items()
                    if k.startswith(key + "_")
                }
                B, _ = history_fields(reference, table, basis)
                source_flux += sign * ribbon_flux(
                    table["jacobian"], B @ h["reference_embedding"], source_weights
                )
            endpoints = []
            lower = SHBasis(
                int(h["lower_potential_degree"]),
                int(h["lower_potential_degree"]),
                legendre_method="scipy",
            )
            start = int(h["upper_interface_start"])
            stop = start + h["upper_interface_coefficients"].shape[1]
            for key, leg in (
                ("start", 0 if region == "closed" else cap_leg),
                ("end", 1 if region == "closed" else cap_leg),
            ):
                table = {
                    k.removeprefix(key + "_"): v
                    for k, v in maps.items()
                    if k.startswith(key + "_")
                }
                x, J = table["points"], table["jacobian"]
                B, K = history_fields(reference, table, basis)
                if K is not None:
                    K = K @ h["reference_embedding"]
                    _, n, _, G = spherical_arrays(x, lower)
                    ell = np.asarray(lower.n)
                    added = ell > 12
                    K[..., 168 : lower.coefficient_count] = -np.cross(
                        n,
                        (
                            G[..., added]
                            * ((2 * ell[added] + 1) / (ell[added] * (ell[added] + 1)))
                        ).transpose(2, 0, 1),
                    ).transpose(1, 2, 0)
                    _, gradient = lower_interface_traces(
                        table["labels"],
                        np.full(len(x), int(region == "cap")),
                        np.full(len(x), leg),
                        J,
                        radial_degree=int(h["lower_interface_order"]),
                        longitude_degree=12,
                        logarithmic=bool(h["lower_interface_logarithmic"]),
                        shared_footprints=bool(h["lower_interface_shared_footprints"]),
                        radial_intervals=h.get("lower_interface_intervals"),
                    )
                    gradient = (
                        gradient @ h["lower_interface_coordinates"]
                        - G @ h["lower_interface_projection"] / INNER
                    )
                    K[..., lower.coefficient_count : start] = np.cross(
                        n, gradient.transpose(2, 0, 1)
                    ).transpose(1, 2, 0)
                    load = K
                else:
                    if str(h["upper_potential_space"]) == "enriched":
                        _, gradient = enriched_potential_traces(
                            x,
                            table["labels"],
                            np.full(len(x), leg),
                            J,
                            SHBasis(16, 16, legendre_method="scipy"),
                            interface_order=int(h["upper_interface_radial_degree"]),
                            longitude_degree=int(h["upper_interface_longitude_degree"]),
                        )
                        gradient = gradient @ h["upper_potential_coordinates"]
                    else:
                        _, gradient = interface_potential_traces(
                            table["labels"],
                            np.full(len(x), leg),
                            J,
                            radial_degree=int(h["upper_interface_radial_degree"]),
                            longitude_degree=int(h["upper_interface_longitude_degree"]),
                        )
                    np.testing.assert_allclose(cf["points"][:1], x, rtol=0, atol=2e-14)
                    load = np.zeros((len(x), 3, len(h["H"])))
                    load[..., start:stop] = gradient
                    load[..., -h["coordinates"].shape[1] :] = (
                        upper_boundary_source_field(cf)[:1] @ h["coordinates"]
                    )
                _, E, drive = boundary_electric(field, x, load, sheet_current=K)
                electric = E[0] @ h["state"].T + drive[0, :, None] * drive_amplitude(h["times"])
                endpoints.append((electric, J[0], field(x)[0][0]))
            e0, j0, B0 = endpoints[0]
            e1, j1, B1 = endpoints[1]
            for degree in args.degrees:
                for order in args.potential_orders:
                    nodes, weights = roots_legendre(order)
                    labels = np.column_stack(
                        (np.full(order, angle), np.full(order, longitude), (nodes + 1) / 2)
                    )
                    points, jac = tube_jacobian(chart, labels)
                    flux = source_flux.copy()
                    for _, leg, sign in volume:
                        flux += sign * ribbon_flux(
                            jac[:, :, leg],
                            potential_correction(h, points[:, leg], degree),
                            weights / 2,
                        )
                    rate = flux @ h["rate"].T
                    covector = j1[:2] @ e1 - j0[:2] @ e0 + rate
                    defect = np.linalg.solve(
                        np.vstack((j1[:2], B1 / np.linalg.norm(B1))),
                        np.vstack((covector, np.zeros(len(h["times"])))),
                    )
                    mapped = e1 - defect
                    scale = np.maximum(np.linalg.norm(e1, axis=0), np.linalg.norm(mapped, axis=0))
                    result = dict(
                        history=str(path),
                        region=region,
                        continuation_degree=degree,
                        potential_order=order,
                        current_ribbon_order=ribbon_order,
                        current_source_order=int(source_order),
                        current_source_segments=int(segments),
                        times=h["times"].tolist(),
                        ribbon_flux_rate=rate.tolist(),
                        endpoint_difference=(j1[:2] @ e1 - j0[:2] @ e0).tolist(),
                        vector_defect=defect.tolist(),
                        relative_defect=(np.linalg.norm(defect, axis=0) / scale).tolist(),
                        endpoint_ideality_relative=[
                            float(
                                np.max(
                                    abs(B @ E) / (np.linalg.norm(B) * np.linalg.norm(E, axis=0))
                                )
                            )
                            for E, _, B in endpoints
                        ],
                    )
                    results.append(result)
                    print(path.name, region, degree, order, result["relative_defect"], flush=True)
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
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
