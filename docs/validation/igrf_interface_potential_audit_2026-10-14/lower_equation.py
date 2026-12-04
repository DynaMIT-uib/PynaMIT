"""Independent harmonic moments of the complete lower Faraday equation.

Use surface integration by parts on the constitutive electric field,
not spatial differences or rows copied from the evolution matrix.
Compare with the magnetic ODE rate at the declared energy cutoff.
Retained and unretained harmonics are reported separately; neither
is fitted or removed from the physical acceptance residual.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.spatial import cKDTree
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import interpolate_lower_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import lower_interface_traces
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    spherical_arrays,
)
from scripts.tools.check_igrf_spectral_energy import boundary_flux_moments, energy_modes
from scripts.tools.check_igrf_tube_field import tube_jacobian


def residual_distribution(basis, defect, curves, lower_degree):
    """Locate the resolved residual without fitting or subtracting it.

    Curves are Cartesian unit directions on the lower sphere. Integrate
    only the unretained SH band already measured by this diagnostic.
    This localizes its power, not any unresolved harmonic tail. The
    geographic SH order is NOT the apex chart's Fourier order.
    """
    ell, m = np.asarray(basis.n), np.asarray(basis.m)
    norm = 4 * np.pi / (2 * ell + 1)
    unresolved = defect.copy()
    unresolved[ell <= lower_degree] = 0
    spectral_power = norm[:, None] * unresolved**2
    total = np.sum(spectral_power, axis=0)
    angular = []
    bands = [(0, 4), (5, 8), (9, 12), (13, 16), (17, 24), (25, 32), (33, 48)]
    bands += [(49, 64), (65, int(ell.max()))]
    for low, high in bands:
        if low > ell.max():
            continue
        high = min(high, int(ell.max()))
        select = (m >= low) & (m <= high)
        angular.append(
            dict(
                geographic_orders=[low, high],
                post_initial_squared_defect_fraction=float(
                    spectral_power[select, 1:].sum() / total[1:].sum()
                )
                if total[1:].sum()
                else None,
            )
        )
    order, longitudes = max(128, int(ell.max()) + 1), max(256, 2 * int(ell.max()) + 1)
    z, w = roots_legendre(order)
    phi = np.arange(longitudes) * 2 * np.pi / longitudes
    n = np.stack(
        np.broadcast_arrays(
            np.sqrt(1 - z[:, None] ** 2) * np.cos(phi),
            np.sqrt(1 - z[:, None] ** 2) * np.sin(phi),
            z[:, None],
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(w, longitudes) * 2 * np.pi / longitudes
    power = np.empty((len(n), defect.shape[1]))
    for start in range(0, len(n), 256):
        part = slice(start, start + 256)
        power[part] = (
            spherical_arrays(n[part], basis, include_gradient=False)[2] @ unresolved
        ) ** 2
    integrated = weights @ power
    spatial = []
    for name, points in curves.items():
        distance = np.rad2deg(2 * np.arcsin(cKDTree(points).query(n)[0] / 2))
        for angle in (2, 5, 10):
            select = distance <= angle
            band = weights[select] @ power[select]
            spatial.append(
                dict(
                    curve=name,
                    angular_half_width_degrees=angle,
                    surface_area_fraction=float(weights[select].sum() / (4 * np.pi)),
                    steady_squared_defect_fraction=float(band[0] / total[0]) if total[0] else None,
                    post_initial_squared_defect_fraction=float(band[1:].sum() / total[1:].sum())
                    if total[1:].sum()
                    else None,
                )
            )
    return dict(
        scope="Spatial distribution of the measured unretained harmonic band, not the full pointwise residual or its omitted tail. Nonzero-time samples retain the steady defect.",
        geographic_order_bands=angular,
        curve_bands=spatial,
        quadrature_order=order,
        quadrature_longitudes=longitudes,
        parseval_relative_error=(
            np.divide(integrated, total, out=np.ones_like(total), where=total != 0) - 1
        ).tolist(),
    )


def main():
    """Distinguish retained equations from unresolved surface curl."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--weak-checks",
        type=Path,
        help="Localize signed moments from a completed trace check instead of the legacy assembly.",
    )
    parser.add_argument("--order", type=int, default=40)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--work-intervals", type=int)
    parser.add_argument("--flux-order", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed diagnostic.")
    if args.weak_checks:
        report = json.loads(args.history.with_suffix(".json").read_text())
        checks = json.loads(args.weak_checks.read_text())
        digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
        if report["sha256"] != digest or checks["history_sha256"] != digest:
            parser.error("Weak moments and history must belong to the same trajectory.")
        steady_path = Path(report["options"]["steady"])
        geometry_path = Path(json.loads(steady_path.read_text())["options"]["geometry"])
        for path in (steady_path, geometry_path):
            if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
                parser.error(f"Changed trajectory input: {path}")
        with np.load(args.history) as h:
            np.testing.assert_array_equal(h["times"], checks["times"])
            lower_degree = int(h["trial_lower_potential_degree"])
        rule = max(checks["boundary_work"], key=lambda row: row["order"])
        measured = rule["inner_weak_fields"]
        basis = SHBasis(measured["degree"], measured["degree"], legendre_method="scipy")
        defect = np.asarray(measured["normal_rate"]) + measured["electric_curl"]
        with np.load(geometry_path) as g:
            geometry = dict(
                region="closed",
                **{key: g["closed_" + key] for key in ("coefficients", "derivatives", "orders")},
            )
        longitude = np.arange(2048) * 2 * np.pi / 2048
        curves = {}
        for name, angle, legs in (("magnetic_equator", 0, [0]), ("footprints", np.pi / 2, [0, 1])):
            labels = np.column_stack(
                (np.full_like(longitude, angle), longitude, np.ones_like(longitude))
            )
            points = tube_jacobian(geometry, labels)[0]
            curves[name] = points[:, legs].reshape(-1, 3) / INNER
        distribution = residual_distribution(basis, defect, curves, lower_degree)
        paths = [
            args.history,
            args.history.with_suffix(".json"),
            args.weak_checks,
            steady_path,
            geometry_path,
            Path(__file__),
        ]
        args.output.write_text(
            json.dumps(
                dict(
                    scope="Localize measured unretained lower Faraday moments; no equation or field is modified.",
                    full_model_accepted=False,
                    history_sha256=digest,
                    diagnostic_degree=measured["degree"],
                    native_potential_degree=lower_degree,
                    work_order=rule["order"],
                    work_longitudes=rule["longitudes"],
                    residual_distribution=distribution,
                    provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                ),
                indent=2,
            )
            + "\n"
        )
        print("Localized signed weak residual", args.output, flush=True)
        return
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    source_path = root / "lower-direct-q24.npz"
    energy_path = previous / "energy-fine-l48.sources.npz"
    h, sources, energy = [dict(np.load(p)) for p in (args.history, source_path, energy_path)]
    with np.load(geometry_path) as data:
        geometries = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
        for region, geometry in geometries.items():
            geometry["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=geometry["orders"],
                    coefficients=data[f"{region}_inner"],
                )
            }
    degree = int(h["energy_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    lower_degree = int(h["lower_potential_degree"])
    lb = SHBasis(lower_degree, lower_degree, legendre_method="scipy")
    ln = np.asarray(lb.n)
    order = np.r_[np.flatnonzero(ln <= 12), np.flatnonzero(ln > 12)]
    start = int(h["upper_interface_start"])
    stop = start + h["upper_interface_coefficients"].shape[1]
    current_count = h["coordinates"].shape[1]
    # Magnetic rate from the physical modal reconstruction, not H xdot.
    keep = np.asarray(SHBasis(48, 48, legendre_method="scipy").n) <= degree
    current = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=energy["coefficients"][:, :, keep],
        current_coordinates=h["coordinates"],
    )
    normal = (
        energy_modes(
            current,
            12,
            INNER,
            energy["lower_moments"][keep],
            energy["upper_moments"][keep],
            upper_degree=16,
        )[0]
        @ h["reference_embedding"]
    )
    regular = ell / INNER * (INNER / OUTER) ** ell
    upper_basis = SHBasis(
        int(h["upper_interface_degree"]), int(h["upper_interface_degree"]), legendre_method="scipy"
    )
    normal[:, start:stop] = (
        regular[:, None] * h["upper_interface_coefficients"][np.asarray(upper_basis.n) <= degree]
    )
    normal += regular[:, None] * h["boundary_correction_coefficients"]
    added = np.flatnonzero((ell > 12) & (ell <= lower_degree))
    normal[added, 168 + np.arange(len(added))] = 1 + ell[added] / (ell[added] + 1) * (
        INNER / OUTER
    ) ** (2 * ell[added] + 1)
    if "lower_interface_coefficients" in h:
        full = SHBasis(
            int(h["lower_interface_degree"]),
            int(h["lower_interface_degree"]),
            legendre_method="scipy",
        )
        jump = h["lower_interface_coefficients"][np.asarray(full.n) <= degree]
        normal[:, lb.coefficient_count : start] = (
            -(
                ell
                * (ell + 1)
                / (INNER * (2 * ell + 1))
                * (1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1))
            )[:, None]
            * jump
        )
    rate = normal @ h["rate"].T
    nt = len(h["times"])
    amplitudes = np.concatenate((h["state"], h["rate"])).T
    # Contract prepared source fields before interpolation. Keep the
    # footprint gradient separate: n cross is applied at target nodes.
    source_G = sources["footprint_potential"][:, 4:7] @ amplitudes[stop:-current_count]
    source_K = sources["sheet_current"] @ h["coordinates"] @ amplitudes[-current_count:]
    work = chart_quadrature(
        geometries,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=args.work_intervals,
    )
    source_G = interpolate_lower_sources(source_G, sources, work)
    source_K = interpolate_lower_sources(source_K, sources, work)
    field = igrf_snapshot()
    moments = np.zeros((basis.coefficient_count, len(h["times"])))
    source_moments = np.zeros_like(moments)
    # Continuity is independent of Faraday and of the magnetic-energy
    # matrix. It checks whether the actual load used in work has the
    # same divergence as the transported FAC, including sheet endpoints.
    divergence = np.zeros((3, basis.coefficient_count, 2 * nt))
    regional_curl = np.zeros((start - lb.coefficient_count, len(h["times"])))
    for first in range(0, len(work["points"]), 256):
        part = slice(first, first + 256)
        table = {k: v[part] for k, v in work.items()}
        _, n, _, G = spherical_arrays(table["points"], lb)
        free = (
            -np.cross(n, (G * ((2 * ln + 1) / (ln * (ln + 1)))).transpose(2, 0, 1)).transpose(
                1, 2, 0
            )[..., order]
            @ amplitudes[: lb.coefficient_count]
        )
        if "lower_interface_coefficients" in h:
            jac = np.empty((len(n), 3, 3))
            for region in ("closed", "cap"):
                selected = table["region"] == int(region == "cap")
                _, J = tube_jacobian(geometries[region], table["labels"][selected])
                jac[selected] = J[np.arange(len(J)), :, table["leg"][selected]]
            _, gradient = lower_interface_traces(
                table["labels"],
                table["region"],
                table["leg"],
                jac,
                radial_degree=int(h["lower_interface_order"]),
                longitude_degree=12,
                logarithmic=bool(h.get("lower_interface_logarithmic", False)),
                shared_footprints=bool(h.get("lower_interface_shared_footprints", False)),
                radial_intervals=h.get("lower_interface_intervals"),
            )
            gradient = (
                gradient @ h["lower_interface_coordinates"]
                - G @ h["lower_interface_projection"] / INNER
            )
            regional_K = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
            free += regional_K @ amplitudes[lb.coefficient_count : start]
        lifting = np.cross(n, source_G[part].transpose(2, 0, 1)).transpose(1, 2, 0)
        fixed = source_K[part] + lifting
        _, E, _ = boundary_electric(
            field, table["points"], free + fixed, sheet_current=free + fixed
        )
        if len(regional_curl):
            regional_curl -= np.einsum(
                "pck,pct,p->kt", regional_K, E[..., :nt], table["weights"], optimize=True
            )
        _, Ef, _ = boundary_electric(field, table["points"], fixed, sheet_current=fixed)
        gradient = spherical_arrays(table["points"], basis)[3] / INNER
        test = -np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
        moments += np.einsum("pck,pct,p->kt", test, E[..., :nt], table["weights"], optimize=True)
        source_moments += np.einsum(
            "pck,pct,p->kt", test, Ef[..., :nt], table["weights"], optimize=True
        )
        for index, current in enumerate((free, lifting, source_K[part])):
            divergence[index] -= np.einsum(
                "pck,pct,p->kt", gradient, current, table["weights"], optimize=True
            )
    norm = 4 * np.pi / (2 * ell + 1)
    curl = moments / (INNER**2 * norm[:, None])
    defect = rate + curl
    endpoint_flux = (
        boundary_flux_moments(
            geometries,
            basis,
            INNER,
            radial_degree=int(h["radial_degree"]),
            longitude_degree=int(h["longitude_degree"]),
            order=args.flux_order,
            longitudes=args.longitudes,
        )
        @ h["coordinates"]
        @ amplitudes[-current_count:]
    ) / (INNER**2 * norm[:, None])
    divergence /= INNER**2 * norm[None, :, None]
    current_defects = np.concatenate(
        (
            divergence[:2],
            (divergence[2] + endpoint_flux)[None],
            (divergence.sum(axis=0) + endpoint_flux)[None],
        )
    )
    continuity = []
    for low, high in ((1, 16), (17, 32), (33, degree), (1, degree)):
        select = (ell >= low) & (ell <= high)
        for quantity, part in (("state", slice(0, nt)), ("rate", slice(nt, 2 * nt))):
            scale_current = np.sqrt(np.sum(norm[select, None] * endpoint_flux[select, part] ** 2))
            continuity.append(
                dict(
                    degrees=[low, high],
                    quantity=quantity,
                    flux_rms=float(scale_current / np.sqrt(4 * np.pi * nt)),
                    relative_defects={
                        name: float(
                            np.sqrt(np.sum(norm[select, None] * value[select, part] ** 2))
                            / scale_current
                        )
                        if scale_current
                        else None
                        for name, value in zip(
                            (
                                "free_potential",
                                "lifting_potential",
                                "transported_current",
                                "total",
                            ),
                            current_defects,
                            strict=True,
                        )
                    },
                )
            )
    longitude = np.arange(2048) * 2 * np.pi / 2048
    curves = {}
    for name, angle, legs in (("magnetic_equator", 0, [0]), ("footprints", np.pi / 2, [0, 1])):
        labels = np.column_stack(
            (np.full_like(longitude, angle), longitude, np.ones_like(longitude))
        )
        points = tube_jacobian(geometries["closed"], labels)[0]
        curves[name] = points[:, legs].reshape(-1, 3) / INNER
    distribution = residual_distribution(basis, defect, curves, lower_degree)
    scale = np.sqrt(np.sum(norm[:, None] * rate[:, 1:] ** 2))
    rows = []
    for low, high in (
        (1, lower_degree),
        (lower_degree + 1, degree),
        (1, 8),
        (9, 16),
        (17, 24),
        (25, 32),
        (33, 48),
    ):
        mask = (ell >= low) & (ell <= high)
        rows.append(
            dict(
                degrees=[low, high],
                relative_rate_time_norm=float(
                    np.sqrt(np.sum(norm[mask, None] * defect[mask, 1:] ** 2)) / scale
                ),
                steady_curl_norm=float(np.sqrt(np.sum(norm[mask] * curl[mask, 0] ** 2))),
            )
        )
    for r in rows:
        print(r, flush=True)
    regional = None
    if len(regional_curl):
        flux = jump.T @ ((INNER**2 * norm)[:, None] * rate)
        residual = flux + regional_curl
        regional = dict(
            rate_time_norm=float(np.linalg.norm(flux[:, 1:])),
            defect_time_norm=float(np.linalg.norm(residual[:, 1:])),
            relative_rate_time_norm=float(
                np.linalg.norm(residual[:, 1:]) / np.linalg.norm(flux[:, 1:])
            ),
            steady_curl_norm=float(np.linalg.norm(regional_curl[:, 0])),
        )
        print("Regional weak equation", regional, flush=True)
    archive = args.output.with_suffix(".npz")
    np.savez_compressed(
        archive,
        degree=ell,
        m=basis.m,
        normal_rate=rate,
        electric_curl=curl,
        defect=defect,
        source_curl=source_moments / (INNER**2 * norm[:, None]),
        endpoint_current=endpoint_flux[:, :nt],
        endpoint_current_rate=endpoint_flux[:, nt:],
        current_divergence=divergence[..., :nt],
        current_divergence_rate=divergence[..., nt:],
        times=h["times"],
    )
    paths = [
        Path(__file__),
        args.history,
        geometry_path,
        source_path,
        energy_path,
        archive,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                scope=__doc__,
                work_order=args.order,
                longitudes=args.longitudes,
                history=str(args.history),
                bands=rows,
                regional_weak_equation=regional,
                residual_distribution=distribution,
                surface_current_continuity=dict(
                    equation="div_S K + j_r = 0, including distributional sheet endpoints",
                    flux_order=args.flux_order,
                    divergence_components=[
                        "free_potential",
                        "lifting_potential",
                        "transported_current",
                    ],
                    normalization="Each band uses its own endpoint-current norm over all saved times, including the steady state.",
                    bands=continuity,
                ),
                normal_rate_time_norm=scale,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
