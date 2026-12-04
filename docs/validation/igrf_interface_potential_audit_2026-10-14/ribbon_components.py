"""Separate current/upper continuation from the complete lower ribbon.

Evaluate the identical ODE rates and endpoint electric fields at
several retained magnetic cutoffs. Reuse the independently integrated
complete lower scalar field, not its harmonic truncation. This is a
representation check, not a new solution or a residual correction.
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
from numpy.polynomial import chebyshev, legendre
from scipy.integrate import quad_vec
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    curl_free_sheet_kernel,
    current_flux_density,
    endpoint_coordinates,
    endpoint_rule,
)
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius, tube_sheet_geometry


def sheet_toroidal_ribbon(sheet, points, areas, amplitudes, degrees, longitude):
    """Integrate the exact toroidal sheet field and its SH partial sums.

    On every sphere, B_tor=-n cross K, div(K)=-j_r. Conserved
    sheet flux supplies j_r*dS=+/-F(v)*sigma(v)dv. Apply the complete
    surface-Laplacian Green kernel; no radial conducting line,
    current smoothing or magnetic high-degree extrapolation enters.
    Points and ribbon areas have axes (radius,leg,Cartesian) and
    (radius,leg,ribbon-coordinate,Cartesian). Observations must be
    strictly off the sheets. Contract the saved rates first.
    """
    radius = np.linalg.norm(points[:, 0], axis=1)
    normal = points / radius[:, None, None]
    t = np.sqrt(OUTER - radius)
    V = chebyshev.chebvander(2 * t / np.sqrt(OUTER - INNER) - 1, len(sheet["coefficients"]) - 1)
    directions = np.einsum("pt,tlvc->plvc", V, sheet["coefficients"])
    polynomials = []
    for degree in degrees:
        ell = np.arange(1, degree + 1)
        polynomials.append(legendre.legder(np.r_[0, (2 * ell + 1) / (ell * (ell + 1))]))
    longitude_degree = (amplitudes.shape[1] - 1) // 2

    def integrand(v):
        phase = np.exp(1j * sheet["orders"] * v)
        source = np.einsum("plvc,v->plc", directions, phase).real
        source /= np.linalg.norm(source, axis=-1)[..., None]
        F = np.real(sheet["flux"] @ phase)
        profile = source_profile("sheet", np.array([OUTER]), np.array([v]), 0, longitude_degree)[0]
        flux = F * np.einsum("m,lmt->lt", profile, amplitudes) * np.array([1, -1])[:, None]
        # Pair sources and observations at the SAME radius. The
        # extra axes enumerate observed and source legs, not spheres.
        delta = source[:, None] - normal[:, :, None]
        tangent = (
            delta - normal[:, :, None] * np.sum(normal[:, :, None] * delta, axis=-1)[..., None]
        )
        cosine = np.sum(normal[:, :, None] * source[:, None], axis=-1)
        factors = [2 / np.sum(delta**2, axis=-1)]
        factors += [legendre.legval(cosine, polynomial) for polynomial in polynomials]
        value = []
        for factor in factors:
            K = np.einsum("polc,lt->poct", tangent * factor[..., None], flux)
            B = -np.cross(normal, K.transpose(3, 0, 1, 2)).transpose(1, 2, 3, 0)
            B /= (4 * np.pi * radius)[:, None, None, None]
            value.append(np.einsum("poic,poct->it", areas, B))
        return np.asarray(value)

    breaks = np.unique(
        np.r_[np.arange(len(sheet["orders"])) * 2 * np.pi / len(sheet["orders"]), longitude]
    )
    result, error, info = quad_vec(
        integrand,
        0,
        2 * np.pi,
        points=breaks,
        epsabs=1e-16,
        epsrel=2e-9,
        norm="max",
        full_output=True,
    )
    if not info.success:
        raise ArithmeticError(info.message)
    return result, float(error)


def volume_toroidal_ribbon(
    geometry,
    region,
    labels,
    points,
    areas,
    amplitudes,
    degrees,
    *,
    radial_degree,
    longitude_degree,
    order,
):
    """Integrate the full volume-FAC toroidal ribbon on physical shells.

    Closed-source apices use u=r+(R-r)sin(psi)^2; this resolves their
    turning point on each sphere. Cap sources use their actual
    grazing coordinate. Tube flux, not a finite-difference derivative
    of B, supplies the normal current. The same sphere Green kernel
    returns the complete field and independent finite SH partial sums.
    """
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    result = np.zeros((len(degrees) + 1, 2, amplitudes.shape[1]))
    for i, (label, observed) in enumerate(zip(labels, points, strict=True)):
        radius = np.linalg.norm(observed[0])
        for source_region in ("closed", "cap"):
            if source_region == "closed":
                split = (
                    np.arcsin(
                        np.sqrt(
                            (endpoint_coordinates(region, label[0])[0] - radius) / (OUTER - radius)
                        )
                    )
                    if region == "closed"
                    else np.pi / 2
                )
            else:
                split = label[0] if region == "cap" else 0.0
            q, weights = endpoint_rule(
                split,
                label[1],
                order=order,
                normal_coordinate="sin" if source_region == "closed" else "cos",
                longitude_order=max(order, 2 * longitude_degree + 1),
            )
            angle, longitude = q.T
            if source_region == "closed":
                inner = np.sqrt(radius - INNER + (OUTER - radius) * np.sin(angle) ** 2)
                fraction = np.sqrt(OUTER - radius) * np.sin(angle) / inner
                weights = weights * fraction  # da/dpsi equals this fraction.
                angle = np.arctan2(inner, np.sqrt(OUTER - radius) * np.cos(angle))
            else:
                quadratic = -tube_radius("cap", angle, 1)[1] - (OUTER - INNER)
                linear = OUTER - INNER - quadratic
                fraction = (
                    2
                    * (OUTER - radius)
                    / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
                )
            sources = tube_jacobian(
                geometry[source_region], np.column_stack((angle, longitude, fraction))
            )[0]
            flux = current_flux_density(
                geometry[source_region]["boundaries"][INNER],
                angle,
                longitude,
                radial_degree=radial_degree,
                longitude_degree=longitude_degree,
                cap_profile="grazing",
            )
            transported = np.stack(
                [
                    flux
                    @ amplitudes[
                        (0 if source_region == "closed" else 1 + leg) * size : (
                            1 if source_region == "closed" else 2 + leg
                        )
                        * size
                    ]
                    * sign
                    for leg, sign in ((0, 1), (1, -1))
                ],
                axis=1,
            )
            normal = observed / radius
            for k, degree in enumerate((None, *degrees)):
                kernel = curl_free_sheet_kernel(
                    observed, sources.reshape(-1, 3), radius=radius, degree=degree
                ).reshape(len(observed), len(sources), 2, 3)
                K = np.einsum("oplc,plt,p->oct", kernel, transported, weights)
                B = -np.cross(normal, K.transpose(2, 0, 1)).transpose(1, 2, 0)
                result[k] += np.einsum("oic,oct->it", areas[i], B)
        if (i + 1) % 16 == 0:
            print(
                "Integrated volume toroidal ribbon",
                region,
                order,
                i + 1,
                "/",
                len(points),
                flush=True,
            )
    return result


def main():
    """Compare ribbon contributions on a single saved trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--complete-ribbons", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[32, 48, 64, 80, 96])
    parser.add_argument("--complete-sheet-toroidal", action="store_true")
    parser.add_argument("--volume-source-orders", type=int, nargs="+", default=[])
    parser.add_argument("--ribbon-order", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a ribbon check.")
    if args.volume_source_orders and not args.complete_sheet_toroidal:
        parser.error("Complete volume toroidal checks also require the explicit sheets.")
    implementations = [
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    implementation_provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in implementations
    }
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    complete = json.loads(args.complete_ribbons.read_text())
    if digest != report["sha256"] or complete["history_sha256"] != digest:
        parser.error("Supply complete lower ribbons of this unchanged trajectory.")
    checks_path = Path(complete["options"]["checks"])
    if (
        hashlib.sha256(checks_path.read_bytes()).hexdigest()
        != complete["provenance"][str(checks_path)]
    ):
        parser.error("The endpoint/ribbon record has changed.")
    checks = json.loads(checks_path.read_text())
    if checks["history_sha256"] != digest:
        parser.error("Endpoint electric fields belong to a different trajectory.")
    h = dict(np.load(args.history))
    if max(args.degrees) > int(h["energy_degree"]):
        parser.error("Requested cutoff exceeds the prepared magnetic fields.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed physical input: {path}")
    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
        for region, chart in geometry.items():
            chart["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=chart["orders"],
                    coefficients=data[f"{region}_inner"],
                )
            }
    full = contracted_current_sources(report, h["rate"].T, int(h["energy_degree"]))
    basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    ell = np.asarray(basis.n)
    chi, U = h["lower_jump"] @ h["rate"].T, h["upper_trace"] @ h["rate"].T
    regular_upper = U - (ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1))[:, None] * chi
    field = igrf_snapshot()
    if args.complete_sheet_toroidal:
        S, p, m = refined_current_coordinates(
            h["coordinates"],
            steady["options"]["closed_degree"],
            steady["options"]["closed_longitude_degree"],
            h["cap_coordinates"],
            steady["options"]["cap_longitude_degree"],
        )
        raw = S @ h["rate"][:, -S.shape[1] :].T
        sheet_rates = raw[-2 * (2 * m + 1) :].reshape(2, 2 * m + 1, -1)
        sheet = tube_sheet_geometry(geometry["cap"])
    rows = []
    source_order = max(x["source_order"] for x in complete["lower_ribbon_control"])
    ribbon_order = (
        max(x["ribbon_order"] for x in complete["lower_ribbon_control"])
        if args.ribbon_order is None
        else args.ribbon_order
    )
    if not any(x["ribbon_order"] == ribbon_order for x in complete["lower_ribbon_control"]):
        parser.error("No complete lower-potential integral at the requested ribbon order.")
    for control in complete["lower_ribbon_control"]:
        if control["source_order"] != source_order or control["ribbon_order"] != ribbon_order:
            continue
        region, angle, longitude, leg = (
            control[k] for k in ("region", "angle", "longitude", "leg")
        )
        endpoint = 1 if region == "closed" else leg
        match = dict(region=region, angle=angle, longitude=longitude, leg=leg)
        original = next(
            row
            for row in checks["ribbons"]
            if all(row[k] == v for k, v in match.items())
            and row["ribbon_order"] == ribbon_order
            and row["degree"] == int(h["energy_degree"])
        )
        electric = next(
            row["electric"]
            for row in checks["boundaries"]
            if row["region"] == region
            and row["angle"] == angle
            and row["longitude"] == longitude
            and row["leg"] == endpoint
            and row["lower"]
        )
        nodes, weights = roots_legendre(ribbon_order)
        labels = np.column_stack(
            (np.full(len(nodes), angle), np.full(len(nodes), longitude), (nodes + 1) / 2)
        )
        points, jac = tube_jacobian(geometry[region], labels)
        radii = tube_radius(region, labels[:, 0], labels[:, 2])[0]
        current_flux = np.zeros((len(args.degrees), 2, len(h["times"])))
        toroidal_flux = np.zeros_like(current_flux)
        upper_flux = np.zeros_like(current_flux)
        sheet_result, sheet_error = None, None
        volume_results = []
        if args.complete_sheet_toroidal:
            areas = (
                weights[:, None, None, None]
                / 2
                * np.cross(jac[:, 2, :, None], jac[:, :2].transpose(0, 2, 1, 3))
            )
            if region == "closed":
                areas[:, 0] *= -1
            else:
                areas[:, 1 - leg] = 0
            sheet_result, sheet_error = sheet_toroidal_ribbon(
                sheet, points, areas, sheet_rates, args.degrees, longitude
            )
            for order in args.volume_source_orders:
                volume_results.append(
                    (
                        order,
                        volume_toroidal_ribbon(
                            geometry,
                            region,
                            labels,
                            points,
                            areas,
                            raw,
                            args.degrees,
                            radial_degree=p,
                            longitude_degree=m,
                            order=order,
                        ),
                    )
                )
        for side, sign in ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),):
            _, normal, Y, G = spherical_arrays(points[:, side], basis)
            for i, radius in enumerate(radii):
                current = magnetic_field_coefficients(full, [radius], quadrature_order=72)[0]
                regular = (radius / OUTER) ** ell[:, None] * regular_upper / radius
                for k, degree in enumerate(args.degrees):
                    keep = ell <= degree
                    grad = G[i][:, keep]
                    b = (
                        normal[i, :, None] * (Y[i, keep] @ current[0, keep])
                        + grad @ current[1, keep]
                        + np.cross(normal[i], grad.T).T @ current[2, keep]
                    )
                    toroidal = np.cross(normal[i], grad.T).T @ current[2, keep]
                    potential = (
                        normal[i, :, None] * ((ell[keep] * Y[i, keep]) @ regular[keep])
                        + grad @ regular[keep]
                    )
                    area = sign * weights[i] / 2 * np.cross(jac[i, 2, side], jac[i, :2, side])
                    current_flux[k] += area @ b
                    toroidal_flux[k] += area @ toroidal
                    upper_flux[k] += area @ potential
        end, J = tube_jacobian(geometry[region], np.array([[angle, longitude, 1.0]]))
        b0 = field(end[:, endpoint])[0][0]
        b0 /= np.linalg.norm(b0)
        for k, degree in enumerate(args.degrees):
            flux = current_flux[k] + upper_flux[k] + control["complete_lower_potential_flux_rate"]
            residual = flux + original["endpoint_covector_difference"]
            defect = np.linalg.solve(
                np.vstack((J[0, :2, endpoint], b0)),
                np.vstack((residual, np.zeros(len(h["times"])))),
            )
            E = np.asarray(electric).T
            scale = np.maximum(np.linalg.norm(E, axis=0), np.linalg.norm(E - defect, axis=0))
            if degree == int(h["energy_degree"]):
                np.testing.assert_allclose(
                    flux, control["corrected_ribbon_flux_rate"], atol=1e-17, rtol=1e-10
                )
            rows.append(
                dict(
                    **match,
                    degree=degree,
                    current_flux=current_flux[k].tolist(),
                    toroidal_current_flux=toroidal_flux[k].tolist(),
                    poloidal_current_flux=(current_flux[k] - toroidal_flux[k]).tolist(),
                    upper_flux=upper_flux[k].tolist(),
                    complete_lower_flux=control["complete_lower_potential_flux_rate"],
                    relative_electric_defect=(np.linalg.norm(defect, axis=0) / scale).tolist(),
                )
            )
            if sheet_result is not None:
                correction = sheet_result[0] - sheet_result[k + 1]
                corrected = np.linalg.solve(
                    np.vstack((J[0, :2, endpoint], b0)),
                    np.vstack((residual + correction, np.zeros(len(h["times"])))),
                )
                corrected_scale = np.maximum(
                    np.linalg.norm(E, axis=0), np.linalg.norm(E - corrected, axis=0)
                )
                rows[-1].update(
                    complete_sheet_toroidal_flux=sheet_result[0].tolist(),
                    finite_sheet_toroidal_flux=sheet_result[k + 1].tolist(),
                    sheet_quadrature_error_estimate=sheet_error,
                    relative_defect_with_complete_toroidal_sheet=(
                        np.linalg.norm(corrected, axis=0) / corrected_scale
                    ).tolist(),
                )
                if volume_results:
                    complete_toroidal = []
                    for order, volume in volume_results:
                        # Replace the ENTIRE represented toroidal
                        # contribution. The finite direct-source
                        # field separately checks radial interpolation.
                        full_toroidal = sheet_result[0] + volume[0]
                        corrected = np.linalg.solve(
                            np.vstack((J[0, :2, endpoint], b0)),
                            np.vstack(
                                (
                                    residual + full_toroidal - toroidal_flux[k],
                                    np.zeros(len(h["times"])),
                                )
                            ),
                        )
                        scale = np.maximum(
                            np.linalg.norm(E, axis=0), np.linalg.norm(E - corrected, axis=0)
                        )
                        complete_toroidal.append(
                            dict(
                                source_order=order,
                                complete_flux=full_toroidal.tolist(),
                                finite_flux=(sheet_result[k + 1] + volume[k + 1]).tolist(),
                                represented_flux=toroidal_flux[k].tolist(),
                                relative_electric_defect=(
                                    np.linalg.norm(corrected, axis=0) / scale
                                ).tolist(),
                            )
                        )
                    rows[-1]["complete_toroidal"] = complete_toroidal
        print("Separated ribbon contributions", match, flush=True)
        if volume_results:
            print(
                "Complete toroidal defects",
                [
                    (row["source_order"], max(row["relative_electric_defect"]))
                    for row in rows[-1]["complete_toroidal"]
                ],
                flush=True,
            )
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        args.complete_ribbons,
        checks_path,
        steady_path,
        geometry_path,
        Path(report["options"]["sources"]),
        *[Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])],
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                times=h["times"].tolist(),
                source_order=source_order,
                ribbon_order=ribbon_order,
                finite_direct_source_scope=(
                    "Finite partial sums need their own high-frequency quadrature check; "
                    "the complete Green rule alone does not certify those diagnostic integrals."
                ),
                results=rows,
                provenance=implementation_provenance
                | {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
