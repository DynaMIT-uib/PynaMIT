"""Isolate the steady upper Faraday error of one saved IGRF history.

This is a CPU diagnostic, not a coupled model update. Conditional
upper solves hold the current and lower-potential amplitudes fixed.
Their work integrals use an explicitly checked interpolation of those
source traces; the independent probe curls use direct Green integrals.
Neither the source interpolation nor the regional trial space is
installed in the simulation. No residual is subtracted from a solution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial.legendre import legder, legval, legvander
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import surface_curl_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields, magnetic_source_arrays
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def surface_curl(electric, jacobian, normal, step):
    """Fourth-order spatial curl on the nine-point chart stencil."""
    derivative = np.einsum("s,asc->ac", [1, -8, 8, -1], electric[1:].reshape(2, 4, 3)) / (
        12 * step
    )
    area = normal @ np.cross(jacobian[0], jacobian[1])
    return float((jacobian[1] @ derivative[0] - jacobian[0] @ derivative[1]) / area)


def interpolate_sources(values, labels, legs):
    """Diagnostic Fourier/polynomial interpolation on separate caps.

    Only frozen nonsmooth magnetic source values are interpolated, never
    the unknown potential or the physical load. Direct source probes
    measure its error; this is not an independent full-work refinement.
    """
    order, longitudes = values.shape[1:3]
    nodes, _ = roots_legendre(order)
    weights = BarycentricInterpolator(nodes, np.eye(order))(2 * np.sin(labels[:, 0]) - 1)
    modes = np.fft.fftfreq(longitudes, 1 / longitudes)
    coefficients = np.fft.fft(values, axis=2) / longitudes
    longitude_values = np.einsum(
        "lamc,pm->lapc", coefficients, np.exp(1j * labels[:, 1, None] * modes)
    ).real
    return np.einsum("pa,pac->pc", weights, longitude_values[legs, :, np.arange(len(labels))])


def regional_gradient(labels, legs, jacobian, radial_degree, longitude_degree):
    """Continuous scalar traces, with separate polynomial interiors.

    Common grazing traces are cos(angle)^m times Fourier modes. Each
    cap also has sin(angle)*P_p(2*sin(angle)-1) times those modes, so
    its independent part vanishes at the shared curve. The constant
    scalar gauge is omitted. Polar factors enforce regular Fourier
    behaviour at each pole. Gradients use the actual IGRF chart metric.

    These traces admit harmonic continuation into the ball; that
    continuation and its energy are NOT assembled in this experiment.
    """
    angle, longitude = labels[:, :2].T
    mu = np.sin(angle)
    m = longitude_degree
    angular = np.column_stack(
        [np.ones(len(angle))]
        + [f(k * longitude) for k in range(1, m + 1) for f in (np.cos, np.sin)]
    )
    angular_v = np.column_stack(
        [np.zeros(len(angle))]
        + [
            h
            for k in range(1, m + 1)
            for h in (-k * np.sin(k * longitude), k * np.cos(k * longitude))
        ]
    )
    orders = np.r_[0, np.repeat(np.arange(1, m + 1), 2)]
    polar = np.cos(angle[:, None]) ** orders
    fourier, fourier_v = angular * polar, angular_v * polar
    fourier_a = -mu[:, None] * orders * polar / np.cos(angle[:, None]) * angular
    polynomial = legvander(2 * mu - 1, radial_degree - 1)
    derivative = 2 * legval(2 * mu - 1, legder(np.eye(radial_degree))).T
    radial = mu[:, None] * polynomial
    radial_a = np.cos(angle[:, None]) * (polynomial + mu[:, None] * derivative)
    da, dv = [fourier_a[:, 1:]], [fourier_v[:, 1:]]
    for leg in (0, 1):
        active = (legs == leg)[:, None, None]
        da.append(
            (
                (radial_a[:, :, None] * fourier[:, None] + radial[:, :, None] * fourier_a[:, None])
                * active
            ).reshape(len(angle), -1)
        )
        dv.append((radial[:, :, None] * fourier_v[:, None] * active).reshape(len(angle), -1))
    da, dv = np.concatenate(da, axis=1), np.concatenate(dv, axis=1)
    ja, jv = jacobian[:, 0], jacobian[:, 1]
    aa, av, vv = (np.einsum("pc,pc->p", u, v) for u, v in ((ja, ja), (ja, jv), (jv, jv)))
    determinant = aa * vv - av**2
    return (
        ja[..., None] * ((vv[:, None] * da - av[:, None] * dv) / determinant[:, None])[:, None]
        + jv[..., None] * ((aa[:, None] * dv - av[:, None] * da) / determinant[:, None])[:, None]
    )


def main():
    """Record causal controls without altering the supplied history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[24, 32, 48])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed investigation.")
    root = Path("docs/validation/igrf_work_resolution_audit_2026-10-14")
    geometry_path = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
    history_path = root / "dynamic-fine-l48.npz"
    maps_path = root / "matched-mu16-lower12.maps.npz"
    probe_path = root / "boundary-probes.maps.npz"
    history, maps = (dict(np.load(path)) for path in (history_path, maps_path))
    np.testing.assert_array_equal(maps["options"], [3, 16, 48, 16, 128, 12])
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
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    field, step = igrf_snapshot(), 0.0002
    basis = SHBasis(12, 12, legendre_method="scipy")
    upper_basis = SHBasis(16, 16, legendre_method="scipy")
    smooth = basis.coefficient_count + upper_basis.coefficient_count
    source_size = history["coordinates"].shape[1]
    table = {k.removeprefix("upper_"): v for k, v in maps.items() if k.startswith("upper_")}
    fixed = (
        table["footprint_potential"][:, :3] @ history["state"][0, smooth:-source_size]
        + table["magnetic"] @ history["coordinates"] @ history["state"][0, -source_size:]
    ).reshape(2, 16, 48, 3)
    paths = [
        Path(__file__),
        geometry_path,
        history_path,
        maps_path,
        probe_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    report = dict(
        scope="Conditional steady upper-boundary diagnostics, not a re-solved gap history.",
        full_model_accepted=False,
        source_interpolation="16-by-48 frozen source traces, independently checked at direct Green probes",
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        probes=[],
        source_controls=[],
        conditional=[],
        spectra=[],
    )
    probes = []
    offsets = np.vstack(
        (
            np.zeros(3),
            step * np.array([-2, -1, 1, 2])[:, None] * [1, 0, 0],
            step * np.array([-2, -1, 1, 2])[:, None] * [0, 1, 0],
        )
    )
    for angle, longitude, leg in [(0.4, 0.7, 0), (0.015, 0.7, 0), (0.08, 2.1, 1), (0.8, 4.2, 0)]:
        labels = np.array([angle, longitude, 0])[None] + offsets
        points, jac = tube_jacobian(geometry["cap"], labels)
        samples = dict(points=points[:, leg], labels=labels, region=np.ones(len(labels), int))
        if angle == 0.4:
            with np.load(probe_path) as stored:
                prefix = "cap_0_0_0.0002_"
                source = {
                    k.removeprefix(prefix): stored[k] for k in stored.files if k.startswith(prefix)
                }
        else:
            source = magnetic_source_arrays(
                field,
                geometry,
                samples,
                radial_degree=3,
                longitude_degree=12,
                order=24,
                segments=256,
            )
        B, _ = history_fields(history, source, basis)
        normal = samples["points"][0] / OUTER
        known = B[..., smooth:] @ history["state"][0, smooth:]
        approximation = interpolate_sources(fixed, labels, np.full(len(labels), leg))
        _, E, drive = boundary_electric(field, samples["points"], B)
        _, difference, _ = boundary_electric(
            field, samples["points"], (approximation - known)[..., None]
        )
        electric = E @ history["state"][0] + drive
        item = dict(
            angle=angle,
            longitude=longitude,
            leg=leg,
            curl=surface_curl(electric, jac[0, :, leg], normal, step),
            interpolation_curl_error=surface_curl(
                difference[..., 0], jac[0, :, leg], normal, step
            ),
            interpolation_relative_B=float(
                np.linalg.norm(approximation - known) / np.linalg.norm(known)
            ),
        )
        report["probes"].append(item)
        probes.append((samples, jac[:, :, leg], normal, known, leg))
        print("Direct probe", item, flush=True)
        if angle != 0.4:
            continue
        rate = normal @ B[0] @ history["rate"].T
        curls = np.array(
            [
                surface_curl(E @ x + drive * a, jac[0, :, leg], normal, step)
                for x, a in zip(history["state"], drive_amplitude(history["times"]), strict=True)
            ]
        )
        defect = rate + curls
        remainder = defect - drive_amplitude(history["times"]) * defect[0]
        report["decomposition"] = dict(
            full_relative=float(np.linalg.norm(defect[1:]) / np.linalg.norm(rate[1:])),
            remainder_relative=float(np.linalg.norm(remainder[1:]) / np.linalg.norm(rate[1:])),
            meaning="Diagnostic separation only; no residual is removed from the model.",
        )
        constant = np.array([0.2, -0.15, 0.3])
        manufactured = surface_curl(
            -np.cross(constant, samples["points"]) / 2, jac[0, :, leg], normal, step
        )
        report["manufactured_curl"] = dict(actual=manufactured, expected=float(-normal @ constant))
        for order, segments in [(16, 128), (24, 128), (24, 256), (32, 256)]:
            refined = (
                source
                if order == 16
                else magnetic_source_arrays(
                    field,
                    geometry,
                    samples,
                    radial_degree=3,
                    longitude_degree=12,
                    order=order,
                    segments=segments,
                )
            )
            refined_B, _ = history_fields(history, refined, basis)
            _, refined_E, drive = boundary_electric(field, samples["points"], refined_B)
            value = surface_curl(
                refined_E @ history["state"][0] + drive, jac[0, :, leg], normal, step
            )
            report["source_controls"].append(
                dict(order=order, segments=segments, steady_curl=value)
            )
            print("Source control", order, segments, value, flush=True)

    for order in args.orders:
        longitudes = {24: 64, 32: 96, 48: 128, 64: 160}[order]
        quad = chart_quadrature(
            geometry, "upper", order=order, longitudes=longitudes, coordinate="dipole_mu"
        )
        _, jac = tube_jacobian(geometry["cap"], quad["labels"])
        jac = jac[np.arange(len(jac)), :, quad["leg"]]
        known = interpolate_sources(fixed, quad["labels"], quad["leg"])
        smooth_B = np.concatenate(
            (
                potential_field_array(quad["points"], basis),
                regular_upper_potential(quad["points"], upper_basis, above_degree=12)[0],
            ),
            axis=-1,
        )
        _, electric, drive = boundary_electric(
            field, quad["points"], (smooth_B @ history["state"][0, :smooth] + known)[..., None]
        )
        spectral_basis = SHBasis(40, 40, legendre_method="scipy")
        coefficients = surface_curl_coefficients(
            quad["points"], quad["weights"], electric[..., 0] + drive, spectral_basis
        )
        n = np.asarray(spectral_basis.n)
        bands = {}
        for low, high in [(1, 12), (13, 16), (17, 24), (25, 32), (33, 40)]:
            keep = (n >= low) & (n <= high)
            bands[f"{low}-{high}"] = float(
                np.sqrt(np.sum(coefficients[keep] ** 2 / (2 * n[keep] + 1)))
            )
        report["spectra"].append(dict(order=order, longitudes=longitudes, rms_bands=bands))
        del smooth_B
        for kind, degree, m in [("SH", k, 0) for k in (12, 16, 20, 24, 32) if k <= order] + [
            ("regional", p, 12) for p in (4, 6, 8, 10)
        ]:
            if kind == "SH":
                trial = SHBasis(degree, degree, legendre_method="scipy")
                r, _, _, gradient = spherical_arrays(quad["points"], trial)
                gradient /= r[:, None, None]
            else:
                gradient = regional_gradient(quad["labels"], quad["leg"], jac, degree, m)
            g, E, drive = boundary_electric(field, quad["points"], gradient)
            D = np.einsum("pci,pcj,p->ij", g, E, quad["weights"], optimize=True)
            _, fixed_E, _ = boundary_electric(field, quad["points"], known[..., None])
            f = np.einsum(
                "pci,pc,p->i", g, fixed_E[..., 0] + drive, quad["weights"], optimize=True
            )
            coefficients = np.linalg.solve(D, -f)
            errors = []
            for samples, probe_jac, normal, fixed_probe, leg in probes:
                if kind == "SH":
                    r, _, _, gradient = spherical_arrays(samples["points"], trial)
                    gradient /= r[:, None, None]
                else:
                    gradient = regional_gradient(
                        samples["labels"],
                        np.full(len(samples["points"]), leg),
                        probe_jac,
                        degree,
                        m,
                    )
                _, pe, pd = boundary_electric(
                    field, samples["points"], (gradient @ coefficients + fixed_probe)[..., None]
                )
                errors.append(surface_curl(pe[..., 0] + pd, probe_jac[0], normal, step))
            row = dict(
                order=order,
                longitudes=longitudes,
                basis=kind,
                degree=degree,
                longitude_degree=m,
                size=len(coefficients),
                probe_curls=errors,
            )
            report["conditional"].append(row)
            print("Conditional", row, flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
