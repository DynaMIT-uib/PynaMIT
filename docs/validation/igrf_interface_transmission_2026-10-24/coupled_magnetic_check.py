"""Magnetic reconstruction of one unchanged coupled boundary state.

Project the actual lower potential jump and total upper magnetic
potential, then subtract the particular current field's upper trace.
The free-space current field and potential correction together define
ONE magnetic field in the gap and regular lower ball. Independent
volume-current samples test Ampere's law. Direct volume integration
tests Green's energy identity, retaining every cross term.

The harmonic degree truncates this observer, not the saved currents
or boundary fields. Its finite-band energy is NOT complete energy
acceptance. No steady boundary elimination is used to define dynamics.
Contract the saved current state before integration; never construct
a dense unit-state energy matrix for this diagnostic.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import CHARTS, hodge_fields, meridian, splines
from current_basis import CurrentBasis
from experiments.igrf.spectral_energy import (
    magnetic_energy,
    potential_modes,
    potential_traces_from_normal,
)
from kompe import SHBasis
from magnetic_fields import read_arrays
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import (
    boundary_flux_moments,
    shell_current_moments,
    source_pairings,
)
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def boundary_moments(
    saved, options, geometry, basis, *, upper, order, longitudes, harmonic_method="direct"
):
    """Observe the same scalar by values and by its physical gradient.

    For K=grad(psi_cf)+n cross grad(psi_df+chi_free), the lower
    magnetic-potential jump is psi_df+chi_free. At the upper sphere,
    g=-grad(psi_cf)+n cross grad(-psi_df+chi_free), so its total
    magnetic potential is psi_df-chi_free. Both signs follow from
    K=n cross (b_plus-b_minus) and g=-n cross b, with audit mu0=1.
    The CF current scalar is observed separately to test radial FAC.
    """
    name, radius = ("upper", OUTER) if upper else ("lower", INNER)
    charts, coordinate = (UPPER_CHARTS, upper_meridian) if upper else (CHARTS, meridian)
    k, m, _, _, p = options[name + "_source"]
    ks, ms, ps = options[name + "_scalar"]
    if longitudes <= 2 * max(m, ms, int(np.max(basis.m))):
        raise ValueError("Resolve the source, scalar and observer longitude modes.")
    edges = np.union1d(splines(k, p).t, splines(ks, ps).t)
    z, w = roots_legendre(order)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    ell = np.asarray(basis.n)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    result = np.zeros((3, len(ell), 1))
    for region, leg in charts:
        physical_points, scalar_measures, vector_measures = [], [], []
        if upper:
            angle_edges = np.pi / 2 * edges
        elif region == "cap":
            angle_edges = 2 * np.arcsin(np.sqrt(edges / 2))
        else:
            angle_edges = np.arcsin(edges * np.sqrt(INNER / (OUTER - (OUTER - INNER) * edges**2)))
        # Native polynomial knots and harmonic angular variation must
        # both be resolved, including the wider polar panels.
        pieces = np.maximum(1, np.ceil(np.diff(angle_edges) * (max(ell) + 1) / order).astype(int))
        angles = np.concatenate(
            [
                np.linspace(a, b, n + 1)[:-1]
                for a, b, n in zip(angle_edges[:-1], angle_edges[1:], pieces, strict=True)
            ]
            + [angle_edges[-1:]]
        )
        q = coordinate(angles, region)[0]
        points = ((q[1:] + q[:-1])[:, None] + np.diff(q)[:, None] * z).ravel() / 2
        weights = (np.diff(q)[:, None] * w).ravel() / 2
        for value, weight in zip(points, weights, strict=True):
            if upper:
                angle = value * np.pi / 2
            elif region == "cap":
                angle = 2 * np.arcsin(np.sqrt(value / 2))
            else:
                angle = np.arcsin(value * np.sqrt(INNER / (OUTER - (OUTER - INNER) * value**2)))
            labels = np.column_stack((np.full_like(v, angle), v, np.full_like(v, not upper)))
            x, J = tube_jacobian(geometry[region], labels)
            x, J = x[:, leg], J[:, :2, leg]
            measure = (
                np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=-1)
                * weight
                * (2 * np.pi / longitudes)
                / coordinate(angle, region)[1]
            )
            table = dict(
                points=x,
                labels=labels,
                leg=np.full(longitudes, leg),
                region=np.full(longitudes, region == "cap"),
                surface_jacobian=J,
            )
            arguments = dict(charts=charts, coordinate=coordinate, radius=radius)
            values, cf, df = hodge_fields(
                saved[name + "_source"], table, k, m, degree=p, **arguments
            )
            free = saved[name + "_scalar"]
            scalar, _, rotated = hodge_fields(
                np.concatenate((np.zeros_like(free), free), axis=-1),
                table,
                ks,
                ms,
                degree=ps,
                **arguments,
            )
            current = (-(cf + df) if upper else cf + df) + rotated
            potential = values[:, 1:] + (-scalar[:, 1:] if upper else scalar[:, 1:])
            if harmonic_method != "direct":
                physical_points.append(x)
                scalar_measures.append(measure[:, None] * potential)
                vector_measures.append(measure[:, None, None] * current)
                continue
            _, normal, Y, G = spherical_arrays(x, basis)
            G /= radius
            gradient = np.cross(normal[..., None], current, axis=1) * (1 if upper else -1)
            result[0] += (Y.T @ (measure[:, None] * potential)) / (radius**2 * norm[:, None])
            result[1] += np.einsum("pck,pcf,p->kf", G, gradient, measure) / (N * norm)[:, None]
            result[2] += np.einsum("pck,pcf,p->kf", G, current, measure) / (N * norm)[:, None]
        if harmonic_method != "direct":
            x = np.concatenate(physical_points)
            result[0] += source_pairings(
                x, basis, np.concatenate(scalar_measures), method=harmonic_method
            ) / (radius**2 * norm[:, None])
            paired = (
                source_pairings(
                    x, basis, np.concatenate(vector_measures), vector=True, method=harmonic_method
                )
                / (radius * N * norm)[None, :, None]
            )
            result[1] += (-1 if upper else 1) * paired[1]
            result[2] += paired[0]
    return result


def field_and_energy(currents, lower_jump, upper_total, *, radii, green_order, energy_order):
    """Combine all fields first, then compare two energy integrals."""
    ell = np.asarray(currents["basis"].n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    current_boundary = magnetic_field_coefficients(
        currents, [INNER, OUTER], quadrature_order=green_order
    )
    upper_trace = upper_total - OUTER * current_boundary[1, 1]
    image_jump, image_upper = potential_traces_from_normal(ell, current_boundary[:, 0])

    def fields(radius):
        current = magnetic_field_coefficients(currents, [radius], quadrature_order=green_order)[0]
        return current, potential_modes(ell, radius, lower_jump, upper_trace)

    values = np.stack([sum(fields(radius)) for radius in radii])
    inner_current, inner_potential = fields(INNER)
    metric_ball = INNER**3 * norm / ell
    current_gram = inner_current[0].T @ (metric_ball[:, None] * inner_current[0])
    potential_gram = inner_potential[0].T @ (metric_ball[:, None] * inner_potential[0])
    cross = inner_current[0].T @ (metric_ball[:, None] * inner_potential[0])
    # Shift the current field's two normal traces into the potential
    # coordinates. The physical total field is unchanged, and the
    # zero-normal current field has no field in the lower ball.
    total_normal = inner_current[0] + inner_potential[0]
    normal_potential_gram = total_normal.T @ (metric_ball[:, None] * total_normal)
    zero_normal_current_gram = np.zeros_like(current_gram)
    orthogonal_cross = np.zeros_like(cross)
    z, w = roots_legendre(energy_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        current, potential = fields(radius)
        metric = weight * radius**2 * norm * np.array([np.ones_like(ell), N, N])
        current_gram += np.einsum("cki,ckj,ck->ij", current, current, metric)
        potential_gram += np.einsum("cki,ckj,ck->ij", potential, potential, metric)
        cross += np.einsum("cki,ckj,ck->ij", current, potential, metric)
        image = potential_modes(ell, radius, image_jump, image_upper)
        zero_normal, normal_potential = current - image, potential + image
        zero_normal_current_gram += np.einsum("cki,ckj,ck->ij", zero_normal, zero_normal, metric)
        normal_potential_gram += np.einsum(
            "cki,ckj,ck->ij", normal_potential, normal_potential, metric
        )
        orthogonal_cross += np.einsum("cki,ckj,ck->ij", zero_normal, normal_potential, metric)
    direct = current_gram + potential_gram + cross + cross.T
    green = magnetic_energy(
        ell,
        lower_jump,
        upper_trace,
        current_boundary[:, 0],
        current_gram,
        current_amplitudes=np.eye(current_gram.shape[0]),
    )
    return (
        values,
        current_boundary,
        dict(
            current=current_gram.tolist(),
            potential=potential_gram.tolist(),
            current_potential_twice=(cross + cross.T).tolist(),
            direct=direct.tolist(),
            green=green.tolist(),
            relative_identity_error=float(np.linalg.norm(direct - green) / np.linalg.norm(direct)),
            normal_coordinates=dict(
                potential=normal_potential_gram.tolist(),
                zero_normal_current=zero_normal_current_gram.tolist(),
                cross=orthogonal_cross.tolist(),
                relative_cross=float(np.linalg.norm(orthogonal_cross) / np.linalg.norm(direct)),
                relative_energy_change=float(
                    np.linalg.norm(normal_potential_gram + zero_normal_current_gram - direct)
                    / np.linalg.norm(direct)
                ),
            ),
        ),
    )


def main():
    """Preserve one magnetic observation and its provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--boundary-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--green-order", type=int, required=True)
    parser.add_argument("--energy-order", type=int, required=True)
    parser.add_argument("--harmonic-method", choices=("direct", "ducc"), default="direct")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    if (
        min(
            vars(args)[k]
            for k in (
                "degree",
                "radial_order",
                "source_order",
                "boundary_order",
                "longitudes",
                "green_order",
                "energy_order",
            )
        )
        < 1
    ):
        parser.error("Use positive observation orders.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    if report.get("coordinate_system") != "orthogonal-fac-v1":
        parser.error("Use a state with its explicit stable current basis.")
    geometry_path = Path(report["geometry"])
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if digest != report["provenance"][str(geometry_path)]:
        parser.error("Changed current geometry.")
    provenance[str(geometry_path)] = digest
    paths = [
        Path(__file__),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path(shell_current_moments.__code__.co_filename),
        Path(magnetic_field_coefficients.__code__.co_filename),
        Path(potential_modes.__code__.co_filename),
        Path(hodge_fields.__code__.co_filename),
        Path(load_tube_geometry.__code__.co_filename),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
        Path("experiments/igrf/surface_scalar.py"),
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    maps = current.coordinates()
    coordinates = maps["regular"] @ saved["amplitudes"][:, None]
    logarithm = maps["logarithmic"] @ saved["amplitudes"][:, None]
    options = dict(
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        order=args.source_order,
        longitudes=args.longitudes,
        coordinates=coordinates,
        closed_log_coordinates=logarithm,
        cap_basis=current.cap_polynomials,
        harmonic_method=args.harmonic_method,
    )
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    traces = []
    for upper in (False, True):
        traces.append(
            boundary_moments(
                saved,
                report["options"],
                geometry,
                basis,
                upper=upper,
                order=args.boundary_order,
                longitudes=args.longitudes,
                harmonic_method=args.harmonic_method,
            )
        )
        print(
            "Observed magnetic boundary",
            "upper" if upper else "lower",
            "seconds",
            perf_counter() - started,
            flush=True,
        )
    traces = np.stack(traces)
    ell = np.asarray(basis.n)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    flux = np.stack(
        [boundary_flux_moments(geometry, basis, radius, **options) for radius in (INNER, OUTER)]
    )
    expected_cf = np.array([1, -1])[:, None, None] * flux / (N * norm)[None, :, None]
    theta = np.pi * (np.arange(args.radial_order) + 0.5) / args.radial_order
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(theta)) / 2
    samples = []
    for i, (radius, factor) in enumerate(zip(OUTER - t**2, t, strict=True)):
        values = shell_current_moments(geometry, basis, radius, **options)
        samples.append(values * np.array([1, factor, factor])[:, None, None])
        print(
            "Prepared contracted current sphere",
            i + 1,
            "/",
            len(t),
            "seconds",
            perf_counter() - started,
            flush=True,
        )
    coefficients = dct(np.asarray(samples), type=2, axis=0) / args.radial_order
    coefficients[0] /= 2
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    radii, step = np.array([1.12, 1.27, 1.45]), 0.00015
    stencils = (radii[:, None] + step * np.array([-2, -1, 0, 1, 2])).ravel()
    field, current_boundary, energy = field_and_energy(
        currents,
        traces[0, 0],
        traces[1, 0],
        radii=stencils,
        green_order=args.green_order,
        energy_order=args.energy_order,
    )
    field = field.reshape(len(radii), 5, 3, len(ell), 1)
    derivative = np.einsum("s,rsckf->rckf", np.array([1, -8, 0, 8, -1]) / (12 * step), field)
    center = field[:, 2]
    radius = radii[:, None, None]
    divergence = derivative[:, 0] + (2 * center[:, 0] - N[:, None] * center[:, 1]) / radius
    curl = np.stack(
        (
            -N[:, None] * center[:, 2] / radius,
            -derivative[:, 2] - center[:, 2] / radius,
            derivative[:, 1] + (center[:, 1] - center[:, 0]) / radius,
        ),
        axis=1,
    )
    direct_current = np.stack(
        [shell_current_moments(geometry, basis, r, **options) for r in radii]
    )
    metric = (norm * np.array([np.ones_like(N), N, N]))[..., None]
    norm_current = np.sqrt(np.sum(metric * direct_current**2, axis=(1, 2, 3)))
    checks = dict(
        scalar_gradient_relative=np.linalg.norm(traces[:, 0] - traces[:, 1], axis=(1, 2))
        / np.linalg.norm(traces[:, 0], axis=(1, 2)),
        boundary_current_relative=np.linalg.norm(traces[:, 2] - expected_cf, axis=(1, 2))
        / np.linalg.norm(expected_cf, axis=(1, 2)),
        ampere_relative=np.sqrt(np.sum(metric * (curl - direct_current) ** 2, axis=(1, 2, 3)))
        / norm_current,
        divergence_relative=np.sqrt(np.sum(norm[:, None] * divergence**2, axis=(1, 2)))
        / norm_current,
    )
    for name, expected in provenance.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError("An observation input changed: " + name)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        coefficients=coefficients,
        traces=traces,
        boundary_flux=flux,
        current_boundary=current_boundary,
        magnetic_stencils=field,
        direct_current=direct_current,
        divergence=divergence,
        curl=curl,
        degrees=ell,
        radii=radii,
        step=step,
    )
    result = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        state_sha256=report["sha256"],
        provenance=provenance,
        checks={k: v.tolist() for k, v in checks.items()},
        finite_band_energy=energy,
        energy_convention="Integral |b|^2 dV; physical energy multiplies B_scale^2 * R_ref^3 / (2*mu0). Includes the lower ball, not the exterior.",
        full_model_accepted=False,
        ducc_version=(__import__("ducc0").__version__ if args.harmonic_method == "ducc" else None),
        elapsed_seconds=perf_counter() - started,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed magnetic observation", result["checks"], energy, flush=True)


if __name__ == "__main__":
    main()
