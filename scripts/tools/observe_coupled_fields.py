"""Independent magnetic observation of a full-state coupled trajectory.

Evaluate the saved states and ODE rates with the verified current map;
check its field against direct source integrals at independent radii.
Observe both boundary potentials by their values AND
their gradients on new quadrature. Continue those same traces with the
free-space FAC/sheet field, retaining the upper-trace subtraction.

This is a finite-harmonic observer, not another evolution operator.
Its degree/radial/quadrature controls must converge before using its
Faraday or energy results for acceptance. No time differences, fitted
electric field, steady elimination or matrix-work rows enter here.
"""

# The archived audit supplies the physical chart and trace evaluators.
# ruff: noqa: E402

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import dct
from scipy.special import roots_legendre

# Keep this observer outside the frozen numerical-source set of the
# running coupled solve. It imports those sources without changing them.
AUDIT = (
    Path(__file__).resolve().parents[2] / "docs/validation/igrf_interface_transmission_2026-10-24"
)
sys.path.insert(0, str(AUDIT))

# isort: split
from closed_hodge_check import CHARTS, hodge_fields, meridian, splines
from coupled_magnetic_check import field_and_energy
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_spectral_energy import (
    boundary_flux_moments,
    shell_current_moments,
    source_pairings,
)
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import igrf_snapshot
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def boundary_fields(saved, options, table, *, upper, field=None, drive_scale=0):
    """J, E and total magnetic potential, with value/rate batches.

    Source axes are node, Fourier, CF/DF, value/rate, time. Returned
    field columns are all values, then all rates. A constant post-step
    drive belongs only to the values, never to the rates. Setting
    field=None observes magnetic traces without evaluating a load.
    """
    name, radius = ("upper", OUTER) if upper else ("lower", INNER)
    k, m, _, _, p = options[name + "_source"]
    ks, ms, ps = options[name + "_scalar"]
    coeff = saved[name + "_source"]
    nt = coeff.shape[-1]
    geometry = dict(
        charts=UPPER_CHARTS if upper else CHARTS,
        coordinate=upper_meridian if upper else meridian,
        radius=radius,
    )
    value, cf, df = hodge_fields(
        coeff.reshape(*coeff.shape[:2], 4 * nt), table, k, m, degree=p, **geometry
    )
    free = np.concatenate((saved[name + "_scalar"], saved[name + "_scalar_rate"]), axis=-1)
    scalar, _, rotated = hodge_fields(
        np.concatenate((np.zeros_like(free), free), axis=-1), table, ks, ms, degree=ps, **geometry
    )
    current = (-(cf + df) if upper else cf + df) + rotated
    # K=n cross(b+ - b-) below; g=-n cross b above.
    potential = value[:, 2 * nt :] + (-1 if upper else 1) * scalar[:, 2 * nt :]
    electric = None
    if field is not None:
        if upper:
            magnetic = np.cross(table["points"][..., None] / radius, current, axis=1)
            _, electric, drive = boundary_electric(field, table["points"], magnetic)
        else:
            _, electric, drive = boundary_electric(
                field, table["points"], current, sheet_current=current
            )
        electric[..., :nt] += drive_scale * drive[..., None]
    return current, electric, potential


def boundary_quadrature(options, geometry, *, upper, order, longitudes, harmonic_degree=0):
    """Stream physical surface points and areas across every trace knot.

    The optional harmonic degree additionally resolves SH oscillations;
    native field products use the source and free-potential knot panels.
    This is observation quadrature, not the boundary-work assembly grid.
    """
    name, radius = ("upper", OUTER) if upper else ("lower", INNER)
    charts, coordinate = (UPPER_CHARTS, upper_meridian) if upper else (CHARTS, meridian)
    k, m, _, _, p = options[name + "_source"]
    ks, ms, ps = options[name + "_scalar"]
    if longitudes <= 2 * max(m, ms):
        raise ValueError("Resolve the boundary's source and free-potential longitude orders.")
    edges = np.union1d(splines(k, p).t, splines(ks, ps).t)
    z, w = roots_legendre(order)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    for region, leg in charts:
        if upper:
            angle_edges = np.pi / 2 * edges
        elif region == "cap":
            angle_edges = 2 * np.arcsin(np.sqrt(edges / 2))
        else:
            angle_edges = np.arcsin(edges * np.sqrt(INNER / (OUTER - (OUTER - INNER) * edges**2)))
        pieces = np.maximum(
            1, np.ceil(np.diff(angle_edges) * (harmonic_degree + 1) / order).astype(int)
        )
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
        # Bound transient storage while keeping the fast harmonic
        # adjoint independent of the scalar-space projection operator.
        for start in range(0, len(points), 64):
            chunk = points[start : start + 64]
            angle = (
                chunk * np.pi / 2
                if upper
                else 2 * np.arcsin(np.sqrt(chunk / 2))
                if region == "cap"
                else np.arcsin(chunk * np.sqrt(INNER / (OUTER - (OUTER - INNER) * chunk**2)))
            )
            aa, vv = np.broadcast_arrays(angle[:, None], v)
            labels = np.column_stack((aa.ravel(), vv.ravel(), np.full(aa.size, not upper)))
            x, J = tube_jacobian(geometry[region], labels)
            x, J = x[:, leg], J[:, :2, leg]
            measure = (
                np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=-1)
                * np.repeat(weights[start : start + 64] / coordinate(angle, region)[1], len(v))
                * (2 * np.pi / len(v))
            )
            table = dict(
                points=x,
                labels=labels,
                leg=np.full(len(x), leg),
                region=np.full(len(x), region == "cap"),
                surface_jacobian=J,
            )
            yield table, measure


def boundary_moments(saved, options, geometry, basis, *, upper, order, longitudes, method):
    """Direct sampled value/gradient pairings, not the solver's map."""
    if longitudes <= 2 * basis.max_order:
        raise ValueError("Resolve the observer's longitude order.")
    radius = OUTER if upper else INNER
    ell = np.asarray(basis.n)
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    result = np.zeros((3, len(ell), 2 * len(saved["times"])))
    for table, measure in boundary_quadrature(
        options,
        geometry,
        upper=upper,
        order=order,
        longitudes=longitudes,
        harmonic_degree=max(ell),
    ):
        current, _, potential = boundary_fields(saved, options, table, upper=upper)
        result[0] += source_pairings(
            table["points"], basis, measure[:, None] * potential, method=method
        ) / (radius**2 * norm[:, None])
        paired = source_pairings(
            table["points"], basis, measure[:, None, None] * current, vector=True, method=method
        )
        paired /= (radius * N * norm)[None, :, None]
        result[1] += (-1 if upper else 1) * paired[1]
        result[2] += paired[0]
    return result


def boundary_power(saved, options, geometry, field, *, upper, order, longitudes, drive_scale):
    """Integrate J.E from the physical load, without W or magnetic H.

    J is the sheet current below and g=-n cross b above, in the
    dimensionless audit convention. Positive power leaves magnetic
    storage. Retain all current/potential cross terms and the affine
    drive; only state columns, not current-rate columns, contribute.
    """
    nt = len(saved["times"])
    power = np.zeros(nt)
    for table, measure in boundary_quadrature(
        options, geometry, upper=upper, order=order, longitudes=longitudes
    ):
        current, electric, _ = boundary_fields(
            saved, options, table, upper=upper, field=field, drive_scale=drive_scale
        )
        power += np.einsum("p,pcf,pcf->f", measure, current[..., :nt], electric[..., :nt])
    return power


def total_modes(currents, traces, radii, *, green_order):
    """One magnetic field: particular currents plus both potentials."""
    ell = np.asarray(currents["basis"].n)
    upper_current = magnetic_field_coefficients(currents, [OUTER], quadrature_order=green_order)[0]
    upper = traces[1, 0] - OUTER * upper_current[1]
    values = magnetic_field_coefficients(currents, radii, quadrature_order=green_order)
    return values + np.stack([potential_modes(ell, r, traces[0, 0], upper) for r in radii])


def main():
    """Save one independently reconstructed, hash-linked trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--boundary-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--green-order", type=int, required=True)
    parser.add_argument("--energy-order", type=int, required=True)
    parser.add_argument("--method", choices=("direct", "ducc"), default="ducc")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous observations; choose a fresh output.")
    if (
        min(
            getattr(args, k)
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
    saved, report = read_arrays(args.trajectory.with_suffix(".npz"), provenance)
    paths = [Path(__file__), args.trajectory.with_suffix(".json")]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            hodge_fields,
            field_and_energy,
            shell_current_moments,
            shell_current_operator,
            magnetic_field_coefficients,
            load_tube_geometry,
            CurrentBasis.__init__,
            igrf_snapshot,
        )
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    geometry_path = Path(report["geometry"])
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if digest != report["provenance"][str(geometry_path)]:
        raise ValueError("Changed physical geometry.")
    provenance[str(geometry_path)] = digest
    geometry = load_tube_geometry(geometry_path)
    field = igrf_snapshot()
    current = CurrentBasis(geometry, **report["current_basis"])
    maps = current.coordinates()
    states = np.concatenate((saved["amplitudes"], saved["amplitude_rates"]), axis=1)
    options = dict(
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        coordinates=maps["regular"] @ states,
        closed_log_coordinates=maps["logarithmic"] @ states,
        cap_basis=maps["cap_basis"],
        order=args.source_order,
        longitudes=args.longitudes,
        harmonic_method=args.method,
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
                method=args.method,
            )
        )
        print("Observed trajectory boundary", upper, perf_counter() - started, flush=True)
    traces = np.stack(traces)
    power_orders = [args.boundary_order, 2 * args.boundary_order]
    power = np.array(
        [
            [
                boundary_power(
                    saved,
                    report["options"],
                    geometry,
                    field,
                    upper=upper,
                    order=order,
                    longitudes=args.longitudes,
                    drive_scale=report["controls"]["drive_scale"],
                )
                for upper in (False, True)
            ]
            for order in power_orders
        ]
    )
    print("Observed trajectory boundary power", power_orders, power.tolist(), flush=True)
    flux = np.stack([boundary_flux_moments(geometry, basis, r, **options) for r in (INNER, OUTER)])
    # A mean-free magnetic basis cannot detect a net-current defect.
    # Observe the constant harmonic separately, without removing it.
    constant = SHBasis(0, 0, min_degree=0, legendre_method="scipy")
    net_current = np.stack(
        [boundary_flux_moments(geometry, constant, r, **options)[0] for r in (INNER, OUTER)]
    )
    t = (
        np.sqrt(OUTER - INNER)
        * (1 + np.cos(np.pi * (np.arange(args.radial_order) + 0.5) / args.radial_order))
        / 2
    )
    samples = np.empty(
        (len(t), 3, basis.coefficient_count, states.shape[1]), dtype=np.result_type(states, float)
    )
    for i, (radius, factor) in enumerate(zip(OUTER - t**2, t, strict=True)):
        # Reuse the verified separable current integration, retaining
        # only one sphere. Direct off-node source integrals below are
        # independent of this cached map and its radial interpolation.
        operator, _ = shell_current_operator(
            geometry,
            basis,
            radius,
            maps,
            order=args.source_order,
            longitudes=args.longitudes,
            method=args.method,
        )
        values = operator(states)
        samples[i] = values * np.array([1, factor, factor])[:, None, None]
        if i % 8 == 0 or i + 1 == len(t):
            print(
                "Observed trajectory current", i + 1, len(t), perf_counter() - started, flush=True
            )
    # Reuse the one full sampling array. Stacking a list and then
    # transforming/dividing copies used several times this storage.
    coefficients = dct(samples, type=2, axis=0, overwrite_x=True)
    coefficients /= len(t)
    coefficients[0] /= 2
    del samples, operator
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    radii, step = np.array([1.12, 1.27, 1.45]), 0.00015
    stencils = (radii[:, None] + step * np.array([-2, -1, 0, 1, 2])).ravel()
    B, current_boundary, energy = field_and_energy(
        currents,
        traces[0, 0],
        traces[1, 0],
        radii=stencils,
        green_order=args.green_order,
        energy_order=args.energy_order,
    )
    ell = np.asarray(basis.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    B = B.reshape(len(radii), 5, 3, len(ell), -1)
    derivative = np.einsum("s,rsckf->rckf", np.array([1, -8, 0, 8, -1]) / (12 * step), B)
    center, radius = B[:, 2], radii[:, None, None]
    divergence = derivative[:, 0] + (2 * center[:, 0] - N[:, None] * center[:, 1]) / radius
    curl = np.stack(
        (
            -N[:, None] * center[:, 2] / radius,
            -derivative[:, 2] - center[:, 2] / radius,
            derivative[:, 1] + (center[:, 1] - center[:, 0]) / radius,
        ),
        axis=1,
    )
    direct = np.stack([shell_current_moments(geometry, basis, r, **options) for r in radii])
    metric = (norm * np.array([np.ones_like(N), N, N]))[..., None]
    current_norm = np.sqrt(np.sum(metric * direct**2, axis=(1, 2)))
    expected_cf = np.array([1, -1])[:, None, None] * flux / (N * norm)[None, :, None]
    nt = len(saved["times"])
    energy_rate = np.diag(np.asarray(energy["direct"])[:nt, nt:])
    checks = dict(
        scalar_gradient_absolute=np.linalg.norm(traces[:, 0] - traces[:, 1], axis=1),
        scalar_value_norm=np.linalg.norm(traces[:, 0], axis=1),
        boundary_current_absolute=np.linalg.norm(traces[:, 2] - expected_cf, axis=1),
        boundary_current_norm=np.linalg.norm(expected_cf, axis=1),
        boundary_net_current=net_current,
        ampere_absolute=np.sqrt(np.sum(metric * (curl - direct) ** 2, axis=(1, 2))),
        current_norm=current_norm,
        divergence_absolute=np.sqrt(np.sum(norm[:, None] * divergence**2, axis=1)),
        finite_band_energy_rate=energy_rate,
        independent_boundary_power_by_order=power,
        solver_boundary_power=saved["boundary_power"],
        boundary_power_quadrature_change=power[1] - power[0],
        boundary_power_assembly_difference=power[-1] - saved["boundary_power"],
        finite_band_energy_balance=energy_rate + power[-1].sum(axis=0),
        solver_work_energy_balance=saved["energy_rate"] + power[-1].sum(axis=0),
        solver_energy_rate=saved["energy_rate"],
    )
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Observation input changed: " + path)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        times=saved["times"],
        coefficients=coefficients,
        traces=traces,
        boundary_flux=flux,
        current_boundary=current_boundary,
        magnetic_stencils=B,
        direct_current=direct,
        divergence=divergence,
        curl=curl,
        degrees=ell,
        radii=radii,
        step=step,
    )
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        columns="values at all saved times, then rates at all saved times",
        boundary_power_orders=power_orders,
        power_convention="Positive J.E leaves magnetic storage. Multiply by B_scale^2 * R_ref^3 / mu0 for watts, as in the trajectory units. The two orders refine meridional integration at fixed longitudes; neither is a certified error bound.",
        checks={k: v.tolist() for k, v in checks.items()},
        finite_band_energy=energy,
        full_model_accepted=False,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed independent magnetic trajectory observation", result["checks"], flush=True)


if __name__ == "__main__":
    main()
