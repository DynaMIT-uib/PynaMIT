"""Observe current-generated flux directly from the saved FAC sources.

Stokes gives Phi_J=integral_boundary A_J.dl, with
A_J(x)=integral j(y)/[4*pi*|x-y|] dV in audit units (mu0=1).
Conserved tube flux supplies j*dV=direction*alpha*|F|*X_f da dv df.
Separating sheets use their exact two-dimensional measure, not a width.

On a spherical observation surface, every radial source element has
zero normal Biot--Savart field. Its tangential A is a surface gradient:
y.dx/|x-y|=-d|x-y|. Thus radial return currents contribute zero closed
flux, and the source's radial component can be removed analytically.
This does not discard its current from the model or reconstruct the
full magnetic vector. Only the normal-flux observation is computed.

Keep the trajectory, electric perimeter and potential observer fixed.
Report separate volume/sheet fluxes and their quadrature dependence.
No fitting, source displacement, magnetic harmonic truncation or new
physical degree of freedom enters this current-flux integral.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from numpy.polynomial import chebyshev as cheb
from patch_grid import patch_area, patch_grid, potential_knots
from potential_current_energy import poisson_current_kernel
from scipy.integrate import quad_vec
from scipy.sparse import issparse
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def current_flux_edges(points, tangent, sources, weighted_current, *, batch_size=16):
    """Weighted Stokes tests on a sphere; currents have field axes.

    Tangents can be loop elements (point,3) or weak-test weights
    -n cross grad(chi)*dS with trailing test axes (point,3,test).

    Drop only each source element's radial, zero-flux contribution.
    This is a surface gauge choice, not a change to the physical FAC.
    Quadrature sources must not coincide with observation nodes: such
    a singular source cell needs integration, not an assigned diagonal.
    """
    radial = sources / np.linalg.norm(sources, axis=1)[:, None]
    current = (
        weighted_current
        - radial[..., None] * np.einsum("pc,pcf->pf", radial, weighted_current)[:, None]
    )
    result = np.empty((len(points), *tangent.shape[2:], current.shape[-1]))
    for start in range(0, len(points), batch_size):
        selected = slice(start, start + batch_size)
        distance = np.linalg.norm(points[selected, None] - sources, axis=-1)
        if np.any(distance == 0):
            raise ValueError("Coincident sources require integrated source cells.")
        potential = (1 / (4 * np.pi * distance)) @ current.reshape(len(sources), -1)
        result[selected] = np.einsum(
            "pc...,pcf->p...f", tangent[selected], potential.reshape(-1, 3, current.shape[-1])
        )
    return result


def inner_normal_moments(sources, weighted_current, basis, *, radius):
    """Independent lower Br coefficients from volume/sheet sources.

    For sources outside r=a, the solid-harmonic Green integral is
    Br_lm=-integral (a/s)^(l-1) grad_Omega(Y_lm).(j cross n)
    dV/(4*pi*s^2), using Schmidt-normalized real harmonics.
    This avoids interpolation on radial shells; it checks those
    coefficients without asserting that a truncated field converges.
    """
    result = np.zeros((basis.coefficient_count, weighted_current.shape[-1]))
    degrees = np.asarray(basis.n)
    for first in range(0, len(sources), 256):
        part = slice(first, first + 256)
        r, n, _, gradient = spherical_arrays(sources[part], basis)
        if np.any(r < radius):
            raise ValueError("The inner observation sphere must lie inside every source.")
        transverse = np.cross(weighted_current[part], n[..., None], axisa=1, axisb=1, axisc=1)
        measure = (radius / r[:, None]) ** (degrees - 1) / (4 * np.pi * r[:, None] ** 2)
        result -= np.einsum("pck,pcf,pk->kf", gradient, transverse, measure, optimize=True)
    return result


def sheet_flux_pairing(
    geometry,
    points,
    weights,
    longitude,
    amplitudes,
    *,
    along_order,
    rtol,
    atol=0.0,
    poisson_radius=None,
):
    """Integrate sheet A against loop or weak-test weights continuously.

    Use source longitude = observation longitude + offset. Adaptive
    integration then resolves each near-footprint peak near offset=0;
    a global source lattice cannot imprint its sampling phase on the
    observed field. The traced sheet, Fourier amplitudes and source
    measure are unchanged. Only longitudinal integration is adaptive;
    Gauss integration along the field line needs its own refinement.
    Set atol if all requested integrals vanish by symmetry.
    With poisson_radius, weights are scalar Poisson charges instead
    of vector Stokes weights. The analytic inverse-Laplacian kernel
    computes the same normal-flux pairing from those scalar sources.
    """
    if not np.any(amplitudes):
        axes = weights.shape[2:] if poisson_radius is None else weights.shape[1:]
        return np.zeros((*axes, amplitudes.shape[-1])), dict(
            estimated_absolute_error=0.0, evaluations=0, rtol=rtol, atol=atol
        )
    if poisson_radius is not None and issparse(weights):
        # The caller already restricts each batch to supported scalar
        # columns. Reuse its dense local block in every adaptive sample.
        weights = weights.toarray()
    sheet = tube_sheet_geometry(geometry)
    v, inverse = np.unique(longitude, return_inverse=True)
    phase = np.exp(1j * v[:, None] * sheet["orders"])
    z, w = roots_legendre(along_order)
    span = np.sqrt(OUTER - INNER)
    t, wt = span * (z + 1) / 2, span * w / 2
    c, ct = sheet["coefficients"], sheet["derivatives"]
    c = (cheb.chebvander(z, len(c) - 1) @ c.reshape(len(c), -1)).reshape(len(t), *c.shape[1:])
    ct = (cheb.chebvander(z, len(ct) - 1) @ ct.reshape(len(ct), -1)).reshape(len(t), *ct.shape[1:])
    radius = OUTER - t**2
    m = (amplitudes.shape[1] - 1) // 2

    def integrand(offset):
        shifted = phase * np.exp(1j * offset * sheet["orders"])
        direction = np.einsum("vo,floc->vflc", shifted, c, optimize=True).real
        derivative = np.einsum("vo,floc->vflc", shifted, ct, optimize=True).real
        norm = np.linalg.norm(direction, axis=-1)[..., None]
        n = direction / norm
        # The omitted radial part -2*t*n has zero closed spherical
        # flux. Retain r*dn/dt exactly, including normalization.
        tangent = (
            radius[None, :, None, None]
            * (derivative - n * np.sum(n * derivative, axis=-1)[..., None])
            / norm
        )
        positions = radius[None, :, None, None] * n
        profile = source_profile("sheet", np.full_like(v, OUTER), v + offset, 0, m)
        density = np.einsum("vi,lik->vlk", profile, amplitudes, optimize=True)
        density *= (shifted @ sheet["flux"]).real[:, None, None] * np.array([-1, 1])[None, :, None]
        if poisson_radius is not None:
            kernel = poisson_current_kernel(
                points,
                positions[inverse].reshape(len(points), -1, 3),
                tangent[inverse].reshape(len(points), -1, 3),
                radius=poisson_radius,
                paired=True,
            ).reshape(len(points), len(t), 2)
            flux_potential = np.einsum(
                "pfl,plk,f->pk", kernel, density[inverse], wt, optimize=True
            )
            return weights.T @ flux_potential
        distance = np.linalg.norm(points[:, None, None] - positions[inverse], axis=-1)
        if np.any(distance == 0):
            raise ValueError("Coincident sources require integrated source cells.")
        potential = np.einsum(
            "pflc,plk,pfl,f->pck",
            tangent[inverse],
            density[inverse],
            1 / (4 * np.pi * distance),
            wt,
            optimize=True,
        )
        return np.einsum("pc...,pck->...k", weights, potential)

    flux, error, info = quad_vec(
        integrand,
        -np.pi,
        np.pi,
        points=[0],
        epsabs=atol,
        epsrel=rtol,
        norm="max",
        full_output=True,
    )
    if not info.success:
        raise RuntimeError(f"Sheet flux quadrature failed: {info.message}")
    return flux, dict(
        estimated_absolute_error=float(error), evaluations=int(info.neval), rtol=rtol, atol=atol
    )


def current_source_quadrature(
    geometry,
    regular,
    logarithmic,
    *,
    degree,
    longitude_degree,
    order,
    longitudes,
    along_order,
    longitude_shift=0.0,
):
    """Yield positions, line tangents and weighted scalar amplitudes.

    Source coordinates are the actual traced tube angle, apex longitude
    and fraction along a curved leg. They are not radial conducting
    lines. Streaming one fraction at a time bounds memory independently
    of quadrature order. Their product is j*dV or K*dS. Keeping X_f
    separate avoids a (source,3,field) tensor when assembling all
    current coordinates. Gauss weights include every Jacobian except
    X_f, which is the vector measure by flux conservation.
    """
    z, w = roots_legendre(order)
    s, ws = (z + 1) / 2, w / 2
    f, wf = roots_legendre(along_order)
    f, wf = (f + 1) / 2, wf / 2
    v = 2 * np.pi * np.arange(longitudes) / longitudes + longitude_shift
    width, size = 2 * longitude_degree + 1, (degree + 1) * (2 * longitude_degree + 1)
    for region in ("closed", "cap"):
        angle, measure = s * np.pi / 2, ws * np.pi / 2
        if region == "closed" and logarithmic is not None:
            angle, measure = np.pi / 2 * s * (2 - s), ws * np.pi * (1 - s)
        a, longitude = np.broadcast_arrays(angle[:, None], v)
        flux = current_flux_density(
            geometry[region]["boundaries"][INNER],
            a,
            longitude,
            radial_degree=degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
        coefficients = (
            np.broadcast_to(regular[:size], (2, size, regular.shape[1]))
            if region == "closed"
            else regular[size : 3 * size].reshape(2, size, -1)
        )
        amplitudes = np.einsum("pi,lif->plf", flux, coefficients, optimize=True)
        if region == "closed" and logarithmic is not None:
            extra = (
                current_flux_density(
                    geometry[region]["boundaries"][INNER],
                    a,
                    longitude,
                    radial_degree=0,
                    longitude_degree=(len(logarithmic) - 1) // 2,
                    cap_profile="grazing",
                    closed_profile="logarithmic",
                )
                @ logarithmic
            )
            amplitudes += extra[:, None]
        amplitudes *= np.repeat(measure * 2 * np.pi / longitudes, longitudes)[:, None, None]
        amplitudes *= np.array([-1, 1])[None, :, None]
        for fraction, weight in zip(f, wf, strict=True):
            labels = np.column_stack((a.ravel(), longitude.ravel(), np.full(a.size, fraction)))
            x, J = tube_jacobian(geometry[region], labels)
            yield (
                region,
                x.reshape(-1, 3),
                J[:, 2].reshape(-1, 3),
                (weight * amplitudes).reshape(-1, regular.shape[1]),
            )
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    amplitudes = np.einsum("pi,lif->plf", profile, regular[3 * size :].reshape(2, width, -1))
    amplitudes *= (flux * 2 * np.pi / longitudes)[:, None, None] * np.array([-1, 1])[None, :, None]
    for fraction, weight in zip(f, wf, strict=True):
        labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, fraction)))
        x, J = tube_jacobian(geometry["cap"], labels)
        yield (
            "sheet",
            x.reshape(-1, 3),
            J[:, 2].reshape(-1, 3),
            (weight * amplitudes).reshape(-1, regular.shape[1]),
        )


def main():
    """Compare source and harmonic current flux on one saved strip."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--potential-report", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--along-order", type=int, required=True)
    parser.add_argument(
        "--perimeter-order", type=int, help="Refine only the current-flux perimeter quadrature."
    )
    parser.add_argument(
        "--normal-degree", type=int, help="Check low-degree current moments independently."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    started, provenance = perf_counter(), {}
    potential = json.loads(args.potential_report.read_text())
    patch_path = Path(potential["options"]["patch_report"])
    patch = json.loads(patch_path.read_text())
    history = Path(patch["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    if hr["sha256"] != potential["history_sha256"]:
        parser.error("Potential and current checks must use the same trajectory.")
    reference, energy_path = (Path(hr["options"][k]) for k in ("reference", "energy"))
    field_path = Path(potential["options"]["field_file"])
    for path in (history, reference, energy_path, field_path, patch_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != potential["provenance"][str(path)]:
            parser.error(f"Changed evidence: {path}")
        provenance[str(path)] = digest
    h, geometry, parent = read_steady(reference)
    lc = int(h["trial_upper_interface_start"])
    first = lc + h["trial_upper_potential_coordinates"].shape[-1]
    with np.load(history) as saved:
        rates, times = saved["rate"].T, saved["times"]
    with np.load(field_path) as saved:
        table = dict(saved)
    bounds, leg = potential["longitude_bounds"], potential["leg"]
    knots = potential_knots(h)
    if args.perimeter_order is not None:
        edges = OUTER + np.asarray(patch["options"]["offsets"])
        table, tangent, incidence, patches = patch_grid(
            geometry, leg, edges, bounds, knots, order=args.perimeter_order
        )
        table.update(tangent=tangent, incidence=incidence, patches=patches)
    regular, logarithmic = saved_current_coordinates(h)
    regular = regular @ rates[first:]
    logarithmic = None if logarithmic is None else logarithmic @ rates[first:]
    edge_flux = {
        name: np.zeros((len(table["points"]), len(times))) for name in ("closed", "cap", "sheet")
    }
    moment_basis = (
        SHBasis(args.normal_degree, args.normal_degree, legendre_method="scipy")
        if args.normal_degree is not None
        else None
    )
    moments = (
        None if moment_basis is None else np.zeros((moment_basis.coefficient_count, len(times)))
    )
    for index, (region, positions, direction, density) in enumerate(
        current_source_quadrature(
            geometry,
            regular,
            logarithmic,
            degree=int(h["current_degree"]),
            longitude_degree=int(h["current_longitude_degree"]),
            order=args.order,
            longitudes=args.longitudes,
            along_order=args.along_order,
        )
    ):
        current = direction[..., None] * density[:, None]
        edge_flux[region] += current_flux_edges(
            table["points"], table["tangent"], positions, current
        )
        if moment_basis is not None:
            moments += inner_normal_moments(positions, current, moment_basis, radius=INNER)
        if (index + 1) % args.along_order == 0:
            print(
                "Integrated current region", region, round(perf_counter() - started, 1), flush=True
            )
    flux = {name: table["incidence"].T @ values for name, values in edge_flux.items()}
    with np.load(energy_path) as saved:
        degree = int(saved["energy_degree"])
        fields = [
            (
                SHBasis(degree, degree, legendre_method="scipy"),
                saved["current_normal"][0] @ rates[first:],
            )
        ]
    moment_check = None
    if moments is not None:
        if args.normal_degree > degree:
            parser.error("The moment check must lie inside the saved baseline degree.")
        expected = fields[0][1][np.asarray(fields[0][0].n) <= args.normal_degree]
        moment_check = dict(
            degree=args.normal_degree,
            source_coefficients=moments.tolist(),
            saved_coefficients=expected.tolist(),
            max_abs_difference_by_time=np.max(abs(moments - expected), axis=0).tolist(),
            relative_difference_by_time=(
                np.linalg.norm(moments - expected, axis=0) / np.linalg.norm(expected, axis=0)
            ).tolist(),
        )
    band_path = potential["options"].get("band")
    if band_path is not None:
        path = Path(band_path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != potential["provenance"][str(path)]:
            parser.error("Changed current band.")
        report = json.loads(path.with_suffix(".json").read_text())
        low, high = report["band"]
        with np.load(path) as saved:
            fields.append(
                (
                    SHBasis(high, high, min_degree=low, legendre_method="scipy"),
                    saved["current_boundary"][0, 0, :, len(times) :],
                )
            )
        provenance[str(path)] = digest
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    rows = []
    for column, original in enumerate(potential["rows"]):
        inside, area = patch_area(
            geometry,
            leg,
            original["apex_bounds"],
            bounds,
            knots,
            order=potential["options"]["flux_order"],
        )
        dS = np.einsum("pc,pc->p", area, inside["points"] / INNER)
        harmonic = np.zeros(len(times))
        for basis, normal in fields:
            Y = spherical_arrays(inside["points"], basis, include_gradient=False)[2]
            harmonic += (dS @ Y) @ normal
        source = sum(values[column] for values in flux.values())
        corrected = (
            np.asarray(original["source_resolved_flux_rate_V"]) + (source - harmonic) * unit
        )
        rows.append(
            dict(
                apex_bounds=original["apex_bounds"],
                circulation_V=original["circulation_V"],
                current_flux_V={
                    name: (values[column] * unit).tolist() for name, values in flux.items()
                },
                harmonic_current_flux_V=(harmonic * unit).tolist(),
                source_resolved_flux_rate_V=corrected.tolist(),
                faraday_defect_V=(corrected + np.asarray(original["circulation_V"])).tolist(),
            )
        )
    for path in (
        args.potential_report,
        reference.with_suffix(".json"),
        history.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=hr["sha256"],
                times=times.tolist(),
                rows=rows,
                normal_moment_check=moment_check,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                elapsed_seconds=perf_counter() - started,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Saved direct current-flux check", args.output, flush=True)


if __name__ == "__main__":
    main()
