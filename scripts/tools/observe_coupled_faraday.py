"""Physical loops and complete ribbons on one coupled trajectory.

Endpoint E comes directly from the two boundary laws. Magnetic rates
come from the independently reconstructed saved ODE rates, not from
E, a matrix row, or time differencing. Surface patches test radial
Faraday, including patches crossing the separator. Field-line ribbons
test the remaining mapping, including both poloidal and toroidal flux.
Whole-boundary weak curl moments additionally test every retained
harmonic, including distributional contributions at separating curves.

The magnetic observer is explicitly finite-band. Refining these path
integrals cannot establish convergence of that field representation.
Current fluxes use the untruncated transported FAC and sheet measures
for both states and ODE rates. Neither comparison uses time differences.
Report total fields AND increments from the verified initial steady
state, retaining the reference defect instead of cancelling it silently.
Electric scales are sqrt(L * integral |E_t|^2 ds) on the load arcs.
They bound electric circulation without dividing by a cancelling signed
voltage. Field-line legs have zero electric circulation by ideality;
they do not artificially enlarge L. Zero response scales remain zero.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import boundary_fields, boundary_quadrature, total_modes

# isort: split
# observe_coupled_fields locates the unchanged experimental chart code.
from closed_hodge_check import splines
from coupled_current_checks import map_upper, stable_current_flux
from current_basis import CurrentBasis
from lower_surface_checks import path_knots
from magnetic_fields import read_arrays
from patch_grid import patch_area, patch_grid, surface_coordinates
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian, tube_radius
from steady_check import igrf_snapshot
from steady_ribbon_checks import upper_geometry


def observation_knots(options):
    """Integrate through all actual source/free trace knot panels."""
    lower = [(options[k][0], options[k][-1]) for k in ("lower_source", "lower_scalar")]
    knots = list(path_knots(*lower))
    upper = np.unique(
        np.concatenate(
            [splines(options[k][0], options[k][-1]).t for k in ("upper_source", "upper_scalar")]
        )
    )[1:-1]
    knots[1] = np.union1d(knots[1], np.sin(upper * np.pi / 2))
    return knots


def steady_reference(saved):
    """Take the verified initial state, with its pre-step zero rates.

    This only constructs observation coefficients. The driver must
    already have checked this state's full steady work. The original
    pre-step drive is one; the actual post-step drive is kept separate.
    No state, rate or forcing in the saved trajectory is modified.
    """
    reference = dict(times=saved["times"][:1])
    for name in ("lower", "upper"):
        source = saved[name + "_source"][..., :1].copy()
        source[..., 1, :] = 0
        reference[name + "_source"] = source
        reference[name + "_scalar"] = saved[name + "_scalar"][..., :1]
        reference[name + "_scalar_rate"] = np.zeros_like(reference[name + "_scalar"])
    return reference


def electric_path_integrals(points, tangent, electric, *, radius):
    """Return circulation, arc length and integral of |E_t| squared.

    ``tangent`` contains oriented quadrature weights along a spherical
    boundary; ``electric`` has axes (point, Cartesian component, field).
    The positive line measure is |tangent|. Separate arcs may be added
    before forming sqrt(length * squared_integral), the Cauchy bound
    on their combined circulation. Units are those of the inputs.
    """
    measure = np.linalg.norm(tangent, axis=1)
    normal = points / radius
    tangential = electric - normal[..., None] * np.einsum("pc,pcf->pf", normal, electric)[:, None]
    circulation = np.einsum("pc,pcf->f", tangent, electric)
    squared_integral = np.einsum("p,pcf,pcf->f", measure, tangential, tangential)
    return circulation, measure.sum(), squared_integral


def boundary_curl_moments(
    saved, options, geometry, basis, *, upper, field, drive_scale, order, longitudes, method
):
    """SH coefficients of the distributional surface curl of boundary E.

    On a sphere, integration by parts gives
    integral Y curl_S(E) dOmega = -integral (n cross grad_Omega Y).E
    dOmega / radius. Integrate each source chart separately; jumps
    enter this weak derivative without omitting or fitting an interface
    term. These are real Schmidt coefficients, not pointwise derivatives
    at a singular curve. No magnetic rate or work matrix is used.
    """
    radius = OUTER if upper else INNER
    norm = 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    nt = len(saved["times"])
    integral = np.zeros((basis.coefficient_count, nt))
    for table, area in boundary_quadrature(
        options,
        geometry,
        upper=upper,
        order=order,
        longitudes=longitudes,
        harmonic_degree=basis.max_degree,
    ):
        _, electric, _ = boundary_fields(
            saved, options, table, upper=upper, field=field, drive_scale=drive_scale
        )
        measure = area / radius**2
        integral += source_pairings(
            table["points"],
            basis,
            measure[:, None, None] * electric[..., :nt],
            vector=True,
            method=method,
        )[1]
    return -integral / (radius * norm[:, None])


def map_upper_area(geometry, lower, area):
    """Transport oriented area through the shared field-line labels."""
    upper = upper_geometry(geometry, lower)
    J = lower["surface_jacobian"]
    lower_cross = np.cross(J[:, 0], J[:, 1])
    measure = np.einsum("pc,pc->p", area, lower_cross) / np.sum(lower_cross**2, axis=1)
    J = upper["surface_jacobian"]
    return upper, measure[:, None] * np.cross(J[:, 0], J[:, 1])


def vector_potential(currents, traces, points, radius, *, green_order):
    r"""Return A with curl A=b, keeping poloidal/toroidal contributions.

    For b=br Y n + bcf grad_Omega Y + bdf n cross grad_Omega Y,

        A = -r*br/[l(l+1)] n cross grad_Omega Y - r*bdf Y n.

    Solenoidality supplies bcf from br. This gauge keeps the full
    current AND potential fields. Stokes then replaces a two-dimensional
    ribbon flux integral by its perimeter integral, without changing
    the field or imposing Faraday. Radius is the known chart radius,
    not a rounded norm used to merge nearby sample positions.
    """
    radius = np.broadcast_to(radius, (len(points),))
    ell = np.asarray(currents["basis"].n)
    N = ell * (ell + 1)
    result = np.empty((2, len(points), 3, traces.shape[-1]))
    boundary_modes = {}
    for start in range(0, len(points), 32):
        take = slice(start, start + 32)
        unique, indices = np.unique(radius[take], return_inverse=True)
        modes = np.empty((len(unique), 3, len(ell), traces.shape[-1]))
        evaluate = np.ones(len(unique), dtype=bool)
        for i, r in enumerate(unique):
            if r in boundary_modes:
                modes[i], evaluate[i] = boundary_modes[r], False
        if np.any(evaluate):
            modes[evaluate] = total_modes(
                currents, traces, unique[evaluate], green_order=green_order
            )
            # Long endpoint arcs share exactly two physical radii.
            # Reuse their fields; keep interior work in bounded batches.
            for i in np.flatnonzero(evaluate):
                if unique[i] in (INNER, OUTER):
                    boundary_modes[unique[i]] = modes[i]
        modes = modes[indices]
        _, normal, Y, G = spherical_arrays(points[take], currents["basis"])
        r = radius[take, None, None]
        result[0, take] = -np.einsum(
            "pck,pkf->pcf", np.cross(normal[..., None], G, axis=1), r * modes[:, 0] / N[:, None]
        )
        result[1, take] = -normal[..., None] * np.einsum("pk,pkf->pf", Y, r * modes[:, 2])[:, None]
    return result


def ribbon_paths(geometry, region, leg, apex_bounds, longitude_bounds, knots, *, order):
    """Oriented boundary arcs and full magnetic ribbon perimeter.

    Closed orientation is lower leg 0 -> apex -> lower leg 1.
    Cap orientation is upper sphere -> lower sphere on the chosen leg.
    Faraday is sum(E.dl) + sum(dA/dt.dl)=0. The ideal along-field
    electric integrals vanish; the magnetic integrals do NOT.
    Exactly one field-line label varies: apex radius u or longitude v.
    Together the two ribbon families test both transverse components
    of inductive mapping. Longitude is the chart's apex longitude.
    """
    u0, u1 = apex_bounds
    v0, v1 = longitude_bounds
    along_u = u0 != u1
    if not (u0 <= u1 and v0 <= v1 and along_u != (v0 != v1)):
        raise ValueError("Vary exactly one ordered field-line label along a ribbon.")
    z, w = roots_legendre(order)
    f, wf = (z + 1) / 2, w / 2
    if region == "cap":
        # Current factors are smooth in sqrt(R-r). Since R-r is
        # linear/quadratic in the cap fraction, f=s^2 resolves this
        # endpoint exactly by a change of variable, not an offset.
        f, wf = f**2, 2 * f * wf
    boundaries, points, radii, tangents = [], [], [], []
    legs = ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),)
    for side, sign in legs:
        if along_u:
            table, dl, _, _ = patch_grid(
                geometry, side, apex_bounds, (v0, v0 + 0.1), knots, order=order
            )
            selected = table["labels"][:, 1] == v0
            table, dl = {k: x[selected] for k, x in table.items()}, sign * dl[selected]
        else:
            v = (v0 + v1) / 2 + (v1 - v0) / 2 * z
            table, _, dv = surface_coordinates(geometry, side, np.full_like(v, u0), v)
            dl = sign * (v1 - v0) / 2 * w[:, None] * dv
        boundaries.append((False, table, dl))
        points.append(table["points"])
        radii.append(np.full(len(dl), INNER))
        tangents.append(dl)
        if region == "cap":
            top, top_dl = map_upper(geometry, table, dl)
            boundaries.append((True, top, -top_dl))
            points.append(top["points"])
            radii.append(np.full(len(dl), OUTER))
            tangents.append(-top_dl)
        for u, v, edge_sign in zip(apex_bounds, longitude_bounds, (1, -1), strict=True):
            angle = np.arcsin(
                np.sqrt((u - INNER) / (OUTER - INNER) if region == "closed" else 1 - OUTER / u)
            )
            labels = np.column_stack((np.full_like(f, angle), np.full_like(f, v), f))
            x, J = tube_jacobian(geometry[region], labels)
            points.append(x[:, side])
            radii.append(tube_radius(region, angle, f)[0])
            tangents.append(sign * edge_sign * wf[:, None] * J[:, 2, side])
    return boundaries, np.concatenate(points), np.concatenate(radii), np.concatenate(tangents)


def main():
    """Save independently computed Faraday and current balances."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--magnetic", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--flux-orders", type=int, nargs="+", required=True)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument(
        "--offsets", type=float, nargs="+", default=[-0.075, -0.0125, 0.0125, 0.075]
    )
    parser.add_argument("--longitude-width", type=float, default=np.pi / 24)
    parser.add_argument("--green-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use fresh output files to preserve earlier checks.")
    edges = OUTER + np.asarray(args.offsets)
    if (
        min(*args.orders, *args.flux_orders, args.green_order) < 2
        or not 0 < args.longitude_width < 2 * np.pi
    ):
        parser.error("Use quadrature orders >=2 and a physical longitude width.")
    if len(edges) != 4 or not INNER < edges[0] < edges[1] < OUTER < edges[2] < edges[3]:
        parser.error("Use two ordered apex edges on each side of the separator.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.trajectory.with_suffix(".npz"), provenance)
    magnetic, mr = read_arrays(args.magnetic.with_suffix(".npz"), provenance)
    if mr["trajectory_sha256"] != report["sha256"]:
        raise ValueError("The magnetic observer belongs to a different trajectory.")
    np.testing.assert_array_equal(magnetic["times"], saved["times"])
    if saved["times"][0] != 0:
        raise ValueError("These step-response checks require the initial steady state at t=0.")
    reference = steady_reference(saved)
    geometry_path = Path(report["geometry"])
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if (
        digest != report["provenance"][str(geometry_path)]
        or digest != mr["provenance"][str(geometry_path)]
    ):
        raise ValueError("Changed physical geometry.")
    paths = [
        Path(__file__),
        args.trajectory.with_suffix(".json"),
        args.magnetic.with_suffix(".json"),
        geometry_path,
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            boundary_fields,
            total_modes,
            stable_current_flux,
            patch_grid,
            patch_area,
            tube_jacobian,
            source_pairings,
        )
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    current_basis = CurrentBasis(geometry, **report["current_basis"])
    harmonics = SHBasis(mr["options"]["degree"], mr["options"]["degree"], legendre_method="scipy")
    nt = len(saved["times"])
    current_states = np.concatenate((saved["amplitudes"], saved["amplitude_rates"]), axis=1)
    currents = dict(
        basis=harmonics,
        coefficients=magnetic["coefficients"][..., nt:],
        source="independent-segments",
        current_field="free",
    )
    traces = magnetic["traces"][..., nt:]
    normal_rate = total_modes(currents, traces, [INNER, OUTER], green_order=args.green_order)[:, 0]
    options, drive_scale = report["options"], report["controls"]["drive_scale"]
    knots = observation_knots(options)
    voltage_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    current_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    patches, ribbons, arrays = [], [], {}
    patch_fluxes, ribbon_fluxes = {}, {}
    for order in args.orders:
        for longitude in args.longitudes:
            bounds = (longitude - args.longitude_width / 2, longitude + args.longitude_width / 2)
            for leg in (0, 1):
                table, dl, incidence, cells = patch_grid(
                    geometry, leg, edges, bounds, knots, order=order
                )
                for upper in (False, True):
                    use = table["region"] == 1 if upper else np.ones(len(dl), dtype=bool)
                    tab, tangent = {k: v[use] for k, v in table.items()}, dl[use]
                    if upper:
                        tab, tangent = map_upper(geometry, tab, tangent)
                    J, E, _ = boundary_fields(
                        saved, options, tab, upper=upper, field=field, drive_scale=drive_scale
                    )
                    J0, E0, _ = boundary_fields(
                        reference, options, tab, upper=upper, field=field, drive_scale=1
                    )
                    radius = OUTER if upper else INNER
                    key = f"q{order}_v{longitude}_leg{leg}_upper{int(upper)}"
                    arrays[key + "_points"], arrays[key + "_electric"] = tab["points"], E[..., :nt]
                    for column, (i, j) in enumerate(cells):
                        if upper and edges[i] < OUTER:
                            continue
                        chosen = incidence[use, column] != 0
                        weighted = tangent[chosen] * incidence[use, column][chosen, None]
                        total, initial = E[chosen, :, :nt], E0[chosen, :, :1]
                        voltage, length, electric_square = electric_path_integrals(
                            tab["points"][chosen],
                            weighted,
                            np.concatenate((total, initial, total - initial), axis=-1),
                            radius=radius,
                        )
                        electric, reference_voltage = voltage[:nt], float(voltage[nt])
                        scales = np.sqrt(length * electric_square)
                        outflow = np.einsum(
                            "pc,pcf->f",
                            np.cross(weighted, tab["points"][chosen] / radius),
                            J[chosen],
                        )
                        reference_outflow = float(
                            np.einsum(
                                "pc,pc->",
                                np.cross(weighted, tab["points"][chosen] / radius),
                                J0[chosen, :, 0],
                            )
                        )
                        for q in args.flux_orders:
                            cache_key = (longitude, leg, upper, i, j, q)
                            if cache_key not in patch_fluxes:
                                interior, area = patch_area(
                                    geometry, leg, edges[[i, j]], bounds, knots, order=q
                                )
                                if upper:
                                    interior, area = map_upper_area(geometry, interior, area)
                                dS = np.einsum("pc,pc->p", area, interior["points"] / radius)
                                paired = source_pairings(
                                    interior["points"],
                                    harmonics,
                                    dS[:, None],
                                    method=mr["options"]["method"],
                                )
                                flux = paired[:, 0] @ normal_rate[int(upper)]
                                current_flux = np.array(
                                    [
                                        stable_current_flux(
                                            current_basis,
                                            amplitude,
                                            geometry,
                                            leg,
                                            edges[[i, j]],
                                            bounds,
                                            radius=radius,
                                            order=q,
                                        )
                                        for amplitude in current_states.T
                                    ]
                                )
                                patch_fluxes[cache_key] = flux, current_flux
                            flux, current_flux = patch_fluxes[cache_key]
                            current_defect = outflow + (-1 if upper else 1) * current_flux.sum(
                                axis=1
                            )
                            reference_current_defect = (
                                reference_outflow + (-1 if upper else 1) * current_flux[0].sum()
                            )
                            patches.append(
                                dict(
                                    order=order,
                                    flux_order=q,
                                    longitude=longitude,
                                    leg=leg,
                                    upper=upper,
                                    apex_bounds=edges[[i, j]].tolist(),
                                    electric_circulation_V=(voltage_unit * electric).tolist(),
                                    magnetic_flux_rate_V=(voltage_unit * flux).tolist(),
                                    faraday_defect_V=(voltage_unit * (electric + flux)).tolist(),
                                    reference_defect_V=voltage_unit * reference_voltage,
                                    response_faraday_defect_V=(
                                        voltage_unit * (electric - reference_voltage + flux)
                                    ).tolist(),
                                    electric_path_length_m=REFERENCE_RADIUS_M * length,
                                    electric_scale_V=(voltage_unit * scales[:nt]).tolist(),
                                    reference_electric_scale_V=float(voltage_unit * scales[nt]),
                                    response_electric_scale_V=(
                                        voltage_unit * scales[nt + 1 :]
                                    ).tolist(),
                                    volume_sheet_flux_A=(
                                        current_unit * current_flux[:nt]
                                    ).tolist(),
                                    current_defect_A=(current_unit * current_defect[:nt]).tolist(),
                                    volume_sheet_rate_A_per_s=(
                                        current_unit * current_flux[nt:]
                                    ).tolist(),
                                    current_rate_defect_A_per_s=(
                                        current_unit * current_defect[nt:]
                                    ).tolist(),
                                    reference_current_defect_A=float(
                                        current_unit * reference_current_defect
                                    ),
                                    response_current_defect_A=(
                                        current_unit
                                        * (current_defect[:nt] - reference_current_defect)
                                    ).tolist(),
                                )
                            )
                print(
                    "Observed trajectory patches",
                    order,
                    longitude,
                    leg,
                    perf_counter() - started,
                    flush=True,
                )
            for region, leg, bounds_u in (
                ("closed", None, edges[:2]),
                ("cap", 0, edges[2:]),
                ("cap", 1, edges[2:]),
            ):
                for direction, ub, vb in (
                    ("apex", bounds_u, (longitude, longitude)),
                    ("longitude", np.repeat(np.mean(bounds_u), 2), bounds),
                ):
                    endpoints, _, _, _ = ribbon_paths(
                        geometry, region, leg, ub, vb, knots, order=order
                    )
                    voltage, electric_square = np.zeros(2 * nt + 1), np.zeros(2 * nt + 1)
                    length = 0.0
                    for upper, table, tangent in endpoints:
                        _, E, _ = boundary_fields(
                            saved,
                            options,
                            table,
                            upper=upper,
                            field=field,
                            drive_scale=drive_scale,
                        )
                        _, E0, _ = boundary_fields(
                            reference, options, table, upper=upper, field=field, drive_scale=1
                        )
                        total, initial = E[..., :nt], E0[..., :1]
                        arc_voltage, arc_length, arc_square = electric_path_integrals(
                            table["points"],
                            tangent,
                            np.concatenate((total, initial, total - initial), axis=-1),
                            radius=OUTER if upper else INNER,
                        )
                        voltage += arc_voltage
                        length += arc_length
                        electric_square += arc_square
                    electric, reference_voltage = voltage[:nt], float(voltage[nt])
                    scales = np.sqrt(length * electric_square)
                    for q in args.flux_orders:
                        cache_key = (longitude, region, leg, direction, q)
                        if cache_key not in ribbon_fluxes:
                            _, points, radius, dl = ribbon_paths(
                                geometry, region, leg, ub, vb, knots, order=q
                            )
                            A = vector_potential(
                                currents, traces, points, radius, green_order=args.green_order
                            )
                            ribbon_fluxes[cache_key] = np.einsum("pc,kpcf->kf", dl, A)
                        flux = ribbon_fluxes[cache_key]
                        ribbons.append(
                            dict(
                                order=order,
                                flux_order=q,
                                longitude=longitude,
                                direction=direction,
                                longitude_bounds=list(vb),
                                region=region,
                                leg=leg,
                                apex_bounds=list(ub),
                                electric_voltage_V=(voltage_unit * electric).tolist(),
                                electric_path_length_m=REFERENCE_RADIUS_M * length,
                                electric_scale_V=(voltage_unit * scales[:nt]).tolist(),
                                reference_electric_scale_V=float(voltage_unit * scales[nt]),
                                response_electric_scale_V=(
                                    voltage_unit * scales[nt + 1 :]
                                ).tolist(),
                                poloidal_flux_rate_V=(voltage_unit * flux[0]).tolist(),
                                toroidal_flux_rate_V=(voltage_unit * flux[1]).tolist(),
                                faraday_defect_V=(
                                    voltage_unit * (electric + flux.sum(axis=0))
                                ).tolist(),
                                reference_defect_V=voltage_unit * reference_voltage,
                                response_faraday_defect_V=(
                                    voltage_unit
                                    * (electric - reference_voltage + flux.sum(axis=0))
                                ).tolist(),
                            )
                        )
                        print(
                            "Observed trajectory ribbon",
                            ribbons[-1],
                            perf_counter() - started,
                            flush=True,
                        )
    # Global weak Faraday complements local loops. All observations use
    # the same saved rates; no curl-derived rate enters the trajectory.
    weak_faraday = []
    degrees = np.asarray(harmonics.n)
    norm = 4 * np.pi / (2 * degrees + 1)
    cutoffs = sorted(
        {min(n, harmonics.max_degree) for n in (12, 24, 48, 96, harmonics.max_degree)}
    )
    # These are observation columns, not a new time history. Batch the
    # pre-step reference with the states so each chart is traced once.
    observed = {
        key: np.concatenate((saved[key], value), axis=-1) for key, value in reference.items()
    }
    drives = np.r_[np.full(len(saved["times"]), drive_scale), 1.0]
    for order in args.orders:
        for upper in (False, True):
            moments = boundary_curl_moments(
                observed,
                options,
                geometry,
                harmonics,
                upper=upper,
                field=field,
                drive_scale=drives,
                order=order,
                longitudes=mr["options"]["longitudes"],
                method=mr["options"]["method"],
            )
            curl, reference_curl = moments[:, :-1], moments[:, -1:]
            rate = normal_rate[int(upper)]
            response_curl = curl - reference_curl
            columns = np.stack((rate, curl, rate + curl, response_curl, rate + response_curl))
            key = f"weak_faraday_q{order}_upper{int(upper)}"
            arrays[key + "_curl"] = curl
            arrays[key + "_reference_curl"] = reference_curl
            arrays[key + "_normal_rate"] = rate
            bands = []
            for degree in cutoffs:
                selected = degrees <= degree
                coefficients = columns[:, selected]
                rms = MAGNETIC_SCALE_T * np.sqrt(
                    np.einsum(
                        "k,skf,skf->sf", norm[selected] / (4 * np.pi), coefficients, coefficients
                    )
                )
                reference_rms = MAGNETIC_SCALE_T * np.sqrt(
                    np.sum(norm[selected, None] * reference_curl[selected] ** 2) / (4 * np.pi)
                )
                bands.append(
                    dict(
                        degree=degree,
                        normal_rate_rms_T_per_s=rms[0].tolist(),
                        curl_rms_T_per_s=rms[1].tolist(),
                        defect_rms_T_per_s=rms[2].tolist(),
                        response_curl_rms_T_per_s=rms[3].tolist(),
                        response_defect_rms_T_per_s=rms[4].tolist(),
                        reference_curl_rms_T_per_s=float(reference_rms),
                    )
                )
            weak_faraday.append(dict(order=order, upper=upper, bands=bands))
            print("Observed whole-boundary Faraday", order, upper, bands[-1], flush=True)
    arrays["weak_faraday_degrees"], arrays["weak_faraday_orders"] = (
        degrees,
        np.asarray(harmonics.m),
    )
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed observation input: " + path)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        magnetic_sha256=mr["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        times_s=saved["times"].tolist(),
        patches=patches,
        ribbons=ribbons,
        weak_faraday=weak_faraday,
        weak_faraday_convention=(
            "Positive outward radial components on both spheres. Defect = normal magnetic rate "
            "+ distributional surface curl of the physical boundary E. Band RMS uses the real "
            "Schmidt norm; it is not a pointwise norm of a singular curl or a tail bound. "
            "Saved coefficient arrays use the original dimensionless observer units."
        ),
        provenance=provenance,
        full_model_accepted=False,
        elapsed_seconds=perf_counter() - started,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
